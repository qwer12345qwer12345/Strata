"""Compare resident single-GPU cache policies on a STRATA_ROUTE_DUMP text trace.

The engine already groups duplicate routes within a layer-window. Count
distinct misses, fetches and migrations separately. The replay compares
traffic and a simple overlap estimate on identical routing. It does not
estimate generation quality or measure engine latency.
"""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re

import numpy as np

from replay_cache_policy import NE, NL, Policy, adapt_round, load_profile


CASES = ('warmup', 'decode', 'cold_long', 'hot_prefix')
BLOB_BYTES = 1_305_600


@dataclass(frozen=True)
class CachePolicy:
    decay: float = 0.7
    fetch_min: float = 1.0
    fetch_margin: float = 0.5
    distinct: bool = False


def load_windows(path: Path):
    layers = [[] for _ in range(NL)]
    previous = -1
    with path.open() as stream:
        for line in stream:
            dims, routes = line.split('|', 1)
            layer, _, count, miss = map(int, dims.split())
            if layer == 0 and previous == NL - 1:
                yield from zip(*layers, strict=True)
                layers = [[] for _ in range(NL)]
                previous = -1
            if layer < 0 or layer >= NL or layer not in (previous, previous + 1):
                raise ValueError(f'unexpected layer {layer} after layer {previous}')
            items = np.array([tuple(map(int, item.split(':'))) for item in routes.split()], dtype=np.int32)
            if items.shape != (count, 3) or np.any(items[:, 2] > 1):
                raise ValueError('expected one distinct hit or miss per expert, with tail skip disabled')
            expert, rows, hit = items.T
            if miss != np.count_nonzero(hit == 0) or np.any(expert < 0) or np.any(expert >= NE):
                raise ValueError('trace reports inconsistent expert ids or misses')
            layers[layer].append((expert, rows, hit == 0))
            previous = layer
    if previous >= 0:
        yield from zip(*layers, strict=True)


def align_windows(windows, reported, counts):
    """Find request windows in a trace that also contains startup and prefill."""
    entries = [sum(int(rows.sum()) for _, rows, _ in window) for window in windows]
    hits = [sum(int(rows[~miss].sum()) for _, rows, miss in window) for window in windows]
    entry_cum = np.cumsum([0, *entries])
    hit_cum = np.cumsum([0, *hits])
    first = 0
    cases, alignment = [], {}
    for name, length, (hit_count, entry_count) in zip(CASES, counts, reported):
        possible = range(first, min(first + 65, len(windows) - length + 1))
        if name == CASES[-1]:
            possible = (len(windows) - length,)
        if not possible or possible[0] < first:
            raise ValueError(f'cannot align {name}: trace is shorter than the request')

        def error(window):
            end = window + length
            return (abs(entry_cum[end] - entry_cum[window] - entry_count)
                    + abs(hit_cum[end] - hit_cum[window] - hit_count))

        start = min(possible, key=error)
        end = start + length
        matched_entries = int(entry_cum[end] - entry_cum[start])
        matched_hits = int(hit_cum[end] - hit_cum[start])
        if abs(matched_entries - entry_count) > entry_count * 0.02:
            raise ValueError(f'cannot align {name}: routed-entry error greater than 2%')
        alignment[name] = dict(start_window=start, windows=length, matched_entries=matched_entries,
                               reported_entries=entry_count, matched_hits=matched_hits, reported_hits=hit_count)
        cases.append((name, windows[start:end]))
        first = end
    return cases, alignment


def simulate(cases, init, pin_count, pcies, policy, exchange_cap, swap_limit):
    resident = np.zeros((NL, NE), dtype=bool)
    resident[init[:, 0], init[:, 1]] = True
    pinned = np.zeros_like(resident)
    pinned[init[:pin_count, 0], init[:pin_count, 1]] = True
    usage = np.zeros((NL, NE), dtype=np.float32)
    adapt = Policy(swaps=swap_limit, margin=4.0)
    stats = {}
    for name, windows in cases:
        req = []
        for round_no, window in enumerate(windows, start=1):
            fraction = pcies[0] if name == 'warmup' else pcies[1]
            share = int(fraction * 256 + 0.5)
            misses = fetches = admitted = observed_misses = 0
            estimate_us = 0.0
            for layer, (ids, rows, observed) in enumerate(window):
                r, u = resident[layer], usage[layer]
                u[ids] += 1.0 if policy.distinct else rows
                cold = ids[~r[ids]]
                misses += len(cold)
                observed_misses += int(observed.sum())
                count = len(cold) * share >> 8
                fetches += count
                # Gyro-M probe estimates in microseconds per expert. A layer
                # completes after both lanes finish, before the next can route.
                estimate_us += max((len(cold) - count) * 46.0, count * 62.0)
                if count == 0 or admitted >= exchange_cap:
                    continue
                ordered = cold[np.argsort(-u[cold], kind='stable')][:count]
                eligible = ordered[u[ordered] >= policy.fetch_min]
                if len(eligible) == 0:
                    continue
                unused = r & ~pinned[layer]
                unused[ids] = False
                victims = np.flatnonzero(unused)
                victims = victims[np.argsort(u[victims], kind='stable')]
                for incoming, outgoing in zip(eligible, victims):
                    if admitted >= exchange_cap or u[incoming] < u[outgoing] + policy.fetch_margin:
                        break
                    r[incoming], r[outgoing] = True, False
                    admitted += 1
            swaps = 0
            if round_no % adapt.every == 0:
                swaps = adapt_round(resident, usage, adapt, pinned)
                usage *= policy.decay
            req.append((misses, fetches, admitted, swaps, observed_misses, estimate_us))
        if req:
            avg = np.asarray(req, dtype=np.float64).mean(axis=0)
            stats[name] = {
                'windows': len(req),
                'distinct_misses_per_window': round(avg[0], 3),
                'pcie_mb_per_window': round(avg[1] * BLOB_BYTES / 1e6, 3),
                'h2d_with_swaps_mb_per_window': round((avg[1] + avg[3]) * BLOB_BYTES / 1e6, 3),
                'd2h_evictions_mb_per_window': round((avg[2] + avg[3]) * BLOB_BYTES / 1e6, 3),
                'admissions_per_window': round(avg[2], 3),
                'extra_swaps_per_window': round(avg[3], 3),
                'observed_misses_per_window': round(avg[4], 3),
                'overlap_estimate_ms': round(avg[5] / 1000, 3),
            }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('profile', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('engine_log', type=Path, help='engine log from the same request sequence as the routing dump')
    parser.add_argument('--slots', type=int, required=True)
    parser.add_argument('--pinned-slots', type=int, required=True)
    parser.add_argument('--pcie', type=float, nargs=2, required=True, metavar=('WARMUP', 'STEADY'))
    parser.add_argument('--exchanges', type=int, default=96)
    parser.add_argument('--swaps', type=int, default=96)
    args = parser.parse_args()
    if not 0 <= args.pinned_slots <= args.slots <= NL * NE:
        parser.error('pinned slot count must be within the cache budget')
    if min(args.exchanges, args.swaps) < 0 or not all(0.0 <= fraction <= 1.0 for fraction in args.pcie):
        parser.error('PCIe fractions must be within 0..1 and migration limits must be nonnegative')
    rows = json.loads(args.report.read_text())['arms']
    capture = next(row for row in rows if row['arm'] == 'route-trace')
    reported = [tuple(map(int, match)) for match in re.findall(
        r'decode expert cache hit rate:.*?\((\d+) hits / \d+ lookups\);.*?of all (\d+) routed\)',
        args.engine_log.read_text())]
    if len(reported) != len(CASES):
        parser.error(f'expected {len(CASES)} request summaries, found {len(reported)}')
    try:
        cases, alignment = align_windows(list(load_windows(args.trace)), reported,
                                         [capture[name]['verify_rounds'] for name in CASES])
    except ValueError as error:
        parser.error(str(error))
    profile = load_profile(args.profile, args.slots)
    if len(profile) != args.slots or np.any(profile[:, 0] >= NL) or np.any(profile[:, 1] >= NE):
        parser.error('expert profile does not cover the requested Gyro-M cache budget')
    base = CachePolicy()
    policies = {
        'current': base,
        'faster-decay': replace(base, decay=0.5),
        'slower-decay': replace(base, decay=0.85),
        'admit-easier': replace(base, fetch_margin=0.25),
        'admit-harder': replace(base, fetch_min=2.0, fetch_margin=1.0),
        'distinct-use': replace(base, distinct=True),
        'distinct-use-faster-decay': replace(base, distinct=True, decay=0.5),
    }
    result = {name: simulate(cases, profile, args.pinned_slots, args.pcie,
                             policy, args.exchanges, args.swaps)
              for name, policy in policies.items()}
    print(json.dumps({'alignment': alignment, 'policies': result}, indent=2))


if __name__ == '__main__':
    main()
