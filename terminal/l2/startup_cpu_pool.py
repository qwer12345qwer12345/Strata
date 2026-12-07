"""Compare worker counts and the Linux hardware wait before the public API starts."""

import bisect
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path

from l2.runtime_config import set_options
from l2.startup_ablation import serve_trial, trial_config
from l2.startup_patch_review import publish
from l2.startup_rapl import SAMPLES


ARMS = (
    ('15-pause', 15, '0'),
    ('19-pause', 19, '0'),
    ('23-pause', 23, '0'),
    ('23-umwait', 23, '100000'),
)
WORKLOADS = (
    ('warmup', 'Explain transaction isolation in one short paragraph.', 48),
    ('decode', 'Implement at least 50 distinct Python test cases for replaying a journal after interrupted writes. '
               'Give every setup, assertion, and cleanup. Continue the code through the output limit.', 768),
)

PREFILL_RECORDS = tuple(
    f'Journal {i}: shard {i % 29} wrote record {i * 421 + 31} at epoch {i * 73 + 11} and committed page {i * 17 + 51}. '
    f'Recovery checked sequence {i * 223 + 1} against durable offset {i * 509 + 21}.'
    for i in range(170)
)


def configured_trials(settings):
    counts = settings.get('worker_counts')
    if counts is None:
        return [(name, workers, wait, {}, {}) for name, workers, wait in ARMS], WORKLOADS
    if not counts or any(type(n) is not int or n <= 0 for n in counts) or len(set(counts)) != len(counts):
        raise ValueError('worker_counts must contain distinct positive integers')
    baseline = counts[0]
    compare_ple = settings.get('compare_ple_mmap')
    compare_cpu = settings.get('compare_prefill_cpu')
    base_env = {'STRATA_PREFILL_CPU_SHARE': '0'} if compare_cpu else {}
    base_args = {'--ple-io': 'direct'} if compare_ple else {}
    trials = [(f'{n}-pause', n, '0', base_env, base_args) for n in counts]
    if compare_ple:
        trials.append((f'{baseline}-ple-mmap', baseline, '0', base_env, {'--ple-io': 'mmap'}))
    if compare_cpu:
        trials.append((f'{baseline}-prefill-cpu', baseline, '0', {'STRATA_PREFILL_CPU_SHARE': 'auto'}, base_args))
    if len(trials) == len(counts):
        return trials, WORKLOADS
    question = '\nExplain how to check consistency in these journal entries in one sentence.'
    prompts = tuple((name, '\n'.join(PREFILL_RECORDS[start:stop]) + question, 48)
                    for name, start, stop in (('prefill_short', 0, 13), ('prefill_long', 13, len(PREFILL_RECORDS))))
    return trials, (WORKLOADS[0], *prompts, WORKLOADS[1])


def energy_at(times, energy, point):
    right = bisect.bisect_left(times, point)
    if right < len(times) and times[right] == point:
        return energy[right]
    if right == 0 or right >= len(times) or times[right] - times[right - 1] > 500_000_000:
        return None
    fraction = (point - times[right - 1]) / (times[right] - times[right - 1])
    return energy[right - 1] + fraction * (energy[right] - energy[right - 1])


def measure_energy(start, end, tokens, path=SAMPLES):
    if end <= start or tokens <= 0:
        return None
    deadline = time.monotonic() + 0.4
    while True:
        try:
            data = path.read_text(encoding='ascii')
            # The collector may be in the middle of appending the final sample.
            rows = [tuple(map(int, row.split())) for row in data.split('\n')[:-1]]
            times, energy = zip(*rows) if rows else ((), ())
        except (OSError, UnicodeError, ValueError):
            return None
        if times and times[-1] >= end:
            break
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.06)
    before, after = (energy_at(times, energy, t) for t in (start, end))
    if before is None or after is None or after < before:
        return None
    joules = (after - before) / 1e6
    return {'joules': round(joules, 3), 'average_watts': round(joules / ((end-start) / 1e9), 3),
            'joules_per_output_token': round(joules / tokens, 5)}


def decode_pool_timing(log):
    snapshots = re.findall(r'^strata diag-pool \(decode-(start|end)\): (.*)$', log, re.M)
    if len(snapshots) < 2 or [row[0] for row in snapshots[-2:]] != ['start', 'end']:
        return None
    first, last = [dict(re.findall(r'(\w+) ([\d.]+)', line)) for _, line in snapshots[-2:]]
    fields = ('calls', 'experts', 'run_ms', 'wp_before_ms', 'wp_after_ms', 'worker_busy_ms',
              'host_busy_ms', 'worker_wake_ms', 'worker_dep_wait_ms', 'host_dep_wait_ms')
    if any(field not in first or field not in last for field in fields):
        return None
    timing = {field: round(float(last[field]) - float(first[field]), 3) for field in fields}
    busy = timing['worker_busy_ms'] + timing['host_busy_ms']
    dependent = timing['worker_dep_wait_ms'] + timing['host_dep_wait_ms']
    timing['aggregate_task_ms_excluding_dep_wait'] = round(max(0, busy - dependent), 3)
    return timing


def run_suite(root, cfg, directory, settings):
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory / 'startup-cpu-pool-latest.json'
    series = settings.get('series', 1)
    try:
        previous = json.loads(path.read_text())
        if previous.get('series') == series and previous.get('status') in ('measured', 'partial'):
            print(f'Strata 开机 CPU 测评已有报告 {path}，继续启动正式服务。', flush=True)
            return
    except (OSError, ValueError):
        pass
    fraction = settings.get('pcie_frac', '0.35')
    slots = int(settings['expert_slots'])
    budget = int(settings.get('budget_s', 420))
    report = {'suite': 'looped-headless-cpu-pool-v1', 'series': series, 'status': 'running',
              'pcie_frac': fraction, 'expert_slots': slots, 'runs': []}
    deadline = time.monotonic() + budget
    print('Strata 开机 CPU 测评开始，测评结束后开放正式 API。', flush=True)
    try:
        trials, workloads = configured_trials(settings)
        with Path(cfg['exe']).open('rb') as engine:
            report['engine_sha256'] = hashlib.file_digest(engine, 'sha256').hexdigest()
        seed_path = Path(cfg['args'][cfg['args'].index('--expert-profile') + 1])
        with tempfile.TemporaryDirectory(prefix='cpu-pool-', dir=directory) as tmp:
            work = Path(tmp)
            seed = work / 'experts.bin'
            seed.write_bytes(seed_path.read_bytes())
            report['expert_profile_sha256'] = hashlib.sha256(seed.read_bytes()).hexdigest()
            for name, workers, wait, extra_env, extra_args in trials:
                if time.monotonic() >= deadline:
                    break
                folder = work / name
                folder.mkdir()
                row = {'arm': name, 'workers': workers, 'umwait_cycles': int(wait), 'status': 'failed',
                       'environment_overrides': extra_env, 'argument_overrides': extra_args}
                report['runs'].append(row)
                try:
                    trial = trial_config(cfg, folder, seed, 'STRATA_POOL_UMWAIT', wait)
                    trial['env'].update(STRATA_LOOP_STEP_TIMING='0', STRATA_DIAG_POOL='1', STRATA_POOL_UMWAIT_C02='0',
                                        STRATA_POOL_UMWAIT_ESC='0')
                    trial['env'].update(extra_env)
                    args = {'--pool-workers': workers, '--pcie-frac': fraction, '--expert-cache': slots,
                            '--conversation-spill-dir': str(folder / 'spill'), '--conversation-spill-mib': 0,
                            **extra_args}
                    for key in ('args', 'user_args'):
                        trial[key] = set_options(trial[key], args)
                    if trial.get('vision'):
                        trial['vision']['cache_parent'] = str(folder / 'vision')
                    print(f'Strata CPU 测评 {name} 开始。', flush=True)
                    serve_trial(root, trial, folder, min(deadline, time.monotonic() + 105), row,
                                workloads=workloads, measure_request=measure_energy)
                    text = Path(trial['log']).read_text(errors='replace')
                    if wait != '0' and 'parked workers wait with UMWAIT' not in text:
                        raise RuntimeError('worker UMWAIT activation was not logged')
                    decode = row['decode']
                    decode['cpu_pool_breakdown'] = decode_pool_timing(text)
                    power = decode['cpu_package_energy']
                    watts = f"，CPU 封装平均 {power['average_watts']:.1f} W" if power else ''
                    print(f"Strata CPU 测评 {name}：{decode['timings']['predicted_per_second']:.1f} token/s{watts}。",
                          flush=True)
                except Exception as exc:
                    row.update(status='failed', error=str(exc))
                    print(f'Strata CPU 测评 {name} 未完成：{exc}', flush=True)
                publish(path, report)
        report['status'] = ('measured' if len(report['runs']) == len(trials) and
                            all(row['status'] == 'measured' for row in report['runs']) else 'partial')
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        raise
    except Exception as exc:
        report.update(status='partial', error=str(exc))
    finally:
        try:
            publish(path, report)
        except OSError as exc:
            print(f'Strata CPU 测评报告写入失败：{exc}', flush=True)
        print(f"Strata 开机 CPU 测评结束（{report['status']}）。报告 {path}", flush=True)
