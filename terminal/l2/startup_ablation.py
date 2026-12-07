"""Flip each PR switch from its production value before binding the public API."""
import copy
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from l2.runtime_config import set_options
from l2.startup_benchmark import run_case


SWITCHES = (
    ('pr6-k8v4-tc', 'STRATA_ATTN_DECODE_TC', '1'),
    ('pr7-tq-f16', 'STRATA_PF_FUSED_TQ_F16', '1'),
    ('pr8-adapt-fetch', 'STRATA_ADAPT_FETCH', '2'),
    ('pr9-hc-persist', 'STRATA_HC_PERSIST', '1'),
)
OUTPUT_TOKENS = 320
PROMPT = '\n'.join(
    f'Incident {i}: service {service} received duplicate abort messages during restart. '
    f'The restored checkpoint was {i * 17} events behind the durable log.'
    for i, service in enumerate(('billing', 'search', 'queue', 'storage') * 12, 1)
) + ('\nWrite a detailed incident review and propose a Python replay algorithm. '
     'Include tradeoffs, failure modes, pseudocode, and a numbered test plan with 20 distinct cases.')
WINDOW = re.compile(r'strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window')


def headless_boot(cmdline=Path('/proc/cmdline')):
    return 'systemd.unit=strata.target' in cmdline.read_text().split()


def meminfo():
    return {key: int(value) // 1024 for key, value in
            re.findall(r'^(\w+):\s+(\d+) kB', Path('/proc/meminfo').read_text(), re.M)}


def trial_config(cfg, folder, seed, switch, trial_value):
    trial = copy.deepcopy(cfg)
    for k in ('slot_save_path', 'startup_benchmark', 'l2_backend_port', 'l2_disk_budget_mib', 'startup_pr_ablation'):
        trial.pop(k, None)
    for k in ('args', 'user_args'):
        args = trial.get(k, []).copy()
        for flag in ('--expert-profile', '--expert-profile-save'):
            while flag in args:
                pos = args.index(flag)
                del args[pos:pos + 2]
        overrides = {'--conversation-spill-dir': folder / 'spill'}
        if seed:
            overrides['--expert-profile'] = seed
        trial[k] = set_options(args, overrides)
    trial.update(host='127.0.0.1', port=0, offline=True, api_key='', log=str(folder / 'engine.log'), engine_ready_s=85)
    trial['env'].update(STRATA_DRAFT_LOG='1', STRATA_DECODE_TIMING='1')
    if switch:
        trial['env'][switch] = trial_value
    return trial


def stop_trial(proc):
    if proc.poll() is not None:
        return
    # The HTTP server gives the engine its own process group.
    children = []
    try:
        for path in Path(f'/proc/{proc.pid}/task').glob('*/children'):
            for child in path.read_text().split():
                try:
                    children.append(os.pidfd_open(int(child)))
                except ProcessLookupError:
                    continue
    except FileNotFoundError:
        pass
    try:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=4)
        for handle in children:
            try:
                signal.pidfd_send_signal(handle, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        for handle in children:
            os.close(handle)


def attach_window_latency(trace, cases, result):
    """Summarize wall time by draft source and exact width once engine stdio is flushed."""
    requests = []
    with trace.open('rb') as f:
        for line in f:
            if line.startswith(b'# request '):
                requests.append((int(line.split()[3]), {}, []))
            elif requests and line.startswith(b'R '):
                fields = line.split(b'|', 1)[0].split()
                if len(fields) < 6:
                    continue
                _, _, width, accepted, lookup, ms, *_ = fields
                if len(fields) >= 9:
                    requests[-1][2].append(int(fields[8]))
                key = ('suffix' if lookup == b'1' else 'neural', int(width))
                requests[-1][1].setdefault(key, []).append((float(ms), int(accepted)))

    # Match requests in order, and use a prompt-length check to avoid attributing a
    # trace from an unexpected retry to another case.
    if len(requests) != len(cases):
        return
    for name, (prompt_n, sample, deferrals) in zip(cases, requests):
        row = result[name]
        if row['timings'].get('prompt_n') != prompt_n:
            continue
        summary = {}
        for (source, width), entries in sorted(sample.items()):
            times = sorted(ms for ms, _ in entries)
            n = len(times)
            summary.setdefault(source, {})[str(width)] = {
                'rounds': n,
                'accepted_drafts': sum(accepted for _, accepted in entries),
                **{f'p{p}_ms': times[math.ceil(n * p / 100) - 1] for p in (50, 95, 99)},
            }
        row['window_latency_ms_by_source_width'] = summary
        if deferrals:
            row['dflash2_deferred_windows'] = {
                'lookup_only': deferrals.count(1),
                'neural_fallback': deferrals.count(2),
            }


def probe_archive(opener, endpoint, timeout):
    body = json.dumps({'filename': 'signal2-probe.bin', 'wait_for_ram': False}).encode()
    request = urllib.request.Request(endpoint + '/slots/0?action=saveinc', data=body,
                                     headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    available = meminfo()['MemAvailable']
    try:
        with opener.open(request, timeout=timeout) as reply:
            status, data = reply.status, json.load(reply)
    except urllib.error.HTTPError as reply:
        with reply:
            status, data = reply.code, json.load(reply)
    error = data.get('error', {})
    if not isinstance(error, dict):
        error = {}
    return {'status': status, 'elapsed_ms': round((time.monotonic() - start) * 1000, 1),
            'available_mib_before': available, 'bytes_written': data.get('n_written'),
            'error_kind': error.get('kind'),
            'save_required_mib': [int(value) for value in re.findall(
                r'(\d+) MiB', error.get('message', ''))] if error.get('kind') == 'memory' else []}


def serve_trial(root, trial, folder, end, result, *, workloads=None, archive_probe=False,
                expected_drafter="dflash2", measure_request=None, trace_windows=True, launcher_prefix=(), request_timeout_s=80,
                archive_after_case=None):
    profile = folder / 'profile.json'
    trace = folder / 'spec.trace'
    finished_cases = []
    if workloads and trace_windows:
        trial['env']['STRATA_SPEC_TRACE'] = str(trace)
    else:
        trial['env']['STRATA_SPEC_TRACE'] = ''
    if archive_probe:
        archive = folder / 'archive'
        archive.mkdir()
        trial['slot_save_path'] = str(archive)
    profile.write_text(json.dumps(trial))
    ready = folder / 'ready.json'
    log = Path(trial['log'])
    env = {k: v for k, v in os.environ.items() if k != 'STRATA_API_KEY'}
    env.update(STRATA_NO_ACQUIRE='1', STRATA_RUNTIME_DIR=str(folder / 'runtime'))
    mem = meminfo()
    initial_swap = mem['SwapTotal'] - mem['SwapFree']
    result['memory'] = {'min_available_mib': mem['MemAvailable'], 'max_new_swap_mib': 0}
    stop = threading.Event()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (folder / 'server.log').open('wb') as server_log:
        proc = subprocess.Popen([*launcher_prefix, sys.executable, str(root / 'strata.py'), 'serve', '--profile', str(profile),
                                 '--ready-file', str(ready), '--shutdown-timeout', '6'],
                                cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=server_log,
                                stderr=subprocess.STDOUT, start_new_session=True)

        def watch():
            while not stop.wait(0.5):
                sample = meminfo()
                memory = result['memory']
                memory['min_available_mib'] = min(memory['min_available_mib'], sample['MemAvailable'])
                memory['max_new_swap_mib'] = max(memory['max_new_swap_mib'],
                                                 sample['SwapTotal'] - sample['SwapFree'] - initial_swap)
                # Record RAM and swap for interpreting the latency; only time limits stop a trial.
                if time.monotonic() >= end:
                    result['limit_hit'] = 'time'
                    proc.send_signal(signal.SIGINT)
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            while not ready.exists():
                if proc.poll() is not None:
                    raise RuntimeError(f'engine exited before readiness ({proc.returncode})')
                if time.monotonic() >= end or result.get('limit_hit'):
                    raise TimeoutError('trial did not reach readiness within its budget')
                time.sleep(0.2)
            data = json.loads(ready.read_text())
            port = data.get('bound_port')
            if (data.get('pid') != proc.pid or data.get('api_state') != 'ready' or data.get('model_state') != 'ready' or
                    data.get('bound_host') != '127.0.0.1' or type(port) is not int or not 1 <= port <= 65535):
                raise RuntimeError('invalid loopback readiness record')
            startup = log.read_text(errors='replace')
            marker = {'dflash2': 'DFlash2 drafter on', 'mtp': 'strata mtp: draft layer loaded'}[expected_drafter]
            if not re.search(r'resident RAM mode:[^\n]*page-locked', startup) or marker not in startup:
                raise RuntimeError(f'trial did not reach resident RAM + {expected_drafter} mode')
            result['resources'] = [line for line in startup.splitlines() if any(
                marker in line for marker in ('expert cache auto:', 'resident RAM mode:', 'STRATA_ADAPT_FETCH=2:',
                                              'Q8_0 persistent read residency checked', 'prompt chunk auto:',
                                              'warmed the BF16 and FP16 GEMM libraries', '#4870 mid-coverage expert cache',
                                              'after the expert cache was written',
                                              'MiB of VRAM free with everything loaded'))]
            endpoint = f'http://127.0.0.1:{port}'
            default_cases = (
                ('warmup', 'Explain database transaction isolation in a short paragraph.', 40),
                ('timed', PROMPT, OUTPUT_TOKENS),
            )
            for name, prompt, tokens in workloads or default_cases:
                remaining = end - time.monotonic()
                if remaining <= 0 or result.get('limit_hit'):
                    raise TimeoutError('trial exceeded its budget')
                offset = log.stat().st_size
                started_ns = time.monotonic_ns() if measure_request else None
                row = run_case(endpoint, name, prompt, tokens, log, min(request_timeout_s if workloads else 45, remaining), open_request=opener.open)
                if measure_request:
                    row['cpu_package_energy'] = measure_request(started_ns, time.monotonic_ns(), row['timings']['predicted_n'])
                wait_until = min(end, time.monotonic() + 1.0)
                while True:
                    with log.open('rb') as f:
                        f.seek(offset)
                        detail = f.read().decode(errors='replace')
                    reads = re.findall(r'(\d+) blob reads from the file', detail)
                    suffix = re.search(r'suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted', detail)
                    if (reads and (not workloads or suffix)) or time.monotonic() >= wait_until:
                        break
                    time.sleep(0.03)
                match = WINDOW.search(detail)
                ple_avg = re.search(r'PLE this request:.*?avg_read=(\d+) us', detail)
                if ple_avg:
                    row['ple_avg_read_us'] = int(ple_avg.group(1))
                if match:
                    row.update(verify_rounds=int(match[1]), verify_width_mean=float(match[2]),
                               tokens_per_round=float(match[3]), ms_per_round=float(match[4]))
                    # Keep the engine's existing breakdown. "GPU-reach wait" includes scheduling
                    # and synchronization, so it must not be reported as the isolated kernel time.
                    timing_line = detail[match.start():].splitlines()[0]
                    row['decode_timing'] = timing_line
                    for field, pattern in (
                        ('cpu_expert_ms_per_round', r'CPU ([\d.]+)\]'),
                        ('gpu_reach_wait_ms_per_round', r'GPU-reach wait ([\d.]+)'),
                    ):
                        component = re.search(pattern, timing_line)
                        if component:
                            row[field] = float(component[1])
                hit = re.search(r'decode expert cache hit rate: ([\d.]+)%', detail)
                if hit:
                    row['vram_hit_pct'] = float(hit[1])
                row['expert_file_reads'] = max(map(int, reads)) if reads else None
                ple = re.search(r'PLE this request: mode=(\w+) rows=(\d+) cache_hits=(\d+).*?disk_reads=(\d+).*?blocked=([\d.]+) ms', detail)
                if ple:
                    row['ple_io'] = {'mode': ple[1], 'rows': int(ple[2]), 'cache_hits': int(ple[3]),
                                     'disk_reads': int(ple[4]), 'blocked_ms': float(ple[5])}
                if suffix:
                    row['suffix_draft'] = dict(zip(('windows', 'accepted', 'offered'), map(int, suffix.groups())))
                history = re.findall(r'strata QSA history: source=(\w+) layers=(\d+) window=(\d+) '
                                     r'queries=(\d+) history=(\d+) reused=(\d+) older=(\d+) older_reused=(\d+)', detail)
                if history:
                    keys = ('layers', 'window', 'queries', 'history', 'reused', 'older', 'older_reused')
                    row['qsa_history'] = {source: dict(zip(keys, map(int, counts))) for source, *counts in history}
                if workloads:
                    row['ple_read_ms'] = [float(ms) for ms in re.findall(r'PLE ([\d.]+) ms', detail)]
                    row['activation'] = [line for line in detail.splitlines()
                                         if any(tag in line for tag in (
                                             'wide context bridge active', 'paired-row GU enabled',
                                             'lossless BF16 PLE raw upload', 'prefill timing:',
                                             'CPU share is off', 'strata serve: lookup chain:',
                                             'VISION_LEASE state=', 'strata serve: slot', 'TQ Ampere'))][-24:]
                result[name] = row
                finished_cases.append(name)
                if archive_probe and name == archive_after_case:
                    result['archive_initial_save'] = probe_archive(opener, endpoint, min(end-time.monotonic(), 180))
                if workloads:
                    if row['expert_file_reads'] != 0:
                        raise RuntimeError(f'{name}: zero expert file reads could not be confirmed')
                    row['decode_comparable'] = (
                        name != 'warmup' and not name.startswith('image_') and
                        row['timings']['predicted_n'] >= tokens * 0.75
                    )
                    # A natural stop still yields a valid first-content and prefix measurement.
                    # Do not discard other cases, or compare short decodes as long ones.
            if result.get('limit_hit'):
                raise TimeoutError('trial exceeded its time budget')
            if archive_probe:
                remaining = end - time.monotonic()
                if remaining > 0:
                    result['archive_save'] = probe_archive(opener, endpoint, min(remaining, 180))
            if not workloads and (row['expert_file_reads'] != 0 or row['timings']['predicted_n'] < OUTPUT_TOKENS * 0.75):
                raise RuntimeError('timed output was too short or zero expert file reads could not be confirmed')
            result['status'] = 'measured'
        finally:
            stop.set()
            watcher.join(timeout=1)
            stop_trial(proc)
            if log.is_file():
                text = log.read_text(errors='replace')
                errors = re.findall(r'native ERR ([^\r\n]+)', text)
                if errors:
                    result['native_error'] = errors[-1][:512]
                free = re.findall(r'capturing the \d+-token window \((\d+) MiB of VRAM free\)', text)
                if free:
                    result['min_pre_capture_vram_free_mib'] = min(map(int, free))
            if workloads and trace_windows and trace.is_file():
                try:
                    attach_window_latency(trace, finished_cases, result)
                except (OSError, ValueError) as exc:
                    result['window_trace_error'] = type(exc).__name__


def run_at_boot(root, cfg, directory, settings, scratch_parent):
    """A diagnostic failure is recorded before the normal service starts."""
    if not headless_boot():
        return
    if settings.get('mode') == 'cpu-pool':
        from l2.startup_cpu_pool import run_suite
        try:
            return run_suite(root, cfg, directory, settings)
        except Exception as exc:
            print(f'Strata 开机 CPU 测评无法启动（{exc}），继续启动正式服务。', flush=True)
            return
    if settings.get('mode') == 'gyro-m-speed':
        if 'strata.bench=gyro-m' in Path('/proc/cmdline').read_text().split():
            from l2.startup_gyro_m import run_suite
            return run_suite(root, cfg, directory, settings)
        return
    if settings.get('mode') == 'patch-review':
        from l2.startup_patch_review import run_suite
        return run_suite(root, cfg, directory, settings)
    report = {'suite': 'startup-pr-ablation-v2', 'status': 'incomplete', 'runs': []}
    destination = directory / 'startup-pr-ablation-latest.json'
    try:
        deadline = time.monotonic() + int(settings.get('budget_s', 330))
        args = cfg['args']
        profile = Path(args[args.index('--expert-profile') + 1])
        with Path(cfg['exe']).open('rb') as f:
            report['engine_sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
        report['fixed_environment'] = {key: cfg['env'].get(key) for key in
                                       ('STRATA_ROUTE_TAIL_SKIP', 'STRATA_ROUTE_PRIOR', 'STRATA_TQ_AMPERE_ROWS')}
        report['baseline_switches'] = {key: cfg['env'].get(key) for _, key, _ in SWITCHES}
        print('Strata 开机 PR 消融开始，正式 API 将在测试后开放。', flush=True)
        with tempfile.TemporaryDirectory(prefix='pr-ablation-', dir=scratch_parent) as temp:
            scratch = Path(temp)
            seed = scratch / 'profile.bin'
            seed.write_bytes(profile.read_bytes())
            report['expert_profile_sha256'] = hashlib.sha256(seed.read_bytes()).hexdigest()
            for name, switch, enabled_value in (('baseline', None, None), *SWITCHES):
                if time.monotonic() >= deadline:
                    break
                result = {'arm': name, 'switch': switch, 'status': 'failed'}
                report['runs'].append(result)
                trial_value = None
                label = '生产基线'
                if switch:
                    production_value = report['baseline_switches'][switch]
                    if production_value not in ('0', enabled_value):
                        result.update(status='skipped', error='production must explicitly select 0 or the tested enabled value')
                        continue
                    trial_value = enabled_value if production_value == '0' else '0'
                    result.update(production_value=production_value, trial_value=trial_value)
                    label = f'{name}（{switch}: {production_value} → {trial_value}）'
                print(f'Strata PR 消融 {label} 开始。', flush=True)
                folder = scratch / name
                folder.mkdir()
                try:
                    serve_trial(root, trial_config(cfg, folder, seed, switch, trial_value), folder,
                                min(deadline, time.monotonic() + 85), result)
                    row = result['timed']
                    timing = row['timings']
                    if switch:
                        baseline = report['runs'][0]['timed']['timings']
                        result['delta_vs_production'] = {
                            k: round(timing[k] - baseline[k], 3) for k in ('prompt_ms', 'predicted_per_second')
                        }
                    rounds = ''
                    if 'ms_per_round' in row:
                        rounds = f"（每窗口 {row['ms_per_round']:.2f} ms，产出 {row['tokens_per_round']:.2f} token）"
                    print(f"Strata PR 消融 {label}：预填充 {timing['prompt_ms']:.0f} ms，"
                          f"解码 {timing['predicted_per_second']:.1f} token/s{rounds}。", flush=True)
                except Exception as exc:
                    result['error'] = str(exc)
                    print(f'Strata PR 消融 {label}：{exc}', flush=True)
                    if name == 'baseline':
                        break
        if len(report['runs']) == 1 + len(SWITCHES) and all(r['status'] == 'measured' for r in report['runs']):
            report['status'] = 'measured'
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        raise
    except Exception as exc:
        report['error'] = str(exc)
        print(f'Strata 开机 PR 消融中止：{exc}', flush=True)
    finally:
        try:
            with tempfile.NamedTemporaryFile('w', dir=directory, encoding='utf-8', delete=False) as f:
                temp = Path(f.name)
                try:
                    json.dump(report, f, ensure_ascii=False, indent=2)
                    f.close()
                    os.replace(temp, destination)
                finally:
                    temp.unlink(missing_ok=True)
        except OSError as exc:
            print(f'Strata PR 消融报告写入失败：{exc}', flush=True)
        continuation = '，继续启动正式服务' if report['status'] != 'interrupted' else ''
        print(f"Strata 开机 PR 消融结束（{report['status']}）{continuation}。报告：{destination}", flush=True)
