"""One opt-in headless comparison for the 64 GB Gyro-M speed profile."""

import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

from l2.runtime_config import set_options
from l2.startup_ablation import serve_trial, trial_config
from l2.startup_patch_review import WORKLOADS, digest_file, publish, vision_workloads


ARMS = (
    ('baseline', {}, {}, 'dflash2'),
    ('bf16-ple-mmap', {'--ple-io': 'mmap'}, {}, 'dflash2'),
    ('tq2-t-row-chunks-8', {}, {'STRATA_TQ_ROWCH': '8'}, 'dflash2'),
    ('tq2-t-avx2', {}, {'STRATA_TQ_AVXVNNI': '0'}, 'dflash2'),
    ('cpu-prefill-auto', {}, {'STRATA_PREFILL_CPU_SHARE': 'auto'}, 'dflash2'),
    ('mtp', {}, {}, 'mtp'),
)


def run_suite(root, cfg, directory, settings, *, arms=ARMS, workloads=WORKLOADS, suite="gyro-m-speed-v1"):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = directory / datetime.now().strftime('gyro-m-%Y%m%d-%H%M%S-%f')
    run.mkdir(mode=0o700)
    report = {'suite': suite, 'status': 'running', 'arms': []}
    args = cfg['args']
    profile_flag = '--expert-profile' if '--expert-profile' in args else '--expert-profile-save'
    source = Path(args[args.index(profile_flag) + 1]) if profile_flag in args else None
    try:
        report['engine_sha256'] = digest_file(cfg['exe'])
        with tempfile.TemporaryDirectory(prefix='seed-', dir=run) as seed_dir:
            seed = Path(seed_dir) / 'experts.bin'
            if source is not None and source.is_file():
                shutil.copyfile(source, seed)
            report['expert_profile_sha256'] = digest_file(seed) if seed.is_file() else None
            for name, args, env, drafter in arms:
                row = {'arm': name, 'drafting': drafter, 'argument_overrides': args,
                       'environment_overrides': env, 'status': 'failed'}
                report['arms'].append(row)
                print(f'Strata Gyro-M 对照 {len(report["arms"])}/{len(arms)} {name}', flush=True)
                folder = run / name
                folder.mkdir()
                trial = trial_config(cfg, folder, str(seed) if seed.is_file() else None, None, None)
                trial.update(drafting=drafter, mtp=drafter == 'mtp',
                             engine_ready_s=cfg.get('engine_ready_s', 1076))
                if drafter == 'mtp':
                    args = {**args, '--mtp': settings['mtp_dir']}
                for key in ('args', 'user_args'):
                    trial[key] = set_options(trial[key], args)
                trial['env'].update(env)
                cases = workloads
                if isinstance(trial.get('vision'), dict):
                    trial['vision']['cache_parent'] = str(folder / 'vision-cache')
                    if name == 'baseline':
                        cases += vision_workloads()[:2]
                try:
                    deadline = time.monotonic() + settings.get('arm_timeout_s', 420)
                    serve_trial(root, trial, folder, deadline, row, workloads=cases,
                                expected_drafter=drafter)
                except (OSError, RuntimeError, ValueError) as exc:
                    row['error'] = str(exc)
                finally:
                    # Persist summarized measurements and raw logs, but no runtime profile or trace.
                    (folder / 'profile.json').unlink(missing_ok=True)
                    (folder / 'spec.trace').unlink(missing_ok=True)
                    publish(run / 'report.json', report)
        report['status'] = 'measured' if all(row['status'] == 'measured' for row in report['arms']) else 'partial'
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        report.update(status='failed', error=str(exc))
    finally:
        publish(run / 'report.json', report)
        publish(directory / 'gyro-m-speed-latest.json', report)
        print(f'Strata Gyro-M 对照已结束（{report["status"]}）。记录位于 {run}', flush=True)
