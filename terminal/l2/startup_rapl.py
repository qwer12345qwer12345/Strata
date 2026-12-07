"""Export cumulative CPU package energy during the headless startup benchmark."""

import time
from pathlib import Path


POWERCAP = Path('/sys/class/powercap/intel-rapl:0')
READY_FILE = Path('/run/strata/ready.json')
SAMPLES = Path('/run/strata-looped-rapl/samples.tsv')


def collect(powercap, ready, destination, seconds=450, interval=0.15):
    limit = int((powercap / 'max_energy_range_uj').read_text())
    source = powercap / 'energy_uj'
    end = time.monotonic() + seconds
    previous = int(source.read_text())
    total = 0
    with destination.open('w', encoding='ascii', buffering=1) as out:
        while not ready.exists() and time.monotonic() < end:
            current = int(source.read_text())
            total += (current - previous) % limit
            previous = current
            out.write(f'{time.monotonic_ns()}\t{total}\n')
            time.sleep(interval)


if __name__ == '__main__':
    try:
        collect(POWERCAP, READY_FILE, SAMPLES)
    except (OSError, ValueError, ZeroDivisionError) as exc:
        print(f'Strata CPU package energy unavailable: {exc}', flush=True)
