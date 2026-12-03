"""Compare every ordered CUDA dispatch record to Patch 1's actual CPU trace."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

REFERENCE = {'already_visible': 'already_visible', 'before_reserve': 'write_in_progress',
             'before_ready': 'write_in_progress', 'due_at_101': 'due_at_101'}
COSTS = (0, 20, 200)
TRIALS = 8


def verify(cpu_path, gpu_path):
    expected = defaultdict(list)
    for line in cpu_path.read_text().splitlines():
        case, _, record = line.partition(' ')
        if case in REFERENCE.values():
            expected[case].append(record)
    if set(expected) != set(REFERENCE.values()):
        raise ValueError('Incomplete CPU reference')

    dispatches = defaultdict(list)
    live = {}
    for line in gpu_path.read_text().splitlines():
        if line.startswith('TRACE '):
            _, trial, cost, case, record = line.split(' ', 4)
            dispatches[int(trial), int(cost), case].append(record)
        elif line.startswith('LIVE '):
            trial, cost, overlap, *raw = line.split()[1:]
            key = int(trial), int(cost), overlap
            if key in live or len(raw) != 10:
                raise ValueError('Duplicate or malformed live-clock result')
            live[key] = list(map(int, raw))

    pairs = {(trial, cost) for trial in range(TRIALS) for cost in COSTS}
    if (set(live) != {(*pair, overlap) for pair in pairs for overlap in ('full', 'partial')} or
            set(dispatches) != {(*pair, case) for pair in pairs for case in REFERENCE}):
        raise ValueError('Missing or unexpected GPU test case')
    for (trial, cost, case), got in dispatches.items():
        want = expected[REFERENCE[case]]
        if got != want:
            raise ValueError(f'Trial {trial}, {cost} us, {case}\nCPU {want}\nGPU {got}')
    print(f'{len(dispatches)} deadline replays matched the CPU, including '
          f'{sum(map(len, dispatches.values()))} ordered dispatch records.')
    print(f'{len(live)} measured worker runs passed interrupted repayment and CTA output checks.')
    print('Medians in microseconds from the live clock test')
    print('overlap  delay_us  service_us  debt_at_finish_us  second_pause_wall_us  publish_past_target_us')
    for overlap in ('full', 'partial'):
        for cost in COSTS:
            rows = [live[trial, cost, overlap] for trial in range(TRIALS)]
            print(f'{overlap:7s} {cost:8d} {median(r[1] for r in rows)/1000:11.3f} '
                  f'{median(r[2]-r[3] for r in rows)/1000:18.3f} '
                  f'{median(r[6] for r in rows)/1000:21.3f} '
                  f'{median(r[7]-r[2] for r in rows)/1000:23.3f}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: verify_virtual_time_gpu.py CPU_TRACE GPU_OUTPUT')
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
