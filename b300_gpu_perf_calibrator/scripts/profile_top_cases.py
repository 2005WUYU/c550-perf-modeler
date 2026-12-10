"""Profile one or more ranked cases on the device visible to this process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('report', type=Path)
    p.add_argument('--output-dir', type=Path, default=Path('build/profiler/cases'))
    p.add_argument('--physical-device', type=int, required=True)
    p.add_argument('--start-rank', type=int, default=1)
    p.add_argument('--end-rank', type=int, default=20)
    p.add_argument('--stride', type=int, default=1)
    args=p.parse_args()
    exe = Path(__file__).with_name('profile_reference.py')
    cases=json.loads(args.report.read_text())['worst_measured_cases']
    for row in cases[args.start_rank-1:args.end_rank:args.stride]:
        op, cfg=row['op_id'],row['config_id']
        if 'measurement' in row and row['measurement'].get('world_size',1)>1:
            print(f'{op} {cfg} requires distributed replay',flush=True)
            continue
        out=args.output_dir/f'{op}__{cfg}.json'
        if out.exists():
            continue
        subprocess.run([sys.executable,str(exe),'--op',op,'--config',cfg,
                        '--backend',row['primary_timing_backend'],'--physical-device',
                        str(args.physical_device),'--output',str(out)],check=True)
if __name__=='__main__':
    main()
