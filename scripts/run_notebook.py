"""Run the current pipeline of data-science.ipynb headlessly (no Jupyter needed).

Usage (from the project root):
    .venv/Scripts/python.exe scripts/run_notebook.py [--until "# v12"] [--copy submission_v12.csv]

Runs the data-loading cell, then every code cell from the "# v11" markdown header to the end
(or up to the markdown header given by --until). Skips the kagglehub / Colab cells and old experiments.
Outputs go to exp_output/run_<stamp>/ so earlier submission files are never overwritten;
--copy moves the named submission into exp_output/ afterwards. OOF caches stay in exp_output/oof_<VERSION>/.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default='# v11', help='markdown header where the pipeline starts')
    ap.add_argument('--until', default=None, help='markdown header to stop before (exclusive)')
    ap.add_argument('--copy', action='append', default=[], help='submission file to copy into exp_output/')
    ap.add_argument('--run-dir', default=None)
    args = ap.parse_args()

    os.chdir(ROOT)
    cells = json.loads((ROOT / 'data-science.ipynb').read_text(encoding='utf-8'))['cells']
    text = lambda c: ''.join(c['source'])
    data_idx = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code' and 'WORK_DIR =' in text(c))
    start = next(i for i, c in enumerate(cells) if c['cell_type'] == 'markdown' and text(c).startswith(args.start))
    stop = len(cells)
    if args.until:
        stop = next(i for i, c in enumerate(cells) if c['cell_type'] == 'markdown' and text(c).startswith(args.until))
    run = [data_idx] + [i for i in range(start, stop) if cells[i]['cell_type'] == 'code']

    run_dir = Path(args.run_dir or ROOT / 'exp_output' / f'run_{time.strftime("%Y%m%d_%H%M%S")}')
    run_dir.mkdir(parents=True, exist_ok=True)
    G = {'__name__': '__main__'}
    for i in run:
        src = text(cells[i])
        title = src.split('\n')[0][:60]
        t0 = time.time()
        print(f'\n===== cell {i}: {title}', flush=True)
        exec(compile(src, f'<cell {i}>', 'exec'), G)
        if 'OUT_DIR' in G and Path(G['OUT_DIR']) != run_dir:
            G['OUT_DIR'] = run_dir          # never overwrite files in exp_output/ directly
        print(f'===== cell {i} done in {time.time() - t0:.0f}s', flush=True)

    for name in args.copy:
        src = run_dir / name
        if not src.exists():
            sys.exit(f'missing output {src}')
        shutil.copy2(src, ROOT / 'exp_output' / name)
        print(f'copied {name} -> exp_output/')


if __name__ == '__main__':
    main()
