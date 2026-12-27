"""Execute one or all notebooks in fresh kernels and retain only their exports."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time
import nbformat
from nbclient import NotebookClient
from panel_tools import ROOT, extract


def run(panel, plain=False):
    """Use --plain for an isolated Python process without an IPython kernel."""
    import subprocess
    nb = nbformat.read(ROOT / (panel + '.ipynb'), as_version=4)
    nbformat.validate(nb)
    start = time.monotonic()
    if plain:
        cells = [c.source for c in nb.cells if c.cell_type == 'code']
        subprocess.run([sys.executable, '-c', '\n\n'.join(cells)], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL, env=dict(os.environ, MPLBACKEND='Agg'))
    else:
        NotebookClient(nb, timeout=600, kernel_name='python3',
                       resources={'metadata': {'path': str(ROOT)}}).execute()
    elapsed = time.monotonic() - start
    print(f'{panel:8s} passed  {elapsed:.2f} s', flush=True)
    return elapsed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panels', nargs='*', help='Panel names, e.g. Fig6A FigS8. Default: all.')
    parser.add_argument('--plain', action='store_true', help='Run each notebook as ordinary Python')
    args = parser.parse_args()
    with (ROOT / 'panel_index.csv').open(encoding='utf-8', newline='') as f:
        names = [entry['panel'] for entry in csv.DictReader(f)]
    selected = args.panels or names
    if not set(selected).issubset(names):
        parser.error('Unknown panel. See panel_index.csv.')
    extract()
    seconds = sum(run(name, args.plain) for name in selected)
    print(f'{len(selected)} panels passed in {seconds:.1f} s.')
