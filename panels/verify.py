"""Validate the distribution and optionally check all exported panel files.

Run from the root with python panels/verify.py [--outputs].
"""
import argparse
import csv
from fnmatch import fnmatchcase
from hashlib import sha256
from pathlib import Path
import zipfile

import nbformat
import numpy as np
import pandas as pd

from panel_tools import ROOT


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_distribution():
    with (ROOT / 'panel_index.csv').open(encoding='utf-8', newline='') as stream:
        index = list(csv.DictReader(stream))
    names = {row['panel'] for row in index}
    require(len(names) == len(index) == 55, 'Expected 55 unique panel IDs')
    require(names == {p.stem for p in ROOT.glob('*.ipynb')}, 'Notebook index mismatch')
    archive = ROOT / 'resources.zip'
    digest = (ROOT / 'resources.sha256').read_text(encoding='ascii').split()[0]
    require(sha256(archive.read_bytes()).hexdigest() == digest, 'Input archive checksum mismatch')
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'Input archive is damaged')
        files = set(z.namelist())
    for item in index:
        name, group = item['panel'], item['group']
        src = item['primary_input']
        require((ROOT / item['module']).is_file(), f'{name} lacks its plotting module')
        require((ROOT / src).is_file() or any(fnmatchcase(f, f'{group}/data/{src}') for f in files),
                f'{name} lacks input {src}')
        book = nbformat.read(ROOT / (name + '.ipynb'), as_version=4)
        nbformat.validate(book)
        for cell in book.cells:
            if cell.cell_type == 'code':
                compile(cell.source, name, 'exec')
    print('Verified 55 notebooks, the panel index and the input archive.')
    return names


def check_outputs(names):
    root = ROOT / 'outputs'
    def table(name, suffix=''):
        return pd.read_csv(root / name / (name + suffix + '.csv'))
    for name in sorted(names):
        folder = root / name
        for ext, signature in [('png', b'\x89PNG\r\n\x1a\n'), ('pdf', b'%PDF-')]:
            with (folder / (name + '.' + ext)).open('rb') as stream:
                require(stream.read(len(signature)) == signature, f'Invalid {name}.{ext}')
        require(not table(name).empty, f'Empty {name}.csv')
    for name, count in [('Fig2C', 100), ('Fig2D', 240)]:
        data = table(name)
        require(len(data) == count and data.protocol.eq('methods').all(), name)
        require(data.length.eq(16).all() if name == 'Fig2C' else data.episodes.eq(10_000).all(), name)
        np.testing.assert_allclose(data.graded_sigma, data.length / 4)
        np.testing.assert_allclose(data.dijkstra, 47280 / 9900, rtol=0, atol=1e-12)
    votes = table('Fig4G', '_decisions')
    require(votes.loc[votes.chosen == 1, 'destination'].tolist() == [8, 9, 2], 'Fig4G route')
    data = table('Fig6A')
    demo = data[(data.method == 'ECM') & (data.checkpoint == 10_000_000)]
    require(len(data) == 750 and len(demo) == 10, 'Fig6A record count')
    np.testing.assert_allclose(demo.steps.mean(), 17.307336998, rtol=0, atol=1e-7)
    require(demo.MAC_equivalents.eq(220_000_000).all(), 'Fig6A operation count')
    for name, x, success in [('FigS1C', 400, 98.834892), ('FigS1D', 6, 95.802182)]:
        runs = table(name)
        require(len(runs) == 190 and runs.tie_seed.eq(0).all(), name)
        rows = runs[runs.x == x]
        require(len(rows) == 10 and rows.graph_seed.nunique() == 10, name)
        np.testing.assert_allclose((100 * rows.reached / rows.reachable).mean(), success, atol=1e-6, rtol=0)
        if name == 'FigS1D':
            np.testing.assert_allclose([rows.ecm_reached.mean(), rows.dijkstra_reached.mean()],
                                       [3.920038, 3.684681], atol=1e-6, rtol=0)
    print('Verified all 55 sets of outputs and numerical checks for Figures 2, 4, 6 and S1.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs', action='store_true', help='also validate the completed notebook exports')
    flags = parser.parse_args()
    panels = check_distribution()
    if flags.outputs:
        check_outputs(panels)
