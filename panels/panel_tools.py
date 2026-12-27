"""Portable, offline access to panel inputs, export paths and verification."""
import csv
import hashlib
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / '_extracted'
BUNDLE = ROOT / 'resources.zip'


def extract():
    """Unpack the versioned data once. Concurrent notebooks can share it."""
    expected = (ROOT / 'resources.sha256').read_text().split()[0]
    # Include the companion code so a revised module cannot reuse a stale copy.
    revision = hashlib.sha256(expected.encode())
    for module in [ROOT / 'panel_index.csv', *sorted(ROOT.glob('*.py'))]:
        revision.update(module.name.encode())
        revision.update(module.read_bytes())
    dest = CACHE / revision.hexdigest()[:16]
    if not dest.is_dir():
        if hashlib.sha256(BUNDLE.read_bytes()).hexdigest() != expected:
            raise ValueError('resources.zip failed its integrity check. Retrieve the matching release.')
        CACHE.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as temp:
            path = Path(temp)
            with ZipFile(BUNDLE) as z:
                for info in z.infolist():
                    if path.resolve() not in (path / info.filename).resolve().parents:
                        raise ValueError('Invalid source path')
                z.extractall(path)
            # Make each extracted experiment self-contained for command-line use.
            for line in (ROOT / 'panel_index.csv').read_text().splitlines()[1:]:
                panel, group, module = next(csv.reader([line]))[:3]
                if not (path / group / module).exists():
                    shutil.copyfile(ROOT / module, path / group / module)
            for name in ('graph_experiment', 'directed_experiment', 'directed_original', 'paired_experiment'):
                src = ROOT / (name + '.py')
                if src.is_file():
                    shutil.copyfile(src, path / 'graphs' / src.name)
            try:
                path.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    return dest


def prepare(panel):
    with (ROOT / 'panel_index.csv').open(encoding='utf-8', newline='') as f:
        entry = next(row for row in csv.DictReader(f) if row['panel'] == panel)
    group = extract() / entry['group']
    out = ROOT / 'outputs' / panel
    out.mkdir(parents=True, exist_ok=True)
    return group / 'data', out


def check(panel, out, numerical=True):
    """Check that the requested panel exported, independently of other figures."""
    pdf = (out / (panel + '.pdf')).read_bytes()
    png = (out / (panel + '.png')).read_bytes()
    assert pdf.startswith(b'%PDF-') and b'%%EOF' in pdf[-1024:]
    assert png.startswith(b'\x89PNG\r\n\x1a\n') and b'IEND' in png[-32:]
    if numerical:
        with (out / (panel + '.csv')).open(encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            fields = next(reader)
            n = 0
            for row in reader:
                assert len(row) == len(fields)
                n += 1
        assert n > 0
        print(f'{n:,} table rows. Columns: {", ".join(fields[:8])}')
    print(f'Files in outputs/{panel}/')


if __name__ == '__main__':
    print(extract())
