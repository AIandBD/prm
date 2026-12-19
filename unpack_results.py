"""Restore analysis inputs and, with --records, the full candidate and score data."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def assemble(folder, output):
    count = 0
    for row in (ROOT / 'SHA256SUMS').read_text().splitlines():
        expected, name = row.split('  ', 1)
        if not name.startswith(f'data/{folder}/'):
            continue
        chunk = (ROOT / name).read_bytes()
        if hashlib.sha256(chunk).hexdigest() != expected:
            raise ValueError(f'Checksum mismatch: {name}')
        output.write(chunk)
        count += 1
    if not count:
        raise ValueError(f'No parts listed for {folder}')
    output.seek(0)


def unpack_inputs():
    with tempfile.TemporaryFile(dir=ROOT) as combined:
        assemble('inputs', combined)
        with zipfile.ZipFile(combined) as inputs:
            for name in inputs.namelist():
                if not name.startswith('experiments/runs/') or '..' in Path(name).parts:
                    raise ValueError(f'Unexpected input: {name}')
                if not (ROOT / name).exists():
                    inputs.extract(name, ROOT)
    target = ROOT / 'experiments/runs/main/multiseed_outcomes.jsonl'
    if not target.exists():
        temporary = target.with_suffix('.partial')
        with gzip.open(str(target) + '.gz') as source, temporary.open('wb') as out:
            shutil.copyfileobj(source, out)
        temporary.replace(target)
    print('Analysis inputs ready in experiments/runs/')


def unpack_records():
    if not shutil.which('zstd'):
        raise SystemExit('Install the zstd command-line tool to unpack the records.')
    with (ROOT / 'records.csv').open(newline='') as inventory:
        expected = {row['file']: row for row in csv.DictReader(inventory)}
    with tempfile.TemporaryFile(dir=ROOT) as combined:
        assemble('records', combined)
        with subprocess.Popen(['zstd', '-qdc', '--long=29'], stdin=combined,
                              stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode='r|', bufsize=1024**2) as tar:
                for member in tar:
                    name = member.name
                    path = (ROOT / name).resolve()
                    if (not member.isfile() or not path.is_relative_to(ROOT)
                            or not name.startswith(('candidate_archives/', 'raw_runs/'))
                            or name not in expected):
                        raise ValueError(f'Unexpected record: {name}')
                    row = expected.pop(name)
                    if member.size != int(row['bytes']):
                        raise ValueError(f'Size mismatch: {name}')
                    if path.exists():
                        with path.open('rb') as current:
                            if hashlib.file_digest(current, 'sha256').hexdigest() != row['sha256']:
                                raise FileExistsError(f'Existing record has different content: {name}')
                        continue
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix('.partial')
                    digest = hashlib.sha256()
                    with tar.extractfile(member) as source, temporary.open('wb') as out:
                        while chunk := source.read(1024**2):
                            digest.update(chunk)
                            out.write(chunk)
                    if digest.hexdigest() != row['sha256']:
                        raise ValueError(f'Checksum mismatch: {name}')
                    temporary.replace(path)
            proc.stdout.read()
            if proc.wait() or expected:
                raise ValueError('Incomplete record archive')
    print('Verified candidate_archives/ and raw_runs/ against records.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', action='store_true', help='also unpack all candidate and score records')
    args = parser.parse_args()
    unpack_inputs()
    if args.records:
        unpack_records()
