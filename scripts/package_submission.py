"""Package code, configs and selected saved evidence without running experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Output already exists; choose a new filename')
    repo = Path(__file__).resolve().parents[1]
    roots = ['README.md', 'environment.yml', 'pyproject.toml', 'Makefile', '.gitignore',
             'lab1', 'rob498', 'scripts', 'docs', 'configs', 'evidence']
    allowed = {'.py', '.md', '.txt', '.yml', '.yaml', '.toml', '.json', '.csv',
               '.sbatch', '.sh', '.png', '.pdf'}
    files = []
    for name in roots:
        root = repo / name
        candidates = root.rglob('*') if root.is_dir() else [root]
        for path in candidates:
            if not path.is_file() or path.is_symlink():
                continue
            if any(part in {'__pycache__', '.pytest_cache', '.git'} for part in path.parts):
                continue
            if path.suffix in allowed or path.name in {'Makefile', '.gitignore'}:
                files.append(path)
    files = sorted(set(files))
    required = ['README.md', 'environment.yml', 'pyproject.toml',
                'lab1/part_b.py', 'lab1/splatting.py', 'lab1/feedforward.py',
                'lab1/part_e.py', 'lab1/downstream.py', 'configs/reported_runs.json',
                'configs/segmentation_preparation.json',
                'evidence/part_e/part_e_seed42/collision_metrics.json',
                'evidence/part_c/scannetpp_c_16views/rendering/metrics.json']
    names = {str(path.relative_to(repo)) for path in files}
    missing = set(required) - names
    if missing:
        parser.error(f'Missing required package files: {sorted(missing)}')
    records = []
    for path in files:
        data = path.read_bytes()
        records.append({'path': str(path.relative_to(repo)), 'bytes': len(data),
                        'sha256': hashlib.sha256(data).hexdigest()})
    manifest = {'scope': 'Code and saved evidence; no experiments rerun',
                'excluded': ['raw datasets', 'checkpoints', 'large NPZ/PLY clouds',
                             'environments', '.git', 'report source and final report PDF'],
                'files': records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prefix = 'ROB599-Lab1/'
    with zipfile.ZipFile(args.out, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, prefix + str(path.relative_to(repo)))
        archive.writestr(prefix + 'ARCHIVE_CONTENTS.json', json.dumps(manifest, indent=2) + '\n')
    # Archive verification only: no tests or model code are executed.
    with zipfile.ZipFile(args.out) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity verification failed')
        for record in records:
            actual = hashlib.sha256(archive.read(prefix + record['path'])).hexdigest()
            if actual != record['sha256']:
                raise ValueError(f"Archive hash mismatch: {record['path']}")
    print(f'Created {args.out.resolve()}')
    print(f'{len(files)} files; {args.out.stat().st_size / 1024**2:.2f} MiB; ZIP integrity and hashes verified.')


if __name__ == '__main__':
    main()
