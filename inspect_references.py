"""Inspect feature artifacts without unpickling or loading full arrays into RAM."""
import argparse
import csv
from pathlib import Path

import numpy as np


def inspect(directory):
    rows = []
    for path in sorted(Path(directory).glob('*.npy')):
        row = dict(file=path.name, group='sequence' if path.name.startswith('nn_') else 'rolling',
                   shape='', dtype='', bytes=path.stat().st_size, status='')
        try:
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            row.update(shape=str(array.shape), dtype=str(array.dtype), status='ok')
        except (ValueError, OSError, EOFError) as error:
            with path.open('rb') as stream:
                header = stream.read(16)
            row['status'] = f'{type(error).__name__}: {error}; header={header!r}'
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', default='references')
    parser.add_argument('--out', default='reference_inventory.csv')
    args = parser.parse_args()
    rows = inspect(args.directory)
    if not rows:
        parser.error('No .npy artifacts found')
    with open(args.out, 'w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row['file'], row['shape'], row['dtype'], row['status'])


if __name__ == '__main__':
    main()
