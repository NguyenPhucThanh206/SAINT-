"""Freeze validation users and targets from a CSV prefix before expanding training."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def create_holdout(csv_path, path, anchor_rows, fraction, seed):
    configuration = dict(anchor_rows=anchor_rows, fraction=fraction, seed=seed)
    path = Path(path)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved['metadata']))
            if metadata['config'] != configuration:
                raise ValueError('Holdout configuration differs from the saved manifest')
            return {key: saved[key] for key in saved.files if key != 'metadata'}, metadata
    columns = ['row_id', 'user_id', 'content_type_id', 'answered_correctly']
    dtypes = dict(row_id='int64', user_id='int32', content_type_id='int8', answered_correctly='int8')
    frames = []
    rows_read = 0
    for frame in pd.read_csv(csv_path, usecols=columns, dtype=dtypes, nrows=anchor_rows, chunksize=1_000_000):
        rows_read += len(frame)
        frames.append(frame.loc[frame.content_type_id == 0, ['row_id', 'user_id', 'answered_correctly']])
    if rows_read != anchor_rows:
        raise ValueError(f'Holdout requires {anchor_rows} source rows, found {rows_read}')
    questions = pd.concat(frames, ignore_index=True)
    users = np.unique(questions.user_id.to_numpy())
    count = int(len(users) * fraction)
    if not 1 <= count < len(users):
        raise ValueError('Holdout needs at least one validation user and one training user')
    selected = np.sort(np.random.RandomState(seed).choice(users, count, replace=False))
    validation = questions.loc[questions.user_id.isin(selected)].sort_values('row_id')
    arrays = dict(user_id=selected, row_id=validation.row_id.to_numpy(dtype=np.int64),
                  target=validation.answered_correctly.to_numpy(dtype=np.int8))
    if len(np.unique(arrays['row_id'])) != len(arrays['row_id']):
        raise ValueError('Duplicate source row IDs')
    digest = hashlib.sha256()
    digest.update(arrays['row_id'].tobytes())
    digest.update(arrays['target'].tobytes())
    metadata = dict(config=configuration, n_source_users=len(users), n_val_users=count,
                    n_val=len(validation), validation_signature=digest.hexdigest())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), **arrays)
    temporary.replace(path)
    return arrays, metadata


def read_with_holdout(csv_path, dtypes, nrows, anchor_rows, holdout):
    frames = []
    offset = 0
    for frame in pd.read_csv(csv_path, usecols=list(dtypes), dtype=dtypes,
                             nrows=nrows or None, chunksize=1_000_000):
        positions = offset + np.arange(len(frame))
        validation_user = frame.user_id.isin(holdout['user_id']).to_numpy()
        keep = ~validation_user | (positions < anchor_rows)
        frames.append(frame.loc[keep])
        offset += len(frame)
    if nrows and offset != nrows:
        raise ValueError(f'Requested {nrows} source rows, found {offset}')
    raw = pd.concat(frames, ignore_index=True)
    selected = raw.loc[(raw.content_type_id == 0) & raw.user_id.isin(holdout['user_id'])].sort_values('row_id')
    if (not np.array_equal(selected.row_id.to_numpy(), holdout['row_id']) or
            not np.array_equal(selected.answered_correctly.to_numpy(), holdout['target'])):
        raise ValueError('CSV validation rows or labels differ from the saved holdout')
    return raw, offset - len(raw)
