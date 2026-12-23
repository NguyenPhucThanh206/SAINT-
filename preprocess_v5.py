"""Prepare causal SAINT+ experiments with bundle splits and overlapping context."""
import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from features import TRAIN_DTYPES, NUM_EXERCISES, DIFF_K, prepare_base, build
from features_v4 import build_extra
from features_v5 import build_new, ROLLING_NAMES
from features_recency_v5 import build_recency, RECENCY_NAMES
from holdout_v5 import create_holdout, read_with_holdout
from config_v5 import data_directory, on_kaggle, prepared_directory


def validation_mask(F, fraction=0.2, seed=42, mode='temporal'):
    if not 0 < fraction < 1:
        raise ValueError('val fraction must be between 0 and 1')
    users = np.unique(F['user'])
    rng = np.random.RandomState(seed)
    if mode == 'user':
        if len(users) < 2:
            raise ValueError('User split requires at least two users')
        chosen = rng.choice(users, max(1, int(len(users) * fraction)), replace=False)
        return np.isin(F['user'], chosen)
    if mode != 'temporal':
        raise ValueError(f'Unknown split: {mode}')
    # Keep singleton histories in training. Never split a bundle across train/val.
    bundle_users = F['b_user']
    starts = np.flatnonzero(np.r_[True, bundle_users[1:] != bundle_users[:-1]])
    ends = np.r_[starts[1:], len(bundle_users)]
    mask = np.zeros(len(F['user']), dtype=bool)
    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        cut = end - min(end - start - 1, max(1, int(np.ceil((end - start) * fraction))))
        row_end = F['first_idx'][end] if end < len(bundle_users) else len(mask)
        mask[F['first_idx'][cut]:row_end] = True
    return mask


def static_features(F, train_mask, seed, folds=5):
    """Fit item statistics on train only; train rows use other users' folds.

    This prevents a training target from contributing to its own item difficulty.
    The elapsed of a bundle is usable for fitting only if its next bundle is train.
    """
    users, inverse = np.unique(F['user'], return_inverse=True)
    training_users = np.unique(inverse[train_mask])
    folds = min(folds, len(training_users))
    if folds < 2:
        raise ValueError('Need at least two training users for out-of-fold item statistics')
    assignment = np.zeros(len(users), dtype=np.int64)
    assignment[np.random.RandomState(seed).permutation(training_users)] = np.arange(len(training_users)) % folds
    row_fold = assignment[inverse]
    first = F['first_idx']
    next_is_train = np.zeros(len(first), dtype=bool)
    next_is_train[:-1] = (F['b_user'][:-1] == F['b_user'][1:]) & train_mask[first[1:]]
    elapsed_ok = train_mask & next_is_train[F['bid']]

    def fit(mask):
        q = F['ex_id'][mask]
        prior = float(F['y'][mask].mean())
        count = np.bincount(q, minlength=NUM_EXERCISES)
        correct = np.bincount(q, weights=F['y'][mask], minlength=NUM_EXERCISES)
        difficulty = np.sqrt(1 - (correct + prior * DIFF_K) / (count + DIFF_K))
        emask = mask & elapsed_ok
        ec = np.bincount(F['ex_id'][emask], minlength=NUM_EXERCISES)
        es = np.bincount(F['ex_id'][emask], weights=F['elapsed'][emask], minlength=NUM_EXERCISES)
        global_elapsed = float(F['elapsed'][emask].mean()) if emask.any() else 0.0
        qe = (es + global_elapsed * DIFF_K) / (ec + DIFF_K)
        return dict(difficulty=difficulty.astype(np.float32), q_elapsed=qe.astype(np.float32),
                    q_count=count, g_el=np.float64(global_elapsed))

    stats = fit(train_mask)
    difficulty = stats['difficulty'][F['ex_id']].copy()
    elapsed = stats['q_elapsed'][F['ex_id']].copy()
    popularity = np.log1p(stats['q_count'][F['ex_id']]) / 12
    for fold in range(folds):
        fit_stats = fit(train_mask & (row_fold != fold))
        select = train_mask & (row_fold == fold)
        q = F['ex_id'][select]
        difficulty[select] = fit_stats['difficulty'][q]
        elapsed[select] = fit_stats['q_elapsed'][q]
        popularity[select] = np.log1p(fit_stats['q_count'][q]) / 12
    return difficulty, elapsed, popularity, stats


def window_plan(F, is_val, max_len, target_len, mode='overlap'):
    """Each row is a target exactly once, with prior context reused without loss."""
    if not 1 <= target_len <= max_len <= 512:
        raise ValueError('Require 1 <= target_len <= max_len <= 512')
    if mode == 'v4':
        starts = np.flatnonzero(F['cnt'] % max_len == 0)
        ends = np.r_[starts[1:], len(F['user'])]
        plan = [(int(start), int(start), int(end), bool(is_val[start]))
                for start, end in zip(starts, ends)]
        if any(np.any(is_val[start:end] != flag) for _, start, end, flag in plan):
            raise ValueError('v4 windows require a user split; use overlap windows for temporal validation')
        return plan
    if mode != 'overlap':
        raise ValueError(f'Unknown window mode: {mode}')
    first = F['first_idx']
    ends = np.r_[first[1:], len(F['user'])]
    plan = []
    user_start = 0
    b = 0
    while b < len(first):
        start = first[b]
        if b == 0 or F['b_user'][b] != F['b_user'][b - 1]:
            user_start = start
        if ends[b] - start > max_len:
            raise ValueError('A bundle exceeds max_len; increase max_len')
        last = b + 1
        while last < len(first):
            if F['b_user'][last] != F['b_user'][b] or is_val[first[last]] != is_val[start]:
                break
            if ends[last] - start > target_len:
                break
            last += 1
        end = ends[last - 1]
        context_start = max(user_start, end - max_len)
        plan.append((context_start, start, end, bool(is_val[start])))
        b = last
    return plan


def write_windows(out_dir, F, df, is_val, max_len, target_len, storage='npz', window_mode='overlap'):
    values = dict(nn_content_id=F['ex_id'].astype(np.int32), nn_correctness=F['y'],
                  nn_elapsed=F['elapsed'], nn_lag_time=F['lag_time'], nn_part=F['part'],
                  nn_had_explanation=F['expl'],
                  nn_user_answer=(df['user_answer'].to_numpy().astype(np.int8) + 2),
                  difficulty=F['diff'], user_acc=F['user_acc'], rolling_features=F['feats'])
    plan = window_plan(F, is_val, max_len, target_len, mode=window_mode)
    for name, flag in [('train', False), ('val', True)]:
        selected = [p for p in plan if p[3] == flag]
        if not selected:
            raise ValueError(f'Empty {name} split')
        shape = (len(selected), max_len)
        specifications = {k: (shape + v.shape[1:], v.dtype) for k, v in values.items()}
        specifications.update(nn_time_min=(shape, np.float32), nn_bundle_start=(shape, np.int64),
                              target=(shape, np.int8), loss_mask=(shape, bool), row_id=(shape, np.int64),
                              user_id=((len(selected),), np.int64))
        if storage == 'npy':
            directory = out_dir / f'{name}_v5'
            directory.mkdir(parents=True, exist_ok=True)
            grids = {key: np.lib.format.open_memmap(directory / f'{key}.npy', mode='w+',
                                                   dtype=dtype, shape=dims)
                     for key, (dims, dtype) in specifications.items()}
            # New files are zero-filled by the filesystem. Initialize padding row IDs per window.
        elif storage == 'npz':
            grids = {key: np.zeros(dims, dtype=dtype) for key, (dims, dtype) in specifications.items()}
        else:
            raise ValueError('storage must be npy or npz')
        for i, (context, start, end, _) in enumerate(selected):
            length = end - context
            grids['row_id'][i] = -1
            for key, value in values.items():
                grids[key][i, :length] = value[context:end]
            grids['nn_time_min'][i, :length] = np.clip((F['ts'][context:end] - F['ts'][context]) / 60000, 0, 1e5)
            grids['nn_bundle_start'][i, :length] = np.maximum(F['first_idx'][F['bid'][context:end]] - context, 0)
            grids['target'][i, :length] = F['y'][context:end]
            grids['loss_mask'][i, start - context:length] = True
            grids['row_id'][i, :length] = F['row_id'][context:end]
            grids['user_id'][i] = F['user'][start]
        if storage == 'npz':
            np.savez_compressed(out_dir / f'{name}_v5.npz', **grids)
        else:
            for array in grids.values():
                array.flush()
                array._mmap.close()
        targets = sum(end - start for _, start, end, _ in selected)
        print(f'{name}: {len(selected)} windows, {targets} targets ({storage})', flush=True)
        del grids
        gc.collect()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=os.environ.get('RIIID_DIR'))
    parser.add_argument('--csv', default='train.csv')
    parser.add_argument('--out', type=Path, default=prepared_directory())
    parser.add_argument('--nrows', type=int, default=int(os.environ.get('RIIID_NROWS', 15_000_000)))
    parser.add_argument('--max-len', type=int, default=int(os.environ.get('RIIID_MAXLEN', 200)))
    parser.add_argument('--target-len', type=int, default=int(os.environ.get('RIIID_TARGETLEN', 100)))
    parser.add_argument('--val-frac', type=float, default=float(os.environ.get('RIIID_VAL_FRAC', 0.2)))
    parser.add_argument('--split', choices=['temporal', 'user'], default=os.environ.get('RIIID_SPLIT', 'user'))
    parser.add_argument('--window-mode', choices=['overlap', 'v4'], default=os.environ.get('RIIID_WINDOW_MODE', 'overlap'))
    parser.add_argument('--item-stats', choices=['crossfit', 'v4'], default=os.environ.get('RIIID_ITEM_STATS', 'crossfit'))
    parser.add_argument('--rolling-set', choices=['v4', 'v5', 'recency'], default=os.environ.get('RIIID_BUILD_ROLLING', 'v5'))
    parser.add_argument('--holdout', type=Path, default=os.environ.get('RIIID_HOLDOUT'))
    parser.add_argument('--holdout-anchor-rows', type=int, default=int(os.environ.get('RIIID_HOLDOUT_ROWS', 15_000_000)))
    parser.add_argument('--seed', type=int, default=int(os.environ.get('RIIID_SEED', 42)))
    parser.add_argument('--storage', choices=['npz', 'npy'], default=os.environ.get('RIIID_STORAGE', 'npy' if on_kaggle() else 'npz'))
    args = parser.parse_args(argv)
    if args.data_dir is None:
        args.data_dir = data_directory()
    if args.nrows < 0 or not 1 <= args.target_len <= args.max_len <= 512 or not 0 < args.val_frac < 1:
        parser.error('Require nrows >= 0, 1 <= target-len <= max-len <= 512, and 0 < val-frac < 1')
    if args.window_mode == 'v4' and args.split != 'user':
        parser.error('v4 window mode requires --split user')
    if args.holdout and (args.split != 'user' or args.holdout_anchor_rows < 1 or
                         (args.nrows and args.nrows < args.holdout_anchor_rows)):
        parser.error('Frozen holdout requires user split and nrows >= holdout-anchor-rows')
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / filename).exists() for filename in
           ('metadata.json', 'train_v5', 'val_v5', 'train_v5.npz', 'val_v5.npz')):
        raise FileExistsError('Prepared data already exists; choose a new RIIID_OUT or --out directory')
    print(f'Data: {args.data_dir} | output: {args.out} | nrows: {args.nrows} | storage: {args.storage}', flush=True)
    dtypes = dict(TRAIN_DTYPES, user_answer='int8', task_container_id='int32')
    holdout = holdout_metadata = None
    excluded_rows = 0
    if args.holdout:
        holdout, holdout_metadata = create_holdout(args.data_dir / args.csv, args.holdout,
                                                 args.holdout_anchor_rows, args.val_frac, args.seed)
        raw, excluded_rows = read_with_holdout(args.data_dir / args.csv, dtypes, args.nrows,
                                              args.holdout_anchor_rows, holdout)
        print(f'Frozen validation: {holdout_metadata["n_val"]} targets, {holdout_metadata["n_val_users"]} users | excluded later rows: {excluded_rows}', flush=True)
    else:
        raw = pd.read_csv(args.data_dir / args.csv, nrows=args.nrows or None, usecols=list(dtypes), dtype=dtypes)
    questions = pd.read_csv(args.data_dir / 'questions.csv')
    df, _ = prepare_base(raw)
    del raw
    gc.collect()
    if len(df) == 0:
        raise ValueError('No question rows')
    if not df['answered_correctly'].isin([0, 1]).all() or not df['user_answer'].isin([0, 1, 2, 3]).all():
        raise ValueError('Invalid question targets or answers')
    # Build split from user and timestamp only, before fitting target statistics.
    new_bundle = np.r_[True, (df['user_id'].to_numpy()[1:] != df['user_id'].to_numpy()[:-1]) |
                       (df['timestamp'].to_numpy()[1:] != df['timestamp'].to_numpy()[:-1])]
    first = np.flatnonzero(new_bundle)
    structure = dict(user=df['user_id'].to_numpy(), first_idx=first,
                     b_user=df['user_id'].to_numpy()[first])
    is_val = (np.isin(structure['user'], holdout['user_id']) if holdout is not None
              else validation_mask(structure, args.val_frac, args.seed, args.split))
    if not is_val.any() or is_val.all():
        raise ValueError('Need nonempty training and validation splits')
    F, stats = build(df, train_mask=~is_val, questions=questions)
    print(f'Users: {df.user_id.nunique()} | train questions: {(~is_val).sum()} | val questions: {is_val.sum()}', flush=True)
    tags = np.zeros((NUM_EXERCISES, 6), np.int64)
    for qid, text in zip(questions['question_id'], questions['tags'].fillna('')):
        ids = [int(t) + 1 for t in str(text).split()][:6]
        tags[qid + 1, :len(ids)] = ids
    extra, _ = build_extra(df, F, tags, ~is_val, float(stats['prior']))
    if args.item_stats == 'crossfit':
        difficulty, elapsed, popularity, item_stats = static_features(F, ~is_val, args.seed)
        F['diff'] = difficulty
        F['feats'][:, 5] = elapsed
        extra[:, 5] = popularity
        stats.update(item_stats)
        del difficulty, elapsed, popularity
    else:
        stats['q_count'] = np.bincount(F['ex_id'][~is_val], minlength=NUM_EXERCISES)
    feature_names = ROLLING_NAMES[:20] if args.rolling_set == 'v4' else ROLLING_NAMES.copy()
    if args.rolling_set == 'recency':
        feature_names += RECENCY_NAMES
    feature_work_path = args.out / '.rolling_work.npy'
    if args.storage == 'npy':
        combined = np.lib.format.open_memmap(feature_work_path, mode='w+', dtype=np.float32,
                                             shape=(len(df), len(feature_names)))
    else:
        combined = np.empty((len(df), len(feature_names)), dtype=np.float32)
    combined[:, :11] = F['feats']
    combined[:, 11:20] = extra
    F['feats'] = combined
    del extra, combined
    gc.collect()
    if args.rolling_set in {'v5', 'recency'}:
        print('Building historical tag and answer features in user blocks...', flush=True)
        build_new(df, F, tags, float(stats['prior']), out=F['feats'][:, 20:31])
        gc.collect()
    if args.rolling_set == 'recency':
        print('Building recency and recent part/tag accuracy...', flush=True)
        build_recency(F, tags, float(stats['prior']), out=F['feats'][:, 31:])
        gc.collect()
    np.save(args.out / 'question_tags.npy', tags)
    np.savez(args.out / 'stats_v5.npz', **stats)
    write_windows(args.out, F, df, is_val, args.max_len, args.target_len, storage=args.storage, window_mode=args.window_mode)
    if isinstance(F['feats'], np.memmap):
        F['feats']._mmap.close()
        feature_work_path.unlink()
    metadata = dict(schema_version=5, preprocessing_revision=3,
                    rolling_names=feature_names, frozen_holdout=holdout_metadata,
                    excluded_later_holdout_rows=excluded_rows,
                    config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    n_questions=len(df), n_train=int((~is_val).sum()), n_val=int(is_val.sum()),
                    n_users=int(df.user_id.nunique()),
                    item_statistics=args.item_stats)
    (args.out / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
