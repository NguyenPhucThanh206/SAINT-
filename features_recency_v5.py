"""Recency and recent accuracy computed from completed bundles, in user blocks."""
import numpy as np


RECENCY_NAMES = ['same_q_log_recency', 'same_q_seen', 'same_q_last_correct',
                 'part_log_recency', 'part_acc_last10', 'part_log_count_last10',
                 'tag_log_recency_mean', 'tag_log_recency_min',
                 'tag_acc_last10_mean', 'tag_acc_last10_min', 'tag_log_count_last10',
                 'prior_wrong_streak']


def _history(key, bundle, target, timestamp, prior):
    order = np.argsort(key, kind='stable')
    key, bundle, target, timestamp = [value[order] for value in (key, bundle, target, timestamp)]
    n = len(key)
    position = np.arange(n)
    group_start = np.r_[True, key[1:] != key[:-1]]
    start = np.maximum.accumulate(np.where(group_start, position, 0))
    bundle_start = group_start.copy()
    bundle_start[1:] |= bundle[1:] != bundle[:-1]
    snapshot = np.maximum.accumulate(np.where(bundle_start, position, 0))
    count = snapshot - start
    recent_count = np.minimum(count, 10)
    exclusive = np.cumsum(target, dtype=np.int64) - target
    correct = exclusive[snapshot] - exclusive[snapshot - recent_count]
    accuracy = (correct + prior * 2) / (recent_count + 2)
    previous = np.maximum(snapshot - 1, 0)
    seen = count > 0
    gap = np.where(seen, timestamp - timestamp[previous], 0)
    age = np.log1p(np.clip(gap / 1000, 0, 365 * 86400)) / 18
    last_correct = np.where(seen, target[previous], prior)
    output = np.empty((n, 5), np.float32)
    output[order] = np.column_stack([age, seen, last_correct, accuracy,
                                     np.log1p(recent_count) / np.log(11)])
    return output


def _build_block(F, tag_table, prior):
    n = len(F['user'])
    _, user = np.unique(F['user'], return_inverse=True)
    target = F['y'].astype(np.int64)
    bundle = F['bid']
    timestamp = F['ts']
    exercises = len(tag_table)
    question = _history(user * exercises + F['ex_id'], bundle, target, timestamp, prior)
    part = _history(user * 8 + F['part'], bundle, target, timestamp, prior)
    tags = np.sort(tag_table[F['ex_id']], axis=1)
    valid = tags != 0
    valid[:, 1:] &= tags[:, 1:] != tags[:, :-1]
    rows, columns = np.nonzero(valid)
    tag_result = np.zeros((n, 5), np.float32)
    tag_result[:, 2:4] = prior
    if len(rows):
        tag = tags[rows, columns]
        history = _history(user[rows] * (int(tag_table.max()) + 1) + tag,
                           bundle[rows], target[rows], timestamp[rows], prior)
        count = np.bincount(rows, minlength=n)
        denominator = np.maximum(count, 1)
        for destination, source in ((0, 0), (2, 3), (4, 4)):
            tag_result[:, destination] = np.bincount(rows, weights=history[:, source], minlength=n) / denominator
        for destination, source in ((1, 0), (3, 3)):
            minimum = np.full(n, np.inf)
            np.minimum.at(minimum, rows, history[:, source])
            tag_result[:, destination] = np.where(count > 0, minimum, 0 if source == 0 else prior)
        tag_result[count == 0, 2] = prior
    position = np.arange(n)
    new_user = np.r_[True, user[1:] != user[:-1]]
    start = np.maximum.accumulate(np.where(new_user, position, 0))
    previous_correct = np.maximum.accumulate(np.where(target == 1, position, -1))
    before = np.r_[-1, previous_correct[:-1]]
    wrong_before = position - np.maximum(before, start - 1) - 1
    first = np.maximum.accumulate(np.where(np.r_[True, bundle[1:] != bundle[:-1]], position, 0))
    streak = np.log1p(np.minimum(wrong_before[first], 50)) / np.log(51)
    return np.column_stack([question[:, :3], part[:, [0, 3, 4]], tag_result, streak]).astype(np.float32)


def build_recency(F, tag_table, prior, out=None, block_rows=250_000):
    n = len(F['user'])
    if out is None:
        out = np.empty((n, len(RECENCY_NAMES)), np.float32)
    ends = np.r_[np.flatnonzero(F['user'][1:] != F['user'][:-1]) + 1, n]
    start = 0
    while start < n:
        end = int(ends[min(np.searchsorted(ends, start + block_rows), len(ends) - 1)])
        block = {key: F[key][start:end] for key in ('user', 'ex_id', 'part', 'y', 'ts', 'bid')}
        out[start:end] = _build_block(block, tag_table, prior)
        start = end
    if not np.isfinite(out).all():
        raise ValueError('Non-finite recency features')
    return out
