"""Additional historical features; update statistics only after a whole bundle."""
import numpy as np

from features import FEAT_NAMES
from features_v4 import EXTRA_NAMES, _group_prior_stats

NEW_NAMES = ['all_tag_acc_mean', 'all_tag_acc_min', 'all_tag_log_count',
             'all_tag_unseen_fraction', 'all_tag_acc_std',
             'answer_freq_0', 'answer_freq_1', 'answer_freq_2', 'answer_freq_3',
             'prior_elapsed_missing', 'prior_explanation_missing']
ROLLING_NAMES = FEAT_NAMES + EXTRA_NAMES + NEW_NAMES


def _tag_features(F, tag_table, prior):
    n = len(F['ex_id'])
    # One entry per (row, unique non-padding tag), shared across all tag positions.
    tags = np.sort(tag_table[F['ex_id']], axis=1)
    valid = tags != 0
    valid[:, 1:] &= tags[:, 1:] != tags[:, :-1]
    rows, positions = np.nonzero(valid)
    tag_ids = tags[rows, positions].astype(np.int64)
    n_tags = int(tag_table.max()) + 1
    _, user_index = np.unique(F['user'], return_inverse=True)
    if len(rows):
        count, correct = _group_prior_stats(
            user_index[rows] * n_tags + tag_ids,
            F['bid'][rows] * n_tags + tag_ids, F['y'][rows].astype(np.int64))
    else:
        count, correct = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    acc = (correct + prior * 5) / (count + 5)
    size = np.bincount(rows, minlength=n)
    denom = np.maximum(size, 1)
    mean = np.bincount(rows, weights=acc, minlength=n) / denom
    mean[size == 0] = prior
    minimum = np.full(n, np.inf)
    np.minimum.at(minimum, rows, acc)
    minimum[size == 0] = prior
    log_count = np.bincount(rows, weights=np.log1p(count), minlength=n) / denom / 6
    unseen = np.bincount(rows, weights=(count == 0), minlength=n) / denom
    unseen[size == 0] = 1
    variance = np.bincount(rows, weights=acc ** 2, minlength=n) / denom - mean ** 2

    return np.column_stack([mean, minimum, log_count, unseen,
                            np.sqrt(np.maximum(variance, 0))]).astype(np.float32)


def build_new(df, F, tag_table, prior, block_rows=250_000, out=None):
    n = len(df)
    result = out if out is not None else np.empty((n, len(NEW_NAMES)), dtype=np.float32)
    # Keep whole users together so each block retains every earlier interaction.
    # Expanding six tags for all 15M rows at once requires several GB of temporaries.
    user_ends = np.r_[np.flatnonzero(F['user'][1:] != F['user'][:-1]) + 1, n]
    start = 0
    while start < n:
        end = int(user_ends[min(np.searchsorted(user_ends, start + block_rows), len(user_ends) - 1)])
        block = {key: F[key][start:end] for key in ('ex_id', 'user', 'bid', 'y')}
        result[start:end, :5] = _tag_features(block, tag_table, prior)
        start = end

    # Current user_answer is unknown at prediction; only earlier bundles contribute.
    answer = df['user_answer'].to_numpy()
    first = F['first_idx'][F['bid']]
    user_start = np.maximum.accumulate(np.where(F['cnt'] == 0, np.arange(n), 0))
    for choice in range(4):
        indicator = (answer == choice).astype(np.int64)
        cumulative = np.cumsum(indicator) - indicator
        cumulative -= cumulative[user_start]
        result[:, 5 + choice] = (cumulative[first] + 1) / (F['cnt_b'] + 4)
    missing_elapsed = df['prior_question_elapsed_time'].isna().to_numpy()[first]
    missing_explanation = df['prior_question_had_explanation'].isna().to_numpy()[first]
    result[:, 9] = missing_elapsed
    result[:, 10] = missing_explanation
    if not np.isfinite(result).all():
        raise ValueError('Non-finite historical features')
    return result
