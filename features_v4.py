"""
features_v4.py - 9 đặc trưng thủ công bổ sung (tham khảo hướng "hand-crafted features" của đội hạng 2 Riiid).
Chỉ tính OFFLINE cho huấn luyện/đánh giá. OnlineStore trong features.py chỉ hỗ trợ 11 đặc trưng gốc
(không còn cần vì không nộp được lên Kaggle).
Giống features.py: mọi đặc trưng của một câu chỉ dùng thông tin của các bundle TRƯỚC bundle chứa nó.
"""
import numpy as np
from features import NUM_EXERCISES

EXTRA_NAMES = ['attempt', 'same_q_acc', 'tag_acc', 'tag_cnt', 'expl_rate',
               'q_pop', 'acc5', 'acc200', 'prev_el']
NUM_EXTRA = len(EXTRA_NAMES)


def _group_prior_stats(key, key2, y):
    """Với mỗi dòng trả về (số dòng, số câu đúng) cùng `key` nằm ở các bundle TRƯỚC bundle hiện tại.
    key : nhóm cần thống kê (vd. user x câu hỏi, user x tag).
    key2: nhóm (bundle x thành phần), dùng để lấy giá trị tại dòng đầu tiên của nhóm trong bundle."""
    N = len(key)
    idx = np.arange(N)
    order = np.argsort(key, kind='stable')
    ks, ys = key[order], y[order]
    new = np.ones(N, bool); new[1:] = ks[1:] != ks[:-1]
    st = np.flatnonzero(new); gid = np.cumsum(new) - 1
    cnt_s = idx - st[gid]
    cs = np.cumsum(ys)
    sum_s = cs - ys - (cs[st] - ys[st])[gid]
    cnt = np.empty(N, np.int64); cnt[order] = cnt_s
    sm = np.empty(N, np.int64); sm[order] = sum_s
    _, fi, inv = np.unique(key2, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return cnt[fi][inv], sm[fi][inv]


def build_extra(df, F, tag_table, train_mask, prior):
    """df, F: đầu vào/đầu ra của features.build. tag_table: (NUM_EXERCISES, MAX_TAGS), id tag đã +1, 0 = không có.
    Trả về (E float32 (N, NUM_EXTRA), extra_stats)."""
    N = len(df)
    u = F['user']; bid = F['bid'].astype(np.int64); first_idx = F['first_idx']
    ex_id = F['ex_id']; y = F['y'].astype(np.int64); cnt = F['cnt']; cnt_b = F['cnt_b']
    idx = np.arange(N)
    new_u = np.ones(N, bool); new_u[1:] = u[1:] != u[:-1]
    u_start = np.flatnonzero(new_u); u_idx = np.cumsum(new_u) - 1
    bf = lambda a: a[first_idx][bid]

    # 1) lịch sử làm CHÍNH câu hỏi này
    att, sm = _group_prior_stats(u_idx * NUM_EXERCISES + ex_id, bid * NUM_EXERCISES + ex_id, y)
    attempt = np.log1p(np.minimum(att, 20)) / 3.0
    same_q_acc = (sm + prior * 1.0) / (att + 1.0)

    # 2) độ chính xác theo tag chính của câu hỏi
    tag = tag_table[ex_id, 0].astype(np.int64)
    tc, tsum = _group_prior_stats(u_idx * 256 + tag, bid * 256 + tag, y)
    tag_acc = (tsum + prior * 5.0) / (tc + 5.0)
    tag_cnt = np.log1p(tc) / 6.0

    # 3) tỉ lệ các bundle trước mà user có xem giải thích (prior_question_had_explanation ở đầu mỗi bundle)
    b_user = F['b_user']; nB = len(b_user)
    ex_flag = df['prior_question_had_explanation'].to_numpy(dtype='float64', na_value=np.nan)
    fe = np.nan_to_num(ex_flag[first_idx], nan=0.0)
    bu_new = np.ones(nB, bool); bu_new[1:] = b_user[1:] != b_user[:-1]
    bu_start = np.flatnonzero(bu_new); bu_id = np.cumsum(bu_new) - 1
    csb = np.cumsum(fe)
    incl = csb - (csb[bu_start] - fe[bu_start])[bu_id]
    expl_rate = (incl / (np.arange(nB) - bu_start[bu_id] + 1))[bid]

    # 4) độ phổ biến của câu hỏi (chỉ đếm trên tập train)
    cq = np.bincount(ex_id[train_mask], minlength=NUM_EXERCISES)
    q_pop = np.log1p(cq[ex_id]) / 12.0

    # 5) độ chính xác trong 5 và 200 dòng gần nhất
    cs = np.cumsum(y)
    excl = cs - y - (cs[u_start] - y[u_start])[u_idx]

    def recent(w, k=2.0):
        excl_lag = np.where(cnt >= w, excl[np.maximum(idx - w, 0)], 0)
        return (bf(excl - excl_lag) + prior * k) / (np.minimum(cnt_b, w) + k)

    # 6) tốc độ làm bài của bundle ngay trước (prior_question_elapsed_time của dòng đầu bundle)
    pe = df['prior_question_elapsed_time'].values.astype(np.float64)
    prev_el = np.sqrt(np.clip(np.nan_to_num(pe[first_idx], nan=0.0), 0, 300000.0) / 300000.0)[bid]

    E = np.stack([attempt, same_q_acc, tag_acc, tag_cnt, expl_rate, q_pop,
                  recent(5), recent(200), prev_el], axis=1).astype(np.float32)
    return E, dict(q_count=cq.astype(np.int64))
