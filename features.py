"""
features.py - NGUỒN DUY NHẤT cho đặc trưng của đề tài.

  * prepare_base / build : tính đặc trưng OFFLINE (vector hóa) cho preprocess + huấn luyện.
  * OnlineStore          : tính đặc trưng ONLINE (từng batch của time-series API) cho suy luận trên Kaggle.

Nguyên tắc chống rò rỉ ở mức BUNDLE: mọi đặc trưng của một câu hỏi chỉ dùng thông tin
của các bundle TRƯỚC bundle chứa nó (không dùng đáp án của các câu cùng bundle),
vì khi chấm trên Kaggle đáp án của cả bundle chỉ lộ ra sau khi đã nộp dự đoán.
Bundle = các câu hỏi liên tiếp của cùng một user có cùng timestamp.
"""
import ast
import numpy as np
import pandas as pd

NUM_EXERCISES = 15000
MAX_LEN = 200
ACC_K = 10          # làm mượt Bayes cho user_acc
DIFF_K = 20         # làm mượt Bayes cho thống kê câu hỏi
PART_K = 5          # làm mượt Bayes cho độ chính xác theo part
NUM_FEATS = 11
FEAT_NAMES = ['acc10', 'acc50', 'part_acc', 'lec', 'lag_adj', 'q_elapsed',
              'cnt', 'since_first', 'mean_el', 'pos_in_bundle', 'bundle_size']
# cột của ma trận lịch sử mỗi user (float32):
# 0 ex_id | 1 correct | 2 elapsed | 3 lag | 4 part | 5 expl | 6 diff | 7 user_acc | 8 ts(phút) | 9 bundle# | 10.. feats
HIST_COLS = 10 + NUM_FEATS

TRAIN_DTYPES = {
    'row_id': 'int64', 'timestamp': 'int64', 'user_id': 'int32',
    'content_id': 'int32', 'content_type_id': 'int8',
    'answered_correctly': 'int8',
    'prior_question_elapsed_time': 'float32',
    'prior_question_had_explanation': 'boolean',
}


def read_train(path, nrows=None):
    return pd.read_csv(path, nrows=nrows, usecols=list(TRAIN_DTYPES), dtype=TRAIN_DTYPES)


# =====================================================================
#  OFFLINE
# =====================================================================
def prepare_base(df):
    """Sắp xếp ổn định, đếm bài giảng đã xem trước mỗi câu hỏi, rồi bỏ các dòng lecture.
    Câu hỏi được xếp TRƯỚC lecture khi cùng timestamp -> lec_cnt chỉ đếm lecture có timestamp sớm hơn.
    Trả về (df_câu_hỏi, tổng_số_lecture_theo_user)."""
    df = df.sort_values(['user_id', 'timestamp', 'content_type_id', 'row_id']).reset_index(drop=True)
    is_lec = (df['content_type_id'].values == 1)
    users = df['user_id'].values
    lec_i = pd.Series(is_lec.astype(np.int64))
    lec_cum = lec_i.groupby(users).cumsum().values
    lec_total = lec_i.groupby(users).sum()
    lec_total.index = lec_total.index.astype(np.int64)
    df['lec_cnt'] = lec_cum.astype(np.float32)
    df = df[~is_lec].drop(columns='content_type_id').reset_index(drop=True)
    return df, lec_total


def build(df, stats=None, train_mask=None, questions=None):
    """Tính toàn bộ đặc trưng offline cho df (đã qua prepare_base).
    stats=None  -> tính thống kê câu hỏi từ các dòng có train_mask=True (cần thêm `questions`).
    Trả về (dict các mảng numpy độ dài N, stats)."""
    N = len(df)
    u = df['user_id'].values.astype(np.int64)
    ts = df['timestamp'].values.astype(np.float64)
    ex_id = df['content_id'].values.astype(np.int64) + 1          # 0 dành cho padding
    y = df['answered_correctly'].values.astype(np.int64)
    pe = df['prior_question_elapsed_time'].values.astype(np.float64)
    ex_flag = df['prior_question_had_explanation'].to_numpy(dtype='float64', na_value=np.nan)
    idx = np.arange(N)

    # ---- user
    new_u = np.ones(N, bool); new_u[1:] = u[1:] != u[:-1]
    u_start = np.flatnonzero(new_u)
    u_idx = np.cumsum(new_u) - 1
    cnt = idx - u_start[u_idx]                                    # số dòng của user trước dòng này

    # ---- bundle
    new_b = np.ones(N, bool); new_b[1:] = new_u[1:] | (ts[1:] != ts[:-1])
    first_idx = np.flatnonzero(new_b)
    bid = np.cumsum(new_b) - 1
    nB = len(first_idx)
    b_user = u[first_idx]; b_ts = ts[first_idx]
    b_size = np.bincount(bid, minlength=nB)
    pos = idx - first_idx[bid]
    bf = lambda a: a[first_idx][bid]                              # giá trị tại dòng đầu bundle
    same_next = b_user[1:] == b_user[:-1]

    # ---- elapsed / explanation của bundle b = prior_* ở dòng đầu bundle KẾ TIẾP của cùng user
    first_pe = pe[first_idx]; first_ex = ex_flag[first_idx]
    nxt_pe = np.full(nB, np.nan); nxt_pe[:-1] = np.where(same_next, first_pe[1:], np.nan)
    nxt_ex = np.full(nB, np.nan); nxt_ex[:-1] = np.where(same_next, first_ex[1:], np.nan)
    el_b = np.sqrt(np.clip(np.nan_to_num(nxt_pe, nan=0.0), 0, 300000.0) / 300000.0)
    expl_b = (np.nan_to_num(nxt_ex, nan=0.0) > 0.5).astype(np.int64) + 1
    elapsed = el_b[bid]
    expl = expl_b[bid]

    # ---- thống kê câu hỏi (chỉ từ train)
    if stats is None:
        m = train_mask
        prior = float(y[m].mean())
        cq = np.bincount(ex_id[m], minlength=NUM_EXERCISES).astype(np.float64)
        sq = np.bincount(ex_id[m], weights=y[m], minlength=NUM_EXERCISES)
        difficulty = np.sqrt(1.0 - (sq + prior * DIFF_K) / (cq + DIFF_K))
        g_el = float(elapsed[m].mean())
        se = np.bincount(ex_id[m], weights=elapsed[m], minlength=NUM_EXERCISES)
        q_elapsed = (se + g_el * DIFF_K) / (cq + DIFF_K)
        part_tab = np.ones(NUM_EXERCISES, np.int8)
        part_tab[questions['question_id'].values + 1] = questions['part'].values
        stats = dict(prior=np.float64(prior), g_el=np.float64(g_el),
                     difficulty=difficulty.astype(np.float32),
                     q_elapsed=q_elapsed.astype(np.float32), part=part_tab)
    prior = float(stats['prior'])
    part = stats['part'][ex_id].astype(np.int64)
    diff = stats['difficulty'][ex_id]
    q_el = stats['q_elapsed'][ex_id]

    # ---- năng lực cá nhân (chỉ tính trên các bundle TRƯỚC)
    cs = np.cumsum(y)
    excl = cs - y - (cs[u_start] - y[u_start])[u_idx]             # số câu đúng trước dòng i (trong user)
    cnt_b = bf(cnt)
    user_acc = (bf(excl) + prior * ACC_K) / (cnt_b + ACC_K)

    def recent(w, k=2.0):
        excl_lag = np.where(cnt >= w, excl[np.maximum(idx - w, 0)], 0)
        s = bf(excl - excl_lag)
        n = np.minimum(cnt_b, w)
        return (s + prior * k) / (n + k)

    # độ chính xác theo part: chỉ tính các câu cùng part ở bundle trước
    key = u_idx.astype(np.int64) * 8 + part
    order = np.argsort(key, kind='stable')
    ks, ys = key[order], y[order]
    new_k = np.ones(N, bool); new_k[1:] = ks[1:] != ks[:-1]
    k_start = np.flatnonzero(new_k); k_id = np.cumsum(new_k) - 1
    pcnt_s = idx - k_start[k_id]
    csk = np.cumsum(ys)
    pcs_s = csk - ys - (csk[k_start] - ys[k_start])[k_id]
    pcnt = np.empty(N, np.int64); pcnt[order] = pcnt_s
    pcs = np.empty(N, np.int64); pcs[order] = pcs_s
    _, fi, inv = np.unique(bid.astype(np.int64) * 8 + part, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    part_acc = (pcs[fi][inv] + prior * PART_K) / (pcnt[fi][inv] + PART_K)

    # ---- thời gian
    prev_ts = np.full(nB, np.nan); prev_ts[1:] = np.where(same_next, b_ts[:-1], np.nan)
    lag_ms = np.nan_to_num(b_ts - prev_ts, nan=0.0)[bid]
    lag_time = np.sqrt(np.clip(lag_ms, 0, 86400000.0) / 86400000.0)
    pe0 = np.nan_to_num(first_pe, nan=0.0)[bid]
    lag_adj_f = np.log1p(np.clip(lag_ms - pe0, 0, 2.6e9) / 1000.0) / 15.0

    pe_sq_b = np.sqrt(np.clip(np.nan_to_num(first_pe, nan=0.0), 0, 300000.0) / 300000.0)
    bu_new = np.ones(nB, bool); bu_new[1:] = ~same_next
    bu_start = np.flatnonzero(bu_new); bu_id = np.cumsum(bu_new) - 1
    csb = np.cumsum(pe_sq_b)
    incl = csb - (csb[bu_start] - pe_sq_b[bu_start])[bu_id]
    mean_el = (incl / (np.arange(nB) - bu_start[bu_id] + 1))[bid]

    lec = df['lec_cnt'].values.astype(np.float64)
    feats = np.stack([
        recent(10), recent(50), part_acc,
        np.log1p(lec) / 5.0, lag_adj_f, q_el,
        np.log1p(cnt_b) / 10.0,
        np.log1p(np.clip(ts / 3.6e6, 0, 1e5)) / 10.0,
        mean_el,
        np.log1p(pos) / 3.0, np.log1p(b_size[bid]) / 3.0,
    ], axis=1).astype(np.float32)

    out = dict(
        row_id=df['row_id'].values, user=u, ts=ts, ex_id=ex_id, y=y.astype(np.int8),
        elapsed=elapsed.astype(np.float32), expl=expl.astype(np.int8),
        lag_time=lag_time.astype(np.float32), part=part.astype(np.int8),
        diff=diff.astype(np.float32), user_acc=user_acc.astype(np.float32), feats=feats,
        cnt=cnt, cnt_b=cnt_b, bid=bid, bsize=b_size[bid], lec=lec,
        b_user=b_user, b_ts=b_ts, b_pe_sq=pe_sq_b, first_idx=first_idx,
    )
    return out, stats


def make_hist_matrix(F):
    """Ma trận (N, HIST_COLS) float32 các cột của lịch sử + chỉ số bundle cục bộ theo user."""
    N = len(F['user'])
    b_user = F['b_user']
    bu_new = np.ones(len(b_user), bool); bu_new[1:] = b_user[1:] != b_user[:-1]
    bu_start = np.flatnonzero(bu_new); bu_id = np.cumsum(bu_new) - 1
    local_bc = np.arange(len(b_user)) - bu_start[bu_id]
    H = np.empty((N, HIST_COLS), np.float32)
    H[:, 0] = F['ex_id']; H[:, 1] = F['y']; H[:, 2] = F['elapsed']; H[:, 3] = F['lag_time']
    H[:, 4] = F['part']; H[:, 5] = F['expl']; H[:, 6] = F['diff']; H[:, 7] = F['user_acc']
    H[:, 8] = F['ts'] / 60000.0; H[:, 9] = local_bc[F['bid']]; H[:, 10:] = F['feats']
    return H, bu_id, local_bc


# =====================================================================
#  ONLINE
# =====================================================================
def _flag(series):
    s = pd.to_numeric(series.map({True: 1.0, False: 0.0}), errors='coerce')
    return s.to_numpy(dtype='float64', na_value=np.nan)


class UserState:
    __slots__ = ('tc', 'cnt', 'pc', 'pn', 'lec', 'pe_sum', 'nb', 'last_ts', 'recent',
                 'hist', 'next_bc', 'last_len', 'need_fill', 'pend')

    def __init__(self):
        self.tc = 0; self.cnt = 0
        self.pc = np.zeros(8, np.int64); self.pn = np.zeros(8, np.int64)
        self.lec = 0; self.pe_sum = 0.0; self.nb = 0; self.last_ts = np.nan
        self.recent = np.zeros(0, np.int8)
        self.hist = np.zeros((0, HIST_COLS), np.float32)
        self.next_bc = 0; self.last_len = 0; self.need_fill = False; self.pend = None


class OnlineStore:
    """Trạng thái của từng user cho suy luận theo từng batch của time-series API."""

    def __init__(self, stats, hist_cap=100, max_len=MAX_LEN):
        self.prior = float(stats['prior'])
        self.diff = np.asarray(stats['difficulty'])
        self.qel = np.asarray(stats['q_elapsed'])
        self.part_tab = np.asarray(stats['part'])
        self.cap = hist_cap
        self.L = max_len
        self.users = {}
        self._prev = None     # batch trước (cột user_id, content_type_id)
        self._pend = []       # [(UserState, vị trí các dòng câu hỏi trong batch trước)]

    # ---- khởi tạo từ đặc trưng offline của phần train đã dùng
    def load_from_built(self, F, lec_total=None):
        u = F['user']; N = len(u)
        new_u = np.ones(N, bool); new_u[1:] = u[1:] != u[:-1]
        us = np.flatnonzero(new_u); ue = np.r_[us[1:], N]
        U = len(us); uid_idx = np.cumsum(new_u) - 1
        key = uid_idx * 8 + F['part'].astype(np.int64)
        pcs = np.bincount(key, weights=F['y'], minlength=U * 8).reshape(U, 8)
        pn = np.bincount(key, minlength=U * 8).reshape(U, 8)
        H, bu_id, _ = make_hist_matrix(F)
        pe_sum = np.bincount(bu_id, weights=F['b_pe_sq'], minlength=U)
        nbund = np.bincount(bu_id, minlength=U)
        for k in range(U):
            s, e = us[k], ue[k]
            uid = int(u[s])
            st = UserState()
            st.tc = int(F['y'][s:e].sum()); st.cnt = int(e - s)
            st.pc = pcs[k].astype(np.int64); st.pn = pn[k].astype(np.int64)
            st.lec = int(lec_total.get(uid, 0)) if lec_total is not None else int(F['lec'][e - 1])
            st.pe_sum = float(pe_sum[k]); st.nb = int(nbund[k]); st.last_ts = float(F['ts'][e - 1])
            st.recent = F['y'][max(s, e - 50):e].astype(np.int8)
            st.hist = H[max(s, e - self.cap):e].copy()
            st.next_bc = int(nbund[k]); st.last_len = int(F['bsize'][e - 1]); st.need_fill = True
            self.users[uid] = st
        # user chỉ có bài giảng trong phần lịch sử (chưa làm câu hỏi nào) cũng cần giữ số bài giảng đã xem
        if lec_total is not None:
            for uid, c in lec_total[lec_total > 0].items():
                if int(uid) not in self.users:
                    st = UserState(); st.lec = int(c); self.users[int(uid)] = st

    # ---- một bước của API
    def step(self, test_df):
        """Nhận test_df của iter_test. Trả về (danh sách cửa sổ theo user, q = các dòng câu hỏi)."""
        if self._prev is not None:
            ans = test_df['prior_group_answers_correct'].iloc[0] \
                if 'prior_group_answers_correct' in test_df.columns else '[]'
            ans = ast.literal_eval(ans) if isinstance(ans, str) else list(ans)
            self._finish(self._prev, ans)
        q = test_df[test_df['content_type_id'].values == 0]
        windows = self._prepare(q)
        self._prev = test_df[['user_id', 'content_type_id']].copy()
        return windows, q

    def _finish(self, prev, ans):
        isq = prev['content_type_id'].values == 0
        ans = np.asarray(ans, dtype=np.int64)
        if len(ans) == len(prev):
            y_q = ans[isq]
        elif len(ans) == int(isq.sum()):
            y_q = ans
        else:
            raise ValueError(f"prior_group_answers_correct có {len(ans)} phần tử, "
                             f"batch trước có {len(prev)} dòng ({int(isq.sum())} câu hỏi)")
        for uid in prev['user_id'].values[~isq]:
            uid = int(uid)
            st = self.users.get(uid)
            if st is None:
                st = UserState(); self.users[uid] = st
            st.lec += 1
        for st, pos in self._pend:
            self._commit(st, y_q[pos])
        self._pend = []

    def _commit(self, st, y):
        p = st.pend
        P = p['P'].copy(); P[:, 1] = y
        st.hist = np.vstack([st.hist, P])[-self.cap:]
        st.tc += int(y.sum()); st.cnt += len(y)
        np.add.at(st.pc, p['part'], y); np.add.at(st.pn, p['part'], 1)
        st.recent = np.concatenate([st.recent, y.astype(np.int8)])[-50:]
        st.pe_sum += p['pe_sq']; st.nb += 1; st.last_ts = p['ts']
        st.next_bc += 1; st.last_len = len(y); st.need_fill = True; st.pend = None

    def _prepare(self, q):
        windows = []
        n = len(q)
        if n == 0:
            return windows
        users = q['user_id'].values
        ts_a = q['timestamp'].values.astype(np.float64)
        ex_a = q['content_id'].values.astype(np.int64) + 1
        pe_a = q['prior_question_elapsed_time'].values.astype(np.float64)
        fl_a = _flag(q['prior_question_had_explanation'])
        rid_a = q['row_id'].values
        order = np.argsort(users, kind='stable')
        su = users[order]
        starts = np.flatnonzero(np.r_[True, su[1:] != su[:-1]])
        ends = np.r_[starts[1:], n]
        prior = self.prior
        for s, e in zip(starts, ends):
            pos = order[s:e]; uid = int(su[s]); k = len(pos)
            st = self.users.get(uid)
            if st is None:
                st = UserState(); self.users[uid] = st
            ts0 = ts_a[pos[0]]; pe0 = pe_a[pos[0]]; fl0 = fl_a[pos[0]]
            pe0f = 0.0 if np.isnan(pe0) else float(pe0)

            # bundle trước của user đã hoàn tất -> điền thời gian làm bài và việc xem giải thích
            if st.need_fill and len(st.hist):
                m = min(st.last_len, len(st.hist))
                st.hist[-m:, 2] = np.sqrt(min(max(pe0f, 0.0), 300000.0) / 300000.0)
                st.hist[-m:, 5] = (1.0 if (not np.isnan(fl0) and fl0 > 0.5) else 0.0) + 1.0
                st.need_fill = False

            ex = ex_a[pos]
            part = self.part_tab[ex].astype(np.int64)
            lag_ms = 0.0 if np.isnan(st.last_ts) else float(ts0 - st.last_ts)
            lag_time = np.sqrt(min(max(lag_ms, 0.0), 86400000.0) / 86400000.0)
            lag_adj_f = np.log1p(min(max(lag_ms - pe0f, 0.0), 2.6e9) / 1000.0) / 15.0
            user_acc = (st.tc + prior * ACC_K) / (st.cnt + ACC_K)

            def racc(w, kk=2.0):
                return (float(st.recent[-w:].sum()) + prior * kk) / (min(st.cnt, w) + kk)

            pe_sq0 = np.sqrt(min(max(pe0f, 0.0), 300000.0) / 300000.0)
            feats = np.empty((k, NUM_FEATS), np.float32)
            feats[:, 0] = racc(10)
            feats[:, 1] = racc(50)
            feats[:, 2] = (st.pc[part] + prior * PART_K) / (st.pn[part] + PART_K)
            feats[:, 3] = np.log1p(st.lec) / 5.0
            feats[:, 4] = lag_adj_f
            feats[:, 5] = self.qel[ex]
            feats[:, 6] = np.log1p(st.cnt) / 10.0
            feats[:, 7] = np.log1p(min(max(ts0 / 3.6e6, 0.0), 1e5)) / 10.0
            feats[:, 8] = (st.pe_sum + pe_sq0) / (st.nb + 1)
            feats[:, 9] = np.log1p(np.arange(k)) / 3.0
            feats[:, 10] = np.log1p(k) / 3.0

            P = np.zeros((k, HIST_COLS), np.float32)
            P[:, 0] = ex; P[:, 3] = lag_time; P[:, 4] = part
            P[:, 5] = 1.0                                   # chưa biết có xem giải thích -> mặc định "không" (=1)
            P[:, 6] = self.diff[ex]; P[:, 7] = user_acc
            P[:, 8] = ts0 / 60000.0; P[:, 9] = st.next_bc; P[:, 10:] = feats
            st.pend = dict(P=P, pe_sq=float(pe_sq0), ts=float(ts0), part=part)
            self._pend.append((st, pos))

            keep = max(self.L - k, 0)
            H = st.hist[-keep:] if keep > 0 else st.hist[:0]
            W = np.vstack([H, P])
            bc = W[:, 9]
            windows.append(dict(
                ex=W[:, 0].astype(np.int64), corr=W[:, 1].astype(np.int64),
                el=W[:, 2].copy(), lag=W[:, 3].copy(), part=W[:, 4].astype(np.int64),
                expl=W[:, 5].astype(np.int64), diff=W[:, 6].copy(), ua=W[:, 7].copy(),
                tmin=np.clip(W[:, 8] - W[0, 8], 0, 1e5).astype(np.float32),
                feats=W[:, 10:].copy(),
                bstart=np.searchsorted(bc, bc, side='left').astype(np.int64),
                k=k, pos=pos, row_ids=rid_a[pos]))
        return windows
