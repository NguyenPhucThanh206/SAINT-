"""
Kiểm chứng (không cần torch, không cần dữ liệu thật):
  1. Đặc trưng ONLINE (mô phỏng time-series API) == đặc trưng OFFLINE dùng khi huấn luyện.
  2. Khởi tạo trạng thái từ phần "train" rồi chạy tiếp online vẫn khớp.
  3. Không rò rỉ: đổi đáp án của một bundle và các bundle sau KHÔNG làm đổi đặc trưng
     của chính bundle đó và các bundle trước.
Chạy: python test_online_vs_offline.py
"""
import collections
import numpy as np
import pandas as pd
from features import (prepare_base, build, OnlineStore, make_hist_matrix, NUM_FEATS)

rng = np.random.RandomState(7)


def make_raw(n_users=150):
    rows = []
    for u in range(n_users):
        ts = int(rng.choice([0, 0, 7000]))
        prev_el = np.nan
        for c in range(rng.randint(1, 70)):
            ts += int(rng.choice([1000, 20000, 600000, 4 * 3600 * 1000, 3 * 86400 * 1000]))
            expl = None if np.isnan(prev_el) else bool(rng.rand() < 0.5)
            if rng.rand() < 0.15:                       # container bài giảng
                rows.append((ts, u, int(rng.randint(0, 100)), 1, -1, prev_el, expl))
                continue
            k = int(rng.randint(1, 6))
            els = []
            for _ in range(k):
                els.append(float(rng.randint(2000, 60000)))
                rows.append((ts, u, int(rng.randint(0, 500)), 0, int(rng.rand() < 0.6), prev_el, expl))
            prev_el = float(np.mean(els))
    df = pd.DataFrame(rows, columns=['timestamp', 'user_id', 'content_id', 'content_type_id',
                                     'answered_correctly', 'prior_question_elapsed_time',
                                     'prior_question_had_explanation'])
    df = df.sort_values(['timestamp', 'user_id'], kind='stable').reset_index(drop=True)
    df['row_id'] = np.arange(len(df))
    df['task_container_id'] = 0
    df['user_id'] = df['user_id'].astype(np.int32)
    df['prior_question_elapsed_time'] = df['prior_question_elapsed_time'].astype('float32')
    df['prior_question_had_explanation'] = df['prior_question_had_explanation'].astype('boolean')
    return df.sample(frac=1.0, random_state=3).reset_index(drop=True)


def simulate(store, stream, with_lectures_in_answers=True):
    """Mô phỏng API: mỗi batch gồm 1 container kế tiếp của một tập user ngẫu nhiên."""
    queues = {}
    for u, g in stream.sort_values('row_id').groupby('user_id'):
        queues[u] = collections.deque([gg for _, gg in g.groupby('timestamp', sort=True)])
    collected = []
    prev = None
    while any(len(v) for v in queues.values()):
        active = [u for u, v in queues.items() if len(v)]
        chosen = [u for u in active if rng.rand() < 0.5] or [active[0]]
        test_df = pd.concat([queues[u].popleft() for u in chosen]).sort_values('row_id').reset_index(drop=True)
        test_df = test_df.drop(columns=['answered_correctly']).copy()
        ans_col = np.full(len(test_df), np.nan, dtype=object)
        if prev is not None:
            lst = prev['answered_correctly'].tolist() if with_lectures_in_answers \
                else prev.loc[prev['content_type_id'] == 0, 'answered_correctly'].tolist()
            ans_col[0] = str(lst)
        else:
            ans_col[0] = '[]'
        test_df['prior_group_answers_correct'] = ans_col
        windows, q = store.step(test_df)
        collected.extend(windows)
        prev = pd.concat([queues_row for queues_row in [stream.set_index('row_id').loc[test_df['row_id'].values]
                                                       .reset_index()]])
    # commit batch cuối bằng đáp án thật
    last = prev
    lst = last['answered_correctly'].tolist() if with_lectures_in_answers \
        else last.loc[last['content_type_id'] == 0, 'answered_correctly'].tolist()
    store._finish(store._prev, lst)
    return collected


def compare_windows(collected, F, label):
    ridx = pd.Series(np.arange(len(F['row_id'])), index=F['row_id'])
    worst = collections.defaultdict(float)
    n_rows = 0
    for w in collected:
        k = w['k']
        i = ridx.loc[w['row_ids']].values
        n_rows += k
        pairs = {
            'feats': (w['feats'][-k:], F['feats'][i]),
            'user_acc': (w['ua'][-k:], F['user_acc'][i]),
            'lag_time': (w['lag'][-k:], F['lag_time'][i]),
            'diff': (w['diff'][-k:], F['diff'][i]),
            'part': (w['part'][-k:], F['part'][i]),
            'ex_id': (w['ex'][-k:], F['ex_id'][i]),
        }
        for name, (a, b) in pairs.items():
            worst[name] = max(worst[name], float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max()))
        # phần lịch sử trong cửa sổ: đáp án + elapsed/explanation đã được điền đúng
        n_hist = len(w['ex']) - k
        if n_hist > 0:
            u = int(F['user'][i[0]])
            first_row_of_user = np.flatnonzero(F['user'] == u)[0]
            j_end = i[0]                                   # dòng đầu của bundle hiện tại
            js = np.arange(j_end - n_hist, j_end)
            worst['hist_y'] = max(worst['hist_y'], float(np.abs(w['corr'][:n_hist] - F['y'][js]).max()))
            worst['hist_el'] = max(worst['hist_el'], float(np.abs(w['el'][:n_hist] - F['elapsed'][js]).max()))
            worst['hist_expl'] = max(worst['hist_expl'], float(np.abs(w['expl'][:n_hist] - F['expl'][js]).max()))
            worst['hist_feats'] = max(worst['hist_feats'], float(np.abs(w['feats'][:n_hist] - F['feats'][js]).max()))
    print(f"[{label}] {len(collected)} cửa sổ, {n_rows} dòng. Sai lệch lớn nhất:",
          {k: round(v, 7) for k, v in worst.items()})
    assert max(worst.values()) < 2e-4, f"{label}: đặc trưng online KHÔNG khớp offline"


def compare_final_state(store, F, label):
    H, _, _ = make_hist_matrix(F)
    u = F['user']
    bad = 0
    for uid, st in store.users.items():
        rows = np.flatnonzero(u == uid)
        if len(rows) == 0:
            continue
        n = min(len(st.hist), len(rows))
        a = st.hist[-n:]; b = H[rows[-n:]]
        # cột 9 (chỉ số bundle) khác gốc tuỳ điểm cắt -> chỉ so sai phân
        cols = [c for c in range(a.shape[1]) if c != 9]
        if np.abs(a[:, cols] - b[:, cols]).max() > 2e-4:
            bad += 1
        assert st.cnt == len(rows), (uid, st.cnt, len(rows))
        assert st.tc == int(F['y'][rows].sum())
    print(f"[{label}] trạng thái cuối của {len(store.users)} user khớp offline, số user sai: {bad}")
    assert bad == 0


def main():
    raw = make_raw()
    questions = pd.DataFrame({'question_id': np.arange(500), 'part': rng.randint(1, 8, 500)})
    base, lec_total = prepare_base(raw)
    train_users = rng.choice(base['user_id'].unique(), size=100, replace=False)
    F_full, stats = build(base, train_mask=base['user_id'].isin(train_users).values, questions=questions)
    print("số dòng câu hỏi:", len(base), "| số đặc trưng:", F_full['feats'].shape[1], "(NUM_FEATS =", NUM_FEATS, ")")

    # ---- Test 1: toàn bộ chạy online từ trạng thái rỗng (lecture đi kèm trong danh sách đáp án)
    store = OnlineStore(stats, hist_cap=10 ** 9)
    col = simulate(store, raw)
    compare_windows(col, F_full, "online từ rỗng")
    compare_final_state(store, F_full, "online từ rỗng")

    # ---- Test 2: khởi tạo từ phần lịch sử, chạy tiếp phần còn lại (danh sách đáp án chỉ có câu hỏi)
    cut = {}
    for u, g in raw.groupby('user_id'):
        uts = np.sort(g['timestamp'].unique())
        j = rng.randint(0, len(uts) + 1)
        cut[u] = uts[j] if j < len(uts) else np.inf
    cut_row = raw['user_id'].map(cut).values
    hist_raw = raw[raw['timestamp'].values < cut_row]
    stream = raw[raw['timestamp'].values >= cut_row]
    base_h, lec_h = prepare_base(hist_raw)
    F_h, _ = build(base_h, stats=stats)
    store2 = OnlineStore(stats, hist_cap=10 ** 9)
    store2.load_from_built(F_h, lec_h)
    col2 = simulate(store2, stream, with_lectures_in_answers=False)
    compare_windows(col2, F_full, "khởi tạo từ train + online")
    compare_final_state(store2, F_full, "khởi tạo từ train + online")

    # ---- Test 3: không rò rỉ qua đáp án của cùng bundle / bundle sau
    sizes = pd.Series(F_full['bid']).value_counts()
    users_ok = [u for u in np.unique(F_full['user']) if len(np.unique(F_full['bid'][F_full['user'] == u])) >= 4]
    leak_checked = 0
    for u in users_ok[:25]:
        rows = np.flatnonzero(F_full['user'] == u)
        bids = np.unique(F_full['bid'][rows])
        b0 = bids[len(bids) // 2]
        flip = rows[F_full['bid'][rows] >= b0]
        base2 = base.copy()
        base2.loc[flip, 'answered_correctly'] = 1 - base2.loc[flip, 'answered_correctly'].values
        F2, _ = build(base2, stats=stats)
        upto = rows[F_full['bid'][rows] <= b0]
        for key in ['feats', 'user_acc', 'lag_time', 'elapsed', 'expl', 'diff']:
            d = np.abs(F2[key][upto].astype(np.float64) - F_full[key][upto].astype(np.float64)).max()
            assert d == 0, f"RÒ RỈ: {key} của bundle {b0} đổi khi đổi đáp án (user {u})"
        after = rows[F_full['bid'][rows] > b0]
        if len(after):
            assert np.abs(F2['feats'][after] - F_full['feats'][after]).max() > 0
        leak_checked += 1
    print(f"[không rò rỉ] đã kiểm tra {leak_checked} user: đặc trưng của bundle bị đổi đáp án và các bundle trước đó không đổi.")
    print("TẤT CẢ KIỂM TRA ĐỀU QUA")


if __name__ == '__main__':
    main()
