"""
Kiểm chứng 9 đặc trưng bổ sung (chỉ cần numpy + pandas):
  1. Khớp với cách tính tay bằng vòng lặp Python (độc lập với bản vector hóa).
  2. Không rò rỉ: đổi đáp án của một bundle và các bundle sau KHÔNG làm đổi đặc trưng của bundle đó
     và các bundle trước.
Chạy: python test_features_v4.py
"""
import numpy as np
import pandas as pd
from features import prepare_base, build, NUM_EXERCISES
from features_v4 import build_extra, NUM_EXTRA, EXTRA_NAMES
import test_online_vs_offline as t


def brute(base, F, tag_table, prior, q_count):
    N = len(base)
    out = np.zeros((N, NUM_EXTRA))
    u, bid = F['user'], F['bid']
    ex_flag = base['prior_question_had_explanation'].to_numpy('float64', na_value=np.nan)
    pe = base['prior_question_elapsed_time'].values.astype(np.float64)
    y = F['y'].astype(int); ex_id = F['ex_id']
    for uid in np.unique(u):
        rows = np.flatnonzero(u == uid)
        bundles = [rows[bid[rows] == b] for b in np.unique(bid[rows])]
        hist, att, tags, ex_sum = [], {}, {}, 0.0
        for bi, br in enumerate(bundles):
            first = br[0]
            ex_sum += 0.0 if np.isnan(ex_flag[first]) else ex_flag[first]
            pe0 = 0.0 if np.isnan(pe[first]) else pe[first]
            prev_el = np.sqrt(min(max(pe0, 0.0), 300000.0) / 300000.0)
            n = len(hist)
            for r in br:
                c = ex_id[r]; a, s = att.get(c, (0, 0))
                tg = tag_table[c, 0]; tn, ts = tags.get(tg, (0, 0))
                racc = lambda w: (sum(hist[-w:]) + prior * 2) / (min(n, w) + 2)
                out[r] = [np.log1p(min(a, 20)) / 3, (s + prior) / (a + 1), (ts + prior * 5) / (tn + 5),
                          np.log1p(tn) / 6, ex_sum / (bi + 1), np.log1p(q_count[c]) / 12,
                          racc(5), racc(200), prev_el]
            for r in br:                                   # cập nhật chỉ SAU KHI cả bundle đã xong
                c = ex_id[r]; a, s = att.get(c, (0, 0)); att[c] = (a + 1, s + y[r])
                tg = tag_table[c, 0]; tn, ts = tags.get(tg, (0, 0)); tags[tg] = (tn + 1, ts + y[r])
                hist.append(y[r])
    return out


def main():
    raw = t.make_raw(120)
    questions = pd.DataFrame({'question_id': np.arange(500), 'part': t.rng.randint(1, 8, 500)})
    tag_table = np.zeros((NUM_EXERCISES, 6), np.int64)
    tag_table[1:501] = t.rng.randint(0, 20, (500, 6))                # ít tag -> nhiều lần lặp lại, kiểm tra kỹ hơn
    base, _ = prepare_base(raw)
    users = base['user_id'].unique()
    train_mask = base['user_id'].isin(t.rng.choice(users, 80, replace=False)).values
    F, stats = build(base, train_mask=train_mask, questions=questions)
    prior = float(stats['prior'])
    E, es = build_extra(base, F, tag_table, train_mask, prior)
    ref = brute(base, F, tag_table, prior, es['q_count'])
    err = np.abs(E - ref).max(axis=0)
    for name, e in zip(EXTRA_NAMES, err):
        print(f"  {name:12s} sai lệch lớn nhất so với cách tính tay: {e:.2e}")
    assert err.max() < 1e-5, "đặc trưng vector hóa KHÔNG khớp cách tính tay"
    print("khớp cách tính tay trên", len(base), "dòng,", len(users), "user")

    # không rò rỉ qua đáp án của cùng bundle / bundle sau
    ok = [uid for uid in users if len(np.unique(F['bid'][F['user'] == uid])) >= 4][:25]
    for uid in ok:
        rows = np.flatnonzero(F['user'] == uid)
        bids = np.unique(F['bid'][rows]); b0 = bids[len(bids) // 2]
        flip = rows[F['bid'][rows] >= b0]
        base2 = base.copy()
        base2.loc[flip, 'answered_correctly'] = 1 - base2.loc[flip, 'answered_correctly'].values
        F2, _ = build(base2, stats=stats)
        E2, _ = build_extra(base2, F2, tag_table, train_mask, prior)
        upto = rows[F['bid'][rows] <= b0]
        assert np.abs(E2[upto] - E[upto]).max() == 0, f"RÒ RỈ ở user {uid}"
        after = rows[F['bid'][rows] > b0]
        assert len(after) == 0 or np.abs(E2[after] - E[after]).max() > 0
    print(f"không rò rỉ: đã kiểm tra {len(ok)} user")
    print("TẤT CẢ KIỂM TRA ĐẶC TRƯNG V4 ĐỀU QUA")


if __name__ == '__main__':
    main()
