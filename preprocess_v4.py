import os
import numpy as np
import pandas as pd
from features import (read_train, prepare_base, build, NUM_EXERCISES)
from features_v4 import build_extra

# ====================== CẤU HÌNH ======================
DATA_DIR = os.environ.get('RIIID_DIR', '/kaggle/input/riiid-test-answer-prediction')
NROWS = int(os.environ.get('RIIID_NROWS', 15_000_000))   # PHẢI dùng lại đúng giá trị này ở notebook suy luận
OUT_DIR = os.environ.get('RIIID_OUT', '.')
MAX_LEN = int(os.environ.get('RIIID_MAXLEN', 200))     # độ dài chuỗi (thử 400 để so sánh); model có pos_embed 512
VAL_FRAC = 0.2
SEED = 42
MAX_TAGS = 6
# =======================================================

print("Đang đọc dữ liệu...")
df = read_train(f'{DATA_DIR}/train.csv', NROWS)
questions = pd.read_csv(f'{DATA_DIR}/questions.csv')

df, lec_total = prepare_base(df)

# bảng tag của câu hỏi (index = content_id + 1, 0 = pad)
tag_table = np.zeros((NUM_EXERCISES, MAX_TAGS), dtype=np.int64)
for qid, tags in zip(questions['question_id'].values, questions['tags'].fillna('').values):
    ids = [int(t) + 1 for t in str(tags).split() if t.strip().lstrip('-').isdigit()][:MAX_TAGS]
    tag_table[qid + 1, :len(ids)] = ids
np.save(os.path.join(OUT_DIR, 'question_tags.npy'), tag_table)

# chia train/val THEO USER
rng = np.random.RandomState(SEED)
all_users = df['user_id'].unique()
val_users = rng.choice(all_users, size=int(len(all_users) * VAL_FRAC), replace=False)
is_val = df['user_id'].isin(val_users).values
print(f"Số user: {len(all_users)} | user val: {len(val_users)} | dòng val: {is_val.sum()}")

print("Đang tính đặc trưng (mức bundle, chống rò rỉ)...")
F, stats = build(df, stats=None, train_mask=~is_val, questions=questions)
E, extra_stats = build_extra(df, F, tag_table, ~is_val, float(stats['prior']))
F['feats'] = np.concatenate([F['feats'], E], axis=1)             # 11 đặc trưng gốc + 9 đặc trưng bổ sung
print(f"Số đặc trưng số học: {F['feats'].shape[1]}")
np.savez(os.path.join(OUT_DIR, 'stats_v4.npz'), **stats, **extra_stats)
print("Đã lưu stats_v4.npz và question_tags.npy")

# ============ CẮT CHUỖI + PADDING PHẢI ============
N = len(F['user'])
slot = F['cnt'] % MAX_LEN
chunk_flag = slot == 0
chunk_id = np.cumsum(chunk_flag) - 1
n_chunks = int(chunk_id.max()) + 1

chunk_first_ts = F['ts'][chunk_flag]
time_min = np.clip((F['ts'] - chunk_first_ts[chunk_id]) / 60000.0, 0, 1e5).astype(np.float32)
# vị trí (trong chunk) của dòng đầu bundle: câu hỏi chỉ được nhìn các bộ nhớ ở vị trí <= bstart
chunk_start_pos = (F['cnt'] // MAX_LEN) * MAX_LEN
bstart = np.maximum(F['cnt_b'] - chunk_start_pos, 0)


def to_grid(values, dtype):
    values = np.asarray(values)
    grid = np.zeros((n_chunks, MAX_LEN) + values.shape[1:], dtype=dtype)
    grid[chunk_id, slot] = values
    return grid


grids = {
    'exercise_id': to_grid(F['ex_id'], np.int32),
    'correctness': to_grid(F['y'], np.int8),
    'elapsed_time': to_grid(F['elapsed'], np.float32),
    'lag_time': to_grid(F['lag_time'], np.float32),
    'part': to_grid(F['part'], np.int8),
    'had_explanation': to_grid(F['expl'], np.int8),
    'difficulty': to_grid(F['diff'], np.float32),
    'user_acc': to_grid(F['user_acc'], np.float32),
    'time_min': to_grid(time_min, np.float32),
    'feats': to_grid(F['feats'], np.float32),
    'bstart': to_grid(bstart, np.int16),
}
chunk_user = np.zeros(n_chunks, dtype=np.int32); chunk_user[chunk_id] = F['user']
chunk_is_val = np.zeros(n_chunks, dtype=bool); chunk_is_val[chunk_id] = is_val

for name, sel in [('train', ~chunk_is_val), ('val', chunk_is_val)]:
    path = os.path.join(OUT_DIR, f'{name}_v4.npz')
    np.savez_compressed(path, user_id=chunk_user[sel], **{k: v[sel] for k, v in grids.items()})
    print(f"Đã lưu {path}: {int(sel.sum())} chuỗi")
print("Hoàn tất!")
