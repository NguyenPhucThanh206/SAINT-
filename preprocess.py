import os
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get('RIIID_DIR', '/kaggle/input/competitions/riiid-test-answer-prediction')
NROWS = int(os.environ.get('RIIID_NROWS', 15_000_000))   # tăng lên 25-30M nếu RAM cho phép
OUT_DIR = os.environ.get('RIIID_OUT', '.')
MAX_LEN = 200
VAL_FRAC = 0.2
SEED = 42
DIFF_K = 20
ACC_K = 10
MAX_TAGS = 6
NUM_EXERCISES = 15000

print("Đang đọc dữ liệu...")
dtypes = {
    'row_id': 'int64', 'timestamp': 'int64', 'user_id': 'int32',
    'content_id': 'int32', 'content_type_id': 'int8',
    'answered_correctly': 'int8',
    'prior_question_elapsed_time': 'float32',
    'prior_question_had_explanation': 'boolean',
}
df = pd.read_csv(f'{DATA_DIR}/train.csv', nrows=NROWS, usecols=list(dtypes.keys()), dtype=dtypes)
questions = pd.read_csv(f'{DATA_DIR}/questions.csv')

df = df.sort_values(['user_id', 'timestamp', 'row_id']).reset_index(drop=True)

# [MỚI] Số bài giảng user đã xem TRƯỚC mỗi câu hỏi (tính trước khi bỏ lecture)
is_lec = (df['content_type_id'] == 1).astype(np.int32)
df['lec_cnt'] = is_lec.groupby(df['user_id']).cumsum().astype(np.float32)
df = df[df['content_type_id'] == 0].drop(columns='content_type_id').reset_index(drop=True)

# BẢNG TAGS CỦA CÂU HỎI (index = content_id + 1, 0 = pad)
tag_table = np.zeros((NUM_EXERCISES, MAX_TAGS), dtype=np.int64)
for qid, tags in zip(questions['question_id'].values, questions['tags'].fillna('').values):
    ids = [int(t) + 1 for t in str(tags).split() if t.strip().lstrip('-').isdigit()][:MAX_TAGS]
    tag_table[qid + 1, :len(ids)] = ids
np.save(os.path.join(OUT_DIR, 'question_tags.npy'), tag_table)
print(f"Đã lưu question_tags.npy | số tag tối đa: {tag_table.max()}")

# CHIA TRAIN/VAL THEO USER 
rng = np.random.RandomState(SEED)
all_users = df['user_id'].unique()
val_users = rng.choice(all_users, size=int(len(all_users) * VAL_FRAC), replace=False)
is_val = df['user_id'].isin(val_users).values
print(f"Số user: {len(all_users)} | user val: {len(val_users)} | dòng val: {is_val.sum()}")

uid = df['user_id']
g = df.groupby('user_id')
ac = df['answered_correctly'].astype(np.int32)

# ĐẶC TRƯNG THỜI GIAN CƠ BẢN
print("Đang tính đặc trưng thời gian...")
lag_ms = (df['timestamp'] - g['timestamp'].shift(1)).fillna(0)
df['lag_time'] = np.sqrt(lag_ms.clip(0, 86400000.0) / 86400000.0).astype(np.float32)

el = g['prior_question_elapsed_time'].shift(-1).fillna(0)
df['elapsed_time'] = np.sqrt(el.clip(0, 300000.0) / 300000.0).astype(np.float32)
df['had_explanation'] = (
    g['prior_question_had_explanation'].shift(-1).fillna(False).astype(np.int8) + 1
).astype(np.int8)

# THỐNG KÊ CÂU HỎI (CHỈ TỪ TRAIN)
print("Đang tính thống kê câu hỏi (chỉ trên train)...")
train_part = df.loc[~is_val]
prior = float(train_part['answered_correctly'].mean())

qs = train_part.groupby('content_id')['answered_correctly'].agg(['sum', 'count'])
difficulty_map = np.sqrt(1.0 - (qs['sum'] + prior * DIFF_K) / (qs['count'] + DIFF_K))
df['difficulty'] = df['content_id'].map(difficulty_map).fillna(np.sqrt(1.0 - prior)).astype(np.float32)

# [MỚI] thời gian làm bài trung bình của từng câu (làm mượt về trung bình toàn cục)
g_el = float(train_part['elapsed_time'].mean())
qe = train_part.groupby('content_id')['elapsed_time'].agg(['sum', 'count'])
q_el_map = (qe['sum'] + g_el * DIFF_K) / (qe['count'] + DIFF_K)
df['q_elapsed'] = df['content_id'].map(q_el_map).fillna(g_el).astype(np.float32)

part_map = questions.set_index('question_id')['part']
df['part'] = df['content_id'].map(part_map).fillna(1).astype(np.int8)
df['content_id'] = (df['content_id'] + 1).astype(np.int32)

# ============ ĐẶC TRƯNG NĂNG LỰC (đều chỉ dùng dữ liệu TRƯỚC câu hiện tại) ============
print("Đang tính đặc trưng năng lực...")
cs = ac.groupby(uid).cumsum()
excl = cs - ac                         # tổng số câu đúng trước câu i
cnt = g.cumcount()
df['user_acc'] = ((excl + prior * ACC_K) / (cnt + ACC_K)).astype(np.float32)

def recent_acc(w, k=2):
    s = excl - excl.groupby(uid).shift(w).fillna(0)       # số đúng trong w câu gần nhất
    n = np.minimum(cnt, w)
    return ((s + prior * k) / (n + k)).astype(np.float32)

acc10 = recent_acc(10)
acc50 = recent_acc(50)

pcs = ac.groupby([uid, df['part']]).cumsum() - ac
pcnt = df.groupby(['user_id', 'part']).cumcount()
part_acc = ((pcs + prior * 5) / (pcnt + 5)).astype(np.float32)

attempt = df.groupby(['user_id', 'content_id']).cumcount()       # số lần user đã làm lại câu này
attempt_f = (np.log1p(attempt.clip(0, 20)) / 3.0).astype(np.float32)

lec_f = (np.log1p(df['lec_cnt']) / 5.0).astype(np.float32)

# lag chuẩn: bỏ phần thời gian làm câu trước (prior_question_elapsed_time) ra khỏi khoảng cách timestamp
lag_adj = (lag_ms - df['prior_question_elapsed_time'].fillna(0)).clip(0, 2.6e9)
lag_adj_f = (np.log1p(lag_adj / 1000.0) / 15.0).astype(np.float32)

cnt_f = (np.log1p(cnt) / 10.0).astype(np.float32)
since_first = (df['timestamp'] - g['timestamp'].transform('first')) / 3.6e6
since_first_f = (np.log1p(since_first.clip(0, 1e5)) / 10.0).astype(np.float32)

pe = np.sqrt(df['prior_question_elapsed_time'].fillna(0).clip(0, 300000.0) / 300000.0)
user_mean_el = (pe.groupby(uid).cumsum() / (cnt + 1)).astype(np.float32)

feat_cols = [acc10, acc50, part_acc, attempt_f, lec_f, lag_adj_f,
             df['q_elapsed'], cnt_f, since_first_f, user_mean_el]
feats = np.stack([np.asarray(c, dtype=np.float32) for c in feat_cols], axis=1)   # (N, 10)
NUM_FEATS = feats.shape[1]
print(f"Số đặc trưng số học thêm: {NUM_FEATS}")

# CẮT CHUỖI + PADDING PHẢI 
print("Đang cắt chuỗi...")
slot = g.cumcount().values % MAX_LEN
chunk_id = (slot == 0).cumsum() - 1
n_chunks = int(chunk_id.max()) + 1

chunk_first_ts = df.groupby(chunk_id)['timestamp'].transform('first')
time_min = ((df['timestamp'] - chunk_first_ts) / 60000.0).clip(0, 1e5).astype(np.float32)

def to_grid(values, dtype):
    grid = np.zeros((n_chunks, MAX_LEN) + np.asarray(values).shape[1:], dtype=dtype)
    grid[chunk_id, slot] = np.asarray(values)
    return grid

grids = {
    'exercise_id':     to_grid(df['content_id'].values, np.int32),
    'correctness':     to_grid(df['answered_correctly'].values, np.int8),
    'elapsed_time':    to_grid(df['elapsed_time'].values, np.float32),
    'lag_time':        to_grid(df['lag_time'].values, np.float32),
    'part':            to_grid(df['part'].values, np.int8),
    'had_explanation': to_grid(df['had_explanation'].values, np.int8),
    'difficulty':      to_grid(df['difficulty'].values, np.float32),
    'user_acc':        to_grid(df['user_acc'].values, np.float32),
    'time_min':        to_grid(time_min.values, np.float32),
    'feats':           to_grid(feats, np.float32),
}

chunk_user = np.zeros(n_chunks, dtype=np.int32)
chunk_user[chunk_id] = df['user_id'].values
chunk_is_val = np.zeros(n_chunks, dtype=bool)
chunk_is_val[chunk_id] = is_val

for name, sel in [('train', ~chunk_is_val), ('val', chunk_is_val)]:
    path = os.path.join(OUT_DIR, f'{name}_processed.npz')
    np.savez_compressed(path, user_id=chunk_user[sel], **{k: v[sel] for k, v in grids.items()})
    print(f"Đã lưu {path}: {int(sel.sum())} chuỗi")

print("Hoàn tất!")