"""
Kiểm tra mặt nạ bundle của model_v3 (cần torch; chạy được trên CPU, vài giây):
đổi đáp án / thời gian / việc xem giải thích của các dòng từ vị trí t trở đi KHÔNG được làm đổi
dự đoán của các câu hỏi thuộc bundle bắt đầu tại t hoặc các bundle trước đó.
Chạy: python test_no_leak.py
"""
import numpy as np
import torch
from model_v4 import SAINTPlus

torch.manual_seed(0)
rng = np.random.RandomState(0)
B, S, F = 6, 48, 20
tags = torch.randint(0, 30, (15000, 6))
model = SAINTPlus(tags, num_feats=F, d_model=32, num_heads=4, num_layers=2, dropout=0.0,
                  use_lstm=True, use_time_attn=True).eval()

# dựng các bundle ngẫu nhiên (1-4 câu) cho từng chuỗi
bstart = np.zeros((B, S), np.int64)
starts_all = []
for b in range(B):
    p, starts = 0, []
    while p < S:
        k = int(rng.randint(1, 5)); starts.append(p)
        bstart[b, p:p + k] = p; p += k
    starts_all.append(starts)

def rand_batch():
    return dict(
        ex=torch.randint(1, 500, (B, S)), corr=torch.randint(0, 2, (B, S)),
        el=torch.rand(B, S), lag=torch.rand(B, S), part=torch.randint(1, 8, (B, S)),
        expl=torch.randint(1, 3, (B, S)), diff=torch.rand(B, S), ua=torch.rand(B, S),
        tmin=torch.cumsum(torch.rand(B, S) * 30, 1), feats=torch.rand(B, S, F),
        bstart=torch.from_numpy(bstart))

def run(d):
    with torch.no_grad():
        return model(d['ex'], d['corr'], d['el'], d['lag'], d['part'], d['expl'],
                     d['diff'], d['ua'], d['tmin'], d['feats'], d['bstart'])

base = rand_batch(); out0 = run(base)
worst, moved = 0.0, 0.0
for b in range(B):
    t = starts_all[b][len(starts_all[b]) // 2]          # đầu một bundle ở giữa chuỗi
    pert = {k: v.clone() for k, v in base.items()}
    pert['corr'][b, t:] = 1 - pert['corr'][b, t:]
    pert['el'][b, t:] = torch.rand(S - t)
    pert['expl'][b, t:] = 3 - pert['expl'][b, t:]
    out1 = run(pert)
    safe = torch.from_numpy(bstart[b] <= t)              # bundle bắt đầu tại t và các bundle trước
    worst = max(worst, (out0[b][safe] - out1[b][safe]).abs().max().item())
    moved = max(moved, (out0[b][~safe] - out1[b][~safe]).abs().max().item())
print(f"Thay đổi lớn nhất ở các dòng PHẢI bất biến: {worst:.2e}")
print(f"Thay đổi lớn nhất ở các bundle sau (đối chứng, phải > 0): {moved:.2e}")
assert worst < 1e-5, "RÒ RỈ: dự đoán phụ thuộc vào đáp án của cùng bundle / tương lai"
assert moved > 1e-6, "đối chứng thất bại: mô hình không phụ thuộc lịch sử"
print("QUA: mô hình không nhìn thấy đáp án của cùng bundle.")
