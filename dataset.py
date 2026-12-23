import numpy as np
import torch
from torch.utils.data import Dataset

LONG_KEYS = ['exercise_id', 'correctness', 'part', 'had_explanation']
FLOAT_KEYS = ['elapsed_time', 'lag_time', 'difficulty', 'user_acc', 'time_min', 'feats']


class RiiidDataset(Dataset):
    def __init__(self, npz_path):
        print(f"Đang tải dữ liệu từ {npz_path}...")
        data = np.load(npz_path)
        self.data = {k: data[k] for k in LONG_KEYS + FLOAT_KEYS}
        print(f"  -> {len(self)} chuỗi | feats: {self.data['feats'].shape}")

    def __len__(self):
        return len(self.data['exercise_id'])

    def __getitem__(self, idx):
        item = {}
        for k in LONG_KEYS:
            item[k] = torch.from_numpy(self.data[k][idx].astype(np.int64))
        for k in FLOAT_KEYS:
            item[k] = torch.from_numpy(self.data[k][idx])
        return item