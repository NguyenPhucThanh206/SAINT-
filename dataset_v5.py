import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset


LONG_KEYS = {'nn_content_id', 'nn_correctness', 'nn_part', 'nn_had_explanation',
             'nn_user_answer', 'nn_bundle_start', 'row_id', 'user_id'}


class RiiidDataset(Dataset):
    def __init__(self, path, num_features=None):
        path = Path(path)
        self.path = path
        if path.is_dir():
            self.data = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False)
                         for p in sorted(path.glob('*.npy'))}
        else:
            with np.load(path, allow_pickle=False) as archive:
                self.data = {key: archive[key] for key in archive.files}
        self.num_features = num_features
        if num_features is not None and self.data['rolling_features'].shape[-1] < num_features:
            raise ValueError('Dataset is missing requested rolling features')

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.path.is_dir():
            # Spawned DataLoader workers reopen files instead of copying all mapped data.
            state.pop('data')
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if 'data' not in state:
            self.data = {p.stem: np.load(p, mmap_mode='r', allow_pickle=False)
                         for p in sorted(self.path.glob('*.npy'))}

    def close(self):
        for array in self.data.values():
            if isinstance(array, np.memmap):
                array._mmap.close()
        self.data.clear()

    def __len__(self):
        return len(self.data['target'])

    def __getitem__(self, index):
        result = {}
        for key, array in self.data.items():
            dtype = np.int64 if key in LONG_KEYS else (bool if key == 'loss_mask' else np.float32)
            value = array[index]
            if key == 'rolling_features' and self.num_features is not None:
                value = value[..., :self.num_features]
            # Copy just this sample: read-only mmap storage must never be mutated by torch.
            result[key] = torch.from_numpy(np.array(value, dtype=dtype, copy=True))
        return result
