import random
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from . import config
from .audio_utils import wav_to_logmel


def spec_augment(spec: np.ndarray, freq_mask=16, time_mask=20) -> np.ndarray:
    """Che ngẫu nhiên 1 dải tần và 1 đoạn thời gian trên ảnh phổ."""
    out = spec.copy()
    _, n_mels, n_frames = out.shape

    f = random.randint(0, freq_mask)
    f0 = random.randint(0, n_mels - f)
    out[:, f0:f0 + f, :] = 0.0

    t = random.randint(0, time_mask)
    t0 = random.randint(0, n_frames - t)
    out[:, :, t0:t0 + t] = 0.0
    return out


class AudioDataset(Dataset):
    def __init__(self, items, is_train=True):
        """items: list các tuple (file_path, label_idx)"""
        self.items = items
        self.is_train = is_train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        y, sr = librosa.load(path, sr=config.SR, mono=True)

        if len(y) > config.CLIP_SAMPLES:
            if self.is_train:
                start = random.randint(0, len(y) - config.CLIP_SAMPLES)
            else:
                start = (len(y) - config.CLIP_SAMPLES) // 2
            y = y[start:start + config.CLIP_SAMPLES]

        spec = wav_to_logmel(y, sr)
        if self.is_train:
            spec = spec_augment(spec)

        return torch.from_numpy(spec), torch.tensor(label, dtype=torch.long)
