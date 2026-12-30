import numpy as np
import librosa
from . import config


def fix_length(y: np.ndarray, target_len: int) -> np.ndarray:
    """Cắt hoặc đệm 0 để đoạn âm thanh luôn đủ độ dài target_len."""
    if len(y) < target_len:
        return np.pad(y, (0, target_len - len(y)))
    return y[:target_len]


def wav_to_logmel(y: np.ndarray, sr: int) -> np.ndarray:
    """Trả về Log-Mel Spectrogram shape (1, N_MELS, TARGET_FRAMES), giá trị [0, 1]."""
    if sr != config.SR:
        y = librosa.resample(y=y, orig_sr=sr, target_sr=config.SR)

    if y.ndim > 1:
        y = np.mean(y, axis=-1)

    y = y.astype(np.float32)
    y = fix_length(y, config.CLIP_SAMPLES)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=config.SR,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS,
    )

    # Tránh chia lệch khi gặp đoạn im lặng hoàn toàn
    if np.max(mel) <= 1e-10:
        return np.zeros((1, config.N_MELS, config.TARGET_FRAMES), dtype=np.float32)

    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    mel_norm = (mel_db + 80.0) / 80.0  # [-80, 0] -> [0, 1]

    # Cố định số cột thời gian = TARGET_FRAMES
    frames = mel_norm.shape[1]
    if frames < config.TARGET_FRAMES:
        mel_norm = np.pad(mel_norm, ((0, 0), (0, config.TARGET_FRAMES - frames)))
    else:
        mel_norm = mel_norm[:, :config.TARGET_FRAMES]

    return mel_norm[np.newaxis, :, :].astype(np.float32)
