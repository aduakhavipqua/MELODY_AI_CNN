import os
from pathlib import Path
import numpy as np
import librosa
import torch
from tqdm import tqdm

from . import config
from .audio_utils import wav_to_logmel
from .model import AudioCNN


AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}


def extract_chunks(y: np.ndarray, max_chunks: int = 10) -> list[np.ndarray]:
    """Cắt audio thành các đoạn CLIP_SAMPLES không chồng lặp."""
    if len(y) < config.CLIP_SAMPLES:
        return [y]

    n_chunks = len(y) // config.CLIP_SAMPLES
    starts = [k * config.CLIP_SAMPLES for k in range(n_chunks)]
    if n_chunks > max_chunks:
        idxs = np.linspace(0, n_chunks - 1, max_chunks, dtype=int)
        starts = [starts[i] for i in idxs]
    return [y[s : s + config.CLIP_SAMPLES] for s in starts]


@torch.no_grad()
def encode_waveform(model, y: np.ndarray, sr: int, device, max_chunks: int = 10):
    if sr != config.SR:
        y = librosa.resample(y=y, orig_sr=sr, target_sr=config.SR)
    if y.ndim > 1:
        y = np.mean(y, axis=-1)

    chunks = extract_chunks(y, max_chunks=max_chunks)
    specs = np.stack([wav_to_logmel(c, config.SR) for c in chunks])
    x = torch.from_numpy(specs).to(device)

    logits, emb = model(x)
    probs = torch.softmax(logits, dim=1).mean(dim=0).cpu().numpy()

    emb_norm = torch.nn.functional.normalize(emb, p=2, dim=1).cpu().numpy()
    song_vec = emb_norm.mean(axis=0)
    norm = np.linalg.norm(song_vec)
    if norm > 1e-12:
        song_vec = song_vec / norm
    return probs, song_vec.astype(np.float32)


def build_index(
    data_dir: str = "data/genres_original",
    ckpt_path: str = "artifacts/best_cnn.pt",
    out_path: str = "artifacts/song_index.npz",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    genres = list(ckpt["genres"])
    embed_dim = ckpt["audio_cfg"]["embed_dim"]

    model = AudioCNN(num_classes=len(genres), embed_dim=embed_dim).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    root = Path(data_dir)
    audio_files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not audio_files:
        raise RuntimeError(f"Không tìm thấy tệp âm thanh trong {data_dir}")

    embeddings, song_ids, titles, folder_genres, pred_genres, paths = (
        [], [], [], [], [], []
    )

    for idx, p in enumerate(tqdm(audio_files, desc="Đang tạo song_index")):
        try:
            y, sr = librosa.load(str(p), sr=config.SR, mono=True)
            if len(y) == 0:
                continue
            probs, vec = encode_waveform(model, y, sr, device)
        except Exception as e:
            print(f"[Bỏ qua file lỗi] {p}: {e}")
            continue

        embeddings.append(vec)
        song_ids.append(f"song_{idx:05d}")
        titles.append(p.stem)
        folder_genres.append(p.parent.name if p.parent != root else "unknown")
        pred_genres.append(genres[int(np.argmax(probs))])
        paths.append(str(p))

    os.makedirs(Path(out_path).parent, exist_ok=True)
    np.savez(
        out_path,
        embeddings=np.stack(embeddings).astype(np.float32),
        song_ids=np.array(song_ids),
        titles=np.array(titles),
        genres=np.array(folder_genres),
        pred_genres=np.array(pred_genres),
        paths=np.array(paths),
    )
    print(f"Đã lưu {len(embeddings)} bài hát vào {out_path} (dim={embed_dim})")


if __name__ == "__main__":
    build_index()
