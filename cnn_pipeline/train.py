import os
import random
from pathlib import Path
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from . import config
from .dataset import AudioDataset
from .model import AudioCNN


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_valid_tracks(data_dir: str):
    root = Path(data_dir)
    genres = sorted([d.name for d in root.iterdir() if d.is_dir()])
    label_to_idx = {g: i for i, g in enumerate(genres)}
    tracks = []

    for g in genres:
        for p in sorted((root / g).iterdir()):
            if p.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg"}:
                continue
            try:
                _ = librosa.get_duration(path=str(p))
                tracks.append((str(p), label_to_idx[g]))
            except Exception:
                print(f"[Bỏ qua file lỗi] {p}")
    return tracks, genres


def main(data_dir="data/genres_original", out_path="artifacts/best_cnn.pt"):
    seed_everything(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang dùng thiết bị: {device}")

    tracks, genres = collect_valid_tracks(data_dir)
    labels = [y for _, y in tracks]

    # Chia theo BÀI HÁT GỐC (70% train / 15% val / 15% test) -> không rò rỉ
    train_items, temp_items = train_test_split(
        tracks, test_size=0.30, stratify=labels, random_state=config.SEED
    )
    temp_labels = [y for _, y in temp_items]
    val_items, test_items = train_test_split(
        temp_items, test_size=0.50, stratify=temp_labels, random_state=config.SEED
    )

    train_loader = DataLoader(AudioDataset(train_items, is_train=True),
                              batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(AudioDataset(val_items, is_train=False),
                            batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(AudioDataset(test_items, is_train=False),
                             batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    model = AudioCNN(num_classes=len(genres), embed_dim=config.EMBED_DIM).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)

    os.makedirs(Path(out_path).parent, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        train_loss, train_correct, total = 0.0, 0, 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{config.EPOCHS}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _ = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            train_correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)
        scheduler.step()

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x)
                val_correct += (logits.argmax(1) == y).sum().item()
                val_total += x.size(0)

        val_acc = val_correct / val_total
        print(f"Epoch {epoch:02d} | train_loss={train_loss/total:.4f} "
              f"| train_acc={train_correct/total:.3f} | val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "genres": genres,
                "audio_cfg": {
                    "sr": config.SR,
                    "clip_sec": config.CLIP_SEC,
                    "n_fft": config.N_FFT,
                    "hop_length": config.HOP_LENGTH,
                    "n_mels": config.N_MELS,
                    "embed_dim": config.EMBED_DIM,
                },
            }, out_path)

    # Đánh giá cuối cùng trên tập test chưa từng thấy
    ckpt = torch.load(out_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            test_correct += (logits.argmax(1) == y).sum().item()
            test_total += x.size(0)
    print(f"Hoàn tất! Best val_acc={best_val_acc:.3f} | Test acc={test_correct/test_total:.3f}")


if __name__ == "__main__":
    main()
