from pathlib import Path
from typing import Optional
import numpy as np
import librosa
import torch
import torch.nn.functional as F

from cnn_pipeline import config
from cnn_pipeline.audio_utils import wav_to_logmel
from cnn_pipeline.model import AudioCNN

BASE_DIR = Path(__file__).resolve().parent


class MusicModelAdapter:
    """Adapter suy luận thật bằng AudioCNN (phân loại thể loại + Cosine Similarity)."""

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        index_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.ckpt_path = Path(ckpt_path) if ckpt_path else BASE_DIR / "artifacts" / "best_cnn.pt"
        self.index_path = Path(index_path) if index_path else BASE_DIR / "artifacts" / "song_index.npz"
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model: Optional[AudioCNN] = None
        self.genres: list[str] = []
        self.audio_cfg: dict = {}
        self.embed_dim: int = config.EMBED_DIM

        self.embeddings: Optional[np.ndarray] = None
        self.song_ids: list[str] = []
        self.titles: list[str] = []
        self.song_genres: list[str] = []
        self.pred_genres: list[str] = []
        self.paths: list[str] = []

        self._load_model()
        self._load_index()

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    @property
    def index_ready(self) -> bool:
        return self.embeddings is not None and len(self.song_ids) > 0

    def _load_model(self) -> None:
        if not self.ckpt_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint CNN: {self.ckpt_path}. "
                "Hãy chạy `python -m cnn_pipeline.train` trước."
            )

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        self.genres = list(ckpt["genres"])
        self.audio_cfg = dict(ckpt["audio_cfg"])
        self.embed_dim = int(self.audio_cfg["embed_dim"])

        for key, cur_val in (
            ("sr", config.SR),
            ("clip_sec", config.CLIP_SEC),
            ("n_fft", config.N_FFT),
            ("hop_length", config.HOP_LENGTH),
            ("n_mels", config.N_MELS),
        ):
            if key in self.audio_cfg and int(self.audio_cfg[key]) != cur_val:
                raise ValueError(
                    f"Lệch tham số {key}: checkpoint={self.audio_cfg[key]}, config={cur_val}"
                )

        model = AudioCNN(num_classes=len(self.genres), embed_dim=self.embed_dim).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        self.model = model

    def _load_index(self) -> None:
        if not self.index_path.exists():
            print(
                f"[Cảnh báo] Chưa có {self.index_path}. "
                "Phân loại thể loại vẫn chạy được, nhưng cần chạy "
                "`python -m cnn_pipeline.build_index` để bật tìm bài tương tự."
            )
            return

        with np.load(self.index_path, allow_pickle=False) as d:
            embs = d["embeddings"].astype(np.float32)
            if embs.ndim != 2 or embs.shape[1] != self.embed_dim:
                raise ValueError(
                    f"Embedding trong {self.index_path} có shape {embs.shape}, "
                    f"không khớp embed_dim={self.embed_dim} (có thể đang sót index 64 chiều cũ). "
                    "Hãy chạy lại `python -m cnn_pipeline.build_index`."
                )

            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            self.embeddings = embs / norms

            n = embs.shape[0]
            files = set(d.files)
            self.song_ids = [str(x) for x in d["song_ids"]] if "song_ids" in files else [f"song_{i:05d}" for i in range(n)]
            self.titles = [str(x) for x in d["titles"]] if "titles" in files else list(self.song_ids)
            self.song_genres = [str(x) for x in d["genres"]] if "genres" in files else ["unknown"] * n
            self.pred_genres = [str(x) for x in d["pred_genres"]] if "pred_genres" in files else ["unknown"] * n
            self.paths = [str(x) for x in d["paths"]] if "paths" in files else [""] * n

    def _to_mono_resampled(self, waveform, sample_rate: int) -> np.ndarray:
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().cpu().numpy()
        y = np.asarray(waveform, dtype=np.float32)

        if y.size == 0:
            raise ValueError("Waveform đầu vào đang rỗng.")
        if y.ndim == 2:
            # Hỗ trợ cả (samples, channels) từ soundfile và (channels, samples) từ librosa
            y = y.mean(axis=0) if y.shape[0] <= y.shape[1] else y.mean(axis=1)
        elif y.ndim > 2:
            raise ValueError(f"Waveform phải là mảng 1D hoặc 2D, nhận được shape {y.shape}.")

        if sample_rate != config.SR:
            y = librosa.resample(y=y, orig_sr=sample_rate, target_sr=config.SR)
        return y

    def _extract_chunks(self, y: np.ndarray, max_chunks: int = 10) -> list[np.ndarray]:
        if len(y) < config.CLIP_SAMPLES:
            return [y]
        n_chunks = len(y) // config.CLIP_SAMPLES
        starts = [k * config.CLIP_SAMPLES for k in range(n_chunks)]
        if n_chunks > max_chunks:
            idxs = np.linspace(0, n_chunks - 1, max_chunks, dtype=int)
            starts = [starts[i] for i in idxs]
        return [y[s : s + config.CLIP_SAMPLES] for s in starts]

    @torch.no_grad()
    def encode(self, waveform, sample_rate: int, max_chunks: int = 10):
        y = self._to_mono_resampled(waveform, sample_rate)
        chunks = self._extract_chunks(y, max_chunks=max_chunks)
        specs = np.stack([wav_to_logmel(c, config.SR) for c in chunks])
        x = torch.from_numpy(specs).to(self.device)

        logits, emb = self.model(x)
        probs = torch.softmax(logits, dim=1).mean(dim=0).cpu().numpy()

        emb_norm = F.normalize(emb, p=2, dim=1).cpu().numpy()
        song_vec = emb_norm.mean(axis=0)
        norm = np.linalg.norm(song_vec)
        if norm > 1e-12:
            song_vec = song_vec / norm
        return probs, song_vec.astype(np.float32)

    def predict(
        self,
        waveform,
        sample_rate: int,
        mode: str = "audio",
        top_k: int = 5,
    ) -> dict:
        if not self.is_ready:
            raise RuntimeError("Mô hình CNN chưa được nạp.")

        probs, query_vec = self.encode(waveform, sample_rate)
        top_genre_idx = np.argsort(-probs)
        predicted_genre = self.genres[int(top_genre_idx[0])]
        confidence = float(probs[int(top_genre_idx[0])])

        top_genres = [
            {"genre": self.genres[int(i)], "probability": round(float(probs[int(i)]), 4)}
            for i in top_genre_idx[:3]
        ]

        matches = []
        if self.index_ready:
            scores = self.embeddings @ query_vec
            k = max(1, min(int(top_k), len(scores)))
            top_indices = np.argsort(-scores)[:k]
            for i in top_indices:
                cos_score = float(scores[int(i)])
                matches.append({
                    "song_id": self.song_ids[int(i)],
                    "title": self.titles[int(i)],
                    "genre": self.song_genres[int(i)],
                    "pred_genre": self.pred_genres[int(i)],
                    "path": self.paths[int(i)],
                    "score": round(cos_score, 4),
                    "audio_score": round(cos_score, 4),
                    "melody_score": None,
                    "lyrics_score": None,
                })

        mode_norm = (mode or "audio").lower()
        mode_note = None
        if mode_norm in {"melody", "humming", "lyrics", "hybrid", "all"}:
            mode_note = (
                "AudioCNN hiện chỉ phân loại thể loại và tìm bài tương đồng theo âm sắc/phổ "
                "(audio_score); chưa hỗ trợ so khớp giai điệu ngân nga hay lời bài hát."
            )

        return {
            "mode": mode_norm,
            "model_type": "AudioCNN",
            "predicted_genre": predicted_genre,
            "confidence": round(confidence, 4),
            "top_genres": top_genres,
            "index_ready": self.index_ready,
            "results": matches,
            "mode_note": mode_note,
        }


_default_adapter: Optional[MusicModelAdapter] = None


def get_adapter() -> MusicModelAdapter:
    global _default_adapter
    if _default_adapter is None:
        _default_adapter = MusicModelAdapter()
    return _default_adapter


def predict(waveform, sample_rate: int, mode: str = "audio", top_k: int = 5) -> dict:
    return get_adapter().predict(waveform, sample_rate, mode=mode, top_k=top_k)
