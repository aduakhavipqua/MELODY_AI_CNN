from contextlib import asynccontextmanager
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import librosa
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from model_adapter import MusicModelAdapter

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ALLOWED_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"}
ALLOWED_WINDOWS = {"full", "mid3", "mid10"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    adapter = MusicModelAdapter()
    app.state.adapter = adapter
    app.state.song_path_map = {
        sid: Path(p) for sid, p in zip(adapter.song_ids, adapter.paths) if p
    }
    app.state.audio_playback_available = any(
        p.is_file() for p in app.state.song_path_map.values()
    )
    print(
        f"[Server] Đã nạp AudioCNN trên {adapter.device} | "
        f"{len(adapter.genres)} thể loại | "
        f"index_ready={adapter.index_ready} ({len(adapter.song_ids)} bài) | "
        f"playback={app.state.audio_playback_available}"
    )
    yield


app = FastAPI(
    title="Melody AI CNN API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _slice_window(y, sr: int, window_mode: str):
    total_samples = y.shape[-1]
    if window_mode == "mid3" and total_samples > 3 * sr:
        start = (total_samples - 3 * sr) // 2
        return y[..., start : start + 3 * sr]
    if window_mode == "mid10" and total_samples > 10 * sr:
        start = (total_samples - 10 * sr) // 2
        return y[..., start : start + 10 * sr]
    return y


def _decode_and_predict(
    adapter: MusicModelAdapter,
    audio_path: str,
    mode: str,
    window_mode: str,
    top_k: int,
) -> dict:
    t0 = time.perf_counter()
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=False)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Không giải mã được tệp âm thanh: {exc}",
        ) from exc

    if y.size == 0:
        raise HTTPException(status_code=400, detail="Tệp âm thanh rỗng.")

    y = _slice_window(y, int(sr), window_mode)

    try:
        result = adapter.predict(y, int(sr), mode=mode, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi khi chạy suy luận: {exc}",
        ) from exc

    result["window"] = window_mode
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result


@app.get("/", include_in_schema=False)
def root():
    index_file = STATIC_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    return {"message": "Melody AI CNN API đang chạy. Mở /docs để kiểm tra."}


@app.get("/health")
def health(request: Request):
    adapter: MusicModelAdapter = request.app.state.adapter
    return {
        "status": "ok",
        "model_ready": adapter.is_ready,
        "index_ready": adapter.index_ready,
        "audio_playback_available": bool(request.app.state.audio_playback_available),
        "device": str(adapter.device),
        "embed_dim": adapter.embed_dim,
        "num_songs": len(adapter.song_ids),
        "genres": adapter.genres,
        "audio_cfg": adapter.audio_cfg,
    }


@app.get("/songs")
def list_songs(
    request: Request,
    genre: Optional[str] = Query(default=None, description="Lọc theo thể loại"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
):
    adapter: MusicModelAdapter = request.app.state.adapter
    genre_filter = genre.strip().lower() if genre else None

    items = []
    for sid, title, g, pg in zip(
        adapter.song_ids,
        adapter.titles,
        adapter.song_genres,
        adapter.pred_genres,
    ):
        if genre_filter and g.lower() != genre_filter:
            continue
        items.append({
            "song_id": sid,
            "title": title,
            "genre": g,
            "pred_genre": pg,
        })

    return {
        "total": len(items),
        "offset": offset,
        "limit": limit,
        "songs": items[offset : offset + limit],
    }


@app.get("/audio/{song_id}")
def get_audio(song_id: str, request: Request):
    path_map: dict[str, Path] = request.app.state.song_path_map
    audio_path = path_map.get(song_id)
    if audio_path is None or not audio_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Không tìm thấy tệp âm thanh cho song_id='{song_id}'.",
        )
    return FileResponse(path=str(audio_path), filename=audio_path.name)


@app.post("/predict")
async def predict_audio(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("audio"),
    window: str = Form("full"),
    top_k: int = Form(5, ge=1, le=50),
):
    window_norm = (window or "full").strip().lower()
    if window_norm not in ALLOWED_WINDOWS:
        raise HTTPException(
            status_code=400,
            detail=f"Tham số window '{window}' không hợp lệ. Chọn một trong: {sorted(ALLOWED_WINDOWS)}",
        )

    ext = Path(file.filename or "").suffix.lower() or ".wav"
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' chưa hỗ trợ. Dùng một trong: {sorted(ALLOWED_EXTS)}",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Tệp tải lên đang rỗng.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Tệp âm thanh vượt quá giới hạn 25 MB.",
        )

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        adapter: MusicModelAdapter = request.app.state.adapter
        result = await run_in_threadpool(
            _decode_and_predict, adapter, tmp_path, mode, window_norm, top_k
        )
        result["filename"] = file.filename
        return result
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    uvicorn.run("server:app", host=host, port=port, reload=False)
