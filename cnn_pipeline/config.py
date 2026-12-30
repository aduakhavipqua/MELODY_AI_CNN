SR = 22050              # tần số lấy mẫu thống nhất (Hz)
CLIP_SEC = 3            # độ dài mỗi cửa sổ (giây)
CLIP_SAMPLES = SR * CLIP_SEC

N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128            # số dải tần Mel (chiều cao ảnh phổ)
TARGET_FRAMES = CLIP_SAMPLES // HOP_LENGTH + 1  # = 130 (chiều rộng ảnh phổ)

EMBED_DIM = 128         # kích thước vector embedding cho tìm kiếm tương đồng
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
SEED = 42
