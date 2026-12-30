import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class AudioCNN(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, pool=True),      # (32, 64, 65)
            ConvBlock(32, 64, pool=True),     # (64, 32, 32)
            ConvBlock(64, 128, pool=True),    # (128, 16, 16)
            ConvBlock(128, 256, pool=False),  # (256, 16, 16)
            nn.AdaptiveAvgPool2d((1, 1)),     # (256, 1, 1)
        )
        self.dropout = nn.Dropout(0.3)
        self.embed_layer = nn.Linear(256, embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        h = self.features(x).flatten(1)
        emb = self.embed_layer(self.dropout(h))
        logits = self.classifier(self.dropout(F.relu(emb)))
        return logits, emb

    def encode(self, x):
        """Trả về vector embedding đã chuẩn hóa L2 để tính Cosine Similarity."""
        _, emb = self.forward(x)
        return F.normalize(emb, p=2, dim=1)

