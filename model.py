import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel

from config import Config


class GPTEncoder(nn.Module):
    """First half of distilgpt2: embeddings + transformer blocks [0, split_layer)."""

    def __init__(self, gpt: GPT2LMHeadModel, cfg: Config):
        super().__init__()
        self.wte = gpt.transformer.wte
        self.wpe = gpt.transformer.wpe
        self.drop = gpt.transformer.drop
        self.blocks = nn.ModuleList(
            list(gpt.transformer.h[: cfg.split_layer])
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        pos_ids = torch.arange(0, S, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        h = self.wte(input_ids) + self.wpe(pos_ids)
        h = self.drop(h)
        for block in self.blocks:
            h = block(
                h,
                layer_past=None,
                attention_mask=None,
                head_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                use_cache=False,
                output_attentions=False,
            )
        return h  # (B, S, hidden_dim)


class GPTDecoder(nn.Module):
    """Second half of distilgpt2: transformer blocks [split_layer, N) + ln_f + lm_head."""

    def __init__(self, gpt: GPT2LMHeadModel, cfg: Config):
        super().__init__()
        self.blocks = nn.ModuleList(
            list(gpt.transformer.h[cfg.split_layer :])
        )
        self.ln_f = gpt.transformer.ln_f
        self.lm_head = gpt.lm_head

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            h = block(
                h,
                layer_past=None,
                attention_mask=None,
                head_mask=None,
                encoder_hidden_states=None,
                encoder_attention_mask=None,
                use_cache=False,
                output_attentions=False,
            )
        h = self.ln_f(h)
        logits = self.lm_head(h)
        return logits  # (B, S, vocab_size)


class ImageDecoder(nn.Module):
    """Projects hidden states to 2D image-word tokens: (B, S, hidden) -> (B, S, C, H, W)."""

    def __init__(self, cfg: Config):
        super().__init__()
        img_pixels = cfg.image_size * cfg.image_size
        self.image_size = cfg.image_size
        self.channels = cfg.image_channels

        self.project = nn.Sequential(
            nn.Linear(cfg.hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, img_pixels),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, cfg.image_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, S, _ = h.shape
        x = self.project(h)                               # (B, S, 64)
        x = x.view(B * S, 1, self.image_size, self.image_size)
        x = self.refine(x)                                 # (B*S, C, 8, 8)
        return x.view(B, S, self.channels, self.image_size, self.image_size)


class ImageEncoder(nn.Module):
    """Encodes 2D image-word tokens back to hidden states: (B, S, C, H, W) -> (B, S, hidden)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.image_size = cfg.image_size
        self.channels = cfg.image_channels

        flat_dim = 32 * cfg.image_size * cfg.image_size  # 32 * 8 * 8 = 2048

        self.conv = nn.Sequential(
            nn.Conv2d(cfg.image_channels, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.project = nn.Linear(flat_dim, cfg.hidden_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, S, C, H, W = images.shape
        x = images.view(B * S, C, H, W)
        x = self.conv(x)                           # (B*S, 32, 8, 8)
        x = x.flatten(1)                            # (B*S, 2048)
        x = self.project(x)                         # (B*S, hidden_dim)
        return x.view(B, S, -1)


class VisualLanguageModel(nn.Module):
    """
    Full pipeline:
        input_ids -> GPTEncoder -> ImageDecoder -> 2D tokens -> ImageEncoder -> GPTDecoder -> logits
    """

    def __init__(self, cfg: Config):
        super().__init__()
        gpt = GPT2LMHeadModel.from_pretrained(cfg.model_name)

        self.encoder = GPTEncoder(gpt, cfg)
        self.decoder = GPTDecoder(gpt, cfg)
        self.img_decoder = ImageDecoder(cfg)
        self.img_encoder = ImageEncoder(cfg)
        self.cfg = cfg

    def forward(self, input_ids: torch.Tensor):
        h = self.encoder(input_ids)              # (B, S, 768)
        images = self.img_decoder(h)             # (B, S, 1, 8, 8)
        h_reconstructed = self.img_encoder(images)  # (B, S, 768)
        logits = self.decoder(h_reconstructed)   # (B, S, vocab)
        return logits, images

    def freeze_gpt(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False

    def unfreeze_gpt(self):
        for p in self.encoder.parameters():
            p.requires_grad = True
        for p in self.decoder.parameters():
            p.requires_grad = True


def total_variation_loss(images: torch.Tensor) -> torch.Tensor:
    """Total variation on (B, S, C, H, W) image tokens."""
    diff_h = (images[:, :, :, 1:, :] - images[:, :, :, :-1, :]).abs().mean()
    diff_w = (images[:, :, :, :, 1:] - images[:, :, :, :, :-1]).abs().mean()
    return diff_h + diff_w


def binary_entropy_loss(images: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Encourages pixel values toward 0 or 1 (low entropy)."""
    p = images.clamp(eps, 1 - eps)
    entropy = -(p * p.log() + (1 - p) * (1 - p).log())
    return entropy.mean()


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    images: torch.Tensor,
    cfg: Config,
) -> dict[str, torch.Tensor]:
    """Compute all loss components and return them as a dict."""
    ce = nn.functional.cross_entropy(
        logits[:, :-1].contiguous().view(-1, logits.size(-1)),
        targets[:, 1:].contiguous().view(-1),
    )
    sparse = images.abs().mean()
    tv = total_variation_loss(images)
    ent = binary_entropy_loss(images)

    total = ce + cfg.lambda_sparse * sparse + cfg.lambda_tv * tv + cfg.lambda_entropy * ent

    return {
        "total": total,
        "ce": ce.detach(),
        "sparse": sparse.detach(),
        "tv": tv.detach(),
        "entropy": ent.detach(),
    }
