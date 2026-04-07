"""GPT split-model with pretrained handwriting conv layers as the 2D bridge.

The conv layers come from a LetterAutoencoder pre-trained on EMNIST Letters.
They know how to produce strokes, curves, edges — the visual primitives of
Latin handwriting.  The GPT hidden states project into the autoencoder's
latent space, so the decoded 2D tokens naturally exhibit letter-like patterns
without corresponding to any actual human letter.
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel

from config import Config
from autoencoder import LetterAutoencoder, ConvEncoder, ConvDecoder


# ── GPT halves ───────────────────────────────────────────────────────────

class GPTEncoder(nn.Module):
    """First half of distilgpt2: embeddings + transformer blocks [0, split_layer)."""

    def __init__(self, gpt: GPT2LMHeadModel, cfg: Config):
        super().__init__()
        self.wte = gpt.transformer.wte
        self.wpe = gpt.transformer.wpe
        self.drop = gpt.transformer.drop
        self.blocks = nn.ModuleList(list(gpt.transformer.h[: cfg.split_layer]))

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
        return h


class GPTDecoder(nn.Module):
    """Second half of distilgpt2: transformer blocks [split_layer, N) + ln_f + lm_head."""

    def __init__(self, gpt: GPT2LMHeadModel, cfg: Config):
        super().__init__()
        self.blocks = nn.ModuleList(list(gpt.transformer.h[cfg.split_layer:]))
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
        return self.lm_head(h)


# ── 2D bridge with pretrained conv layers ─────────────────────────────────

class HandwritingImageDecoder(nn.Module):
    """hidden_dim → latent → pretrained ConvDecoder → 28x28 image token.

    The conv layers are loaded from a LetterAutoencoder trained on EMNIST Letters
    and optionally frozen so the GPT only learns to map into the latent space.
    """

    def __init__(self, conv_decoder: ConvDecoder, cfg: Config):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(cfg.hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, cfg.ae_latent_dim),
        )
        self.fc_decode = nn.Linear(cfg.ae_latent_dim, 64 * 7 * 7)
        self.conv_decoder = conv_decoder

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, S, _ = h.shape
        z = self.project(h)                        # (B, S, latent_dim)
        feat = self.fc_decode(z)                    # (B, S, 64*7*7)
        feat = feat.view(B * S, 64, 7, 7)
        img = self.conv_decoder(feat)               # (B*S, 1, 28, 28)
        return img.view(B, S, 1, 28, 28)


class HandwritingImageEncoder(nn.Module):
    """28x28 image token → pretrained ConvEncoder → latent → hidden_dim."""

    def __init__(self, conv_encoder: ConvEncoder, cfg: Config):
        super().__init__()
        self.conv_encoder = conv_encoder
        self.fc_encode = nn.Linear(64 * 7 * 7, cfg.ae_latent_dim)
        self.project = nn.Sequential(
            nn.Linear(cfg.ae_latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, cfg.hidden_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, S, C, H, W = images.shape
        x = images.view(B * S, C, H, W)
        feat = self.conv_encoder(x)                # (B*S, 64, 7, 7)
        feat = feat.flatten(1)                      # (B*S, 3136)
        z = self.fc_encode(feat)                    # (B*S, latent_dim)
        h = self.project(z)                         # (B*S, hidden_dim)
        return h.view(B, S, -1)


# ── Full model ────────────────────────────────────────────────────────────

class VisualLanguageModel(nn.Module):
    """
    input_ids → GPTEncoder → HandwritingImageDecoder → 28x28 token
              → HandwritingImageEncoder → GPTDecoder → logits
    """

    def __init__(self, cfg: Config):
        super().__init__()
        gpt = GPT2LMHeadModel.from_pretrained(cfg.model_name)
        self.encoder = GPTEncoder(gpt, cfg)
        self.decoder = GPTDecoder(gpt, cfg)

        ae = self._load_autoencoder(cfg)
        self.img_decoder = HandwritingImageDecoder(ae.conv_decoder, cfg)
        self.img_encoder = HandwritingImageEncoder(ae.conv_encoder, cfg)

        # Copy pretrained fc layers as initialisation for the bridge fc layers
        self.img_decoder.fc_decode.weight.data.copy_(ae.fc_decode.weight.data)
        self.img_decoder.fc_decode.bias.data.copy_(ae.fc_decode.bias.data)
        self.img_encoder.fc_encode.weight.data.copy_(ae.fc_encode.weight.data)
        self.img_encoder.fc_encode.bias.data.copy_(ae.fc_encode.bias.data)

        if cfg.freeze_conv:
            self._freeze_conv_layers()

        self.cfg = cfg

    @staticmethod
    def _load_autoencoder(cfg: Config) -> LetterAutoencoder:
        ckpt = torch.load(cfg.ae_checkpoint, map_location=cfg.device, weights_only=False)
        ae = LetterAutoencoder(latent_dim=ckpt["latent_dim"])
        ae.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded pretrained autoencoder from {cfg.ae_checkpoint}")
        return ae

    def _freeze_conv_layers(self):
        for p in self.img_decoder.conv_decoder.parameters():
            p.requires_grad = False
        for p in self.img_encoder.conv_encoder.parameters():
            p.requires_grad = False
        print("Froze pretrained conv layers (letter features locked)")

    def forward(self, input_ids: torch.Tensor):
        h = self.encoder(input_ids)
        images = self.img_decoder(h)
        h_reconstructed = self.img_encoder(images)
        logits = self.decoder(h_reconstructed)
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


# ── Loss functions ────────────────────────────────────────────────────────

def total_variation_loss(images: torch.Tensor) -> torch.Tensor:
    diff_h = (images[:, :, :, 1:, :] - images[:, :, :, :-1, :]).abs().mean()
    diff_w = (images[:, :, :, :, 1:] - images[:, :, :, :, :-1]).abs().mean()
    return diff_h + diff_w


def binary_entropy_loss(images: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = images.clamp(eps, 1 - eps)
    entropy = -(p * p.log() + (1 - p) * (1 - p).log())
    return entropy.mean()


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    images: torch.Tensor,
    cfg: Config,
) -> dict[str, torch.Tensor]:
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
