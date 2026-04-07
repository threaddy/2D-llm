"""Visualization utilities for 2D visual language tokens."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(log: dict[str, list[float]], save_path: Path | str) -> None:
    """Plot loss components over training steps.

    Args:
        log: dict with keys like 'total', 'ce', 'sparse', 'tv', 'entropy',
             each mapping to a list of per-step values.
        save_path: where to save the figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Training Loss Components", fontsize=14)

    panels = [
        ("total", "Total Loss"),
        ("ce", "Cross-Entropy"),
        ("sparse", "L1 Sparsity"),
        ("tv", "Total Variation"),
    ]

    for ax, (key, title) in zip(axes.flat, panels):
        if key in log and log[key]:
            ax.plot(log[key], linewidth=0.8)
            ax.set_title(title)
            ax.set_xlabel("Step")
            ax.set_ylabel("Loss")
            ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Token grid: show each 2D image-word with its text label
# ---------------------------------------------------------------------------

def plot_token_grid(
    image_tokens: torch.Tensor,
    text_tokens: list[str],
    save_path: Path | str,
    max_tokens: int = 32,
) -> None:
    """Display a grid of 2D image-word tokens with text labels underneath.

    Args:
        image_tokens: (S, C, H, W) tensor of image-word tokens, values in [0,1].
        text_tokens: list of decoded text strings for each position.
        save_path: where to save.
        max_tokens: limit for readability.
    """
    n = min(len(text_tokens), image_tokens.shape[0], max_tokens)
    imgs = image_tokens[:n].detach().cpu().numpy()

    cols = min(n, 16)
    rows = (n + cols - 1) // cols

    fig = plt.figure(figsize=(cols * 1.2, rows * 1.6))
    gs = gridspec.GridSpec(rows, cols, wspace=0.3, hspace=0.6)

    for i in range(n):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        img = imgs[i, 0]  # single channel
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        label = text_tokens[i].replace("\n", "\\n")
        if len(label) > 8:
            label = label[:7] + "…"
        ax.set_title(label, fontsize=7, pad=2)
        ax.axis("off")

    fig.suptitle("2D Image-Word Tokens", fontsize=12)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Token dictionary: map frequent vocab entries to their 2D representations
# ---------------------------------------------------------------------------

@torch.no_grad()
def plot_token_dictionary(
    model,
    tokenizer,
    cfg,
    save_path: Path | str,
    top_k: int = 64,
) -> None:
    """Feed the most common tokens through the model and show their 2D images.

    We pick `top_k` token IDs (low IDs tend to be frequent in BPE), run them
    through encoder + img_decoder, and display the resulting images.
    """
    model.eval()
    device = cfg.device

    token_ids = list(range(top_k))
    input_ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(1)  # (K, 1)

    h = model.encoder(input_ids)        # (K, 1, hidden)
    images = model.img_decoder(h)       # (K, 1, C, H, W)
    images = images.squeeze(1)          # (K, C, H, W)

    text_labels = [tokenizer.decode([tid]).replace("\n", "\\n") for tid in token_ids]

    plot_token_grid(images, text_labels, save_path, max_tokens=top_k)


# ---------------------------------------------------------------------------
# Animate a sequence of 2D tokens as a GIF
# ---------------------------------------------------------------------------

def animate_sequence(
    image_tokens: torch.Tensor,
    text_tokens: list[str],
    save_path: Path | str,
    fps: int = 3,
) -> None:
    """Save an animated GIF cycling through 2D image-word tokens.

    Args:
        image_tokens: (S, C, H, W)
        text_tokens: corresponding text labels.
        save_path: output .gif path.
        fps: frames per second.
    """
    imgs = image_tokens.detach().cpu().numpy()[:, 0]  # (S, H, W)
    n = len(imgs)

    fig, ax = plt.subplots(figsize=(3, 3))
    im = ax.imshow(imgs[0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    title = ax.set_title("", fontsize=10)
    ax.axis("off")

    def update(frame):
        im.set_data(imgs[frame])
        label = text_tokens[frame].replace("\n", "\\n")
        title.set_text(f"[{frame}] '{label}'")
        return [im, title]

    anim = FuncAnimation(fig, update, frames=n, interval=1000 // fps, blit=True)
    anim.save(str(save_path), writer=PillowWriter(fps=fps))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Side-by-side: text + filmstrip of 2D tokens
# ---------------------------------------------------------------------------

def plot_sequence_filmstrip(
    image_tokens: torch.Tensor,
    text_tokens: list[str],
    save_path: Path | str,
    max_tokens: int = 40,
) -> None:
    """Horizontal filmstrip with text on top and 2D tokens below."""
    n = min(len(text_tokens), image_tokens.shape[0], max_tokens)
    imgs = image_tokens[:n].detach().cpu().numpy()

    fig, axes = plt.subplots(1, n, figsize=(n * 0.9, 1.8))
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.imshow(imgs[i, 0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        label = text_tokens[i].replace("\n", "\\n")
        if len(label) > 6:
            label = label[:5] + "…"
        ax.set_title(label, fontsize=6, rotation=45, ha="left")
        ax.axis("off")

    fig.suptitle("Sequence Filmstrip", fontsize=10, y=1.05)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
