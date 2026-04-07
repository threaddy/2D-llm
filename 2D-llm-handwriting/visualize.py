"""Visualization utilities for 2D handwriting-style visual language tokens."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter


def plot_training_curves(log: dict[str, list[float]], save_path: Path | str) -> None:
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


def plot_token_grid(
    image_tokens: torch.Tensor,
    text_tokens: list[str],
    save_path: Path | str,
    max_tokens: int = 32,
) -> None:
    """Display a grid of 28x28 image-word tokens with text labels."""
    n = min(len(text_tokens), image_tokens.shape[0], max_tokens)
    imgs = image_tokens[:n].detach().cpu().numpy()

    cols = min(n, 16)
    rows = (n + cols - 1) // cols

    fig = plt.figure(figsize=(cols * 1.5, rows * 2.0))
    gs = gridspec.GridSpec(rows, cols, wspace=0.3, hspace=0.6)

    for i in range(n):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        img = imgs[i, 0]
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        label = text_tokens[i].replace("\n", "\\n")
        if len(label) > 8:
            label = label[:7] + "..."
        ax.set_title(label, fontsize=7, pad=2)
        ax.axis("off")

    fig.suptitle("Handwriting-Style 2D Image-Word Tokens", fontsize=12)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_token_dictionary(
    model,
    tokenizer,
    cfg,
    save_path: Path | str,
    top_k: int = 64,
) -> None:
    """Feed the most common tokens through the model and show their 2D images."""
    model.eval()
    device = cfg.device

    token_ids = list(range(top_k))
    input_ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(1)

    h = model.encoder(input_ids)
    images = model.img_decoder(h)
    images = images.squeeze(1)

    text_labels = [tokenizer.decode([tid]).replace("\n", "\\n") for tid in token_ids]
    plot_token_grid(images, text_labels, save_path, max_tokens=top_k)


def animate_sequence(
    image_tokens: torch.Tensor,
    text_tokens: list[str],
    save_path: Path | str,
    fps: int = 1,
) -> None:
    """Save an animated GIF cycling through 2D image-word tokens (1 fps)."""
    imgs = image_tokens.detach().cpu().numpy()[:, 0]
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


def plot_sequence_filmstrip(
    image_tokens: torch.Tensor,
    text_tokens: list[str],
    save_path: Path | str,
    max_tokens: int = 40,
) -> None:
    n = min(len(text_tokens), image_tokens.shape[0], max_tokens)
    imgs = image_tokens[:n].detach().cpu().numpy()

    fig, axes = plt.subplots(1, n, figsize=(n * 1.0, 2.2))
    if n == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.imshow(imgs[i, 0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        label = text_tokens[i].replace("\n", "\\n")
        if len(label) > 6:
            label = label[:5] + "..."
        ax.set_title(label, fontsize=6, rotation=45, ha="left")
        ax.axis("off")

    fig.suptitle("Handwriting Token Filmstrip", fontsize=10, y=1.05)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
