"""Pre-train the convolutional autoencoder on EMNIST Letters.

This teaches the conv layers to generate/recognise stroke features typical of
Latin handwriting.  The trained weights are saved and later loaded by the GPT
bridge so that 2D image-word tokens inherit letter-like visual structure.

Usage:
    python pretrain_ae.py
"""

import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

from config import Config
from autoencoder import LetterAutoencoder


def get_emnist_loaders(cfg: Config):
    transform = T.Compose([
        T.ToTensor(),
        # EMNIST letters are transposed by default; fix orientation
        T.Lambda(lambda x: x.transpose(1, 2)),
    ])

    train_ds = torchvision.datasets.EMNIST(
        root="data", split="letters", train=True, download=True, transform=transform,
    )
    test_ds = torchvision.datasets.EMNIST(
        root="data", split="letters", train=False, download=True, transform=transform,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.ae_batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.ae_batch_size, shuffle=False)

    print(f"EMNIST Letters — train: {len(train_ds)}, test: {len(test_ds)}")
    return train_loader, test_loader


def save_reconstruction_grid(model, test_loader, device, save_path: Path, n: int = 16):
    """Save a side-by-side grid of originals and reconstructions."""
    model.eval()
    with torch.no_grad():
        imgs, _ = next(iter(test_loader))
        imgs = imgs[:n].to(device)
        recon, _ = model(imgs)

    fig, axes = plt.subplots(2, n, figsize=(n * 1.2, 2.8))
    for i in range(n):
        axes[0, i].imshow(imgs[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].axis("off")
        axes[1, i].imshow(recon[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=8)
    axes[1, 0].set_ylabel("Recon", fontsize=8)
    fig.suptitle("Autoencoder Reconstructions", fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_random_decodings(model, device, save_path: Path, n: int = 32):
    """Decode random latent vectors to see what the decoder's 'visual vocabulary' looks like."""
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, model.latent_dim, device=device)
        imgs = model.decode(z)

    cols = min(n, 16)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.4))
    axes = np.array(axes).flatten()
    for i in range(n):
        axes[i].imshow(imgs[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        axes[i].axis("off")
    fig.suptitle("Random Decoder Samples", fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def pretrain():
    cfg = Config()
    device = cfg.device
    vis_dir = Path("pretrained/ae_visuals")
    vis_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Latent dim: {cfg.ae_latent_dim}")

    train_loader, test_loader = get_emnist_loaders(cfg)

    model = LetterAutoencoder(latent_dim=cfg.ae_latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.ae_lr)
    criterion = nn.MSELoss()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Autoencoder params: {param_count:,}")

    train_losses = []
    test_losses = []

    for epoch in range(1, cfg.ae_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        pbar = tqdm(train_loader, desc=f"AE Epoch {epoch}/{cfg.ae_epochs}", leave=False)
        for imgs, _ in pbar:
            imgs = imgs.to(device)
            recon, z = model(imgs)
            loss = criterion(recon, imgs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train = epoch_loss / len(train_loader)
        train_losses.append(avg_train)

        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for imgs, _ in test_loader:
                imgs = imgs.to(device)
                recon, _ = model(imgs)
                test_loss += criterion(recon, imgs).item()
        avg_test = test_loss / len(test_loader)
        test_losses.append(avg_test)

        dt = time.time() - t0
        print(f"  Epoch {epoch}/{cfg.ae_epochs}  |  train_loss={avg_train:.5f}  test_loss={avg_test:.5f}  time={dt:.1f}s")

        if epoch % 5 == 0 or epoch == cfg.ae_epochs:
            save_reconstruction_grid(model, test_loader, device, vis_dir / f"recon_epoch{epoch}.png")
            save_random_decodings(model, device, vis_dir / f"random_epoch{epoch}.png")

    # Save final model
    torch.save({
        "model_state_dict": model.state_dict(),
        "latent_dim": cfg.ae_latent_dim,
        "train_losses": train_losses,
        "test_losses": test_losses,
    }, cfg.ae_checkpoint)
    print(f"\nSaved autoencoder to {cfg.ae_checkpoint}")

    # Plot loss curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(train_losses, label="Train")
    ax.plot(test_losses, label="Test")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Autoencoder Training")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(vis_dir / "ae_loss_curve.png", dpi=150)
    plt.close(fig)

    print(f"Visuals saved to {vis_dir}/")


if __name__ == "__main__":
    pretrain()
