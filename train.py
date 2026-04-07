"""Training loop for the 2D Visual Language Model."""

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm

from config import Config
from data import build_dataloaders
from model import VisualLanguageModel, compute_loss
from visualize import plot_training_curves, plot_token_grid, plot_token_dictionary, animate_sequence


def build_optimizer(model: VisualLanguageModel, cfg: Config, phase: int):
    """Build optimizer with separate LRs for bridge vs GPT parameters."""
    bridge_params = list(model.img_decoder.parameters()) + list(model.img_encoder.parameters())

    if phase == 1:
        return torch.optim.AdamW(bridge_params, lr=cfg.bridge_lr, weight_decay=cfg.weight_decay)

    gpt_params = list(model.encoder.parameters()) + list(model.decoder.parameters())
    return torch.optim.AdamW(
        [
            {"params": bridge_params, "lr": cfg.bridge_lr},
            {"params": gpt_params, "lr": cfg.gpt_lr},
        ],
        weight_decay=cfg.weight_decay,
    )


@torch.no_grad()
def evaluate(model: VisualLanguageModel, val_loader, cfg: Config) -> float:
    model.eval()
    total_ce = 0.0
    n = 0
    for batch in val_loader:
        batch = batch.to(cfg.device)
        logits, images = model(batch)
        losses = compute_loss(logits, batch, images, cfg)
        total_ce += losses["ce"].item() * batch.size(0)
        n += batch.size(0)
    return total_ce / max(n, 1)


def save_sample_visuals(
    model: VisualLanguageModel,
    sample_batch: torch.Tensor,
    tokenizer,
    cfg: Config,
    step: int,
) -> None:
    """Generate and save visualization of image tokens for a sample batch."""
    model.eval()
    with torch.no_grad():
        _, images = model(sample_batch.to(cfg.device))

    tokens_text = [tokenizer.decode([tid]) for tid in sample_batch[0].tolist()]
    img_tokens = images[0]  # first sample in batch: (S, C, H, W)

    vis_dir = cfg.output_dir / "visuals"
    vis_dir.mkdir(exist_ok=True)
    plot_token_grid(img_tokens, tokens_text, vis_dir / f"tokens_step_{step}.png")
    model.train()


def train():
    cfg = Config()
    print(f"Device: {cfg.device}")

    train_loader, val_loader, tokenizer = build_dataloaders(cfg)
    model = VisualLanguageModel(cfg).to(cfg.device)

    total_params = sum(p.numel() for p in model.parameters())
    bridge_params = sum(
        p.numel() for p in list(model.img_decoder.parameters()) + list(model.img_encoder.parameters())
    )
    print(f"Total params: {total_params:,} | Bridge params: {bridge_params:,}")

    sample_batch = next(iter(val_loader))
    log = defaultdict(list)
    global_step = 0

    for phase in (1, 2):
        epochs = cfg.phase1_epochs if phase == 1 else cfg.phase2_epochs
        phase_name = "Phase 1 (bridge only)" if phase == 1 else "Phase 2 (joint fine-tune)"
        print(f"\n{'='*60}")
        print(f"  {phase_name}  —  {epochs} epochs")
        print(f"{'='*60}\n")

        if phase == 1:
            model.freeze_gpt()
        else:
            model.unfreeze_gpt()

        optimizer = build_optimizer(model, cfg, phase)

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_losses = defaultdict(float)
            t0 = time.time()

            pbar = tqdm(train_loader, desc=f"P{phase} E{epoch}/{epochs}", leave=False)
            for batch in pbar:
                batch = batch.to(cfg.device)
                logits, images = model(batch)
                losses = compute_loss(logits, batch, images, cfg)

                optimizer.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

                for k, v in losses.items():
                    val = v.item() if isinstance(v, torch.Tensor) else v
                    log[k].append(val)
                    epoch_losses[k] += val

                global_step += 1

                if global_step % cfg.log_every == 0:
                    pbar.set_postfix(
                        ce=f"{losses['ce'].item():.3f}",
                        sp=f"{losses['sparse'].item():.3f}",
                        tv=f"{losses['tv'].item():.3f}",
                    )

                if global_step % cfg.visualize_every == 0:
                    save_sample_visuals(model, sample_batch, tokenizer, cfg, global_step)

            dt = time.time() - t0
            n_batches = len(train_loader)
            summary = {k: v / n_batches for k, v in epoch_losses.items()}

            val_ce = evaluate(model, val_loader, cfg)

            print(
                f"  Epoch {epoch}/{epochs}  |  "
                f"train_ce={summary['ce']:.4f}  val_ce={val_ce:.4f}  "
                f"sparse={summary['sparse']:.4f}  tv={summary['tv']:.4f}  "
                f"time={dt:.1f}s"
            )

            if epoch % cfg.checkpoint_every_epoch == 0:
                ckpt_path = cfg.checkpoint_dir / f"phase{phase}_epoch{epoch}.pt"
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "config": cfg,
                        "phase": phase,
                        "epoch": epoch,
                        "global_step": global_step,
                    },
                    ckpt_path,
                )
                print(f"  Saved checkpoint: {ckpt_path}")
                
                # Generate GIF at checkpoint
                model.eval()
                with torch.no_grad():
                    _, checkpoint_images = model(sample_batch.to(cfg.device))
                checkpoint_tokens = [tokenizer.decode([tid]) for tid in sample_batch[0].tolist()]
                gif_path = cfg.checkpoint_dir / f"phase{phase}_epoch{epoch}_sequence.gif"
                animate_sequence(checkpoint_images[0], checkpoint_tokens, gif_path, fps=1)
                print(f"  Saved sequence GIF: {gif_path}")
                model.train()

    # Final visualizations
    print("\nGenerating final visualizations ...")
    plot_training_curves(log, cfg.output_dir / "training_curves.png")
    save_sample_visuals(model, sample_batch, tokenizer, cfg, global_step)
    plot_token_dictionary(model, tokenizer, cfg, cfg.output_dir / "token_dictionary.png")

    # Save training log
    with open(cfg.output_dir / "training_log.json", "w") as f:
        json.dump(dict(log), f)

    print(f"\nTraining complete. Outputs in {cfg.output_dir}/")
    return model, tokenizer, cfg


if __name__ == "__main__":
    train()
