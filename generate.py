"""Autoregressive generation with 2D image-word token visualization."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from config import Config
from model import VisualLanguageModel
from visualize import plot_token_grid, plot_sequence_filmstrip, animate_sequence


@torch.no_grad()
def generate(
    model: VisualLanguageModel,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_k: int = 50,
    device: str = "cpu",
) -> tuple[str, torch.Tensor, list[str]]:
    """Generate text autoregressively and collect 2D image tokens.

    Returns:
        generated_text: the full decoded string (prompt + generation).
        all_images: (total_len, C, H, W) tensor of 2D tokens.
        all_text_tokens: list of decoded text per position.
    """
    model.eval()

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    for _ in range(max_new_tokens):
        h = model.encoder(input_ids)
        images = model.img_decoder(h)
        h_rec = model.img_encoder(images)
        logits = model.decoder(h_rec)

        next_logits = logits[:, -1, :] / temperature

        if top_k > 0:
            topk_vals, _ = torch.topk(next_logits, top_k)
            threshold = topk_vals[:, -1].unsqueeze(-1)
            next_logits[next_logits < threshold] = -float("inf")

        probs = torch.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        input_ids = torch.cat([input_ids, next_id], dim=1)

    # Final forward pass on full sequence to get all image tokens at once
    h = model.encoder(input_ids)
    images = model.img_decoder(h)
    all_images = images[0]  # (S, C, H, W)

    all_text_tokens = [tokenizer.decode([tid]) for tid in input_ids[0].tolist()]
    generated_text = tokenizer.decode(input_ids[0])

    return generated_text, all_images, all_text_tokens


def main():
    parser = argparse.ArgumentParser(description="Generate text and visualize 2D tokens")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--prompt", type=str, default="To be or not to be", help="Text prompt")
    parser.add_argument("--max-tokens", type=int, default=40, help="Tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="outputs/generation")
    args = parser.parse_args()

    cfg = Config()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading model ...")
    ckpt = torch.load(args.checkpoint, map_location=cfg.device, weights_only=False)
    model = VisualLanguageModel(cfg).to(cfg.device)
    model.load_state_dict(ckpt["model_state_dict"])

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    print(f"Prompt: {args.prompt!r}")
    text, images, text_tokens = generate(
        model,
        tokenizer,
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=cfg.device,
    )

    print(f"\n--- Generated Text ---\n{text}\n")

    plot_token_grid(images, text_tokens, out_dir / "token_grid.png")
    print(f"Saved token grid: {out_dir / 'token_grid.png'}")

    plot_sequence_filmstrip(images, text_tokens, out_dir / "filmstrip.png")
    print(f"Saved filmstrip: {out_dir / 'filmstrip.png'}")

    animate_sequence(images, text_tokens, out_dir / "sequence.gif")
    print(f"Saved animation: {out_dir / 'sequence.gif'}")


if __name__ == "__main__":
    main()
