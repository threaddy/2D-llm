# 2D Visual Language LLM

An experiment in creating a **2D image-based language**: instead of representing words as 1D token IDs, this project learns to map each token to an 8x8 grayscale image ("image-word") that can be decoded back into text.

## How It Works

A pre-trained **distilgpt2** is split at the middle layer into an encoder and decoder half. A convolutional 2D bridge is inserted between them:

```
text tokens → GPT Encoder → ImageDecoder (conv) → 8x8 image-word → ImageEncoder (conv) → GPT Decoder → next token prediction
```

The bridge is trained end-to-end with:
- **Autoregressive cross-entropy loss** (standard next-token prediction)
- **L1 sparsity** (pushes pixels toward zero for clean patterns)
- **Total variation** (encourages spatial coherence)
- **Binary entropy** (pushes pixels toward 0 or 1)

Training happens in two phases:
1. **Phase 1**: GPT weights frozen, only the 2D bridge is trained
2. **Phase 2**: Everything fine-tuned jointly with lower LR for GPT layers

## Setup

### Using uv (recommended for fast installs)

```bash
uv venv .venv --python 3.12
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
UV_HTTP_TIMEOUT=300 uv pip install -r requirements.txt
```

### Using pip

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

Training on CPU with default settings (Tiny Shakespeare, seq_len=64, batch_size=8). Outputs are saved to `outputs/`:
- `training_curves.png` — loss component plots
- `visuals/` — periodic snapshots of image-word tokens during training
- `token_dictionary.png` — top-64 vocabulary entries as 2D images
- `checkpoints/` — model checkpoints per epoch + animated GIFs showing the 2D token sequence (1 frame/sec)

Edit `config.py` to change hyperparameters (image size, regularization, epochs, etc.).

## Generation

After training, generate text and visualize the 2D token sequence:

```bash
python generate.py \
    --checkpoint outputs/checkpoints/phase2_epoch10.pt \
    --prompt "To be or not to be" \
    --max-tokens 40
```

Outputs saved to `outputs/generation/`:
- `token_grid.png` — grid of image-words with text labels
- `filmstrip.png` — horizontal filmstrip of the sequence
- `sequence.gif` — animated GIF cycling through image-words

## Project Structure

```
config.py       Hyperparameters (dataclass)
model.py        GPTEncoder, GPTDecoder, ImageDecoder, ImageEncoder, VisualLanguageModel
data.py         Tiny Shakespeare download + tokenization + DataLoader
train.py        Two-phase training loop with logging and checkpoints
visualize.py    Training curves, token grids, dictionary view, GIF animation
generate.py     Autoregressive generation with 2D token visualization
```

## Configuration

Key settings in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `image_size` | 8 | Image-word resolution (8x8) |
| `image_channels` | 1 | Grayscale |
| `split_layer` | 3 | Where to split distilgpt2 (6 layers total) |
| `lambda_sparse` | 0.01 | L1 sparsity weight |
| `lambda_tv` | 0.005 | Total variation weight |
| `lambda_entropy` | 0.001 | Binary entropy weight |
| `phase1_epochs` | 5 | Bridge-only training epochs |
| `phase2_epochs` | 10 | Joint fine-tuning epochs |
| `seq_len` | 64 | Sequence length |
| `batch_size` | 8 | Batch size |
