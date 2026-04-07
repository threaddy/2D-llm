# 2D Visual Language LLM — Handwriting Variant

A variant of the 2D visual language experiment where the convolutional bridge layers
are **pre-trained on EMNIST Letters** (handwritten Latin characters). This means the
2D image-word tokens inherit stroke-like, curve-like, edge-like visual features from
real handwriting — but they don't correspond to any actual human letter. They form a
"made-up visual alphabet" that the model invents to encode language.

## Architecture

Same split-GPT architecture as the base variant, but the 2D bridge uses **pre-trained
conv layers** from a convolutional autoencoder trained on EMNIST Letters (28x28 images):

```
text tokens → GPT Encoder → Linear→latent → [pretrained ConvDecoder] → 28x28 image-word
            → [pretrained ConvEncoder] → latent→Linear → GPT Decoder → next token
```

The conv layers are frozen during training so the model can only steer the latent space,
not destroy the learned letter features.

## Two-Step Process

### Step 1: Pre-train the autoencoder on EMNIST Letters

```bash
python pretrain_ae.py
```

This downloads EMNIST Letters via torchvision, trains a conv autoencoder for 20 epochs,
and saves the weights to `pretrained/ae_emnist_letters.pt`. Takes ~10-15 minutes on CPU.

Visual outputs in `pretrained/ae_visuals/`:
- Reconstruction grids (original vs decoded letters)
- Random latent samples (what the decoder "imagines")
- Loss curve

### Step 2: Train the GPT with handwriting bridge

```bash
python train.py
```

Outputs in `outputs/`:
- `training_curves.png`
- `visuals/` — periodic snapshots of 28x28 handwriting-style tokens
- `token_dictionary.png`
- `checkpoints/` — model checkpoints + animated GIFs (1 fps)

### Step 3: Generate and visualize

```bash
python generate.py \
    --checkpoint outputs/checkpoints/phase2_epoch10.pt \
    --prompt "To be or not to be"
```

## Configuration

See `config.py`. Key new settings:

| Parameter | Default | Description |
|---|---|---|
| `image_size` | 28 | Matches EMNIST letter dimensions |
| `ae_latent_dim` | 64 | Autoencoder bottleneck size |
| `ae_epochs` | 20 | Autoencoder pre-training epochs |
| `freeze_conv` | True | Keep pretrained conv layers frozen |

## Project Structure

```
autoencoder.py     Conv autoencoder architecture (ConvEncoder, ConvDecoder, LetterAutoencoder)
pretrain_ae.py     Pre-train autoencoder on EMNIST Letters
config.py          All hyperparameters
model.py           GPT + handwriting bridge (HandwritingImageDecoder, HandwritingImageEncoder)
data.py            Tiny Shakespeare data loading
train.py           Two-phase training loop
visualize.py       Training curves, token grids, GIF animation
generate.py        Autoregressive generation with visualization
```
