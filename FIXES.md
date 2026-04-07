# Fixes Applied

## 1. Dimension Error Fix

**Issue**: `IndexError: Dimension out of range` when calling GPT2 attention layers

**Root Cause**: The GPT2Block returns a tensor directly (not a tuple) when called with `use_cache=False`. The original code was doing `outputs[0]`, which accidentally indexed the batch dimension, reducing the shape from `(B, S, 768)` to `(S, 768)`.

**Fix**: Removed the `[0]` indexing in both `GPTEncoder` and `GPTDecoder` forward methods. Now correctly assigns `h = block(...)` instead of `h = block(...)[0]`.

**Files Modified**:
- `model.py`: Lines 20-37 (GPTEncoder.forward) and lines 44-59 (GPTDecoder.forward)

## 2. GIF Generation at Checkpoints

**Feature**: At each checkpoint, generate an animated GIF showing the 2D image-word tokens for a sample sequence.

**Implementation**:
- Added call to `animate_sequence()` in the checkpoint saving section
- GIF saved as `phase{phase}_epoch{epoch}_sequence.gif` in the checkpoints directory
- 1 frame per second (fps=1)
- Each frame shows one 8x8 image token with its corresponding text label as the title

**Files Modified**:
- `train.py`: Lines 14 (import) and 159-166 (checkpoint section)

## 3. Virtual Environment Setup

**Added**: Instructions for using `uv` (fast Python package installer) to set up the environment

**Files Modified**:
- `README.md`: Added uv setup instructions with increased timeout for large PyTorch downloads

## Testing

Created `test_model.py` to verify dimension correctness:
- Tests forward pass with batch_size=4, seq_len=16
- Verifies output shapes for logits and image tokens
- ✓ All tests pass
