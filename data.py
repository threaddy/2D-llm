import urllib.request
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from config import Config

DATA_DIR = Path("data")
SHAKESPEARE_PATH = DATA_DIR / "tiny_shakespeare.txt"


def download_tiny_shakespeare(cfg: Config) -> str:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SHAKESPEARE_PATH.exists():
        return SHAKESPEARE_PATH.read_text()
    print(f"Downloading Tiny Shakespeare from {cfg.dataset_url} ...")
    urllib.request.urlretrieve(cfg.dataset_url, SHAKESPEARE_PATH)
    return SHAKESPEARE_PATH.read_text()


class TextDataset(Dataset):
    """Tokenized text chunked into fixed-length sequences for autoregressive training."""

    def __init__(self, token_ids: list[int], seq_len: int):
        self.seq_len = seq_len
        n = len(token_ids) - (len(token_ids) % seq_len)
        self.data = torch.tensor(token_ids[:n], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.data) // self.seq_len - 1

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.seq_len
        return self.data[start : start + self.seq_len]


def build_dataloaders(cfg: Config) -> tuple[DataLoader, DataLoader, AutoTokenizer]:
    text = download_tiny_shakespeare(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    token_ids = tokenizer.encode(text)
    split_idx = int(len(token_ids) * cfg.train_split)

    train_ds = TextDataset(token_ids[:split_idx], cfg.seq_len)
    val_ds = TextDataset(token_ids[split_idx:], cfg.seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=True,
    )

    print(f"Train: {len(train_ds)} sequences, Val: {len(val_ds)} sequences")
    print(f"Vocab size: {tokenizer.vocab_size}, Seq len: {cfg.seq_len}")

    return train_loader, val_loader, tokenizer
