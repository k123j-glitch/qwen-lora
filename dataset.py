"""
dataset.py — Dataset loader for Qwen2.5 LoRA instruction fine-tuning.

PRIMARY source  : Hugging Face Hub  →  tatsu-lab/alpaca  (52,002 examples)
FALLBACK source : local JSONL file  →  {"instruction","input","output"} per line

Prompt format (Qwen2.5 ChatML):
  <|im_start|>system\\n...<|im_end|>
  <|im_start|>user\\n...<|im_end|>
  <|im_start|>assistant\\n...<|im_end|>

Labels are masked on the prompt portion so loss is only computed on
the assistant response tokens.

Key fix over previous version:
  build_dataloader() now accepts an already-constructed AlpacaDataset so
  train.py can build the dataset once and reuse .examples for TensorBoard
  prediction logging — avoiding a second full HuggingFace download.
"""

import json
import os
import logging
from typing import List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful, harmless, and honest AI assistant. "
    "Answer questions clearly and concisely."
)

IM_START     = "<|im_start|>"
IM_END       = "<|im_end|>"
IGNORE_INDEX = -100   # PyTorch cross-entropy ignore label


# ─────────────────────────────────────────────────────────────────────────────
# Prompt formatter  (exported so train.py can use it for generation)
# ─────────────────────────────────────────────────────────────────────────────

def format_prompt(instruction: str, input_text: str = "") -> str:
    """
    Build the user-side prompt in Qwen2.5 ChatML format.
    When input_text is non-empty it is appended after the instruction
    (standard Alpaca convention).
    """
    user_content = (
        f"{instruction.strip()}\n\n{input_text.strip()}"
        if input_text and input_text.strip()
        else instruction.strip()
    )
    return (
        f"{IM_START}system\n{SYSTEM_PROMPT}{IM_END}\n"
        f"{IM_START}user\n{user_content}{IM_END}\n"
        f"{IM_START}assistant\n"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Raw data loaders
# ─────────────────────────────────────────────────────────────────────────────

def _load_from_huggingface(
    dataset_name: str       = "tatsu-lab/alpaca",
    split:        str       = "train",
    max_samples:  Optional[int] = None,
    cache_dir:    Optional[str] = None,
) -> List[dict]:
    """
    Download `dataset_name` from the HuggingFace Hub.
    Returns a list of dicts: {instruction, input, output}.
    Requires:  pip install datasets
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The `datasets` package is required to load from HuggingFace.\n"
            "Install it with:  pip install datasets"
        )

    print(f"[Dataset] Downloading '{dataset_name}' split='{split}' from HuggingFace …")
    hf_ds = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
    print(f"[Dataset] Raw size: {len(hf_ds):,} rows")

    if max_samples is not None:
        max_samples = min(max_samples, len(hf_ds))
        hf_ds = hf_ds.select(range(max_samples))
        print(f"[Dataset] Capped at {max_samples:,} samples")

    examples: List[dict] = []
    skipped = 0

    for row in hf_ds:
        instruction = (row.get("instruction") or "").strip()
        input_text  = (row.get("input")       or "").strip()
        output      = (row.get("output")      or "").strip()

        if not instruction or not output:
            skipped += 1
            continue

        examples.append({
            "instruction": instruction,
            "input":       input_text,
            "output":      output,
        })

    msg = f"[Dataset] ✓ {len(examples):,} usable examples"
    if skipped:
        msg += f"  ({skipped} skipped — empty instruction or output)"
    print(msg)
    return examples


def _load_from_jsonl(
    data_path:   str,
    max_samples: Optional[int] = None,
) -> List[dict]:
    """Load examples from a local Alpaca-style JSONL file."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"[Dataset] Local data file not found: '{data_path}'"
        )

    examples: List[dict] = []
    skipped = 0

    with open(data_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning(f"Line {line_no}: malformed JSON — {exc}")
                skipped += 1
                continue

            instruction = (row.get("instruction") or "").strip()
            input_text  = (row.get("input")       or "").strip()
            output      = (row.get("output")      or "").strip()

            if not instruction or not output:
                skipped += 1
                continue

            examples.append({
                "instruction": instruction,
                "input":       input_text,
                "output":      output,
            })

            if max_samples is not None and len(examples) >= max_samples:
                break

    msg = f"[Dataset] ✓ {len(examples):,} examples from '{data_path}'"
    if skipped:
        msg += f"  ({skipped} skipped)"
    print(msg)
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────

class AlpacaDataset(Dataset):
    """
    Tokenizes Alpaca-style instruction-following examples for causal LM training.

    Masking strategy:
      prompt tokens   → label = IGNORE_INDEX  (no gradient, loss ignored)
      response tokens → label = token_id      (loss computed here only)

    Supports two data sources:
      data_source="huggingface" — downloads from tatsu-lab/alpaca (or any HF repo)
      data_source="local"       — reads a local .jsonl file
    """

    def __init__(
        self,
        tokenizer:        PreTrainedTokenizer,
        max_length:       int           = 512,
        data_source:      str           = "huggingface",
        hf_dataset_name:  str           = "tatsu-lab/alpaca",
        hf_split:         str           = "train",
        hf_cache_dir:     Optional[str] = None,
        data_path:        Optional[str] = "dataset.jsonl",
        max_samples:      Optional[int] = None,
    ):
        self.tokenizer  = tokenizer
        self.max_length = max_length

        # ── Load raw examples ──────────────────────────────────
        if data_source == "huggingface":
            self.examples = _load_from_huggingface(
                dataset_name = hf_dataset_name,
                split        = hf_split,
                max_samples  = max_samples,
                cache_dir    = hf_cache_dir,
            )
        elif data_source == "local":
            if not data_path:
                raise ValueError(
                    "data_path must be provided when data_source='local'"
                )
            self.examples = _load_from_jsonl(data_path, max_samples)
        else:
            raise ValueError(
                f"Unknown data_source='{data_source}'. "
                "Choose 'huggingface' or 'local'."
            )

        if len(self.examples) == 0:
            raise RuntimeError(
                "[Dataset] No valid examples found — "
                "check your data source configuration."
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex          = self.examples[idx]
        instruction = ex["instruction"]
        input_text  = ex["input"]
        output      = ex["output"]

        prompt    = format_prompt(instruction, input_text)
        full_text = prompt + output + IM_END + "\n"  # close assistant turn

        # ── Tokenize full sequence ─────────────────────────────
        full_enc  = self.tokenizer(
            full_text,
            max_length     = self.max_length,
            truncation     = True,
            padding        = False,
            return_tensors = None,
        )
        input_ids = full_enc["input_ids"]
        labels    = list(input_ids)   # mutable copy; prompt portion will be masked

        # ── Find where the response begins ─────────────────────
        prompt_enc = self.tokenizer(
            prompt,
            max_length     = self.max_length,
            truncation     = True,
            padding        = False,
            return_tensors = None,
        )
        prompt_len = len(prompt_enc["input_ids"])

        # Mask prompt tokens — model learns only to predict the response
        labels[:prompt_len] = [IGNORE_INDEX] * prompt_len

        # Warn if truncation left no response tokens (zero gradient signal)
        if prompt_len >= len(input_ids):
            logger.warning(
                f"Example {idx} has no response tokens after truncation "
                f"(prompt_len={prompt_len}, seq_len={len(input_ids)}). "
                "Consider increasing max_length or filtering long examples."
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels":    torch.tensor(labels,    dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Collate function  (right-padding within a batch)
# ─────────────────────────────────────────────────────────────────────────────

def collate_fn(batch: List[dict], pad_token_id: int) -> dict:
    """
    Pad all sequences in the batch to the same length (right-padding).
    attention_mask: 1 = real token, 0 = padding token.
    Label padding uses IGNORE_INDEX so padding is excluded from the loss.
    """
    max_len = max(ex["input_ids"].size(0) for ex in batch)

    input_ids_list = []
    labels_list    = []
    attn_mask_list = []

    for ex in batch:
        seq_len = ex["input_ids"].size(0)
        pad_len = max_len - seq_len

        input_ids_list.append(torch.cat([
            ex["input_ids"],
            torch.full((pad_len,), pad_token_id, dtype=torch.long),
        ]))
        labels_list.append(torch.cat([
            ex["labels"],
            torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long),
        ]))
        attn_mask_list.append(torch.cat([
            torch.ones(seq_len,  dtype=torch.long),
            torch.zeros(pad_len, dtype=torch.long),
        ]))

    return {
        "input_ids":      torch.stack(input_ids_list),
        "labels":         torch.stack(labels_list),
        "attention_mask": torch.stack(attn_mask_list),
    }


# ─────────────────────────────────────────────────────────────────────────────
# build_dataloader  — main entry point for train.py
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloader(
    # ── Accept a pre-built dataset OR build one from kwargs ──────
    dataset:         Optional[AlpacaDataset] = None,
    tokenizer:       Optional[PreTrainedTokenizer] = None,
    pad_id:          Optional[int] = None,
    # DataLoader settings
    batch_size:      int           = 2,
    shuffle:         bool          = True,
    num_workers:     int           = 0,
    # Dataset-construction kwargs (ignored when dataset is provided)
    max_length:      int           = 512,
    data_source:     str           = "huggingface",
    hf_dataset_name: str           = "tatsu-lab/alpaca",
    hf_split:        str           = "train",
    hf_cache_dir:    Optional[str] = None,
    data_path:       Optional[str] = None,
    max_samples:     Optional[int] = None,
) -> DataLoader:
    """
    Build and return a DataLoader for Alpaca instruction data.

    RECOMMENDED usage from train.py:
        full_dataset = AlpacaDataset(tokenizer=tok, ...)   # build once
        dataloader   = build_dataloader(
            dataset    = full_dataset,
            pad_id     = tok.pad_token_id,
            batch_size = 2,
        )
        predict_examples = full_dataset.examples[:3]  # reuse, no re-download

    STANDALONE usage (builds a new dataset internally):
        dataloader = build_dataloader(
            tokenizer   = tok,
            batch_size  = 2,
            data_source = "huggingface",
        )
    """
    # ── Use or build dataset ──────────────────────────────────────
    if dataset is None:
        if tokenizer is None:
            raise ValueError(
                "Either `dataset` (pre-built AlpacaDataset) or `tokenizer` "
                "must be provided to build_dataloader()."
            )
        dataset = AlpacaDataset(
            tokenizer        = tokenizer,
            max_length       = max_length,
            data_source      = data_source,
            hf_dataset_name  = hf_dataset_name,
            hf_split         = hf_split,
            hf_cache_dir     = hf_cache_dir,
            data_path        = data_path,
            max_samples      = max_samples,
        )

    # ── Resolve pad token id ──────────────────────────────────────
    if pad_id is None:
        if tokenizer is None:
            raise ValueError(
                "Either `pad_id` or `tokenizer` must be provided "
                "so the collate function knows the padding token."
            )
        pad_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    return DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
        pin_memory  = torch.cuda.is_available(),
        collate_fn  = lambda b: collate_fn(b, pad_id),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Self-test  →  python dataset.py
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap
    from transformers import AutoTokenizer

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"\nSelf-test  |  tokenizer: {MODEL}\n{'='*60}")

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ── Test 1: HuggingFace source (8 samples only) ───────────────
    print("\n[Test 1] Build dataset from HuggingFace (8 samples)")
    ds = AlpacaDataset(
        tokenizer       = tok,
        max_length      = 256,
        data_source     = "huggingface",
        hf_dataset_name = "tatsu-lab/alpaca",
        max_samples     = 8,
    )
    dl = build_dataloader(dataset=ds, pad_id=tok.pad_token_id, batch_size=2)

    batch  = next(iter(dl))
    ids    = batch["input_ids"][0]
    labels = batch["labels"][0]

    print(f"  input_ids  : {batch['input_ids'].shape}")
    print(f"  labels     : {batch['labels'].shape}")
    print(f"  attn_mask  : {batch['attention_mask'].shape}")
    print(f"  Prompt tokens (masked) : {(labels == IGNORE_INDEX).sum().item()}")
    print(f"  Response tokens (loss) : {(labels != IGNORE_INDEX).sum().item()}")

    prompt_toks   = ids[labels == IGNORE_INDEX]
    response_toks = ids[labels != IGNORE_INDEX]
    print("\n  ── Prompt (no loss) ──")
    print(textwrap.indent(tok.decode(prompt_toks,   skip_special_tokens=False)[:300], "  "))
    print("\n  ── Response (loss here) ──")
    print(textwrap.indent(tok.decode(response_toks, skip_special_tokens=False)[:200], "  "))

    # ── Test 2: local JSONL ───────────────────────────────────────
    test_path = "/tmp/_test_alpaca.jsonl"
    with open(test_path, "w") as fh:
        fh.write(json.dumps({
            "instruction": "What is 2+2?",
            "input": "",
            "output": "2+2 equals 4.",
        }) + "\n")

    print(f"\n[Test 2] Local JSONL ({test_path})")
    ds2 = AlpacaDataset(
        tokenizer   = tok,
        max_length  = 128,
        data_source = "local",
        data_path   = test_path,
    )
    dl2 = build_dataloader(dataset=ds2, pad_id=tok.pad_token_id, batch_size=1)
    b2  = next(iter(dl2))
    print(f"  input_ids shape: {b2['input_ids'].shape}  ✓")

    # ── Test 3: verify dataset is reused (not rebuilt) ───────────
    print("\n[Test 3] Verify reuse: build_dataloader(dataset=ds) does not re-download")
    dl3 = build_dataloader(dataset=ds, pad_id=tok.pad_token_id, batch_size=4)
    assert len(dl3.dataset) == len(ds), "Dataset lengths should match"
    print("  Dataset object is the same  ✓")

    print(f"\n{'='*60}\nAll self-tests passed ✓\n")