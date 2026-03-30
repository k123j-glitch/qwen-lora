"""
dataset.py — Dataset loader for Qwen2.5 LoRA instruction fine-tuning.

PRIMARY source  : Hugging Face Hub  →  tatsu-lab/alpaca  (52,002 examples)
FALLBACK source : local JSONL file  →  {"instruction","input","output"} per line

Prompt format (Qwen2.5 ChatML):
  <|im_start|>system\n...<|im_end|>
  <|im_start|>user\n...<|im_end|>
  <|im_start|>assistant\n...<|im_end|>

Labels are masked on the prompt portion so loss is only computed on
the assistant's response tokens.

Usage in config.yaml:
  # Load full 52K from HuggingFace:
  data_source:     "huggingface"
  hf_dataset_name: "tatsu-lab/alpaca"
  hf_split:        "train"
  max_samples:     null          # null = use all 52K

  # OR load from a local JSONL file:
  data_source: "local"
  data_path:   "dataset.jsonl"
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
# Prompt formatter
# ─────────────────────────────────────────────────────────────────────────────

def format_prompt(instruction: str, input_text: str = "") -> str:
    """
    Build the user-side prompt in Qwen2.5 ChatML format.
    If input_text is provided it is appended after the instruction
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
    dataset_name: str = "tatsu-lab/alpaca",
    split: str = "train",
    max_samples: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> List[dict]:
    """
    Download dataset_name from the HuggingFace Hub.
    Returns a list of dicts with keys: instruction, input, output.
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
    print(f"[Dataset] Raw dataset size: {len(hf_ds):,} rows")

    if max_samples is not None:
        max_samples = min(max_samples, len(hf_ds))
        hf_ds = hf_ds.select(range(max_samples))
        print(f"[Dataset] Capped at {max_samples:,} samples")

    examples = []
    skipped  = 0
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

    print(
        f"[Dataset] ✓ {len(examples):,} usable examples"
        + (f"  ({skipped} skipped — empty instruction or output)" if skipped else "")
    )
    return examples


def _load_from_jsonl(
    data_path: str,
    max_samples: Optional[int] = None,
) -> List[dict]:
    """Load examples from a local Alpaca-style JSONL file."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"[Dataset] Local file not found: '{data_path}'")

    examples = []
    skipped  = 0

    with open(data_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Line {line_no}: malformed JSON — {e}")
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

            if max_samples and len(examples) >= max_samples:
                break

    print(
        f"[Dataset] ✓ {len(examples):,} examples from '{data_path}'"
        + (f"  ({skipped} skipped)" if skipped else "")
    )
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class AlpacaDataset(Dataset):
    """
    Tokenizes Alpaca-style instruction-following examples for causal LM training.

    Masking strategy:
      prompt tokens  → label = IGNORE_INDEX  (no gradient)
      response tokens → label = token_id      (loss computed here only)

    Supports two data sources via data_source:
      "huggingface" — downloads tatsu-lab/alpaca (or any HF dataset)
      "local"       — reads a local .jsonl file
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        # Source selection
        data_source: str = "huggingface",
        # HuggingFace options
        hf_dataset_name: str = "tatsu-lab/alpaca",
        hf_split: str = "train",
        hf_cache_dir: Optional[str] = None,
        # Local file options
        data_path: Optional[str] = "dataset.jsonl",
        # Common
        max_samples: Optional[int] = None,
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
                raise ValueError("data_path must be set when data_source='local'")
            self.examples = _load_from_jsonl(data_path, max_samples)
        else:
            raise ValueError(
                f"Unknown data_source='{data_source}'. "
                "Choose 'huggingface' or 'local'."
            )

        if len(self.examples) == 0:
            raise RuntimeError(
                "[Dataset] No valid examples found. "
                "Check your data source / data_path."
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex          = self.examples[idx]
        instruction = ex["instruction"]
        input_text  = ex["input"]
        output      = ex["output"]

        prompt    = format_prompt(instruction, input_text)
        full_text = prompt + output + IM_END   # close the assistant turn

        # ── Tokenize full sequence ─────────────────────────────
        full_enc = self.tokenizer(
            full_text,
            max_length     = self.max_length,
            truncation     = True,
            padding        = False,
            return_tensors = None,
        )
        input_ids = full_enc["input_ids"]
        labels    = list(input_ids)        # copy; will be masked below

        # ── Find where response starts ─────────────────────────
        prompt_enc = self.tokenizer(
            prompt,
            max_length     = self.max_length,
            truncation     = True,
            padding        = False,
            return_tensors = None,
        )
        prompt_len = len(prompt_enc["input_ids"])

        # Mask prompt tokens from loss
        labels[:prompt_len] = [IGNORE_INDEX] * prompt_len

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels":    torch.tensor(labels,    dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Collate function  (right-padding)
# ─────────────────────────────────────────────────────────────────────────────

def collate_fn(batch: List[dict], pad_token_id: int) -> dict:
    """
    Pad all sequences in the batch to the same length (right-padding).
    Attention mask: 1 = real token, 0 = padding.
    Label padding uses IGNORE_INDEX so padding is excluded from loss.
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
# build_dataloader  — main entry point called from train.py
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloader(
    tokenizer: PreTrainedTokenizer,
    batch_size: int              = 2,
    max_length: int              = 512,
    shuffle: bool                = True,
    num_workers: int             = 0,
    # Source selection
    data_source: str             = "huggingface",
    hf_dataset_name: str        = "tatsu-lab/alpaca",
    hf_split: str               = "train",
    hf_cache_dir: Optional[str] = None,
    data_path: Optional[str]    = None,
    max_samples: Optional[int]  = None,
) -> DataLoader:
    """
    Build and return a DataLoader for Alpaca instruction data.

    Args:
        tokenizer        : HuggingFace tokenizer for the model being trained.
        batch_size       : Mini-batch size.
        max_length       : Maximum sequence length (longer sequences truncated).
        shuffle          : Shuffle data each epoch (set False for validation).
        num_workers      : DataLoader worker processes (0 = main process only).
        data_source      : "huggingface" or "local".
        hf_dataset_name  : HF Hub dataset name (default: "tatsu-lab/alpaca").
        hf_split         : Dataset split (default: "train").
        hf_cache_dir     : Optional local cache dir for HF datasets.
        data_path        : Path to local JSONL (used when data_source="local").
        max_samples      : Cap the number of examples (None = use all).

    Returns:
        torch.utils.data.DataLoader
    """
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
# Self-test   →   python dataset.py
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import textwrap
    from transformers import AutoTokenizer

    MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Self-test  |  tokenizer: {MODEL}\n{'='*60}")

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ── Test 1: HuggingFace source (8 samples only for speed) ──
    print("\n[Test 1] HuggingFace source (tatsu-lab/alpaca, 8 samples)")
    dl = build_dataloader(
        tokenizer       = tok,
        batch_size      = 2,
        max_length      = 256,
        data_source     = "huggingface",
        hf_dataset_name = "tatsu-lab/alpaca",
        max_samples     = 8,
    )

    batch = next(iter(dl))
    print(f"  input_ids  : {batch['input_ids'].shape}")
    print(f"  labels     : {batch['labels'].shape}")
    print(f"  attn_mask  : {batch['attention_mask'].shape}")

    ids    = batch["input_ids"][0]
    labels = batch["labels"][0]
    prompt_tok    = ids[labels == IGNORE_INDEX]
    response_tok  = ids[labels != IGNORE_INDEX]

    print("\n  ── Prompt (masked, no loss) ──")
    print(textwrap.indent(
        tok.decode(prompt_tok, skip_special_tokens=False)[:300], "  "
    ))
    print("\n  ── Response (loss computed here) ──")
    print(textwrap.indent(
        tok.decode(response_tok, skip_special_tokens=False)[:200], "  "
    ))

    # ── Test 2: local JSONL source ──────────────────────────────
    test_jsonl = "/tmp/_test_alpaca.jsonl"
    with open(test_jsonl, "w") as f:
        f.write(json.dumps({
            "instruction": "What is 2+2?",
            "input": "",
            "output": "2+2 equals 4.",
        }) + "\n")

    print(f"\n[Test 2] Local JSONL source ({test_jsonl})")
    dl2 = build_dataloader(
        tokenizer   = tok,
        batch_size  = 1,
        max_length  = 128,
        data_source = "local",
        data_path   = test_jsonl,
    )
    b2 = next(iter(dl2))
    print(f"  input_ids shape: {b2['input_ids'].shape}  ✓")

    print(f"\n{'='*60}\nAll self-tests passed ✓")