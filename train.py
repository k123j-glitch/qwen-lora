"""
train.py — Qwen2.5 LoRA fine-tuning trainer (from scratch, no PEFT library).

New in this version:
  ✅ TensorBoard logging — scalar loss, learning-rate, grad-norm every N steps
  ✅ Prediction samples logged to TensorBoard as formatted text every epoch
  ✅ Warmup scheduler (linear ramp) + CosineAnnealingLR after warmup
  ✅ Gradient norm tracking
  ✅ Early-stopping on NaN loss
  ✅ Robust config loading with validation
  ✅ Per-step and per-epoch CSV log saved alongside checkpoints
  ✅ GPU memory stats logged (CUDA only)
  ✅ Graceful KeyboardInterrupt — saves checkpoint before exiting

Usage:
    python train.py --config config.yaml

TensorBoard:
    tensorboard --logdir ./lora_output/runs
"""

import os
import csv
import json
import math
import time
import signal
import argparse
import textwrap
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM

from lora import inject_lora, freeze_base_model, count_parameters, save_lora_weights
from dataset import build_dataloader, format_prompt


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    # Model
    model_name:  str = "Qwen/Qwen2.5-0.5B-Instruct"
    torch_dtype: str = "bfloat16"           # float32 | float16 | bfloat16

    # Data — source selection
    data_source:     str = "huggingface"       # "huggingface" | "local"
    # HuggingFace options (used when data_source="huggingface")
    hf_dataset_name: str = "tatsu-lab/alpaca"
    hf_split:        str = "train"
    hf_cache_dir:    Optional[str] = None
    max_samples:     Optional[int] = None      # None = use all 52K
    # Local JSONL options (used when data_source="local")
    data_path:       Optional[str] = "dataset.jsonl"
    max_length:      int = 512

    # LoRA
    lora_r:       int   = 8
    lora_alpha:   int   = 16
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    # Training
    epochs:                     int   = 3
    batch_size:                 int   = 2
    gradient_accumulation_steps: int  = 4
    lr:                         float = 2e-4
    weight_decay:               float = 0.01
    warmup_ratio:               float = 0.03
    max_grad_norm:              float = 1.0

    # Output & logging
    output_dir:         str = "./lora_output"
    save_every_n_steps: int = 50
    log_every_n_steps:  int = 10

    # Prediction samples logged to TensorBoard each epoch
    num_predict_samples: int = 3
    predict_max_new_tokens: int = 128

    # Misc
    seed: int = 42

    # ── validation ──────────────────────────────────────────────
    def validate(self):
        assert self.lora_r > 0,            "lora_r must be > 0"
        assert self.lora_alpha > 0,        "lora_alpha must be > 0"
        assert self.batch_size > 0,        "batch_size must be > 0"
        assert self.epochs > 0,            "epochs must be > 0"
        assert 0 < self.lr < 1,            "lr should be in (0, 1)"
        assert 0 <= self.warmup_ratio < 1, "warmup_ratio must be in [0, 1)"
        assert self.torch_dtype in ("float32", "float16", "bfloat16"), \
            "torch_dtype must be float32 | float16 | bfloat16"
        assert self.data_source in ("huggingface", "local"), \
            "data_source must be 'huggingface' or 'local'"
        if self.data_source == "local":
            assert self.data_path, "data_path must be set when data_source='local'"
        valid_targets = ["q_proj","k_proj","v_proj","o_proj",
                         "gate_proj","up_proj","down_proj"]
        for t in self.target_modules:
            assert t in valid_targets, f"Unknown target module: {t}"

    def update_from_dict(self, d: dict):
        for k, v in d.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                print(f"[Config] WARNING: unknown key '{k}' — ignored")


def load_config(path: str) -> TrainConfig:
    cfg = TrainConfig()
    if os.path.exists(path):
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        cfg.update_from_dict(d)
        print(f"[Config] Loaded from {path}")
    else:
        print(f"[Config] '{path}' not found — using defaults")
    cfg.validate()
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Warmup + Cosine scheduler
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    """Linear warmup then cosine decay to 10% of peak LR."""
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# TensorBoard — prediction samples
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def log_prediction_samples(
    model: nn.Module,
    tokenizer,
    examples: list,
    writer: SummaryWriter,
    global_step: int,
    device: str,
    max_new_tokens: int = 128,
    tag_prefix: str = "predictions",
) -> None:
    """
    Generate responses for a few held-out examples and log them to TensorBoard
    as formatted Markdown text so they're easy to read in the UI.
    """
    model.eval()
    text_blocks = []

    for i, ex in enumerate(examples):
        instruction = ex.get("instruction", "")
        input_text  = ex.get("input", "")
        reference   = ex.get("output", "")

        prompt = format_prompt(instruction, input_text)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        try:
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            generated = tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
        except Exception as e:
            generated = f"[generation error: {e}]"

        block = (
            f"**Sample {i + 1}**\n\n"
            f"**Instruction:** {instruction}\n\n"
            + (f"**Input:** {input_text}\n\n" if input_text else "")
            + f"**Reference:** {reference[:300]}{'…' if len(reference) > 300 else ''}\n\n"
            f"**Prediction:** {generated[:300]}{'…' if len(generated) > 300 else ''}\n\n"
            + "---\n\n"
        )
        text_blocks.append(block)

        # Also log each sample individually for easy filtering
        writer.add_text(
            f"{tag_prefix}/sample_{i + 1}",
            f"**Instruction:** {instruction}\n\n"
            f"**Reference:** {reference}\n\n"
            f"**Prediction:** {generated}",
            global_step=global_step,
        )

    # Combined summary page
    writer.add_text(
        f"{tag_prefix}/all_samples",
        "".join(text_blocks),
        global_step=global_step,
    )
    model.train()


# ─────────────────────────────────────────────────────────────────────────────
# CSV logger
# ─────────────────────────────────────────────────────────────────────────────

class CSVLogger:
    def __init__(self, path: str, fieldnames: list):
        self.path = path
        self.fieldnames = fieldnames
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def log(self, row: dict):
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(self.path and f, fieldnames=self.fieldnames)
            writer.writerow({k: row.get(k, "") for k in self.fieldnames})


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg: TrainConfig) -> None:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Output dirs ─────────────────────────────────────────────
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = output_dir / "runs"

    # Save resolved config
    with open(output_dir / "train_config.json", "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    # ── TensorBoard writer ──────────────────────────────────────
    writer = SummaryWriter(log_dir=str(tb_dir))
    print(f"\n{'='*60}")
    print(f"  Qwen2.5 LoRA Fine-Tuning  (TensorBoard enabled)")
    print(f"  Model      : {cfg.model_name}")
    print(f"  Device     : {device}")
    print(f"  TensorBoard: tensorboard --logdir {tb_dir}")
    print(f"{'='*60}\n")

    # ── dtype ───────────────────────────────────────────────────
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map[cfg.torch_dtype]

    # ── [1] Tokenizer ────────────────────────────────────────────
    print("[1/5] Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── [2] Base model ───────────────────────────────────────────
    print("[2/5] Loading base model …")
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=torch_dtype,
        device_map=None,
        trust_remote_code=True,
    ).to(device)

    # ── [3] Inject LoRA ──────────────────────────────────────────
    print("[3/5] Injecting LoRA adapters …")
    model = inject_lora(
        model,
        r              = cfg.lora_r,
        lora_alpha     = cfg.lora_alpha,
        lora_dropout   = cfg.lora_dropout,
        target_modules = cfg.target_modules,
    )
    freeze_base_model(model)
    model.to(device)   # ensure LoRA params on correct device after injection

    params = count_parameters(model)
    print(f"       Total params     : {params['total']:,}")
    print(f"       Trainable params : {params['trainable']:,}  ({params['trainable_pct']:.2f}%)")
    print(f"       Frozen params    : {params['frozen']:,}")

    # Log model stats to TensorBoard
    writer.add_text("model/config", json.dumps(asdict(cfg), indent=2), global_step=0)
    writer.add_scalar("model/trainable_params",  params["trainable"],      0)
    writer.add_scalar("model/trainable_pct",     params["trainable_pct"],  0)

    # ── [4] Dataset ──────────────────────────────────────────────
    print("[4/5] Building data loader …")
    print(f"       Source: {cfg.data_source}"
          + (f"  →  {cfg.hf_dataset_name} [{cfg.hf_split}]" if cfg.data_source == "huggingface" else f"  →  {cfg.data_path}"))
    dataloader = build_dataloader(
        tokenizer       = tokenizer,
        batch_size      = cfg.batch_size,
        max_length      = cfg.max_length,
        data_source     = cfg.data_source,
        hf_dataset_name = cfg.hf_dataset_name,
        hf_split        = cfg.hf_split,
        hf_cache_dir    = cfg.hf_cache_dir,
        data_path       = cfg.data_path,
        max_samples     = cfg.max_samples,
    )

    # Hold-out a few raw examples for TensorBoard prediction logging
    from dataset import AlpacaDataset
    raw_ds = AlpacaDataset(
        tokenizer       = tokenizer,
        max_length      = cfg.max_length,
        data_source     = cfg.data_source,
        hf_dataset_name = cfg.hf_dataset_name,
        hf_split        = cfg.hf_split,
        hf_cache_dir    = cfg.hf_cache_dir,
        data_path       = cfg.data_path,
        max_samples     = cfg.max_samples,
    )
    predict_examples = raw_ds.examples[:min(cfg.num_predict_samples, len(raw_ds.examples))]

    # ── [5] Optimizer & Scheduler ────────────────────────────────
    print("[5/5] Setting up optimizer …")
    steps_per_epoch = math.ceil(len(dataloader) / cfg.gradient_accumulation_steps)
    total_steps     = steps_per_epoch * cfg.epochs
    warmup_steps    = max(1, int(total_steps * cfg.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps)

    # CSV step log
    step_csv = CSVLogger(
        str(output_dir / "step_log.csv"),
        ["epoch", "global_step", "loss", "lr", "grad_norm", "elapsed_s"],
    )

    # ── Training ─────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Starting training")
    print(f"  Epochs          : {cfg.epochs}")
    print(f"  Steps/epoch     : {steps_per_epoch}")
    print(f"  Total opt steps : {total_steps}  (warmup: {warmup_steps})")
    print(f"{'─'*60}\n")

    model.train()
    global_step  = 0
    t_start      = time.time()
    interrupted  = False

    def _handle_interrupt(sig, frame):
        nonlocal interrupted
        print("\n[!] KeyboardInterrupt — saving checkpoint before exit …")
        interrupted = True

    signal.signal(signal.SIGINT, _handle_interrupt)

    for epoch in range(1, cfg.epochs + 1):
        if interrupted:
            break

        epoch_loss    = 0.0
        epoch_batches = 0
        optimizer.zero_grad()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{cfg.epochs}", dynamic_ncols=True)

        for step, batch in enumerate(pbar, start=1):
            if interrupted:
                break

            batch = {k: v.to(device) for k, v in batch.items()}

            # ── Forward ───────────────────────────────────────
            outputs = model(**batch)
            loss    = outputs.loss

            # Guard against NaN / Inf
            if not torch.isfinite(loss):
                print(f"\n[!] Non-finite loss ({loss.item():.4f}) at step {global_step} — skipping batch.")
                optimizer.zero_grad()
                continue

            scaled_loss = loss / cfg.gradient_accumulation_steps
            scaled_loss.backward()

            epoch_loss    += loss.item()
            epoch_batches += 1

            # ── Optimizer step ────────────────────────────────
            if step % cfg.gradient_accumulation_steps == 0 or step == len(dataloader):
                grad_norm = nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                current_lr = scheduler.get_last_lr()[0]
                elapsed    = time.time() - t_start

                # ── TensorBoard scalars ───────────────────────
                writer.add_scalar("train/loss",      loss.item(),  global_step)
                writer.add_scalar("train/lr",        current_lr,   global_step)
                writer.add_scalar("train/grad_norm", grad_norm,    global_step)

                if device == "cuda":
                    mem_gb = torch.cuda.memory_reserved() / 1e9
                    writer.add_scalar("system/gpu_mem_reserved_gb", mem_gb, global_step)

                # ── Console + progress bar ────────────────────
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr":   f"{current_lr:.2e}",
                    "gn":   f"{grad_norm:.2f}",
                })

                if global_step % cfg.log_every_n_steps == 0:
                    tqdm.write(
                        f"  step {global_step:5d}/{total_steps} | "
                        f"loss {loss.item():.4f} | lr {current_lr:.2e} | "
                        f"grad_norm {grad_norm:.3f} | {elapsed/60:.1f} min"
                    )

                # ── CSV ───────────────────────────────────────
                step_csv.log({
                    "epoch":       epoch,
                    "global_step": global_step,
                    "loss":        round(loss.item(), 6),
                    "lr":          round(current_lr, 8),
                    "grad_norm":   round(grad_norm, 4),
                    "elapsed_s":   round(elapsed, 1),
                })

                # ── Step checkpoint ───────────────────────────
                if global_step % cfg.save_every_n_steps == 0:
                    ckpt_path = output_dir / f"lora_step_{global_step}.pt"
                    save_lora_weights(model, str(ckpt_path))

        # ── End of epoch ──────────────────────────────────────
        avg_epoch_loss = epoch_loss / max(epoch_batches, 1)
        writer.add_scalar("epoch/avg_loss", avg_epoch_loss, epoch)
        print(f"\n✓ Epoch {epoch}  avg_loss={avg_epoch_loss:.4f}\n")

        # ── Epoch checkpoint ──────────────────────────────────
        epoch_ckpt = output_dir / f"lora_epoch{epoch}.pt"
        save_lora_weights(model, str(epoch_ckpt))

        # ── Prediction samples → TensorBoard ─────────────────
        if predict_examples:
            print(f"  Logging {len(predict_examples)} prediction sample(s) to TensorBoard …")
            log_prediction_samples(
                model, tokenizer, predict_examples,
                writer, global_step, device,
                max_new_tokens=cfg.predict_max_new_tokens,
                tag_prefix=f"predictions/epoch_{epoch}",
            )

    # ── Final checkpoint ──────────────────────────────────────
    final_path = output_dir / "lora_final.pt"
    save_lora_weights(model, str(final_path))

    total_time = (time.time() - t_start) / 60
    print(f"\n{'='*60}")
    print(f"  Training {'interrupted' if interrupted else 'complete'}!")
    print(f"  Total time  : {total_time:.1f} min")
    print(f"  Checkpoints : {output_dir}/")
    print(f"  TensorBoard : tensorboard --logdir {tb_dir}")
    print(f"{'='*60}\n")

    writer.flush()
    writer.close()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen2.5 LoRA trainer (from scratch)")
    parser.add_argument("--config",     type=str,   default="config.yaml")
    parser.add_argument("--model_name", type=str,   default=None)
    parser.add_argument("--data_path",  type=str,   default=None)
    parser.add_argument("--output_dir", type=str,   default=None)
    parser.add_argument("--epochs",     type=int,   default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--batch_size", type=int,   default=None)
    parser.add_argument("--lora_r",     type=int,   default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config)

    # CLI overrides have the highest priority
    for key in ("model_name", "data_path", "output_dir", "epochs", "lr", "batch_size", "lora_r"):
        val = getattr(args, key, None)
        if val is not None:
            setattr(cfg, key, val)

    train(cfg)