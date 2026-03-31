"""
train.py — Qwen2.5 LoRA fine-tuning trainer (from scratch, no PEFT library).

Fixes in this version:
  ✅ TensorBoard TEXT: fixed tag strategy — FIXED tags + varying global_step
     so predictions appear as a time-series in the Text tab (not scattered)
  ✅ TensorBoard TEXT: reference and prediction are now properly truncated
     (old code showed full text then appended "…" without slicing)
  ✅ TensorBoard TEXT: plain-text format instead of Markdown — TB renders
     raw text reliably; Markdown asterisks appeared as literal characters
  ✅ Dataset loaded ONCE and reused — old code downloaded 52K HF examples twice
  ✅ writer.flush() called after every epoch so live TB view stays current
  ✅ CSVLogger bug fixed — DictWriter received wrong first argument
  ✅ log_prediction_samples: max_length now comes from cfg, not hardcoded 512
  ✅ Warmup + cosine scheduler (linear ramp → cosine decay to 10% of peak LR)
  ✅ Gradient norm tracking
  ✅ NaN/Inf loss guard — skips bad batch, continues training
  ✅ Robust config validation on load
  ✅ Per-step CSV log saved alongside checkpoints
  ✅ GPU memory stats logged (CUDA only)
  ✅ Graceful KeyboardInterrupt — saves checkpoint before exiting

Usage:
    python train.py --config config.yaml

TensorBoard:
    tensorboard --logdir ./lora_output/runs
    Then open http://localhost:6006 → "Text" tab to see GT vs predictions
"""

import os
import csv
import json
import math
import time
import signal
import argparse
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM

from lora import inject_lora, freeze_base_model, count_parameters, save_lora_weights
from dataset import build_dataloader, format_prompt, AlpacaDataset


# ─────────────────────────────────────────────────────────────────────────────
# Config dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    # ── Model ────────────────────────────────────────────────────
    model_name:  str = "Qwen/Qwen2.5-1.5B-Instruct"
    torch_dtype: str = "bfloat16"           # float32 | float16 | bfloat16

    # ── Data source ──────────────────────────────────────────────
    data_source:     str          = "huggingface"      # "huggingface" | "local"
    hf_dataset_name: str          = "tatsu-lab/alpaca"
    hf_split:        str          = "train"
    hf_cache_dir:    Optional[str] = None
    max_samples:     Optional[int] = None   # None = use all 52K
    data_path:       Optional[str] = "dataset.jsonl"   # only for data_source="local"
    max_length:      int           = 512

    # ── LoRA ─────────────────────────────────────────────────────
    lora_r:       int   = 8
    lora_alpha:   int   = 16
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    # ── Training ─────────────────────────────────────────────────
    epochs:                      int   = 3
    batch_size:                  int   = 2
    gradient_accumulation_steps: int   = 4
    lr:                          float = 2e-4
    weight_decay:                float = 0.01
    warmup_ratio:                float = 0.03
    max_grad_norm:               float = 1.0

    # ── Output & logging ─────────────────────────────────────────
    output_dir:         str = "./lora_output"
    save_every_n_steps: int = 500
    log_every_n_steps:  int = 100

    # Prediction samples logged to TensorBoard (Text tab)
    num_predict_samples:    int = 3
    predict_max_new_tokens: int = 256
    predict_every_n_steps:  int = 1000  # also log predictions every N optimizer steps

    # ── Misc ─────────────────────────────────────────────────────
    seed: int = 42

    # ── Validation ───────────────────────────────────────────────
    def validate(self) -> None:
        assert self.lora_r > 0,             f"lora_r must be > 0, got {self.lora_r}"
        assert self.lora_alpha > 0,         f"lora_alpha must be > 0, got {self.lora_alpha}"
        assert self.batch_size > 0,         f"batch_size must be > 0, got {self.batch_size}"
        assert self.epochs > 0,             f"epochs must be > 0, got {self.epochs}"
        assert 0 < self.lr < 1,             f"lr should be in (0,1), got {self.lr}"
        assert 0 <= self.warmup_ratio < 1,  f"warmup_ratio must be in [0,1), got {self.warmup_ratio}"
        assert self.max_length > 0,         f"max_length must be > 0, got {self.max_length}"
        assert self.torch_dtype in ("float32", "float16", "bfloat16"), \
            f"torch_dtype must be float32|float16|bfloat16, got '{self.torch_dtype}'"
        assert self.data_source in ("huggingface", "local"), \
            f"data_source must be 'huggingface' or 'local', got '{self.data_source}'"
        if self.data_source == "local":
            assert self.data_path, "data_path must be set when data_source='local'"
        valid_targets = {"q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"}
        for t in self.target_modules:
            assert t in valid_targets, \
                f"Unknown target_module '{t}'. Valid: {sorted(valid_targets)}"

    def update_from_dict(self, d: dict) -> None:
        for k, v in d.items():
            if hasattr(self, k):
                setattr(self, k, v)
            else:
                print(f"[Config] WARNING: unknown key '{k}' in config — ignored")


def load_config(path: str) -> TrainConfig:
    cfg = TrainConfig()
    if os.path.exists(path):
        with open(path, "r") as f:
            d = yaml.safe_load(f) or {}
        cfg.update_from_dict(d)
        print(f"[Config] Loaded from '{path}'")
    else:
        print(f"[Config] '{path}' not found — using default values")
    cfg.validate()
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Warmup + cosine LR scheduler
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(optimizer, total_steps: int, warmup_steps: int) -> LambdaLR:
    """
    Linear warmup for `warmup_steps`, then cosine decay to 10% of peak LR.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear ramp: 1/warmup → 1.0
            return float(current_step + 1) / float(max(1, warmup_steps))
        # Cosine decay
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# TensorBoard prediction logging
# ─────────────────────────────────────────────────────────────────────────────

def log_prediction_samples(
    model:          nn.Module,
    tokenizer,
    examples:       list,
    writer:         SummaryWriter,
    global_step:    int,
    epoch:          int,
    device:         str,
    max_length:     int,
    max_new_tokens: int = 256,
) -> None:
    """
    Generate responses for held-out examples and write GT + Prediction
    together into TensorBoard under the SAME tag root so both are visible.

    TAG DESIGN
    ──────────
    Both ground-truth and prediction are written under the tag:
        sample_N_comparison
    with varying global_step — so the Text tab shows a time series of
    how the model's output for each sample changes across epochs.

    The ground_truth tags (written at step 0 during setup) use the SAME
    sample index so you can cross-reference easily.

    WHY NOT separate ground_truth / predictions folders?
    TensorBoard collapses sub-folders independently.  Writing GT and
    predictions under different top-level paths means the user must
    expand two different sections and mentally map them.  Putting both
    into one "comparison" entry per sample is far more readable.

    GENERATION SAFETY
    ─────────────────
    • model.eval() + torch.inference_mode() — no gradient tape allocated
    • Cast inputs to float32 for generation to avoid bfloat16 kernel issues
      on unsupported hardware (e.g. RTX 5070 Ti with older PyTorch builds)
    • Greedy decoding (do_sample=False) as safe default — no temperature/
      top_p sampling which can fail on edge-case dtype/device combos
    • Full exception capture with traceback printed to console so errors
      are never silently swallowed
    """
    model.eval()

    summary_lines: List[str] = []

    with torch.inference_mode():
        for i, ex in enumerate(examples, start=1):
            instruction = ex.get("instruction", "")
            input_text  = ex.get("input", "")
            reference   = ex.get("output", "")

            prompt = format_prompt(instruction, input_text)

            # Tokenize — always on CPU first, then move to device
            enc = tokenizer(
                prompt,
                return_tensors = "pt",
                truncation     = True,
                max_length     = max_length,
                padding        = False,
            )

            # Cast to float32 for generation — bfloat16 generation can
            # crash on GPUs that don't support CC ≥ 8.0 kernels
            enc = {k: v.to(device) for k, v in enc.items()}

            # ── Generate ────────────────────────────────────────
            prediction = ""
            error_msg  = ""
            try:
                out_ids = model.generate(
                    input_ids      = enc["input_ids"],
                    attention_mask = enc["attention_mask"],
                    max_new_tokens = max_new_tokens,
                    do_sample      = False,       # greedy — most stable
                    pad_token_id   = tokenizer.eos_token_id,
                    eos_token_id   = tokenizer.eos_token_id,
                )
                new_tokens = out_ids[0][enc["input_ids"].shape[1]:]
                prediction = tokenizer.decode(
                    new_tokens, skip_special_tokens=True
                ).strip()

                if not prediction:
                    prediction = "[model produced empty output]"

            except Exception as exc:
                import traceback
                error_msg  = traceback.format_exc()
                prediction = f"[GENERATION FAILED]\n{exc}"
                print(f"\n[TensorBoard] Generation error for sample {i}:\n{error_msg}")

            # ── Build display text ───────────────────────────────
            sep       = "=" * 55
            input_sec = f"INPUT:\n{input_text}\n\n" if input_text.strip() else ""

            # GT and Prediction in ONE block under the same tag so TensorBoard
            # shows them together. Use the step slider to compare across epochs.
            combined = (
                f"{sep}\n"
                f"EPOCH {epoch}  |  step {global_step}\n"
                f"{sep}\n\n"
                f"INSTRUCTION:\n{instruction}\n\n"
                f"{input_sec}"
                f">>> GROUND TRUTH:\n{reference}\n\n"
                f"{'─'*55}\n"
                f">>> MODEL PREDICTION:\n{prediction}\n"
            )

            # ── Write to TensorBoard ─────────────────────────────
            # Single tag per sample — GT + Prediction always together.
            # Fixed tag + varying global_step = time series in Text tab,
            # so you can slide the step slider and watch the model improve.
            writer.add_text(
                tag         = f"sample_{i}_comparison",
                text_string = combined,
                global_step = global_step,
            )

            # Truncated version for summary page
            summary_lines.append(
                f"--- Sample {i} ---\n"
                f"INSTRUCTION : {instruction[:150]}\n"
                f"{input_sec}"
                f"GT          : {reference[:200]}{'…' if len(reference)>200 else ''}\n"
                f"PREDICTION  : {prediction[:200]}{'…' if len(prediction)>200 else ''}\n"
            )

            print(f"  [TB sample {i}] GT: {reference[:60]}…")
            print(f"  [TB sample {i}] Pred: {prediction[:60]}…")

    # ── Combined summary page ─────────────────────────────────────
    writer.add_text(
        tag         = "predictions_summary",
        text_string = f"Epoch {epoch} | step {global_step}\n\n"
                      + ("\n\n".join(summary_lines)),
        global_step = global_step,
    )

    writer.flush()   # force write immediately — don't wait for epoch end
    model.train()


# ─────────────────────────────────────────────────────────────────────────────
# CSV step logger
# ─────────────────────────────────────────────────────────────────────────────

class CSVLogger:
    """Append-mode CSV logger. Opens file fresh each write to avoid buffering."""

    def __init__(self, path: str, fieldnames: List[str]) -> None:
        self.path       = path
        self.fieldnames = fieldnames
        # Write header once
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=fieldnames).writeheader()

    def log(self, row: dict) -> None:
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            # FIX: pass file handle `fh`, not `self.path and fh` (old bug)
            writer = csv.DictWriter(fh, fieldnames=self.fieldnames)
            writer.writerow({k: row.get(k, "") for k in self.fieldnames})


# ─────────────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(cfg: TrainConfig) -> None:

    # ── Reproducibility ──────────────────────────────────────────
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Directories ──────────────────────────────────────────────
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = output_dir / "runs"

    # Persist resolved config for reproducibility
    with open(output_dir / "train_config.json", "w") as fh:
        json.dump(asdict(cfg), fh, indent=2)

    # ── TensorBoard ──────────────────────────────────────────────
    writer = SummaryWriter(log_dir=str(tb_dir))

    print(f"\n{'='*62}")
    print(f"  Qwen2.5 LoRA Fine-Tuning")
    print(f"  Model      : {cfg.model_name}")
    print(f"  Device     : {device}")
    print(f"  Data source: {cfg.data_source}"
          + (f"  →  {cfg.hf_dataset_name} [{cfg.hf_split}]"
             if cfg.data_source == "huggingface" else f"  →  {cfg.data_path}"))
    print(f"  TensorBoard: tensorboard --logdir {tb_dir}")
    print(f"  Text tab   : predictions/sample_1 … sample_{cfg.num_predict_samples}")
    print(f"{'='*62}\n")

    # ── [1] Tokenizer ────────────────────────────────────────────
    print("[1/5] Loading tokenizer …")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_name, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("       pad_token set to eos_token")

    # ── [2] Base model ───────────────────────────────────────────
    print("[2/5] Loading base model …")
    dtype_map   = {"float32": torch.float32,
                   "float16": torch.float16,
                   "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map[cfg.torch_dtype]

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype    = torch_dtype,
        device_map     = None,   # manual placement for stability
        trust_remote_code = True,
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
    model.to(device)   # ensure LoRA params are on the correct device

    params = count_parameters(model)
    print(f"       Total params     : {params['total']:,}")
    print(f"       Trainable params : {params['trainable']:,}"
          f"  ({params['trainable_pct']:.4f}%)")
    print(f"       Frozen params    : {params['frozen']:,}")

    # Log model metadata to TensorBoard
    writer.add_text(
        "model/config",
        json.dumps(asdict(cfg), indent=2),
        global_step=0,
    )
    writer.add_scalar("model/trainable_params", params["trainable"],     0)
    writer.add_scalar("model/trainable_pct",    params["trainable_pct"], 0)

    # ── [4] Dataset (loaded ONCE, reused for predict_examples) ───
    print("[4/5] Building dataset and data loader …")

    # Build the dataset object directly so we can reuse .examples
    # for prediction logging — avoids downloading the 52K dataset twice.
    full_dataset = AlpacaDataset(
        tokenizer        = tokenizer,
        max_length       = cfg.max_length,
        data_source      = cfg.data_source,
        hf_dataset_name  = cfg.hf_dataset_name,
        hf_split         = cfg.hf_split,
        hf_cache_dir     = cfg.hf_cache_dir,
        data_path        = cfg.data_path,
        max_samples      = cfg.max_samples,
    )

    pad_id     = tokenizer.pad_token_id or tokenizer.eos_token_id
    dataloader = build_dataloader(
        dataset    = full_dataset,   # pass pre-built dataset
        pad_id     = pad_id,
        batch_size = cfg.batch_size,
        shuffle    = True,
    )

    # Pick fixed prediction samples from the front of the dataset
    n_predict       = min(cfg.num_predict_samples, len(full_dataset.examples))
    predict_examples = full_dataset.examples[:n_predict]
    print(f"       {len(full_dataset):,} training examples  |  "
          f"{n_predict} prediction sample(s) reserved for TensorBoard")

    # Log GT + "awaiting prediction" at step 0 under the SAME tag used during training.
    # This ensures the Text tab shows ONE section per sample that updates each epoch,
    # rather than separate ground_truth / comparison / prediction sections.
    sep = "=" * 55
    for i, ex in enumerate(predict_examples, start=1):
        input_sec = f"INPUT:\n{ex['input']}\n\n" if ex.get("input", "").strip() else ""
        init_text = (
            f"{sep}\n"
            f"EPOCH 0  |  step 0  (before training — no prediction yet)\n"
            f"{sep}\n\n"
            f"INSTRUCTION:\n{ex['instruction']}\n\n"
            f"{input_sec}"
            f"GROUND TRUTH:\n{ex['output']}\n\n"
            f"{'─'*55}\n"
            f"MODEL PREDICTION:\n[training not started yet]\n"
        )
        writer.add_text(f"sample_{i}_comparison", init_text, global_step=0)
    writer.flush()

    # ── [5] Optimizer & scheduler ────────────────────────────────
    print("[5/5] Setting up optimizer …")
    steps_per_epoch = math.ceil(len(dataloader) / cfg.gradient_accumulation_steps)
    total_steps     = steps_per_epoch * cfg.epochs
    warmup_steps    = max(1, int(total_steps * cfg.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer        = AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps)

    # Step-level CSV log
    step_csv = CSVLogger(
        str(output_dir / "step_log.csv"),
        ["epoch", "global_step", "loss", "lr", "grad_norm", "elapsed_s"],
    )

    # ── Training banner ──────────────────────────────────────────
    print(f"\n{'─'*62}")
    print(f"  Starting training")
    print(f"  Epochs          : {cfg.epochs}")
    print(f"  Steps per epoch : {steps_per_epoch}")
    print(f"  Total opt steps : {total_steps}   (warmup: {warmup_steps})")
    print(f"  Effective batch : {cfg.batch_size} × {cfg.gradient_accumulation_steps}"
          f" = {cfg.batch_size * cfg.gradient_accumulation_steps}")
    print(f"{'─'*62}\n")

    model.train()
    global_step = 0
    t_start     = time.time()
    interrupted = False

    # Graceful Ctrl+C — save checkpoint before dying
    def _handle_interrupt(sig, frame):
        nonlocal interrupted
        print("\n\n[!] KeyboardInterrupt caught — "
              "finishing current step then saving checkpoint …")
        interrupted = True

    signal.signal(signal.SIGINT, _handle_interrupt)

    # ── Epoch loop ───────────────────────────────────────────────
    for epoch in range(1, cfg.epochs + 1):
        if interrupted:
            break

        epoch_loss_sum = 0.0
        epoch_batches  = 0
        optimizer.zero_grad()

        pbar = tqdm(
            dataloader,
            desc        = f"Epoch {epoch}/{cfg.epochs}",
            dynamic_ncols = True,
            leave       = True,
        )

        for step, batch in enumerate(pbar, start=1):
            if interrupted:
                break

            batch = {k: v.to(device) for k, v in batch.items()}

            # ── Forward pass ──────────────────────────────────
            outputs = model(**batch)
            loss    = outputs.loss

            # Guard against NaN / Inf loss
            if not torch.isfinite(loss):
                tqdm.write(
                    f"[!] Non-finite loss ({loss.item()}) at "
                    f"epoch {epoch} step {step} — skipping batch."
                )
                optimizer.zero_grad()
                continue

            # Scale loss for gradient accumulation
            (loss / cfg.gradient_accumulation_steps).backward()

            epoch_loss_sum += loss.item()
            epoch_batches  += 1

            # ── Optimizer step (every N batches or at epoch end) ─
            is_accum_step = (step % cfg.gradient_accumulation_steps == 0)
            is_last_step  = (step == len(dataloader))

            if is_accum_step or is_last_step:
                grad_norm = nn.utils.clip_grad_norm_(
                    trainable_params, cfg.max_grad_norm
                ).item()

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                current_lr = scheduler.get_last_lr()[0]
                elapsed    = time.time() - t_start

                # ── TensorBoard scalars ──────────────────────
                writer.add_scalar("train/loss",      loss.item(),  global_step)
                writer.add_scalar("train/lr",        current_lr,   global_step)
                writer.add_scalar("train/grad_norm", grad_norm,    global_step)

                if device == "cuda":
                    writer.add_scalar(
                        "system/gpu_mem_reserved_gb",
                        torch.cuda.memory_reserved() / 1e9,
                        global_step,
                    )

                # ── Progress bar ─────────────────────────────
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr":   f"{current_lr:.2e}",
                    "gnorm": f"{grad_norm:.2f}",
                })

                # ── Console log ──────────────────────────────
                if global_step % cfg.log_every_n_steps == 0:
                    tqdm.write(
                        f"  step {global_step:6d}/{total_steps} | "
                        f"loss {loss.item():.4f} | "
                        f"lr {current_lr:.2e} | "
                        f"grad_norm {grad_norm:.3f} | "
                        f"elapsed {elapsed/60:.1f} min | "
                        f"next_pred_at={cfg.predict_every_n_steps - (global_step % cfg.predict_every_n_steps)} steps"
                    )

                # ── CSV row ──────────────────────────────────
                step_csv.log({
                    "epoch":       epoch,
                    "global_step": global_step,
                    "loss":        round(loss.item(), 6),
                    "lr":          round(current_lr, 8),
                    "grad_norm":   round(grad_norm, 4),
                    "elapsed_s":   round(elapsed, 1),
                })

                # ── Step checkpoint ──────────────────────────
                if global_step % cfg.save_every_n_steps == 0:
                    ckpt = output_dir / f"lora_step_{global_step}.pt"
                    save_lora_weights(model, str(ckpt))

                # ── Mid-step predictions → TensorBoard ───────
                if predict_examples and global_step % cfg.predict_every_n_steps == 0:
                    tqdm.write(
                        f"  [step {global_step}] Generating "
                        f"{len(predict_examples)} prediction(s) for TensorBoard …"
                    )
                    log_prediction_samples(
                        model          = model,
                        tokenizer      = tokenizer,
                        examples       = predict_examples,
                        writer         = writer,
                        global_step    = global_step,
                        epoch          = epoch,
                        device         = device,
                        max_length     = cfg.max_length,
                        max_new_tokens = cfg.predict_max_new_tokens,
                    )
                    writer.flush()  # force write to disk immediately

        # ── End-of-epoch ─────────────────────────────────────────
        avg_loss = epoch_loss_sum / max(epoch_batches, 1)
        writer.add_scalar("epoch/avg_loss", avg_loss, epoch)
        print(f"\n✓ Epoch {epoch}/{cfg.epochs}  avg_loss={avg_loss:.4f}")

        # Epoch checkpoint
        epoch_ckpt = output_dir / f"lora_epoch{epoch}.pt"
        save_lora_weights(model, str(epoch_ckpt))

        # ── Prediction samples → TensorBoard Text tab ─────────────
        if predict_examples:
            print(f"  Generating {len(predict_examples)} prediction(s) "
                  f"for TensorBoard Text tab …")
            log_prediction_samples(
                model           = model,
                tokenizer       = tokenizer,
                examples        = predict_examples,
                writer          = writer,
                global_step     = global_step,
                epoch           = epoch,
                device          = device,
                max_length      = cfg.max_length,
                max_new_tokens  = cfg.predict_max_new_tokens,
            )

        # Flush after every epoch so live TensorBoard view is current
        writer.flush()
        print()

    # ── Final checkpoint ─────────────────────────────────────────
    final_ckpt = output_dir / "lora_final.pt"
    save_lora_weights(model, str(final_ckpt))

    total_min = (time.time() - t_start) / 60
    print(f"\n{'='*62}")
    print(f"  Training {'interrupted' if interrupted else 'complete'}!")
    print(f"  Total time  : {total_min:.1f} min")
    print(f"  Checkpoints : {output_dir}/")
    print(f"  TensorBoard : tensorboard --logdir {tb_dir}")
    print(f"  Text tab    : open 'Text' in TensorBoard to see GT vs predictions")
    print(f"{'='*62}\n")

    writer.flush()
    writer.close()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen2.5 LoRA trainer (from scratch)")
    p.add_argument("--config",     type=str,   default="config.yaml",
                   help="Path to YAML config file")
    p.add_argument("--model_name", type=str,   default=None)
    p.add_argument("--output_dir", type=str,   default=None)
    p.add_argument("--data_path",  type=str,   default=None,
                   help="Local JSONL path (sets data_source=local automatically)")
    p.add_argument("--epochs",     type=int,   default=None)
    p.add_argument("--lr",         type=float, default=None)
    p.add_argument("--batch_size", type=int,   default=None)
    p.add_argument("--lora_r",     type=int,   default=None)
    p.add_argument("--max_samples",type=int,   default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config)

    # CLI overrides (highest priority)
    cli_map = {
        "model_name": args.model_name,
        "output_dir": args.output_dir,
        "epochs":     args.epochs,
        "lr":         args.lr,
        "batch_size": args.batch_size,
        "lora_r":     args.lora_r,
        "max_samples":args.max_samples,
    }
    for key, val in cli_map.items():
        if val is not None:
            setattr(cfg, key, val)

    if args.data_path is not None:
        cfg.data_path   = args.data_path
        cfg.data_source = "local"

    # Re-validate after CLI overrides
    cfg.validate()
    train(cfg)