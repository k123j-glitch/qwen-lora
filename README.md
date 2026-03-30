# Qwen2.5 LoRA Fine-Tuning — From Scratch

A complete, **dependency-minimal** LoRA training setup for Qwen2.5.  
No PEFT library required — LoRA is implemented directly in `lora.py`.

---

## 📁 File Structure

```
.
├── lora.py          ← LoRA implementation from scratch (LoRALinear, inject_lora)
├── dataset.py       ← Dataset loader + ChatML prompt formatter
├── train.py         ← Full training loop (optimizer, scheduler, checkpointing)
├── config.yaml      ← All hyperparameters in one place
├── dataset.jsonl    ← Example instruction fine-tuning dataset (15 examples)
└── requirements.txt ← Python dependencies
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Log in to Hugging Face
Some Qwen2.5 models require accepting a license on the Hub.
```bash
huggingface-cli login
```

### 3. Train
```bash
python train.py --config config.yaml
```

Or override specific settings from the command line:
```bash
python train.py \
    --model_name Qwen/Qwen2.5-0.5B-Instruct \
    --data_path  dataset.jsonl \
    --output_dir ./lora_output \
    --epochs 3 \
    --lr 2e-4 \
    --lora_r 8
```

### 4. Run inference with your trained adapter
```python
from train import generate, TrainConfig

cfg = TrainConfig()
response = generate(
    prompt="<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is photosynthesis?<|im_end|>\n<|im_start|>assistant\n",
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    lora_checkpoint="./lora_output/lora_final.pt",
    cfg=cfg,
)
print(response)
```

---

## 🧠 How LoRA Works (from scratch)

Instead of updating the full weight matrix **W** (which can have billions of parameters), LoRA freezes **W** and learns two small matrices:

```
W_original  ∈ R^(d × k)   — FROZEN
A           ∈ R^(r × k)   — trainable, random init
B           ∈ R^(d × r)   — trainable, zero init → ΔW=0 at start

Forward:  h = W·x  +  (B·A)·x  ×  (alpha / r)
```

Where `r` (rank) is much smaller than `d` or `k` (e.g., r=8 vs d=2048).

### Parameter savings example (Qwen2.5-0.5B):

| Setting | Trainable Params | % of Total |
|---------|-----------------|------------|
| Full fine-tune | ~500M | 100% |
| LoRA r=8  | ~2.4M | ~0.5% |
| LoRA r=16 | ~4.8M | ~1.0% |

---

## ⚙️ Key Hyperparameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `lora_r` | 8 | Rank. Higher = more capacity. Try 8, 16, 32. |
| `lora_alpha` | 16 | Scaling = alpha/r. Keep alpha = 2×r. |
| `lora_dropout` | 0.05 | Regularization on LoRA path. |
| `target_modules` | q/k/v/o/gate/up/down | Which layers to adapt. |
| `lr` | 2e-4 | Higher than full fine-tune LR is OK for LoRA. |
| `batch_size` | 2 | Increase with gradient_accumulation_steps. |
| `gradient_accumulation_steps` | 4 | Effective batch = 2×4 = 8. |

---

## 📊 Dataset Format

Add your own examples to `dataset.jsonl` in Alpaca format:
```jsonl
{"instruction": "Your task description", "input": "Optional extra context", "output": "Expected model response"}
```

- `instruction` — the task or question  
- `input` — additional context (can be empty `""`)  
- `output` — the target response the model should learn

---

## 💾 Checkpoints

Only LoRA weights are saved (A and B matrices) — these are tiny:
- `lora_output/lora_step_50.pt`  — every N steps
- `lora_output/lora_epoch1.pt`   — end of each epoch
- `lora_output/lora_final.pt`    — end of training

---

## 🖥️ VRAM Requirements

| Model | LoRA r=8 Training VRAM |
|-------|------------------------|
| Qwen2.5-0.5B | ~2 GB |
| Qwen2.5-1.5B | ~4 GB |
| Qwen2.5-3B   | ~8 GB |
| Qwen2.5-7B   | ~16 GB |
| Qwen2.5-14B  | ~30 GB |

For larger models, consider adding `load_in_4bit=True` (requires `bitsandbytes`).

---

## 📚 References

- [LoRA paper](https://arxiv.org/abs/2106.09685) — Hu et al., 2021  
- [Qwen2.5 on HuggingFace](https://huggingface.co/Qwen)  
- [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115)
