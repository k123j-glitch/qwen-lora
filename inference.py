"""
inference.py — Run inference with a LoRA fine-tuned Qwen2.5 model.

Modes:
  1. Single prompt   : python inference.py --prompt "Your question here"
  2. Interactive CLI : python inference.py --interactive
  3. From JSONL file : python inference.py --input_file questions.jsonl --output_file answers.jsonl

Usage examples:
  python inference.py --prompt "What are the three primary colors?"
  python inference.py --interactive
  python inference.py --input_file questions.jsonl --output_file answers.jsonl
  python inference.py --prompt "Explain gravity" --checkpoint lora_output/lora_epoch2.pt
  python inference.py --prompt "Explain gravity" --no_lora   # base model only
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from lora import inject_lora, load_lora_weights


# ─────────────────────────────────────────────────────────────────────────────
# Prompt formatter  (matches the ChatML format used during training)
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = "You are a helpful assistant."

def build_prompt(instruction: str, input_text: str = "") -> str:
    """Build a ChatML prompt identical to the one used in training."""
    user_content = instruction
    if input_text.strip():
        user_content = f"{instruction}\n\n{input_text}"

    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────────────────────

def load_model(
    model_name:  str,
    checkpoint:  str | None,
    torch_dtype: str = "bfloat16",
    lora_r:      int = 8,
    lora_alpha:  int = 16,
    target_modules: list | None = None,
):
    """Load base model, optionally inject LoRA and load adapter weights."""

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[inference] Device      : {device}")
    print(f"[inference] Model       : {model_name}")

    dtype_map   = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map.get(torch_dtype, torch.bfloat16)

    # ── Tokenizer ────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Base model ───────────────────────────────────────────────
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype       = torch_dtype,
        device_map        = None,
        trust_remote_code = True,
    ).to(device)

    # ── LoRA adapter ─────────────────────────────────────────────
    if checkpoint:
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                              "gate_proj", "up_proj", "down_proj"]

        print(f"[inference] Injecting LoRA (r={lora_r}, alpha={lora_alpha}) …")
        model = inject_lora(
            model,
            r              = lora_r,
            lora_alpha     = lora_alpha,
            target_modules = target_modules,
        )
        print(f"[inference] Loading weights : {checkpoint}")
        load_lora_weights(model, checkpoint)
    else:
        print("[inference] No checkpoint — running base model (no LoRA)")

    model.eval()
    return model, tokenizer, device


# ─────────────────────────────────────────────────────────────────────────────
# Generation
# ─────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def generate(
    model,
    tokenizer,
    device:         str,
    instruction:    str,
    input_text:     str  = "",
    max_new_tokens: int  = 512,
    temperature:    float = 0.7,
    top_p:          float = 0.9,
    do_sample:      bool  = True,
) -> str:
    """Generate a response for a single instruction."""

    prompt = build_prompt(instruction, input_text)

    enc = tokenizer(
        prompt,
        return_tensors = "pt",
        truncation     = True,
        max_length     = 1024,
        padding        = False,
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    out_ids = model.generate(
        input_ids      = enc["input_ids"],
        attention_mask = enc["attention_mask"],
        max_new_tokens = max_new_tokens,
        do_sample      = do_sample,
        temperature    = temperature if do_sample else 1.0,
        top_p          = top_p if do_sample else 1.0,
        pad_token_id   = tokenizer.eos_token_id,
        eos_token_id   = tokenizer.eos_token_id,
    )

    # Decode only the newly generated tokens
    new_tokens = out_ids[0][enc["input_ids"].shape[1]:]
    response   = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return response


# ─────────────────────────────────────────────────────────────────────────────
# Modes
# ─────────────────────────────────────────────────────────────────────────────

def run_single(args, model, tokenizer, device):
    """Single prompt → print response."""
    print("\n" + "=" * 60)
    print(f"INSTRUCTION:\n{args.prompt}")
    if args.input_text:
        print(f"\nINPUT:\n{args.input_text}")
    print("=" * 60)

    response = generate(
        model, tokenizer, device,
        instruction    = args.prompt,
        input_text     = args.input_text or "",
        max_new_tokens = args.max_new_tokens,
        temperature    = args.temperature,
        top_p          = args.top_p,
        do_sample      = not args.greedy,
    )

    print(f"\nRESPONSE:\n{response}")
    print("=" * 60)


def run_interactive(args, model, tokenizer, device):
    """Interactive REPL — type instructions, get responses."""
    print("\n" + "=" * 60)
    print("  Interactive inference — type your instruction and press Enter")
    print("  Commands: 'quit' or 'exit' to stop, 'clear' to reset context")
    print("=" * 60 + "\n")

    while True:
        try:
            instruction = input("YOU  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Exiting]")
            break

        if not instruction:
            continue
        if instruction.lower() in ("quit", "exit"):
            print("[Exiting]")
            break

        response = generate(
            model, tokenizer, device,
            instruction    = instruction,
            max_new_tokens = args.max_new_tokens,
            temperature    = args.temperature,
            top_p          = args.top_p,
            do_sample      = not args.greedy,
        )
        print(f"MODEL> {response}\n")


def run_batch(args, model, tokenizer, device):
    """Process a JSONL file of instructions and write responses to output JSONL."""
    input_path  = Path(args.input_file)
    output_path = Path(args.output_file)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    examples = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    print(f"[inference] Processing {len(examples)} examples from {input_path} …")

    results = []
    for i, ex in enumerate(examples, start=1):
        instruction = ex.get("instruction", ex.get("prompt", ""))
        input_text  = ex.get("input", "")

        response = generate(
            model, tokenizer, device,
            instruction    = instruction,
            input_text     = input_text,
            max_new_tokens = args.max_new_tokens,
            temperature    = args.temperature,
            top_p          = args.top_p,
            do_sample      = not args.greedy,
        )

        result = {**ex, "prediction": response}
        results.append(result)
        print(f"  [{i}/{len(examples)}] {instruction[:60]}…")
        print(f"           → {response[:80]}…\n")

    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[inference] Saved {len(results)} results → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Qwen2.5 LoRA inference")

    # Model
    p.add_argument("--model_name",  type=str, default="Qwen/Qwen2.5-1.5B-Instruct",
                   help="HuggingFace model ID")
    p.add_argument("--checkpoint",  type=str, default="lora_output/lora_final.pt",
                   help="Path to LoRA checkpoint (.pt). Use --no_lora to skip.")
    p.add_argument("--no_lora",     action="store_true",
                   help="Run base model without any LoRA adapter")
    p.add_argument("--torch_dtype", type=str, default="bfloat16",
                   choices=["float32", "float16", "bfloat16"])
    p.add_argument("--lora_r",      type=int, default=8)
    p.add_argument("--lora_alpha",  type=int, default=16)

    # Mode — pick one
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prompt",       type=str, help="Single instruction prompt")
    mode.add_argument("--interactive",  action="store_true", help="Interactive REPL mode")
    mode.add_argument("--input_file",   type=str, help="Batch JSONL input file")

    # Single / batch options
    p.add_argument("--input_text",     type=str, default="",
                   help="Optional extra context for --prompt mode")
    p.add_argument("--output_file",    type=str, default="predictions.jsonl",
                   help="Output JSONL path for --input_file mode")

    # Generation
    p.add_argument("--max_new_tokens", type=int,   default=512)
    p.add_argument("--temperature",    type=float, default=0.7)
    p.add_argument("--top_p",          type=float, default=0.9)
    p.add_argument("--greedy",         action="store_true",
                   help="Use greedy decoding instead of sampling")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()

    # Resolve checkpoint
    checkpoint = None if args.no_lora else args.checkpoint

    # Load model once
    model, tokenizer, device = load_model(
        model_name  = args.model_name,
        checkpoint  = checkpoint,
        torch_dtype = args.torch_dtype,
        lora_r      = args.lora_r,
        lora_alpha  = args.lora_alpha,
    )

    # Dispatch to mode
    if args.interactive:
        run_interactive(args, model, tokenizer, device)
    elif args.input_file:
        run_batch(args, model, tokenizer, device)
    elif args.prompt:
        run_single(args, model, tokenizer, device)
    else:
        # Default: drop into interactive mode
        print("[inference] No mode specified — starting interactive mode.")
        print("[inference] Tip: use --prompt, --interactive, or --input_file\n")
        run_interactive(args, model, tokenizer, device)