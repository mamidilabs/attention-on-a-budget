"""
Instruction-tune a pretrained base model on Alpaca.

This is "stage 2": we take a base model that only knows how to *continue* text
and teach it to *follow instructions*. We do that by continuing training -- but
now on (instruction -> response) examples in a fixed template, and crucially we
only compute loss on the RESPONSE tokens. The model learns: "given a prompt in
this shape, produce an answer."

It loads weights from a base checkpoint (e.g. out/model.pt) and uses a smaller
learning rate than pretraining -- we're nudging an existing model, not starting
from random.

Run (after the base model has finished training):
    python download_alpaca.py
    python finetune.py --base out/model.pt
    python ask.py --prompt "Explain why the sky is blue."
"""

import argparse
import json
import os
import time

import torch

from model import GPT, GPTConfig
from tokenizer import load_tokenizer
from train import get_device
from instruct import build_example


def load_examples(path, tokenizer, max_len):
    """
    Turn each JSONL row into a tokenized example with a known prompt/response
    boundary. We tokenize once up front; batching happens later.

    `max_len` caps each example's token length. Most instruction/response pairs
    are short, and capping bounds memory: the loss is computed over the whole
    50k-word vocabulary at every position, so cost scales with sequence length.
    """
    eos = tokenizer.eos_id
    examples = []
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            prompt, response = build_example(row["instruction"], row["output"], row.get("input", ""))
            prompt_ids = tokenizer.encode(prompt)
            response_ids = tokenizer.encode(response) + [eos]   # mark where the answer ends
            full = prompt_ids + response_ids
            # Need room for at least one response token after the prompt.
            if len(prompt_ids) >= max_len or len(full) < 2:
                skipped += 1
                continue
            full = full[: max_len + 1]                          # cap to one training window
            examples.append((full, len(prompt_ids)))
    print(f"Loaded {len(examples):,} examples ({skipped:,} skipped: prompt longer than max_len)")
    return examples


def make_batch(examples, indices, pad_id, device):
    """
    Build one padded batch. x = inputs, y = targets shifted by one, with the
    prompt tokens AND padding set to -1 so loss is computed on response only.
    """
    rows_x, rows_y = [], []
    maxlen = max(len(examples[i][0]) for i in indices) - 1  # x/y length
    for i in indices:
        full, plen = examples[i]
        x = full[:-1]
        y = full[1:]
        # Mask: a target position is kept only if it predicts a RESPONSE token,
        # i.e. its index in `full` (which is j+1) is at or past the prompt length.
        y = [tok if (j + 1) >= plen else -1 for j, tok in enumerate(y)]
        # Right-pad to the batch's longest sequence.
        pad = maxlen - len(x)
        rows_x.append(x + [pad_id] * pad)
        rows_y.append(y + [-1] * pad)              # -1 padding is ignored by the loss
    xb = torch.tensor(rows_x, dtype=torch.long, device=device)
    yb = torch.tensor(rows_y, dtype=torch.long, device=device)
    return xb, yb


@torch.no_grad()
def estimate_loss(model, examples, pad_id, device, batch_size, eval_iters=20):
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        idx = torch.randint(len(examples), (batch_size,)).tolist()
        xb, yb = make_batch(examples, idx, pad_id, device)
        _, loss = model(xb, yb)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def main():
    p = argparse.ArgumentParser(description="Instruction-tune a base model on Alpaca.")
    p.add_argument("--base", default="out/model.pt", help="base checkpoint to start from")
    p.add_argument("--base-dir", default="out", help="dir holding the base tokenizer.json")
    p.add_argument("--data", default="data/alpaca.jsonl")
    p.add_argument("--out-dir", default="out_instruct")
    p.add_argument("--max-iters", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=128,
                   help="cap example length in tokens; lower this if you hit out-of-memory")
    p.add_argument("--lr", type=float, default=1e-4, help="lower than pretraining: we're nudging")
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # --- Load the base model we're going to adapt -------------------------
    ckpt = torch.load(args.base, map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded base model: {model.num_params():,} params, block_size {config.block_size}")

    tokenizer = load_tokenizer(os.path.join(args.base_dir, "tokenizer.json"))
    if not hasattr(tokenizer, "eos_id"):
        raise SystemExit("Instruction tuning needs the BPE tokenizer (it has an end-of-text token).")
    pad_id = tokenizer.eos_id

    # --- Build instruction examples ---------------------------------------
    # Never exceed the model's context window, but cap shorter to save memory.
    max_len = min(args.max_len, config.block_size)
    print(f"Capping examples to {max_len} tokens")
    examples = load_examples(args.data, tokenizer, max_len)
    n = int(0.98 * len(examples))
    train_ex, val_ex = examples[:n], examples[n:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # --- Fine-tuning loop -------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    # Reuse the base tokenizer for inference later.
    from tokenizer import save_tokenizer
    save_tokenizer(tokenizer, os.path.join(args.out_dir, "tokenizer.json"))
    ckpt_path = os.path.join(args.out_dir, "model.pt")

    best_val = float("inf")
    t0 = time.time()
    for it in range(1, args.max_iters + 1):
        if it % args.eval_interval == 0 or it == 1:
            val = estimate_loss(model, val_ex, pad_id, device, args.batch_size)
            dt = time.time() - t0
            note = ""
            if val < best_val:
                best_val = val
                torch.save({"model": model.state_dict(), "config": config.__dict__}, ckpt_path)
                note = "  (saved best)"
            print(f"step {it:>5} | val loss {val:.3f} | {dt:.1f}s{note}", flush=True)

        idx = torch.randint(len(train_ex), (args.batch_size,)).tolist()
        xb, yb = make_batch(train_ex, idx, pad_id, device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print(f"\nBest val loss {best_val:.3f}; instruction-tuned model at {ckpt_path}")
    print('Try it:  python ask.py --prompt "Give me three tips for studying."')


if __name__ == "__main__":
    main()
