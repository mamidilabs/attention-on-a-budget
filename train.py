"""
Train the GPT on a text file.

What training actually does, in one paragraph:
We repeatedly grab a random chunk of text, show the model the chunk, and ask it
to predict the next character at every position. We measure how wrong it was
(the "loss"), then nudge every weight a tiny bit in the direction that would
have made it less wrong (backpropagation + the optimizer). Do this tens of
thousands of times and the model learns the statistics of the language.

Run:
    python train.py
    python train.py --max-iters 2000 --data data/input.txt
"""

import argparse
import os
import time

import torch

from model import GPT, GPTConfig
from tokenizer import build_tokenizer, save_tokenizer


def get_device():
    """Use the fastest available hardware automatically."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"          # Apple Silicon GPU
    return "cpu"


def get_batch(data, block_size, batch_size, device):
    """
    Pull `batch_size` random training examples.

    x is a chunk of `block_size` characters; y is the same chunk shifted one
    character to the left -- i.e. for every position in x, y holds the character
    that should come next. That shift is the entire supervision signal.
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, block_size, batch_size, device, eval_iters=50):
    """Average the loss over a few batches so the numbers are less noisy."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main():
    p = argparse.ArgumentParser(description="Train a tiny char-level GPT.")
    p.add_argument("--data", default="data/wikitext2.txt", help="path to a UTF-8 text file")
    p.add_argument("--out-dir", default="out", help="where to save checkpoints")
    p.add_argument("--tokenizer", default="bpe", choices=["char", "bpe"],
                   help="'bpe' = subword/real words (recommended); 'char' = per-character")
    p.add_argument("--max-iters", type=int, default=5000, help="number of training steps")
    p.add_argument("--batch-size", type=int, default=16, help="sequences per step")
    p.add_argument("--block-size", type=int, default=256, help="context length in tokens")
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--init-from", default=None,
                   help="path to a checkpoint to continue training from (resume). "
                        "Restores weights, and the optimizer + step count if present. "
                        "Architecture is taken from the checkpoint, not the size flags.")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # --- Data -------------------------------------------------------------
    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"Loaded {len(text):,} characters from {args.data}")

    tokenizer = build_tokenizer(args.tokenizer, text)
    print(f"Tokenizer: {args.tokenizer} | vocabulary size: {tokenizer.vocab_size:,}")

    print("Encoding corpus into tokens (one-time)...")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"Corpus is {len(data):,} tokens")
    # Hold out the last 10% as a validation set we never train on, so we can
    # tell whether the model is genuinely learning or just memorizing.
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    # --- Model ------------------------------------------------------------
    resume_ckpt = None
    if args.init_from:
        # Resuming: take the architecture from the checkpoint so the weights fit,
        # and ignore the size flags (they may not match the saved model).
        resume_ckpt = torch.load(args.init_from, map_location=device)
        config = GPTConfig(**resume_ckpt["config"])
        print(f"Resuming from {args.init_from}")
    else:
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
        )

    model = GPT(config).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
    print(f"Model has {model.num_params():,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_iter = 0
    if resume_ckpt is not None:
        # Older checkpoints saved only weights; restore optimizer + step if present.
        if "optimizer" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer"])
            start_iter = resume_ckpt.get("iter", 0)
            print(f"Restored optimizer state; continuing from step {start_iter}")
        else:
            print("Checkpoint has weights only — warm restart with a fresh optimizer")

    # --- Training loop ----------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "model.pt")
    # Save the tokenizer once up front — it never changes during training.
    save_tokenizer(tokenizer, os.path.join(args.out_dir, "tokenizer.json"))

    def save_checkpoint(step):
        # Save the optimizer state and step too, so this run can be resumed
        # exactly later with --init-from. Inference scripts just read "model".
        torch.save({
            "model": model.state_dict(),
            "config": config.__dict__,
            "optimizer": optimizer.state_dict(),
            "iter": step,
        }, ckpt_path)

    # Train at the requested block size, but never exceed the model's context
    # window (which, when resuming, comes from the checkpoint). This lets a
    # resumed run use a smaller block to fit memory without crashing.
    block_size = min(args.block_size, config.block_size)

    best_val = float("inf")
    t0 = time.time()
    # Step numbers are absolute: when resuming they continue from where we left off.
    end_iter = start_iter + args.max_iters
    for step in range(start_iter + 1, end_iter + 1):
        # Evaluate periodically so you can watch progress — and checkpoint as we
        # go, so a long run is safe to interrupt and the model is testable mid-run.
        if step % args.eval_interval == 0 or step == start_iter + 1:
            losses = estimate_loss(model, splits, block_size, args.batch_size, device)
            dt = time.time() - t0
            # Keep the best model by validation loss, not just the most recent one.
            note = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(step)
                note = "  (saved best)"
            print(f"step {step:>5} | train loss {losses['train']:.3f} | "
                  f"val loss {losses['val']:.3f} | {dt:.1f}s{note}", flush=True)

        # One optimization step:
        xb, yb = get_batch(splits["train"], block_size, args.batch_size, device)
        _, loss = model(xb, yb)            # forward pass: how wrong are we?
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                    # backward pass: compute gradients
        optimizer.step()                   # nudge the weights

    # --- Save final -------------------------------------------------------
    # Only overwrite the saved model if the final state is the best we've seen.
    final = estimate_loss(model, splits, block_size, args.batch_size, device)
    if final["val"] <= best_val:
        save_checkpoint(end_iter)
    print(f"\nBest val loss {min(best_val, final['val']):.3f}; checkpoint at {ckpt_path}")
    print(f"Now generate text with:  python generate.py --prompt \"Once upon a time\"")


if __name__ == "__main__":
    main()
