"""
Load a trained model and generate text from a prompt.

Run:
    python generate.py --prompt "ROMEO:"
    python generate.py --prompt "Once upon a time" --max-new-tokens 500 --temperature 0.8
"""

import argparse

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer
from train import get_device


def main():
    p = argparse.ArgumentParser(description="Generate text from a trained char-level GPT.")
    p.add_argument("--out-dir", default="out", help="directory with model.pt and tokenizer.json")
    p.add_argument("--prompt", default="\n", help="text to continue from")
    p.add_argument("--max-new-tokens", type=int, default=500, help="how many characters to generate")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="<1 = safer/more repetitive, >1 = wilder")
    p.add_argument("--top-k", type=int, default=50, help="only sample from the k most likely chars")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = get_device()

    # Rebuild the exact model that was saved.
    ckpt = torch.load(f"{args.out_dir}/model.pt", map_location=device)
    config = GPTConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = CharTokenizer.load(f"{args.out_dir}/tokenizer.json")

    # Encode the prompt into the model's "language" (integers).
    start_ids = tokenizer.encode(args.prompt)
    idx = torch.tensor([start_ids], dtype=torch.long, device=device)

    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
