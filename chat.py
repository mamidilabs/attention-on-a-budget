"""
Interactive prompt loop: type a prompt, see the model continue it, repeat.

The model is loaded once and kept in memory, so each prompt responds instantly.

Run:
    python chat.py
    python chat.py --temperature 0.5 --max-new-tokens 300

Type a prompt and press Enter. Type 'quit' (or Ctrl-C) to exit.
You can change settings on the fly:
    :temp 1.0     set temperature
    :tokens 300   set how many characters to generate
"""

import argparse

import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer
from train import get_device


def main():
    p = argparse.ArgumentParser(description="Interactive char-level GPT prompt loop.")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    args = p.parse_args()

    device = get_device()

    # Load the trained model and tokenizer once.
    ckpt = torch.load(f"{args.out_dir}/model.pt", map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = CharTokenizer.load(f"{args.out_dir}/tokenizer.json")

    max_tokens = args.max_new_tokens
    temperature = args.temperature

    print(f"Loaded model on {device}. Type a prompt and press Enter.")
    print("Commands: 'quit' to exit | ':temp 0.8' | ':tokens 300'\n")

    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break

        if prompt.strip().lower() in {"quit", "exit"}:
            print("bye")
            break

        # Simple on-the-fly setting changes.
        if prompt.startswith(":temp "):
            temperature = float(prompt.split()[1])
            print(f"  temperature = {temperature}")
            continue
        if prompt.startswith(":tokens "):
            max_tokens = int(prompt.split()[1])
            print(f"  max_new_tokens = {max_tokens}")
            continue
        if prompt == "":
            prompt = "\n"  # empty prompt = let the model start from scratch

        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=max_tokens,
                             temperature=temperature, top_k=args.top_k)
        print(tokenizer.decode(out[0].tolist()))
        print()


if __name__ == "__main__":
    main()
