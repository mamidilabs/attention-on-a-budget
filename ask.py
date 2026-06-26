"""
Ask the instruction-tuned model a question.

Unlike generate.py (which just continues raw text), this wraps your prompt in
the SAME template used during fine-tuning and stops at the end-of-text token, so
you get back just the answer.

Run:
    python ask.py --prompt "Explain why the sky is blue."
    python ask.py --prompt "Summarize this." --input "Long text here..."
    python ask.py            # interactive: type instructions, get answers
"""

import argparse

import torch

from model import GPT, GPTConfig
from tokenizer import load_tokenizer
from train import get_device
from instruct import build_prompt


def answer(model, tokenizer, device, instruction, input_text, max_new_tokens, temperature, top_k):
    prompt = build_prompt(instruction, input_text)
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_id=tokenizer.eos_id,        # stop when the model says "done"
    )
    # Return only the newly generated response (drop the prompt and any eos).
    gen = out[0, ids.shape[1]:].tolist()
    if tokenizer.eos_id in gen:
        gen = gen[: gen.index(tokenizer.eos_id)]
    return tokenizer.decode(gen).strip()


def main():
    p = argparse.ArgumentParser(description="Ask the instruction-tuned model.")
    p.add_argument("--out-dir", default="out_instruct")
    p.add_argument("--prompt", default=None, help="the instruction (omit for interactive mode)")
    p.add_argument("--input", default="", help="optional extra context for the instruction")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    args = p.parse_args()

    device = get_device()
    ckpt = torch.load(f"{args.out_dir}/model.pt", map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tokenizer = load_tokenizer(f"{args.out_dir}/tokenizer.json")

    if args.prompt is not None:
        print(answer(model, tokenizer, device, args.prompt, args.input,
                     args.max_new_tokens, args.temperature, args.top_k))
        return

    print("Instruction-tuned model. Type an instruction; 'quit' to exit.\n")
    while True:
        try:
            instruction = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if instruction.strip().lower() in {"quit", "exit"}:
            break
        if not instruction.strip():
            continue
        print(answer(model, tokenizer, device, instruction, "",
                     args.max_new_tokens, args.temperature, args.top_k))
        print()


if __name__ == "__main__":
    main()
