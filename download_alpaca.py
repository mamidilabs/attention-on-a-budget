"""
Download the Alpaca instruction-tuning dataset to a local JSONL file.

Alpaca is ~52,000 examples of (instruction, optional input, response). It's the
classic small dataset for teaching a base model to *follow instructions* instead
of just continuing text. Each line of the output file is one example:

    {"instruction": "...", "input": "...", "output": "..."}

Run:
    python download_alpaca.py            # -> data/alpaca.jsonl
"""

import argparse
import json
import os


def main():
    p = argparse.ArgumentParser(description="Download Alpaca to JSONL.")
    p.add_argument("--out", default="data/alpaca.jsonl")
    p.add_argument("--dataset", default="tatsu-lab/alpaca")
    args = p.parse_args()

    from datasets import load_dataset

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"Downloading {args.dataset} ...")
    ds = load_dataset(args.dataset, split="train")

    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in ds:
            row = {
                "instruction": ex.get("instruction", "").strip(),
                "input": ex.get("input", "").strip(),
                "output": ex.get("output", "").strip(),
            }
            if not row["instruction"] or not row["output"]:
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1

    print(f"Wrote {n:,} examples to {args.out}")


if __name__ == "__main__":
    main()
