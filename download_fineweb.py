"""
Stream a slice of FineWeb-Edu into a plain text file for training.

FineWeb-Edu is Common Crawl (the web) filtered by a quality classifier for
educational, well-written English. The full set is ~1.3 TB, so we *stream* it
(pull documents on demand) and stop once we've written the byte budget we want.
Nothing huge is ever downloaded or held in memory.

Each document is written as plain text separated by blank lines -- exactly the
format train.py expects.

Run:
    python download_fineweb.py                 # ~500 MB into data/web.txt
    python download_fineweb.py --target-mb 250 # smaller slice
"""

import argparse
import os
import time


def main():
    p = argparse.ArgumentParser(description="Stream a FineWeb-Edu slice to a text file.")
    p.add_argument("--out", default="data/web.txt", help="output text file")
    p.add_argument("--target-mb", type=int, default=500, help="how many MB of text to write")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--config", default="sample-10BT", help="a small named subset of the dataset")
    args = p.parse_args()

    # Imported here so the script gives a clear error if `datasets` isn't installed.
    from datasets import load_dataset

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    target_bytes = args.target_mb * 1024 * 1024

    print(f"Streaming {args.dataset} ({args.config}) until ~{args.target_mb} MB written...")
    ds = load_dataset(args.dataset, name=args.config, split="train", streaming=True)

    written = 0
    docs = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as f:
        for example in ds:
            text = example["text"].strip()
            if not text:
                continue
            f.write(text)
            f.write("\n\n")                       # blank line between documents
            written += len(text.encode("utf-8")) + 2
            docs += 1
            if docs % 1000 == 0:
                mb = written / 1024 / 1024
                rate = mb / max(time.time() - t0, 1e-9)
                print(f"  {docs:>7,} docs | {mb:7.1f} MB | {rate:5.1f} MB/s", flush=True)
            if written >= target_bytes:
                break

    mb = written / 1024 / 1024
    print(f"\nDone: wrote {docs:,} documents, {mb:.1f} MB to {args.out}")
    print(f'Now train on it:  .venv/bin/python train.py --data {args.out}')


if __name__ == "__main__":
    main()
