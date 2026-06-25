#!/usr/bin/env bash
# Download the training corpora. Run once after cloning:  bash download_data.sh
set -e
mkdir -p data

# Tiny Shakespeare (~1 MB) — classic char-level demo dataset.
curl -sS -o data/input.txt \
  https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

# WikiText-2 (~11 MB) — clean modern English from Wikipedia.
curl -sS -o data/wikitext2.txt \
  https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt

echo "Downloaded:"
wc -c data/*.txt
