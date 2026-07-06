# Attention on a Budget

A GPT built from scratch on a 16 GB laptop — the same architecture behind
ChatGPT, just tiny — that you train yourself on a plain text file. It learns to predict the next token, and by
doing that over and over it learns to *generate* text from a prompt.

It supports two tokenizers, and switching between them is the single biggest
lever on output quality:

- **`char`** — one token per character. Tiny and simple, but the model invents
  non-words. Good for understanding the mechanics.
- **`bpe`** — subword tokens (GPT-2's, via `tiktoken`). The model works with
  real word-fragments, so output is fluent English words. **This is the default.**

The whole thing is ~450 lines of commented Python. Read the files top to bottom
and you'll understand how modern language models actually work.

## How it works (the 30-second version)

1. **Tokenize** — split text into pieces. With `bpe`, pieces are subwords like
   ` the` or `ing`; with `char`, one piece = one character (`tokenizer.py`).
   Each piece becomes an integer id.
2. **Embed** — turn each id into a learned vector, and add a vector for its
   *position* so the model knows the order.
3. **Transformer blocks** — each block does two things: *attention* (every
   character looks back at earlier characters and decides what's relevant) and
   a small *feed-forward network* (think about what it gathered). Stacked N
   times (`model.py`).
4. **Predict** — output a probability for every possible next character.
5. **Train** — compare the prediction to the real next character, and nudge the
   weights to be a little less wrong. Repeat thousands of times (`train.py`).
6. **Generate** — feed a prompt, sample the next character, append it, repeat
   (`generate.py`).

```
text -> [token ids] -> embeddings -> Block x N -> next-char probabilities
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # or just call: .venv/bin/python <script>
pip install -r requirements.txt
bash download_data.sh            # fetches the training corpora into data/
```

## Train

```bash
.venv/bin/python train.py
```

This trains a ~30M-parameter subword model on `data/wikitext2.txt` (clean modern
English from Wikipedia) and saves to `out/model.pt`. On Apple Silicon it uses
the GPU (MPS) automatically; otherwise CPU. You'll see the loss drop — lower is
better. A full run takes a while on a laptop; subword models on real English
need more compute than the char demo, so start small and scale up.

Useful flags:

```bash
.venv/bin/python train.py --tokenizer char --data data/input.txt  # the simple char demo
.venv/bin/python train.py --max-iters 10000           # train longer = better text
.venv/bin/python train.py --data data/mytext.txt      # train on your own text
.venv/bin/python train.py --n-layer 8 --n-embd 512    # bigger model (needs more memory)
.venv/bin/python train.py --batch-size 8              # lower if you hit out-of-memory
```

Watch `val loss`: if it stops dropping (or rises) while `train loss` keeps
falling, the model is starting to memorize — stop, or add more data.

## Generate

```bash
.venv/bin/python generate.py --prompt "ROMEO:"
.venv/bin/python generate.py --prompt "Once upon a time" --temperature 0.8 --max-new-tokens 500
```

- `--temperature` — creativity dial. `0.5` = safe and repetitive, `1.0` =
  balanced, `1.2` = wild and error-prone.
- `--top-k` — only sample from the *k* most likely next characters (filters out
  nonsense).

## Train on your own text

Drop any UTF-8 `.txt` file in `data/` (song lyrics, code, your essays, a book)
and point `--data` at it. Bigger and cleaner = better. A few hundred KB minimum;
a few MB is great.

## Train on real web text (FineWeb-Edu)

WikiText is small and full of `<unk>` placeholders. For natural, varied English,
stream a slice of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
(Common Crawl, filtered for quality) — no `<unk>`, no artifacts:

```bash
.venv/bin/python download_fineweb.py --target-mb 500   # ~500 MB into data/web.txt
.venv/bin/python train.py --data data/web.txt --max-iters 8000
```

The full dataset is 1.3 TB; this *streams* it and stops at your byte budget, so
nothing huge is downloaded or held in memory. Note: you sample a fraction of the
pool per run — progress is measured in steps and falling `val loss`, not epochs.
On an M1 Pro, ~500 MB fits in RAM with the current code; for much larger slices
you'd want a memory-mapped token cache.

## Instruction tuning (teach it to follow instructions)

A base model only *continues* text — it won't answer "Explain why the sky is
blue." Instruction tuning is a second training stage that teaches the model to
treat input as a request to fulfill. You train it on (instruction → response)
pairs in a fixed template, computing loss **only on the response** so it learns
to answer rather than echo.

```bash
.venv/bin/python download_alpaca.py            # ~52k instruction/response pairs
.venv/bin/python finetune.py --base out/model.pt   # adapt your trained base model
.venv/bin/python ask.py --prompt "Give me three tips for studying."
```

Honest expectation: on a small from-scratch base, you'll clearly see the
*behavior* flip from "continue text" to "produce an answer," but the answers'
*content* stays weak — quality is capped by the base model. The mechanism is the
real lesson here. `instruct.py` holds the template; `finetune.py` does the
masked training; `ask.py` wraps prompts in the template for inference.

## Files

| File            | What it is                                                |
|-----------------|-----------------------------------------------------------|
| `model.py`        | The GPT architecture: attention, MLP, blocks.           |
| `tokenizer.py`    | Char and subword (BPE) tokenizers.                      |
| `train.py`        | Data loading + the training loop.                       |
| `generate.py`     | Load a checkpoint and sample text.                      |
| `chat.py`         | Interactive prompt loop.                                |
| `download_data.sh`| Fetches the small corpora (Shakespeare, WikiText-2).    |
| `download_fineweb.py`| Streams a slice of FineWeb-Edu (real web text).      |
| `download_alpaca.py`| Fetches the Alpaca instruction dataset.              |
| `instruct.py`     | The instruction prompt template.                       |
| `finetune.py`     | Instruction-tune a base model (loss on response only). |
| `ask.py`          | Ask the instruction-tuned model questions.             |
| `out/`            | Saved model + tokenizer (created by training).          |

## What this is *not*

This is a learning tool. It won't match ChatGPT — it's tens of millions of
parameters vs. hundreds of billions, trained on ~10 MB vs. terabytes, with no
instruction tuning. So it *continues* text fluently but won't answer questions
or follow commands. The core machinery, though, is genuinely the same. Once this
clicks, look at [nanoGPT](https://github.com/karpathy/nanoGPT) for the next step.

## Ideas to go further

- Train longer and on more/cleaner English; watch the loss and output improve.
- Make the model bigger (`--n-layer`, `--n-embd`) if you have the memory/time.
- Try your own dataset and see what voice it picks up.
- To actually answer prompts, fine-tune a *pretrained* GPT-2 instead of training
  from scratch — that's the realistic path to instruction-following on a laptop.
