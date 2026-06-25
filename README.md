# tiny-gpt — a character-level language model from scratch

A small GPT (the same architecture behind ChatGPT, just tiny) that you train
yourself on a plain text file. It learns to predict the next character, and by
doing that over and over it learns to *generate* text from a prompt.

The whole thing is ~400 lines of commented Python. Read the files top to bottom
and you'll understand how modern language models actually work.

## How it works (the 30-second version)

1. **Tokenize** — split text into pieces. Here, one piece = one character
   (`tokenizer.py`). Each character becomes an integer id.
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

Already done in this project, but for reference:

```bash
python3 -m venv .venv
source .venv/bin/activate        # or: .venv/bin/python <script>
pip install -r requirements.txt
```

## Train

```bash
.venv/bin/python train.py
```

This trains on `data/input.txt` (Shakespeare by default) and saves the model to
`out/model.pt`. On Apple Silicon it uses the GPU (MPS) automatically; otherwise
CPU. You'll see the loss drop — lower is better:

```
step     1 | train loss 4.23 | val loss 4.23
step  2500 | train loss 1.65 | val loss 1.78
step  5000 | train loss 1.48 | val loss 1.66
```

Useful flags:

```bash
.venv/bin/python train.py --max-iters 10000     # train longer = better text
.venv/bin/python train.py --data data/mytext.txt # train on your own text
.venv/bin/python train.py --n-layer 6 --n-embd 256  # bigger model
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

## Files

| File            | What it is                                                |
|-----------------|-----------------------------------------------------------|
| `model.py`      | The GPT architecture: attention, MLP, blocks.             |
| `tokenizer.py`  | Character ↔ integer mapping.                              |
| `train.py`      | Data loading + the training loop.                         |
| `generate.py`   | Load a checkpoint and sample text.                        |
| `data/input.txt`| Training corpus (tiny Shakespeare).                       |
| `out/`          | Saved model + tokenizer (created by training).            |

## What this is *not*

This is a learning tool. It won't match ChatGPT — it's ~1M parameters vs.
hundreds of billions, trained on 1 MB vs. terabytes, and works on characters
instead of subwords. But the core machinery is genuinely the same. Once this
clicks, look at [nanoGPT](https://github.com/karpathy/nanoGPT) for the next step.

## Ideas to go further

- Train longer / make the model bigger and compare the loss.
- Try your own dataset and see what voice it picks up.
- Switch to a subword tokenizer (e.g. `tiktoken`) for more coherent output.
- Add learning-rate warmup/decay, or load pretrained GPT-2 weights.
