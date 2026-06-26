"""
Tokenizers: turn text into a list of integer ids the model can read.

Two options here, and the difference is the single biggest lever on output
quality:

  CharTokenizer  - one token per character. Dead simple, tiny vocabulary (~65),
                   but the model must learn English spelling from scratch and
                   will happily invent non-words like "brange".

  BPETokenizer   - subword tokens (GPT-2's BPE via `tiktoken`). The vocabulary
                   is ~50k real word-fragments like " the", "ing", " understand".
                   The model picks from real pieces, so it almost never spells
                   words wrong. This is what real LLMs use.

Both expose the same interface: vocab_size, encode(str)->[int], decode([int])->str.
Use `build_tokenizer(name, text)` to make one and `load_tokenizer(path)` to
reload a saved one.
"""

import json


class CharTokenizer:
    """One token per character. Vocabulary = the unique chars in the corpus."""

    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    @classmethod
    def from_text(cls, text):
        return cls(list(text))

    def encode(self, s):
        # Skip characters never seen in training (keeps it robust to odd input).
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def meta(self):
        return {"type": "char", "chars": self.chars}


class BPETokenizer:
    """
    Subword tokenizer using GPT-2's byte-pair encoding (via `tiktoken`).

    The vocabulary is fixed (~50,257 entries) and pretrained — we don't learn it
    from your corpus, we reuse GPT-2's. That's fine: it already covers English
    word-fragments well, so the model only has to learn how to *combine* them.
    """

    def __init__(self, encoding_name="gpt2"):
        import tiktoken
        self.encoding_name = encoding_name
        self.enc = tiktoken.get_encoding(encoding_name)

    @property
    def vocab_size(self):
        return self.enc.n_vocab

    @property
    def eos_id(self):
        # GPT-2's "<|endoftext|>" (id 50256). We append it after each response so
        # the model learns where an answer ends, and stop generating when it appears.
        return self.enc.eot_token

    @classmethod
    def from_text(cls, text):
        return cls()  # vocabulary is pretrained, so the corpus is irrelevant here

    def encode(self, s):
        return self.enc.encode(s)

    def decode(self, ids):
        return self.enc.decode([int(i) for i in ids])

    def meta(self):
        return {"type": "bpe", "encoding": self.encoding_name}


def build_tokenizer(name, text):
    """Make a fresh tokenizer. `name` is 'char' or 'bpe'."""
    if name == "char":
        return CharTokenizer.from_text(text)
    if name == "bpe":
        return BPETokenizer.from_text(text)
    raise ValueError(f"unknown tokenizer: {name!r} (use 'char' or 'bpe')")


def save_tokenizer(tok, path):
    with open(path, "w") as f:
        json.dump(tok.meta(), f)


def load_tokenizer(path):
    """Rebuild whichever tokenizer was used at training time."""
    with open(path) as f:
        meta = json.load(f)
    if meta["type"] == "char":
        return CharTokenizer(meta["chars"])
    if meta["type"] == "bpe":
        return BPETokenizer(meta["encoding"])
    raise ValueError(f"unknown tokenizer meta: {meta}")
