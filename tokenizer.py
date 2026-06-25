"""
The simplest possible tokenizer: one token per character.

Real models (GPT-2, Llama, etc.) use *subword* tokenizers that split text into
chunks like "ing" or " the". Character-level is less efficient but dead simple
and perfect for learning -- the vocabulary is just "every unique character in
the training file."

`encode` turns a string into a list of integer ids; `decode` turns ids back
into a string. The model only ever sees the integers.
"""

import json


class CharTokenizer:
    def __init__(self, chars):
        # Sorted so the mapping is deterministic across runs.
        self.chars = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}  # string  -> int
        self.itos = {i: ch for i, ch in enumerate(self.chars)}  # int     -> string

    @property
    def vocab_size(self):
        return len(self.chars)

    @classmethod
    def from_text(cls, text):
        """Build a vocabulary from a training corpus."""
        return cls(list(text))

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.chars, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            chars = json.load(f)
        return cls(chars)
