"""
A small GPT (Generative Pre-trained Transformer), written for learning.

This is a character-level language model: it reads text one character at a
time and learns to predict the *next* character. Stack that prediction over and
over and you get text generation.

The architecture is the same idea behind ChatGPT, just tiny. Read top to bottom
and each piece builds on the last:

    token + position embeddings  ->  [ Transformer Block ] x N  ->  next-char logits

Everything here is intentionally explicit (no clever shortcuts) so you can see
what every tensor is doing.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """All the knobs for the model in one place."""
    vocab_size: int            # number of distinct characters
    block_size: int = 128      # context length: how many chars the model can look back at
    n_layer: int = 4           # number of transformer blocks stacked
    n_head: int = 4            # number of attention heads per block
    n_embd: int = 128          # size of each token's vector (the "width" of the model)
    dropout: float = 0.1       # regularization: randomly zero some activations during training


class CausalSelfAttention(nn.Module):
    """
    Self-attention: every position looks at earlier positions and decides which
    ones matter for predicting what comes next. "Causal" means a position can
    only attend to the past (positions <= itself), never the future -- otherwise
    the model could cheat by peeking at the answer.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd

        # One linear layer produces query, key, and value for all heads at once.
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Mixes the heads' outputs back together.
        self.proj = nn.Linear(config.n_embd, config.n_embd)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape  # batch, time (sequence length), channels (n_embd)

        # Project input into queries, keys, values, then split.
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)

        # Reshape so each attention head gets its own slice: (B, n_head, T, head_size)
        head_size = C // self.n_head
        q = q.view(B, T, self.n_head, head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_size).transpose(1, 2)

        # Scaled dot-product attention with a causal mask.
        # is_causal=True applies the "no peeking at the future" mask for us.
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=True,
        )

        # Recombine heads back into (B, T, C) and project.
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    """
    A small feed-forward network applied to each position independently.
    Attention moves information *between* positions; this layer lets the model
    *think* about the information it gathered. The 4x expansion is the standard
    transformer recipe.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.fc(x)
        x = F.gelu(x)          # smooth non-linearity
        x = self.proj(x)
        return self.dropout(x)


class Block(nn.Module):
    """
    One transformer block = attention + MLP, each with a residual connection
    (the `x +` part) and a LayerNorm before it. Residuals let gradients flow
    cleanly through a deep stack; LayerNorm keeps activations well-scaled.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # communicate
        x = x + self.mlp(self.ln2(x))    # compute
        return x


class GPT(nn.Module):
    """The full model: embeddings -> stack of blocks -> a head that predicts the next char."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Each character id becomes a learned vector...
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        # ...and each position (0..block_size-1) also gets a learned vector,
        # so the model knows the *order* of characters.
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_final = nn.LayerNorm(config.n_embd)
        # Maps the final vector at each position to a score for every possible next char.
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: the input embedding and output head share weights. Saves
        # parameters and tends to improve results.
        self.head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # idx: (B, T) tensor of character ids.
        B, T = idx.shape
        assert T <= self.config.block_size, "sequence longer than the model's context window"

        pos = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)  # (B, T, n_embd)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_final(x)

        logits = self.head(x)  # (B, T, vocab_size): a next-char score for every position

        loss = None
        if targets is not None:
            # Cross-entropy compares predicted next-token distribution to the real
            # next token. Targets set to -1 are skipped (ignore_index): we use that
            # for padding and, during instruction tuning, to train only on the
            # response tokens and not the prompt.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
        """
        Autoregressive sampling: predict the next token, append it, repeat.

        - temperature < 1.0 makes output more confident/repetitive;
          > 1.0 makes it more random/creative.
        - top_k keeps only the k most likely next tokens before sampling, which
          cuts off the long tail of weird choices.
        - eos_id: if given, stop as soon as this token is generated (used after
          instruction tuning so an answer ends instead of rambling).
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Never feed more than block_size tokens; crop to the most recent context.
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # only the last position matters

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # sample, don't just argmax
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and next_id.item() == eos_id:
                break
        return idx

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
