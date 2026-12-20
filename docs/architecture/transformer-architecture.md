# Transformer architecture

This project studies a decoder-only transformer: the architecture behind GPT-style models. Each block is pre-norm residual attention followed by a pre-norm residual MLP. The stack maps token ids to vocabulary logits.

```mermaid
flowchart TB
    Tokens[Token ids] --> Emb[Token embedding]
    Pos[Position ids] --> PosEmb[Position embedding]
    Emb --> Add[Sum]
    PosEmb --> Add
    Add --> Blocks[Decoder blocks]
    Blocks --> FinalNorm[Final norm]
    FinalNorm --> LMHead[LM head]
    LMHead --> Logits[Vocab logits]
```

Source diagram: [transformer.mmd](diagrams/transformer.mmd).

## Pieces

**Embeddings** (`vyra.transformer.embeddings`). A table of shape `(vocab, d_model)` looks up each token. Learned or rotary position information is added so the same token at two indices is not identical. Week 1 uses learned absolute positions.

**Attention** (`vyra.transformer.attention`). Queries, keys, and values are linear maps of the hidden state. Scores are `Q K^T / sqrt(d_head)`, masked so position `t` cannot see `> t`, then softmax-weighted values. Multiple heads run in parallel and concatenate.

**MLP** (`vyra.transformer.mlp`). A two-layer feed-forward network with GELU, expanding to `4 * d_model` and projecting back. Later checkpoints use SwiGLU. The interface stays `hidden -> hidden`.

**Block** (`vyra.transformer.block`). `x + Attn(Norm(x))`, then `x + MLP(Norm(x))`. Residuals let gradients cross many layers. The reference block is correct and unfused. Kernel work belongs in `vyra.kernels`.

**LM head.** A linear map from `d_model` to `vocab`, often tied to the token embedding. Sampling reads only the last position during decode.

## What is intentionally missing

KV cache, grouped-query attention, RoPE, and paged memory are documented here and implemented in later weeks. The reference modules in `src/vyra/transformer` recompute attention over the full sequence so the math stays visible.
