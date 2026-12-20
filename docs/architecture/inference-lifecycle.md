# Inference lifecycle

A completion request is a loop around one forward pass. Prefill scores the whole prompt once. Decode then emits one token at a time and reuses the key/value cache from earlier positions.

```mermaid
flowchart LR
    Client[Client] --> Tokenize[Tokenize prompt]
    Tokenize --> Schedule[Scheduler admits the request]
    Schedule --> Prefill[Prefill: full prompt forward]
    Prefill --> Cache[Write KV cache]
    Cache --> Sample[Sample next token]
    Sample --> Decode[Decode one token]
    Decode --> Cache
    Sample --> Detok[Detokenize]
    Detok --> Client
```

Source diagram: [request-lifecycle.mmd](diagrams/request-lifecycle.mmd).

## Stages

1. **Tokenize.** The prompt becomes a sequence of integer ids. Special tokens (BOS, EOS, pad) are model-specific.
2. **Schedule.** Later weeks decide which requests share a step. Week 1 runs one sequence.
3. **Prefill.** Embeddings plus every decoder block run over the full prompt. Attention is causal. Keys and values are stored.
4. **Sample.** Logits at the last position become a distribution. Greedy, temperature, top-k, and top-p live in `vyra.inference.sampling`.
5. **Decode.** The new id is embedded alone. Attention reads the cache plus the new key/value. Repeat until EOS or `max_new_tokens`.
6. **Detokenize.** Generated ids become text. Streaming can detokenize incrementally when the tokenizer allows it.

## Where this maps in code

| Stage | Module |
| --- | --- |
| Tokenize / detokenize | `vyra.tokenization.tokenizer` |
| Weights | `vyra.models.loader` |
| Blocks | `vyra.transformer` |
| Prefill and decode loop | `vyra.inference.engine`, `vyra.inference.generation` |
| Next-token choice | `vyra.inference.sampling` |
| KV cache | `vyra.cache` (later weeks) |
| Batching | `vyra.scheduler` (later weeks) |
| Fast ops | `vyra.kernels` (later weeks) |
| HTTP or RPC | `vyra.serving` (later weeks) |
