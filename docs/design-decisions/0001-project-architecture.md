# 0001. Project architecture

- Status: accepted
- Date: 2026-12-12

## Context

The study mixes reading, notebooks, small experiments, and a library that should still look like an inference codebase. Putting everything in notebooks makes measurements unreproducible. Putting everything in `src/` hides the weekly learning path.

## Decision

- Installable package `vyra` under `src/`, split by runtime concern: tokenization, models, transformer math, inference loop, then empty packages for cache, scheduler, kernels, and serving. Install and lock it with uv (`uv sync`, `uv.lock`).
- One notebook folder and one experiment folder per week. Notebooks explain. Experiments record.
- Architecture notes and mermaid sources live in `docs/architecture`. Choices that constrain the tree live in `docs/design-decisions`.
- Benchmarks keep raw numbers in `results/` and prose in `reports/`.
- Local weights and run outputs stay gitignored. `results/.gitkeep` preserves the directory.

## Consequences

New weeks add a notebook directory and an experiment directory. They do not add a new top-level package unless a runtime concern appears. Reference transformer code stays eager and readable until a week explicitly replaces a piece with a kernel or a cache.
