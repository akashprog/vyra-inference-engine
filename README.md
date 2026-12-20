# VYRA — Learning LLM Inference Engineering

VYRA is a from-first-principles engineering project exploring how language-model inference works and how an inference runtime can be built incrementally.

The work is organised as a 16-week learning and implementation programme. Each week combines conceptual study, small experiments, implementation work and measured results. The current repository is the **Week 1 foundations baseline**; it is not yet a production inference engine.

## Start here

**Companion article:** *Following a Prompt: What Actually Happens When You Call an LLM?*  
[Add the published article URL here](https://perspica.in/)

Week 1 follows a prompt through four foundational topics:

1. Tokenization — converting text into token IDs.
2. Multilingual tokenization — comparing how different model tokenizers segment text.
3. Embeddings and tensors — mapping token IDs to vectors and understanding tensor dimensions.
4. Autoregressive generation — selecting and appending one token at a time.

The notebooks are explanatory walkthroughs. The `src/vyra` package contains the reusable code being developed; `experiments/` is reserved for reproducible experiment implementations; `benchmarks/` is for performance measurements and reports.

## Current implementation

The current baseline includes:

- A thin wrapper around pretrained Hugging Face tokenizers.
- A Hugging Face causal-language-model loader.
- Reference Transformer components for studying embeddings, attention, MLPs and decoder blocks.
- A simple autoregressive generation loop with greedy, temperature, top-k and top-p sampling.
- Week 1 notebooks covering tokenization, multilingual tokenization, embeddings and generation.

**Important limitations:** model execution currently delegates to Hugging Face `AutoModelForCausalLM`. The reference Transformer components are separate educational implementations; they do not contain or execute the pretrained model's weights. The current generation loop recomputes the full token sequence on each step and does not use a KV cache. Continuous batching, memory management, custom GPU kernels and serving are future work.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/vyra/` | Reusable Python package and reference components |
| `notebooks/` | Interactive learning notebooks, organised by week |
| `experiments/` | Reproducible experiment code and supporting data |
| `benchmarks/` | Timing runs, results and benchmark reports |
| `docs/architecture/` | Current and target architecture documentation |
| `docs/design-decisions/` | Numbered engineering decision records |
| `docs/weekly-notes/` | Weekly engineering notes |
| `tests/` | Unit and integration tests |
| `scripts/` | Small project utilities |
| `results/` | Local generated artifacts; not committed |

## Requirements and setup

- Python 3.12 (the repository's `.python-version` pin)
- [uv](https://docs.astral.sh/uv/)
- A machine capable of running the selected Hugging Face model

Create the environment and install the project:

```bash
uv sync
```

Start Jupyter:

```bash
uv run jupyter lab
```

Open the notebooks under `notebooks/week-01-foundations/`.

The first model load downloads the selected Hugging Face checkpoint into the local Hugging Face cache. For example:

```bash
uv run python scripts/download_model.py --model gpt2
```

The notebooks may use additional model checkpoints (including Gemma and Qwen). Review each notebook's setup cell before running it. Some models may require accepting their model-card terms or authenticating with Hugging Face.

## Running tests

```bash
uv run pytest
```

## Reproducibility notes

- Tokenizer behaviour and token counts depend on the exact tokenizer/model revision.
- Short text examples are useful for illustrating segmentation, but they are not sufficient to establish general language-level efficiency.
- Randomly initialised embeddings demonstrate lookup mechanics and tensor shapes; they are not learned semantic representations.
- Generation output depends on the model, tokenizer, prompt, decoding configuration and library versions.
- Timing measurements should include warm-up and repeated runs. Compare trends on the same hardware rather than treating one machine's timings as universal.

## Roadmap

The project will progressively investigate:

- Prefill and decode as distinct inference phases.
- KV-cache correctness, memory use and reuse.
- Memory management and batching.
- Scheduling and serving.
- GPU execution and kernel-level optimisation.
- Profiling and end-to-end performance.

The roadmap describes intended work, not capabilities already present.

## Project status

This is an educational engineering project under active development. Interfaces and architecture may change as experiments produce evidence and design decisions are recorded.
