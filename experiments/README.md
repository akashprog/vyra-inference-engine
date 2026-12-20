# Experiments

This directory is for reproducible experiment code that should be runnable independently of a notebook.

Week 1 currently contains organisation folders for tokenization, multilingual tokenization and generation. The multilingual tokenizer comparison includes a CSV result artifact. The notebooks remain the primary executable walkthroughs for the Week 1 foundations work; not every experiment folder has a standalone runner yet.

When adding an experiment, include:
- a clear question or hypothesis;
- exact model and tokenizer identifiers;
- environment and hardware details where relevant;
- a command that reproduces the result;
- raw outputs kept under an ignored `outputs/` directory where appropriate;
- a short interpretation and limitations.
