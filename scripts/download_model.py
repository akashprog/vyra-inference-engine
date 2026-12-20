"""Download a Hugging Face causal LM and tokenizer into the local cache."""

from __future__ import annotations

import argparse

from vyra.config import DEFAULT_MODEL_ID
from vyra.models.loader import load_causal_lm
from vyra.tokenization.tokenizer import Tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face model id")
    args = parser.parse_args()
    Tokenizer.from_pretrained(args.model)
    load_causal_lm(args.model)
    print(f"cached tokenizer and weights for {args.model}")


if __name__ == "__main__":
    main()
