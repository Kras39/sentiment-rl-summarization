#!/usr/bin/env python
"""
Supervised Fine-Tuning entry point for sentiment-preserving summarization.
Phase 1 of the two-phase training protocol (Section 3.4).
"""
import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.sentiment_rl.core.trainer import SFTTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Train mT5 model with supervised fine-tuning"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file"
    )
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Config file not found: {args.config}")
    
    trainer = SFTTrainer(config_path=args.config)
    trainer.train()


if __name__ == "__main__":
    main()
