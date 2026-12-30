#!/usr/bin/env python
"""
Evaluation script for sentiment-preserving summarization models.
Implements Section 4.2 evaluation framework.
"""
import argparse
import sys
import os
import json

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.sentiment_rl.core.evaluator import ModelEvaluator


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate sentiment-preserving summarization model"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["de", "es", "fi", "hu", "nah"],
        help="List of ISO language codes to evaluate"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=100,
        help="Maximum number of samples per language"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/evaluation_results.json",
        help="Path to save evaluation results"
    )
    args = parser.parse_args()
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    evaluator = ModelEvaluator(model_path=args.model_path)
    results = evaluator.evaluate(
        languages=args.languages,
        max_samples=args.max_samples
    )
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
