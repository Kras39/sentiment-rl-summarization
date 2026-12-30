# Rewarding Sentiment Consistency: RL for Multilingual Summarization

Official implementation of "Rewarding Sentiment Consistency: Reinforcement Learning for Multilingual Summarization" (MICAI 2025, LNAI 16222).

## Key Contributions
- Composite RL Reward Function: Explicit optimization of sentiment consistency alongside ROUGE/BERTScore
- Morphology-Aware Adaptation: Dynamic subword regularization reducing sentiment errors by 34% for Finnish and 28% for Hungarian
- Cross-Linguistic Evaluation: Systematic assessment across 5 typologically distinct languages including indigenous Latin American languages
- Practical Impact: +22% customer satisfaction in e-commerce; +18% emotional tone detection accuracy in mental health monitoring

## Quick Start

### Prerequisites
- AMD Instinct MI210 (or compatible ROCm 6.4 GPU)
- Python 3.11+
- 64+ GB VRAM recommended

### Installation
git clone https://github.com/Kras39/sentiment-rl-summarization.git
cd sentiment-rl-summarization
pip install -r requirements.txt

### Training
accelerate launch --num_processes 2 --mixed_precision bf16 scripts/train_sft.py --config configs/train_config.yaml

### Evaluation
python scripts/evaluate.py --model_path ./models/final --languages de es fi hu nah

## Citation
If you use this code, please cite the MICAI 2025 paper by Krasitskii et al.

## Acknowledgments
Supported by CONACYT grant A1-S-47854 and IPN grants 20241816, 20241819, 20240951. Computing resources provided by INAOE Supercomputing Laboratory Deep Learning Platform. Microsoft Latin America PhD Award.
