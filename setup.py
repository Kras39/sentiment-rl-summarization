from setuptools import setup, find_packages

setup(
    name="sentiment-rl-summarization",
    version="1.0.0",
    description="RL framework for sentiment-preserving multilingual summarization",
    author="Mikhail Krasitskii",
    author_email="mkrasitskii2023@cic.ipn.mx",
    url="https://github.com/Kras39/sentiment-rl-summarization",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=[
        "torch>=2.6.0",
        "transformers>=4.45.0",
        "datasets>=3.0.0",
        "accelerate>=1.1.0",
        "trl>=0.12.0",
        "peft>=0.13.0",
        "sentencepiece>=0.2.0",
        "rouge-score>=0.1.2",
        "bert-score>=0.3.13",
        "evaluate>=0.4.0",
        "scikit-learn>=1.5.0",
        "langdetect>=1.0.9",
        "numpy>=1.26.0",
        "pandas>=2.2.0",
        "pyyaml>=6.0.0",
    ],
    entry_points={
        "console_scripts": [
            "train-sft=scripts.train_sft:main",
            "train-ppo=scripts.train_ppo:main",
            "evaluate=scripts.evaluate:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
