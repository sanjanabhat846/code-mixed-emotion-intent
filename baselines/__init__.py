"""
baselines
─────────
Phase 4 baseline model package for Indian Code-Mixed Emotion & Intent Detection.

Subpackages
-----------
common      – shared data loading, evaluation, and result storage utilities
classical   – TF-IDF character n-gram + Logistic Regression / LinearSVC
neural      – fastText embeddings + BiLSTM classifier (PyTorch)
transformer – XLM-RoBERTa-base and mBERT fine-tuning (HuggingFace Transformers)
llm         – zero-shot and few-shot LLM baseline with cost tracking
"""

__version__ = "1.0.0"
