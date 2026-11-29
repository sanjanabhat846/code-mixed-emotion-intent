#!/usr/bin/env python3
"""
scripts/train_multitask.py
━━━━━━━━━━━━━━━━━━━━━━━━━━
Single-command training entry-point for Phase 5 Multi-Task Model.

Usage
─────
    # Default MuRIL training with cross-lingual curriculum:
    python scripts/train_multitask.py

    # Quick test/smoke run (2 epochs, 1 seed, max 100 samples):
    python scripts/train_multitask.py --encoder muril --seeds 42 --epochs 2 --max-train 100 --device cpu

    # Train on Apple Silicon GPU (MPS) or NVIDIA CUDA:
    python scripts/train_multitask.py --encoder muril --device mps
    python scripts/train_multitask.py --encoder indicbert_v2 --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from baselines.common.data_loader import BaselineDataLoader, _load_config as load_baseline_config
from baselines.common.result_store import ResultStore
from multitask.data.collator import MultiTaskDataCollator
from multitask.data.dataset import MultiTaskDataset, build_scaffold_dataset
from multitask.model.loss import WeightedMultiTaskLoss
from multitask.model.multitask_model import MultiTaskModel
from multitask.training.curriculum import CrossLingualCurriculum
from multitask.training.trainer import MultiTaskTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_multitask")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase 5 Core Multi-Task Model.")
    parser.add_argument(
        "--encoder",
        type=str,
        default="muril",
        choices=["muril", "indicbert_v2", "xlm-roberta-base"],
        help="Shared encoder to use (default: muril).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 456],
        help="Random seeds for training (default: 42 123 456).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Epochs per stage/run (overrides config if specified).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides config if specified).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config if specified).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use ('cpu', 'cuda', 'mps', or 'auto').",
    )
    parser.add_argument(
        "--loss-strategy",
        type=str,
        default="uncertainty",
        choices=["uncertainty", "fixed", "gradnorm"],
        help="Loss weighting strategy (default: uncertainty).",
    )
    parser.add_argument(
        "--no-curriculum",
        action="store_true",
        help="Disable 2-stage curriculum and train jointly directly.",
    )
    parser.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="Cap training set size (for quick smoke testing).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="multitask/checkpoints",
        help="Root output directory for checkpoints.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/multitask_config.yaml",
        help="Path to multitask config file.",
    )
    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    args = parse_args()
    device = get_device(args.device)
    logger.info("Using device: %s", device)

    with open(_ROOT / args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    epochs = args.epochs or config.get("training", {}).get("epochs", 8)
    batch_size = args.batch_size or config.get("training", {}).get("batch_size", 16)
    learning_rate = args.lr or float(config.get("training", {}).get("learning_rate", 3e-5))

    curriculum = CrossLingualCurriculum.from_config(config)
    if args.no_curriculum:
        curriculum.enabled = False

    result_store = ResultStore(results_dir=_ROOT / "reports" / "multitask")

    # Train across seeds
    all_seed_results: list[dict] = []

    for seed in args.seeds:
        logger.info("══════════════════════════════════════════════════════")
        logger.info("Starting training for encoder=%s, seed=%d", args.encoder, seed)
        logger.info("══════════════════════════════════════════════════════")

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Build fresh model
        model = MultiTaskModel.from_config(encoder_name=args.encoder)
        tokenizer = model.tokenizer

        loss_fn = WeightedMultiTaskLoss(
            strategy=args.loss_strategy,
            fixed_weights=config.get("loss_weighting", {}).get("fixed_weights"),
            focal_gamma=config.get("tasks", {}).get("emotion", {}).get("focal_gamma", 2.0),
        )

        collator = MultiTaskDataCollator(tokenizer=tokenizer)

        # Prepare datasets
        # Try loading processed data first; if empty, use scaffold data
        processed_dir = _ROOT / "data" / "processed"

        def _load_pair_splits(pair: str):
            pre_train = processed_dir / f"{pair}_train.jsonl"
            pre_val = processed_dir / f"{pair}_val.jsonl"
            pre_test = processed_dir / f"{pair}_test.jsonl"
            if pre_train.exists() and pre_val.exists():
                tr = MultiTaskDataset.from_jsonl(pre_train, tokenizer, pair)
                vl = MultiTaskDataset.from_jsonl(pre_val, tokenizer, pair)
                te = MultiTaskDataset.from_jsonl(pre_test, tokenizer, pair) if pre_test.exists() else vl
                return tr, vl, te, True

            candidates = sorted(
                list(processed_dir.glob(f"{pair}/*preprocessed*.jsonl"))
                + list(processed_dir.glob(f"*{pair}*preprocessed*.jsonl"))
            )
            if not candidates:
                return None, None, None, False

            records = []
            for p in candidates:
                with p.open("r", encoding="utf-8") as pf:
                    for line in pf:
                        if line.strip():
                            records.append(json.loads(line))
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(records))
            n_tr = int(0.70 * len(records))
            n_vl = int(0.15 * len(records))
            tr_recs = [records[i] for i in perm[:n_tr]]
            vl_recs = [records[i] for i in perm[n_tr:n_tr + n_vl]]
            te_recs = [records[i] for i in perm[n_tr + n_vl:]]
            if args.max_train:
                tr_recs = tr_recs[:args.max_train]
            return (
                MultiTaskDataset.from_records(tr_recs, tokenizer, pair),
                MultiTaskDataset.from_records(vl_recs, tokenizer, pair),
                MultiTaskDataset.from_records(te_recs, tokenizer, pair),
                True,
            )

        hi_train_ds, hi_val_ds, hi_test_ds, has_hi = _load_pair_splits("hindi_english")
        kn_train_ds, kn_val_ds, kn_test_ds, has_kn = _load_pair_splits("kannada_english")
        has_real_data = has_hi and has_kn

        if not has_real_data:
            logger.info("No complete processed data in data/processed; generating synthetic scaffold datasets...")
            n_samples = args.max_train or 300
            hi_train_ds = build_scaffold_dataset(tokenizer, "hindi_english", n_samples=n_samples, seed=seed)
            hi_val_ds = build_scaffold_dataset(tokenizer, "hindi_english", n_samples=max(50, n_samples // 5), seed=seed + 1)
            hi_test_ds = build_scaffold_dataset(tokenizer, "hindi_english", n_samples=max(50, n_samples // 5), seed=seed + 2)
            kn_train_ds = build_scaffold_dataset(tokenizer, "kannada_english", n_samples=n_samples, seed=seed)
            kn_val_ds = build_scaffold_dataset(tokenizer, "kannada_english", n_samples=max(50, n_samples // 5), seed=seed + 1)
            kn_test_ds = build_scaffold_dataset(tokenizer, "kannada_english", n_samples=max(50, n_samples // 5), seed=seed + 2)
        else:
            logger.info("Loaded real preprocessed datasets from %s", processed_dir)

        val_joint_ds = torch.utils.data.ConcatDataset([hi_val_ds, kn_val_ds])
        val_loader = DataLoader(val_joint_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

        trainer = MultiTaskTrainer(
            model=model,
            loss_fn=loss_fn,
            config=config,
            device=device,
            output_dir=_ROOT / args.output_dir / f"{args.encoder}_seed{seed}",
            run_name=f"{args.encoder}_seed{seed}",
        )

        if curriculum.enabled:
            logger.info("Running 2-Stage Cross-Lingual Curriculum...")
            # Stage 1: Hindi-English pretraining
            s1_epochs = epochs // 2 or 1
            hi_train_loader = DataLoader(hi_train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
            logger.info("--- Stage 1: Hindi-English pre-training (%d epochs) ---", s1_epochs)
            trainer.train(hi_train_loader, val_loader, epochs=s1_epochs, lr=learning_rate, save_best=False)

            # Stage 2: Joint fine-tuning
            s2_epochs = epochs - s1_epochs
            joint_train_ds = torch.utils.data.ConcatDataset([hi_train_ds, kn_train_ds])
            joint_train_loader = DataLoader(joint_train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
            logger.info("--- Stage 2: Joint fine-tuning (%d epochs) ---", s2_epochs)
            summary = trainer.train(joint_train_loader, val_loader, epochs=s2_epochs, lr=learning_rate * 0.5, save_best=True)
        else:
            joint_train_ds = torch.utils.data.ConcatDataset([hi_train_ds, kn_train_ds])
            joint_train_loader = DataLoader(joint_train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
            summary = trainer.train(joint_train_loader, val_loader, epochs=epochs, lr=learning_rate, save_best=True)

        # Final evaluation on separate test sets
        hi_test_loader = DataLoader(hi_test_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
        kn_test_loader = DataLoader(kn_test_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

        hi_eval = trainer.evaluate(hi_test_loader)
        kn_eval = trainer.evaluate(kn_test_loader)

        seed_res = {
            "seed": seed,
            "encoder": args.encoder,
            "hindi_english": hi_eval,
            "kannada_english": kn_eval,
            "summary": summary,
        }
        all_seed_results.append(seed_res)

    # Save results to report
    out_json = _ROOT / "reports" / "multitask" / f"{args.encoder}_all_seeds.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(all_seed_results, f, indent=2, default=str)

    # Save to canonical Phase 4 compatible ResultStore files
    for pair in ["hindi_english", "kannada_english"]:
        for task in ["emotion", "intent"]:
            macro_f1s = [res[pair][task]["macro_f1"] for res in all_seed_results]
            weighted_f1s = [res[pair][task]["weighted_f1"] for res in all_seed_results]
            accuracies = [res[pair][task]["accuracy"] for res in all_seed_results]

            agg = {
                "model": f"multitask_{args.encoder}",
                "task": task,
                "language_pair": pair,
                "n_seeds": len(args.seeds),
                "mean_macro_f1": float(np.mean(macro_f1s)),
                "std_macro_f1": float(np.std(macro_f1s)),
                "mean_weighted_f1": float(np.mean(weighted_f1s)),
                "std_weighted_f1": float(np.std(weighted_f1s)),
                "mean_accuracy": float(np.mean(accuracies)),
                "std_accuracy": float(np.std(accuracies)),
                "data_source": "real" if has_real_data else "synthetic_scaffold",
            }
            result_store.save(agg)

    logger.info("Training complete! Results saved to %s", out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
