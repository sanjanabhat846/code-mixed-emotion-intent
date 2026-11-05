"""Phase 3 Preprocessing Quality Validation and Benchmark Evaluation Module.

Computes comprehensive diagnostic metrics, token distributions, script proportions,
confidence statistics, offset validity, and ground-truth benchmark comparison (for Hindi-English).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class PreprocessingDatasetQuality:
    """Comprehensive quality metrics for a preprocessed code-mixed dataset."""

    language_pair: str
    total_records: int
    successful_records: int
    failed_records: int
    empty_records: int
    total_tokens: int
    avg_tokens_per_record: float
    max_tokens_per_record: int
    min_tokens_per_record: int
    script_distribution: Dict[str, int]
    script_percentages: Dict[str, float]
    language_prediction_distribution: Dict[str, int]
    language_prediction_percentages: Dict[str, float]
    low_confidence_tokens_count: int
    low_confidence_percentage: float
    ambiguous_tokens_count: int
    ambiguous_percentage: float
    review_recommended_records: int
    review_recommended_percentage: float
    emoji_tokens_count: int
    emoticon_tokens_count: int
    url_tokens_count: int
    mention_tokens_count: int
    hashtag_tokens_count: int
    punctuation_tokens_count: int
    number_tokens_count: int
    missing_original_offsets_count: int
    missing_original_offsets_percentage: float
    spelling_standardized_records: int
    # Ground-truth evaluation metrics (populated if ground-truth benchmark labels exist)
    has_ground_truth: bool = False
    ground_truth_aligned_tokens: int = 0
    ground_truth_total_tokens: int = 0
    ground_truth_alignment_rate: float = 0.0
    ground_truth_accuracy: Optional[float] = None
    ground_truth_macro_f1: Optional[float] = None
    ground_truth_precision_by_label: Optional[Dict[str, float]] = None
    ground_truth_recall_by_label: Optional[Dict[str, float]] = None
    ground_truth_f1_by_label: Optional[Dict[str, float]] = None
    confusion_matrix: Optional[Dict[str, Dict[str, int]]] = None


class PreprocessingQualityValidator:
    """Evaluates the quality, token integrity, and linguistic fidelity of preprocessed datasets."""

    def evaluate_file(self, file_path: Path | str, language_pair: str) -> PreprocessingDatasetQuality:
        """Parse preprocessed JSONL file and compute full quality profile."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Processed file not found: {path}")

        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))

        return self.evaluate_records(records, language_pair=language_pair)

    def evaluate_records(
        self, records: List[Dict[str, Any]], language_pair: str
    ) -> PreprocessingDatasetQuality:
        """Compute metrics across a list of preprocessed records."""
        total_records = len(records)
        successful = 0
        failed = 0
        empty = 0
        review_records = 0
        spelling_records = 0

        token_counts: List[int] = []
        script_counter: Counter[str] = Counter()
        lang_pred_counter: Counter[str] = Counter()

        low_conf_count = 0
        ambiguous_count = 0
        emoji_count = 0
        emoticon_count = 0
        url_count = 0
        mention_count = 0
        hashtag_count = 0
        punct_count = 0
        number_count = 0
        missing_offsets_count = 0
        total_tokens = 0

        # Ground truth tracking (primarily for Hindi-English SemEval benchmark)
        y_true: List[str] = []
        y_pred: List[str] = []
        bench_total_tokens = 0

        for r in records:
            status = r.get("processing_status", "UNKNOWN")
            if status == "SUCCESS":
                successful += 1
            elif status == "EMPTY_TEXT":
                empty += 1
            else:
                failed += 1

            if r.get("requires_manual_review", False):
                review_records += 1

            if r.get("spelling_replacements"):
                spelling_records += 1

            tokens = r.get("tokens", [])
            token_counts.append(len(tokens))
            total_tokens += len(tokens)

            for t in tokens:
                s = str(t.get("script", "UNKNOWN"))
                script_counter[s] += 1

                lp = str(t.get("language_tag", "OTHER")).upper()
                lang_pred_counter[lp] += 1

                conf = float(t.get("language_confidence", 0.0))
                if conf < 0.65 and lp not in {"OTHER", "EMOJI"}:
                    low_conf_count += 1

                if t.get("is_ambiguous", False):
                    ambiguous_count += 1

                tt = str(t.get("token_type", "WORD")).upper()
                if tt == "EMOJI":
                    emoji_count += 1
                elif tt == "EMOTICON":
                    emoticon_count += 1
                elif tt == "URL":
                    url_count += 1
                elif tt == "MENTION":
                    mention_count += 1
                elif tt == "HASHTAG":
                    hashtag_count += 1
                elif tt in {"PUNCTUATION", "SYMBOL"}:
                    punct_count += 1
                elif tt == "NUMBER":
                    number_count += 1

                if t.get("original_start_offset") is None or t.get("original_end_offset") is None:
                    missing_offsets_count += 1

            # Ground truth alignment
            benchmarks = r.get("benchmark_token_language_tags", [])
            if benchmarks:
                bench_total_tokens += len(benchmarks)
                p_idx = 0
                for b in benchmarks:
                    b_tok = str(b.get("token", "")).strip().lower()
                    b_tag = str(b.get("tag", "OTHER")).upper()
                    if not b_tok:
                        continue

                    # Search forward for matching token
                    matched_tag: Optional[str] = None
                    for i in range(p_idx, min(p_idx + 4, len(tokens))):
                        tok_norm = str(tokens[i].get("normalized_token", "")).lower()
                        tok_orig = str(tokens[i].get("original_token", "")).lower()
                        if tok_norm == b_tok or tok_orig == b_tok:
                            matched_tag = str(tokens[i].get("language_tag", "OTHER")).upper()
                            p_idx = i + 1
                            break

                    if matched_tag:
                        # Normalize EMOJI to OTHER if benchmark tag was OTHER
                        if matched_tag == "EMOJI" and b_tag == "OTHER":
                            matched_tag = "OTHER"
                        y_true.append(b_tag)
                        y_pred.append(matched_tag)

        # Token count metrics
        avg_tokens = round(total_tokens / total_records, 2) if total_records > 0 else 0.0
        max_tokens = max(token_counts) if token_counts else 0
        min_tokens = min(token_counts) if token_counts else 0

        # Percentages
        script_pct = {
            k: round((v / total_tokens) * 100, 2) if total_tokens > 0 else 0.0
            for k, v in script_counter.items()
        }
        lang_pct = {
            k: round((v / total_tokens) * 100, 2) if total_tokens > 0 else 0.0
            for k, v in lang_pred_counter.items()
        }

        # Ground truth evaluation calculations
        has_gt = len(y_true) > 0 and len(set(y_true)) > 1
        gt_acc = None
        gt_macro_f1 = None
        prec_map = None
        rec_map = None
        f1_map = None
        conf_matrix = None

        if has_gt:
            from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

            labels = sorted(list(set(y_true).union(set(y_pred))))
            gt_acc = round(float(accuracy_score(y_true, y_pred)), 4)
            p, r, f, s = precision_recall_fscore_support(
                y_true, y_pred, labels=labels, zero_division=0
            )
            macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
                y_true, y_pred, average="macro", zero_division=0
            )
            gt_macro_f1 = round(float(macro_f), 4)

            prec_map = {lbl: round(float(pr), 4) for lbl, pr in zip(labels, p)}
            rec_map = {lbl: round(float(rc), 4) for lbl, rc in zip(labels, r)}
            f1_map = {lbl: round(float(f1), 4) for lbl, f1 in zip(labels, f)}

            cm = confusion_matrix(y_true, y_pred, labels=labels)
            conf_matrix = {}
            for i, row_lbl in enumerate(labels):
                conf_matrix[row_lbl] = {col_lbl: int(cm[i][j]) for j, col_lbl in enumerate(labels)}

        return PreprocessingDatasetQuality(
            language_pair=language_pair,
            total_records=total_records,
            successful_records=successful,
            failed_records=failed,
            empty_records=empty,
            total_tokens=total_tokens,
            avg_tokens_per_record=avg_tokens,
            max_tokens_per_record=max_tokens,
            min_tokens_per_record=min_tokens,
            script_distribution=dict(script_counter),
            script_percentages=script_pct,
            language_prediction_distribution=dict(lang_pred_counter),
            language_prediction_percentages=lang_pct,
            low_confidence_tokens_count=low_conf_count,
            low_confidence_percentage=round((low_conf_count / total_tokens) * 100, 2) if total_tokens > 0 else 0.0,
            ambiguous_tokens_count=ambiguous_count,
            ambiguous_percentage=round((ambiguous_count / total_tokens) * 100, 2) if total_tokens > 0 else 0.0,
            review_recommended_records=review_records,
            review_recommended_percentage=round((review_records / total_records) * 100, 2) if total_records > 0 else 0.0,
            emoji_tokens_count=emoji_count,
            emoticon_tokens_count=emoticon_count,
            url_tokens_count=url_count,
            mention_tokens_count=mention_count,
            hashtag_tokens_count=hashtag_count,
            punctuation_tokens_count=punct_count,
            number_tokens_count=number_count,
            missing_original_offsets_count=missing_offsets_count,
            missing_original_offsets_percentage=round((missing_offsets_count / total_tokens) * 100, 2) if total_tokens > 0 else 0.0,
            spelling_standardized_records=spelling_records,
            has_ground_truth=has_gt,
            ground_truth_aligned_tokens=len(y_true),
            ground_truth_total_tokens=bench_total_tokens,
            ground_truth_alignment_rate=round((len(y_true) / bench_total_tokens) * 100, 2) if bench_total_tokens > 0 else 0.0,
            ground_truth_accuracy=gt_acc,
            ground_truth_macro_f1=gt_macro_f1,
            ground_truth_precision_by_label=prec_map,
            ground_truth_recall_by_label=rec_map,
            ground_truth_f1_by_label=f1_map,
            confusion_matrix=conf_matrix,
        )
