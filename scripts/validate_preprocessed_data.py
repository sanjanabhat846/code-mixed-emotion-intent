"""Script to validate preprocessed datasets and compute comprehensive quality statistics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_validation.preprocessing_quality import PreprocessingQualityValidator


def main() -> None:
    validator = PreprocessingQualityValidator()

    kn_path = PROJECT_ROOT / "data" / "processed" / "kannada_english" / "kannada_english_preprocessed.jsonl"
    hi_path = PROJECT_ROOT / "data" / "processed" / "hindi_english" / "hindi_english_preprocessed.jsonl"

    kn_q = validator.evaluate_file(kn_path, "kannada_english")
    hi_q = validator.evaluate_file(hi_path, "hindi_english")

    print("\n" + "=" * 70)
    print("PHASE 3 DATASET VALIDATION REPORT")
    print("=" * 70)

    for q in [kn_q, hi_q]:
        print(f"\n--- {q.language_pair.upper()} ---")
        print(f"Total Records:           {q.total_records} (Success: {q.successful_records}, Empty: {q.empty_records}, Failed: {q.failed_records})")
        print(f"Total Tokens:            {q.total_tokens} (Avg/Msg: {q.avg_tokens_per_record}, Max: {q.max_tokens_per_record}, Min: {q.min_tokens_per_record})")
        print(f"Script Distribution:     {q.script_percentages}")
        print(f"Language Prediction:     {q.language_prediction_percentages}")
        print(f"Low-Confidence Tokens:   {q.low_confidence_tokens_count} ({q.low_confidence_percentage}%)")
        print(f"Ambiguous Tokens:        {q.ambiguous_tokens_count} ({q.ambiguous_percentage}%)")
        print(f"Review Recommended:      {q.review_recommended_records} records ({q.review_recommended_percentage}%)")
        print(f"Emojis / Emoticons:      {q.emoji_tokens_count} emojis, {q.emoticon_tokens_count} emoticons")
        print(f"URLs / Mentions:         {q.url_tokens_count} URLs, {q.mention_tokens_count} mentions, {q.hashtag_tokens_count} hashtags")
        print(f"Spelling Standardized:   {q.spelling_standardized_records} records")
        print(f"Missing Orig Offsets:    {q.missing_original_offsets_count} ({q.missing_original_offsets_percentage}%)")

        if q.has_ground_truth:
            print("\n  [BENCHMARK GROUND TRUTH EVALUATION]")
            print(f"  Aligned Tokens:        {q.ground_truth_aligned_tokens} / {q.ground_truth_total_tokens} ({q.ground_truth_alignment_rate}%)")
            print(f"  Accuracy:              {q.ground_truth_accuracy}")
            print(f"  Macro F1:              {q.ground_truth_macro_f1}")
            print("  Precision by Label:   ", q.ground_truth_precision_by_label)
            print("  Recall by Label:      ", q.ground_truth_recall_by_label)
            print("  F1 by Label:          ", q.ground_truth_f1_by_label)
            print("  Confusion Matrix:     ", json.dumps(q.confusion_matrix, indent=2))
        else:
            print("\n  [BENCHMARK GROUND TRUTH EVALUATION]")
            print("  No pre-existing token ground truth (DravidianCodeMix). Marked as AUTOMATIC.")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
