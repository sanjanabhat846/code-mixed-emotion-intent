"""Phase 3 Dataset Preprocessing Execution Script.

Processes the real interim datasets (3,504 Kannada-English and 3,504 Hindi-English records)
through the full Phase 3 preprocessing pipeline and writes outputs to data/processed/.

Preserves all provenance, unique IDs, duplicate groupings, benchmark tags, and emotion/intent metadata.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.pipeline import PreprocessingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("run_preprocessing")


def run_pipeline_on_dataset(
    input_file: Path,
    output_file: Path,
    language_pair: str,
    pipeline: PreprocessingPipeline,
) -> Dict[str, Any]:
    """Execute pipeline sequentially over a JSONL interim dataset."""
    logger.info("Processing %s -> %s (Language Pair: %s)", input_file, output_file, language_pair)
    start_time = time.time()

    if not input_file.exists():
        raise FileNotFoundError(f"Input interim file does not exist: {input_file}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                records.append(json.loads(line_str))

    total_records = len(records)
    logger.info("Loaded %d interim records from %s", total_records, input_file)

    processed_records: List[Dict[str, Any]] = []
    success_count = 0
    failure_count = 0
    empty_count = 0
    requires_review_count = 0
    total_tokens_count = 0

    for idx, rec in enumerate(records):
        proc = pipeline.process_record(rec)
        status = proc.get("processing_status", "UNKNOWN")

        if status == "SUCCESS":
            success_count += 1
        elif status == "EMPTY_TEXT":
            empty_count += 1
        else:
            failure_count += 1

        if proc.get("requires_manual_review", False):
            requires_review_count += 1

        total_tokens_count += len(proc.get("tokens", []))
        processed_records.append(proc)

        if (idx + 1) % 500 == 0 or (idx + 1) == total_records:
            logger.info("Progress: %d / %d records processed...", idx + 1, total_records)

    # Write processed records
    with open(output_file, "w", encoding="utf-8") as f:
        for proc in processed_records:
            f.write(json.dumps(proc, ensure_ascii=False) + "\n")

    elapsed = time.time() - start_time
    logger.info("Completed %s in %.2f seconds (%d records).", language_pair, elapsed, len(processed_records))

    return {
        "language_pair": language_pair,
        "input_file": str(input_file),
        "output_file": str(output_file),
        "total_records": total_records,
        "success_records": success_count,
        "empty_records": empty_count,
        "failed_records": failure_count,
        "requires_manual_review_records": requires_review_count,
        "total_tokens": total_tokens_count,
        "avg_tokens_per_record": round(total_tokens_count / total_records, 2) if total_records > 0 else 0.0,
        "elapsed_seconds": round(elapsed, 2),
    }


def main() -> None:
    pipeline = PreprocessingPipeline(confidence_threshold=0.65)

    kn_in = PROJECT_ROOT / "data" / "interim" / "kannada_english_real_interim.jsonl"
    kn_out = PROJECT_ROOT / "data" / "processed" / "kannada_english" / "kannada_english_preprocessed.jsonl"

    hi_in = PROJECT_ROOT / "data" / "interim" / "hindi_english_real_interim.jsonl"
    hi_out = PROJECT_ROOT / "data" / "processed" / "hindi_english" / "hindi_english_preprocessed.jsonl"

    kn_stats = run_pipeline_on_dataset(kn_in, kn_out, "kannada_english", pipeline)
    hi_stats = run_pipeline_on_dataset(hi_in, hi_out, "hindi_english", pipeline)

    print("\n" + "=" * 60)
    print("PHASE 3 PREPROCESSING EXECUTION SUMMARY")
    print("=" * 60)
    print(f"Kannada-English Processed: {kn_stats['success_records']}/{kn_stats['total_records']} records in {kn_stats['elapsed_seconds']}s")
    print(f"Hindi-English Processed:   {hi_stats['success_records']}/{hi_stats['total_records']} records in {hi_stats['elapsed_seconds']}s")
    print(f"Total Processed Records:   {kn_stats['total_records'] + hi_stats['total_records']} (Expected: 7,008)")
    print("=" * 60)


if __name__ == "__main__":
    main()
