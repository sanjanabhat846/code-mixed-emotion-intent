"""Benchmark and Volunteer Dataset Parsers.

Converts diverse external benchmark formats (DravidianCodeMix, SemEval-2020 Task 9 SentiMix)
and volunteer contribution submissions into canonical schema records with strict provenance,
privacy auditing, and raw data immutability.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .corpus_builder import CorpusBuilder
from .privacy_filter import PrivacyFilter
from data_validation.cmi_calculator import CodeMixingIndexCalculator

logger = logging.getLogger(__name__)


class DravidianCodeMixParser:
    """Parser for DravidianCodeMix Kannada-English sentiment and offensive language corpora."""

    KNOWN_CATEGORIES = {
        "positive",
        "negative",
        "neutral",
        "mixed_feelings",
        "mixed feelings",
        "not-kannada",
        "not_kannada",
        "unknown state",
        "not-tamil",
        "not-malayalam",
    }

    def __init__(self) -> None:
        self.corpus_builder = CorpusBuilder(default_language_pair="kannada_english")
        self.privacy_filter = PrivacyFilter()
        self.cmi_calculator = CodeMixingIndexCalculator()

    def parse_file(
        self,
        file_path: Path | str,
        delimiter: Optional[str] = None,
        has_header: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Parse DravidianCodeMix TSV/CSV format into canonical records with dynamic delimiter and column detection."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"DravidianCodeMix file not found: {path}")

        records: List[Dict[str, Any]] = []

        with open(path, "r", encoding="utf-8") as f:
            first_line = f.readline()
            f.seek(0)

            # Auto-detect delimiter if not explicitly provided
            if delimiter is None:
                if "\t" in first_line:
                    delimiter = "\t"
                elif ";" in first_line:
                    delimiter = ";"
                else:
                    delimiter = ","

            # Auto-detect header
            first_parts = [p.strip().lower() for p in first_line.split(delimiter)]
            if has_header is None:
                has_header = "text" in first_parts or "category" in first_parts

            reader = csv.reader(f, delimiter=delimiter)
            if has_header:
                next(reader, None)

            for line_no, row in enumerate(reader, start=1):
                if not row or len(row) < 2:
                    continue

                col0 = row[0].strip()
                col1 = row[1].strip()

                # Determine which column is text vs category
                if col0.lower() in self.KNOWN_CATEGORIES:
                    category = col0
                    raw_text = col1
                elif col1.lower() in self.KNOWN_CATEGORIES:
                    raw_text = col0
                    category = col1
                else:
                    raw_text = col0
                    category = col1

                if not raw_text:
                    continue

                # Build record conforming to canonical schema
                # CRITICAL RULE: Sentiment is NOT emotion. Emotion and intent remain UNANNOTATED for Phase 2.
                rec = self.corpus_builder.build_record(
                    original_text=raw_text,
                    language_pair="kannada_english",
                    source="benchmark_public",
                    source_dataset="dravidian_codemix_kn_en",
                    is_synthetic=False,
                    consent_status="PUBLIC_DOMAIN_RESEARCH",
                    emotion_labels=[],
                    intent_label="UNANNOTATED",
                    annotation_status="UNANNOTATED",
                    quality_flags=[
                        f"ORIGINAL_SENTIMENT:{category}",
                        "BENCHMARK_DRAVIDIAN_CODEMIX",
                    ],
                )

                # Apply privacy filter
                rec = self.privacy_filter.filter_record(rec)
                records.append(rec)

        logger.info(
            "Parsed %d canonical records from DravidianCodeMix file %s", len(records), path
        )
        return records


class SentiMixParser:
    """Parser for SemEval-2020 Task 9 (SentiMix) Hindi-English CoNLL token-level datasets."""

    TAG_MAPPINGS = {
        "hin": "HI",
        "hi": "HI",
        "hindi": "HI",
        "eng": "EN",
        "en": "EN",
        "english": "EN",
        "emt": "EMOJI",
        "emoji": "EMOJI",
        "o": "OTHER",
        "other": "OTHER",
        "mixed": "OTHER",
        "univ": "OTHER",
        "ne": "OTHER",
        "acro": "OTHER",
    }

    def __init__(self) -> None:
        self.corpus_builder = CorpusBuilder(default_language_pair="hindi_english")
        self.privacy_filter = PrivacyFilter()
        self.cmi_calculator = CodeMixingIndexCalculator()

    def parse_conll_file(self, file_path: Path | str) -> List[Dict[str, Any]]:
        """Parse SemEval-2020 Task 9 CoNLL format where tweets are separated by meta lines."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"SentiMix CoNLL file not found: {path}")

        records: List[Dict[str, Any]] = []

        current_tokens: List[str] = []
        current_tags: List[str] = []
        current_meta_id: Optional[str] = None
        current_sentiment: Optional[str] = None

        def _flush_current_tweet() -> Optional[Dict[str, Any]]:
            if not current_tokens:
                return None

            # Reconstruct sentence with spacing
            reconstructed_text = " ".join(current_tokens)

            # Build character span tags
            token_tags: List[Dict[str, Any]] = []
            curr_pos = 0

            for tok, tag in zip(current_tokens, current_tags):
                start = curr_pos
                end = start + len(tok)
                canonical_tag = self.TAG_MAPPINGS.get(tag.lower(), "OTHER")
                token_tags.append(
                    {
                        "token": tok,
                        "tag": canonical_tag,
                        "start_char": start,
                        "end_char": end,
                    }
                )
                curr_pos = end + 1  # account for space

            flags = ["BENCHMARK_SEMEVAL_2020_TASK9"]
            if current_sentiment:
                flags.append(f"ORIGINAL_SENTIMENT:{current_sentiment}")

            msg_id = (
                f"cmei_sm_{current_meta_id}"
                if current_meta_id
                else self.corpus_builder.generate_message_id("semeval", reconstructed_text)
            )

            rec = self.corpus_builder.build_record(
                original_text=reconstructed_text,
                language_pair="hindi_english",
                source="benchmark_public",
                source_dataset="semeval_2020_task9_hi_en",
                is_synthetic=False,
                consent_status="PUBLIC_DOMAIN_RESEARCH",
                emotion_labels=[],
                intent_label="UNANNOTATED",
                token_language_tags=token_tags,
                annotation_status="UNANNOTATED",
                quality_flags=flags,
                message_id=msg_id,
            )

            # CMI calculation
            annotated_rec, _ = self.cmi_calculator.calculate_record_cmi(rec)
            # Privacy scrub
            clean_rec = self.privacy_filter.filter_record(annotated_rec)
            return clean_rec

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                clean_line = line.strip()
                if not clean_line:
                    rec = _flush_current_tweet()
                    if rec:
                        records.append(rec)
                    current_tokens = []
                    current_tags = []
                    current_meta_id = None
                    current_sentiment = None
                    continue

                parts = clean_line.split("\t")

                # Detect header / meta line (e.g., 'meta\t12345\tpositive')
                if parts[0].lower() == "meta" and len(parts) >= 3:
                    rec = _flush_current_tweet()
                    if rec:
                        records.append(rec)
                    current_tokens = []
                    current_tags = []
                    current_meta_id = parts[1].strip()
                    current_sentiment = parts[2].strip()
                    continue

                if len(parts) >= 2:
                    current_tokens.append(parts[0].strip())
                    current_tags.append(parts[1].strip())

        # Flush final tweet if present
        final_rec = _flush_current_tweet()
        if final_rec:
            records.append(final_rec)

        logger.info(
            "Parsed %d canonical records from SemEval SentiMix file %s", len(records), path
        )
        return records


class VolunteerDataParser:
    """Parser for consent-based volunteer contribution CSV submissions."""

    def __init__(self) -> None:
        self.corpus_builder = CorpusBuilder()
        self.privacy_filter = PrivacyFilter()
        self.cmi_calculator = CodeMixingIndexCalculator()

    def parse_csv(
        self, file_path: Path | str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Ingests volunteer submissions, strictly rejecting any row lacking confirmed consent."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Volunteer submission file not found: {path}")

        compliant_records: List[Dict[str, Any]] = []
        rejected_records: List[Dict[str, Any]] = []

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                msg_text = row.get("message_text", "").strip()
                if not msg_text:
                    continue

                consent_val = str(row.get("consent_confirmed", "")).strip().upper()
                lang_pair = row.get("language_pair", "kannada_english").strip()
                pseudonym = row.get("participant_pseudonym", "anonymous").strip()
                sub_id = row.get("submission_id", "").strip()
                date_val = row.get("submission_date", "").strip()

                # Ethical Gate: Consent MUST be explicitly TRUE
                if consent_val != "TRUE":
                    rejected_records.append(
                        {
                            "submission_id": sub_id,
                            "participant_pseudonym": pseudonym,
                            "rejection_reason": "ETHICAL_CONSENT_MISSING",
                        }
                    )
                    continue

                flags = ["VOLUNTEER_CONTRIBUTION", "CONSENT_VERIFIED"]
                emotion_hint = row.get("intended_emotion_hint", "").strip()
                intent_hint = row.get("intended_intent_hint", "").strip()

                if emotion_hint:
                    flags.append(f"PARTICIPANT_EMOTION_HINT:{emotion_hint}")
                if intent_hint:
                    flags.append(f"PARTICIPANT_INTENT_HINT:{intent_hint}")

                rec = self.corpus_builder.build_record(
                    original_text=msg_text,
                    language_pair=lang_pair,
                    source="volunteer_study",
                    source_dataset="volunteer_submissions",
                    is_synthetic=False,
                    consent_status="EXPLICIT_OPT_IN",
                    emotion_labels=[],
                    intent_label="UNANNOTATED",
                    annotation_status="UNANNOTATED",
                    annotator_ids=[pseudonym],
                    collection_date=date_val or None,
                    quality_flags=flags,
                )

                # Apply Privacy Filter and CMI
                filtered_rec = self.privacy_filter.filter_record(rec)
                compliant_records.append(filtered_rec)

        logger.info(
            "Volunteer parser: %d compliant records accepted, %d rejected for missing consent",
            len(compliant_records),
            len(rejected_records),
        )
        return compliant_records, rejected_records
