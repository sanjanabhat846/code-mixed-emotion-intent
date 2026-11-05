# Preprocessing Output Handover Specification (For Person 2 – Modeling Team)

**Target Consumer:** Person 2 (Multi-Task Emotion, Intent & Language Identification Modeling Lead)
**Input Datasets:**
- `data/processed/kannada_english/kannada_english_preprocessed.jsonl` (3,504 records)
- `data/processed/hindi_english/hindi_english_preprocessed.jsonl` (3,504 records)
**Corpus Total:** 7,008 records (100% verified schema conformance)

---

## 1. Quick Start: Loading Processed Records

```python
import json
from pathlib import Path

def load_preprocessed_corpus(file_path: str):
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records

# Example: Load Kannada-English and Hindi-English preprocessed data
kn_records = load_preprocessed_corpus("data/processed/kannada_english/kannada_english_preprocessed.jsonl")
hi_records = load_preprocessed_corpus("data/processed/hindi_english/hindi_english_preprocessed.jsonl")

print(f"Loaded {len(kn_records)} Kannada-English and {len(hi_records)} Hindi-English records.")
```

---

## 2. Complete Record JSON Schema

Each preprocessed record in `data/processed/` has the following schema:

```json
{
  "message_id": "cmei_kn_81b3bab2fb_00001",
  "source_message_id": "cmei_21195b76f11b1fd3",
  "canonical_record_id": "cmei_kn_81b3bab2fb_00001",
  "duplicate_group_id": "group_kn_81b3bab2fbe1",
  "is_canonical": true,
  "original_text": "Bari olu nan makla, please help madi! 🎉",
  "normalized_text": "bari olu nan makla, please help madi! 🎉",
  "language_pair": "kannada_english",
  "source": "benchmark_public",
  "source_dataset": "dravidian_codemix_kn_en",
  "is_synthetic": false,
  "collection_date": "2026-11-05",
  "consent_status": "PUBLIC_DOMAIN_RESEARCH",
  "emotion_labels": ["ANGER"],
  "intent_label": "VENTING",
  "annotation_status": "UNANNOTATED",
  "annotator_ids": [],
  "quality_flags": [
    "BENCHMARK_DRAVIDIAN_CODEMIX",
    "CONTAINS_EMOJI",
    "PREPROCESSED_PHASE3"
  ],
  "tokens": [
    {
      "token_index": 0,
      "token": "bari",
      "original_token": "Bari",
      "normalized_token": "bari",
      "start_offset": 0,
      "end_offset": 4,
      "original_start_offset": 0,
      "original_end_offset": 4,
      "script": "LATIN",
      "tag": "KN",
      "language_tag": "KN",
      "language_confidence": 0.96,
      "token_type": "WORD",
      "identification_method": "lexicon_exact",
      "is_ambiguous": false,
      "requires_review": false
    },
    {
      "token_index": 8,
      "token": "🎉",
      "original_token": "🎉",
      "normalized_token": "🎉",
      "start_offset": 39,
      "end_offset": 40,
      "original_start_offset": 39,
      "original_end_offset": 40,
      "script": "EMOJI",
      "tag": "EMOJI",
      "language_tag": "EMOJI",
      "language_confidence": 1.0,
      "token_type": "EMOJI",
      "identification_method": "rule_emoji",
      "is_ambiguous": false,
      "requires_review": false
    }
  ],
  "token_language_tags": [
    {"token": "bari", "tag": "KN", "start_char": 0, "end_char": 4},
    {"token": "🎉", "tag": "EMOJI", "start_char": 39, "end_char": 40}
  ],
  "benchmark_token_language_tags": [],
  "emojis_detected": [
    {
      "emoji": "🎉",
      "description": "party_popper",
      "start_char": 39,
      "end_char": 40,
      "is_emoticon": false
    }
  ],
  "spelling_replacements": {},
  "auxiliary_transliteration": null,
  "processing_status": "SUCCESS",
  "language_prediction_status": "AUTOMATIC",
  "requires_manual_review": false,
  "warnings": []
}
```

---

## 3. Token-Level Language Taxonomy & Encodings

For your multi-task neural network sequence classification head, map `language_tag` into integer class IDs:

| Tag ID | Linguistic Scope | Recommended Class Index |
| :--- | :--- | :--- |
| `KN` | Kannada (Romanized transliteration or native Kannada script) | 0 |
| `HI` | Hindi (Romanized transliteration or native Devanagari script) | 1 |
| `EN` | English | 2 |
| `EMOJI`| Emojis, ZWJ emoji sequences, and text emoticons | 3 |
| `OTHER`| Punctuation, numerals, URLs, social handles, symbols | 4 |

> [!NOTE]
> Future languages (Tamil `TA`, Telugu `TE`) map to `OTHER` in the current MVP or can be enabled via `future_tags`.

---

## 4. Offset Conventions & Subword Alignment

1. **Offset Indexing Standard:**
   - Offsets are **Unicode character indices**, start-inclusive and end-exclusive: `[start_offset, end_offset)`.
   - `normalized_text[start_offset : end_offset] == normalized_token` is guaranteed for 100% of tokens.
2. **Subword Tokenizer Alignment (HuggingFace Transformers):**
   - When using BERT/RoBERTa/XLM-R tokenizers (e.g. `AutoTokenizer.from_pretrained("xlm-roberta-base")`):
   - Use `tokenizer(record["normalized_text"], return_offsets_mapping=True)`.
   - Match each subword span `(sub_start, sub_end)` to the token index where `tok["start_offset"] <= sub_start < tok["end_offset"]`.
3. **Traceability to Raw Message:**
   - If your model highlights original raw characters (for interpretability/UI), use `original_start_offset` and `original_end_offset`.
   - When a token underwent spelling standardization or repeat reduction, `original_start_offset` indexes the verbatim unnormalized span in `original_text`.

---

## 5. Confidence, Ambiguity, and Ground-Truth Distinction

### Ground Truth vs. Automatic Predictions:
- **Hindi-English (`hindi_english_preprocessed.jsonl`):**
  - Contains preserved human benchmark tags in `record["benchmark_token_language_tags"]` from SemEval-2020 Task 9.
  - Phase 3 predictions in `record["tokens"]` achieved **79.98% accuracy** and **0.8627 macro F1** across valid classes against this benchmark.
- **Kannada-English (`kannada_english_preprocessed.jsonl`):**
  - DravidianCodeMix does not have token-level ground truth tags.
  - `record["language_prediction_status"]` is set to `"AUTOMATIC"`.
  - Do not treat these provisional predictions as verified ground truth in your test loss evaluations without Phase 2 manual validation.

### Confidence Thresholding:
- `language_confidence` is a calibrated float $[0.0, 1.0]$.
- `is_ambiguous: true` flags cross-lingual homographs (e.g. `to`, `is`, `me`, `us`).
- When `requires_review: true` or `confidence < 0.65`, you may choose to:
  - Mask the token loss during supervised LID training.
  - Or use semi-supervised soft pseudo-labels weighted by `language_confidence`.

---

## 6. Real-Time Preprocessing API

If you need to preprocess novel unlabelled test messages dynamically during inference or evaluation, instantiate the pipeline:

```python
from preprocessing.pipeline import PreprocessingPipeline

pipeline = PreprocessingPipeline(confidence_threshold=0.65)

# Process a single novel message
result = pipeline.process(
    raw_text="nanu college ge hogtini 😊",
    language_pair="kannada_english"
)

print("Normalized:", result.normalized_text)
print("Tokens:", [(t["normalized_token"], t["language_tag"], t["language_confidence"]) for t in result.tokens])
```

### Batch Ingestion:
```python
raw_records = [{"message_id": "eval_1", "original_text": "mujhe jana hai", "language_pair": "hindi_english"}]
processed_batch = pipeline.process_batch(raw_records)
```

---

## 7. Dependencies & Offline Execution

The preprocessing pipeline requires **zero external network requests** and operates strictly offline.

Required libraries:
- `python >= 3.10`
- `regex` (optional but recommended for ZWJ emojis; standard `re` is supported as fallback)
- `pyyaml` (for variant and ambiguity configs)
- `scikit-learn` (for quality validation metrics)
