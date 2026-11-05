# Data Dictionary: Indian Code-Mixed Dataset Schema

**Schema Version:** 1.0.0  
**Storage Formats:** JSON Lines (`.jsonl`), CSV (`.csv`)  
**Character Encoding:** UTF-8  

This document provides the authoritative specification for all fields, types, allowable values, and validation constraints enforced throughout the pipeline.

---

## Field Specifications

| Field Name | Type | Required | Nullable | Description & Constraints | Allowed Values / Pattern |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `message_id` | String | **Yes** | No | Unique, immutable identifier generated deterministically using SHA-256 hash or UUID. | `^[a-zA-Z0-9_-]{6,64}$` |
| `original_text` | String | **Yes** | No | Verbatim original message as recorded from the source. **Never altered or overwritten.** Length: 1-2000 chars. | Any valid UTF-8 string |
| `normalized_text` | String | **Yes** | No | Text processed through Unicode normalization, punctuation standardization, and spelling canonicalization. | Any valid UTF-8 string |
| `language_pair` | String | **Yes** | No | Declared language mixture of the message. | `kannada_english`<br>`hindi_english`<br>`tamil_english`<br>`telugu_english` |
| `source` | String | **Yes** | No | High-level provenance channel. | e.g., `volunteer_survey`<br>`public_research`<br>`synthetic_fixture` |
| `source_dataset` | String | **Yes** | No | Name or release batch identifier of the origin dataset. | e.g., `dravidian_codemix_kn_en`<br>`validation_fixtures` |
| `is_synthetic` | Boolean | **Yes** | No | Flag indicating whether the record is artificially generated or human-authored. | `true`<br>`false` |
| `collection_date` | String | **Yes** | No | ISO 8601 date when the record was acquired or ingested. | `YYYY-MM-DD` |
| `consent_status` | String | **Yes** | No | Legal and ethical basis under which the data was collected. | `CONSENT_GRANTED`<br>`PUBLIC_DOMAIN_RESEARCH`<br>`SYNTHETIC_FIXTURE`<br>`EXPLICIT_OPT_IN`<br>`RESTRICTED`<br>`PENDING_VERIFICATION` |
| `emotion_labels` | Array[String] | **Yes** | No | Multi-label list of detected emotional states. Minimum 0, maximum 6 unique tags. | Subset of:<br>`JOY`<br>`SADNESS`<br>`ANGER`<br>`FEAR`<br>`STRESS_FRUSTRATION`<br>`NEUTRAL` |
| `intent_label` | String | **Yes** | No | Primary single-label communicative intent. Ambiguous records receive `UNRESOLVED_AMBIGUOUS`. | `SEEKING_HELP`<br>`SEEKING_MOTIVATION`<br>`VENTING`<br>`ASKING_INFORMATION`<br>`MAKING_REQUEST`<br>`GRATITUDE`<br>`UNRESOLVED_AMBIGUOUS`<br>`UNANNOTATED` |
| `token_language_tags` | Array[Object] | **Yes** | No | Sequence of token-level language identification annotations with character span offsets. | Array of objects matching TokenTag schema (see below) |
| `annotation_status` | String | **Yes** | No | Current workflow stage in the annotation lifecycle. | `UNANNOTATED`<br>`IN_REVIEW`<br>`ANNOTATED`<br>`VERIFIED`<br>`REJECTED` |
| `annotator_ids` | Array[String] | **Yes** | No | List of anonymized annotator identifiers who contributed to labeling this record. | e.g., `["annotator_01", "annotator_02"]` |
| `quality_flags` | Array[String] | **Yes** | No | Diagnostic flags assigned by automated validators during inspection. | e.g., `SYNTHETIC_DATA`<br>`CONTAINS_EMOJI`<br>`PII_EMAIL_REDACTED`<br>`HAS_EXACT_DUPLICATES` |

---

## TokenTag Object Structure (`token_language_tags`)

Each element in `token_language_tags` contains:

```json
{
  "token": "madbeku",
  "tag": "KN",
  "start_char": 3,
  "end_char": 10
}
```

- `token` (String, Required): The normalized token string.
- `tag` (String, Required): Token-level language classification. Allowed values:
  - `KN`: Kannada (Roman transliteration or Kannada script)
  - `HI`: Hindi (Roman transliteration or Devanagari script)
  - `EN`: English
  - `TA`: Tamil (future)
  - `TE`: Telugu (future)
  - `EMOJI`: Emoji character or sequence
  - `OTHER`: Punctuation, numeral, mention, URL, or uncategorized symbol
- `start_char` (Integer, Optional): Zero-based character start index in `normalized_text`.
- `end_char` (Integer, Optional): Zero-based character end index in `normalized_text`.

---

## Quality Flags Reference

Validators append diagnostic flags to `quality_flags` rather than dropping records:

- `SYNTHETIC_DATA`: Record originated from test or development fixtures.
- `CONTAINS_EMOJI`: Record contains one or more Unicode emojis.
- `SPELLING_STANDARDIZED`: One or more colloquial Romanized spelling variants were normalized.
- `PII_EMAIL_REDACTED`: An email address was detected and replaced with `[EMAIL]`.
- `PII_PHONE_REDACTED`: A phone number was detected and replaced with `[PHONE]`.
- `PII_USERNAME_REDACTED`: A handle was detected and replaced with `[USERNAME]`.
- `EXACT_DUPLICATE_OF_RECORD_<ID>`: Identical text was previously registered at index `<ID>`.
- `NEAR_DUPLICATE_OF_<ID>_SIM_<SCORE>`: High character n-gram overlap with index `<ID>`.
- `AMBIGUOUS_INTENT`: Intent is marked `UNRESOLVED_AMBIGUOUS`.
