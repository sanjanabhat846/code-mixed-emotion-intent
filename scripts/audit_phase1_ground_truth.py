"""Independent Phase 1 Ground-Truth Audit Script.

Computes exact counts, script distributions, duplicate clusters,
and CMI metrics directly from disk files without hardcoded figures.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data_collection.benchmark_parsers import DravidianCodeMixParser, SentiMixParser, VolunteerDataParser
from data_validation.duplicate_detector import DuplicateDetector
from data_validation.cmi_calculator import CodeMixingIndexCalculator

# Regex definitions for scripts
LATIN_REGEX = re.compile(r"[a-zA-Z]")
KANNADA_REGEX = re.compile(r"[\u0C80-\u0CFF]")
DEVANAGARI_REGEX = re.compile(r"[\u0900-\u097F]")
TAMIL_REGEX = re.compile(r"[\u0B80-\u0BFF]")
TELUGU_REGEX = re.compile(r"[\u0C00-\u0C7F]")


def run_audit():
    print("=== 1. VERIFY RECORD COUNTS AND PROVENANCE ===")
    raw_kn_path = PROJECT_ROOT / "data" / "raw" / "kannada_english" / "dravidian_codemix_kannada_full.tsv"
    raw_hi_path = PROJECT_ROOT / "data" / "raw" / "hindi_english" / "semeval_2020_sentimix_hindi_full.txt"
    raw_vol_path = PROJECT_ROOT / "data" / "raw" / "volunteer_submissions_batch1.csv"

    dcm_parser = DravidianCodeMixParser()
    sm_parser = SentiMixParser()
    vol_parser = VolunteerDataParser()

    dcm_records = dcm_parser.parse_file(raw_kn_path)
    sm_records = sm_parser.parse_conll_file(raw_hi_path)
    vol_accepted, vol_rejected = vol_parser.parse_csv(raw_vol_path)

    print(f"Raw Kannada-English records parsed from DravidianCodeMix: {len(dcm_records)}")
    print(f"Raw Hindi-English records parsed from SemEval SentiMix: {len(sm_records)}")
    print(f"Volunteer records in batch 1: total={len(vol_accepted) + len(vol_rejected)}, accepted={len(vol_accepted)}, rejected={len(vol_rejected)}")

    # Interim datasets
    interim_kn_path = PROJECT_ROOT / "data" / "interim" / "kannada_english_real_interim.jsonl"
    interim_hi_path = PROJECT_ROOT / "data" / "interim" / "hindi_english_real_interim.jsonl"

    with open(interim_kn_path, "r", encoding="utf-8") as f:
        interim_kn = [json.loads(line) for line in f if line.strip()]

    with open(interim_hi_path, "r", encoding="utf-8") as f:
        interim_hi = [json.loads(line) for line in f if line.strip()]

    all_interim = interim_kn + interim_hi
    print(f"Interim Kannada-English records: {len(interim_kn)}")
    print(f"Interim Hindi-English records: {len(interim_hi)}")
    print(f"Total interim records: {len(all_interim)}")

    # Synthetic vs Real
    synth_count = sum(1 for r in all_interim if r.get("is_synthetic") is True)
    real_count = sum(1 for r in all_interim if r.get("is_synthetic") is False)
    print(f"Interim synthetic count: {synth_count}, real count: {real_count}")

    # Provenance break-down
    kn_sources = Counter(r.get("source_dataset") for r in interim_kn)
    hi_sources = Counter(r.get("source_dataset") for r in interim_hi)
    kn_consent = Counter(r.get("consent_status") for r in interim_kn)
    hi_consent = Counter(r.get("consent_status") for r in interim_hi)
    print(f"Kannada sources: {dict(kn_sources)}, consent: {dict(kn_consent)}")
    print(f"Hindi sources: {dict(hi_sources)}, consent: {dict(hi_consent)}")

    # Check how 3,500 were selected
    # Compare interim Kannada records against dcm_records
    kn_match_prefix = True
    for i in range(3500):
        if interim_kn[i]["original_text"] != dcm_records[i]["original_text"]:
            kn_match_prefix = False
            break
    print(f"Did Kannada interim take exactly the first 3500 sequential entries of raw parsed? {kn_match_prefix}")

    hi_match_prefix = True
    for i in range(3500):
        if interim_hi[i]["original_text"] != sm_records[i]["original_text"]:
            hi_match_prefix = False
            break
    print(f"Did Hindi interim take exactly the first 3500 sequential entries of raw parsed? {hi_match_prefix}")

    print("\n=== 2. RECONCILE SCRIPT STATISTICS ===")
    # Analyze actual character scripts in original_text for each record
    # Mutually exclusive categorization vs multi-script per message
    kn_char_scripts = Counter()
    hi_char_scripts = Counter()
    all_char_scripts = Counter()

    # Per-message script presence
    kn_msg_scripts = Counter()
    hi_msg_scripts = Counter()

    for r in interim_kn:
        txt = r["original_text"]
        has_latin = bool(LATIN_REGEX.search(txt))
        has_kannada = bool(KANNADA_REGEX.search(txt))
        has_devanagari = bool(DEVANAGARI_REGEX.search(txt))
        has_tamil = bool(TAMIL_REGEX.search(txt))
        has_telugu = bool(TELUGU_REGEX.search(txt))

        scripts = []
        if has_latin: scripts.append("Latin")
        if has_kannada: scripts.append("Kannada")
        if has_devanagari: scripts.append("Devanagari")
        if has_tamil: scripts.append("Tamil")
        if has_telugu: scripts.append("Telugu")
        if not scripts: scripts.append("None/SymbolsOnly")

        kn_msg_scripts[" + ".join(scripts)] += 1

    for r in interim_hi:
        txt = r["original_text"]
        has_latin = bool(LATIN_REGEX.search(txt))
        has_kannada = bool(KANNADA_REGEX.search(txt))
        has_devanagari = bool(DEVANAGARI_REGEX.search(txt))
        has_tamil = bool(TAMIL_REGEX.search(txt))
        has_telugu = bool(TELUGU_REGEX.search(txt))

        scripts = []
        if has_latin: scripts.append("Latin")
        if has_kannada: scripts.append("Kannada")
        if has_devanagari: scripts.append("Devanagari")
        if has_tamil: scripts.append("Tamil")
        if has_telugu: scripts.append("Telugu")
        if not scripts: scripts.append("None/SymbolsOnly")

        hi_msg_scripts[" + ".join(scripts)] += 1

    print("Kannada-English message script combinations:")
    for k, v in kn_msg_scripts.most_common():
        print(f"  {k}: {v}")

    print("\nHindi-English message script combinations:")
    for k, v in hi_msg_scripts.most_common():
        print(f"  {k}: {v}")

    # Now let's see how cmi_calculator token-level script profiling worked:
    cmi_calc = CodeMixingIndexCalculator()
    kn_token_scripts = Counter()
    hi_token_scripts = Counter()
    for r in interim_kn:
        _, m = cmi_calc.calculate_record_cmi(r)
        for s, ratio in m.script_distribution.items():
            if ratio > 0:
                kn_token_scripts[s] += 1
    for r in interim_hi:
        _, m = cmi_calc.calculate_record_cmi(r)
        for s, ratio in m.script_distribution.items():
            if ratio > 0:
                hi_token_scripts[s] += 1

    print(f"\nToken-level cmi_calculator script profile on Kannada interim: {dict(kn_token_scripts)}")
    print(f"Token-level cmi_calculator script profile on Hindi interim: {dict(hi_token_scripts)}")

    # Investigate the "6,995 vs 7,008" and 13 records:
    # Notice: In Hindi interim:
    # Latin: 3500, Other: 3477, Devanagari: 18, Telugu: 1.
    # What are the 4 records in Hindi that had NO Latin tokens?
    no_latin_hi = []
    for idx, r in enumerate(interim_hi):
        _, m = cmi_calc.calculate_record_cmi(r)
        if m.script_distribution.get("Latin", 0.0) == 0:
            no_latin_hi.append((idx, r["message_id"], r["original_text"]))
    print(f"\nHindi records with NO Latin tokens (count = {len(no_latin_hi)}):")
    for item in no_latin_hi[:10]:
        print(f"  {item}")

    print("\n=== 3. RECONCILE DUPLICATES AND LEAKAGE RISKS ===")
    detector = DuplicateDetector()
    exact_kn = detector.find_exact_duplicates(interim_kn)
    exact_hi = detector.find_exact_duplicates(interim_hi)
    exact_all = detector.find_exact_duplicates(all_interim)

    print(f"Exact clusters in Kannada: {len(exact_kn)}, excess records: {sum(len(v)-1 for v in exact_kn.values())}")
    print(f"Exact clusters in Hindi: {len(exact_hi)}, excess records: {sum(len(v)-1 for v in exact_hi.values())}")
    print(f"Exact clusters across merged all 7008: {len(exact_all)}, excess records: {sum(len(v)-1 for v in exact_all.values())}")

    # Check top exact duplicate clusters
    sorted_exact = sorted(exact_all.items(), key=lambda kv: len(kv[1]), reverse=True)
    print("\nTop 5 exact duplicate texts:")
    for text, idxs in sorted_exact[:5]:
        print(f"  Count={len(idxs)}, Indices={idxs[:5]}, Text='{text[:60]}'")

    # Near duplicates
    near_kn = detector.find_near_duplicates(interim_kn)
    near_hi = detector.find_near_duplicates(interim_hi)
    print(f"\nNear-duplicate pairs in Kannada (threshold=0.85): {len(near_kn)}")
    print(f"Near-duplicate pairs in Hindi (threshold=0.85): {len(near_hi)}")

    print("\n=== 4. VERIFY CMI CALCULATIONS ===")
    kn_cmi_scores = []
    hi_cmi_scores = []
    hi_eligible_cmi = []

    for r in interim_kn:
        _, m = cmi_calc.calculate_record_cmi(r)
        kn_cmi_scores.append(m.cmi_score)

    for r in interim_hi:
        _, m = cmi_calc.calculate_record_cmi(r)
        hi_cmi_scores.append(m.cmi_score)
        if m.language_dependent_tokens > 0:
            hi_eligible_cmi.append(m.cmi_score)

    print(f"Kannada mean CMI (all 3504): {sum(kn_cmi_scores)/len(kn_cmi_scores):.2f}%")
    print(f"Kannada CMI >= 10 count: {sum(1 for s in kn_cmi_scores if s >= 10.0)}")
    print(f"Hindi mean CMI (all 3504): {sum(hi_cmi_scores)/len(hi_cmi_scores):.2f}%")
    print(f"Hindi mean CMI (eligible {len(hi_eligible_cmi)}): {sum(hi_eligible_cmi)/len(hi_eligible_cmi):.2f}%")
    print(f"Hindi CMI >= 10 count: {sum(1 for s in hi_cmi_scores if s >= 10.0)} ({sum(1 for s in hi_cmi_scores if s >= 10.0)/len(hi_cmi_scores)*100:.2f}%)")
    all_cmi = kn_cmi_scores + hi_cmi_scores
    print(f"Combined mean CMI across all 7008: {sum(all_cmi)/len(all_cmi):.2f}%")
    print(f"Combined CMI >= 10 count: {sum(1 for s in all_cmi if s >= 10.0)} ({sum(1 for s in all_cmi if s >= 10.0)/len(all_cmi)*100:.2f}%)")

    print("\n=== 5. PHASE 2 READINESS CHECK ===")
    # Unique IDs check
    all_ids = [r["message_id"] for r in all_interim]
    print(f"Total message IDs: {len(all_ids)}, Unique message IDs: {len(set(all_ids))}")

    # Check unannotated labels
    em_not_empty = [r for r in all_interim if r.get("emotion_labels") != []]
    intent_not_unann = [r for r in all_interim if r.get("intent_label") != "UNANNOTATED"]
    status_not_unann = [r for r in all_interim if r.get("annotation_status") != "UNANNOTATED"]
    print(f"Records with non-empty emotion_labels: {len(em_not_empty)}")
    print(f"Records with non-UNANNOTATED intent_label: {len(intent_not_unann)}")
    print(f"Records with non-UNANNOTATED annotation_status: {len(status_not_unann)}")

    # Check sentiment separation
    has_sentiment_flag = [r for r in all_interim if any("ORIGINAL_SENTIMENT:" in f for f in r.get("quality_flags", []))]
    print(f"Records preserving benchmark sentiment in quality_flags: {len(has_sentiment_flag)}")

    # Check token-level language tags
    kn_with_tags = sum(1 for r in interim_kn if len(r.get("token_language_tags", [])) > 0)
    hi_with_tags = sum(1 for r in interim_hi if len(r.get("token_language_tags", [])) > 0)
    print(f"Kannada records with token_language_tags: {kn_with_tags}")
    print(f"Hindi records with token_language_tags: {hi_with_tags}")


if __name__ == "__main__":
    run_audit()
