# Dataset Source Review: Code-Mixed Benchmarks and Corpora

**Project:** Indian Code-Mixed Emotion and Intent Detection
**Document Version:** 1.0.0
**Target Languages:** Kannada-English (`kannada_english`), Hindi-English (`hindi_english`)
**Future Supported Languages:** Tamil-English (`tamil_english`), Telugu-English (`telugu_english`)

---

## 1. Executive Summary & Foundational Tenets

To train and evaluate models for code-mixed Indian NLP without compromising engineering integrity, external data sources must be thoroughly vetted before ingestion. The following four major resources have been evaluated:

1. **DravidianCodeMix** (Kannada-English, Tamil-English, Malayalam-English)
2. **SemEval-2020 Task 9 (SentiMix)** (Hindi-English, Spanish-English)
3. **GLUECoS** (Generalized Language Understanding Evaluation for Code-Switched text)
4. **LinCE** (Linguistic Code-switching Evaluation benchmark)

### Critical Conceptual Safeguards
- **Sentiment $\neq$ Emotion:** Sentiment datasets classify utterances on a 1-dimensional polarity axis (`positive`, `negative`, `neutral`). Emotion is a multi-dimensional psychological state (`JOY`, `SADNESS`, `ANGER`, `FEAR`, `STRESS_FRUSTRATION`, `NEUTRAL`). A negative sentiment message may represent *anger*, *fear*, or *frustration*. Therefore, sentiment labels from external datasets cannot be blindly converted into emotion labels.
- **Absence of Intent Annotations:** None of the existing public code-mixed benchmarks annotate communicative intent (`SEEKING_HELP`, `SEEKING_MOTIVATION`, `VENTING`, `ASKING_INFORMATION`, `MAKING_REQUEST`, `GRATITUDE`). Ingested benchmark texts can provide raw code-mixed utterances, but intent labels must be annotated under Phase 2.
- **License Compliance & No Unauthorized Scraping:** Ingestion must strictly respect the licensing terms of original creators. Scraping live social media platforms without API terms or bypassing registration barriers is forbidden.

---

## 2. In-Depth Source Evaluation

### 2.1 DravidianCodeMix (Kannada-English)

| Criterion | Evaluation Details |
| :--- | :--- |
| **Official Repository URL** | [github.com/sharduls/DravidianCodeMix](https://github.com/sharduls/DravidianCodeMix) / [zenodo.org/record/4750858](https://zenodo.org/record/4750858) (DOI: 10.5281/zenodo.4750858) |
| **Associated Publications** | Chakravarthi et al. (2020), *Corpus Creation for Sentiment Analysis in Code-Mixed Tamil-English Text*; Chakravarthi et al. (2021), *DravidianCodeMix: Sentiment Analysis and Offensive Language Identification Dataset for Dravidian Languages in Code-Mixed Text* (FIRE 2020) |
| **Supported Language Pairs** | **Kannada-English (Kan-Eng)**, Tamil-English (Tam-Eng), Malayalam-English (Mal-Eng) |
| **Corpus Size & Origin** | ~7,671 Kannada-English comments extracted from public YouTube video discussions |
| **Original Label Schema** | `Positive` (2,823), `Negative` (1,188), `Neutral` (1,544), `Mixed_feelings` (574), `not-Kannada` (1,522) |
| **Token-Level Annotations** | Not provided (sentence-level polarity only) |
| **Verified License** | **Creative Commons Attribution 4.0 International (CC-BY 4.0)** (Explicitly verified on Zenodo record 4750858 Open Access metadata) |
| **Access & Download Requirements** | Open access via GitHub and Zenodo. No registration wall or API token required. |
| **Compatibility Assessment** | **High compatibility for raw Kannada-English text.** Provides natural Romanized and mixed-script Kannada-English sentences. Sentiment labels must not be treated as emotion; records must enter the pipeline as raw/interim with sentiment tracked in provenance metadata for later Phase 2 annotation. |

---

### 2.2 SemEval-2020 Task 9: SentiMix (Hindi-English)

| Criterion | Evaluation Details |
| :--- | :--- |
| **Official Repository URL** | [competitions.codalab.org/competitions/20654](https://competitions.codalab.org/competitions/20654) / [github.com/Prashant-Patwa/SentiMix](https://github.com/Prashant-Patwa/SentiMix) |
| **Associated Publications** | Patwa et al. (2020), *SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets*, ACL Anthology |
| **Supported Language Pairs** | **Hindi-English (Hinglish)**, Spanish-English (Spanglish) |
| **Corpus Size & Origin** | ~17,000 Hindi-English tweets (Train: 15,130 raw CoNLL instances, Dev: 3,000) collected from Twitter |
| **Original Label Schema** | Sentence-level: `positive`, `negative`, `neutral`<br>Token-level: `hin` (Hindi), `eng` (English), `O` (Other/Punctuation), `EMT` (Emoji/Emoticon), `mixed` |
| **Token-Level Annotations** | **Yes.** CoNLL-style tab-separated tokens with language identification tags. |
| **Verified License** | **Academic Research Benchmark / Twitter Developer Policy Bound**<br>*(Note on License Distinction: The overview paper published in ACL Anthology is licensed under CC-BY 4.0, but the underlying dataset consists of Twitter user tweets governed by CodaLab shared-task terms and Twitter Developer ToS. Raw tweet text redistribution is restricted; public project redistribution requires releasing Tweet IDs, derived linguistic embeddings, or maintaining data behind research-use agreements).* |
| **Access & Download Requirements** | Hosted on CodaLab competitions platform. The evaluation task is concluded, and public train/dev splits are archived on GitHub. Downloading directly from CodaLab requires an active CodaLab user account. |
| **Compatibility Assessment** | **Exceptional compatibility for Hindi-English token-level LID and sentence text.** Token tags align directly with our schema (`hin` $\rightarrow$ `HI`, `eng` $\rightarrow$ `EN`, `EMT` $\rightarrow$ `EMOJI`, `O` $\rightarrow$ `OTHER`). Sentence sentiment is recorded as provenance metadata, but emotion and intent remain `UNANNOTATED` pending Phase 2. |

---

### 2.3 GLUECoS (Generalized Language Understanding Evaluation for Code-Switched Text)

| Criterion | Evaluation Details |
| :--- | :--- |
| **Official Repository URL** | [github.com/microsoft/GLUECoS](https://github.com/microsoft/GLUECoS) |
| **Associated Publications** | Khanuja et al. (ACL 2020), *GLUECoS: An Evaluation Benchmark for Code-Switched NLP* |
| **Supported Language Pairs** | **Hindi-English (HI-EN)**, Spanish-English (ES-EN) |
| **Corpus Size & Tasks** | Meta-benchmark spanning 11 tasks: Language Identification (LID), POS Tagging, Named Entity Recognition (NER), Sentiment Analysis, Question Answering, Natural Language Inference. |
| **Original Label Schema** | Task-dependent: Sentiment (`positive`, `negative`, `neutral`), LID (`hi`, `en`, `univ`, `ne`, `acro`). |
| **Verified License** | Repository tooling is under the **MIT License**. Underlying datasets inherit original creator licenses (predominantly academic non-commercial). |
| **Access & Download Requirements** | Automated bash/Python setup script downloads from multiple upstream mirrors. Some upstream links (e.g. older Twitter datasets requiring Tweet ID rehydration) occasionally experience link rot. |
| **Compatibility Assessment** | **High utility for benchmark standardization.** Provides rigorous splits for Hindi-English LID and sentiment. Compatible with our token-level schema. Does not contain Kannada data. |

---

### 2.4 LinCE (Linguistic Code-Switching Evaluation)

| Criterion | Evaluation Details |
| :--- | :--- |
| **Official Platform URL** | [ritual.uh.edu/lince/](https://ritual.uh.edu/lince/) / [huggingface.co/datasets/lince](https://huggingface.co/datasets/lince) |
| **Associated Publications** | Aguilar, Kar, & Solorio (LREC 2020), *LinCE: A Centralized Benchmark for Linguistic Code-switching Evaluation* |
| **Supported Language Pairs** | **Hindi-English**, Spanish-English, Nepali-English, Modern Standard/Egyptian Arabic |
| **Corpus Size & Tasks** | Centralized aggregator covering 10 corpora across 4 tasks: Language Identification (LID), Named Entity Recognition (NER), Part-of-Speech Tagging (POS), Sentiment Analysis (SA). |
| **Original Label Schema** | Token LID: `lang1`, `lang2`, `mixed`, `ne`, `ambiguous`, `other`, `unk`. Sentiment: `positive`, `negative`, `neutral`. |
| **Verified License** | Research-only academic license. Code is open source; data usage adheres to constituent workshop permissions. |
| **Access & Download Requirements** | Freely available through Hugging Face `datasets` library (`datasets.load_dataset("lince", "sentiment_hin_eng")`) and web downloads. |
| **Compatibility Assessment** | **Moderate-to-high utility for Hindi-English.** LinCE standardizes token LID and sentiment splits. Like GLUECoS, it lacks Kannada-English coverage, emotion labels, and intent labels. |

---

## 3. Comparative Source Matrix

| Source Name | Language Coverage | Total Utterances | Available Annotations | License | Registration / Download Hurdle | Ingestion Priority |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DravidianCodeMix** | **Kannada-English** | ~7,600 | Sentiment (3-class + mixed) | CC-BY 4.0 | None (Direct GitHub/Zenodo) | **Tier 1 (Kannada MVP)** |
| **SemEval-2020 Task 9** | **Hindi-English** | ~17,000 | Sentiment + Token LID | Academic Research / Twitter Policy | CodaLab account / GitHub mirror | **Tier 1 (Hindi MVP)** |
| **GLUECoS** | Hindi-English | ~15,000+ | Sentiment, LID, POS, NLI | MIT (code) / Academic | Multi-source download script | **Tier 2 (Verification)** |
| **LinCE** | Hindi-English | ~10,000+ | Sentiment, LID, NER, POS | Research Only | Hugging Face `datasets` | **Tier 2 (Verification)** |
| **Volunteer Study** | **Kannada-Eng & Hindi-Eng** | Target 500-1000 | Full Multi-Task Schema | CC-BY 4.0 / Opt-In | Consent Form Required | **Tier 1 (Gold Alignment)** |

---

## 4. Ingestion & Mapping Protocol for Phase 1

1. **Provenance Enforcement:**
   Every record ingested from an external benchmark must explicitly specify:
   - `source`: `"benchmark_public"`
   - `source_dataset`: `"dravidian_codemix_kn_en"` or `"semeval_2020_task9_hi_en"`
   - `is_synthetic`: `false`
   - `consent_status`: `"PUBLIC_DOMAIN_RESEARCH"`
2. **Label Separation Protocol:**
   - External sentiment tags (`Positive`, `Negative`, `Neutral`) are saved under `quality_flags` as `ORIGINAL_SENTIMENT:<TAG>`.
   - `emotion_labels` is set to `[]` and `intent_label` is set to `"UNANNOTATED"` because these cannot be inferred automatically.
   - For SemEval-2020 Task 9, token-level tags are mapped as follows:
     - `hin` $\rightarrow$ `HI`
     - `eng` $\rightarrow$ `EN`
     - `EMT` $\rightarrow$ `EMOJI`
     - `O` $\rightarrow$ `OTHER`
     - `mixed` $\rightarrow$ `OTHER`
3. **Immutability Assurance:**
   Raw files downloaded from benchmark releases are stored under `data/raw/<language_pair>/` with read-only permissions and are never modified in-place.
