# Generalized Code-Mixed Language Identification Evaluation Report

## 1. Evaluation Overview & Data Integrity
- **Evaluated Systems:**
  1. **Legacy Baseline LID:** Lexicon exact match + unnormalized Laplace trigram + Latin->EN default.
  2. **Hybrid Isolated (Layers 1–3 + 5–6):** Script decoupling + TF-IDF char n-gram (`2–5`) Logistic Regression + Kannada/Hindi/English morphological & phonotactic log-odds + soft lexicon evidence (no sequence smoothing).
  3. **Hybrid Contextual (Full 6-Layer Architecture):** Adds sentence-level matrix estimation and Forward-Backward contextual sequence smoothing.
- **Disjoint 80/20 OOV Lexicon Split:** 1743 training words, **438 completely unseen OOV test words** (zero lexical overlap).
- **Contextual Code-Mixed Suite:** 24 utterances (92 tokens) with key target words (`matte`, `hogtini`, `barthini`, `chennagide`, `jaana`, `samajh`, `karna`, etc.) excluded from training/lexicons.
- **SemEval-2020 Task 9 Benchmark on Disk:** Not present on disk (gitignored local dataset). *(Note: OOV lexicon & linguistic suite metrics below measure generalization directly without fabricating benchmark scores.)*

## 2. Disjoint 80/20 Unseen (OOV) Word Generalization

### Without Language Pair Hint (Hard 3-Way KN vs HI vs EN)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Coverage | Uncertain Rate |
|---|---|---|---|---|---|---|
| Legacy Baseline | 0.3288 | 0.1244 | 0.3179 | 0.1788 | 0.0000 | 1.0000 |
| **Generalized Hybrid** | **0.8813** | **0.8500** | **0.8789** | **0.8630** | 0.5982 | 0.4018 |

### With Language Pair Hint (`kannada_english` / `hindi_english`)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Coverage | Uncertain Rate |
|---|---|---|---|---|---|---|
| Legacy Baseline | 0.7260 | 0.7785 | 0.7884 | 0.7543 | 0.8311 | 0.1689 |
| **Generalized Hybrid** | **0.9178** | **0.9107** | **0.9391** | **0.9238** | 0.7237 | 0.2763 |

### Per-Class OOV Breakdown (Hint-Free Generalized Hybrid)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| KN | 0.7636 | 0.8571 | 0.8077 | 49 |
| HI | 0.9238 | 0.8655 | 0.8937 | 238 |
| EN | 0.8625 | 0.9139 | 0.8875 | 151 |

### Confusion Matrix (OOV Hint-Free Generalized Hybrid: rows=KN,HI,EN; cols=KN,HI,EN)
```text
[[42, 7, 0], [10, 206, 22], [3, 10, 138]]
```

## 3. Contextual Code-Mixed Linguistic Suite (Target Words Held Out)
| Model | Token Accuracy | Macro Precision | Macro Recall | Macro F1 | Coverage | Uncertain Rate |
|---|---|---|---|---|---|---|
| Legacy Baseline | 0.9348 | 0.9667 | 0.9538 | 0.9573 | 0.6957 | 0.3043 |
| Hybrid Isolated | 0.9457 | 0.9688 | 0.9653 | 0.9647 | 0.8913 | 0.1087 |
| **Hybrid Contextual** | **0.9891** | **0.9929** | **0.9933** | **0.9930** | 0.9348 | 0.0652 |

- **Native Script Token Accuracy:** 1.0000
- **Romanized Latin Token Accuracy:** 0.9873
- **By Language Pair Hint Accuracy:** `{'kannada_english': 1.0, 'hindi_english': 1.0, 'unhinted_mixed': 0.9714}`

## 4. Limitations & Uncertainty Analysis
- Real token-level ground truth for Kannada-English (`dravidian_codemix_kn_en`) does not exist in the public benchmark, and SemEval-2020 Hindi-English raw files are gitignored locally.
- Short 2–3 character homographs (`to`, `is`, `in`, `me`, `na`, `re`) remain sensitive to surrounding context and are intentionally flagged `is_ambiguous=True` / `requires_review=True` when margin is low.
- Tamil (`TA`) and Telugu (`TE`) native scripts are detected by `ScriptDetector`, while Romanized Tamil/Telugu lack dedicated training lexicons in `language_resources/` and therefore require explicit future lexicon/corpus collection.
