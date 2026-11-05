# Phase 2 Annotator Handover Manual & Operational Protocol

**Project:** Indian Code-Mixed Emotion and Intent Detection
**Phase:** 2 – Annotation Management
**Document Type:** Annotator Handover & Quality Engineering Manual
**Version:** 1.0.0
**Target Batches:** 36 Batches (18 Kannada-English, 18 Hindi-English) under `data/annotated/batches/`

---

## 1. Handover Overview & Workflow Diagram

This manual provides operational instructions for human annotators, annotation leads, and data engineers embarking on Phase 2 labeling across the 7,008 code-mixed messages.

```mermaid
flowchart TD
    TaskFile["Batch Task File<br>(annotator_X_tasks.jsonl)"] --> CheckCanon{"Is record canonical?<br>(is_canonical == true)"}
    CheckCanon -- Yes --> Annotate["Annotate Task<br>1. Multi-label Emotion<br>2. Single-label Intent<br>3. Token-level LID<br>4. Confidence Rating"]
    CheckCanon -- No --> Skip["Skip Manual Labeling<br>(Inherits via Propagation)"]
    Annotate --> Submit["Independent Submission<br>(AnnotatorSubmission)"]
    Submit --> AgreementCheck{"Is task in Overlap Set?<br>(Dual Annotation)"}
    AgreementCheck -- Yes --> OverlapEval["Compute Agreement<br>(AgreementCalculator)"]
    AgreementCheck -- No --> Approved["Ready for Dataset"]
    OverlapEval --> Disagree{"Agreement Reached?<br>(Kappa >= 0.65)"}
    Disagree -- No --> Adjudicate["Adjudication Lead Review<br>(AdjudicationRecord)"]
    Disagree -- Yes --> Consensus["Consensus Verified"]
    Adjudicate --> Consensus
    Consensus --> Propagate["Duplicate Label Propagation<br>(Apply to linked duplicates)"]
    Approved --> Propagate
```

---

## 2. Workload & Batch Partitioning Summary

The corpus has been pre-partitioned into **36 balanced batches** located at [`data/annotated/batches/`](../data/annotated/batches/):

- **Kannada-English (`kannada_english`):** Batches `001` through `018` (average ~195 physical records per batch; ~189 canonical targets).
- **Hindi-English (`hindi_english`):** Batches `001` through `018` (average ~195 physical records per batch; all 195 canonical targets).

### Assignment per Batch
- **Annotator 1 (Primary Annotator):** Assigned `annotator_1_tasks.jsonl` (contains all batch tasks).
- **Annotator 2 (Verification Annotator):** Assigned `annotator_2_tasks.jsonl` (contains the ~35 overlap tasks for dual annotation).
- **Strict Blindness:** Neither annotator can see the other's tasks, annotations, confidence ratings, or notes.

---

## 3. The Canonical Annotation Directive (Preventing Redundant Work)

To avoid wasting annotator effort on exact-duplicate comments (e.g. 18 identical instances of `'jai d boss'`), every task record carries an `is_canonical` boolean flag:

1. **Rule for Annotators:** Annotators must manually label records where:
   $$\text{"is\_canonical": true}$$
2. **Rule for Linked Duplicates:** Records where $\text{"is\_canonical": false}$ are linked duplicates referencing `canonical_record_id`.
   - **Annotators do NOT re-annotate these records.**
   - Once the canonical primary record is annotated and verified, the consensus labels are automatically copied to all linked duplicates by the label propagation pipeline.
   - **Efficiency Gain:** This rule saves **115 redundant manual tasks** across the corpus (106 in Annotator 1, 9 in Annotator 2).

### Summary of Human Annotation Targets
- **Kannada-English Canonical Tasks:** 3,398 (Annotator 1) + 621 (Annotator 2 overlap) = **4,019 manual submissions**.
- **Hindi-English Canonical Tasks:** 3,504 (Annotator 1) + 629 (Annotator 2 overlap) = **4,133 manual submissions**.
- **Total Expected Human Submissions:** Exactly **8,152 canonical task submissions**.

---

## 4. Task-by-Task Labeling Standards

For each assigned message, annotators must submit the following four fields in accordance with [`annotation/annotation_guidelines.md`](../annotation/annotation_guidelines.md):

### 4.1 Task 1: Emotion Classification (Multi-Label)
Select **1 to 3 applicable emotions** from:
- `JOY` (happiness, celebration, excitement, relief)
- `SADNESS` (sorrow, grief, disappointment, loneliness)
- `ANGER` (rage, hostility, irritation, resentment)
- `FEAR` (anxiety, dread, panic, distress)
- `STRESS_FRUSTRATION` (overwhelmed, burnout, blocked, exasperated)
- `NEUTRAL` (objective, matter-of-fact, absence of emotional valence)
*Note: If `NEUTRAL` is chosen, no other emotion may be selected.*

### 4.2 Task 2: Intent Classification (Single-Label)
Select **exactly 1 primary intent** from:
- `SEEKING_HELP` (asking for troubleshooting, bug fixes, or aid)
- `SEEKING_MOTIVATION` (seeking moral support, advice, or encouragement)
- `VENTING` (expressing grievance without expecting an actionable fix)
- `ASKING_INFORMATION` (factual inquiry about schedules, locations, or data)
- `MAKING_REQUEST` (action directive, command, or request for assets)
- `GRATITUDE` (expressing thanks or appreciation)
- `UNRESOLVED_AMBIGUOUS` (conversational filler, fragmented, insufficient context)

### 4.3 Task 3: Token-Level Language Identification (Sequence Tagging)
Tag every token with one of:
- `KN` (Kannada token in native or Latin script)
- `HI` (Hindi token in Devanagari or Latin script)
- `EN` (English standard or technical loanword)
- `EMOJI` (Unicode emoji symbol)
- `OTHER` (Punctuation, numeral, URL, symbol)
*Affix Rule:* English root with regional case marker (*serveralli*) $\rightarrow$ tag as regional language (`KN`).

### 4.4 Task 4: Confidence & Notes
- Confidence: Choose `HIGH`, `MEDIUM`, or `LOW`.
- Notes: Mandatory if confidence is `LOW` or if message contains heavy sarcasm or context dependency.

---

## 5. Quality Control & Adjudication Protocol

1. **Agreement Thresholds:**
   - Single-Label Intent: **Cohen's Kappa $\ge 0.65$**.
   - Multi-Label Emotion: **Macro Cohen's Kappa $\ge 0.60$**; **Mean Jaccard $\ge 0.70$**.
   - Token LID: **Token Accuracy $\ge 0.90$**.
2. **Disagreement Queue:**
   - Overlap items with conflicting labels are automatically identified by [`AgreementCalculator.evaluate_batch_agreement`](../annotation/agreement_calculator.py).
   - Conflicting items are reviewed by an Adjudication Lead to produce final consensus.

---

## 6. Readiness Verification & Final Signoff

- **Data Integrity:** 100% verified (7,008 records with unique IDs and duplicate groups).
- **Batch Generation:** 100% complete (36 batches generated with ~195 records each).
- **Task Isolation:** 100% verified (strict annotator segregation).
- **Test Suite:** 59 / 59 tests passing in CI/CD.
- **Remaining Blockers:** **NONE**. All systems are green and ready for human annotator onboarding.
