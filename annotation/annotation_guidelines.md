# Annotation Guidelines: Indian Code-Mixed Emotion and Intent Detection

**Document Version:** 1.0.0  
**Target Languages:** Kannada-English (`kannada_english`), Hindi-English (`hindi_english`)  
**Scope:** Emotion Classification (Multi-Label), Intent Classification (Single-Label), Token-Level Language Identification (Sequence Tagging).

---

## 1. Overview & General Principles

Code-mixing occurs when bilingual or multilingual speakers alternate between two or more languages in the context of a single utterance or conversation. In Indian digital discourse, messages frequently combine regional Indian languages (in Roman or native scripts) with English vocabulary, grammar, and internet slang.

### Guiding Principles
1. **Contextual Evaluation**: Evaluate meaning within the conversational context rather than translating literally word-by-word.
2. **Preserve Native Nuance**: Words like *swalpa* (Kannada: slightly/little) or *thoda* (Hindi: slightly/little) often soften tone or indicate politeness/frustration.
3. **Conservative Labeling**: Do not invent emotions or intents not supported by the textual or emoji evidence.
4. **Permanent Raw Text**: Raw source inputs are never modified.

---

## 2. Task 1: Emotion Classification (Multi-Label)

Emotions are inherently complex; an utterance may express more than one emotion simultaneously (e.g., *Joy* and *Gratitude*, or *Anger* and *Stress/Frustration*). Annotators may assign one or more labels. If no strong emotion is evident, assign `NEUTRAL`.

### Taxonomy

| Label ID | Description | Typical Linguistic Indicators | Example |
| :--- | :--- | :--- | :--- |
| **JOY** | Happiness, celebration, relief, excitement | *sakkath*, *super*, *maja*, *khushi*, *badhai*, 🎉, 😄 | `"Aaj result banta guru, cleared with distinction! Sakkath khushi aagide!"` |
| **SADNESS** | Sorrow, disappointment, melancholy, grief | *kashta*, *dukha*, *udaas*, *pain*, *broke*, 😢, 💔 | `"Projects reject aaytu, sab koshish bekaar gayi. Feeling completely broken."` |
| **ANGER** | Hostility, fury, indignation, strong irritation | *thu*, *kopa*, *dimag kharab*, *bakwas*, *nonsense*, 😡, 🤬 | `"Admin team yen madtidare? Pure harassment idu! Bahut gussa aa raha hai!"` |
| **FEAR** | Anxiety, apprehension, panic, dread | *baya*, *tension*, *darr*, *scared*, *phat rahi hai*, 😨, 😰 | `"Exam paper nodi tumba bayam aagide, fail aagbidtino eno."` |
| **STRESS_FRUSTRATION** | Overwhelmed, burnout, blocked, exasperated | *sakagide*, *stuck*, *exhausted*, *dimaag band*, 😫, 🤦‍♂️ | `"3 days inda same bug solve agtilla, completely stuck, full headache."` |
| **NEUTRAL** | Factual statement, objective inquiry, devoid of valence | *timings*, *update*, *date*, *schedule*, *form* | `"Tomorrow morning 10 AM ge team sync meeting scheduled aagide."` |

### Multi-Label Combination Rules
- **Stress vs. Anger**: If a user is furious at a specific person or service, label `ANGER`. If they are exasperated by circumstances or workload, label `STRESS_FRUSTRATION`. If both co-occur, tag both `["ANGER", "STRESS_FRUSTRATION"]`.
- **Joy + Gratitude**: Often co-occur when acknowledging assistance. In emotion, tag `["JOY"]`. In intent, tag `GRATITUDE`.

---

## 3. Task 2: Intent Classification (Single-Label)

Every utterance is classified into exactly one primary communicative intent. If intent is completely ambiguous or conflicting, assign `UNRESOLVED_AMBIGUOUS`.

### Taxonomy

| Intent ID | Core Motivation | Key Distinguishing Factor | Example |
| :--- | :--- | :--- | :--- |
| **SEEKING_HELP** | Needs a solution to a problem, bug, or crisis | Directly asks for aid or troubleshooting | `"Error code 403 barta ide, please solve madoke hegi helkodi yaar."` |
| **SEEKING_MOTIVATION** | Needs emotional boost, moral support | Asks for reassurance, inspiration, or advice to overcome doubt | `"Full demotivated feel aagide, give me some courage to start again."` |
| **VENTING** | Expressing frustration without expecting a fix | Catharsis, complaining about life, traffic, exams | `"City traffic itna ganda hai, everyday two hours wasted, utterly sick of this."` |
| **ASKING_INFORMATION** | Factual question | Inquires about schedules, facts, definitions, or directions | `"Bus pass renew maadoke documents enen beku? Any idea?"` |
| **MAKING_REQUEST** | Action directive or favor | Polite or direct command to take action, send files, grant access | `"Repo pull request merge maadi bhai, waiting for deployment."` |
| **GRATITUDE** | Expressing thanks | Acknowledges help, kindness, or good news | `"Thumba thanks brother, your tip worked like magic!"` |
| **UNRESOLVED_AMBIGUOUS** | Indeterminate intent | Lacks clear predicate, too fragmented, or purely conversational filler | `"Hmm... haan dekhte hain." / "Acha aisa kya?"` |

> **Protocol for UNRESOLVED_AMBIGUOUS**: Records tagged with `UNRESOLVED_AMBIGUOUS` are tracked in the database but quarantined from standard single-label supervised training pipelines.

---

## 4. Task 3: Token-Level Language Identification

Tag each individual token in sequential order matching the tokenized string.

### Tag Definitions
- **KN**: Kannada word (in Latin alphabet transliteration e.g., *madbeku*, *illi*, *hogona* or native Kannada script e.g., ಕನ್ನಡ).
- **HI**: Hindi word (in Latin alphabet transliteration e.g., *karo*, *kyun*, *chalo* or Devanagari script e.g., नमस्ते).
- **EN**: Standard English token or universal English technical terminology (e.g., *login*, *server*, *help*, *thanks*).
- **EMOJI**: Any Unicode emoji glyph or composite emoji symbol (e.g., 😂, ❤️, 🚀).
- **OTHER**: Punctuation (`.`, `,`, `!`), numerals (`100`, `2026`), user mentions (`@username`), URLs (`https://...`), or unidentifiable symbols.

### Boundary & Loan Word Rules
- **Established Tech/Common Loan Words**: Common English loanwords integrated into Indian speech (*college*, *bus*, *mobile*, *server*, *exam*) are tagged as `EN` unless inflectional morphology is attached.
  - Example: *collegalli* (Kannada locative suffix *-alli* attached to *college*) -> Tagged as `KN`.
  - Example: *college me* -> `college` is `EN`, `me` is `HI`.
- **Slang and Interjections**:
  - *Yaar*, *Bhai*, *Chalo* -> `HI`
  - *Maga*, *Guru*, *Kano* -> `KN`
  - *Bro*, *Dude*, *Chill* -> `EN`

---

## 5. Quality Assurance & Annotator Agreement

- Every production batch requires dual-annotation for at least 15% of records.
- Inter-annotator agreement is measured using **Cohen's Kappa** (for single-label intent) and **Fleiss' Kappa** / **Macro F1 agreement** (for multi-label emotion and token tags).
- Disagreements are reviewed by an adjudication annotator.
