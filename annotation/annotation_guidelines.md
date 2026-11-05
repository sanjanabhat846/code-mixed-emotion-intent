# Comprehensive Annotation Guidelines: Indian Code-Mixed Emotion and Intent Detection

**Document Version:** 2.0.0
**Target Languages:** Kannada-English (`kannada_english`), Hindi-English (`hindi_english`)
**Future Extensions:** Tamil-English (`tamil_english`), Telugu-English (`telugu_english`)
**Scope:** Multi-Label Emotion Classification, Single-Label Intent Classification, and Token-Level Language Identification (Sequence Tagging).

> [!NOTE]
> **Data Authenticity Standard:** All illustrative examples presented in these guidelines are synthetic illustrative constructions designed exclusively for training annotators. They are explicitly marked with `[SYNTHETIC-EXAMPLE]` and do not represent verbatim extracts from human benchmark subjects.

---

## 1. Architectural Principles & Task Separation

Our system models human communication across three orthogonal linguistic dimensions:

```mermaid
flowchart TD
    Utterance["Raw Code-Mixed Utterance"] --> T1["Task 1: Emotion Classification<br>(Multi-Label: Internal Psychological State)"]
    Utterance --> T2["Task 2: Intent Classification<br>(Single-Label: External Pragmatic Goal)"]
    Utterance --> T3["Task 3: Token-Level Language ID<br>(Sequence Tagging: Token Morphology)"]
```

### Essential Task Distinction: Emotion vs. Intent
- **Emotion (Task 1)** describes the speaker's **internal affective state** (what they feel). Because human emotions are multi-dimensional, a single message may exhibit multiple concurrent emotions (e.g., `JOY` and `SADNESS` for bittersweet nostalgia, or `ANGER` and `STRESS_FRUSTRATION` during an outage).
- **Intent (Task 2)** describes the speaker's **external communicative goal** (what action they want to evoke from the listener or system). An utterance receives exactly **one primary intent** according to our taxonomy.
- **Rule of Independence:** Never assume intent from emotion or vice versa. For example:
  - An angry message can have the intent `VENTING` (catharsis without expecting action) OR `MAKING_REQUEST` (demanding a refund or bugfix).
  - A happy message can have the intent `GRATITUDE` (thanking a mentor) OR `ASKING_INFORMATION` (excitedly inquiring about party details).

---

## 2. Task 1: Emotion Classification (Multi-Label)

Annotators may select **one or more emotions** from the taxonomy below. If an utterance contains no discernible affective valence, assign `NEUTRAL`.

### 2.1 Taxonomy & Diagnostic Criteria

| Emotion ID | Affective Core | Key Lexical Indicators | Illustrative Example `[SYNTHETIC-EXAMPLE]` |
| :--- | :--- | :--- | :--- |
| **JOY** | Happiness, celebration, relief, triumph, delight | *khushi, badhai, maja, sakkath, super, kushi, mast, win*, ðŸŽ‰, ðŸ¥³, ðŸ˜„ | `[SYNTHETIC-EXAMPLE]` *"Semester results banta guru, distinction pass aade! Party madona banni!"* (Kannada-English) |
| **SADNESS** | Grief, sorrow, melancholy, heartbreak, despair | *dukha, udaas, dard, kashta, bekaar, cry, hopeless, broke*, ðŸ˜¢, ðŸ’” | `[SYNTHETIC-EXAMPLE]` *"Job offer reject ho gaya yaar, 6 months ki mehnat waste ho gayi. Feeling completely shattered."* (Hindi-English) |
| **ANGER** | Hostility, rage, fury, indignation, strong resentment | *kopa, thoo, dimag kharab, bakwas, gussa, idiot, fraud*, ðŸ˜¡, ðŸ¤¬ | `[SYNTHETIC-EXAMPLE]` *"Yen service guru idu? Third time transaction fail aagide! Total fraud company!"* (Kannada-English) |
| **FEAR** | Anxiety, panic, dread, foreboding, vulnerability | *darr, phat rahi, tension, bhaya, scared, anxious, trembling*, ðŸ˜¨, ðŸ˜° | `[SYNTHETIC-EXAMPLE]` *"Kal morning viva exam ide, syllabus tumba baki ide, fail aagbidtino eno tumba bayam aagide."* (Kannada-English) |
| **STRESS_FRUSTRATION** | Overwhelm, exhaustion, feeling blocked, agitation | *sakagide, stuck, burnout, headache, dimaag band, tired*, ðŸ˜«, ðŸ¤¦â€â™‚ï¸ | `[SYNTHETIC-EXAMPLE]` *"Same deployment pipeline pe 4 hours se stuck hoon, error logs samajh nahi aa rahe, dimaag kharab ho gaya."* (Hindi-English) |
| **NEUTRAL** | Factual statement, schedule, routine query, matter-of-fact | *timings, update, date, schedule, file, meeting, location* | `[SYNTHETIC-EXAMPLE]` *"Tomorrow morning 9:30 AM ge lab session start aagatte, attend maadi."* (Kannada-English) |

### 2.2 Boundary & Disambiguation Rules

#### Anger vs. Stress/Frustration
- **Target of Emotion:**
  - If the emotion is directed at an **agent, person, service, or institution** with hostile or accusatory language, label **`ANGER`**.
  - If the emotion is directed at a **circumstance, technical obstacle, fatigue, or cognitive overwhelm** without interpersonal hostility, label **`STRESS_FRUSTRATION`**.
  - **Co-occurrence:** If an individual is exasperated by a technical failure AND expresses fury at the support staff, label both: `["ANGER", "STRESS_FRUSTRATION"]`.

#### Joy + Sadness (Bittersweet Sentiment)
- Messages describing graduation, relocation, or parting frequently blend accomplishment with sorrow:
  - `[SYNTHETIC-EXAMPLE]` *"College life mugithu, farewell day tumba enjoy madidvi but friends na miss madtini."*
  - **Annotation:** `["JOY", "SADNESS"]`.

#### Sarcastic & Ironic Messages
- Indian social discourse heavily utilizes sarcastic compliments to express scorn:
  - `[SYNTHETIC-EXAMPLE]` *"Wah bhai, kya zabardast feature banaya hai, live hote hi pura backend crash ho gaya! Great job!"*
  - **Rule:** Sarcasm must be annotated according to the **underlying affective intention**, NOT literal surface words.
  - **Annotation:** `["ANGER", "STRESS_FRUSTRATION"]` (NOT `JOY`).

---

## 3. Task 2: Intent Classification (Single-Label)

Every utterance must be assigned **exactly one primary intent**. If an utterance exhibits competing intentions, select the overarching pragmatic objective.

### 3.1 Taxonomy & Decision Trees

| Intent ID | Communicative Goal | Distinguishing Feature | Illustrative Example `[SYNTHETIC-EXAMPLE]` |
| :--- | :--- | :--- | :--- |
| **SEEKING_HELP** | Requests assistance, troubleshooting, or problem resolution | Explicit request for a fix or diagnostic guidance | `[SYNTHETIC-EXAMPLE]` *"Docker container start aagtilla, permission error barta ide, how to fix this please help maadi?"* |
| **SEEKING_MOTIVATION** | Seeks emotional reassurance, encouragement, or moral support | Asks for advice to overcome psychological doubt, fear, or burnout | `[SYNTHETIC-EXAMPLE]` *"Career transition pe bohot self-doubt aa raha hai, please give some guidance yaar."* |
| **VENTING** | Cathartic expression of distress, grievance, or annoyance | Complains about situation without asking for or expecting an actionable fix | `[SYNTHETIC-EXAMPLE]` *"Silk Board signal traffic itna ganda hai ki daily 3 ghante waste ho jaate hain zindagi ke."* |
| **ASKING_INFORMATION** | Inquires about objective facts, schedules, logistics, or data | Factual inquiry; answers are informational rather than procedural fixes | `[SYNTHETIC-EXAMPLE]` *"Next batch machine learning classes yavaga start aagatte? Any schedule link ideya?"* |
| **MAKING_REQUEST** | Directs the listener to perform a concrete action or favor | Direct command, procedural directive, or request for assets | `[SYNTHETIC-EXAMPLE]` *"Project documentation draft share maadi, review maadi approval kodtini."* |
| **GRATITUDE** | Expresses thanks, appreciation, or acknowledges support | Polite acknowledgement of assistance or kindness | `[SYNTHETIC-EXAMPLE]` *"Thumba dhanyavada brother, ninna advice inda interview crack aaytu!"* |
| **UNRESOLVED_AMBIGUOUS** | Indeterminate, incomplete, or conversational filler | Lacks sufficient context, fragmented syntax, or purely phatic speech | `[SYNTHETIC-EXAMPLE]` *"Hmm... haan dekhte hain kal."* |

### 3.2 Intent Boundary Rules

#### Venting vs. Seeking Help
- **Venting:** *"Metro daily late aagutte, full crowd, jeevana sakagide!"* $\rightarrow$ The user is venting frustration about the transit system; they are not asking the reader to fix the train.
- **Seeking Help:** *"Metro ticket machine money deduct aaytu but token barle illa, whom should I contact now?"* $\rightarrow$ The user has a concrete problem and seeks actionable assistance.

#### Making Request vs. Asking Information
- **Asking Information:** *"Kannada keyboard enable madoke settings yelli ide?"* (Inquiring about where an option resides).
- **Making Request:** *"Please enable my account access immediately."* (Direct directive to execute an action).

#### Insufficient Context Protocol (`UNRESOLVED_AMBIGUOUS`)
- Short messages such as *"Ok bro"*, *"Sari"*, *"Haan dekho"*, or fragmented strings lacking predicate context should be annotated as **`UNRESOLVED_AMBIGUOUS`**.
- Such records are preserved with an audit flag and quarantined from single-label classifier evaluation splits.

---

## 4. Task 3: Token-Level Language Identification (Sequence Tagging)

Every white-space token must be tagged with exactly one language identification label matching its token boundaries (`start_char`, `end_char`).

### 4.1 Tag Vocabulary
- **`KN`**: Kannada token (in native Kannada script or Romanized Latin transliteration).
- **`HI`**: Hindi token (in Devanagari script or Romanized Latin transliteration).
- **`EN`**: Standard English vocabulary or universal international technical terms.
- **`EMOJI`**: Any Unicode emoji glyph or composite emoji symbol.
- **`OTHER`**: Punctuation symbols, numerals, @mentions, URLs, or unidentifiable symbols.

### 4.2 Loan Word & Morphological Boundary Rules
Code-mixed Indian English frequently attaches Dravidian or Indo-Aryan case markers, plural markers, or postpositions directly to English root words.

#### Rule: Bound Morphology
1. **Inflected English Roots:** When a regional language affix or postposition is attached to an English root without whitespace, tag the entire token as the **regional language** (`KN` or `HI`).
   - `[SYNTHETIC-EXAMPLE]` *serveralli* (*server* + *-alli* [Kannada in/locative]) $\rightarrow$ **`KN`**
   - `[SYNTHETIC-EXAMPLE]` *collegige* (*college* + *-ige* [Kannada to/dative]) $\rightarrow$ **`KN`**
   - `[SYNTHETIC-EXAMPLE]` *file-ko* (*file* + *-ko* [Hindi accusative/dative]) $\rightarrow$ **`HI`**
2. **Uninflected English Roots:** When the English word appears uninflected, even if surrounded by regional words, tag it as **`EN`**.
   - `[SYNTHETIC-EXAMPLE]` *server olage* $\rightarrow$ `server` (**`EN`**), `olage` (**`KN`**)
   - `[SYNTHETIC-EXAMPLE]` *college me* $\rightarrow$ `college` (**`EN`**), `me` (**`HI`**)
3. **Common Slang and Discourse Markers:**
   - Kannada: *maga* (`KN`), *guru* (`KN`), *kano* (`KN`), *machan* (`KN`/`TA`)
   - Hindi: *yaar* (`HI`), *bhai* (`HI`), *chalo* (`HI`), *matlab* (`HI`), *arre* (`HI`)
   - English: *dude* (`EN`), *bro* (`EN`), *chill* (`EN`), *okay* (`EN`)

---

## 5. Annotator Confidence & Uncertainty Protocol

For every completed record, annotators must select a confidence rating:
- **`HIGH`**: Meaning is unambiguous, language identification is clear, and intent is well-defined.
- **`MEDIUM`**: Minor ambiguity in word boundary or dual emotion boundary, but best-fit category is chosen.
- **`LOW`**: Extreme ambiguity, heavy sarcasm without clear valence, or fragmented syntax. Annotator must provide an explanatory note in `annotator_notes`.

---

## 6. Quality Control & Inter-Annotator Agreement (IAA)

1. **Independent Dual-Annotation:** 15% to 20% of every batch is assigned blindly to both Annotator A and Annotator B.
2. **Agreement Threshold:** Annotation batches must achieve a minimum agreement standard before acceptance:
   - Intent Classification: **Cohen's Kappa $\ge 0.65$**.
   - Emotion Classification: **Mean Label-Wise Cohen's Kappa $\ge 0.60$**; **Macro Jaccard Agreement $\ge 0.70$**.
   - Token LID: **Token Accuracy Agreement $\ge 0.90$**.
3. **Adjudication:** Records with conflicting labels in the overlap set are automatically forwarded to an Adjudication Lead for final consensus resolution.
