#!/usr/bin/env python3
"""
scripts/train_classical_starter.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Trains real Phase 4 classical baseline classifiers (TFIDFBaseline: char_wb 2-5 +
Logistic Regression) for 6-class multi-label Emotion and 6-class Intent detection
on a curated Indian code-mixed corpus (Kannada-English, Hindi-English, English,
Romanized & native scripts) combined with verified project synthetic fixtures.

Saves checkpoints to:
  baselines/checkpoints/classical/tfidf_logistic_regression_emotion.pkl
  baselines/checkpoints/classical/tfidf_logistic_regression_intent.pkl
  baselines/checkpoints/classical/metadata.json
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baselines.classical.tfidf_classifier import TFIDFBaseline
from baselines.common.data_loader import EMOTION_LABELS, INTENT_LABELS
from preprocessing.pipeline import PreprocessingPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_classical_starter")

DEFAULT_CHECKPOINT_DIR = _ROOT / "baselines" / "checkpoints" / "classical"

# Curated multilingual Indian code-mixed starter dataset covering all 6 canonical emotions
# and 6 communicative intents across Kannada-English, Hindi-English, and English.
CURATED_STARTER_RECORDS: list[dict[str, Any]] = [
    # ── JOY + GRATITUDE / VENTING ─────────────────────────────────────────────
    {"text": "Ivattu exam result banta! Super happy guru! 🎉", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Thank you so much maga, nim help inda kelasa aaytu 🙏😊", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Tumne bohot help ki bhai, dil se shukriya! ❤️🙏", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Bahut khushi ho rahi hai aaj, placement lag gayi yaar! 🎉😂", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Nange tumba khushi aagide, interview clear maadidini! 😄", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Aaj promotion mil gaya, party to banti hai bro! 😄🔥", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Really grateful for your support throughout this project, thank you! 🙏✨", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Chennagide guru ee idea, tumba thanks nimma guidance ge 😊🙏", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Yaar mazaa aa gaya aaj match jeet gaye hum log! 🤣🎉", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Super agide macha, ella olledu aagide finally 😎🎉", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Dhanyavaadagalu sir, tumba sahaya maadidri 🙏😊", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Bahut accha laga sunke, congrats mere dost! 🥰✨", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "I passed the final exam with distinction, feeling amazing today! 🎉", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Thanks a lot for sending the notes on time bhai! 👍😊", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Nimma ashirvada inda ella channagi aagide 😊❤️", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "ನನಗೆ ತುಂಬಾ ಖುಷಿ ಆಗಿದೆ ಇವತ್ತು ರಿಸಲ್ಟ್ ಬಂತು 🎉", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "आपकी मदद के लिए बहुत बहुत धन्यवाद भाई 🙏😊", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Shukriya yaar time pe samjhane ke liye, bach gaya 🙏", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Sakkath happy aagide nanu ivattu, dream job siktu 🔥😎", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "So relieved and happy that everything worked out nicely! ✨😊", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Thanks guru code fix maadikottidakke, life saver neenu 🙏", "emotions": ["JOY"], "intent": "GRATITUDE"},
    {"text": "Great news bro, aaj bohot proud feel ho raha hai ❤️🎉", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Mast lag raha hai yaar sab kuch set ho gaya finally 😎", "emotions": ["JOY"], "intent": "VENTING"},
    {"text": "Tumba thanks akka, neevu illandre aagtirlilla 🙏", "emotions": ["JOY"], "intent": "GRATITUDE"},

    # ── SADNESS ───────────────────────────────────────────────────────────────
    {"text": "Nanu matte college ge hogtini yaar tumba bejar aagide 😭", "emotions": ["SADNESS", "STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Bohot akela aur dukhi feel ho raha hai aajkal yaar 😢💔", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Mane bitbittu hogbeku andre manassige tumba kashta aagtide 😭", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Yaar sab kuch khatam sa lag raha hai, dil toot gaya 💔😞", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Feeling really low and heartbroken after hearing the news 😢", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Yaake heege aagtide nange, tumba bejar aagide guru 😞😭", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Koi samajhta hi nahi hai mujhe, bohot bura lagta hai 😢", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Friends ella bere city ge hogidare, missing everyone badly 😭💔", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Please help me feel better, I am so sad and lonely right now 😢", "emotions": ["SADNESS"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Tumba dhukha aagide maga, nanna kashta keloru yaaru illa 😞", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Aaj rona aa raha hai yaar, ghar ki bohot yaad aa rahi hai 😭", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Please motivate madi guru, fail aadmele tumba low feel aagtide 😞", "emotions": ["SADNESS", "STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Himmat toot rahi hai bhai, haar manne ka man kar raha hai 😢", "emotions": ["SADNESS"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Nanage tumba bejar aagtide please swalpa matadi guru 😞", "emotions": ["SADNESS"], "intent": "SEEKING_HELP"},
    {"text": "Everything feels empty today, I just want to cry alone 😭", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "ನನಗೆ ತುಂಬಾ ಬೇಜಾರ್ ಆಗಿದೆ ಯಾರೂ ಅರ್ಥ ಮಾಡ್ಕೋತಾ ಇಲ್ಲ 😭", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "बहुत उदास हूँ यार आज किसी से बात करने का मन नहीं 😢", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Lost my grandfather yesterday, manassige tumba novu aagide 💔😢", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Dil bhari ho gaya hai yaar, kuch bhi achha nahi lag raha 😞", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Tumba miss madthidini namma old college days na 😢", "emotions": ["SADNESS"], "intent": "VENTING"},
    {"text": "Bhai koi motivation do yaar, rejection ke baad bohot sad hoon 😞", "emotions": ["SADNESS"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Olage tumba novu ide aadre yaarigu helakke aagthilla 😭", "emotions": ["SADNESS"], "intent": "VENTING"},

    # ── ANGER ─────────────────────────────────────────────────────────────────
    {"text": "Traffic itna worst hai, roz 2 ghante phas ke dimag fat jata hai! 😡", "emotions": ["ANGER", "STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Yen nonsense idu guru, eshtu sala helbeku avrige kopa barutte 😡🤬", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Dimag kharab kar diya is bakwas service ne, bilkul bekaar hai! 🤬", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Yaar ye kya pagalpan hai, bina galti ke daant diya boss ne 😡", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Thumba kopa barthide avana behavior nodi, total waste fellow 🤬", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Why do they always lie and waste everyone's time! So furious! 😡", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Bari sullu helthare ivru, nambike ne illa ee system mele 😡👎", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Had hoti hai yaar, teen ghante se wait karwa rahe hain useless log! 🤬", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Stop ignoring my messages right now and fix this bug! 😡", "emotions": ["ANGER"], "intent": "MAKING_REQUEST"},
    {"text": "Avnu nange mosha maadida guru, tumba siddu barthide 🤬😡", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Kya bakwas app hai ye baar baar crash hota rehta hai 🤦🤬", "emotions": ["ANGER", "STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "ನನಗೆ ತುಂಬಾ ಕೋಪ ಬರ್ತಿದೆ ಇವರ ಸುಳ್ಳು ಮಾತು ಕೇಳಿ 😡", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "गुस्सा आ रहा है मुझे इस बेकार सिस्टम पर, कोई काम नहीं करता 😡", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Idiot tarah behave madthidane, yakke heege madthano gottilla 😡", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Itna gussa aa raha hai ki sab kuch tod doon abhi! 🤬", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Refund kodi immediately, cheating madthidira neevu customers ge 😡", "emotions": ["ANGER"], "intent": "MAKING_REQUEST"},
    {"text": "Nonsense reply kodbedi, proper solution kodi fast! 😡", "emotions": ["ANGER"], "intent": "MAKING_REQUEST"},
    {"text": "Worst experience ever, paise barbad kar diye inhone 👎🤬", "emotions": ["ANGER"], "intent": "VENTING"},
    {"text": "Yen kathe guru nimdu, time ge work mugsollu aagolva 😡", "emotions": ["ANGER", "STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "I am sick and tired of this unfair treatment! 😡", "emotions": ["ANGER"], "intent": "VENTING"},

    # ── FEAR ──────────────────────────────────────────────────────────────────
    {"text": "Nale interview ide guru, tumba bhaya aagthide yen keltharo 😭😰", "emotions": ["FEAR", "STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Mujhe bohot darr lag raha hai yaar kal result aane wala hai 😰😨", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "What if I fail this semester? I am terrified about my future 😨", "emotions": ["FEAR", "STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Night obbane hogakke tumba hedarike aagthide guru 😰", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "Exam paper tough aayega kya bhai, bohot ghabrahat ho rahi hai 😨", "emotions": ["FEAR"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Please help madi, account hack aagide antha bhaya aagthide 😰", "emotions": ["FEAR"], "intent": "SEEKING_HELP"},
    {"text": "Heart beat tej ho rahi hai stage pe bolne se pehle, darr lag raha hai 😨", "emotions": ["FEAR"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Nange hedarike aagtide appa baythare antha 😭😰", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "I am scared that the surgery might go wrong, please pray 😨🙏", "emotions": ["FEAR"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Kya hoga agar visa reject ho gaya to, bohot darr lag raha hai 😰", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "Viva alli yen keltharo gottilla, kai kaal nadugthide bhaya inda 😨", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "ನನಗೆ ತುಂಬಾ ಭಯ ಆಗ್ತಿದೆ ನಾಳೆ ಪರೀಕ್ಷೆ ಹೇಗೆ ಬರೆಯೋದು 😨", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "मुझे बहुत डर लग रहा है कि कहीं मेरा चयन न रुके 😰", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "Police case aagutte antha tumba bhaya aagtide please help madi guru 😰", "emotions": ["FEAR"], "intent": "SEEKING_HELP"},
    {"text": "Darr ke maare neend nahi aa rahi kal presentation hai bhai 😨", "emotions": ["FEAR", "STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Scared of losing my job during these layoffs, any advice? 😰", "emotions": ["FEAR"], "intent": "SEEKING_HELP"},
    {"text": "Medical report en barutto antha bhaya aagtide guru 😭", "emotions": ["FEAR"], "intent": "VENTING"},
    {"text": "Bahut panic ho raha hai server crash ho gaya production pe 😨", "emotions": ["FEAR", "STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Hedarike agthide maga please jothege baa 😢😰", "emotions": ["FEAR"], "intent": "MAKING_REQUEST"},

    # ── STRESS_FRUSTRATION ────────────────────────────────────────────────────
    {"text": "En maadbeku gottagtha illa, please help madi guru 😭", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Kal subah deadline hai aur code bilkul nahi chal raha, help kardo bhai! 😭", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Office work pressure tumba jasti aagide, thale novu barthide 😩", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Bahut thak gaya hoon roz roz ke assignments aur stress se yaar 😞", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Overwhelmed with back to back exams and zero sleep this week 😩", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Build fail aagtane ide 3 hours inda, yen error antha please debug madi 🙏", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Samajh nahi aa raha kya karun, dimag kaam karna band kar raha hai 😭", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Motivate madi guru, study madakke energy ne sigthilla tumba tired 😭", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Yaar motivate kardo thoda, bohot burnout feel ho raha hai 😩", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Deadline hattira ide aadre server work aagthilla, tumba tension 😭", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Kuch motivate karo bhai, itne pressure mein padhai nahi ho rahi", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Cannot focus anymore, too much workload and frustration right now!", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "ತುಂಬಾ ಟೆನ್ಷನ್ ಆಗ್ತಿದೆ ದಯವಿಟ್ಟು ಸಹಾಯ ಮಾಡಿ 😭", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "काम का बहुत तनाव है दिमाग काम नहीं कर रहा है 😭", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Laptop hang aagtane ide submission time alli, yen madli guru 🤦", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Nidde ne barthilla tension inda, please guide madi heg prepare aagodu", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Stuck on this Python traceback for two hours, please help me fix it", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "How do I stay motivated when everything feels so exhausting?", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Maga please swalpa encouragement kodi, interview tension alli idini", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Frustrated with constant network disconnects during online test! 🙄", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Paise aur job ki tension ne pareshan kar rakha hai bhai", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},
    {"text": "Nange work life balance manage madakke aagthilla tumba stress", "emotions": ["STRESS_FRUSTRATION"], "intent": "VENTING"},

    # ── NEUTRAL + ASKING_INFORMATION / MAKING_REQUEST ─────────────────────────
    {"text": "Naale 10 am ge project meeting scheduled aagide.", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Bhai mujhe notes send kardo on email or message please.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "Kal class kitne baje start hogi zara bata dena?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "College bus estu gante ge barutte guru?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Please forward that PDF document to the team group.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "Nanu matte college ge hogtini next week schedule nodbeku", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Maga nanna laptop charger naale office ge thandukodu please.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "Bhai ye form submit karne ki last date kya hai?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Could you share the link for tomorrow's meeting agenda?", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "What time does the library open on Saturday morning?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Yava room number alli lab exam nadeyutte heli?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Zara ye file review karke bhej do shaam tak.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "Swalpa water bottle pass madi guru.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "Where is the seminar hall located inside the main block?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Sir exam syllabus ge chapter 4 include aagidya?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Kripya mujhe kal ki meeting ka link bhej dijiye.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "ನಾಳೆ ತರಗತಿ ಎಷ್ಟು ಗಂಟೆಗೆ ಶುರುವಾಗುತ್ತದೆ ತಿಳಿಸಿ", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "दफ़्तर की बैठक कल कितने बजे शुरू होगी बताइए", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Please update the spreadsheet with today's attendance count.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},
    {"text": "Neevu bengaluru ge yavaga wapas barthira?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Bhai train ticket book karne ka process kya hai?", "emotions": ["NEUTRAL"], "intent": "ASKING_INFORMATION"},
    {"text": "Group alli photo upload madi macha please.", "emotions": ["NEUTRAL"], "intent": "MAKING_REQUEST"},

    # ── Additional SEEKING_HELP & SEEKING_MOTIVATION balances ─────────────────
    {"text": "How can I fix this CORS issue in FastAPI? Need quick help please.", "emotions": ["NEUTRAL"], "intent": "SEEKING_HELP"},
    {"text": "Guru ee database connection error barthide swalpa help madi.", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Bhai laptop boot nahi ho raha kya karun, madad kardo please!", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
    {"text": "Please suggest how to prepare for system design in one week.", "emotions": ["NEUTRAL"], "intent": "SEEKING_HELP"},
    {"text": "Keep going bhai, har fail ke baad hi success milti hai, motivate me too!", "emotions": ["SADNESS"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Nange study madakke motivation sigthilla, give some positive tips guru.", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Feeling like giving up on my startup, need some encouragement today.", "emotions": ["SADNESS", "STRESS_FRUSTRATION"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Aap log motivate karte ho tabhi himmat aati hai aage badhne ki.", "emotions": ["JOY"], "intent": "SEEKING_MOTIVATION"},
    {"text": "Can someone guide me through setting up this Python environment?", "emotions": ["NEUTRAL"], "intent": "SEEKING_HELP"},
    {"text": "Maga backend run aagthilla, error trace nodi help madi please.", "emotions": ["STRESS_FRUSTRATION"], "intent": "SEEKING_HELP"},
]


def _load_records_with_fixtures() -> list[dict[str, Any]]:
    records = list(CURATED_STARTER_RECORDS)
    fixture_path = _ROOT / "tests" / "fixtures" / "synthetic_samples.jsonl"
    if fixture_path.exists():
        with fixture_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("intent_label") == "UNRESOLVED_AMBIGUOUS":
                    continue
                em = [e for e in rec.get("emotion_labels", []) if e in EMOTION_LABELS]
                intent = rec.get("intent_label")
                if em and intent in INTENT_LABELS:
                    records.append({
                        "text": rec["original_text"],
                        "emotions": em,
                        "intent": intent,
                    })
    return records


def train_and_save(output_dir: Path = DEFAULT_CHECKPOINT_DIR) -> dict[str, Any]:
    """Train starter TFIDFBaseline emotion & intent models and save to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = PreprocessingPipeline(confidence_threshold=0.65)
    raw_records = _load_records_with_fixtures()

    texts: list[str] = []
    em_lists: list[list[str]] = []
    intents: list[str] = []

    for rec in raw_records:
        norm = pipeline.process(rec["text"]).normalized_text or rec["text"].lower()
        texts.append(norm)
        em_lists.append(rec["emotions"])
        intents.append(rec["intent"])

    mlb = MultiLabelBinarizer(classes=EMOTION_LABELS)
    Y_em = mlb.fit_transform(em_lists)

    # Hold-out validation check before final fit on full corpus
    idx = np.arange(len(texts))
    tr_idx, va_idx = train_test_split(idx, test_size=0.20, random_state=42, stratify=intents)
    X_tr = [texts[i] for i in tr_idx]
    X_va = [texts[i] for i in va_idx]

    cfg_override = {
        "vectorizer": {
            "analyzer": "char_wb",
            "ngram_range": [2, 5],
            "sublinear_tf": True,
            "max_features": 200000,
            "min_df": 1,
            "strip_accents": None,
        },
        "classifiers": [
            {
                "name": "logistic_regression",
                "params": {
                    "C": 4.0,
                    "max_iter": 1000,
                    "solver": "lbfgs",
                    "class_weight": "balanced",
                },
            }
        ],
    }

    val_em = TFIDFBaseline("logistic_regression", config_override=cfg_override).fit(
        X_tr, Y_em[tr_idx], task="emotion", label_names=EMOTION_LABELS
    )
    em_probs_va = val_em.predict_proba(X_va)
    # Use top-score + threshold 0.50 for balanced multi-label OvR evaluation
    em_pred_va = (em_probs_va >= 0.50).astype(int)
    for row_i in range(len(em_pred_va)):
        if em_pred_va[row_i].sum() == 0:
            em_pred_va[row_i, int(np.argmax(em_probs_va[row_i]))] = 1
    em_macro_f1 = float(f1_score(Y_em[va_idx], em_pred_va, average="macro", zero_division=0))

    val_int = TFIDFBaseline("logistic_regression", config_override=cfg_override).fit(
        X_tr, [intents[i] for i in tr_idx], task="intent", label_names=INTENT_LABELS
    )
    int_pred_va = val_int.predict(X_va)
    int_true_va = [intents[i] for i in va_idx]
    int_macro_f1 = float(f1_score(int_true_va, int_pred_va, average="macro", zero_division=0))
    int_acc = float(accuracy_score(int_true_va, int_pred_va))

    # Fit final production starter classifiers on all curated + fixture examples
    full_em = TFIDFBaseline("logistic_regression", config_override=cfg_override).fit(
        texts, Y_em, task="emotion", label_names=EMOTION_LABELS
    )
    full_int = TFIDFBaseline("logistic_regression", config_override=cfg_override).fit(
        texts, intents, task="intent", label_names=INTENT_LABELS
    )

    em_path = full_em.save(output_dir)
    int_path = full_int.save(output_dir)

    meta = {
        "model_tier": "classical_baseline",
        "model_name": "TFIDFBaseline (char_wb 2-5 + LogisticRegression)",
        "num_training_examples": len(texts),
        "emotion_labels": EMOTION_LABELS,
        "intent_labels": INTENT_LABELS,
        "validation_split_metrics": {
            "val_size": len(va_idx),
            "emotion_macro_f1": round(em_macro_f1, 4),
            "intent_macro_f1": round(int_macro_f1, 4),
            "intent_accuracy": round(int_acc, 4),
        },
        "checkpoints": {
            "emotion": em_path.name,
            "intent": int_path.name,
        },
        "data_provenance": "curated_codemixed_starter + tests/fixtures/synthetic_samples.jsonl",
    }
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "Trained TFIDFBaseline starter checkpoints -> %s (Val Emotion F1=%.3f, Intent F1=%.3f, Intent Acc=%.3f)",
        output_dir,
        em_macro_f1,
        int_macro_f1,
        int_acc,
    )
    return meta


if __name__ == "__main__":
    summary = train_and_save()
    print(json.dumps(summary, indent=2))
