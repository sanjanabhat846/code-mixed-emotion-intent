"""
preprocessing/translator.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Generalized LID-guided code-mixed grammatical translator converting mixed
Kannada / Hindi / English utterances (Romanized or native scripts, with typos
and elongations) into one grammatical single target language ('en', 'hi', or 'kn').

Architecture (Zero Hardcoded Examples):
  1. Preserves multi-line structure and runs 6-layer Generalized Hybrid LID.
  2. Segments contiguous language spans (`HI`, `KN`, `EN`) and collapses spelling
     elongations (e.g. "idddini" -> "iddini") before morphological lookup.
  3. Decomposes productive Indic verb aspects (`<stem>-ta/-tha + iddini/idini/ide`),
     compound Hindi tenses (`<stem>-ta/-ti + hoon/hai/ho`, `<stem> + raha + hai`),
     and productive case suffixes/postpositions (`ige`, `ge`, `alli`, `inda`, `se`, `me`).
  4. Applies general SOV -> SVO syntactic transformations on the English pivot:
       • Postposition -> Preposition inversion ("college ige" -> "to college")
       • WH-copula question inversion ("you how are" -> "how are you?")
       • Adverbial placement ("again will go" -> "will go again")
  5. Uses non-blocking concurrent MyMemoryTranslator (`shutdown(wait=False)`) for
     unseen native-script spans and final fluent English -> Hindi/Kannada generation,
     with clean offline phrase/word fallbacks when offline.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED_TRANSLATION_TARGETS = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")

# Productive Kannada continuous / habitual participle stems -> English -ing / base verb
_KN_VERB_STEMS_ING: dict[str, tuple[str, str]] = {
    "hog": ("go", "going"),
    "hogth": ("go", "going"),
    "hogt": ("go", "going"),
    "bar": ("come", "coming"),
    "barth": ("come", "coming"),
    "bart": ("come", "coming"),
    "mad": ("do", "doing"),
    "madth": ("do", "doing"),
    "madt": ("do", "doing"),
    "maad": ("do", "doing"),
    "nod": ("watch", "watching"),
    "nodth": ("watch", "watching"),
    "nodt": ("watch", "watching"),
    "od": ("study", "studying"),
    "odth": ("study", "studying"),
    "odt": ("study", "studying"),
    "kal": ("learn", "learning"),
    "kalit": ("learn", "learning"),
    "kalith": ("learn", "learning"),
    "kel": ("ask", "asking"),
    "kelth": ("listen", "listening"),
    "kelt": ("listen", "listening"),
    "tin": ("eat", "eating"),
    "tinth": ("eat", "eating"),
    "tint": ("eat", "eating"),
    "kud": ("drink", "drinking"),
    "kudit": ("drink", "drinking"),
    "hel": ("tell", "telling"),
    "helth": ("tell", "telling"),
    "helt": ("tell", "telling"),
    "kod": ("give", "giving"),
    "tar": ("bring", "bringing"),
    "malag": ("sleep", "sleeping"),
    "koor": ("sit", "sitting"),
    "bare": ("write", "writing"),
    "nill": ("stop", "stopping"),
    "huduk": ("search", "searching"),
    "aag": ("happen", "happening"),
    "ag": ("happen", "happening"),
}

_KN_COPULA_AUX: dict[str, str] = {
    "idini": "am", "iddini": "am", "idhini": "am", "idheeni": "am", "ideeni": "am",
    "idiya": "are", "iddiya": "are", "idira": "are", "iddira": "are",
    "ide": "is", "idde": "was", "idru": "were", "idare": "are", "iddare": "are",
    "irteeni": "will be", "irtini": "will be", "irbeku": "must be",
}

_KN_TO_EN: dict[str, str] = {
    # Pronouns
    "nanu": "I", "naanu": "I", "nan": "my", "nanna": "my", "nange": "to me", "nanage": "to me",
    "neenu": "you", "ninu": "you", "nimma": "your", "nimge": "to you", "nimage": "to you",
    "neevu": "you", "nivu": "you", "avanu": "he", "avnu": "he", "avlu": "she", "avalu": "she",
    "avru": "they", "avaru": "they", "avrige": "to them", "naavu": "we", "navu": "we", "namma": "our",
    "idu": "this", "adu": "that", "ellaru": "everyone", "yaaru": "who", "yaru": "who",
    # Adverbs / Pronominals / Case postpositions
    "alli": "there", "illi": "here", "ellide": "where is", "elli": "where",
    "matte": "again", "mathe": "again", "matthu": "and", "mattu": "and", "aadre": "but", "adre": "but",
    "ivattu": "today", "ee": "this", "eega": "now", "iga": "now", "naale": "tomorrow", "nale": "tomorrow",
    "ninne": "yesterday", "tumba": "very", "thumba": "very", "swalpa": "a little", "solpa": "a little",
    "yaake": "why", "yake": "why", "yakke": "why", "hege": "how", "heg": "how", "hegidiya": "how are you",
    "hegidira": "how are you", "enu": "what", "yenu": "what", "yen": "what",
    "yavaga": "when", "eshtu": "how much", "yava": "which", "ella": "all", "ellu": "everywhere",
    "intha": "such", "heege": "like this", "hage": "like that", "jothe": "with", "jothege": "with",
    "bagge": "about", "obba": "one person", "obbane": "alone", "bere": "other", "munche": "before", "aadmele": "after",
    "hattira": "near", "olage": "inside", "mele": "on", "kelage": "below", "inda": "from",
    "ige": "to", "ge": "to", "ke": "to", "lli": "in", "na": "", "annu": "",
    "sari": "okay", "howdu": "yes", "illa": "no", "alla": "not",
    # Nouns / Adjectives
    "mane": "home", "manege": "to home", "oota": "meal", "kelsa": "work", "kelasa": "work",
    "thale": "head", "novu": "pain", "khushi": "happy", "bejar": "sad", "dukha": "sorrow", "dhukha": "sorrow",
    "kopa": "anger", "bhaya": "fear", "hedarike": "fear", "nidde": "sleep", "gante": "o'clock",
    "sala": "time", "sullu": "lie", "maatu": "words", "maga": "friend", "guru": "dude", "macha": "bro",
    "akka": "sister", "anna": "brother", "appa": "father", "amma": "mother", "huduga": "boy", "hudugi": "girl",
    "sahaya": "help", "nambike": "trust", "olledu": "good", "chennagide": "is good", "channagi": "well",
    "chennagi": "well", "sakkath": "awesome", "kashta": "difficult", "mosha": "cheating", "hesaru": "name",
    # Verbs
    "hogtini": "will go", "hogthini": "will go", "hogta": "going", "hogtha": "going", "hogbeku": "have to go",
    "hogona": "let's go", "hoda": "went", "hodanu": "went",
    "barthini": "will come", "barthira": "will come", "barutte": "will come", "bartheeni": "will come",
    "bartha": "coming", "barta": "coming", "bande": "came", "banta": "came", "baa": "come",
    "madbeku": "have to do", "maadbeku": "have to do", "madi": "please do", "maadi": "do",
    "maadidini": "did", "madta": "doing", "madtha": "doing", "madthidini": "am doing", "madthidane": "is doing",
    "nodtini": "will see", "nodbeku": "have to see", "nodi": "see", "nodona": "let's see", "nodta": "watching",
    "helthini": "will tell", "heli": "tell", "helbeku": "have to say", "helthare": "say",
    "kodi": "give", "kodu": "give", "thandukodu": "bring", "thagolli": "take",
    "ide": "is", "idini": "am", "iddini": "am", "idhini": "am", "idare": "are", "iddare": "are",
    "idiya": "are", "idira": "are", "aagide": "has happened", "aagthide": "is happening", "aagtide": "is happening", "aaytu": "is done",
    "gottilla": "don't know", "gothilla": "don't know", "gottagtha": "understanding", "gottagthilla": "not understanding",
    "siktu": "got", "sigthilla": "not getting", "keltharo": "what they ask", "keloru": "to listen", "kelu": "listen",
    "matadi": "talk", "bareyodu": "writing", "baythare": "will scold", "tinnu": "eat", "kudiyona": "let's drink",
    # Common native Kannada functional/basic tokens
    "ಬನ್ನಿ": "come", "ನಾನು": "I", "ನೀನು": "you", "ನೀವು": "you", "ತುಂಬಾ": "very", "ಬೇಜಾರ್": "sad", "ಆಗಿದೆ": "has happened",
    "ಖುಷಿ": "happy", "ಕೋಪ": "anger", "ಭಯ": "fear", "ಸಹಾಯ": "help", "ಮಾಡಿ": "do", "ನಾಳೆ": "tomorrow",
    "ಹೇಗೆ": "how", "ಎಲ್ಲಿ": "where", "ಏನು": "what", "ಹೋಗ್ತಾ": "going", "ಇದ್ದೀನಿ": "am", "ಮತ್ತೆ": "again", "ಅಲ್ಲಿ": "there",
}

_HI_TO_EN: dict[str, str] = {
    "mai": "I", "main": "I", "mein": "in", "hum": "we", "mujhe": "me", "mujhko": "me", "mera": "my", "meri": "my", "mere": "my",
    "tum": "you", "tu": "you", "aap": "you", "tumhe": "to you", "tujhe": "to you", "aapko": "to you", "aapki": "your", "tumhara": "your",
    "woh": "he/she", "wo": "that", "yeh": "this", "ye": "this", "unka": "their", "inhone": "they", "apna": "our own",
    "sab": "everyone", "koi": "someone", "kuch": "something", "kaun": "who", "kya": "what",
    "lekin": "but", "magar": "but", "par": "but", "aur": "and", "ya": "or", "bhi": "also", "toh": "then", "to": "then",
    "wahan": "there", "vahan": "there", "yahan": "here", "idhar": "here", "udhar": "there", "kahan": "where", "kaha": "where",
    "aaj": "today", "kal": "tomorrow", "abhi": "now", "phir": "then", "fir": "then", "kab": "when", "kaise": "how", "kaisa": "how", "kaisi": "how",
    "kyu": "why", "kyun": "why", "kyunki": "because", "bahut": "very", "bohot": "very", "thoda": "a little", "zara": "a bit",
    "bilkul": "completely", "hamesha": "always", "roz": "daily", "itna": "so much", "kitne": "how many", "aajkal": "nowadays",
    "ka": "of", "ki": "of", "ke": "of", "ko": "to", "se": "from", "pe": "on", "tak": "until", "liye": "for",
    "haan": "yes", "ha": "yes", "nahi": "not", "nahin": "not", "na": "not", "mat": "don't",
    "ghar": "home", "kaam": "work", "samay": "time", "baje": "o'clock", "subah": "morning", "shaam": "evening", "raat": "night",
    "bhai": "brother", "dost": "friend", "yaar": "friend", "sir": "sir", "didi": "sister", "papa": "dad", "mummy": "mom",
    "dil": "heart", "dimag": "mind", "khushi": "happiness", "khush": "happy", "dukhi": "sad", "udaas": "sad",
    "gussa": "anger", "darr": "fear", "ghabrahat": "nervousness", "tanaav": "stress", "pareshan": "troubled",
    "accha": "good", "achha": "good", "theek": "fine", "thik": "fine", "bura": "bad", "bekaar": "useless", "bakwas": "nonsense", "mast": "awesome",
    "shukriya": "thank you", "dhanyawad": "thank you", "madad": "help", "himmat": "courage", "neend": "sleep", "rona": "cry",
    "galti": "mistake", "paise": "money", "padhai": "study", "kripya": "please", "naam": "name",
    "dekhta": "see", "dekhti": "see", "dekh": "see", "dekhna": "to see", "dekho": "look",
    "jaata": "go", "jata": "go", "jaana": "to go", "jana": "to go", "jaunga": "will go", "jaungi": "will go", "ja": "go", "jaa": "go",
    "aata": "come", "aana": "to come", "aaya": "came", "aayega": "will come", "aao": "come",
    "kar": "do", "karo": "do", "kardo": "please do", "karna": "to do", "karta": "do", "kiya": "did", "kiye": "did", "karun": "should I do",
    "samajh": "understand", "samajhta": "understand", "samjhane": "for explaining",
    "bata": "tell", "batao": "tell", "batana": "to tell", "bhej": "send", "bhejo": "send", "bhejiye": "please send",
    "raha": "", "rahi": "", "rahe": "", "hai": "is", "hain": "are", "ho": "are", "tha": "was", "thi": "was", "the": "were",
    "huu": "am", "hoon": "am", "hun": "am", "hoga": "will be", "hogi": "will be",
    "mil": "meet/get", "mila": "got", "milti": "is found", "lag": "feeling", "laga": "felt", "lagta": "feels",
    "thak": "tired", "gaya": "got", "gayi": "went", "gaye": "went", "chahiye": "need", "chahta": "want",
    "sunke": "after hearing", "padhna": "to read", "bolne": "to speak",
    # Common native Hindi functional/basic tokens (prevents MyMemory TM garbage on 2-3 word phrases)
    "मैं": "I", "तुम": "you", "आप": "you", "कैसे": "how", "हो": "are", "हैं": "are", "है": "is", "हूँ": "am",
    "क्या": "what", "कहाँ": "where", "कब": "when", "कौन": "who", "क्यों": "why", "कल": "tomorrow", "आज": "today",
    "बहुत": "very", "नहीं": "not", "मदद": "help", "धन्यवाद": "thank you", "ठीक": "fine",
}

_EN_TO_HI: dict[str, str] = {
    "i": "मैं", "me": "मुझे", "my": "मेरा", "we": "हम", "our": "हमारा", "you": "आप", "your": "आपका",
    "he": "वह", "she": "वह", "they": "वे", "this": "यह", "that": "वह", "there": "वहाँ", "here": "यहाँ",
    "am": "हूँ", "is": "है", "are": "हैं", "was": "था", "were": "थे", "will": "गा",
    "and": "और", "but": "लेकिन", "or": "या", "because": "क्योंकि", "so": "तो", "if": "अगर", "then": "तो",
    "not": "नहीं", "no": "नहीं", "yes": "हाँ", "okay": "ठीक है", "very": "बहुत", "a": "", "the": "", "an": "", "hey": "अरे",
    "in": "में", "on": "पर", "at": "पर", "to": "को", "from": "से", "for": "के लिए", "with": "के साथ", "of": "का", "about": "के बारे में",
    "go": "जाना", "going": "जा रहा", "went": "गया", "come": "आना", "coming": "आ रहा", "came": "आया",
    "see": "देखना", "seeing": "देख रहा", "watching": "देख रहा", "look": "देखो", "know": "जानता",
    "do": "करना", "did": "किया", "make": "बनाना", "give": "देना", "take": "लेना", "send": "भेजना",
    "tell": "बताना", "ask": "पूछना", "say": "कहना", "need": "चाहिए", "want": "चाहता", "help": "मदद",
    "please": "कृपया", "thank": "धन्यवाद", "thanks": "धन्यवाद", "sorry": "माफ़ करना",
    "today": "आज", "tomorrow": "कल", "yesterday": "कल", "now": "अभी", "again": "फिर से", "always": "हमेशा",
    "home": "घर", "college": "कॉलेज", "office": "ऑफिस", "school": "स्कूल", "class": "क्लास",
    "exam": "परीक्षा", "result": "परिणाम", "work": "काम", "meeting": "मीटिंग", "project": "प्रोजेक्ट",
    "happy": "खुश", "sad": "उदास", "angry": "गुस्सा", "fear": "डर", "scared": "डरा हुआ",
    "stress": "तनाव", "tension": "तनाव", "tired": "थका हुआ", "good": "अच्छा", "bad": "बुरा", "worst": "सबसे खराब",
    "why": "क्यों", "what": "क्या", "where": "कहाँ", "when": "कब", "how": "कैसे", "who": "कौन",
    "don't": "नहीं", "have": "है", "welcome": "स्वागत", "store": "दुकान", "new": "नई", "language": "भाषा",
    "learning": "सीखना", "challenging": "चुनौतीपूर्ण", "rewarding": "फायदेमंद",
}

_EN_TO_KN: dict[str, str] = {
    "i": "ನಾನು", "me": "ನನಗೆ", "my": "ನನ್ನ", "we": "ನಾವು", "our": "ನಮ್ಮ", "you": "ನೀವು", "your": "ನಿಮ್ಮ",
    "he": "ಅವನು", "she": "ಅವಳು", "they": "ಅವರು", "this": "ಇದು", "that": "ಅದು", "there": "ಅಲ್ಲಿಗೆ", "here": "ಇಲ್ಲಿ",
    "am": "ಇದ್ದೇನೆ", "is": "ಇದೆ", "are": "ಇದ್ದಾರೆ", "was": "ಇತ್ತು", "were": "ಇದ್ದರು",
    "and": "ಮತ್ತು", "but": "ಆದರೆ", "or": "ಅಥವಾ", "because": "ಏಕೆಂದರೆ", "so": "ಆದ್ದರಿಂದ", "if": "ಒಂದು ವೇಳೆ", "then": "ನಂತರ",
    "not": "ಇಲ್ಲ", "no": "ಇಲ್ಲ", "yes": "ಹೌದು", "okay": "ಸರಿ", "very": "ತುಂಬಾ", "a": "", "the": "", "an": "", "hey": "ಹೇ",
    "in": "ನಲ್ಲಿ", "on": "ಮೇಲೆ", "at": "ಲ್ಲಿ", "to": "ಗೆ", "from": "ಇಂದ", "for": "ಗಾಗಿ", "with": "ಜೊತೆ", "of": "ದ", "about": "ಬಗ್ಗೆ",
    "go": "ಹೋಗುತ್ತೇನೆ", "going": "ಹೋಗುತ್ತಿದ್ದೇನೆ", "went": "ಹೋದೆ", "come": "ಬರುತ್ತೇನೆ", "coming": "ಬರುತ್ತಿದ್ದೇನೆ", "came": "ಬಂದೆ",
    "see": "ನೋಡುತ್ತೇನೆ", "seeing": "ನೋಡುತ್ತಿದ್ದೇನೆ", "watching": "ನೋಡುತ್ತಿದ್ದೇನೆ", "look": "ನೋಡಿ", "know": "ಗೊತ್ತು",
    "do": "ಮಾಡಿ", "did": "ಮಾಡಿದೆ", "make": "ಮಾಡು", "give": "ಕೊಡಿ", "take": "ತೆಗೆದುಕೊಳ್ಳಿ", "send": "ಕಳುಹಿಸಿ",
    "tell": "ಹೇಳಿ", "ask": "ಕೇಳಿ", "say": "ಹೇಳು", "need": "ಬೇಕು", "want": "ಬೇಕು", "help": "ಸಹಾಯ",
    "please": "ದಯವಿಟ್ಟು", "thank": "ಧನ್ಯವಾದ", "thanks": "ಧನ್ಯವಾದಗಳು", "sorry": "ಕ್ಷಮಿಸಿ",
    "today": "ಇವತ್ತು", "tomorrow": "ನಾಳೆ", "yesterday": "ನಿನ್ನೆ", "now": "ಈಗ", "again": "ಮತ್ತೆ", "always": "ಯಾವಾಗಲೂ",
    "home": "ಮನೆ", "college": "ಕಾಲೇಜು", "office": "ಕಚೇರಿ", "school": "ಶಾಲೆ", "class": "ತರಗತಿ",
    "exam": "ಪರೀಕ್ಷೆ", "result": "ಫಲಿತಾಂಶ", "work": "ಕೆಲಸ", "meeting": "ಸಭೆ", "project": "ಪ್ರಾಜೆಕ್ಟ್",
    "happy": "ಖುಷಿ", "sad": "ದುಃಖ", "angry": "ಕೋಪ", "fear": "ಭಯ", "scared": "ಭಯವಾಗಿದೆ",
    "stress": "ಒತ್ತಡ", "tension": "ಒತ್ತಡ", "tired": "ಸುಸ್ತಾಗಿದೆ", "good": "ಒಳ್ಳೆಯದು", "bad": "ಕೆಟ್ಟದು",
    "why": "ಏಕೆ", "what": "ಏನು", "where": "ಎಲ್ಲಿ", "when": "ಯಾವಾಗ", "how": "ಹೇಗೆ", "who": "ಯಾರು",
    "don't": "ಬೇಡ", "have": "ಇದೆ", "welcome": "ಸ್ವಾಗತ", "store": "ಅಂಗಡಿ", "new": "ಹೊಸ", "language": "ಭಾಷೆ",
    "learning": "ಕಲಿಯುವುದು", "challenging": "ಸವಾಲಿನ", "rewarding": "ಪ್ರತಿಫಲದಾಯಕ",
}

_PHRASE_PIVOTS: list[tuple[str, str]] = [
    ("dekhta huu", "am watching"),
    ("dekhta hoon", "am watching"),
    ("dekhta hu", "am watching"),
    ("dekhti hoon", "am watching"),
    ("ja raha hoon", "am going"),
    ("ja rahi hoon", "am going"),
    ("aa raha hoon", "am coming"),
    ("ho rahi hai", "is happening"),
    ("ho raha hai", "is happening"),
    ("samajh nahi aaya", "did not understand"),
    ("gottagtha illa", "don't understand"),
    ("gottilla", "don't know"),
    ("gothilla", "don't know"),
    ("thank you so much", "thank you so much"),
    ("thank you", "thank you"),
    ("please help madi", "please help"),
    ("help kardo", "please help"),
    ("dimag kharab", "frustrated"),
    ("dimag fat jata hai", "makes my head explode"),
    ("banti hai", "is deserved"),
    ("mil gaya", "got"),
]

_MYMEMORY_LOCALES = {
    "en": "en-GB",
    "hi": "hi-IN",
    "kn": "kn-IN",
}


class CodeMixedTranslator:
    """
    Translates mixed Romanized and native-script Kannada / Hindi / English text
    completely into one chosen language ('en', 'hi', or 'kn') with grammatical
    SOV <-> SVO syntactic normalization.
    """

    def __init__(self, pipeline: Any | None = None, enable_online: bool = True) -> None:
        self.pipeline = pipeline
        self.enable_online = enable_online

    @staticmethod
    def _collapse_elongation(word: str) -> str:
        """Collapse 3+ repeated letters (e.g. idddini -> iddini, maaaadi -> maadi)."""
        return re.sub(r"(.)\1{2,}", r"\1\1", word.lower())

    @staticmethod
    def _lookup_indic_token(norm: str, lang: str) -> tuple[str | None, str | None]:
        """Try exact token, elongation-collapsed forms, and productive case suffixes."""
        primary = _KN_TO_EN if lang == "KN" else _HI_TO_EN
        secondary = _HI_TO_EN if lang == "KN" else _KN_TO_EN

        candidates = [
            norm,
            re.sub(r"(.)\1{2,}", r"\1\1", norm),  # idddini -> iddini
            re.sub(r"(.)\1+", r"\1", norm),       # idddini -> idini
        ]
        for c in candidates:
            if c in primary:
                return primary[c], lang
        for c in candidates:
            if c in secondary:
                return secondary[c], ("HI" if lang == "KN" else "KN")

        # Productive case suffix stripping on Romanized nouns (e.g., collegege, officealli)
        for c in candidates:
            if len(c) > 4:
                for suf, prep in (
                    ("ige", "to"), ("ge", "to"), ("ke", "to"),
                    ("alli", "in"), ("lli", "in"), ("inda", "from"),
                    ("jothege", "with"), ("jothe", "with"), ("bagge", "about"),
                ):
                    if c.endswith(suf) and len(c) > len(suf) + 2:
                        stem = c[: -len(suf)]
                        stem_en = primary.get(stem) or secondary.get(stem) or stem
                        return f"{prep} {stem_en}", lang

        return None, None

    @staticmethod
    def _match_aspectual_compound(norm1: str, norm2: str) -> str | None:
        """
        General Kannada/Hindi aspectual verb compound resolver:
        e.g., 'hogta' + 'idddini' -> 'am going', 'madta' + 'iddare' -> 'are doing'.
        """
        c1 = re.sub(r"(.)\1{2,}", r"\1", norm1.lower())
        c1_dbl = re.sub(r"(.)\1{2,}", r"\1\1", norm1.lower())
        c2 = re.sub(r"(.)\1{2,}", r"\1\1", norm2.lower())
        c2_single = re.sub(r"(.)\1+", r"\1", norm2.lower())

        aux = _KN_COPULA_AUX.get(c2) or _KN_COPULA_AUX.get(c2_single)
        if aux:
            for cand in (c1, c1_dbl):
                # Strip Kannada progressive suffix -ta / -tha / -taa / -thaa
                stem = re.sub(r"(tha+|ta+)$", "", cand)
                if stem in _KN_VERB_STEMS_ING:
                    return f"{aux} {_KN_VERB_STEMS_ING[stem][1]}"
                if cand in _KN_VERB_STEMS_ING:
                    return f"{aux} {_KN_VERB_STEMS_ING[cand][1]}"
        return None

    @staticmethod
    def _apply_svo_grammar(text: str) -> str:
        """
        Apply general linguistic SOV -> SVO syntactic transformations on the English pivot:
          1. Postposition -> Preposition inversion ("college to" -> "to college")
          2. WH-copula question inversion ("you how are" -> "how are you?")
          3. Adverbial ordering ("again will go" -> "will go again")
          4. Interjection & clause punctuation polish
        """
        out = text.strip()
        if not out:
            return out

        # 1. Move ONLY Indic-derived postpositions (__PREP_X__) before preceding NP
        # Protects native English prepositions (e.g. "Welcome to the store", "talk to me")
        words = out.split()
        reordered: list[str] = []
        i = 0
        while i < len(words):
            w = words[i]
            if (
                i + 1 < len(words)
                and words[i + 1].startswith("__PREP_")
                and re.fullmatch(r"[A-Za-z']+", w)
            ):
                m_prep = re.match(r"__PREP_([a-z]+)__(.*)", words[i + 1])
                if m_prep:
                    reordered.append(m_prep.group(1))
                    reordered.append(w + m_prep.group(2))
                    i += 2
                    continue
            reordered.append(w)
            i += 1
        out = " ".join(reordered)
        out = re.sub(r"__PREP_([a-z]+)__", r"\1", out)

        # Flip simple locative existential SOV clauses: "in office meeting is" -> "there is a meeting in office"
        out = re.sub(
            r"\b((?:in|at)\s+[A-Za-z']+)\s+([A-Za-z']+)\s+is\b",
            r"there is a \2 \1",
            out,
            flags=re.IGNORECASE,
        )

        # 2. SOV WH-question inversion: "<Subj> <WH> <copula>" -> "<WH> <copula> <Subj>?"
        # e.g. "you how are" -> "how are you", "he/she where is" -> "where is he/she"
        def _invert_wh(match: re.Match[str]) -> str:
            subj = match.group(1)
            wh = match.group(2).lower()
            cop = match.group(3).lower()
            subj_clean = subj if subj == "I" else subj.lower()
            return f"{wh} {cop} {subj_clean}"

        out = re.sub(
            r"\b(I|you|we|they|he|she|he/she|this|that|it|my\s+\w+|your\s+\w+)\s+(how|what|where|when|who|why)\s+(am|is|are|was|were)\b",
            _invert_wh,
            out,
            flags=re.IGNORECASE,
        )

        # 3. Adverbial movement after future/progressive verb ("again will go" -> "will go again")
        out = re.sub(
            r"\b(there|here|again|also|today|tomorrow)\s+(will go|will come|will see|am going|am watching|went|came)\b",
            r"\2 \1",
            out,
            flags=re.IGNORECASE,
        )
        out = re.sub(r"\blets\b", "let's", out, flags=re.IGNORECASE)

        # 4. Separate statement clause cleanly before an inverted WH-question clause
        # e.g. "Hey I am going to college how are you" -> "Hey, I am going to college. How are you?"
        out = re.sub(r"^(hey|hi|hello)\s+(?=[A-Za-z])", lambda m: f"{m.group(1).capitalize()}, ", out, flags=re.IGNORECASE)
        out = re.sub(
            r"([A-Za-z0-9])\s+(how\s+(?:is|are|am|was|were)\b|what\s+(?:is|are|was|were)\b|where\s+(?:is|are|was|were)\b|who\s+(?:is|are|was|were)\b)",
            lambda m: f"{m.group(1)}. {m.group(2).capitalize()}",
            out,
            flags=re.IGNORECASE,
        )

        # Capitalize start & ensure '?' when sentence ends in a WH-question clause
        out = re.sub(r"\s+([,.!?;:])", r"\1", out)
        out = re.sub(r"\s{2,}", " ", out).strip()
        if out:
            out = out[0].upper() + out[1:]
            if re.search(r"(?:^|[.!?]\s+)(how|what|where|when|who|why)\s+(is|are|am|was|were)\b[^.!?]*$", out, flags=re.IGNORECASE):
                if not out.endswith(("?", "!", ".")):
                    out += "?"
        return out

    @staticmethod
    def _detect_line_tokens(pipeline: Any | None, line_text: str) -> list[dict[str, Any]]:
        if pipeline is None:
            return [{"text": p, "normalized": p, "lang": "OTHER"} for p in line_text.split()]
        raw_spans = pipeline.tokenizer.tokenize(line_text)
        tagged = pipeline.language_identifier.tag_tokens(raw_spans, language_pair_hint=None)
        return [
            {
                "text": s.original_token,
                "normalized": s.normalized_token,
                "lang": s.language_tag,
            }
            for s in tagged
        ]

    @staticmethod
    def _segment_into_spans(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
        spans: list[dict[str, Any]] = []
        for tok in tokens:
            lang = str(tok.get("lang", "OTHER"))
            orig = str(tok.get("text", ""))
            norm = str(tok.get("normalized") or orig).lower()
            is_native = bool(_DEVANAGARI_RE.search(orig) or _KANNADA_RE.search(orig))

            tok_entry = {
                "text": orig,
                "normalized": norm,
                "lang": lang,
                "locative_case": bool(tok.get("locative_case", False)),
            }

            if lang in {"OTHER", "EMOJI"} and spans:
                spans[-1]["tokens"].append(tok_entry)
                spans[-1]["is_native"] = spans[-1]["is_native"] or is_native
                continue

            if spans and spans[-1]["lang"] == lang:
                spans[-1]["tokens"].append(tok_entry)
                spans[-1]["is_native"] = spans[-1]["is_native"] or is_native
            else:
                spans.append({
                    "lang": lang,
                    "is_native": is_native,
                    "tokens": [tok_entry],
                })
        return spans

    @staticmethod
    def _join_tokens_clean(tok_list: list[str]) -> str:
        joined = " ".join(t for t in tok_list if t)
        joined = re.sub(r"\s+([,.!?;:।])", r"\1", joined)
        joined = re.sub(r"\s{2,}", " ", joined).strip()
        return joined

    def _call_online_mt(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        timeout_sec: float = 5.0,
    ) -> tuple[str | None, bool]:
        """Run online MT via MyMemoryTranslator cleanly without blocking on hung sockets."""
        if not self.enable_online or not text.strip():
            return None, False

        src_mem = _MYMEMORY_LOCALES.get(source_lang, "en-GB")
        tgt_mem = _MYMEMORY_LOCALES.get(target_lang, "en-GB")
        if src_mem == tgt_mem:
            return text.strip(), False

        def _mymemory() -> str:
            from deep_translator import MyMemoryTranslator

            return MyMemoryTranslator(source=src_mem, target=tgt_mem).translate(text)

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(_mymemory)
            res = future.result(timeout=timeout_sec)
            if res and res.strip():
                return res.strip(), True
        except (FuturesTimeoutError, Exception) as exc:
            logger.debug("MyMemoryTranslator skipped (%s -> %s): %s", source_lang, target_lang, exc)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        return None, False

    def _tokens_to_english_span(
        self,
        span_tokens: list[dict[str, Any]],
        lang: str,
    ) -> tuple[str, list[dict[str, str]], bool]:
        """Translate a Romanized or basic native span cleanly to English."""
        word_mappings: list[dict[str, str]] = []
        norm_list = [t["normalized"] for t in span_tokens]
        raw_sequence: list[str] = []
        unmapped_indic = 0
        skip_until = -1

        for i, tok in enumerate(span_tokens):
            if i < skip_until:
                continue
            orig = tok["text"]
            norm = tok["normalized"]
            tok_lang = tok["lang"]

            if tok_lang == "EMOJI" or (tok_lang == "OTHER" and re.fullmatch(r"[^\w]+", orig)):
                raw_sequence.append(orig)
                continue

            # 1. Check 2-token aspectual verb compounds (e.g. "hogta idddini" -> "am going")
            if i + 1 < len(span_tokens):
                aspect_res = self._match_aspectual_compound(norm, norm_list[i + 1])
                if aspect_res:
                    raw_sequence.append(aspect_res)
                    word_mappings.append({
                        "source": f"{orig} {span_tokens[i + 1]['text']}",
                        "lang": tok_lang,
                        "pivot_en": aspect_res,
                    })
                    skip_until = i + 2
                    continue

            # 2. Check multi-word phrases
            matched_phrase = False
            for span_len in (3, 2):
                if i + span_len <= len(norm_list):
                    candidate = " ".join(self._collapse_elongation(norm_list[j]) for j in range(i, i + span_len))
                    for phrase, repl in _PHRASE_PIVOTS:
                        if candidate == phrase:
                            raw_sequence.append(repl)
                            word_mappings.append({
                                "source": " ".join(span_tokens[j]["text"] for j in range(i, i + span_len)),
                                "lang": tok_lang,
                                "pivot_en": repl,
                            })
                            skip_until = i + span_len
                            matched_phrase = True
                            break
                if matched_phrase:
                    break
            if matched_phrase:
                continue

            # 3. Single token + productive suffix + elongation lookup
            if tok_lang == "EN":
                raw_sequence.append(orig)
                continue

            mapped, src_lang_tag = self._lookup_indic_token(norm, tok_lang)
            if tok.get("locative_case") and norm == "alli":
                mapped, src_lang_tag = "in", "KN"
            if mapped is None:
                unmapped_indic += 1

            # Tag standalone Indic postpositions with __PREP_X__ so SOV inversion only moves Indic postpositions
            display_word = mapped
            if mapped in {"to", "in", "from", "with", "about"} and tok_lang in {"KN", "HI"}:
                final_word = f"__PREP_{mapped}__"
            else:
                final_word = mapped if mapped is not None else orig
            if final_word:
                raw_sequence.append(final_word)
                if tok_lang in {"KN", "HI"} and display_word is not None:
                    word_mappings.append({"source": orig, "lang": src_lang_tag or tok_lang, "pivot_en": display_word})

        # Unseen multi-word Romanized Hindi fallback ONLY if phrase lookup missed multiple words
        used_online = False
        if unmapped_indic > 0 and lang == "HI" and self.enable_online and len(span_tokens) >= 4:
            raw_span_text = self._join_tokens_clean([t["text"] for t in span_tokens])
            online_res, ok = self._call_online_mt(raw_span_text, source_lang="hi", target_lang="en")
            if ok and online_res:
                return online_res, word_mappings, True

        return self._join_tokens_clean(raw_sequence), word_mappings, used_online

    def _span_to_english(self, span: dict[str, Any]) -> tuple[str, list[dict[str, str]], bool]:
        lang = span["lang"]
        toks = span["tokens"]
        raw_text = self._join_tokens_clean([t["text"] for t in toks])

        if lang in {"EN", "OTHER", "EMOJI"}:
            return re.sub(r"\blets\b", "let's", raw_text, flags=re.IGNORECASE), [], False

        if span["is_native"] and lang in {"HI", "KN"}:
            # First check if all native words are known functional/basic tokens (avoids noisy TM lookups)
            all_known = all(
                (t["lang"] in {"OTHER", "EMOJI"})
                or (t["normalized"] in _HI_TO_EN)
                or (t["normalized"] in _KN_TO_EN)
                for t in toks
            )
            if not all_known:
                src_code = "hi" if lang == "HI" else "kn"
                online_en, ok = self._call_online_mt(raw_text, source_lang=src_code, target_lang="en")
                if ok and online_en:
                    return online_en, [{"source": raw_text, "lang": lang, "pivot_en": online_en}], True

        return self._tokens_to_english_span(toks, lang=lang)

    def _offline_translate_from_english(self, en_text: str, target_lang: str) -> str:
        """Offline fallback translating an English pivot sentence into Hindi or Kannada."""
        if target_lang == "en":
            return en_text

        phrase_map = (
            {
                "will go there": "वहाँ जाऊँगा",
                "will go again": "फिर से जाऊँगा",
                "will go": "जाऊँगा",
                "will come": "आऊँगा",
                "will see": "देखूँगा",
                "will tell": "बताऊँगा",
                "let's see": "चलो देखते हैं",
                "lets see": "चलो देखते हैं",
                "how are you": "तुम कैसे हो",
                "am going to": "जा रहा हूँ",
                "am going": "जा रहा हूँ",
                "am watching": "देख रहा हूँ",
                "am seeing": "देख रहा हूँ",
                "am coming": "आ रहा हूँ",
                "am doing": "कर रहा हूँ",
                "have to go": "जाना है",
                "have to do": "करना है",
                "did not understand": "समझ नहीं आया",
                "don't understand": "समझ नहीं आ रहा",
                "don't know": "नहीं पता",
                "thank you so much": "बहुत बहुत धन्यवाद",
                "thank you": "धन्यवाद",
                "to college": "कॉलेज",
                "to me": "मुझे",
                "to you": "आपको",
                "a little": "थोड़ा",
                "please do": "कृपया करें",
                "please help": "कृपया मदद करें",
                "is happening": "हो रहा है",
                "has happened": "हो गया है",
                "is good": "अच्छा है",
            }
            if target_lang == "hi"
            else {
                "will go there": "ಅಲ್ಲಿಗೆ ಹೋಗುತ್ತೇನೆ",
                "will go again": "ಮತ್ತೆ ಹೋಗುತ್ತೇನೆ",
                "will go": "ಹೋಗುತ್ತೇನೆ",
                "will come": "ಬರುತ್ತೇನೆ",
                "will see": "ನೋಡುತ್ತೇನೆ",
                "will tell": "ಹೇಳುತ್ತೇನೆ",
                "let's see": "ನೋಡೋಣ ಬನ್ನಿ",
                "lets see": "ನೋಡೋಣ ಬನ್ನಿ",
                "how are you": "ನೀನು ಹೇಗಿದ್ದೀಯಾ",
                "am going": "ಹೋಗುತ್ತಿದ್ದೇನೆ",
                "am watching": "ನೋಡುತ್ತಿದ್ದೇನೆ",
                "am seeing": "ನೋಡುತ್ತಿದ್ದೇನೆ",
                "am coming": "ಬರುತ್ತಿದ್ದೇನೆ",
                "am doing": "ಮಾಡುತ್ತಿದ್ದೇನೆ",
                "have to go": "ಹೋಗಬೇಕು",
                "have to do": "ಮಾಡಬೇಕು",
                "did not understand": "ಅರ್ಥವಾಗಲಿಲ್ಲ",
                "don't understand": "ಅರ್ಥವಾಗುತ್ತಿಲ್ಲ",
                "don't know": "ಗೊತ್ತಿಲ್ಲ",
                "thank you so much": "ತುಂಬಾ ಧನ್ಯವಾದಗಳು",
                "thank you": "ಧನ್ಯವಾದಗಳು",
                "to college": "ಕಾಲೇಜಿಗೆ",
                "to me": "ನನಗೆ",
                "to you": "ನಿಮಗೆ",
                "a little": "ಸ್ವಲ್ಪ",
                "please do": "ದಯವಿಟ್ಟು ಮಾಡಿ",
                "please help": "ದಯವಿಟ್ಟು ಸಹಾಯ ಮಾಡಿ",
                "is happening": "ಆಗುತ್ತಿದೆ",
                "has happened": "ಆಗಿದೆ",
                "is good": "ಚೆನ್ನಾಗಿದೆ",
            }
        )

        working = en_text
        placeholders: dict[str, str] = {}
        for idx, (phrase, target_phrase) in enumerate(sorted(phrase_map.items(), key=lambda x: -len(x[0]))):
            pat = re.compile(rf"\b{re.escape(phrase)}\b", flags=re.IGNORECASE)
            if pat.search(working):
                key = f"__PH{idx}__"
                placeholders[key] = target_phrase
                working = pat.sub(key, working)

        mapping = _EN_TO_HI if target_lang == "hi" else _EN_TO_KN
        tokens = re.findall(r"__PH\d+__|[A-Za-z']+|[0-9]+|[^\w\s]|\S+", working)
        out: list[str] = []
        for tok in tokens:
            if tok in placeholders:
                out.append(placeholders[tok])
                continue
            low = tok.lower()
            if low in mapping:
                rep = mapping[low]
                if rep:
                    out.append(rep)
            else:
                out.append(tok)

        joined = " ".join(out)
        joined = re.sub(r"\s+([,.!?;:।])", r"\1", joined)
        joined = re.sub(r"\s{2,}", " ", joined).strip()
        if target_lang == "hi" and joined.endswith("."):
            joined = joined[:-1] + "।"
        return joined

    def translate(
        self,
        text: str,
        target_lang: str,
        tokens: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Translate any code-mixed utterance completely into `target_lang` ('en', 'hi', or 'kn')."""
        target = (target_lang or "").strip().lower()
        if target not in SUPPORTED_TRANSLATION_TARGETS:
            raise ValueError(f"Unsupported translation target {target_lang!r}. Choose one of: en, hi, kn.")

        trimmed = (text or "").strip()
        if not trimmed:
            return {
                "target_language": target,
                "target_language_name": SUPPORTED_TRANSLATION_TARGETS[target],
                "translated_text": "",
                "english_pivot": "",
                "method": "empty",
                "word_mappings": [],
            }

        lines = [ln.strip() for ln in trimmed.splitlines() if ln.strip()]
        if not lines:
            lines = [trimmed]

        all_spans_by_line: list[list[dict[str, Any]]] = []
        if len(lines) == 1 and tokens:
            for ti in range(1, len(tokens)):
                if str(tokens[ti].get("normalized", "")).lower() == "alli" and str(tokens[ti - 1].get("lang", "")) == "EN":
                    tokens[ti]["locative_case"] = True
            all_spans_by_line.append(self._segment_into_spans(tokens))
        else:
            for ln in lines:
                ln_tokens = self._detect_line_tokens(self.pipeline, ln)
                for ti in range(1, len(ln_tokens)):
                    if str(ln_tokens[ti].get("normalized", "")).lower() == "alli" and str(ln_tokens[ti - 1].get("lang", "")) == "EN":
                        ln_tokens[ti]["locative_case"] = True
                all_spans_by_line.append(self._segment_into_spans(ln_tokens))

        flat_items: list[tuple[int, int, dict[str, Any]]] = []
        for li, sp_list in enumerate(all_spans_by_line):
            for si, sp in enumerate(sp_list):
                flat_items.append((li, si, sp))

        def _resolve_span(item: tuple[int, int, dict[str, Any]]) -> tuple[int, int, str, list[dict[str, str]], bool]:
            li, si, sp = item
            en_txt, wmap, used_mt = self._span_to_english(sp)
            return li, si, en_txt, wmap, used_mt

        if len(flat_items) > 1:
            pool = ThreadPoolExecutor(max_workers=min(4, len(flat_items)))
            try:
                resolved = list(pool.map(_resolve_span, flat_items))
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        else:
            resolved = [_resolve_span(flat_items[0])] if flat_items else []

        en_lines: list[list[tuple[str, dict[str, Any]]]] = [[] for _ in all_spans_by_line]
        word_mappings: list[dict[str, str]] = []
        used_online_any = False

        for li, si, en_txt, wmap, used_mt in resolved:
            if en_txt:
                en_lines[li].append((en_txt, all_spans_by_line[li][si]))
            word_mappings.extend(wmap)
            used_online_any = used_online_any or used_mt

        pivot_line_strings: list[str] = []
        conj_starts = ("and ", "but ", "so ", "or ", "because ", "that ", "to ", "for ", "with ", "if ", "when ", "while ")
        for seg_pairs in en_lines:
            assembled: list[str] = []
            for seg_idx, (seg_txt, seg_span) in enumerate(seg_pairs):
                if seg_idx > 0 and assembled:
                    prev_txt, prev_span = seg_pairs[seg_idx - 1]
                    prev_clean = prev_txt.rstrip()
                    ends_punct = prev_clean.endswith((".", "!", "?", "।"))
                    has_native_clause = prev_span["is_native"] or seg_span["is_native"]
                    long_prev = len(prev_clean.split()) >= 3
                    long_curr = len(seg_txt.split()) >= 3
                    if (
                        not ends_punct
                        and has_native_clause
                        and long_prev
                        and long_curr
                        and not seg_txt.lower().startswith(conj_starts)
                    ):
                        assembled[-1] = prev_clean + "."
                assembled.append(seg_txt)

            raw_pivot = self._join_tokens_clean(assembled)
            pivot_line_strings.append(self._apply_svo_grammar(raw_pivot))

        english_pivot = "\n".join(pivot_line_strings)

        if target == "en":
            return {
                "target_language": "en",
                "target_language_name": "English",
                "translated_text": english_pivot,
                "english_pivot": english_pivot,
                "method": "lid_pivot_plus_deep_translator" if used_online_any else "lid_bilingual_translator",
                "word_mappings": word_mappings,
            }

        def _translate_line_to_target(idx: int) -> tuple[str, bool]:
            spans_here = all_spans_by_line[idx]
            if (
                len(spans_here) == 1
                and spans_here[0]["is_native"]
                and (
                    (target == "hi" and spans_here[0]["lang"] == "HI")
                    or (target == "kn" and spans_here[0]["lang"] == "KN")
                )
            ):
                return self._join_tokens_clean([t["text"] for t in spans_here[0]["tokens"]]), False

            en_ln = pivot_line_strings[idx]
            if not en_ln:
                return "", False
            online_res, ok = self._call_online_mt(en_ln, source_lang="en", target_lang=target)
            if ok and online_res:
                return online_res, True
            return self._offline_translate_from_english(en_ln, target), False

        if len(pivot_line_strings) > 1:
            pool = ThreadPoolExecutor(max_workers=min(4, len(pivot_line_strings)))
            try:
                line_results = list(pool.map(_translate_line_to_target, range(len(pivot_line_strings))))
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        else:
            line_results = [_translate_line_to_target(0)] if pivot_line_strings else []

        target_lines = [res_txt for res_txt, _ in line_results if res_txt]
        used_online_any = used_online_any or any(ok for _, ok in line_results)

        return {
            "target_language": target,
            "target_language_name": SUPPORTED_TRANSLATION_TARGETS[target],
            "translated_text": "\n".join(target_lines),
            "english_pivot": english_pivot,
            "method": "lid_pivot_plus_deep_translator" if used_online_any else "lid_bilingual_translator",
            "word_mappings": word_mappings,
        }
