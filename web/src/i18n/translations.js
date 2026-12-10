export const SUPPORTED_UI_LOCALES = [
  { code: "en", label: "English", nativeLabel: "English" },
  { code: "hi", label: "Hindi", nativeLabel: "हिंदी" },
  { code: "kn", label: "Kannada", nativeLabel: "ಕನ್ನಡ" },
];

export const TRANSLATIONS = {
  en: {
    brand: {
      name: "Mann Lens",
      tagline: "Code-Mixed NLP Observatory",
    },
    nav: {
      dashboard: "Dashboard",
      analyze: "Analyze Text",
      history: "Analysis History",
      examples: "Examples Gallery",
      about: "About the Model",
      settings: "Settings",
    },
    common: {
      analyze: "Analyze",
      analyzing: "Analyzing…",
      clear: "Clear",
      retry: "Retry",
      close: "Close",
      cancel: "Cancel",
      confirm: "Confirm",
      delete: "Delete",
      reopen: "Open in Workspace",
      loadExample: "Load in Analyzer",
      auto: "Auto-detect",
      kannadaEnglish: "Kannada + English",
      hindiEnglish: "Hindi + English",
      romanScript: "Roman Script",
      nativeScript: "Native Script",
      lightMode: "Light",
      darkMode: "Dark",
      themeLabel: "Theme",
      uiLanguage: "UI Language",
      chars: "chars",
      tokens: "tokens",
      confidence: "Confidence",
      uncertain: "Uncertain",
      available: "Active",
      unavailable: "Unavailable",
      liveBackend: "Backend Connected",
      backendOffline: "Backend Unreachable",
    },
    dashboard: {
      badge: "Multilingual NLP Intelligence",
      title: "Understand Indian Code-Mixed Discourse",
      subtitle:
        "Inspect Romanized and native-script Kannada-English and Hindi-English messages across token-level language identification, emotion spectra, communicative intent, and code-mixing dynamics.",
      quickAnalyzeTitle: "Quick Utterance Analysis",
      quickPlaceholder:
        "Type or paste a code-mixed message (e.g., nanu matte college ge hogtini 😭)...",
      openWorkspace: "Open Full Workspace",
      tasksHeading: "Three Joint NLP Objectives",
      task1Title: "1. Multi-Label Emotion",
      task1Desc:
        "Detects Anger, Fear, Joy, Sadness, Stress/Frustration, and Neutral across compound utterances.",
      task2Title: "2. Communicative Intent",
      task2Desc:
        "Identifies Seeking Help, Seeking Motivation, Venting, Asking Info, Making Request, and Gratitude with <50% uncertainty gating.",
      task3Title: "3. Generalized Token LID",
      task3Desc:
        "6-layer hybrid engine combining Unicode scripts, character n-gram ML, morphology, lexicons, and contextual sequence smoothing.",
      recentTitle: "Recent Browser Sessions",
      recentEmpty: "No saved sessions yet. Run an analysis to record it locally.",
      viewAllHistory: "View all history",
    },
    workspace: {
      title: "Analysis Workspace",
      subtitle: "Real-time preprocessing, generalized LID, and model inference via POST /analyze.",
      languagePairLabel: "Language Pair",
      scriptModeLabel: "Token Display",
      inputLabel: "Utterance Input",
      placeholder:
        "Enter Romanized or native-script code-mixed text (Kannada-English, Hindi-English)...",
      validationEmpty: "Please enter at least one character before analyzing.",
      validationTooLong: "Input exceeds the 500-character workspace limit.",
      shortcutHint: "Tip: Press Ctrl/⌘ + Enter to analyze.",
      backendErrorTitle: "Backend Inference Unavailable",
      backendErrorBody:
        "Could not reach the /analyze API. Your input is preserved — start the FastAPI server or check your API URL in Settings, then retry.",
      noCheckpointNotice:
        "Generalized Token LID & Code-Mixing metrics are live. Neural Emotion, Intent, and Integrated Gradients outputs require a trained checkpoint at multitask/checkpoints/best.",
      baselineNotice:
        "Active Tier: Phase 4 TF-IDF + Logistic Regression Baseline & Leave-One-Out Attribution alongside live Generalized LID. Train MultiTaskModel at multitask/checkpoints/best to upgrade to MuRIL + Integrated Gradients.",
    },
    results: {
      tokenStripTitle: "Token-Level Language Identification",
      tokenStripDesc:
        "Each token is tagged by the 6-layer hybrid identifier. Tap or click any chip to inspect probabilities and uncertainty.",
      uncertainTokenBadge: "Uncertain / Review",
      uncertainTokensCount: "uncertain tokens",
      nativeForm: "Native Script Form",
      lidMethod: "Identification Layer",
      classProbs: "Class Probabilities",
      emotionTitle: "Emotion Analysis (6 Canonical Classes)",
      emotionDesc: "Multi-label probabilities from the MuRIL multi-task emotion head.",
      emotionDescBaseline: "Multi-label probabilities from TFIDFBaseline + Emoji Affect Fusion.",
      emotionUnavailable:
        "Emotion predictions are unavailable because no trained MultiTaskModel checkpoint is loaded on the server. No synthetic scores are shown.",
      primary: "Primary",
      secondary: "Secondary",
      intentTitle: "Intent Classification",
      intentDesc: "Single-label communicative goal with selective uncertainty threshold (50%).",
      intentUnavailable:
        "Intent predictions are unavailable until a trained MultiTaskModel checkpoint is loaded on the server.",
      intentUncertainNote:
        "Confidence is below 50%. The utterance may combine multiple intents or lack decisive pragmatic markers.",
      accepted: "Accepted",
      quarantined: "Uncertain Gate (<50%)",
      whyTitle: "Why This Result (Explainability)",
      whyDescActual:
        "Token attributions computed via Integrated Gradients on the loaded MultiTaskModel.",
      whyDescBaseline:
        "Token attributions measured via live Leave-One-Token-Out probability sensitivity on the active TFIDFBaseline classifier.",
      whyDescUnavailable:
        "Integrated Gradients attribution requires a loaded MultiTaskModel checkpoint. Word shading is disabled rather than simulated.",
      attributionWeight: "IG Attribution",
      codemixTitle: "Code-Mixing Analytics",
      codemixDesc: "Gambäck & Das (2014) Code-Mixing Index and intra-sentential switch trajectory.",
      cmiScore: "Code-Mixing Index",
      switchPoints: "Switch Points",
      detectedPair: "Detected Pair",
      tokenDistribution: "Token Distribution",
      switchTimeline: "Language-Switch Timeline",
      emojiTitle: "Emoji Signals",
      emojiEmpty: "No emojis or emoticons detected in this utterance.",
      valenceLabel: "Lexicon Valence",
    },
    compare: {
      title: "Compare Mode",
      desc: "Run two utterances through the backend side by side to compare LID distribution, CMI, and predictions.",
      utteranceA: "Utterance A",
      utteranceB: "Utterance B",
      runCompare: "Compare Both",
      comparing: "Comparing…",
      tokenDiffs: "Token Tag Comparison",
    },
    robustness: {
      title: "Spelling Robustness Probe",
      desc: "Perturbs Romanized spelling and runs the actual backend preprocessing + inference pipeline to measure stability.",
      sliderLabel: "Perturbation Intensity",
      perturbedPreview: "Perturbed Input Sent to /analyze",
      lidStability: "LID Agreement vs Clean",
      cmiDelta: "CMI Change",
      neuralDelta: "Perturbed Emotion & Intent",
      neuralUnavailableShort: "Neural heads unavailable (LID & CMI measured live)",
    },
    history: {
      title: "Analysis History",
      privacyNotice: "Your analysis history is stored only in this browser. No account is required.",
      countLabel: "saved sessions",
      clearAll: "Clear All History",
      confirmTitle: "Clear all browser history?",
      confirmBody:
        "This permanently removes all locally saved analysis sessions from this browser. This action cannot be undone.",
      emptyTitle: "No Saved Analyses Yet",
      emptyBody:
        "Completed analyses are saved automatically in this browser so you can reopen and inspect them later.",
      quotaWarning:
        "Browser storage limit reached; older sessions were trimmed automatically.",
    },
    examples: {
      title: "Examples Gallery",
      subtitle:
        "Curated Kannada-English, Hindi-English, English, and unseen/ambiguous utterances. Selecting an item runs live /analyze inference—no hardcoded predictions.",
    },
    about: {
      title: "About Mann Lens & Model Architecture",
      subtitle:
        "Transparent overview of the preprocessing pipeline, generalized 6-layer LID, and multi-task modeling.",
      lidSectionTitle: "Generalized 6-Layer Language Identification",
      lidSectionBody:
        "Strict decoupling of Unicode script from linguistic identity: Latin script never defaults to English. Combines script detection, TF-IDF char n-gram (2–5) logistic regression + phonotactics, Kannada/Hindi/English morphology, Forward-Backward contextual smoothing, soft lexicon evidence, and entropy-calibrated uncertainty.",
      multitaskTitle: "Phase 5–6 Multi-Task Architecture",
      multitaskBody:
        "Shared MuRIL-base encoder with Emotion (6-class Focal Loss), Intent (6-class weighted CE), and Token LID heads trained with Kendall uncertainty weighting, cross-lingual curriculum, DAPT, and Integrated Gradients.",
      limitsTitle: "Honest Limitations",
      limitsList: [
        "DravidianCodeMix Kannada-English lacks public token-level gold LID labels; quantitative token ground-truth evaluation relies on SemEval-2020 Hindi-English and held-out OOV word splits.",
        "If multitask/checkpoints/best is absent on disk, emotion, intent, and Integrated Gradients outputs remain explicitly marked unavailable instead of fabricated.",
        "Short 2–3 letter cross-lingual homographs (e.g., to, is, me, na, re) remain context-dependent and trigger uncertainty review flags.",
      ],
    },
    settings: {
      title: "Settings",
      subtitle: "Configure interface theme, display language, and backend endpoint.",
      apiUrlLabel: "Backend API Base URL",
      apiUrlHelp:
        "Points to the FastAPI server exposing POST /analyze. Stored locally in this browser; no API keys or secrets are stored.",
      saveUrl: "Apply Endpoint",
      resetUrl: "Reset Default",
      savedToast: "Endpoint updated.",
    },
    footer: {
      disclaimer:
        "Outputs are probabilistic, not clinical. Do not use for mental-health diagnosis or hiring.",
      privacy: "No personal input text is stored or logged on the server.",
      latency: "Latency",
    },
    translation: {
      title: "Full-Sentence Single-Language Translation",
      askPrompt: "Which language do you want to translate this sentence into?",
      selectPlaceholder: "Translate to: Keep Original",
      langEn: "Translate completely to English",
      langHi: "Translate completely to Hindi (हिंदी)",
      langKn: "Translate completely to Kannada (ಕನ್ನಡ)",
      translating: "Translating entire sentence cleanly…",
      chooseHint:
        "Select English, Hindi, or Kannada above to convert this code-mixed sentence completely into one language.",
      methodOnline: "LID-Guided Pivot + Online Translator",
      methodOffline: "LID-Guided Bilingual Phrase Translator",
      wordBreakdown: "Detected word mappings",
      copy: "Copy",
      copied: "Copied",
    },
  },

  hi: {
    brand: {
      name: "मन लेंस (Mann Lens)",
      tagline: "कोड-मिक्स्ड एनएलपी ऑब्ज़र्वेटरी",
    },
    nav: {
      dashboard: "डैशबोर्ड",
      analyze: "टेक्स्ट विश्लेषण",
      history: "विश्लेषण इतिहास",
      examples: "उदाहरण गैलरी",
      about: "मॉडल के बारे में",
      settings: "सेटिंग्स",
    },
    common: {
      analyze: "विश्लेषण करें",
      analyzing: "विश्लेषण हो रहा है…",
      clear: "साफ़ करें",
      retry: "पुनः प्रयास करें",
      close: "बंद करें",
      cancel: "रद्द करें",
      confirm: "पुष्टि करें",
      delete: "हटाएं",
      reopen: "वर्कस्पेस में खोलें",
      loadExample: "विश्लेषक में लोड करें",
      auto: "ऑटो-पहचान",
      kannadaEnglish: "कन्नड़ + अंग्रेज़ी",
      hindiEnglish: "हिंदी + अंग्रेज़ी",
      romanScript: "रोमन लिपि",
      nativeScript: "मूल लिपि",
      lightMode: "लाइट",
      darkMode: "डार्क",
      themeLabel: "थीम",
      uiLanguage: "इंटरफ़ेस भाषा",
      chars: "अक्षर",
      tokens: "टोकन",
      confidence: "विश्वास स्तर",
      uncertain: "अनिश्चित",
      available: "सक्रिय",
      unavailable: "अनुपलब्ध",
      liveBackend: "बैकएंड जुड़ा है",
      backendOffline: "बैकएंड अनुपलब्ध",
    },
    dashboard: {
      badge: "बहुभाषी एनएलपी इंटेलिजेंस",
      title: "भारतीय कोड-मिक्स्ड संवाद को समझें",
      subtitle:
        "रोमन और मूल लिपि के कन्नड़-अंग्रेज़ी तथा हिंदी-अंग्रेज़ी संदेशों का टोकन-स्तरीय भाषा पहचान, भावना स्पेक्ट्रम, उद्देश्य और कोड-मिक्सिंग विश्लेषण करें।",
      quickAnalyzeTitle: "त्वरित वाक्य विश्लेषण",
      quickPlaceholder:
        "कोड-मिक्स्ड संदेश लिखें या पेस्ट करें (जैसे: mujhe kal jaana hai yaar 😭)...",
      openWorkspace: "पूर्ण वर्कस्पेस खोलें",
      tasksHeading: "तीन संयुक्त एनएलपी कार्य",
      task1Title: "1. बहु-लेबल भावना",
      task1Desc:
        "क्रोध, भय, खुशी, उदासी, तनाव/निराशा और तटस्थ भावनाओं की पहचान करता है।",
      task2Title: "2. संवाद उद्देश्य (Intent)",
      task2Desc:
        "मदद, प्रेरणा, भड़ास, जानकारी, अनुरोध और आभार को <50% अनिश्चितता गेट के साथ पहचानता है।",
      task3Title: "3. सामान्यीकृत टोकन भाषा पहचान",
      task3Desc:
        "यूनिकोड लिपि, कैरेक्टर n-gram ML, रूपविज्ञान, शब्दकोश और संदर्भात्मक सीक्वेंस स्मूथिंग का 6-स्तरीय इंजन।",
      recentTitle: "हाल के ब्राउज़र सत्र",
      recentEmpty: "अभी कोई सहेजा गया सत्र नहीं है। स्थानीय रूप से सहेजने के लिए विश्लेषण चलाएं।",
      viewAllHistory: "पूरा इतिहास देखें",
    },
    workspace: {
      title: "विश्लेषण वर्कस्पेस",
      subtitle: "POST /analyze के माध्यम से वास्तविक प्रीप्रोसेसिंग, सामान्यीकृत LID और मॉडल अनुमान।",
      languagePairLabel: "भाषा युग्म",
      scriptModeLabel: "टोकन प्रदर्शन",
      inputLabel: "वाक्य इनपुट",
      placeholder:
        "रोमन या मूल लिपि में कोड-मिक्स्ड टेक्स्ट दर्ज करें (कन्नड़-अंग्रेज़ी, हिंदी-अंग्रेज़ी)...",
      validationEmpty: "कृपया विश्लेषण से पहले कम से कम एक अक्षर दर्ज करें।",
      validationTooLong: "इनपुट 500-अक्षर की सीमा से अधिक है।",
      shortcutHint: "सुझाव: विश्लेषण के लिए Ctrl/⌘ + Enter दबाएं।",
      backendErrorTitle: "बैकएंड अनुमान अनुपलब्ध",
      backendErrorBody:
        "/analyze API से संपर्क नहीं हो सका। आपका इनपुट सुरक्षित है — FastAPI सर्वर चालू करें या सेटिंग्स में API URL जांचें और पुनः प्रयास करें।",
      noCheckpointNotice:
        "सामान्यीकृत टोकन LID और कोड-मिक्सिंग आँकड़े सक्रिय हैं। न्यूरल भावना, उद्देश्य और Integrated Gradients के लिए multitask/checkpoints/best पर प्रशिक्षित चेकपॉइंट आवश्यक है।",
      baselineNotice:
        "सक्रिय मॉडल: Phase 4 TF-IDF + Logistic Regression बेसलाइन और Leave-One-Out योगदान (लाइव सामान्यीकृत LID के साथ)। MuRIL + Integrated Gradients के लिए multitask/checkpoints/best प्रशिक्षित करें।",
    },
    results: {
      tokenStripTitle: "टोकन-स्तरीय भाषा पहचान",
      tokenStripDesc:
        "प्रत्येक टोकन 6-स्तरीय हाइब्रिड पहचानकर्ता द्वारा टैग किया गया है। प्रायिकता और अनिश्चितता देखने के लिए किसी भी चिप पर क्लिक करें।",
      uncertainTokenBadge: "अनिश्चित / समीक्षा",
      uncertainTokensCount: "अनिश्चित टोकन",
      nativeForm: "मूल लिपि रूप",
      lidMethod: "पहचान परत",
      classProbs: "वर्ग प्रायिकताएं",
      emotionTitle: "भावना विश्लेषण (6 मानक वर्ग)",
      emotionDesc: "MuRIL मल्टी-टास्क भावना हेड से बहु-लेबल प्रायिकताएं।",
      emotionDescBaseline: "TFIDFBaseline + इमोजी भाव संलयन से बहु-लेबल प्रायिकताएं।",
      emotionUnavailable:
        "सर्वर पर प्रशिक्षित MultiTaskModel चेकपॉइंट लोड न होने के कारण भावना अनुमान अनुपलब्ध हैं। कोई नकली स्कोर नहीं दिखाया गया है।",
      primary: "प्रमुख",
      secondary: "द्वितीयक",
      intentTitle: "उद्देश्य वर्गीकरण",
      intentDesc: "50% अनिश्चितता सीमा के साथ एकल-लेबल संवाद उद्देश्य।",
      intentUnavailable:
        "सर्वर पर प्रशिक्षित MultiTaskModel चेकपॉइंट लोड होने तक उद्देश्य अनुमान अनुपलब्ध हैं।",
      intentUncertainNote:
        "विश्वास स्तर 50% से कम है। वाक्य में एक से अधिक उद्देश्य हो सकते हैं।",
      accepted: "स्वीकृत",
      quarantined: "अनिश्चित गेट (<50%)",
      whyTitle: "यह परिणाम क्यों (व्याख्यात्मकता)",
      whyDescActual:
        "लोड किए गए MultiTaskModel पर Integrated Gradients द्वारा टोकन महत्व की गणना।",
      whyDescBaseline:
        "सक्रिय TFIDFBaseline मॉडल पर Leave-One-Token-Out संवेदनशीलता द्वारा टोकन महत्व की गणना।",
      whyDescUnavailable:
        "Integrated Gradients व्याख्या के लिए MultiTaskModel चेकपॉइंट आवश्यक है। नकली हाइलाइटिंग बंद है।",
      attributionWeight: "IG योगदान",
      codemixTitle: "कोड-मिक्सिंग विश्लेषण",
      codemixDesc: "गैम्बैक और दास (2014) कोड-मिक्सिंग इंडेक्स और भाषा-स्विच क्रम।",
      cmiScore: "कोड-मिक्सिंग इंडेक्स",
      switchPoints: "स्विच बिंदु",
      detectedPair: "पहचाना गया युग्म",
      tokenDistribution: "टोकन वितरण",
      switchTimeline: "भाषा-स्विच टाइमलाइन",
      emojiTitle: "इमोजी संकेत",
      emojiEmpty: "इस वाक्य में कोई इमोजी नहीं मिला।",
      valenceLabel: "कोश भाव मान",
    },
    compare: {
      title: "तुलना मोड",
      desc: "LID वितरण, CMI और अनुमानों की तुलना करने के लिए दो वाक्यों को साथ-साथ चलाएं।",
      utteranceA: "वाक्य A",
      utteranceB: "वाक्य B",
      runCompare: "दोनों की तुलना करें",
      comparing: "तुलना हो रही है…",
      tokenDiffs: "टोकन टैग तुलना",
    },
    robustness: {
      title: "वर्तनी सुदृढ़ता परीक्षण",
      desc: "रोमन वर्तनी में बदलाव करके वास्तविक बैकएंड पाइपलाइन चलाता है और स्थिरता मापता है।",
      sliderLabel: "वर्तनी बदलाव तीव्रता",
      perturbedPreview: "/analyze को भेजा गया परिवर्तित टेक्स्ट",
      lidStability: "मूल के मुकाबले LID समानता",
      cmiDelta: "CMI परिवर्तन",
      neuralDelta: "परिवर्तित भावना और उद्देश्य",
      neuralUnavailableShort: "न्यूरल हेड अनुपलब्ध (LID और CMI लाइव मापे गए)",
    },
    history: {
      title: "विश्लेषण इतिहास",
      privacyNotice: "आपका विश्लेषण इतिहास केवल इसी ब्राउज़र में सहेजा जाता है। किसी खाते की आवश्यकता नहीं है।",
      countLabel: "सहेजे गए सत्र",
      clearAll: "सारा इतिहास साफ़ करें",
      confirmTitle: "क्या सारा ब्राउज़र इतिहास हटाएं?",
      confirmBody:
        "यह इस ब्राउज़र में सहेजे गए सभी स्थानीय सत्र स्थायी रूप से हटा देगा।",
      emptyTitle: "अभी कोई सहेजा गया विश्लेषण नहीं है",
      emptyBody:
        "पूरे किए गए विश्लेषण स्वतः इस ब्राउज़र में सहेजे जाते हैं ताकि आप उन्हें बाद में फिर खोल सकें।",
      quotaWarning:
        "ब्राउज़र स्टोरेज सीमा भर गई; पुराने सत्र स्वतः हटा दिए गए।",
    },
    examples: {
      title: "उदाहरण गैलरी",
      subtitle:
        "कन्नड़-अंग्रेज़ी, हिंदी-अंग्रेज़ी, अंग्रेज़ी और अपरिचित/संदिग्ध वाक्य। चुनने पर लाइव /analyze चलता है—कोई पहले से तय आउटपुट नहीं।",
    },
    about: {
      title: "मन लेंस और मॉडल आर्किटेक्चर",
      subtitle: "प्रीप्रोसेसिंग, 6-स्तरीय सामान्यीकृत LID और मल्टी-टास्क मॉडल का पारदर्शी विवरण।",
      lidSectionTitle: "सामान्यीकृत 6-स्तरीय भाषा पहचान",
      lidSectionBody:
        "यूनिकोड लिपि को भाषा से अलग रखा गया है: लैटिन लिपि स्वतः अंग्रेज़ी नहीं मानी जाती। इसमें लिपि पहचान, TF-IDF char n-gram (2–5) मॉडल, कन्नड़/हिंदी/अंग्रेज़ी रूपविज्ञान, संदर्भात्मक सीक्वेंस स्मूथिंग और एन्ट्रॉपी-आधारित अनिश्चितता शामिल हैं।",
      multitaskTitle: "चरण 5–6 मल्टी-टास्क आर्किटेक्चर",
      multitaskBody:
        "साझा MuRIL-base एनकोडर जिसके साथ भावना, उद्देश्य और टोकन LID हेड, Kendall अनिश्चितता भार, DAPT और Integrated Gradients जुड़े हैं।",
      limitsTitle: "ईमानदार सीमाएं",
      limitsList: [
        "DravidianCodeMix कन्नड़-अंग्रेज़ी में सार्वजनिक टोकन-स्तरीय गोल्ड LID लेबल नहीं हैं; मात्रात्मक मूल्यांकन SemEval-2020 और होल्ड-आउट OOV शब्दों पर आधारित है।",
        "यदि multitask/checkpoints/best मौजूद नहीं है, तो भावना, उद्देश्य और Integrated Gradients नकली मान दिखाने के बजाय अनुपलब्ध बताए जाते हैं।",
        "छोटे 2–3 अक्षर के होमोनिम संदर्भ पर निर्भर रहते हैं और कम मार्जिन पर समीक्षा चिह्न सक्रिय करते हैं।",
      ],
    },
    settings: {
      title: "सेटिंग्स",
      subtitle: "थीम, इंटरफ़ेस भाषा और बैकएंड एंडपॉइंट कॉन्फ़िगर करें।",
      apiUrlLabel: "बैकएंड API बेस URL",
      apiUrlHelp:
        "यह POST /analyze वाले FastAPI सर्वर की ओर संकेत करता है। केवल ब्राउज़र में सहेजा जाता है; कोई API कुंजी सहेजी नहीं जाती।",
      saveUrl: "एंडपॉइंट लागू करें",
      resetUrl: "डिफ़ॉल्ट रीसेट करें",
      savedToast: "एंडपॉइंट अपडेट हो गया।",
    },
    footer: {
      disclaimer:
        "परिणाम संभाव्य हैं, चिकित्सीय नहीं। मानसिक-स्वास्थ्य निदान या भर्ती के लिए उपयोग न करें।",
      privacy: "सर्वर पर कोई व्यक्तिगत टेक्स्ट सहेजा या लॉग नहीं किया जाता।",
      latency: "विलंबता",
    },
    translation: {
      title: "पूर्ण वाक्य एकल-भाषा अनुवाद",
      askPrompt: "आप इस वाक्य का अनुवाद किस भाषा में करना चाहते हैं?",
      selectPlaceholder: "अनुवाद भाषा: मूल रखें",
      langEn: "पूरी तरह अंग्रेज़ी (English) में अनुवाद करें",
      langHi: "पूरी तरह हिंदी में अनुवाद करें",
      langKn: "पूरी तरह कन्नड़ (ಕನ್ನಡ) में अनुवाद करें",
      translating: "पूरे वाक्य का अनुवाद किया जा रहा है…",
      chooseHint:
        "इस कोड-मिक्स्ड वाक्य को पूरी तरह एक भाषा में बदलने के लिए ऊपर English, हिंदी या ಕನ್ನಡ चुनें।",
      methodOnline: "LID-आधारित पिवट + ऑनलाइन अनुवादक",
      methodOffline: "LID-आधारित द्विभाषी वाक्यांश अनुवादक",
      wordBreakdown: "पहचाने गए शब्द मैपिंग",
      copy: "कॉपी करें",
      copied: "कॉपी हुआ",
    },
  },

  kn: {
    brand: {
      name: "ಮನ್ ಲೆನ್ಸ್ (Mann Lens)",
      tagline: "ಕೋಡ್-ಮಿಕ್ಸ್ಡ್ NLP ವೀಕ್ಷಣಾಲಯ",
    },
    nav: {
      dashboard: "ಡ್ಯಾಶ್‌ಬೋರ್ಡ್",
      analyze: "ಪಠ್ಯ ವಿಶ್ಲೇಷಣೆ",
      history: "ವಿಶ್ಲೇಷಣೆ ಇತಿಹಾಸ",
      examples: "ಉದಾಹರಣೆಗಳ ಗ್ಯಾಲರಿ",
      about: "ಮಾದರಿಯ ಬಗ್ಗೆ",
      settings: "ಸೆಟ್ಟಿಂಗ್‌ಗಳು",
    },
    common: {
      analyze: "ವಿಶ್ಲೇಷಿಸಿ",
      analyzing: "ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ…",
      clear: "ತೆರವುಗೊಳಿಸಿ",
      retry: "ಮರುಪ್ರಯತ್ನಿಸಿ",
      close: "ಮುಚ್ಚಿ",
      cancel: "ರದ್ದುಮಾಡಿ",
      confirm: "ದೃಢೀಕರಿಸಿ",
      delete: "ಅಳಿಸಿ",
      reopen: "ಕಾರ್ಯಕ್ಷೇತ್ರದಲ್ಲಿ ತೆರೆಯಿರಿ",
      loadExample: "ವಿಶ್ಲೇಷಕಕ್ಕೆ ಲೋಡ್ ಮಾಡಿ",
      auto: "ಸ್ವಯಂ-ಪತ್ತೆ",
      kannadaEnglish: "ಕನ್ನಡ + ಇಂಗ್ಲಿಷ್",
      hindiEnglish: "ಹಿಂದಿ + ಇಂಗ್ಲಿಷ್",
      romanScript: "ರೋಮನ್ ಲಿಪಿ",
      nativeScript: "ಮೂಲ ಲಿಪಿ",
      lightMode: "ಲೈಟ್",
      darkMode: "ಡಾರ್ಕ್",
      themeLabel: "ಥೀಮ್",
      uiLanguage: "ಇಂಟರ್ಫೇಸ್ ಭಾಷೆ",
      chars: "ಅಕ್ಷರಗಳು",
      tokens: "ಟೋಕನ್‌ಗಳು",
      confidence: "ವಿಶ್ವಾಸ ಮಟ್ಟ",
      uncertain: "ಅನಿಶ್ಚಿತ",
      available: "ಸಕ್ರಿಯ",
      unavailable: "ಲಭ್ಯವಿಲ್ಲ",
      liveBackend: "ಬ್ಯಾಕ್‌ಎಂಡ್ ಸಂಪರ್ಕಿತ",
      backendOffline: "ಬ್ಯಾಕ್‌ಎಂಡ್ ಲಭ್ಯವಿಲ್ಲ",
    },
    dashboard: {
      badge: "ಬಹುಭಾಷಾ NLP ಬುದ್ಧಿಮತ್ತೆ",
      title: "ಭಾರತೀಯ ಕೋಡ್-ಮಿಕ್ಸ್ಡ್ ಸಂಭಾಷಣೆಯನ್ನು ಅರ್ಥಮಾಡಿಕೊಳ್ಳಿ",
      subtitle:
        "ರೋಮನ್ ಮತ್ತು ಮೂಲ ಲಿಪಿಯ ಕನ್ನಡ-ಇಂಗ್ಲಿಷ್ ಹಾಗೂ ಹಿಂದಿ-ಇಂಗ್ಲಿಷ್ ಸಂದೇಶಗಳ ಟೋಕನ್ ಮಟ್ಟದ ಭಾಷಾ ಗುರುತಿಸುವಿಕೆ, ಭಾವನೆ, ಉದ್ದೇಶ ಮತ್ತು ಕೋಡ್-ಮಿಕ್ಸಿಂಗ್ ಪ್ರೊಫೈಲ್ ಅನ್ನು ವಿಶ್ಲೇಷಿಸಿ.",
      quickAnalyzeTitle: "ತ್ವರಿತ ವಾಕ್ಯ ವಿಶ್ಲೇಷಣೆ",
      quickPlaceholder:
        "ಕೋಡ್-ಮಿಕ್ಸ್ಡ್ ಸಂದೇಶವನ್ನು ನಮೂದಿಸಿ (ಉದಾ: nanu matte college ge hogtini 😭)...",
      openWorkspace: "ಪೂರ್ಣ ಕಾರ್ಯಕ್ಷೇತ್ರ ತೆರೆಯಿರಿ",
      tasksHeading: "ಮೂರು ಜಂಟಿ NLP ಗುರಿಗಳು",
      task1Title: "1. ಬಹು-ಲೇಬಲ್ ಭಾವನೆ",
      task1Desc:
        "ಕೋಪ, ಭಯ, ಸಂತೋಷ, ದುಃಖ, ಒತ್ತಡ/ಹತಾಶೆ ಮತ್ತು ತಟಸ್ಥ ಭಾವನೆಗಳನ್ನು ಗುರುತಿಸುತ್ತದೆ.",
      task2Title: "2. ಸಂವಹನ ಉದ್ದೇಶ (Intent)",
      task2Desc:
        "ಸಹಾಯ, ಪ್ರೇರಣೆ, ಆಕ್ರೋಶ, ಮಾಹಿತಿ, ವಿನಂತಿ ಮತ್ತು ಕೃತಜ್ಞತೆಯನ್ನು <50% ಅನಿಶ್ಚಿತತೆ ಗೇಟ್‌ನೊಂದಿಗೆ ಗುರುತಿಸುತ್ತದೆ.",
      task3Title: "3. ಸಾಮಾನ್ಯೀಕೃತ ಟೋಕನ್ LID",
      task3Desc:
        "ಯೂನಿಕೋಡ್ ಲಿಪಿ, ಅಕ್ಷರ n-gram ML, ರೂಪವಿಜ್ಞಾನ, ಪದಕೋಶ ಮತ್ತು ಸಂದರ್ಭೋಚಿತ ಸೀಕ್ವೆನ್ಸ್ ಮಾದರಿಯ 6-ಹಂತದ ಎಂಜಿನ್.",
      recentTitle: "ಇತ್ತೀಚಿನ ಬ್ರೌಸರ್ ಸೆಷನ್‌ಗಳು",
      recentEmpty: "ಇನ್ನೂ ಯಾವುದೇ ಉಳಿಸಿದ ಸೆಷನ್‌ಗಳಿಲ್ಲ. ಸ್ಥಳೀಯವಾಗಿ ಉಳಿಸಲು ವಿಶ್ಲೇಷಣೆ ನಡೆಸಿ.",
      viewAllHistory: "ಎಲ್ಲಾ ಇತಿಹಾಸ ನೋಡಿ",
    },
    workspace: {
      title: "ವಿಶ್ಲೇಷಣೆ ಕಾರ್ಯಕ್ಷೇತ್ರ",
      subtitle: "POST /analyze ಮೂಲಕ ನೈಜ ಪ್ರೀಪ್ರೊಸೆಸಿಂಗ್, ಸಾಮಾನ್ಯೀಕೃತ LID ಮತ್ತು ಮಾದರಿ ಫಲಿತಾಂಶಗಳು.",
      languagePairLabel: "ಭಾಷಾ ಜೋಡಿ",
      scriptModeLabel: "ಟೋಕನ್ ಪ್ರದರ್ಶನ",
      inputLabel: "ವಾಕ್ಯ ಇನ್‌ಪುಟ್",
      placeholder:
        "ರೋಮನ್ ಅಥವಾ ಮೂಲ ಲಿಪಿಯ ಕೋಡ್-ಮಿಕ್ಸ್ಡ್ ಪಠ್ಯವನ್ನು ನಮೂದಿಸಿ (ಕನ್ನಡ-ಇಂಗ್ಲಿಷ್, ಹಿಂದಿ-ಇಂಗ್ಲಿಷ್)...",
      validationEmpty: "ವಿಶ್ಲೇಷಿಸುವ ಮೊದಲು ಕನಿಷ್ಠ ಒಂದು ಅಕ್ಷರವನ್ನು ನಮೂದಿಸಿ.",
      validationTooLong: "ಇನ್‌ಪುಟ್ 500-ಅಕ್ಷರಗಳ ಮಿತಿಯನ್ನು ಮೀರಿದೆ.",
      shortcutHint: "ಸಲಹೆ: ವಿಶ್ಲೇಷಿಸಲು Ctrl/⌘ + Enter ಒತ್ತಿರಿ.",
      backendErrorTitle: "ಬ್ಯಾಕ್‌ಎಂಡ್ ಲಭ್ಯವಿಲ್ಲ",
      backendErrorBody:
        "/analyze API ಅನ್ನು ತಲುಪಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ನಿಮ್ಮ ಪಠ್ಯ ಸುರಕ್ಷಿತವಾಗಿದೆ — FastAPI ಸರ್ವರ್ ಪ್ರಾರಂಭಿಸಿ ಅಥವಾ ಸೆಟ್ಟಿಂಗ್‌ಗಳಲ್ಲಿ API URL ಪರಿಶೀಲಿಸಿ.",
      noCheckpointNotice:
        "ಸಾಮಾನ್ಯೀಕೃತ ಟೋಕನ್ LID ಮತ್ತು ಕೋಡ್-ಮಿಕ್ಸಿಂಗ್ ಮೆಟ್ರಿಕ್‌ಗಳು ಸಕ್ರಿಯವಾಗಿವೆ. ಭಾವನೆ, ಉದ್ದೇಶ ಮತ್ತು Integrated Gradients ಗಾಗಿ multitask/checkpoints/best ನಲ್ಲಿ ತರಬೇತಿ ಪಡೆದ ಚೆಕ್‌ಪಾಯಿಂಟ್ ಅಗತ್ಯವಿದೆ.",
      baselineNotice:
        "ಸಕ್ರಿಯ ಮಾದರಿ: Phase 4 TF-IDF + Logistic Regression ಬೇಸ್‌ಲೈನ್ ಮತ್ತು Leave-One-Out ವಿವರಣೆ (ನೇರ ಸಾಮಾನ್ಯೀಕೃತ LID ಜೊತೆ). MuRIL + Integrated Gradients ಗಾಗಿ multitask/checkpoints/best ತರಬೇತಿ ನೀಡಿ.",
    },
    results: {
      tokenStripTitle: "ಟೋಕನ್ ಮಟ್ಟದ ಭಾಷಾ ಗುರುತಿಸುವಿಕೆ",
      tokenStripDesc:
        "ಪ್ರತಿ ಟೋಕನ್ 6-ಹಂತದ ಹೈಬ್ರಿಡ್ ಎಂಜಿನ್‌ನಿಂದ ಟ್ಯಾಗ್ ಆಗಿದೆ. ಸಂಭವನೀಯತೆ ನೋಡಲು ಯಾವುದೇ ಚಿಪ್ ಒತ್ತಿರಿ.",
      uncertainTokenBadge: "ಅನಿಶ್ಚಿತ / ಪರಿಶೀಲನೆ",
      uncertainTokensCount: "ಅನಿಶ್ಚಿತ ಟೋಕನ್‌ಗಳು",
      nativeForm: "ಮೂಲ ಲಿಪಿ ರೂಪ",
      lidMethod: "ಗುರುತಿಸುವಿಕೆ ಹಂತ",
      classProbs: "ವರ್ಗ ಸಂಭವನೀಯತೆಗಳು",
      emotionTitle: "ಭಾವನೆ ವಿಶ್ಲೇಷಣೆ (6 ಪ್ರಮಾಣಿತ ವರ್ಗಗಳು)",
      emotionDesc: "MuRIL ಬಹು-ಕಾರ್ಯ ಭಾವನೆ ಹೆಡ್‌ನಿಂದ ಬಹು-ಲೇಬಲ್ ಸಂಭವನೀಯತೆಗಳು.",
      emotionDescBaseline: "TFIDFBaseline + ಎಮೋಜಿ ಭಾವ ಸಂಯೋಜನೆಯಿಂದ ಬಹು-ಲೇಬಲ್ ಸಂಭವನೀಯತೆಗಳು.",
      emotionUnavailable:
        "ಸರ್ವರ್‌ನಲ್ಲಿ ತರಬೇತಿ ಪಡೆದ MultiTaskModel ಚೆಕ್‌ಪಾಯಿಂಟ್ ಲೋಡ್ ಆಗದ ಕಾರಣ ಭಾವನೆ ಮುನ್ಸೂಚನೆಗಳು ಲಭ್ಯವಿಲ್ಲ. ಕೃತಕ ಅಂಕಗಳನ್ನು ತೋರಿಸಲಾಗಿಲ್ಲ.",
      primary: "ಪ್ರಮುಖ",
      secondary: "ದ್ವಿತೀಯ",
      intentTitle: "ಉದ್ದೇಶ ವರ್ಗೀಕರಣ",
      intentDesc: "50% ಅನಿಶ್ಚಿತತೆ ಮಿತಿಯೊಂದಿಗೆ ಏಕ-ಲೇಬಲ್ ಸಂವಹನ ಉದ್ದೇಶ.",
      intentUnavailable:
        "ತರಬೇತಿ ಪಡೆದ MultiTaskModel ಚೆಕ್‌ಪಾಯಿಂಟ್ ಲೋಡ್ ಆಗುವವರೆಗೆ ಉದ್ದೇಶ ಮುನ್ಸೂಚನೆಗಳು ಲಭ್ಯವಿಲ್ಲ.",
      intentUncertainNote:
        "ವಿಶ್ವಾಸ ಮಟ್ಟ 50% ಕ್ಕಿಂತ ಕಡಿಮೆಯಿದೆ. ವಾಕ್ಯವು ಒಂದಕ್ಕಿಂತ ಹೆಚ್ಚು ಉದ್ದೇಶಗಳನ್ನು ಹೊಂದಿರಬಹುದು.",
      accepted: "ಅಂಗೀಕೃತ",
      quarantined: "ಅನಿಶ್ಚಿತ ಗೇಟ್ (<50%)",
      whyTitle: "ಈ ಫಲಿತಾಂಶ ಏಕೆ (ವಿವರಣೆ)",
      whyDescActual:
        "ಲೋಡ್ ಆದ MultiTaskModel ಮೇಲೆ Integrated Gradients ಮೂಲಕ ಟೋಕನ್ ಪ್ರಾಮುಖ್ಯತೆ ಲೆಕ್ಕಾಚಾರ.",
      whyDescBaseline:
        "ಸಕ್ರಿಯ TFIDFBaseline ಮಾದರಿಯ ಮೇಲೆ Leave-One-Token-Out ಸಂವೇದನಾಶೀಲತೆಯಿಂದ ಟೋಕನ್ ಪ್ರಾಮುಖ್ಯತೆ ಲೆಕ್ಕಾಚಾರ.",
      whyDescUnavailable:
        "Integrated Gradients ವಿವರಣೆಗೆ MultiTaskModel ಚೆಕ್‌ಪಾಯಿಂಟ್ ಅಗತ್ಯವಿದೆ. ಕೃತಕ ಷೇಡಿಂಗ್ ನಿಷ್ಕ್ರಿಯಗೊಳಿಸಲಾಗಿದೆ.",
      attributionWeight: "IG ಕೊಡುಗೆ",
      codemixTitle: "ಕೋಡ್-ಮಿಕ್ಸಿಂಗ್ ವಿಶ್ಲೇಷಣೆ",
      codemixDesc: "ಗ್ಯಾಂಬ್ಯಾಕ್ ಮತ್ತು ದಾಸ್ (2014) ಕೋಡ್-ಮಿಕ್ಸಿಂಗ್ ಸೂಚ್ಯಂಕ ಮತ್ತು ಭಾಷಾ ಬದಲಾವಣೆ ರೇಖೆ.",
      cmiScore: "ಕೋಡ್-ಮಿಕ್ಸಿಂಗ್ ಸೂಚ್ಯಂಕ",
      switchPoints: "ಬದಲಾವಣೆ ಬಿಂದುಗಳು",
      detectedPair: "ಪತ್ತೆಯಾದ ಜೋಡಿ",
      tokenDistribution: "ಟೋಕನ್ ವಿತರಣೆ",
      switchTimeline: "ಭಾಷಾ ಬದಲಾವಣೆ ಟೈಮ್‌ಲೈನ್",
      emojiTitle: "ಎಮೋಜಿ ಸಂಕೇತಗಳು",
      emojiEmpty: "ಈ ವಾಕ್ಯದಲ್ಲಿ ಯಾವುದೇ ಎಮೋಜಿ ಪತ್ತೆಯಾಗಿಲ್ಲ.",
      valenceLabel: "ಪದಕೋಶ ಭಾವ ಮೌಲ್ಯ",
    },
    compare: {
      title: "ಹೋಲಿಕೆ ಮೋಡ್",
      desc: "LID ವಿತರಣೆ, CMI ಮತ್ತು ಫಲಿತಾಂಶಗಳನ್ನು ಹೋಲಿಸಲು ಎರಡು ವಾಕ್ಯಗಳನ್ನು ಪಕ್ಕಪಕ್ಕದಲ್ಲಿ ಚಲಾಯಿಸಿ.",
      utteranceA: "ವಾಕ್ಯ A",
      utteranceB: "ವಾಕ್ಯ B",
      runCompare: "ಎರಡನ್ನೂ ಹೋಲಿಸಿ",
      comparing: "ಹೋಲಿಸಲಾಗುತ್ತಿದೆ…",
      tokenDiffs: "ಟೋಕನ್ ಟ್ಯಾಗ್ ಹೋಲಿಕೆ",
    },
    robustness: {
      title: "ಕಾಗುಣಿತ ದೃಢತೆ ಪರೀಕ್ಷೆ",
      desc: "ರೋಮನ್ ಕಾಗುಣಿತವನ್ನು ಬದಲಾಯಿಸಿ ನಿಜವಾದ ಬ್ಯಾಕ್‌ಎಂಡ್ ಪೈಪ್‌ಲೈನ್ ಚಲಾಯಿಸುತ್ತದೆ ಮತ್ತು ಸ್ಥಿರತೆಯನ್ನು ಅಳೆಯುತ್ತದೆ.",
      sliderLabel: "ಕಾಗುಣಿತ ಬದಲಾವಣೆ ತೀವ್ರತೆ",
      perturbedPreview: "/analyze ಗೆ ಕಳುಹಿಸಲಾದ ಬದಲಾದ ಪಠ್ಯ",
      lidStability: "ಮೂಲದೊಂದಿಗೆ LID ಹೋಲಿಕೆ",
      cmiDelta: "CMI ಬದಲಾವಣೆ",
      neuralDelta: "ಬದಲಾದ ಭಾವನೆ ಮತ್ತು ಉದ್ದೇಶ",
      neuralUnavailableShort: "ನ್ಯೂರಲ್ ಹೆಡ್‌ಗಳು ಲಭ್ಯವಿಲ್ಲ (LID ಮತ್ತು CMI ನೇರವಾಗಿ ಅಳೆಯಲಾಗಿದೆ)",
    },
    history: {
      title: "ವಿಶ್ಲೇಷಣೆ ಇತಿಹಾಸ",
      privacyNotice: "ನಿಮ್ಮ ವಿಶ್ಲೇಷಣೆ ಇತಿಹಾಸವು ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಮಾತ್ರ ಸಂಗ್ರಹವಾಗುತ್ತದೆ. ಯಾವುದೇ ಖಾತೆಯ ಅಗತ್ಯವಿಲ್ಲ.",
      countLabel: "ಉಳಿಸಿದ ಸೆಷನ್‌ಗಳು",
      clearAll: "ಎಲ್ಲಾ ಇತಿಹಾಸ ಅಳಿಸಿ",
      confirmTitle: "ಎಲ್ಲಾ ಬ್ರೌಸರ್ ಇತಿಹಾಸವನ್ನು ಅಳಿಸಬೇಕೆ?",
      confirmBody:
        "ಇದು ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಸ್ಥಳೀಯವಾಗಿ ಉಳಿಸಿದ ಎಲ್ಲಾ ವಿಶ್ಲೇಷಣೆಗಳನ್ನು ಶಾಶ್ವತವಾಗಿ ಅಳಿಸುತ್ತದೆ.",
      emptyTitle: "ಇನ್ನೂ ಯಾವುದೇ ಉಳಿಸಿದ ವಿಶ್ಲೇಷಣೆಗಳಿಲ್ಲ",
      emptyBody:
        "ಪೂರ್ಣಗೊಂಡ ವಿಶ್ಲೇಷಣೆಗಳು ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಉಳಿಯುತ್ತವೆ.",
      quotaWarning:
        "ಬ್ರೌಸರ್ ಸಂಗ್ರಹ ಮಿತಿ ತಲುಪಿದೆ; ಹಳೆಯ ಸೆಷನ್‌ಗಳನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ತೆಗೆದುಹಾಕಲಾಗಿದೆ.",
    },
    examples: {
      title: "ಉದಾಹರಣೆಗಳ ಗ್ಯಾಲರಿ",
      subtitle:
        "ಕನ್ನಡ-ಇಂಗ್ಲಿಷ್, ಹಿಂದಿ-ಇಂಗ್ಲಿಷ್, ಇಂಗ್ಲಿಷ್ ಮತ್ತು ಅಪರಿಚಿತ/ಸಂದಿಗ್ಧ ವಾಕ್ಯಗಳು. ಆಯ್ಕೆ ಮಾಡಿದಾಗ ನೇರ /analyze ಚಲಿಸುತ್ತದೆ—ಪೂರ್ವನಿರ್ಧರಿತ ಉತ್ತರಗಳಿಲ್ಲ.",
    },
    about: {
      title: "ಮನ್ ಲೆನ್ಸ್ ಮತ್ತು ಮಾದರಿ ವಿನ್ಯಾಸ",
      subtitle: "ಪ್ರೀಪ್ರೊಸೆಸಿಂಗ್, 6-ಹಂತದ ಸಾಮಾನ್ಯೀಕೃತ LID ಮತ್ತು ಬಹು-ಕಾರ್ಯ ಮಾದರಿಯ ಪಾರದರ್ಶಕ ವಿವರಣೆ.",
      lidSectionTitle: "ಸಾಮಾನ್ಯೀಕೃತ 6-ಹಂತದ ಭಾಷಾ ಗುರುತಿಸುವಿಕೆ",
      lidSectionBody:
        "ಯೂನಿಕೋಡ್ ಲಿಪಿಯನ್ನು ಭಾಷೆಯಿಂದ ಪ್ರತ್ಯೇಕಿಸಲಾಗಿದೆ: ಲ್ಯಾಟಿನ್ ಲಿಪಿ ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಇಂಗ್ಲಿಷ್ ಆಗುವುದಿಲ್ಲ. ಲಿಪಿ ಗುರುತಿಸುವಿಕೆ, TF-IDF char n-gram (2–5) ಮಾದರಿ, ಕನ್ನಡ/ಹಿಂದಿ/ಇಂಗ್ಲಿಷ್ ರೂಪವಿಜ್ಞಾನ, ಸಂದರ್ಭೋಚಿತ ಸೀಕ್ವೆನ್ಸ್ ಮಾದರಿ ಮತ್ತು ಎಂಟ್ರೊಪಿ ಅನಿಶ್ಚಿತತೆಯನ್ನು ಸಂಯೋಜಿಸುತ್ತದೆ.",
      multitaskTitle: "ಹಂತ 5–6 ಬಹು-ಕಾರ್ಯ ವಿನ್ಯಾಸ",
      multitaskBody:
        "ಹಂಚಿದ MuRIL-base ಎನ್‌ಕೋಡರ್ ಜೊತೆಗೆ ಭಾವನೆ, ಉದ್ದೇಶ ಮತ್ತು ಟೋಕನ್ LID ಹೆಡ್‌ಗಳು, Kendall ಅನಿಶ್ಚಿತತೆ ತೂಕ ಮತ್ತು Integrated Gradients.",
      limitsTitle: "ಪ್ರಾಮಾಣಿಕ ಮಿತಿಗಳು",
      limitsList: [
        "DravidianCodeMix ಕನ್ನಡ-ಇಂಗ್ಲಿಷ್ ಡೇಟಾದಲ್ಲಿ ಸಾರ್ವಜನಿಕ ಟೋಕನ್-ಮಟ್ಟದ ಗೋಲ್ಡ್ LID ಲೇಬಲ್‌ಗಳಿಲ್ಲ; ಪ್ರಮಾಣಾತ್ಮಕ ಮೌಲ್ಯಮಾಪನವು SemEval-2020 ಮತ್ತು ಹೊರಗಿಟ್ಟ OOV ಪದಗಳನ್ನು ಅವಲಂಬಿಸಿದೆ.",
        "multitask/checkpoints/best ಲಭ್ಯವಿಲ್ಲದಿದ್ದರೆ, ಭಾವನೆ, ಉದ್ದೇಶ ಮತ್ತು Integrated Gradients ಕೃತಕ ಅಂಕಗಳ ಬದಲಿಗೆ ಲಭ್ಯವಿಲ್ಲ ಎಂದು ತೋರಿಸಲಾಗುತ್ತದೆ.",
        "ಚಿಕ್ಕ 2–3 ಅಕ್ಷರದ ಪದಗಳು ಸಂದರ್ಭದ ಮೇಲೆ ಅವಲಂಬಿತವಾಗಿದ್ದು ಕಡಿಮೆ ಮಾರ್ಜಿನ್‌ನಲ್ಲಿ ಪರಿಶೀಲನೆಗೆ ಗುರುತಿಸಲ್ಪಡುತ್ತವೆ.",
      ],
    },
    settings: {
      title: "ಸೆಟ್ಟಿಂಗ್‌ಗಳು",
      subtitle: "ಥೀಮ್, ಭಾಷೆ ಮತ್ತು ಬ್ಯಾಕ್‌ಎಂಡ್ ಎಂಡ್‌ಪಾಯಿಂಟ್ ಅನ್ನು ಹೊಂದಿಸಿ.",
      apiUrlLabel: "ಬ್ಯಾಕ್‌ಎಂಡ್ API ಬೇಸ್ URL",
      apiUrlHelp:
        "POST /analyze ಒದಗಿಸುವ FastAPI ಸರ್ವರ್ ವಿಳಾಸ. ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಮಾತ್ರ ಉಳಿಯುತ್ತದೆ; ಯಾವುದೇ API ಕೀಗಳನ್ನು ಸಂಗ್ರಹಿಸಲಾಗುವುದಿಲ್ಲ.",
      saveUrl: "ಎಂಡ್‌ಪಾಯಿಂಟ್ ಅನ್ವಯಿಸಿ",
      resetUrl: "ಡೀಫಾಲ್ಟ್ ಮರುಹೊಂದಿಸಿ",
      savedToast: "ಎಂಡ್‌ಪಾಯಿಂಟ್ ನವೀಕರಿಸಲಾಗಿದೆ.",
    },
    footer: {
      disclaimer:
        "ಫಲಿತಾಂಶಗಳು ಸಂಭವನೀಯವಾಗಿವೆ, ವೈದ್ಯಕೀಯವಲ್ಲ. ಮಾನಸಿಕ ಆರೋಗ್ಯ ರೋಗನಿರ್ಣಯ ಅಥವಾ ನೇಮಕಾತಿಗಾಗಿ ಬಳಸಬೇಡಿ.",
      privacy: "ಸರ್ವರ್‌ನಲ್ಲಿ ಯಾವುದೇ ವೈಯಕ್ತಿಕ ಪಠ್ಯವನ್ನು ಸಂಗ್ರಹಿಸಲಾಗುವುದಿಲ್ಲ ಅಥವಾ ಲಾಗ್ ಮಾಡಲಾಗುವುದಿಲ್ಲ.",
      latency: "ವಿಳಂಬ",
    },
    translation: {
      title: "ಸಂಪೂರ್ಣ ವಾಕ್ಯ ಏಕ-ಭಾಷಾ ಅನುವಾದ",
      askPrompt: "ಈ ವಾಕ್ಯವನ್ನು ನೀವು ಯಾವ ಭಾಷೆಗೆ ಅನುವಾದಿಸಲು ಬಯಸುತ್ತೀರಿ?",
      selectPlaceholder: "ಅನುವಾದ: ಮೂಲ ಪಠ್ಯ ಉಳಿಸಿ",
      langEn: "ಸಂಪೂರ್ಣವಾಗಿ ಇಂಗ್ಲಿಷ್ (English) ಗೆ ಅನುವಾದಿಸಿ",
      langHi: "ಸಂಪೂರ್ಣವಾಗಿ ಹಿಂದಿ (हिंदी) ಗೆ ಅನುವಾದಿಸಿ",
      langKn: "ಸಂಪೂರ್ಣವಾಗಿ ಕನ್ನಡಕ್ಕೆ ಅನುವಾದಿಸಿ",
      translating: "ಸಂಪೂರ್ಣ ವಾಕ್ಯವನ್ನು ಅನುವಾದಿಸಲಾಗುತ್ತಿದೆ…",
      chooseHint:
        "ಈ ಕೋಡ್-ಮಿಕ್ಸ್ಡ್ ವಾಕ್ಯವನ್ನು ಸಂಪೂರ್ಣವಾಗಿ ಒಂದೇ ಭಾಷೆಗೆ ಬದಲಾಯಿಸಲು ಮೇಲೆ English, हिंदी ಅಥವಾ ಕನ್ನಡ ಆಯ್ಕೆಮಾಡಿ.",
      methodOnline: "LID-ಆಧಾರಿತ ಪಿವಟ್ + ಆನ್‌ಲೈನ್ ಅನುವಾದಕ",
      methodOffline: "LID-ಆಧಾರಿತ ದ್ವಿಭಾಷಾ ಪದ ಅನುವಾದಕ",
      wordBreakdown: "ಪತ್ತೆಯಾದ ಪದ ಮ್ಯಾಪಿಂಗ್",
      copy: "ನಕಲಿಸಿ",
      copied: "ನಕಲಾಗಿದೆ",
    },
  },
};
