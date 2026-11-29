export const EMOTION_META = {
  stress_frustration: {
    key: "stress_frustration",
    label: "Stress / Frustration",
    color: "#EA7E3B",
    textDark: "#FDBA74",
    textLight: "#9A3412",
    bgTint: "rgba(234, 126, 59, 0.14)",
    borderTint: "rgba(234, 126, 59, 0.42)",
  },
  sadness: {
    key: "sadness",
    label: "Sadness",
    color: "#6384E8",
    textDark: "#BACBFA",
    textLight: "#1E40AF",
    bgTint: "rgba(99, 132, 232, 0.14)",
    borderTint: "rgba(99, 132, 232, 0.42)",
  },
  joy: {
    key: "joy",
    label: "Joy",
    color: "#D97706",
    textDark: "#FCD34D",
    textLight: "#92400E",
    bgTint: "rgba(217, 119, 6, 0.15)",
    borderTint: "rgba(217, 119, 6, 0.42)",
  },
  anger: {
    key: "anger",
    label: "Anger",
    color: "#E05246",
    textDark: "#FCA5A5",
    textLight: "#991B1B",
    bgTint: "rgba(224, 82, 70, 0.14)",
    borderTint: "rgba(224, 82, 70, 0.42)",
  },
  fear: {
    key: "fear",
    label: "Fear",
    color: "#8B5CF6",
    textDark: "#DDD6FE",
    textLight: "#5B21B6",
    bgTint: "rgba(139, 92, 246, 0.14)",
    borderTint: "rgba(139, 92, 246, 0.42)",
  },
  neutral: {
    key: "neutral",
    label: "Neutral",
    color: "#78716C",
    textDark: "#D6D3D1",
    textLight: "#44403C",
    bgTint: "rgba(120, 113, 108, 0.14)",
    borderTint: "rgba(120, 113, 108, 0.36)",
  },
};

export const EMOTION_KEYS = [
  "stress_frustration",
  "sadness",
  "joy",
  "anger",
  "fear",
  "neutral",
];

export const INTENT_META = {
  seeking_motivation: {
    label: "Seeking Motivation",
    hint: "Looking for encouragement, reassurance, or stamina to keep going.",
  },
  seeking_help: {
    label: "Seeking Help",
    hint: "Directly requesting assistance, troubleshooting, or support.",
  },
  venting: {
    label: "Venting",
    hint: "Expressing built-up emotion or frustration without a direct ask.",
  },
  asking_information: {
    label: "Asking Information",
    hint: "Querying facts, steps, schedules, or clarification.",
  },
  making_request: {
    label: "Making Request",
    hint: "Polite or direct action request toward someone.",
  },
  gratitude: {
    label: "Gratitude",
    hint: "Expressing thanks, appreciation, or relief.",
  },
  uncertain: {
    label: "Uncertain",
    hint: "Confidence is below 50% — utterance may span multiple intents.",
  },
};

export const LANG_META = {
  KN: {
    tag: "KN",
    name: "Kannada",
    color: "#D97706",
    bg: "rgba(245, 158, 11, 0.14)",
    border: "rgba(245, 158, 11, 0.42)",
    textDark: "#FDE68A",
    textLight: "#92400E",
  },
  HI: {
    tag: "HI",
    name: "Hindi",
    color: "#E11D48",
    bg: "rgba(244, 63, 94, 0.13)",
    border: "rgba(244, 63, 94, 0.40)",
    textDark: "#FECDD3",
    textLight: "#9F1239",
  },
  EN: {
    tag: "EN",
    name: "English",
    color: "#6366F1",
    bg: "rgba(99, 102, 241, 0.13)",
    border: "rgba(99, 102, 241, 0.38)",
    textDark: "#C7D2FE",
    textLight: "#3730A3",
  },
  EMOJI: {
    tag: "EMOJI",
    name: "Emoji",
    color: "#EA580C",
    bg: "rgba(249, 115, 22, 0.13)",
    border: "rgba(249, 115, 22, 0.38)",
    textDark: "#FED7AA",
    textLight: "#9A3412",
  },
  OTHER: {
    tag: "OTHER",
    name: "Punct / Other",
    color: "#71717A",
    bg: "rgba(113, 113, 122, 0.13)",
    border: "rgba(113, 113, 122, 0.34)",
    textDark: "#D4D4D8",
    textLight: "#3F3F46",
  },
};

export const GALLERY_EXAMPLES = [
  {
    id: "kn-en-oov",
    category: "Kannada-English · Unseen & Inflected",
    pair: "kannada_english",
    badge: "KN + EN",
    text: "nanu matte college ge hogtini 😭 deadline miss aytu aadre try madthidini",
  },
  {
    id: "kn-en-native",
    category: "Kannada-English · Mixed Native + Roman",
    pair: "kannada_english",
    badge: "KN + EN",
    text: "ಇವತ್ತು class ide, swalpa wait maadi guru please 🙏",
  },
  {
    id: "hi-en-work",
    category: "Hindi-English · Technical Frustration",
    pair: "hindi_english",
    badge: "HI + EN",
    text: "Yaar subah se server crash ho raha hai 😤 please koi jaldi fix batao na!",
  },
  {
    id: "hi-en-gratitude",
    category: "Hindi-English · Relief & Appreciation",
    pair: "hindi_english",
    badge: "HI + EN",
    text: "Bahut shukriya bhai, assignment aaj complete ho gaya 🎉",
  },
  {
    id: "mixed-ambig",
    category: "Cross-Lingual Insertion & Homographs",
    pair: "auto",
    badge: "MIXED",
    text: "I am matte busy today, meeting ke baad call karna.",
  },
  {
    id: "en-clean",
    category: "English Control",
    pair: "auto",
    badge: "EN",
    text: "I will attend the meeting. Please send the assignment.",
  },
];
