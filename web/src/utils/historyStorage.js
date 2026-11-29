const HISTORY_STORAGE_KEY = "mann_lens_history_v1";
const MAX_HISTORY_ITEMS = 50;

export function loadHistory() {
  try {
    const raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function persistList(items) {
  let working = [...items];
  while (working.length >= 0) {
    try {
      window.localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(working));
      return { ok: true, items: working, truncated: working.length < items.length };
    } catch (err) {
      if (working.length <= 1) {
        return {
          ok: false,
          items,
          error: err?.name === "QuotaExceededError" ? "quota_exceeded" : "storage_error",
        };
      }
      // Drop oldest entry to satisfy browser storage quota
      working = working.slice(0, working.length - 1);
    }
  }
  return { ok: false, items, error: "storage_error" };
}

export function saveHistorySession({ text, languagePair, scriptMode, result }) {
  const trimmed = (text || "").trim();
  if (!trimmed || !result) return { ok: false, items: loadHistory() };

  const current = loadHistory();
  const entry = {
    id: `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
    timestamp: new Date().toISOString(),
    text: trimmed,
    languagePair: languagePair || "auto",
    scriptMode: scriptMode || "roman",
    modelInfo: result.model_info || null,
    result,
  };

  // Deduplicate immediate identical consecutive text
  const filtered = current.filter(
    (item, idx) => !(idx === 0 && item.text === trimmed && item.languagePair === entry.languagePair)
  );
  const next = [entry, ...filtered].slice(0, MAX_HISTORY_ITEMS);
  return persistList(next);
}

export function deleteHistorySession(id) {
  const current = loadHistory();
  const next = current.filter((item) => item.id !== id);
  return persistList(next);
}

export function clearAllHistory() {
  try {
    window.localStorage.removeItem(HISTORY_STORAGE_KEY);
    return { ok: true, items: [] };
  } catch {
    return { ok: false, items: loadHistory(), error: "storage_error" };
  }
}
