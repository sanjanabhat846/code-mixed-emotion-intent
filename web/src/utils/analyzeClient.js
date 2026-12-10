import { API_BASE_URL, API_TIMEOUT_MS } from "../config";

const API_URL_STORAGE_KEY = "mann_lens_api_url";

export function getConfiguredApiBaseUrl() {
  try {
    const saved = window.localStorage.getItem(API_URL_STORAGE_KEY);
    if (saved && saved.trim()) return saved.trim().replace(/\/+$/, "");
  } catch {
    // Ignore storage errors
  }
  return API_BASE_URL.replace(/\/+$/, "");
}

export function setConfiguredApiBaseUrl(url) {
  const clean = (url || "").trim().replace(/\/+$/, "");
  try {
    if (clean) {
      window.localStorage.setItem(API_URL_STORAGE_KEY, clean);
    } else {
      window.localStorage.removeItem(API_URL_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors
  }
  return getConfiguredApiBaseUrl();
}

/**
 * Call POST /analyze on the FastAPI backend.
 * Never fabricates model predictions if the backend fails or is unreachable.
 * Never logs or persists user input text.
 */
export async function analyzeUtterance(text, languagePair = "auto", translateTo = null) {
  const baseUrl = getConfiguredApiBaseUrl();
  const endpoint = `${baseUrl}/analyze`;
  const started = performance.now();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), API_TIMEOUT_MS);

  const payload = {
    text,
    language_pair: languagePair === "auto" ? null : languagePair,
  };
  if (translateTo && translateTo !== "none") {
    payload.translate_to = translateTo;
  }

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status} from ${endpoint}`);
    }

    const data = await response.json();
    const latencyMs =
      typeof data.latency_ms === "number"
        ? Math.round(data.latency_ms)
        : Math.max(1, Math.round(performance.now() - started));

    return { ok: true, data, latencyMs, endpoint };
  } catch (err) {
    return {
      ok: false,
      error: err?.name === "AbortError" ? "Request timed out" : err?.message || "Network error",
      endpoint,
    };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Call POST /translate to translate a code-mixed utterance completely into one target language ('en' | 'hi' | 'kn').
 */
export async function translateUtterance(text, targetLanguage = "en") {
  const baseUrl = getConfiguredApiBaseUrl();
  const endpoint = `${baseUrl}/translate`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), API_TIMEOUT_MS);

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        target_language: targetLanguage,
      }),
      signal: controller.signal,
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status} from ${endpoint}`);
    }

    const data = await response.json();
    return { ok: true, data, endpoint };
  } catch (err) {
    return {
      ok: false,
      error: err?.name === "AbortError" ? "Request timed out" : err?.message || "Network error",
      endpoint,
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function checkBackendHealth() {
  const baseUrl = getConfiguredApiBaseUrl();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2000);
  try {
    const resp = await fetch(`${baseUrl}/health`, { signal: controller.signal });
    if (!resp.ok) return { online: false };
    const data = await resp.json();
    return { online: true, ...data };
  } catch {
    return { online: false };
  } finally {
    clearTimeout(timer);
  }
}
