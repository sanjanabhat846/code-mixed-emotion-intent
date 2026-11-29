/**
 * Mann Lens — Central Configuration
 *
 * Update API_BASE_URL (or set VITE_API_URL in .env) to point to a live
 * /analyze backend. When unreachable or disabled, Mann Lens automatically
 * uses its built-in deterministic code-mixed analyzer fallback.
 */
export const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://localhost:8000";

export const ANALYZE_ENDPOINT = `${API_BASE_URL.replace(/\/+$/, "")}/analyze`;

export const API_TIMEOUT_MS = 3500;
export const AUTO_ANALYZE_DEBOUNCE_MS = 600;
export const MAX_INPUT_CHARS = 500;
