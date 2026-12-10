/**
 * Mann Lens — Central Configuration
 *
 * Update API_BASE_URL (or set VITE_API_URL in .env) to point to the live
 * FastAPI backend exposing /health, /analyze, and /translate.
 */
export const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://localhost:8000";

export const ANALYZE_ENDPOINT = `${API_BASE_URL.replace(/\/+$/, "")}/analyze`;

export const API_TIMEOUT_MS = 12000;
export const AUTO_ANALYZE_DEBOUNCE_MS = 600;
export const MAX_INPUT_CHARS = 500;
