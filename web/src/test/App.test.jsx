import React from "react";
import { describe, it, expect, beforeEach, vi } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";
import { ThemeProvider } from "../context/ThemeContext";
import { I18nProvider } from "../context/I18nContext";
import App from "../App";

function renderApp() {
  return render(
    <ThemeProvider>
      <I18nProvider>
        <App />
      </I18nProvider>
    </ThemeProvider>
  );
}

const SAMPLE_LIVE_RESPONSE = {
  original_text: "nanu matte college ge hogtini 😭",
  normalized_text: "nanu matte college ge hogtini 😭",
  emotions: {
    anger: 0.04,
    fear: 0.05,
    joy: 0.08,
    neutral: 0.11,
    sadness: 0.42,
    stress_frustration: 0.30,
  },
  primary_emotion: "sadness",
  secondary_emotion: "stress_frustration",
  intent: {
    label: "venting",
    confidence: 0.44,
    is_uncertain: true,
    threshold: 0.5,
    source: "multitask_model",
  },
  tokens: [
    {
      text: "nanu",
      normalized: "nanu",
      lang: "KN",
      confidence: 0.94,
      probabilities: { KN: 0.94, HI: 0.04, EN: 0.02 },
      native: "ನಾನು",
      importance: 0.25,
      method: "lexicon",
      is_ambiguous: false,
      requires_review: false,
      uncertain: false,
      script: "LATIN",
    },
    {
      text: "matte",
      normalized: "matte",
      lang: "KN",
      confidence: 0.72,
      probabilities: { KN: 0.72, HI: 0.12, EN: 0.16 },
      native: "ಮತ್ತೆ",
      importance: 0.12,
      method: "hybrid_context",
      is_ambiguous: true,
      requires_review: true,
      uncertain: true,
      script: "LATIN",
    },
    {
      text: "college",
      normalized: "college",
      lang: "EN",
      confidence: 0.96,
      probabilities: { KN: 0.02, HI: 0.02, EN: 0.96 },
      native: null,
      importance: 0.18,
      method: "lexicon",
      is_ambiguous: false,
      requires_review: false,
      uncertain: false,
      script: "LATIN",
    },
    {
      text: "😭",
      normalized: "😭",
      lang: "EMOJI",
      confidence: 1.0,
      probabilities: { EMOJI: 1.0 },
      native: null,
      importance: 0.45,
      method: "unicode_emoji",
      is_ambiguous: false,
      requires_review: false,
      uncertain: false,
      script: "EMOJI",
    },
  ],
  language_pair: "Kannada + English",
  cmi: 0.33,
  cmi_percent: 33.3,
  switch_points: 2,
  token_distribution: { KN: 2, EN: 1, EMOJI: 1 },
  emoji: [{ char: "😭", description: "loudly crying face", valence: -0.7, is_emoticon: false }],
  explainability: {
    available: true,
    method: "integrated_gradients",
    source: "multitask_model",
  },
  model_info: {
    lid_engine: "HybridCodeMixedLID_v2",
    lid_type: "script+ngram_ml+morphology+hmm_context+lexicon",
    emotion_intent_model: "MultiTaskModel (Loaded)",
    is_neural_model_loaded: true,
    checkpoint_path: "multitask/checkpoints/best",
    supported_emotions: ["anger", "fear", "joy", "neutral", "sadness", "stress_frustration"],
  },
  latency_ms: 42.1,
};

describe("Mann Lens Dashboard Integration", () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.className = "";
    document.documentElement.lang = "en";
    vi.restoreAllMocks();
  });

  it("renders dashboard and switches across sidebar views", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ status: "ok", is_neural_model_loaded: false }),
      })
    );

    renderApp();
    expect(screen.getByText(/Understand Indian Code-Mixed Discourse/i)).toBeInTheDocument();

    fireEvent.click(screen.getAllByRole("button", { name: /Examples Gallery/i })[0]);
    expect(await screen.findByText(/Curated Kannada-English/i)).toBeInTheDocument();

    fireEvent.click(screen.getAllByRole("button", { name: /About the Model/i })[0]);
    expect(await screen.findByText(/Generalized 6-Layer Language Identification/i)).toBeInTheDocument();
  });

  it("toggles dark and light themes and persists preference in localStorage", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ status: "ok" }),
      })
    );

    renderApp();
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    const themeBtn = screen.getByRole("button", { name: /^Light$/i });
    fireEvent.click(themeBtn);
    expect(document.documentElement.classList.contains("light")).toBe(true);
    expect(localStorage.getItem("mann_lens_theme")).toBe("light");
  });

  it("switches UI translations between EN, HI, and KN without altering user text", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ status: "ok" }),
      })
    );

    renderApp();
    fireEvent.click(screen.getAllByRole("button", { name: /Analyze Text/i })[0]);
    const textarea = await screen.findByLabelText(/Utterance Input/i);
    fireEvent.change(textarea, { target: { value: "custom mixed sentence yenu guru" } });

    const localeSelect = screen.getByLabelText(/UI Language/i);
    fireEvent.change(localeSelect, { target: { value: "hi" } });
    expect(document.documentElement.lang).toBe("hi");
    expect(screen.getByRole("heading", { name: /विश्लेषण वर्कस्पेस/i })).toBeInTheDocument();
    expect(textarea.value).toBe("custom mixed sentence yenu guru");

    fireEvent.change(localeSelect, { target: { value: "kn" } });
    expect(document.documentElement.lang).toBe("kn");
    expect(screen.getByRole("heading", { name: /ವಿಶ್ಲೇಷಣೆ ಕಾರ್ಯಕ್ಷೇತ್ರ/i })).toBeInTheDocument();
    expect(textarea.value).toBe("custom mixed sentence yenu guru");
  });

  it("renders 6 canonical emotions, <50% uncertain intent gate, uncertain token popover, and saves browser history", async () => {
    const fetchMock = vi.fn(async (url) => {
      if (String(url).includes("/health")) {
        return {
          ok: true,
          json: async () => ({ status: "ok", is_neural_model_loaded: true }),
        };
      }
      return {
        ok: true,
        json: async () => SAMPLE_LIVE_RESPONSE,
      };
    });
    vi.stubGlobal("fetch", fetchMock);

    renderApp();
    fireEvent.click(screen.getAllByRole("button", { name: /Analyze Text/i })[0]);
    const textarea = await screen.findByLabelText(/Utterance Input/i);
    fireEvent.change(textarea, { target: { value: "nanu matte college ge hogtini 😭" } });
    fireEvent.click(screen.getByRole("button", { name: /^Analyze$/i }));

    // Wait for results to render
    expect(await screen.findByText(/Token-Level Language Identification/i)).toBeInTheDocument();
    expect(screen.getByText(/Emotion Analysis \(6 Canonical Classes\)/i)).toBeInTheDocument();
    // Should never render fabricated 7th surprise emotion
    expect(screen.queryByText(/^Surprise$/i)).not.toBeInTheDocument();
    // Intent confidence < 0.50 triggers uncertain note
    expect(screen.getByText(/Confidence is below 50%/i)).toBeInTheDocument();

    // Open uncertain token popover for "matte"
    const matteBtn = screen.getByRole("button", { name: /matte, Kannada, 72%/i });
    fireEvent.click(matteBtn);
    expect(await screen.findByText(/Uncertain \/ Review/i)).toBeInTheDocument();

    // Verify browser history saved and survives navigation, reopen, delete, clear all confirmation
    fireEvent.click(screen.getAllByRole("button", { name: /Analysis History/i })[0]);
    const privacyNotices = await screen.findAllByText(
      /Your analysis history is stored only in this browser\. No account is required\./i
    );
    expect(privacyNotices.length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText(/1 saved sessions/i)).toBeInTheDocument();

    // Test Clear All confirmation modal
    fireEvent.click(screen.getByRole("button", { name: /Clear All History/i }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.click(within(dialog).getByRole("button", { name: /Confirm/i }));
    expect(await screen.findByText(/No Saved Analyses Yet/i)).toBeInTheDocument();
  });

  it("shows explicit unavailable state when neural checkpoint is absent rather than fabricating emotion scores", async () => {
    const fetchMock = vi.fn(async (url) => {
      if (String(url).includes("/health")) {
        return { ok: true, json: async () => ({ status: "ok", is_neural_model_loaded: false }) };
      }
      return {
        ok: true,
        json: async () => ({
          ...SAMPLE_LIVE_RESPONSE,
          emotions: null,
          primary_emotion: null,
          secondary_emotion: null,
          intent: null,
          explainability: { available: false, reason: "no checkpoint" },
          model_info: {
            ...SAMPLE_LIVE_RESPONSE.model_info,
            is_neural_model_loaded: false,
          },
        }),
      };
    });
    vi.stubGlobal("fetch", fetchMock);

    renderApp();
    fireEvent.click(screen.getAllByRole("button", { name: /Analyze Text/i })[0]);
    fireEvent.click(await screen.findByRole("button", { name: /^Analyze$/i }));

    expect(
      await screen.findByText(/Emotion predictions are unavailable because no trained MultiTaskModel checkpoint is loaded/i)
    ).toBeInTheDocument();
  });

  it("preserves user input and shows actionable Retry error when backend is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockRejectedValue(new TypeError("Failed to fetch"))
    );

    renderApp();
    fireEvent.click(screen.getAllByRole("button", { name: /Analyze Text/i })[0]);
    const textarea = await screen.findByLabelText(/Utterance Input/i);
    fireEvent.change(textarea, { target: { value: "keep this text safe" } });
    fireEvent.click(screen.getByRole("button", { name: /^Analyze$/i }));

    expect(await screen.findByText(/Backend Inference Unavailable/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Retry/i })).toBeInTheDocument();
    expect(textarea.value).toBe("keep this text safe");
    expect(screen.queryByText(/Token-Level Language Identification/i)).not.toBeInTheDocument();
  });
});
