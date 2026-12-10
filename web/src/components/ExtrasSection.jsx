import React, { useEffect, useState } from "react";
import { GitCompare, Sliders, AlertTriangle } from "lucide-react";
import { EMOTION_META, GALLERY_EXAMPLES, INTENT_META } from "../constants/metadata";
import { analyzeUtterance } from "../utils/analyzeClient";
import { perturbSpelling } from "../utils/spellingPerturb";
import { useI18n } from "../context/I18nContext";

export function ExtrasSection({ baseText, baseResult, languagePair = "auto" }) {
  const { t } = useI18n();
  const [activeTab, setActiveTab] = useState("robustness");

  // Robustness testing state (uses real /analyze backend)
  const [noiseLevel, setNoiseLevel] = useState(0);
  const [perturbedText, setPerturbedText] = useState(baseText);
  const [perturbedResult, setPerturbedResult] = useState(baseResult);
  const [perturbing, setPerturbing] = useState(false);
  const [perturbError, setPerturbError] = useState(null);

  // Compare state
  const [compareA, setCompareA] = useState(GALLERY_EXAMPLES[0].text);
  const [compareB, setCompareB] = useState(GALLERY_EXAMPLES[2].text);
  const [resA, setResA] = useState(null);
  const [resB, setResB] = useState(null);
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState(null);

  useEffect(() => {
    let cancelled = false;
    if (noiseLevel === 0) {
      setPerturbedText(baseText);
      setPerturbedResult(baseResult);
      setPerturbError(null);
      setPerturbing(false);
      return;
    }

    const nextText = perturbSpelling(baseText, noiseLevel);
    setPerturbedText(nextText);
    setPerturbing(true);
    setPerturbError(null);

    const timer = setTimeout(async () => {
      const resp = await analyzeUtterance(nextText, languagePair);
      if (cancelled) return;
      if (resp.ok) {
        setPerturbedResult(resp.data);
      } else {
        setPerturbError(resp.error);
      }
      setPerturbing(false);
    }, 280);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [noiseLevel, baseText, baseResult, languagePair]);

  const runComparison = async () => {
    setComparing(true);
    setCompareError(null);
    const [a, b] = await Promise.all([
      analyzeUtterance(compareA, "auto"),
      analyzeUtterance(compareB, "auto"),
    ]);
    if (a.ok && b.ok) {
      setResA(a.data);
      setResB(b.data);
    } else {
      setCompareError(a.error || b.error || "Comparison request failed");
    }
    setComparing(false);
  };

  // Compute real LID agreement between baseResult.tokens and perturbedResult.tokens
  const baseTokens = baseResult?.tokens || [];
  const pertTokens = perturbedResult?.tokens || [];
  const comparableCount = Math.min(baseTokens.length, pertTokens.length);
  let matchingLangs = 0;
  for (let i = 0; i < comparableCount; i++) {
    if (baseTokens[i].lang === pertTokens[i].lang) matchingLangs += 1;
  }
  const lidStabilityPct =
    comparableCount > 0 ? Math.round((matchingLangs / comparableCount) * 100) : 100;
  const cmiDelta =
    (perturbedResult?.cmi_percent ?? 0) - (baseResult?.cmi_percent ?? 0);

  return (
    <section
      aria-labelledby="extras-heading"
      className="rounded-2xl surface-card p-4 sm:p-5 animate-enter"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h3
            id="extras-heading"
            className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)]"
          >
            {activeTab === "robustness" ? t("robustness.title") : t("compare.title")}
          </h3>
          <p className="text-xs text-[var(--text-muted)]">
            {activeTab === "robustness" ? t("robustness.desc") : t("compare.desc")}
          </p>
        </div>

        <div
          className="inline-flex rounded-xl p-1 surface-elevated"
          role="tablist"
          aria-label="Analysis tools"
        >
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "robustness"}
            onClick={() => setActiveTab("robustness")}
            style={
              activeTab === "robustness"
                ? {
                    backgroundColor: "var(--accent-soft)",
                    borderColor: "var(--accent-border)",
                    color: "var(--text-primary)",
                  }
                : undefined
            }
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-semibold transition-all cursor-pointer ${
              activeTab === "robustness"
                ? ""
                : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
            {t("robustness.title")}
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "compare"}
            onClick={() => setActiveTab("compare")}
            style={
              activeTab === "compare"
                ? {
                    backgroundColor: "var(--accent-soft)",
                    borderColor: "var(--accent-border)",
                    color: "var(--text-primary)",
                  }
                : undefined
            }
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-semibold transition-all cursor-pointer ${
              activeTab === "compare"
                ? ""
                : "border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]"
            }`}
          >
            <GitCompare className="w-3.5 h-3.5" />
            {t("compare.title")}
          </button>
        </div>
      </div>

      {activeTab === "robustness" ? (
        <div role="tabpanel" className="space-y-4">
          <div className="rounded-xl surface-input p-4">
            <div className="flex items-center justify-between gap-2 mb-2">
              <label
                htmlFor="robustness-slider"
                className="text-xs font-semibold text-[var(--text-primary)]"
              >
                {t("robustness.sliderLabel")}
              </label>
              <span
                className="font-mono-code text-xs font-semibold"
                style={{ color: "var(--accent-primary)" }}
              >
                {noiseLevel}%
              </span>
            </div>
            <input
              id="robustness-slider"
              type="range"
              min={0}
              max={100}
              step={10}
              value={noiseLevel}
              onChange={(e) => setNoiseLevel(Number(e.target.value))}
              className="w-full accent-amber-500 cursor-pointer"
            />
          </div>

          {perturbError && (
            <div className="rounded-xl p-3 bg-rose-500/12 border border-rose-500/30 text-xs text-rose-600 dark:text-rose-300 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{perturbError}</span>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div className="rounded-xl surface-input p-3.5">
              <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold mb-1.5">
                {t("robustness.perturbedPreview")}
              </div>
              <p className="text-sm text-[var(--text-primary)] leading-relaxed break-words">
                {perturbedText || "—"}
              </p>
            </div>

            <div className="rounded-xl surface-input p-3.5 space-y-2.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-[var(--text-muted)]">
                  {t("robustness.lidStability")}
                </span>
                <span className="font-mono-code font-semibold text-emerald-600 dark:text-emerald-300">
                  {perturbing ? "…" : `${lidStabilityPct}% (${matchingLangs}/${comparableCount})`}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-[var(--text-muted)]">
                  {t("robustness.cmiDelta")}
                </span>
                <span className="font-mono-code font-semibold text-[var(--text-primary)]">
                  {cmiDelta >= 0 ? `+${cmiDelta.toFixed(1)}%` : `${cmiDelta.toFixed(1)}%`}
                </span>
              </div>

              <div className="flex items-center justify-between text-xs">
                <span className="text-[var(--text-muted)]">
                  {t("robustness.neuralDelta")}
                </span>
                <span className="text-[11px] font-medium text-[var(--text-secondary)]">
                  {perturbing
                    ? "…"
                    : perturbedResult?.emotions
                    ? `${(EMOTION_META[perturbedResult.primary_emotion] || {}).label || perturbedResult.primary_emotion}${
                        perturbedResult?.intent?.label
                          ? ` · ${(INTENT_META[perturbedResult.intent.label] || {}).label || perturbedResult.intent.label}`
                          : ""
                      }`
                    : t("robustness.neuralUnavailableShort")}
                </span>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div role="tabpanel" className="space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[
              { id: "A", label: t("compare.utteranceA"), val: compareA, setVal: setCompareA, res: resA },
              { id: "B", label: t("compare.utteranceB"), val: compareB, setVal: setCompareB, res: resB },
            ].map((slot) => (
              <div
                key={slot.id}
                className="rounded-xl surface-input p-3.5 space-y-3"
              >
                <label
                  htmlFor={`compare-input-${slot.id}`}
                  className="block text-xs font-semibold text-[var(--text-primary)]"
                >
                  {slot.label}
                </label>
                <textarea
                  id={`compare-input-${slot.id}`}
                  rows={2}
                  value={slot.val}
                  onChange={(e) => slot.setVal(e.target.value)}
                  className="w-full rounded-lg surface-card px-3 py-2 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-amber-500/30"
                />

                {slot.res && (
                  <div className="pt-2 border-t border-[var(--border-subtle)] space-y-1.5 text-xs">
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)]">
                        {t("results.detectedPair")}
                      </span>
                      <span className="font-semibold text-[var(--text-primary)]">
                        {slot.res.language_pair}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)]">
                        {t("results.cmiScore")} / {t("results.switchPoints")}
                      </span>
                      <span className="font-mono-code font-semibold text-[var(--text-primary)]">
                        {Math.round((slot.res.cmi ?? 0) * 100)}% · {slot.res.switch_points}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)]">
                        {t("results.emotionTitle")}
                      </span>
                      <span className="text-[var(--text-secondary)]">
                        {slot.res.emotions
                          ? (EMOTION_META[slot.res.primary_emotion] || {}).label
                          : t("common.unavailable")}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[var(--text-muted)]">
                        {t("results.intentTitle")}
                      </span>
                      <span className="text-[var(--text-secondary)]">
                        {slot.res.intent
                          ? (INTENT_META[slot.res.intent.label] || {}).label
                          : t("common.unavailable")}
                      </span>
                    </div>
                    <div className="pt-1 flex flex-wrap gap-1">
                      {(slot.res.tokens || []).map((tok, i) => (
                        <span
                          key={`${tok.text}-${i}`}
                          className="font-mono-code text-[10px] px-1.5 py-0.5 rounded surface-elevated text-[var(--text-secondary)]"
                        >
                          {tok.text}:{tok.lang}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>

          {compareError && (
            <div className="rounded-xl p-3 bg-rose-500/12 border border-rose-500/30 text-xs text-rose-600 dark:text-rose-300">
              {compareError}
            </div>
          )}

          <div className="flex justify-end">
            <button
              type="button"
              onClick={runComparison}
              disabled={comparing}
              style={{
                backgroundColor: "var(--accent-primary)",
                color: "var(--accent-primary-text)",
              }}
              className="px-4 py-2 rounded-xl font-semibold text-xs transition-all cursor-pointer hover:opacity-90 disabled:opacity-50"
            >
              {comparing ? t("compare.comparing") : t("compare.runCompare")}
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
