import React, { useState } from "react";
import { Languages, Copy, Check, AlertTriangle } from "lucide-react";
import { useI18n } from "../context/I18nContext";

const TARGET_OPTIONS = [
  { code: "en", label: "English" },
  { code: "hi", label: "हिंदी (Hindi)" },
  { code: "kn", label: "ಕನ್ನಡ (Kannada)" },
];

export function TranslationCard({
  translation,
  selectedTarget = "none",
  onSelectTarget,
  translating = false,
  translateError = null,
}) {
  const { t } = useI18n();
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    if (!translation?.translated_text) return;
    try {
      await navigator.clipboard.writeText(translation.translated_text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures in restricted environments
    }
  };

  const activeTarget = translation?.target_language || selectedTarget;
  const mappings = Array.isArray(translation?.word_mappings)
    ? translation.word_mappings
    : [];

  return (
    <section
      aria-labelledby="translation-card-heading"
      className="rounded-2xl surface-card p-4 sm:p-5 animate-enter"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 mb-3">
        <div>
          <div className="flex items-center gap-2">
            <Languages className="w-4 h-4 text-amber-500 shrink-0" aria-hidden="true" />
            <h3
              id="translation-card-heading"
              className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)]"
            >
              {t("translation.title")}
            </h3>
          </div>
          <p className="text-xs text-[var(--text-muted)] mt-0.5">
            {t("translation.askPrompt")}
          </p>
        </div>

        {/* Target Language Quick Selector */}
        <div
          className="flex flex-wrap items-center gap-1.5"
          role="group"
          aria-label={t("translation.askPrompt")}
        >
          {TARGET_OPTIONS.map((opt) => {
            const isActive = activeTarget === opt.code;
            return (
              <button
                key={opt.code}
                type="button"
                disabled={translating}
                onClick={() => onSelectTarget(opt.code)}
                aria-pressed={isActive}
                style={
                  isActive
                    ? {
                        backgroundColor: "var(--accent-soft)",
                        borderColor: "var(--accent-border)",
                        color: "var(--text-primary)",
                      }
                    : undefined
                }
                className={`px-3 py-1.5 rounded-xl border text-xs font-semibold transition-all cursor-pointer disabled:opacity-50 ${
                  isActive
                    ? "shadow-xs"
                    : "surface-elevated text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {translateError && (
        <div
          role="alert"
          className="mb-3 rounded-xl p-3 bg-rose-500/10 border border-rose-500/30 flex items-center gap-2 text-xs text-rose-600 dark:text-rose-300"
        >
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{translateError}</span>
        </div>
      )}

      {translating ? (
        <div className="rounded-xl surface-elevated p-4 text-xs text-[var(--text-muted)] animate-pulse">
          {t("translation.translating")}
        </div>
      ) : !translateError && translation?.translated_text ? (
        <div className="space-y-3">
          <div className="rounded-xl surface-input p-4 flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-1">
              <div className="flex items-center gap-2 text-[11px] font-mono-code text-[var(--text-muted)]">
                <span className="uppercase font-semibold text-amber-500">
                  {translation.target_language_name || translation.target_language}
                </span>
                <span>·</span>
                <span>
                  {translation.method === "lid_pivot_plus_deep_translator"
                    ? t("translation.methodOnline")
                    : t("translation.methodOffline")}
                </span>
              </div>
              <p className="text-base sm:text-lg font-medium text-[var(--text-primary)] leading-relaxed break-words whitespace-pre-line">
                {translation.translated_text}
              </p>
            </div>

            <button
              type="button"
              onClick={handleCopy}
              aria-label={copied ? t("translation.copied") : t("translation.copy")}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg surface-elevated text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] shrink-0 cursor-pointer"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-500" />
                  <span>{t("translation.copied")}</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  <span>{t("translation.copy")}</span>
                </>
              )}
            </button>
          </div>

          {mappings.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              <span className="text-[var(--text-muted)] font-medium mr-1">
                {t("translation.wordBreakdown")}:
              </span>
              {mappings.map((m, i) => (
                <span
                  key={`${m.source}-${i}`}
                  className="px-2 py-0.5 rounded-lg surface-elevated font-mono-code text-[var(--text-secondary)]"
                >
                  {m.source} ({m.lang}) → {m.pivot_en}
                </span>
              ))}
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-xl surface-elevated p-4 text-xs text-[var(--text-muted)]">
          {t("translation.chooseHint")}
        </div>
      )}
    </section>
  );
}
