import React from "react";
import { AlertTriangle, RotateCw, Info } from "lucide-react";
import { MAX_INPUT_CHARS } from "../config";
import { GALLERY_EXAMPLES } from "../constants/metadata";
import { useI18n } from "../context/I18nContext";
import { TokenStrip } from "./TokenStrip";
import { TranslationCard } from "./TranslationCard";
import { EmotionCard } from "./EmotionCard";
import { IntentCard } from "./IntentCard";
import { WhyResultCard } from "./WhyResultCard";
import { CodeMixCard } from "./CodeMixCard";
import { ExtrasSection } from "./ExtrasSection";
import { SkeletonCards } from "./SkeletonCards";

export function AnalyzeWorkspaceView({
  text,
  onTextChange,
  languagePair,
  onLanguagePairChange,
  scriptMode,
  onScriptModeChange,
  translateTo = "none",
  onTranslateToChange,
  onTranslateTarget,
  translating = false,
  translateError = null,
  onAnalyze,
  result,
  isLoading,
  error,
  validationError,
}) {
  const { t } = useI18n();
  const charCount = text.length;
  const wordCount = text.trim() ? text.trim().split(/\s+/).length : 0;

  const handleKeyDown = (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      onAnalyze(text);
    }
  };

  return (
    <div className="space-y-5 animate-enter">
      {/* Input Card */}
      <section
        aria-labelledby="workspace-input-heading"
        className="rounded-2xl surface-card p-4 sm:p-6"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 mb-3">
          <div>
            <h2
              id="workspace-input-heading"
              className="font-display text-lg font-semibold text-[var(--text-primary)]"
            >
              {t("workspace.title")}
            </h2>
            <p className="text-xs text-[var(--text-muted)]">
              {t("workspace.subtitle")}
            </p>
          </div>

          {/* Language pair + Script mode selectors */}
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label={t("workspace.languagePairLabel")}
              value={languagePair}
              onChange={(e) => onLanguagePairChange(e.target.value)}
              className="rounded-xl surface-elevated px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] cursor-pointer"
            >
              <option value="auto">{t("common.auto")}</option>
              <option value="kannada_english">{t("common.kannadaEnglish")}</option>
              <option value="hindi_english">{t("common.hindiEnglish")}</option>
            </select>

            <select
              aria-label={t("translation.askPrompt")}
              value={translateTo}
              onChange={(e) => onTranslateToChange?.(e.target.value)}
              className="rounded-xl surface-elevated px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] cursor-pointer"
            >
              <option value="none">{t("translation.selectPlaceholder")}</option>
              <option value="en">{t("translation.langEn")}</option>
              <option value="hi">{t("translation.langHi")}</option>
              <option value="kn">{t("translation.langKn")}</option>
            </select>

            <div
              className="inline-flex rounded-xl p-0.5 surface-elevated"
              role="group"
              aria-label={t("workspace.scriptModeLabel")}
            >
              {["roman", "native"].map((mode) => {
                const active = scriptMode === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => onScriptModeChange(mode)}
                    aria-pressed={active}
                    style={
                      active
                        ? {
                            backgroundColor: "var(--accent-soft)",
                            borderColor: "var(--accent-border)",
                            color: "var(--text-primary)",
                          }
                        : undefined
                    }
                    className={`px-2.5 py-1 rounded-lg border text-xs font-semibold cursor-pointer ${
                      active ? "" : "border-transparent text-[var(--text-muted)]"
                    }`}
                  >
                    {mode === "roman" ? t("common.romanScript") : t("common.nativeScript")}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <label htmlFor="workspace-textarea" className="sr-only">
          {t("workspace.inputLabel")}
        </label>
        <textarea
          id="workspace-textarea"
          rows={3}
          maxLength={MAX_INPUT_CHARS}
          value={text}
          onChange={(e) => onTextChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={t("workspace.placeholder")}
          className="w-full rounded-xl surface-input px-4 py-3 text-[15px] leading-relaxed focus:outline-none focus:ring-2 focus:ring-amber-500/30 resize-y min-h-[96px]"
        />

        {validationError && (
          <p className="mt-2 text-xs font-medium text-rose-600 dark:text-rose-300" role="alert">
            {validationError}
          </p>
        )}

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--text-muted)]">
            <span className="font-mono-code">
              {charCount}/{MAX_INPUT_CHARS} {t("common.chars")} · {wordCount} {t("common.tokens")}
            </span>
            {text && (
              <button
                type="button"
                onClick={() => onTextChange("")}
                className="underline underline-offset-4 hover:text-[var(--text-primary)] cursor-pointer"
              >
                {t("common.clear")}
              </button>
            )}
            <span className="hidden sm:inline text-[11px]">
              {t("workspace.shortcutHint")}
            </span>
          </div>

          <button
            type="button"
            onClick={() => onAnalyze(text)}
            disabled={isLoading}
            style={{
              backgroundColor: "var(--accent-primary)",
              color: "var(--accent-primary-text)",
            }}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl font-semibold text-sm shadow-sm hover:opacity-90 disabled:opacity-50 cursor-pointer min-h-[42px]"
          >
            {isLoading ? (
              <>
                <span className="w-3.5 h-3.5 border-2 border-current/30 border-t-current rounded-full animate-spin" />
                {t("common.analyzing")}
              </>
            ) : (
              t("common.analyze")
            )}
          </button>
        </div>

        {/* Example quick chips */}
        <div className="mt-4 pt-3 border-t border-[var(--border-subtle)] flex flex-wrap gap-2">
          {GALLERY_EXAMPLES.slice(0, 4).map((ex) => (
            <button
              key={ex.id}
              type="button"
              onClick={() => {
                onTextChange(ex.text);
                onLanguagePairChange(ex.pair);
                onAnalyze(ex.text, ex.pair);
              }}
              className="px-3 py-1.5 rounded-xl surface-elevated hover:border-[var(--border-strong)] text-xs text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              <span
                className="font-mono-code text-[10px] font-semibold mr-1.5"
                style={{ color: "var(--accent-primary)" }}
              >
                {ex.badge}
              </span>
              {ex.category.split("·")[0].trim()}
            </button>
          ))}
        </div>
      </section>

      {/* Honest Backend Error Banner (input preserved + retry) */}
      {error && (
        <div
          role="alert"
          className="rounded-2xl p-4 bg-rose-500/12 border border-rose-500/35 flex flex-wrap items-center justify-between gap-3 animate-enter"
        >
          <div className="flex items-start gap-3 min-w-0 flex-1">
            <AlertTriangle className="w-5 h-5 text-rose-500 shrink-0 mt-0.5" />
            <div className="text-xs space-y-1">
              <div className="font-semibold text-[var(--text-primary)]">
                {t("workspace.backendErrorTitle")} ({error})
              </div>
              <p className="text-[var(--text-secondary)]">
                {t("workspace.backendErrorBody")}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => onAnalyze(text)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-rose-600 text-white text-xs font-semibold hover:bg-rose-500 cursor-pointer shrink-0"
          >
            <RotateCw className="w-3.5 h-3.5" />
            {t("common.retry")}
          </button>
        </div>
      )}

      {/* Results Dashboard */}
      {isLoading && !result ? (
        <SkeletonCards />
      ) : (
        result && (
          <div className="space-y-5">
            {result.model_info?.active_model_tier === "classical_baseline" && (
              <div className="rounded-2xl surface-elevated px-4 py-3 flex items-start gap-3 text-xs text-[var(--text-secondary)]">
                <Info className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                <span>{t("workspace.baselineNotice")}</span>
              </div>
            )}

            {!result.model_info?.is_neural_model_loaded &&
              !result.model_info?.is_baseline_model_loaded && (
                <div className="rounded-2xl surface-elevated px-4 py-3 flex items-start gap-3 text-xs text-[var(--text-secondary)]">
                  <Info className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                  <span>{t("workspace.noCheckpointNotice")}</span>
                </div>
              )}

            <TokenStrip tokens={result.tokens} scriptMode={scriptMode} />

            <TranslationCard
              translation={result.translation}
              selectedTarget={translateTo}
              onSelectTarget={onTranslateTarget}
              translating={translating}
              translateError={translateError}
            />

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
              <div className="lg:col-span-2">
                <EmotionCard
                  emotions={result.emotions}
                  primaryEmotion={result.primary_emotion}
                  secondaryEmotion={result.secondary_emotion}
                  modelInfo={result.model_info}
                />
              </div>
              <div>
                <IntentCard intent={result.intent} />
              </div>
            </div>

            <WhyResultCard
              tokens={result.tokens}
              primaryEmotion={result.primary_emotion}
              explainability={result.explainability}
              scriptMode={scriptMode}
            />

            <CodeMixCard
              cmi={result.cmi}
              switchPoints={result.switch_points}
              languagePair={result.language_pair}
              tokens={result.tokens}
              tokenDistribution={result.token_distribution}
              emojiList={result.emoji}
            />

            <ExtrasSection
              baseText={result.original_text || text}
              baseResult={result}
              languagePair={languagePair}
            />
          </div>
        )
      )}
    </div>
  );
}
