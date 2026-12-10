import React from "react";
import { Info } from "lucide-react";
import { EMOTION_KEYS, EMOTION_META } from "../constants/metadata";
import { useTheme } from "../context/ThemeContext";
import { useI18n } from "../context/I18nContext";

export function EmotionCard({
  emotions,
  primaryEmotion,
  secondaryEmotion,
  modelInfo,
}) {
  const { theme } = useTheme();
  const { t } = useI18n();

  const available = emotions && typeof emotions === "object";
  const ordered = available
    ? [...EMOTION_KEYS].sort((a, b) => (emotions[b] ?? 0) - (emotions[a] ?? 0))
    : EMOTION_KEYS;

  const pMeta = primaryEmotion ? EMOTION_META[primaryEmotion] : null;
  const isBaseline = modelInfo?.active_model_tier === "classical_baseline";

  return (
    <section
      aria-labelledby="emotion-card-heading"
      className="rounded-2xl surface-card p-4 sm:p-5 flex flex-col justify-between animate-enter h-full"
    >
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3
              id="emotion-card-heading"
              className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)]"
            >
              {t("results.emotionTitle")}
            </h3>
            <p className="text-xs text-[var(--text-muted)]">
              {isBaseline ? t("results.emotionDescBaseline") : t("results.emotionDesc")}
            </p>
          </div>

          {available && pMeta ? (
            <span
              style={{
                backgroundColor: pMeta.bgTint,
                borderColor: pMeta.borderTint,
                color: theme === "dark" ? pMeta.textDark : pMeta.textLight,
              }}
              className="text-xs font-semibold px-2.5 py-1 rounded-full border"
            >
              {t("results.primary")}: {pMeta.label}
            </span>
          ) : (
            <span className="text-[11px] font-medium px-2.5 py-1 rounded-full surface-elevated text-[var(--text-muted)]">
              {t("common.unavailable")}
            </span>
          )}
        </div>

        {!available ? (
          <div className="rounded-xl surface-elevated p-4 flex items-start gap-3 text-xs leading-relaxed text-[var(--text-secondary)]">
            <Info className="w-4 h-4 shrink-0 mt-0.5 text-amber-500" />
            <div>{t("results.emotionUnavailable")}</div>
          </div>
        ) : (
          <div className="space-y-2.5">
            {ordered.map((key) => {
              const meta = EMOTION_META[key];
              const score = emotions[key] ?? 0;
              const pct = Math.round(score * 100);
              const isPrimary = key === primaryEmotion;
              const isSecondary = key === secondaryEmotion;
              const txtCol = theme === "dark" ? meta.textDark : meta.textLight;

              return (
                <div
                  key={key}
                  style={
                    isPrimary
                      ? {
                          backgroundColor: meta.bgTint,
                          borderColor: meta.borderTint,
                        }
                      : undefined
                  }
                  className={`rounded-xl px-3 py-2 border transition-colors ${
                    isPrimary ? "" : "border-transparent"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs mb-1.5">
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        style={{ backgroundColor: meta.color }}
                        className="w-2 h-2 rounded-full shrink-0"
                        aria-hidden="true"
                      />
                      <span
                        className={`truncate ${
                          isPrimary
                            ? "font-semibold text-[var(--text-primary)]"
                            : "font-medium text-[var(--text-secondary)]"
                        }`}
                      >
                        {meta.label}
                      </span>
                      {isPrimary && (
                        <span
                          style={{ color: txtCol }}
                          className="text-[10px] font-bold uppercase tracking-wider"
                        >
                          {t("results.primary")}
                        </span>
                      )}
                      {isSecondary && (
                        <span className="text-[10px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded surface-elevated text-[var(--text-secondary)]">
                          {t("results.secondary")}
                        </span>
                      )}
                    </div>
                    <span className="font-mono-code text-xs font-medium text-[var(--text-primary)] shrink-0">
                      {pct}%
                    </span>
                  </div>

                  <div
                    className="h-2 rounded-full overflow-hidden"
                    style={{ backgroundColor: "var(--ring-track)" }}
                    role="progressbar"
                    aria-valuenow={pct}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`${meta.label} ${pct}%`}
                  >
                    <div
                      style={{
                        width: `${Math.max(2, pct)}%`,
                        backgroundColor: meta.color,
                      }}
                      className="h-full rounded-full transition-all duration-500 ease-out"
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
