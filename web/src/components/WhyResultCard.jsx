import React, { useState } from "react";
import { Info } from "lucide-react";
import { EMOTION_META, LANG_META } from "../constants/metadata";
import { useTheme } from "../context/ThemeContext";
import { useI18n } from "../context/I18nContext";

export function WhyResultCard({
  tokens = [],
  primaryEmotion,
  explainability,
  scriptMode = "roman",
}) {
  const { theme } = useTheme();
  const { t } = useI18n();
  const [activeIdx, setActiveIdx] = useState(null);

  const isAvailable = Boolean(explainability?.available);
  const isBaselineAttribution =
    explainability?.method === "leave_one_out_sensitivity";
  const emMeta = EMOTION_META[primaryEmotion] || EMOTION_META.stress_frustration;
  const maxImp = Math.max(0.01, ...tokens.map((tok) => tok.importance || 0));

  return (
    <section
      aria-labelledby="why-result-heading"
      className="rounded-2xl surface-card p-4 sm:p-5 animate-enter"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3
            id="why-result-heading"
            className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)]"
          >
            {t("results.whyTitle")}
          </h3>
          <p className="text-xs text-[var(--text-muted)]">
            {isAvailable
              ? isBaselineAttribution
                ? explainability?.note || t("results.whyDescBaseline")
                : t("results.whyDescActual")
              : t("results.whyDescUnavailable")}
          </p>
        </div>

        <span
          className={`text-[11px] font-medium px-2.5 py-1 rounded-full border ${
            isAvailable
              ? "bg-emerald-500/12 border-emerald-500/30 text-emerald-600 dark:text-emerald-300"
              : "surface-elevated text-[var(--text-muted)] border-[var(--border-subtle)]"
          }`}
        >
          {isAvailable
            ? isBaselineAttribution
              ? "LOO Sensitivity"
              : "Integrated Gradients"
            : t("common.unavailable")}
        </span>
      </div>

      {!isAvailable ? (
        <div className="rounded-xl surface-elevated p-4 flex items-start gap-3 text-xs leading-relaxed text-[var(--text-secondary)]">
          <Info className="w-4 h-4 shrink-0 mt-0.5 text-amber-500" />
          <div>{explainability?.reason || t("results.whyDescUnavailable")}</div>
        </div>
      ) : (
        <div className="rounded-xl surface-input p-4 leading-loose flex flex-wrap gap-1.5 items-center">
          {tokens.map((tok, idx) => {
            const imp = tok.importance ?? 0;
            const norm = Math.min(1, imp / maxImp);
            const alpha = norm > 0.12 ? (0.12 + norm * 0.4).toFixed(2) : "0.04";
            const displayWord =
              scriptMode === "native" && tok.native ? tok.native : tok.text;
            const lMeta = LANG_META[tok.lang] || LANG_META.OTHER;
            const isActive = activeIdx === idx;

            return (
              <span key={`${tok.text}-${idx}`} className="relative inline-block">
                <button
                  type="button"
                  onMouseEnter={() => setActiveIdx(idx)}
                  onMouseLeave={() => setActiveIdx(null)}
                  onFocus={() => setActiveIdx(idx)}
                  onBlur={() => setActiveIdx(null)}
                  onClick={() => setActiveIdx(isActive ? null : idx)}
                  aria-describedby={isActive ? `why-tip-${idx}` : undefined}
                  style={{
                    backgroundColor:
                      norm > 0.12
                        ? `${emMeta.color}${Math.round(Number(alpha) * 255)
                            .toString(16)
                            .padStart(2, "0")}`
                        : "var(--bg-elevated)",
                    borderColor:
                      norm > 0.45 ? emMeta.borderTint : "var(--border-subtle)",
                  }}
                  className="px-2 py-0.5 rounded-lg border text-[15px] text-[var(--text-primary)] transition-all cursor-pointer focus-visible:outline-2 focus-visible:outline-amber-500"
                >
                  {displayWord}
                </button>

                {isActive && (
                  <span
                    id={`why-tip-${idx}`}
                    role="tooltip"
                    className="absolute left-1/2 -translate-x-1/2 bottom-full mb-2 z-20 whitespace-nowrap rounded-lg surface-popover px-2.5 py-1.5 text-[11px] text-[var(--text-primary)] pointer-events-none"
                  >
                    <span className="font-mono-code font-semibold text-amber-500">
                      +{(imp * 100).toFixed(1)}%
                    </span>{" "}
                    {t("results.attributionWeight")} ·{" "}
                    <span style={{ color: theme === "dark" ? lMeta.textDark : lMeta.textLight }}>
                      {tok.lang}
                    </span>
                  </span>
                )}
              </span>
            );
          })}
        </div>
      )}
    </section>
  );
}
