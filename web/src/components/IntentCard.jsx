import React from "react";
import { Info } from "lucide-react";
import { INTENT_META } from "../constants/metadata";
import { useI18n } from "../context/I18nContext";

export function IntentCard({ intent }) {
  const { t } = useI18n();

  if (!intent) {
    return (
      <section
        aria-labelledby="intent-card-heading"
        className="rounded-2xl surface-card p-4 sm:p-5 flex flex-col justify-between animate-enter h-full"
      >
        <div>
          <div className="flex items-center justify-between gap-2 mb-2">
            <h3
              id="intent-card-heading"
              className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)]"
            >
              {t("results.intentTitle")}
            </h3>
            <span className="text-[11px] font-medium px-2.5 py-1 rounded-full surface-elevated text-[var(--text-muted)]">
              {t("common.unavailable")}
            </span>
          </div>
          <p className="text-xs text-[var(--text-muted)] mb-4">
            {t("results.intentDesc")}
          </p>
        </div>

        <div className="rounded-xl surface-elevated p-4 flex items-start gap-3 text-xs leading-relaxed text-[var(--text-secondary)]">
          <Info className="w-4 h-4 shrink-0 mt-0.5 text-amber-500" />
          <div>{t("results.intentUnavailable")}</div>
        </div>
      </section>
    );
  }

  const confidence = intent.confidence ?? 0;
  const isUncertain = confidence < (intent.threshold ?? 0.5);
  const meta = INTENT_META[isUncertain ? "uncertain" : intent.label] || {
    label: (intent.label || "").replace(/_/g, " "),
    hint: "",
  };
  const pct = Math.round(confidence * 100);
  const radius = 38;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - Math.min(1, Math.max(0, confidence)));
  const ringColor = isUncertain ? "#78716C" : "var(--accent-primary)";

  return (
    <section
      aria-labelledby="intent-card-heading"
      className="rounded-2xl surface-card p-4 sm:p-5 flex flex-col justify-between animate-enter h-full"
    >
      <div>
        <h3
          id="intent-card-heading"
          className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)] mb-1"
        >
          {t("results.intentTitle")}
        </h3>
        <p className="text-xs text-[var(--text-muted)]">{t("results.intentDesc")}</p>
      </div>

      <div className="my-5 flex items-center justify-between gap-4 flex-wrap">
        <div className="min-w-0 flex-1">
          <div
            style={
              isUncertain
                ? undefined
                : {
                    backgroundColor: "var(--accent-soft)",
                    borderColor: "var(--accent-border)",
                    color: "var(--text-primary)",
                  }
            }
            className={`inline-flex items-center gap-2 px-4 py-2 rounded-full border text-base font-semibold tracking-tight ${
              isUncertain
                ? "surface-elevated text-[var(--text-secondary)]"
                : ""
            }`}
          >
            <span
              className="w-2 h-2 rounded-full"
              style={{ backgroundColor: ringColor }}
              aria-hidden="true"
            />
            <span>{isUncertain ? t("common.uncertain") : meta.label}</span>
          </div>

          <p className="mt-3 text-xs leading-relaxed text-[var(--text-secondary)]">
            {isUncertain ? t("results.intentUncertainNote") : meta.hint}
          </p>
        </div>

        <div
          className="relative w-24 h-24 shrink-0 flex items-center justify-center"
          role="img"
          aria-label={`${t("common.confidence")} ${pct}%`}
        >
          <svg className="w-24 h-24 -rotate-90" viewBox="0 0 96 96">
            <circle
              cx="48"
              cy="48"
              r={radius}
              fill="none"
              stroke="var(--ring-track)"
              strokeWidth="8"
            />
            <circle
              cx="48"
              cy="48"
              r={radius}
              fill="none"
              stroke={ringColor}
              strokeWidth="8"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
              className="transition-all duration-500 ease-out"
            />
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center">
            <span className="font-mono-code text-lg font-semibold text-[var(--text-primary)]">
              {pct}%
            </span>
            <span className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
              {t("common.confidence")}
            </span>
          </div>
        </div>
      </div>

      <div className="pt-3 border-t border-[var(--border-subtle)] flex items-center justify-between text-[11px] text-[var(--text-muted)]">
        <span>Threshold: 50%</span>
        <span className="font-mono-code">
          {isUncertain ? t("results.quarantined") : t("results.accepted")}
        </span>
      </div>
    </section>
  );
}
