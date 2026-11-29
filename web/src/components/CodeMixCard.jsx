import React from "react";
import { LANG_META } from "../constants/metadata";
import { useTheme } from "../context/ThemeContext";
import { useI18n } from "../context/I18nContext";

export function CodeMixCard({
  cmi = 0,
  switchPoints = 0,
  languagePair = "Undetermined",
  tokens = [],
  tokenDistribution = {},
  emojiList = [],
}) {
  const { theme } = useTheme();
  const { t } = useI18n();

  const pct = Math.round(Math.min(1, Math.max(0, cmi)) * 100);
  const linguisticTokens = tokens.filter((tok) =>
    ["KN", "HI", "EN"].includes(tok.lang)
  );
  const totalTokens = tokens.length || 1;

  const radius = 46;
  const arcLen = Math.PI * radius;
  const filledLen = arcLen * Math.min(1, Math.max(0, cmi));
  const cmiLevel =
    cmi >= 0.4 ? "High mixing" : cmi >= 0.15 ? "Moderate mixing" : "Low / Monolingual";

  return (
    <section
      aria-labelledby="codemix-heading"
      className="rounded-2xl surface-card p-4 sm:p-5 space-y-5 animate-enter"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3
            id="codemix-heading"
            className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)]"
          >
            {t("results.codemixTitle")}
          </h3>
          <p className="text-xs text-[var(--text-muted)]">
            {t("results.codemixDesc")}
          </p>
        </div>

        <span className="px-3 py-1 rounded-full surface-elevated text-xs font-medium text-[var(--text-primary)]">
          {languagePair}
        </span>
      </div>

      {/* Top metrics row */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 items-center">
        {/* CMI Semicircle Gauge */}
        <div className="flex flex-col items-center justify-center rounded-xl surface-input p-3">
          <svg className="w-32 h-20" viewBox="0 0 120 70" aria-hidden="true">
            <path
              d="M 14 60 A 46 46 0 0 1 106 60"
              fill="none"
              stroke="var(--ring-track)"
              strokeWidth="9"
              strokeLinecap="round"
            />
            <path
              d="M 14 60 A 46 46 0 0 1 106 60"
              fill="none"
              stroke="var(--accent-primary)"
              strokeWidth="9"
              strokeLinecap="round"
              strokeDasharray={`${filledLen} ${arcLen}`}
              className="transition-all duration-500 ease-out"
            />
          </svg>
          <div className="-mt-6 text-center">
            <div className="font-mono-code text-xl font-semibold text-[var(--text-primary)]">
              {pct}%
            </div>
            <div className="text-[11px] text-[var(--text-muted)]">
              {t("results.cmiScore")} ({cmi.toFixed(2)}) · {cmiLevel}
            </div>
          </div>
        </div>

        <div className="sm:col-span-2 grid grid-cols-2 gap-3">
          <div className="rounded-xl surface-input p-3.5">
            <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold">
              {t("results.switchPoints")}
            </div>
            <div
              className="font-mono-code text-2xl font-semibold mt-1"
              style={{ color: "var(--accent-primary)" }}
            >
              {switchPoints}
            </div>
            <div className="text-xs text-[var(--text-muted)] mt-0.5">
              {linguisticTokens.length} lexical tokens
            </div>
          </div>

          <div className="rounded-xl surface-input p-3.5">
            <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold">
              {t("results.detectedPair")}
            </div>
            <div className="text-sm sm:text-base font-semibold text-[var(--text-primary)] mt-1 leading-snug">
              {languagePair}
            </div>
            <div className="text-xs text-[var(--text-muted)] mt-0.5">
              {tokens.length} total {t("common.tokens")}
            </div>
          </div>
        </div>
      </div>

      {/* Token distribution bar */}
      <div>
        <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold mb-2">
          {t("results.tokenDistribution")}
        </div>
        <div
          className="h-3 rounded-full overflow-hidden flex"
          style={{ backgroundColor: "var(--ring-track)" }}
        >
          {Object.keys(LANG_META).map((code) => {
            const count = tokenDistribution[code] ?? tokens.filter((x) => x.lang === code).length;
            if (!count) return null;
            const widthPct = (count / totalTokens) * 100;
            return (
              <div
                key={code}
                title={`${code}: ${count}`}
                style={{
                  width: `${widthPct}%`,
                  backgroundColor: LANG_META[code].color,
                }}
                className="h-full transition-all duration-300"
              />
            );
          })}
        </div>
        <div className="flex flex-wrap gap-3 mt-2 text-[11px] text-[var(--text-secondary)] font-mono-code">
          {Object.keys(LANG_META).map((code) => {
            const count = tokenDistribution[code] ?? tokens.filter((x) => x.lang === code).length;
            if (!count) return null;
            return (
              <span key={code} className="inline-flex items-center gap-1.5">
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: LANG_META[code].color }}
                />
                {code}: {count} ({Math.round((count / totalTokens) * 100)}%)
              </span>
            );
          })}
        </div>
      </div>

      {/* Language-Switch Timeline */}
      <div className="pt-4 border-t border-[var(--border-subtle)]">
        <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold mb-2">
          {t("results.switchTimeline")}
        </div>
        {linguisticTokens.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)]">—</p>
        ) : (
          <div className="flex items-center gap-1 overflow-x-auto pb-1" role="list">
            {linguisticTokens.map((tok, i) => {
              const meta = LANG_META[tok.lang] || LANG_META.OTHER;
              const switched = i > 0 && linguisticTokens[i - 1].lang !== tok.lang;
              return (
                <React.Fragment key={`${tok.text}-${i}`}>
                  {switched && (
                    <span
                      className="w-1.5 h-1.5 rounded-full shrink-0 mx-0.5"
                      style={{ backgroundColor: "var(--accent-primary)" }}
                      title={`${linguisticTokens[i - 1].lang} → ${tok.lang}`}
                    />
                  )}
                  <div
                    role="listitem"
                    title={`${tok.text} (${tok.lang})`}
                    style={{
                      backgroundColor: meta.bg,
                      borderColor: meta.border,
                      color: theme === "dark" ? meta.textDark : meta.textLight,
                    }}
                    className="px-2 py-1 rounded-md border text-[11px] font-mono-code font-medium shrink-0"
                  >
                    {tok.lang}
                  </div>
                </React.Fragment>
              );
            })}
          </div>
        )}
      </div>

      {/* Emoji signals */}
      <div className="pt-4 border-t border-[var(--border-subtle)]">
        <div className="text-[11px] uppercase tracking-wider text-[var(--text-muted)] font-semibold mb-2">
          {t("results.emojiTitle")}
        </div>
        {emojiList.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)]">{t("results.emojiEmpty")}</p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-2">
            {emojiList.map((em, i) => (
              <div
                key={`${em.char}-${i}`}
                className="flex items-center gap-2.5 rounded-xl surface-input p-2.5"
              >
                <span className="text-xl leading-none shrink-0" aria-hidden="true">
                  {em.char}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-medium text-[var(--text-primary)] capitalize truncate">
                    {em.description}
                  </div>
                  {em.valence != null && (
                    <div className="font-mono-code text-[10px] text-[var(--text-muted)] mt-0.5">
                      {t("results.valenceLabel")}: {em.valence > 0 ? `+${em.valence}` : em.valence}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
