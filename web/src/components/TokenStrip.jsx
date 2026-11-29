import React, { useEffect, useRef, useState } from "react";
import { AlertCircle } from "lucide-react";
import { LANG_META } from "../constants/metadata";
import { useTheme } from "../context/ThemeContext";
import { useI18n } from "../context/I18nContext";

export function TokenStrip({ tokens = [], scriptMode = "roman" }) {
  const { theme } = useTheme();
  const { t } = useI18n();
  const [selectedIdx, setSelectedIdx] = useState(null);
  const containerRef = useRef(null);

  useEffect(() => {
    setSelectedIdx(null);
  }, [tokens]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") setSelectedIdx(null);
    };
    const onOutside = (e) => {
      if (containerRef.current && !containerRef.current.contains(e.target)) {
        setSelectedIdx(null);
      }
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onOutside);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onOutside);
    };
  }, []);

  const uncertainCount = tokens.filter((tok) => tok.uncertain).length;
  const usedLangs = Array.from(new Set(tokens.map((tok) => tok.lang)));

  return (
    <section
      ref={containerRef}
      aria-labelledby="token-strip-heading"
      className="rounded-2xl surface-card p-4 sm:p-5 animate-enter"
    >
      <div className="flex flex-wrap items-start justify-between gap-2 mb-3">
        <div>
          <h3
            id="token-strip-heading"
            className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)]"
          >
            {t("results.tokenStripTitle")}
          </h3>
          <p className="text-xs text-[var(--text-muted)]">
            {t("results.tokenStripDesc")}
          </p>
        </div>

        <div className="flex items-center gap-2 font-mono-code text-xs">
          <span className="text-[var(--text-secondary)]">
            {tokens.length} {t("common.tokens")}
          </span>
          {uncertainCount > 0 && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-500/15 border border-amber-500/35 text-amber-600 dark:text-amber-300 text-[11px]">
              <AlertCircle className="w-3 h-3" />
              {uncertainCount} {t("results.uncertainTokensCount")}
            </span>
          )}
        </div>
      </div>

      {tokens.length === 0 ? (
        <p className="text-sm text-[var(--text-muted)] py-2">—</p>
      ) : (
        <div className="flex flex-wrap gap-2 relative" role="list">
          {tokens.map((tok, idx) => {
            const meta = LANG_META[tok.lang] || LANG_META.OTHER;
            const textColor = theme === "dark" ? meta.textDark : meta.textLight;
            const displayWord =
              scriptMode === "native" && tok.native ? tok.native : tok.text;
            const isOpen = selectedIdx === idx;
            const confPct = Math.round((tok.confidence ?? 0) * 100);

            return (
              <div key={`${tok.text}-${idx}`} className="relative" role="listitem">
                <button
                  type="button"
                  onClick={() => setSelectedIdx(isOpen ? null : idx)}
                  aria-expanded={isOpen}
                  aria-label={`${tok.text}, ${meta.name}, ${confPct}%`}
                  style={{
                    backgroundColor: meta.bg,
                    borderColor: isOpen ? meta.color : meta.border,
                    color: textColor,
                    borderStyle: tok.uncertain ? "dashed" : "solid",
                  }}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl border text-sm font-medium transition-all cursor-pointer hover:brightness-105 focus-visible:outline-2 focus-visible:outline-amber-500 min-h-[38px] ${
                    isOpen ? "ring-2 ring-amber-500/40" : ""
                  }`}
                >
                  <span>{displayWord}</span>
                  <span
                    style={{ color: meta.color }}
                    className="font-mono-code text-[10px] font-semibold uppercase"
                  >
                    {tok.lang}
                  </span>
                  {tok.uncertain && (
                    <span
                      title={t("results.uncertainTokenBadge")}
                      className="text-[10px] font-mono-code font-bold text-amber-500"
                    >
                      ?
                    </span>
                  )}
                </button>

                {isOpen && (
                  <div
                    role="dialog"
                    aria-label={`${tok.text} details`}
                    className="absolute left-0 top-full mt-2 z-30 w-64 rounded-xl surface-popover p-3.5 text-left animate-enter"
                  >
                    <div className="flex items-center justify-between gap-2 mb-2.5">
                      <span className="font-semibold text-sm text-[var(--text-primary)] truncate">
                        {tok.text}
                      </span>
                      <span
                        style={{
                          backgroundColor: meta.bg,
                          color: textColor,
                          borderColor: meta.border,
                        }}
                        className="font-mono-code text-[10px] px-1.5 py-0.5 rounded border"
                      >
                        {meta.name} ({tok.lang})
                      </span>
                    </div>

                    <div className="space-y-2 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[var(--text-muted)]">
                          {t("results.nativeForm")}
                        </span>
                        <span className="font-medium text-[var(--text-primary)] text-sm">
                          {tok.native || tok.text}
                        </span>
                      </div>

                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[var(--text-muted)]">
                          {t("results.lidMethod")}
                        </span>
                        <span className="font-mono-code text-[11px] text-[var(--text-secondary)] truncate max-w-[130px]">
                          {tok.method || "hybrid"}
                        </span>
                      </div>

                      <div>
                        <div className="flex items-center justify-between text-[var(--text-muted)] mb-1">
                          <span>{t("common.confidence")}</span>
                          <span className="font-mono-code text-[var(--text-primary)]">
                            {confPct}%
                          </span>
                        </div>
                        <div
                          className="h-1.5 rounded-full overflow-hidden"
                          style={{ backgroundColor: "var(--ring-track)" }}
                        >
                          <div
                            style={{
                              width: `${confPct}%`,
                              backgroundColor: meta.color,
                            }}
                            className="h-full rounded-full"
                          />
                        </div>
                      </div>

                      {tok.probabilities && Object.keys(tok.probabilities).length > 1 && (
                        <div className="pt-1.5 border-t border-[var(--border-subtle)]">
                          <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] mb-1">
                            {t("results.classProbs")}
                          </div>
                          <div className="flex flex-wrap gap-1.5 font-mono-code text-[10px]">
                            {Object.entries(tok.probabilities).map(([k, p]) => (
                              <span
                                key={k}
                                className="px-1.5 py-0.5 rounded surface-elevated text-[var(--text-secondary)]"
                              >
                                {k}: {Math.round(p * 100)}%
                              </span>
                            ))}
                          </div>
                        </div>
                      )}

                      {tok.uncertain && (
                        <div className="text-[11px] text-amber-600 dark:text-amber-300 font-medium">
                          {t("results.uncertainTokenBadge")}
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Legend */}
      <div className="mt-4 pt-3 border-t border-[var(--border-subtle)] flex flex-wrap gap-x-4 gap-y-1.5">
        {Object.keys(LANG_META).map((code) => {
          const meta = LANG_META[code];
          const present = usedLangs.includes(code);
          return (
            <div
              key={code}
              className={`inline-flex items-center gap-1.5 text-[11px] transition-opacity ${
                present || tokens.length === 0 ? "opacity-100" : "opacity-45"
              }`}
            >
              <span
                style={{ backgroundColor: meta.color }}
                className="w-2 h-2 rounded-full inline-block"
                aria-hidden="true"
              />
              <span className="font-mono-code font-semibold text-[var(--text-primary)]">
                {meta.tag}
              </span>
              <span className="text-[var(--text-muted)]">{meta.name}</span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
