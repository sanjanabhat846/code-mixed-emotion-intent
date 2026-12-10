import React, { useState } from "react";
import { ArrowRight, Sparkles, Clock } from "lucide-react";
import { GALLERY_EXAMPLES } from "../constants/metadata";
import { useI18n } from "../context/I18nContext";

export function DashboardView({
  onLaunchAnalyze,
  history,
  onOpenHistorySession,
  onNavigate,
}) {
  const { t } = useI18n();
  const [quickText, setQuickText] = useState("");
  const [quickPair, setQuickPair] = useState("auto");
  const [quickScript, setQuickScript] = useState("roman");
  const [quickTranslateTo, setQuickTranslateTo] = useState("none");

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!quickText.trim()) return;
    onLaunchAnalyze(quickText, quickPair, quickScript, quickTranslateTo);
  };

  return (
    <div className="space-y-6 animate-enter">
      {/* Hero + Quick Input */}
      <section className="rounded-2xl surface-card p-5 sm:p-7">
        <span
          className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider px-2.5 py-1 rounded-full border mb-3"
          style={{
            backgroundColor: "var(--accent-soft)",
            borderColor: "var(--accent-border)",
            color: "var(--accent-primary)",
          }}
        >
          <Sparkles className="w-3 h-3" />
          {t("dashboard.badge")}
        </span>

        <h2 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[var(--text-primary)]">
          {t("dashboard.title")}
        </h2>
        <p className="mt-2 text-sm text-[var(--text-secondary)] max-w-3xl leading-relaxed">
          {t("dashboard.subtitle")}
        </p>

        <form onSubmit={handleSubmit} className="mt-5 space-y-3">
          <label
            htmlFor="dashboard-quick-input"
            className="block text-xs font-semibold text-[var(--text-primary)]"
          >
            {t("dashboard.quickAnalyzeTitle")}
          </label>
          <textarea
            id="dashboard-quick-input"
            rows={2}
            maxLength={500}
            value={quickText}
            onChange={(e) => setQuickText(e.target.value)}
            placeholder={t("dashboard.quickPlaceholder")}
            className="w-full rounded-xl surface-input px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-amber-500/30"
          />

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label={t("workspace.languagePairLabel")}
                value={quickPair}
                onChange={(e) => setQuickPair(e.target.value)}
                className="rounded-xl surface-elevated px-3 py-2 text-xs font-medium text-[var(--text-primary)] cursor-pointer"
              >
                <option value="auto">{t("common.auto")}</option>
                <option value="kannada_english">{t("common.kannadaEnglish")}</option>
                <option value="hindi_english">{t("common.hindiEnglish")}</option>
              </select>

              <select
                aria-label={t("workspace.scriptModeLabel")}
                value={quickScript}
                onChange={(e) => setQuickScript(e.target.value)}
                className="rounded-xl surface-elevated px-3 py-2 text-xs font-medium text-[var(--text-primary)] cursor-pointer"
              >
                <option value="roman">{t("common.romanScript")}</option>
                <option value="native">{t("common.nativeScript")}</option>
              </select>

              <select
                aria-label={t("translation.askPrompt")}
                value={quickTranslateTo}
                onChange={(e) => setQuickTranslateTo(e.target.value)}
                className="rounded-xl surface-elevated px-3 py-2 text-xs font-medium text-[var(--text-primary)] cursor-pointer"
              >
                <option value="none">{t("translation.selectPlaceholder")}</option>
                <option value="en">{t("translation.langEn")}</option>
                <option value="hi">{t("translation.langHi")}</option>
                <option value="kn">{t("translation.langKn")}</option>
              </select>

              <button
                type="button"
                onClick={() => setQuickText(GALLERY_EXAMPLES[0].text)}
                className="px-3 py-2 rounded-xl surface-elevated text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
              >
                {t("common.loadExample")}
              </button>

              {quickText && (
                <button
                  type="button"
                  onClick={() => setQuickText("")}
                  className="px-2 py-2 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] underline underline-offset-4 cursor-pointer"
                >
                  {t("common.clear")}
                </button>
              )}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onNavigate("analyze")}
                className="px-4 py-2.5 rounded-xl surface-elevated text-xs font-semibold text-[var(--text-primary)] cursor-pointer"
              >
                {t("dashboard.openWorkspace")}
              </button>
              <button
                type="submit"
                disabled={!quickText.trim()}
                style={{
                  backgroundColor: "var(--accent-primary)",
                  color: "var(--accent-primary-text)",
                }}
                className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-xl text-xs sm:text-sm font-semibold shadow-sm hover:opacity-90 disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
              >
                <span>{t("common.analyze")}</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </form>
      </section>

      {/* Three NLP tasks overview */}
      <section aria-labelledby="tasks-overview-heading">
        <h3
          id="tasks-overview-heading"
          className="font-display text-base font-semibold text-[var(--text-primary)] mb-3"
        >
          {t("dashboard.tasksHeading")}
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {[
            { title: t("dashboard.task1Title"), desc: t("dashboard.task1Desc") },
            { title: t("dashboard.task2Title"), desc: t("dashboard.task2Desc") },
            { title: t("dashboard.task3Title"), desc: t("dashboard.task3Desc") },
          ].map((card) => (
            <div key={card.title} className="rounded-2xl surface-card p-4 sm:p-5">
              <h4 className="font-semibold text-sm text-[var(--text-primary)] mb-1.5">
                {card.title}
              </h4>
              <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
                {card.desc}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Recent browser sessions */}
      <section className="rounded-2xl surface-card p-4 sm:p-5">
        <div className="flex items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <Clock className="w-4 h-4 text-[var(--text-muted)]" />
            <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
              {t("dashboard.recentTitle")}
            </h3>
          </div>
          {history.length > 0 && (
            <button
              type="button"
              onClick={() => onNavigate("history")}
              className="text-xs font-medium hover:underline cursor-pointer"
              style={{ color: "var(--accent-primary)" }}
            >
              {t("dashboard.viewAllHistory")}
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)] py-2">
            {t("dashboard.recentEmpty")}
          </p>
        ) : (
          <div className="space-y-2">
            {history.slice(0, 3).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onOpenHistorySession(item)}
                className="w-full text-left rounded-xl surface-elevated p-3 hover:border-[var(--border-strong)] transition-all cursor-pointer flex items-center justify-between gap-3"
              >
                <div className="min-w-0 flex-1">
                  <p className="text-xs font-medium text-[var(--text-primary)] truncate">
                    {item.text}
                  </p>
                  <p className="text-[11px] text-[var(--text-muted)] mt-0.5 font-mono-code">
                    {item.result?.language_pair || item.languagePair} · CMI{" "}
                    {Math.round((item.result?.cmi ?? 0) * 100)}%
                  </p>
                </div>
                <ArrowRight className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
              </button>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
