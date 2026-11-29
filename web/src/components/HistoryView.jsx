import React, { useState } from "react";
import { Trash2, ArrowUpRight, ShieldCheck, History as HistoryIcon } from "lucide-react";
import { useI18n } from "../context/I18nContext";

export function HistoryView({
  history = [],
  quotaWarning = false,
  onReopen,
  onDeleteOne,
  onClearAll,
}) {
  const { t } = useI18n();
  const [confirmOpen, setConfirmOpen] = useState(false);

  return (
    <div className="space-y-5 animate-enter">
      {/* Header + Clear All */}
      <section className="rounded-2xl surface-card p-4 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2.5">
              <h2 className="font-display text-xl font-semibold text-[var(--text-primary)]">
                {t("history.title")}
              </h2>
              <span className="font-mono-code text-xs px-2.5 py-0.5 rounded-full surface-elevated text-[var(--text-secondary)]">
                {history.length} {t("history.countLabel")}
              </span>
            </div>
            <p className="mt-1.5 text-xs text-[var(--text-muted)] flex items-center gap-1.5">
              <ShieldCheck className="w-4 h-4 text-emerald-500 shrink-0" />
              <span>{t("history.privacyNotice")}</span>
            </p>
          </div>

          {history.length > 0 && (
            <button
              type="button"
              onClick={() => setConfirmOpen(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold cursor-pointer transition-colors"
            >
              <Trash2 className="w-3.5 h-3.5" />
              {t("history.clearAll")}
            </button>
          )}
        </div>

        {quotaWarning && (
          <p className="mt-3 text-xs text-amber-600 dark:text-amber-300">
            {t("history.quotaWarning")}
          </p>
        )}
      </section>

      {/* Confirmation modal */}
      {confirmOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-xs"
          role="dialog"
          aria-modal="true"
          aria-labelledby="clear-history-title"
        >
          <div className="w-full max-w-md rounded-2xl surface-popover p-5 space-y-4 animate-enter">
            <h3
              id="clear-history-title"
              className="font-display text-lg font-semibold text-[var(--text-primary)]"
            >
              {t("history.confirmTitle")}
            </h3>
            <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
              {t("history.confirmBody")}
            </p>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmOpen(false)}
                className="px-4 py-2 rounded-xl surface-elevated text-xs font-semibold text-[var(--text-primary)] cursor-pointer"
              >
                {t("common.cancel")}
              </button>
              <button
                type="button"
                onClick={() => {
                  onClearAll();
                  setConfirmOpen(false);
                }}
                className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold cursor-pointer"
              >
                {t("common.confirm")}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* List or Empty State */}
      {history.length === 0 ? (
        <div className="rounded-2xl surface-card p-10 text-center space-y-2">
          <HistoryIcon className="w-8 h-8 mx-auto text-[var(--text-muted)]" />
          <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
            {t("history.emptyTitle")}
          </h3>
          <p className="text-xs text-[var(--text-muted)] max-w-md mx-auto">
            {t("history.emptyBody")}
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {history.map((item) => (
            <article
              key={item.id}
              className="rounded-2xl surface-card p-4 flex flex-wrap items-center justify-between gap-4"
            >
              <div className="min-w-0 flex-1 space-y-1">
                <p className="text-sm font-medium text-[var(--text-primary)] break-words">
                  {item.text}
                </p>
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-[var(--text-muted)] font-mono-code">
                  <span>{new Date(item.timestamp).toLocaleString()}</span>
                  <span>·</span>
                  <span>{item.result?.language_pair || item.languagePair}</span>
                  <span>·</span>
                  <span>CMI {Math.round((item.result?.cmi ?? 0) * 100)}%</span>
                  {item.result?.primary_emotion && (
                    <>
                      <span>·</span>
                      <span>{item.result.primary_emotion}</span>
                    </>
                  )}
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => onReopen(item)}
                  className="inline-flex items-center gap-1 px-3 py-2 rounded-xl surface-elevated hover:border-[var(--border-strong)] text-xs font-semibold text-[var(--text-primary)] cursor-pointer"
                >
                  <span>{t("common.reopen")}</span>
                  <ArrowUpRight className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => onDeleteOne(item.id)}
                  aria-label={`${t("common.delete")} ${item.text.slice(0, 20)}`}
                  className="p-2 rounded-xl surface-elevated hover:bg-rose-500/15 text-[var(--text-muted)] hover:text-rose-500 cursor-pointer"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
