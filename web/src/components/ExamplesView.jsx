import React from "react";
import { ArrowRight } from "lucide-react";
import { GALLERY_EXAMPLES } from "../constants/metadata";
import { useI18n } from "../context/I18nContext";

export function ExamplesView({ onSelectExample }) {
  const { t } = useI18n();

  return (
    <div className="space-y-5 animate-enter">
      <section className="rounded-2xl surface-card p-4 sm:p-6">
        <h2 className="font-display text-xl font-semibold text-[var(--text-primary)]">
          {t("examples.title")}
        </h2>
        <p className="mt-1 text-xs text-[var(--text-muted)] max-w-3xl leading-relaxed">
          {t("examples.subtitle")}
        </p>
      </section>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {GALLERY_EXAMPLES.map((ex) => (
          <div
            key={ex.id}
            className="rounded-2xl surface-card p-4 sm:p-5 flex flex-col justify-between gap-4"
          >
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[var(--text-secondary)]">
                  {ex.category}
                </span>
                <span
                  className="font-mono-code text-[10px] font-semibold px-2 py-0.5 rounded-full border"
                  style={{
                    backgroundColor: "var(--accent-soft)",
                    borderColor: "var(--accent-border)",
                    color: "var(--accent-primary)",
                  }}
                >
                  {ex.badge}
                </span>
              </div>
              <p className="text-sm text-[var(--text-primary)] leading-relaxed">
                “{ex.text}”
              </p>
            </div>

            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => onSelectExample(ex.text, ex.pair)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl surface-elevated hover:border-[var(--border-strong)] text-xs font-semibold text-[var(--text-primary)] cursor-pointer"
              >
                <span>{t("common.analyze")}</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
