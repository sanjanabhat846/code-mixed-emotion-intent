import React from "react";
import { useI18n } from "../context/I18nContext";

export function AboutView() {
  const { t } = useI18n();
  const limits = t("about.limitsList");

  return (
    <div className="space-y-5 animate-enter">
      <section className="rounded-2xl surface-card p-5 sm:p-6">
        <h2 className="font-display text-xl font-semibold text-[var(--text-primary)]">
          {t("about.title")}
        </h2>
        <p className="mt-1.5 text-sm text-[var(--text-secondary)]">
          {t("about.subtitle")}
        </p>
      </section>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <section className="rounded-2xl surface-card p-5 space-y-2">
          <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
            {t("about.lidSectionTitle")}
          </h3>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
            {t("about.lidSectionBody")}
          </p>
        </section>

        <section className="rounded-2xl surface-card p-5 space-y-2">
          <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
            {t("about.multitaskTitle")}
          </h3>
          <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
            {t("about.multitaskBody")}
          </p>
        </section>
      </div>

      <section className="rounded-2xl surface-card p-5 space-y-3">
        <h3 className="font-display text-base font-semibold text-[var(--text-primary)]">
          {t("about.limitsTitle")}
        </h3>
        <ul className="list-disc pl-5 space-y-2 text-xs text-[var(--text-secondary)] leading-relaxed">
          {Array.isArray(limits) &&
            limits.map((item, idx) => <li key={idx}>{item}</li>)}
        </ul>
      </section>
    </div>
  );
}
