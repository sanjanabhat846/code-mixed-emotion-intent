import React from "react";
import { useI18n } from "../context/I18nContext";

export function Footer({ latencyMs, modelInfo }) {
  const { t } = useI18n();

  return (
    <footer className="border-t border-[var(--border-subtle)] mt-10">
      <div className="max-w-6xl mx-auto px-4 sm:px-6 py-5 space-y-2.5 text-xs text-[var(--text-muted)]">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-[var(--text-primary)]">
              {modelInfo?.lid_engine || "HybridGeneralizedLID"}
            </span>
            <span aria-hidden="true">·</span>
            <span>{t("footer.privacy")}</span>
          </div>
          <div
            className="font-mono-code font-medium"
            style={{ color: "var(--accent-primary)" }}
          >
            {t("footer.latency")}: {latencyMs != null ? `${latencyMs} ms` : "—"}
          </div>
        </div>

        <p className="rounded-xl surface-elevated px-3.5 py-2.5 text-[var(--text-secondary)] leading-relaxed">
          {t("footer.disclaimer")}
        </p>
      </div>
    </footer>
  );
}
