import React, { useState } from "react";
import { API_BASE_URL } from "../config";
import { useTheme } from "../context/ThemeContext";
import { useI18n } from "../context/I18nContext";
import { SUPPORTED_UI_LOCALES } from "../i18n/translations";
import {
  getConfiguredApiBaseUrl,
  setConfiguredApiBaseUrl,
} from "../utils/analyzeClient";

export function SettingsView({ onEndpointChanged }) {
  const { theme, setTheme } = useTheme();
  const { locale, setLocale, t } = useI18n();

  const [apiUrl, setApiUrl] = useState(getConfiguredApiBaseUrl);
  const [savedNotice, setSavedNotice] = useState(false);

  const handleSave = (e) => {
    e.preventDefault();
    const updated = setConfiguredApiBaseUrl(apiUrl);
    setApiUrl(updated);
    setSavedNotice(true);
    onEndpointChanged?.();
    setTimeout(() => setSavedNotice(false), 2500);
  };

  const handleReset = () => {
    const updated = setConfiguredApiBaseUrl("");
    setApiUrl(updated || API_BASE_URL);
    setSavedNotice(true);
    onEndpointChanged?.();
    setTimeout(() => setSavedNotice(false), 2500);
  };

  return (
    <div className="space-y-5 animate-enter max-w-3xl">
      <section className="rounded-2xl surface-card p-5 sm:p-6">
        <h2 className="font-display text-xl font-semibold text-[var(--text-primary)]">
          {t("settings.title")}
        </h2>
        <p className="mt-1 text-xs text-[var(--text-muted)]">
          {t("settings.subtitle")}
        </p>
      </section>

      <section className="rounded-2xl surface-card p-5 space-y-5">
        {/* Theme */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="text-sm font-medium text-[var(--text-primary)]">
            {t("common.themeLabel")}
          </span>
          <div className="inline-flex rounded-xl p-1 surface-elevated">
            {["light", "dark"].map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setTheme(mode)}
                style={
                  theme === mode
                    ? {
                        backgroundColor: "var(--accent-soft)",
                        borderColor: "var(--accent-border)",
                        color: "var(--text-primary)",
                      }
                    : undefined
                }
                className={`px-3 py-1.5 rounded-lg border text-xs font-semibold cursor-pointer ${
                  theme === mode
                    ? ""
                    : "border-transparent text-[var(--text-muted)]"
                }`}
              >
                {mode === "light" ? t("common.lightMode") : t("common.darkMode")}
              </button>
            ))}
          </div>
        </div>

        {/* UI Language */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-[var(--border-subtle)]">
          <span className="text-sm font-medium text-[var(--text-primary)]">
            {t("common.uiLanguage")}
          </span>
          <div className="inline-flex rounded-xl p-1 surface-elevated">
            {SUPPORTED_UI_LOCALES.map((loc) => (
              <button
                key={loc.code}
                type="button"
                onClick={() => setLocale(loc.code)}
                style={
                  locale === loc.code
                    ? {
                        backgroundColor: "var(--accent-soft)",
                        borderColor: "var(--accent-border)",
                        color: "var(--text-primary)",
                      }
                    : undefined
                }
                className={`px-3 py-1.5 rounded-lg border text-xs font-semibold cursor-pointer ${
                  locale === loc.code
                    ? ""
                    : "border-transparent text-[var(--text-muted)]"
                }`}
              >
                {loc.nativeLabel}
              </button>
            ))}
          </div>
        </div>

        {/* API URL */}
        <form
          onSubmit={handleSave}
          className="pt-4 border-t border-[var(--border-subtle)] space-y-3"
        >
          <label
            htmlFor="settings-api-url"
            className="block text-sm font-medium text-[var(--text-primary)]"
          >
            {t("settings.apiUrlLabel")}
          </label>
          <input
            id="settings-api-url"
            type="url"
            value={apiUrl}
            onChange={(e) => setApiUrl(e.target.value)}
            placeholder={API_BASE_URL}
            className="w-full rounded-xl surface-input px-3.5 py-2.5 text-sm font-mono-code focus:outline-none focus:ring-2 focus:ring-amber-500/30"
          />
          <p className="text-xs text-[var(--text-muted)]">
            {t("settings.apiUrlHelp")}
          </p>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="submit"
              style={{
                backgroundColor: "var(--accent-primary)",
                color: "var(--accent-primary-text)",
              }}
              className="px-4 py-2 rounded-xl text-xs font-semibold cursor-pointer"
            >
              {t("settings.saveUrl")}
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="px-4 py-2 rounded-xl surface-elevated text-xs font-semibold text-[var(--text-secondary)] cursor-pointer"
            >
              {t("settings.resetUrl")}
            </button>
            {savedNotice && (
              <span className="text-xs font-medium text-emerald-600 dark:text-emerald-300">
                {t("settings.savedToast")}
              </span>
            )}
          </div>
        </form>
      </section>
    </div>
  );
}
