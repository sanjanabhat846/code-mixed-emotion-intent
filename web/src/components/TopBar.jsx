import React from "react";
import { Menu, Moon, Sun, Globe, Activity } from "lucide-react";
import { useTheme } from "../context/ThemeContext";
import { useI18n } from "../context/I18nContext";
import { SUPPORTED_UI_LOCALES } from "../i18n/translations";

export function TopBar({
  activePage,
  onOpenMobile,
  backendHealth,
}) {
  const { theme, toggleTheme } = useTheme();
  const { locale, setLocale, t } = useI18n();

  const pageTitles = {
    dashboard: t("nav.dashboard"),
    analyze: t("nav.analyze"),
    history: t("nav.history"),
    examples: t("nav.examples"),
    about: t("nav.about"),
    settings: t("nav.settings"),
  };

  return (
    <header
      className="sticky top-0 z-20 border-b border-[var(--border-subtle)] backdrop-blur-md"
      style={{ backgroundColor: "color-mix(in srgb, var(--bg-canvas) 85%, transparent)" }}
    >
      <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onOpenMobile}
            aria-label="Open navigation menu"
            className="lg:hidden p-2 rounded-lg border border-[var(--border-subtle)] surface-elevated text-[var(--text-primary)] cursor-pointer"
          >
            <Menu className="w-4 h-4" />
          </button>
          <h1 className="font-display text-base sm:text-lg font-semibold text-[var(--text-primary)] truncate">
            {pageTitles[activePage] || t("brand.name")}
          </h1>
        </div>

        <div className="flex items-center gap-2 sm:gap-2.5">
          {/* Backend health pill */}
          <div
            className={`hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[11px] font-medium ${
              backendHealth?.online
                ? "bg-emerald-500/12 border-emerald-500/30 text-emerald-600 dark:text-emerald-300"
                : "bg-rose-500/12 border-rose-500/30 text-rose-600 dark:text-rose-300"
            }`}
          >
            <Activity className="w-3 h-3" />
            <span>
              {backendHealth?.online
                ? t("common.liveBackend")
                : t("common.backendOffline")}
            </span>
          </div>

          {/* UI Language switcher */}
          <div className="inline-flex items-center gap-1 rounded-xl px-2 py-1 surface-elevated">
            <Globe className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" aria-hidden="true" />
            <label htmlFor="ui-locale-select" className="sr-only">
              {t("common.uiLanguage")}
            </label>
            <select
              id="ui-locale-select"
              value={locale}
              onChange={(e) => setLocale(e.target.value)}
              className="bg-transparent text-xs font-medium text-[var(--text-primary)] focus:outline-none cursor-pointer pr-1"
            >
              {SUPPORTED_UI_LOCALES.map((loc) => (
                <option
                  key={loc.code}
                  value={loc.code}
                  style={{ backgroundColor: "var(--bg-surface)", color: "var(--text-primary)" }}
                >
                  {loc.nativeLabel}
                </option>
              ))}
            </select>
          </div>

          {/* Theme toggle */}
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === "dark" ? t("common.lightMode") : t("common.darkMode")}
            title={theme === "dark" ? t("common.lightMode") : t("common.darkMode")}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl surface-elevated text-xs font-medium text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-all cursor-pointer focus-visible:outline-2 focus-visible:outline-amber-500"
          >
            {theme === "dark" ? (
              <Sun className="w-3.5 h-3.5 text-amber-400" />
            ) : (
              <Moon className="w-3.5 h-3.5 text-indigo-600" />
            )}
            <span className="hidden md:inline">
              {theme === "dark" ? t("common.lightMode") : t("common.darkMode")}
            </span>
          </button>
        </div>
      </div>
    </header>
  );
}
