import React from "react";
import {
  LayoutDashboard,
  Sparkles,
  History,
  BookOpen,
  Cpu,
  Settings,
  X,
} from "lucide-react";
import { useI18n } from "../context/I18nContext";

const NAV_ITEMS = [
  { id: "dashboard", icon: LayoutDashboard, key: "nav.dashboard" },
  { id: "analyze", icon: Sparkles, key: "nav.analyze" },
  { id: "history", icon: History, key: "nav.history" },
  { id: "examples", icon: BookOpen, key: "nav.examples" },
  { id: "about", icon: Cpu, key: "nav.about" },
  { id: "settings", icon: Settings, key: "nav.settings" },
];

export function Sidebar({
  activePage,
  onNavigate,
  historyCount = 0,
  mobileOpen,
  onCloseMobile,
}) {
  const { t } = useI18n();

  const navContent = (
    <div className="flex flex-col h-full">
      {/* Brand */}
      <div className="px-4 py-5 border-b border-[var(--border-subtle)] flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => {
            onNavigate("dashboard");
            onCloseMobile?.();
          }}
          className="flex items-center gap-3 text-left group focus-visible:outline-2 focus-visible:outline-amber-500 rounded-xl"
        >
          <div
            className="w-9 h-9 rounded-xl flex items-center justify-center shrink-0 border"
            style={{
              backgroundColor: "var(--accent-soft)",
              borderColor: "var(--accent-border)",
            }}
            aria-hidden="true"
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <circle cx="12" cy="12" r="8.5" stroke="var(--accent-primary)" strokeWidth="1.8" />
              <path
                d="M12 3.5C14.8 6.5 14.8 17.5 12 20.5M12 3.5C9.2 6.5 9.2 17.5 12 20.5M4.5 9.5H19.5M4.5 14.5H19.5"
                stroke="var(--accent-primary)"
                strokeWidth="1.25"
                strokeLinecap="round"
                opacity="0.75"
              />
              <circle cx="12" cy="12" r="2.2" fill="var(--accent-primary)" />
            </svg>
          </div>
          <div className="min-w-0">
            <div className="font-display text-lg font-semibold tracking-tight text-[var(--text-primary)] truncate">
              {t("brand.name")}
            </div>
            <div className="text-[11px] text-[var(--text-muted)] truncate">
              {t("brand.tagline")}
            </div>
          </div>
        </button>

        {mobileOpen && (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label={t("common.close")}
            className="lg:hidden p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]"
          >
            <X className="w-5 h-5" />
          </button>
        )}
      </div>

      {/* Navigation items */}
      <nav aria-label="Main navigation" className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onNavigate(item.id);
                onCloseMobile?.();
              }}
              aria-current={active ? "page" : undefined}
              style={
                active
                  ? {
                      backgroundColor: "var(--accent-soft)",
                      borderColor: "var(--accent-border)",
                      color: "var(--text-primary)",
                    }
                  : undefined
              }
              className={`w-full flex items-center justify-between gap-2.5 px-3 py-2.5 rounded-xl border text-sm font-medium transition-all cursor-pointer focus-visible:outline-2 focus-visible:outline-amber-500 ${
                active
                  ? "font-semibold shadow-xs"
                  : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]"
              }`}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon
                  className="w-4 h-4 shrink-0"
                  style={{ color: active ? "var(--accent-primary)" : "var(--text-muted)" }}
                />
                <span className="truncate">{t(item.key)}</span>
              </span>

              {item.id === "history" && historyCount > 0 && (
                <span
                  className="font-mono-code text-[11px] px-1.5 py-0.5 rounded-md border"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  {historyCount}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom local-storage privacy badge */}
      <div className="p-3 border-t border-[var(--border-subtle)]">
        <div className="rounded-xl p-3 surface-elevated text-[11px] leading-relaxed text-[var(--text-muted)]">
          {t("history.privacyNotice")}
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop rail */}
      <aside
        className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 border-r border-[var(--border-subtle)] z-30"
        style={{ backgroundColor: "var(--bg-sidebar)" }}
      >
        {navContent}
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/50 backdrop-blur-xs"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside
            className="relative w-72 max-w-[85vw] h-full border-r border-[var(--border-subtle)] shadow-2xl animate-enter"
            style={{ backgroundColor: "var(--bg-sidebar)" }}
          >
            {navContent}
          </aside>
        </div>
      )}
    </>
  );
}
