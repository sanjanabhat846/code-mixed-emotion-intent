import React, { createContext, useContext, useEffect, useState } from "react";
import { TRANSLATIONS } from "../i18n/translations";

const LOCALE_STORAGE_KEY = "mann_lens_ui_locale";

const I18nContext = createContext({
  locale: "en",
  setLocale: () => {},
  t: (path) => path,
});

function getInitialLocale() {
  try {
    const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    if (saved && TRANSLATIONS[saved]) return saved;
  } catch {
    // Ignore storage errors
  }
  return "en";
}

export function I18nProvider({ children }) {
  const [locale, setLocaleState] = useState(getInitialLocale);

  useEffect(() => {
    try {
      window.localStorage.setItem(LOCALE_STORAGE_KEY, locale);
    } catch {
      // Ignore storage errors
    }
    document.documentElement.lang = locale;
  }, [locale]);

  const setLocale = (next) => {
    if (TRANSLATIONS[next]) setLocaleState(next);
  };

  const t = (keyPath) => {
    const parts = keyPath.split(".");
    let cur = TRANSLATIONS[locale] || TRANSLATIONS.en;
    for (const p of parts) {
      if (cur && Object.prototype.hasOwnProperty.call(cur, p)) {
        cur = cur[p];
      } else {
        cur = undefined;
        break;
      }
    }
    if (cur !== undefined) return cur;

    // Fallback to English dictionary
    let enCur = TRANSLATIONS.en;
    for (const p of parts) {
      if (enCur && Object.prototype.hasOwnProperty.call(enCur, p)) {
        enCur = enCur[p];
      } else {
        return keyPath;
      }
    }
    return enCur;
  };

  return (
    <I18nContext.Provider value={{ locale, setLocale, t }}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n() {
  return useContext(I18nContext);
}
