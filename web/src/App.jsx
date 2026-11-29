import React, { useCallback, useEffect, useState } from "react";
import { MAX_INPUT_CHARS } from "./config";
import { GALLERY_EXAMPLES } from "./constants/metadata";
import { useI18n } from "./context/I18nContext";
import { analyzeUtterance, checkBackendHealth } from "./utils/analyzeClient";
import {
  clearAllHistory,
  deleteHistorySession,
  loadHistory,
  saveHistorySession,
} from "./utils/historyStorage";
import { Sidebar } from "./components/Sidebar";
import { TopBar } from "./components/TopBar";
import { DashboardView } from "./components/DashboardView";
import { AnalyzeWorkspaceView } from "./components/AnalyzeWorkspaceView";
import { HistoryView } from "./components/HistoryView";
import { ExamplesView } from "./components/ExamplesView";
import { AboutView } from "./components/AboutView";
import { SettingsView } from "./components/SettingsView";
import { Footer } from "./components/Footer";

export default function App() {
  const { t } = useI18n();
  const [activePage, setActivePage] = useState("dashboard");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [text, setText] = useState(GALLERY_EXAMPLES[0].text);
  const [languagePair, setLanguagePair] = useState("auto");
  const [scriptMode, setScriptMode] = useState("roman");

  const [result, setResult] = useState(null);
  const [latencyMs, setLatencyMs] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);
  const [validationError, setValidationError] = useState(null);
  const [backendHealth, setBackendHealth] = useState({ online: false });

  const [history, setHistory] = useState(loadHistory);
  const [quotaWarning, setQuotaWarning] = useState(false);

  const refreshHealth = useCallback(async () => {
    const status = await checkBackendHealth();
    setBackendHealth(status);
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  const runAnalysis = useCallback(
    async (inputText, pairOverride, scriptOverride) => {
      const targetText = inputText ?? text;
      const targetPair = pairOverride ?? languagePair;
      const targetScript = scriptOverride ?? scriptMode;

      if (!targetText.trim()) {
        setValidationError(t("workspace.validationEmpty"));
        return;
      }
      if (targetText.length > MAX_INPUT_CHARS) {
        setValidationError(t("workspace.validationTooLong"));
        return;
      }

      setValidationError(null);
      setError(null);
      setIsLoading(true);

      const resp = await analyzeUtterance(targetText, targetPair);
      if (resp.ok) {
        setResult(resp.data);
        setLatencyMs(resp.latencyMs);
        setBackendHealth({
          online: true,
          ...(resp.data.model_info || {}),
        });
        const saved = saveHistorySession({
          text: targetText,
          languagePair: targetPair,
          scriptMode: targetScript,
          result: resp.data,
        });
        setHistory(saved.items);
        if (saved.truncated) setQuotaWarning(true);
      } else {
        // Preserve input, show actionable error, never fabricate predictions
        setError(resp.error);
        setBackendHealth({ online: false });
      }
      setIsLoading(false);
    },
    [text, languagePair, scriptMode, t]
  );

  const handleLaunchFromDashboard = (nextText, nextPair, nextScript) => {
    setText(nextText);
    setLanguagePair(nextPair);
    setScriptMode(nextScript);
    setActivePage("analyze");
    runAnalysis(nextText, nextPair, nextScript);
  };

  const handleSelectExample = (exText, exPair) => {
    setText(exText);
    setLanguagePair(exPair || "auto");
    setActivePage("analyze");
    runAnalysis(exText, exPair || "auto", scriptMode);
  };

  const handleReopenHistory = (session) => {
    setText(session.text);
    setLanguagePair(session.languagePair || "auto");
    setScriptMode(session.scriptMode || "roman");
    setResult(session.result);
    setError(null);
    setValidationError(null);
    setActivePage("analyze");
  };

  const handleDeleteOne = (id) => {
    const res = deleteHistorySession(id);
    setHistory(res.items);
  };

  const handleClearAll = () => {
    const res = clearAllHistory();
    setHistory(res.items);
    setQuotaWarning(false);
  };

  return (
    <div className="min-h-screen flex bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        historyCount={history.length}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        <TopBar
          activePage={activePage}
          onOpenMobile={() => setMobileMenuOpen(true)}
          backendHealth={backendHealth}
        />

        <main className="flex-1 w-full max-w-6xl mx-auto px-4 sm:px-6 py-6">
          {activePage === "dashboard" && (
            <DashboardView
              onLaunchAnalyze={handleLaunchFromDashboard}
              history={history}
              onOpenHistorySession={handleReopenHistory}
              onNavigate={setActivePage}
            />
          )}

          {activePage === "analyze" && (
            <AnalyzeWorkspaceView
              text={text}
              onTextChange={(val) => {
                setText(val);
                if (validationError) setValidationError(null);
              }}
              languagePair={languagePair}
              onLanguagePairChange={setLanguagePair}
              scriptMode={scriptMode}
              onScriptModeChange={setScriptMode}
              onAnalyze={(val, pairOv) => runAnalysis(val, pairOv, scriptMode)}
              result={result}
              isLoading={isLoading}
              error={error}
              validationError={validationError}
            />
          )}

          {activePage === "history" && (
            <HistoryView
              history={history}
              quotaWarning={quotaWarning}
              onReopen={handleReopenHistory}
              onDeleteOne={handleDeleteOne}
              onClearAll={handleClearAll}
            />
          )}

          {activePage === "examples" && (
            <ExamplesView onSelectExample={handleSelectExample} />
          )}

          {activePage === "about" && <AboutView />}

          {activePage === "settings" && (
            <SettingsView onEndpointChanged={refreshHealth} />
          )}
        </main>

        <Footer latencyMs={latencyMs} modelInfo={result?.model_info} />
      </div>
    </div>
  );
}
