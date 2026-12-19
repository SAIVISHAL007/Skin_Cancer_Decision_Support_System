import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  RefreshCw,
  ShieldPlus,
  Stethoscope,
  User,
} from "lucide-react";
import { fetchCases, fetchHealth } from "./api";
import { DoctorWorkspace } from "./components/DoctorWorkspace";
import { PatientPortal } from "./components/PatientPortal";
import { CaseSummaryCounts, ClinicalCase, HealthInfo } from "./types";

type ActiveRole = "patient" | "doctor";

export function App() {
  const [role, setRole] = useState<ActiveRole>("patient");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [cases, setCases] = useState<ClinicalCase[]>([]);
  const [summary, setSummary] = useState<CaseSummaryCounts>({
    total: 0,
    pending: 0,
    urgent: 0,
    reviewed: 0,
  });
  const [apiError, setApiError] = useState("");
  const [loading, setLoading] = useState(true);

  const loadAll = async () => {
    setLoading(true);
    setApiError("");
    try {
      const [h, c] = await Promise.all([fetchHealth(), fetchCases()]);
      setHealth(h);
      setCases(c.cases);
      setSummary(c.summary);
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : "Cannot connect to FastAPI backend on port 8000."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const refreshSummary = (list: ClinicalCase[]): CaseSummaryCounts => ({
    total: list.length,
    pending: list.filter((c) => c.status === "pending").length,
    urgent: list.filter((c) => c.status === "pending" && c.risk_tier === "high").length,
    reviewed: list.filter((c) => c.status === "reviewed").length,
  });

  const handleCaseCreated = (newCase: ClinicalCase) => {
    setCases((prev) => {
      const next = [newCase, ...prev];
      setSummary(refreshSummary(next));
      return next;
    });
  };

  const handleCaseUpdated = (updated: ClinicalCase) => {
    setCases((prev) => {
      const next = prev.map((c) => (c.id === updated.id ? updated : c));
      setSummary(refreshSummary(next));
      return next;
    });
  };

  const handleCaseDeleted = (caseId: number) => {
    setCases((prev) => {
      const next = prev.filter((c) => c.id !== caseId);
      setSummary(refreshSummary(next));
      return next;
    });
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      {/* Top Navigation */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30 no-print">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-teal-600 text-white flex items-center justify-center shadow-sm">
              <ShieldPlus className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900 leading-tight">
                DermaCDSS
              </div>
              <div className="text-[11px] text-slate-500">
                Clinical Decision Support &amp; Two-Way Triage Portal
              </div>
            </div>
          </div>

          {/* 1-Click Role Switcher */}
          <div className="flex items-center bg-slate-100 p-1 rounded-xl border border-slate-200">
            <button
              type="button"
              onClick={() => setRole("patient")}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                role === "patient"
                  ? "bg-white text-teal-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <User className="w-3.5 h-3.5" />
              <span>Patient Portal</span>
            </button>
            <button
              type="button"
              onClick={() => setRole("doctor")}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                role === "doctor"
                  ? "bg-white text-teal-700 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Stethoscope className="w-3.5 h-3.5" />
              <span>Doctor Workspace</span>
              {summary.pending > 0 && (
                <span className="ml-1 px-1.5 py-0.5 rounded-full text-[10px] bg-amber-100 text-amber-800">
                  {summary.pending}
                </span>
              )}
            </button>
          </div>

          {/* Server Status */}
          <div className="hidden md:flex items-center gap-2">
            {health ? (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700 bg-emerald-50 border border-emerald-200 px-2.5 py-1 rounded-full">
                <Activity className="w-3.5 h-3.5" />
                <span>API Online ({health.device.toUpperCase()})</span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-rose-700 bg-rose-50 border border-rose-200 px-2.5 py-1 rounded-full">
                <AlertCircle className="w-3.5 h-3.5" />
                <span>API Offline</span>
              </span>
            )}
            <button
              type="button"
              onClick={loadAll}
              title="Refresh cases"
              className="p-2 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-50"
            >
              <RefreshCw className={`w-4 h-4 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-6">
        {apiError && (
          <div className="mb-5 flex items-center justify-between gap-3 rounded-xl bg-rose-50 border border-rose-200 px-4 py-3 text-xs text-rose-800">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>
                Backend API unreachable ({apiError}). Start FastAPI with{" "}
                <code className="font-mono bg-rose-100 px-1.5 py-0.5 rounded">
                  uvicorn api.main:app --port 8000
                </code>
                .
              </span>
            </div>
            <button
              type="button"
              onClick={loadAll}
              className="px-2.5 py-1 rounded-md bg-white border border-rose-200 font-semibold hover:bg-rose-100"
            >
              Retry
            </button>
          </div>
        )}

        {role === "patient" ? (
          <PatientPortal
            cases={cases}
            defaultModelMode="clinical_9"
            onCaseCreated={handleCaseCreated}
          />
        ) : (
          <DoctorWorkspace
            cases={cases}
            summary={summary}
            ham7Available={Boolean(health?.ham7_available)}
            onCaseUpdated={handleCaseUpdated}
            onCaseDeleted={handleCaseDeleted}
          />
        )}
      </main>

      {/* Clinical Disclaimer Footer */}
      <footer className="border-t border-slate-200 bg-white py-3 px-4 text-center text-[11px] text-slate-500 no-print">
        Deep Learning Clinical Decision Support Prototype — Intended for physician-assisted triage and academic evaluation. Not for unsupervised clinical diagnosis.
      </footer>
    </div>
  );
}

export default App;
