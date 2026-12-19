import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowRight,
  LogOut,
  RefreshCw,
  ShieldPlus,
  Stethoscope,
  User,
} from "lucide-react";
import {
  fetchCases,
  fetchCurrentUser,
  fetchHealth,
  logoutAccount,
} from "./api";
import { DoctorWorkspace } from "./components/DoctorWorkspace";
import { PatientPortal } from "./components/PatientPortal";
import { PortalAuth } from "./components/PortalAuth";
import { CaseSummaryCounts, ClinicalCase, HealthInfo, UserAccount } from "./types";

type PortalRoute = "home" | "patient" | "doctor";

const TOKEN_KEYS = {
  patient: "dermacdss_patient_token",
  doctor: "dermacdss_doctor_token",
};

function parseRoute(pathname: string): PortalRoute {
  const clean = pathname.replace(/\/+$/, "").toLowerCase();
  if (clean === "/patient") return "patient";
  if (clean === "/doctor") return "doctor";
  return "home";
}

export function App() {
  const [route, setRoute] = useState<PortalRoute>(() =>
    parseRoute(window.location.pathname)
  );
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [patientToken, setPatientToken] = useState<string>(
    () => localStorage.getItem(TOKEN_KEYS.patient) || ""
  );
  const [doctorToken, setDoctorToken] = useState<string>(
    () => localStorage.getItem(TOKEN_KEYS.doctor) || ""
  );
  const [patientUser, setPatientUser] = useState<UserAccount | null>(null);
  const [doctorUser, setDoctorUser] = useState<UserAccount | null>(null);

  const [cases, setCases] = useState<ClinicalCase[]>([]);
  const [summary, setSummary] = useState<CaseSummaryCounts>({
    total: 0,
    pending: 0,
    urgent: 0,
    reviewed: 0,
  });
  const [apiError, setApiError] = useState("");
  const [loading, setLoading] = useState(false);

  const navigate = (next: PortalRoute) => {
    const path = next === "home" ? "/" : `/${next}`;
    if (window.location.pathname !== path) {
      window.history.pushState({}, "", path);
    }
    setRoute(next);
  };

  useEffect(() => {
    const onPop = () => setRoute(parseRoute(window.location.pathname));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const loadHealth = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setApiError("");
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : "Cannot connect to FastAPI backend on port 8000."
      );
    }
  }, []);

  const loadPortalData = useCallback(async () => {
    await loadHealth();
    if (route === "home") return;

    const activeToken = route === "patient" ? patientToken : doctorToken;
    if (!activeToken) {
      setCases([]);
      setSummary({ total: 0, pending: 0, urgent: 0, reviewed: 0 });
      return;
    }

    setLoading(true);
    try {
      const me = await fetchCurrentUser(activeToken);
      if (me.role !== route) {
        throw new Error("Role mismatch");
      }
      if (route === "patient") {
        setPatientUser(me);
      } else {
        setDoctorUser(me);
      }
      const c = await fetchCases(activeToken);
      setCases(c.cases);
      setSummary(c.summary);
      setApiError("");
    } catch {
      // Clear stale/invalid token for this portal
      if (route === "patient") {
        localStorage.removeItem(TOKEN_KEYS.patient);
        setPatientToken("");
        setPatientUser(null);
      } else {
        localStorage.removeItem(TOKEN_KEYS.doctor);
        setDoctorToken("");
        setDoctorUser(null);
      }
      setCases([]);
    } finally {
      setLoading(false);
    }
  }, [route, patientToken, doctorToken, loadHealth]);

  useEffect(() => {
    loadPortalData();
  }, [loadPortalData]);

  const refreshSummary = (list: ClinicalCase[]): CaseSummaryCounts => ({
    total: list.length,
    pending: list.filter((c) => c.status === "pending").length,
    urgent: list.filter((c) => c.status === "pending" && c.risk_tier === "high").length,
    reviewed: list.filter((c) => c.status === "reviewed").length,
  });

  const handleAuthenticated = async (
    portalRole: "patient" | "doctor",
    token: string,
    user: UserAccount
  ) => {
    localStorage.setItem(TOKEN_KEYS[portalRole], token);
    if (portalRole === "patient") {
      setPatientToken(token);
      setPatientUser(user);
    } else {
      setDoctorToken(token);
      setDoctorUser(user);
    }
  };

  const handleLogout = async (portalRole: "patient" | "doctor") => {
    const token = portalRole === "patient" ? patientToken : doctorToken;
    if (token) {
      try {
        await logoutAccount(token);
      } catch {
        // ignore network errors on logout
      }
    }
    localStorage.removeItem(TOKEN_KEYS[portalRole]);
    if (portalRole === "patient") {
      setPatientToken("");
      setPatientUser(null);
    } else {
      setDoctorToken("");
      setDoctorUser(null);
    }
    setCases([]);
  };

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

  const activeUser =
    route === "patient" ? patientUser : route === "doctor" ? doctorUser : null;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50">
      {/* Top Navigation */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30 no-print">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => navigate("home")}
            className="flex items-center gap-3 text-left"
          >
            <div className="w-9 h-9 rounded-xl bg-teal-600 text-white flex items-center justify-center shadow-sm">
              <ShieldPlus className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-slate-900 leading-tight">
                DermaCDSS
              </div>
              <div className="text-[11px] text-slate-500">
                {route === "patient"
                  ? "Patient Checkup Portal (/patient)"
                  : route === "doctor"
                  ? "Skin Cancer Dept. Workspace (/doctor)"
                  : "Clinical Decision Support Portal"}
              </div>
            </div>
          </button>

          {/* Portal Links */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => navigate("patient")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all ${
                route === "patient"
                  ? "bg-teal-50 text-teal-700 border-teal-200"
                  : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
              }`}
            >
              <User className="w-3.5 h-3.5" />
              <span>Patient Portal</span>
            </button>
            <button
              type="button"
              onClick={() => navigate("doctor")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all ${
                route === "doctor"
                  ? "bg-slate-900 text-white border-slate-900"
                  : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
              }`}
            >
              <Stethoscope className="w-3.5 h-3.5" />
              <span>Doctor Portal</span>
            </button>
          </div>

          {/* Right: Active User + Server Status */}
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

            {activeUser && (
              <>
                <span className="text-xs font-medium text-slate-700 bg-slate-100 px-2.5 py-1 rounded-full">
                  {activeUser.full_name}
                </span>
                <button
                  type="button"
                  onClick={() => handleLogout(activeUser.role)}
                  title="Sign out"
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-600 hover:bg-slate-100"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Sign Out</span>
                </button>
              </>
            )}

            <button
              type="button"
              onClick={loadPortalData}
              title="Refresh"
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
              onClick={loadPortalData}
              className="px-2.5 py-1 rounded-md bg-white border border-rose-200 font-semibold hover:bg-rose-100"
            >
              Retry
            </button>
          </div>
        )}

        {route === "home" && (
          <div className="max-w-4xl mx-auto py-8 space-y-6">
            <div className="text-center space-y-2">
              <h1 className="text-2xl font-bold text-slate-900">
                Select Your Clinical Portal
              </h1>
              <p className="text-sm text-slate-600">
                Patients use an individual private account to submit lesions and receive feedback. Doctors access the unified Skin Cancer Department workspace.
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 flex flex-col justify-between space-y-5">
                <div className="space-y-3">
                  <div className="w-11 h-11 rounded-xl bg-teal-600 text-white flex items-center justify-center">
                    <User className="w-6 h-6" />
                  </div>
                  <h2 className="text-lg font-bold text-slate-900">
                    Patient Portal
                  </h2>
                  <p className="text-xs text-slate-600 leading-relaxed">
                    Sign up or log in from anywhere to access your personal dashboard, upload lesion photos with clinical history, and view your dermatologist&apos;s confirmed diagnosis and guidance.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => navigate("patient")}
                  className="inline-flex items-center justify-center gap-2 w-full py-2.5 px-4 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-sm font-semibold transition-colors"
                >
                  <span>Open Patient Portal (/patient)</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>

              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 flex flex-col justify-between space-y-5">
                <div className="space-y-3">
                  <div className="w-11 h-11 rounded-xl bg-slate-900 text-white flex items-center justify-center">
                    <Stethoscope className="w-6 h-6" />
                  </div>
                  <h2 className="text-lg font-bold text-slate-900">
                    Skin Cancer Department Portal
                  </h2>
                  <p className="text-xs text-slate-600 leading-relaxed">
                    Unified clinical triage workspace for attending dermatologists. Inspect AI Top-3 differentials, Grad-CAM attribution, ABCDE cues, and send confirmed feedback directly to each patient.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => navigate("doctor")}
                  className="inline-flex items-center justify-center gap-2 w-full py-2.5 px-4 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-sm font-semibold transition-colors"
                >
                  <span>Open Doctor Portal (/doctor)</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
              </div>
            </div>
          </div>
        )}

        {route === "patient" &&
          (!patientUser || !patientToken ? (
            <PortalAuth
              portalRole="patient"
              onAuthenticated={(token, user) =>
                handleAuthenticated("patient", token, user)
              }
            />
          ) : (
            <PatientPortal
              currentUser={patientUser}
              token={patientToken}
              cases={cases}
              defaultModelMode="clinical_9"
              onCaseCreated={handleCaseCreated}
            />
          ))}

        {route === "doctor" &&
          (!doctorUser || !doctorToken ? (
            <PortalAuth
              portalRole="doctor"
              onAuthenticated={(token, user) =>
                handleAuthenticated("doctor", token, user)
              }
            />
          ) : (
            <DoctorWorkspace
              currentUser={doctorUser}
              token={doctorToken}
              cases={cases}
              summary={summary}
              ham7Available={Boolean(health?.ham7_available)}
              onCaseUpdated={handleCaseUpdated}
              onCaseDeleted={handleCaseDeleted}
            />
          ))}
      </main>

      {/* Clinical Disclaimer Footer */}
      <footer className="border-t border-slate-200 bg-white py-3 px-4 text-center text-[11px] text-slate-500 no-print">
        Deep Learning Clinical Decision Support Prototype — Intended for physician-assisted triage and academic evaluation. Not for unsupervised clinical diagnosis.
      </footer>
    </div>
  );
}

export default App;
