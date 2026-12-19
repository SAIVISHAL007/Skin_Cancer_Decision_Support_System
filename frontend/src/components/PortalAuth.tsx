import React, { useState } from "react";
import {
  AlertCircle,
  KeyRound,
  Loader2,
  Lock,
  Mail,
  Phone,
  Stethoscope,
  User,
  UserPlus,
} from "lucide-react";
import { loginAccount, signupPatient } from "../api";
import { UserAccount } from "../types";

interface PortalAuthProps {
  portalRole: "patient" | "doctor";
  onAuthenticated: (token: string, user: UserAccount) => void;
}

export const PortalAuth: React.FC<PortalAuthProps> = ({
  portalRole,
  onAuthenticated,
}) => {
  const [mode, setMode] = useState<"login" | "signup">(
    portalRole === "patient" ? "login" : "login"
  );
  const [fullName, setFullName] = useState("");
  const [email, setEmail] = useState("");
  const [phone, setPhone] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  const isDoctor = portalRole === "doctor";

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg("");
    setLoading(true);
    try {
      if (!isDoctor && mode === "signup") {
        const res = await signupPatient({ full_name: fullName, email, phone, password });
        onAuthenticated(res.token, res.user);
      } else {
        const res = await loginAccount({ email, password, role: portalRole });
        onAuthenticated(res.token, res.user);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  const fillDoctorDemo = () => {
    setEmail("doctor@dermacdss.org");
    setPassword("Doctor@2026");
    setErrorMsg("");
  };

  return (
    <div className="max-w-md mx-auto mt-8 bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
      <div className="px-6 py-5 border-b border-slate-100 bg-slate-50/70 flex items-center gap-3">
        <div
          className={`w-10 h-10 rounded-xl flex items-center justify-center text-white ${
            isDoctor ? "bg-slate-900" : "bg-teal-600"
          }`}
        >
          {isDoctor ? <Stethoscope className="w-5 h-5" /> : <User className="w-5 h-5" />}
        </div>
        <div>
          <h2 className="text-base font-bold text-slate-900">
            {isDoctor ? "Skin Cancer Department Sign In" : "Patient Portal Access"}
          </h2>
          <p className="text-xs text-slate-500">
            {isDoctor
              ? "Unified department workspace for reviewing all patient cases"
              : "Sign in or register for your private lesion checkup dashboard"}
          </p>
        </div>
      </div>

      {!isDoctor && (
        <div className="grid grid-cols-2 border-b border-slate-100 text-xs font-semibold">
          <button
            type="button"
            onClick={() => {
              setMode("login");
              setErrorMsg("");
            }}
            className={`py-3 transition-colors ${
              mode === "login"
                ? "text-teal-700 border-b-2 border-teal-600 bg-teal-50/30"
                : "text-slate-500 hover:text-slate-800"
            }`}
          >
            Patient Sign In
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("signup");
              setErrorMsg("");
            }}
            className={`py-3 transition-colors ${
              mode === "signup"
                ? "text-teal-700 border-b-2 border-teal-600 bg-teal-50/30"
                : "text-slate-500 hover:text-slate-800"
            }`}
          >
            New Patient Sign Up
          </button>
        </div>
      )}

      <form onSubmit={handleSubmit} className="p-6 space-y-4">
        {!isDoctor && mode === "signup" && (
          <>
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Full Name
              </label>
              <div className="relative">
                <User className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
                <input
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Enter your full name"
                  className="w-full pl-9 pr-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Phone Number (Optional)
              </label>
              <div className="relative">
                <Phone className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
                <input
                  type="tel"
                  value={phone}
                  onChange={(e) => setPhone(e.target.value)}
                  placeholder="Contact number"
                  className="w-full pl-9 pr-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
                />
              </div>
            </div>
          </>
        )}

        <div>
          <label className="block text-xs font-medium text-slate-700 mb-1">
            Email Address
          </label>
          <div className="relative">
            <Mail className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder={isDoctor ? "doctor@dermacdss.org" : "patient@example.com"}
              className="w-full pl-9 pr-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
            />
          </div>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700 mb-1">
            Password
          </label>
          <div className="relative">
            <Lock className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="password"
              required
              minLength={6}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Minimum 6 characters"
              className="w-full pl-9 pr-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
            />
          </div>
        </div>

        {isDoctor && (
          <div className="rounded-xl bg-slate-50 border border-slate-200 p-3 flex items-center justify-between gap-2">
            <div className="text-[11px] text-slate-600">
              <div className="font-semibold text-slate-800">Department Credentials</div>
              <div>doctor@dermacdss.org / Doctor@2026</div>
            </div>
            <button
              type="button"
              onClick={fillDoctorDemo}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-white border border-slate-300 text-xs font-medium text-slate-700 hover:bg-slate-100 shrink-0"
            >
              <KeyRound className="w-3.5 h-3.5" />
              Fill
            </button>
          </div>
        )}

        {errorMsg && (
          <div className="flex items-center gap-2 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        <button
          type="submit"
          disabled={loading}
          className={`w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl text-white text-sm font-semibold shadow-sm transition-colors ${
            isDoctor
              ? "bg-slate-900 hover:bg-slate-800 disabled:bg-slate-500"
              : "bg-teal-600 hover:bg-teal-700 disabled:bg-teal-400"
          }`}
        >
          {loading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Authenticating...</span>
            </>
          ) : !isDoctor && mode === "signup" ? (
            <>
              <UserPlus className="w-4 h-4" />
              <span>Create My Patient Dashboard</span>
            </>
          ) : (
            <>
              <KeyRound className="w-4 h-4" />
              <span>{isDoctor ? "Enter Department Workspace" : "Sign In"}</span>
            </>
          )}
        </button>
      </form>
    </div>
  );
};
