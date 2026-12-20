import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ClipboardList,
  Clock,
  Eye,
  FileCheck2,
  Layers,
  Loader2,
  Printer,
  RefreshCw,
  ShieldAlert,
  Stethoscope,
  Trash2,
  UserCheck,
} from "lucide-react";
import { deleteCase, reanalyzeCase, submitDoctorReview } from "../api";
import { CaseSummaryCounts, ClinicalCase, DIAGNOSIS_CATALOG, ModelMode, UserAccount } from "../types";

interface DoctorWorkspaceProps {
  currentUser: UserAccount;
  token: string;
  cases: ClinicalCase[];
  summary: CaseSummaryCounts;
  ham7Available: boolean;
  onCaseUpdated: (updated: ClinicalCase) => void;
  onCaseDeleted: (caseId: number) => void;
}

type VisualTab = "original" | "roi" | "gradcam" | "mask";
type QueueFilter = "all" | "pending" | "reviewed";

const RISK_BADGE: Record<string, string> = {
  high: "bg-rose-50 text-rose-700 border-rose-200",
  moderate: "bg-amber-50 text-amber-700 border-amber-200",
  low: "bg-emerald-50 text-emerald-700 border-emerald-200",
};

const ACTION_OPTIONS = [
  "Routine Follow-up / Monitoring",
  "In-Person Dermoscopy Examination",
  "Urgent Biopsy & Histopathology Referral",
];

export const DoctorWorkspace: React.FC<DoctorWorkspaceProps> = ({
  currentUser,
  token,
  cases,
  summary,
  ham7Available,
  onCaseUpdated,
  onCaseDeleted,
}) => {
  const [filter, setFilter] = useState<QueueFilter>("all");
  const [selectedId, setSelectedId] = useState<number | null>(cases[0]?.id ?? null);
  const [visualTab, setVisualTab] = useState<VisualTab>("gradcam");

  const [doctorName, setDoctorName] = useState(currentUser.full_name);
  const [diagCode, setDiagCode] = useState("mel");
  const [action, setAction] = useState(ACTION_OPTIONS[1]);
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [reanalyzing, setReanalyzing] = useState(false);
  const [saveMessage, setSaveMessage] = useState("");
  const [errorMessage, setErrorMessage] = useState("");

  const filteredCases = cases.filter((c) => {
    if (filter === "pending") return c.status === "pending";
    if (filter === "reviewed") return c.status === "reviewed";
    return true;
  });

  const activeCase =
    filteredCases.find((c) => c.id === selectedId) || filteredCases[0] || null;

  useEffect(() => {
    if (!activeCase) return;
    setSelectedId(activeCase.id);
    setDiagCode(activeCase.doctor_diagnosis_code || activeCase.top1_class || "mel");
    setAction(
      activeCase.doctor_action ||
        (activeCase.risk_tier === "high"
          ? ACTION_OPTIONS[2]
          : activeCase.risk_tier === "moderate"
          ? ACTION_OPTIONS[1]
          : ACTION_OPTIONS[0])
    );
    setNotes(activeCase.doctor_notes || "");
    setSaveMessage("");
    setErrorMessage("");
  }, [activeCase?.id]);

  const handleModeSwitch = async (mode: ModelMode) => {
    if (!activeCase || activeCase.model_mode === mode) return;
    setReanalyzing(true);
    setSaveMessage("");
    setErrorMessage("");
    try {
      const updated = await reanalyzeCase(activeCase.id, mode, token);
      onCaseUpdated(updated);
      if (!updated.doctor_diagnosis_code) {
        setDiagCode(updated.top1_class);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to re-analyze case in selected mode."
      );
    } finally {
      setReanalyzing(false);
    }
  };

  const handleReviewSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeCase) return;
    setSaving(true);
    setSaveMessage("");
    setErrorMessage("");
    const found = DIAGNOSIS_CATALOG.find((d) => d.code === diagCode);
    try {
      const updated = await submitDoctorReview(
        activeCase.id,
        {
          doctor_name: doctorName,
          doctor_diagnosis_code: diagCode,
          doctor_diagnosis_name: found ? found.name : diagCode.toUpperCase(),
          doctor_action: action,
          doctor_notes: notes,
        },
        token
      );
      onCaseUpdated(updated);
      setSaveMessage("Review saved and published to Patient Portal.");
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to save clinical review."
      );
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (caseId: number) => {
    setErrorMessage("");
    try {
      await deleteCase(caseId, token);
      onCaseDeleted(caseId);
      if (selectedId === caseId) {
        setSelectedId(null);
      }
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to delete case."
      );
    }
  };

  const getVisualSrc = (c: ClinicalCase) => {
    if (visualTab === "roi") return `data:image/jpeg;base64,${c.roi_image_b64}`;
    if (visualTab === "gradcam") return `data:image/jpeg;base64,${c.gradcam_overlay_b64}`;
    if (visualTab === "mask") return `data:image/png;base64,${c.segmentation_mask_b64}`;
    return `data:image/jpeg;base64,${c.original_image_b64}`;
  };

  return (
    <div className="space-y-5">
      {/* Clinic Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 no-print">
        <div className="bg-white rounded-2xl border border-slate-200 p-4 flex items-center gap-3.5 shadow-sm">
          <div className="w-10 h-10 rounded-xl bg-slate-100 text-slate-700 flex items-center justify-center">
            <ClipboardList className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs font-medium text-slate-500">Total Cases</div>
            <div className="text-xl font-bold text-slate-900">{summary.total}</div>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-4 flex items-center gap-3.5 shadow-sm">
          <div className="w-10 h-10 rounded-xl bg-amber-50 text-amber-600 flex items-center justify-center">
            <Clock className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs font-medium text-slate-500">Pending Review</div>
            <div className="text-xl font-bold text-slate-900">{summary.pending}</div>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-4 flex items-center gap-3.5 shadow-sm">
          <div className="w-10 h-10 rounded-xl bg-rose-50 text-rose-600 flex items-center justify-center">
            <ShieldAlert className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs font-medium text-slate-500">High-Risk Urgent</div>
            <div className="text-xl font-bold text-rose-700">{summary.urgent}</div>
          </div>
        </div>

        <div className="bg-white rounded-2xl border border-slate-200 p-4 flex items-center gap-3.5 shadow-sm">
          <div className="w-10 h-10 rounded-xl bg-emerald-50 text-emerald-600 flex items-center justify-center">
            <UserCheck className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs font-medium text-slate-500">Reviewed</div>
            <div className="text-xl font-bold text-emerald-700">{summary.reviewed}</div>
          </div>
        </div>
      </div>

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Triage Queue */}
        <div className="lg:col-span-4 no-print">
          <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
            <div className="px-4 py-3 border-b border-slate-100 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Stethoscope className="w-4 h-4 text-teal-600" />
                <h2 className="text-sm font-semibold text-slate-900">Triage Queue</h2>
              </div>
              <div className="flex bg-slate-100 rounded-lg p-0.5 text-xs">
                {(["all", "pending", "reviewed"] as QueueFilter[]).map((f) => (
                  <button
                    key={f}
                    type="button"
                    onClick={() => setFilter(f)}
                    className={`px-2.5 py-1 rounded-md font-medium capitalize transition-colors ${
                      filter === f
                        ? "bg-white text-slate-900 shadow-sm"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {f}
                  </button>
                ))}
              </div>
            </div>

            <div className="divide-y divide-slate-100 max-h-[680px] overflow-y-auto">
              {filteredCases.length === 0 ? (
                <div className="p-8 text-center text-xs text-slate-500">
                  No cases match this filter.
                </div>
              ) : (
                filteredCases.map((c) => {
                  const isSelected = activeCase?.id === c.id;
                  return (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setSelectedId(c.id)}
                      className={`w-full text-left p-3.5 flex items-center gap-3 transition-colors ${
                        isSelected
                          ? "bg-teal-50/70 border-l-4 border-l-teal-600"
                          : "hover:bg-slate-50"
                      }`}
                    >
                      <img
                        src={`data:image/jpeg;base64,${c.original_image_b64}`}
                        alt={c.case_code}
                        className="w-12 h-12 rounded-lg object-cover border border-slate-200 shrink-0"
                      />
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-bold text-slate-900 truncate">
                            {c.case_code}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase border ${
                              RISK_BADGE[c.risk_tier]
                            }`}
                          >
                            {c.risk_tier}
                          </span>
                        </div>
                        <div className="text-xs text-slate-600 truncate mt-0.5">
                          {c.patient_name} ({c.age}y)
                        </div>
                        <div className="flex items-center justify-between mt-1">
                          <span className="text-[11px] font-medium text-teal-700">
                            AI: {c.top1_class.toUpperCase()} ({(c.top1_prob * 100).toFixed(1)}%)
                          </span>
                          <span className="text-[10px] text-slate-400 uppercase font-semibold">
                            {c.status}
                          </span>
                        </div>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>

        {/* Right: Active Case Clinical Decision Support */}
        <div className="lg:col-span-8">
          {!activeCase ? (
            <div className="bg-white rounded-2xl border border-slate-200 p-12 text-center">
              <Stethoscope className="w-10 h-10 text-slate-300 mx-auto mb-3" />
              <p className="text-sm font-medium text-slate-700">
                Select a case from the triage queue
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Cases submitted in the Patient Portal appear here automatically.
              </p>
            </div>
          ) : (
            <div className="space-y-5">
              {/* Case Header */}
              <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 flex flex-wrap items-center justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2.5">
                    <h2 className="text-lg font-bold text-slate-900">
                      {activeCase.case_code}
                    </h2>
                    <span
                      className={`px-2.5 py-0.5 rounded-full text-xs font-semibold uppercase border ${
                        RISK_BADGE[activeCase.risk_tier]
                      }`}
                    >
                      {activeCase.risk_tier} risk
                    </span>
                    {activeCase.status === "reviewed" && (
                      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Reviewed
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-500 mt-1">
                    Submitted {activeCase.created_at} • {activeCase.patient_name} ({activeCase.age}y, {activeCase.sex}, {activeCase.localization})
                  </p>
                </div>

                <div className="flex items-center gap-2 no-print">
                  <button
                    type="button"
                    onClick={() => window.print()}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Printer className="w-3.5 h-3.5" />
                    Print Report
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDelete(activeCase.id)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-rose-200 text-xs font-medium text-rose-600 hover:bg-rose-50"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Delete
                  </button>
                </div>
              </div>

              {/* Visual XAI + AI Differential */}
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
                {/* Visual & Explainability */}
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Eye className="w-4 h-4 text-teal-600" />
                      <h3 className="text-sm font-semibold text-slate-900">
                        Lesion & XAI Attribution
                      </h3>
                    </div>
                    <div className="flex bg-slate-100 rounded-lg p-0.5 text-[11px] no-print">
                      {(
                        [
                          ["original", "Original"],
                          ["roi", "ROI"],
                          ["gradcam", "Grad-CAM"],
                          ["mask", "Mask"],
                        ] as [VisualTab, string][]
                      ).map(([tabKey, label]) => (
                        <button
                          key={tabKey}
                          type="button"
                          onClick={() => setVisualTab(tabKey)}
                          className={`px-2 py-1 rounded-md font-medium transition-colors ${
                            visualTab === tabKey
                              ? "bg-white text-slate-900 shadow-sm"
                              : "text-slate-600 hover:text-slate-900"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="aspect-square max-h-72 w-full bg-slate-950 rounded-xl overflow-hidden flex items-center justify-center">
                    <img
                      src={getVisualSrc(activeCase)}
                      alt={visualTab}
                      className="w-full h-full object-contain"
                    />
                  </div>

                  {/* ABCDE Cues */}
                  <div className="pt-1">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                      Automated ABCDE Cues
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {Object.entries(activeCase.abcde_cues || {}).map(([k, v]) => (
                        <span
                          key={k}
                          className="px-2 py-0.5 rounded-md bg-slate-100 text-slate-700 text-[11px]"
                        >
                          <span className="font-semibold">{k.replace(/_/g, " ")}:</span>{" "}
                          {typeof v === "number" ? v.toFixed(2) : String(v)}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                {/* AI Decision Support */}
                <div className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-4">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Activity className="w-4 h-4 text-teal-600" />
                      <h3 className="text-sm font-semibold text-slate-900">
                        AI Visual Decision Support
                      </h3>
                    </div>
                    <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded-md bg-teal-50 text-teal-700 border border-teal-200">
                      <Layers className="w-3 h-3" />
                      {activeCase.model_mode === "ham7_v29"
                        ? "7-Class HAM10000 (v2.9)"
                        : "9-Class Clinical (v2.5+v2.6)"}
                    </span>
                  </div>

                  {/* Model Mode Switcher */}
                  <div className="flex items-center justify-between gap-2 bg-slate-50 border border-slate-200 rounded-xl p-2.5 no-print">
                    <span className="text-xs font-medium text-slate-600">
                      Switch Model Mode:
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={reanalyzing || activeCase.model_mode === "clinical_9"}
                        onClick={() => handleModeSwitch("clinical_9")}
                        className={`px-2.5 py-1 rounded-lg text-xs font-medium border transition-colors ${
                          activeCase.model_mode === "clinical_9"
                            ? "bg-teal-600 text-white border-teal-600"
                            : "bg-white text-slate-700 border-slate-200 hover:border-teal-400"
                        }`}
                      >
                        9-Class Clinical
                      </button>
                      {ham7Available && (
                        <button
                          type="button"
                          disabled={reanalyzing || activeCase.model_mode === "ham7_v29"}
                          onClick={() => handleModeSwitch("ham7_v29")}
                          className={`px-2.5 py-1 rounded-lg text-xs font-medium border transition-colors ${
                            activeCase.model_mode === "ham7_v29"
                              ? "bg-teal-600 text-white border-teal-600"
                              : "bg-white text-slate-700 border-slate-200 hover:border-teal-400"
                          }`}
                        >
                          7-Class HAM10000
                        </button>
                      )}
                      {reanalyzing && (
                        <Loader2 className="w-4 h-4 text-teal-600 animate-spin" />
                      )}
                    </div>
                  </div>

                  {/* Top-3 Differential */}
                  <div className="space-y-2.5">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Top-3 Differential Candidates
                    </div>
                    {activeCase.top3.map((cand) => (
                      <div key={cand.class_code} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-semibold text-slate-800">
                            #{cand.rank} {cand.class_name}
                          </span>
                          <span className="font-bold text-slate-900">
                            {(cand.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="w-full h-2 bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              cand.rank === 1 ? "bg-teal-600" : "bg-slate-400"
                            }`}
                            style={{ width: `${Math.min(100, cand.probability * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Uncertainty & Review Flag */}
                  <div className="grid grid-cols-2 gap-2 pt-1">
                    <div className="bg-slate-50 rounded-xl p-2.5 border border-slate-100">
                      <div className="text-[11px] text-slate-500">Confidence / Margin</div>
                      <div className="text-xs font-bold text-slate-900 mt-0.5">
                        {(activeCase.uncertainty.p_top1 * 100).toFixed(1)}% /{" "}
                        {(activeCase.uncertainty.margin_12 * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="bg-slate-50 rounded-xl p-2.5 border border-slate-100">
                      <div className="text-[11px] text-slate-500">Entropy / Epistemic</div>
                      <div className="text-xs font-bold text-slate-900 mt-0.5">
                        {activeCase.uncertainty.predictive_entropy.toFixed(3)} /{" "}
                        {activeCase.uncertainty.epistemic_variance.toFixed(4)}
                      </div>
                    </div>
                  </div>

                  {activeCase.review_flag?.review_recommended && (
                    <div className="flex items-start gap-2 rounded-xl bg-amber-50 border border-amber-200 p-3 text-xs text-amber-900">
                      <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
                      <div>
                        <div className="font-semibold">
                          Specialist Review Flagged ({activeCase.review_flag.status_label})
                        </div>
                        <div className="text-[11px] text-amber-800 mt-0.5">
                          {activeCase.review_flag.triggers.join("; ")}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* Patient Metadata Reference + Doctor Sign-Off */}
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                <div className="xl:col-span-5 bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Patient Metadata Reference
                    </h3>
                    <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded bg-slate-100 text-slate-600">
                      0% AI Bias
                    </span>
                  </div>
                  <dl className="grid grid-cols-2 gap-y-2.5 gap-x-3 text-xs">
                    <div>
                      <dt className="text-slate-400">Patient</dt>
                      <dd className="font-medium text-slate-800">{activeCase.patient_name}</dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Age / Sex</dt>
                      <dd className="font-medium text-slate-800">
                        {activeCase.age} yrs / {activeCase.sex}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Body Site</dt>
                      <dd className="font-medium text-slate-800 capitalize">
                        {activeCase.localization}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-400">Duration</dt>
                      <dd className="font-medium text-slate-800">
                        {activeCase.duration || "Not specified"}
                      </dd>
                    </div>
                  </dl>
                  <div>
                    <div className="text-xs text-slate-400 mb-1">Reported Symptoms</div>
                    <div className="flex flex-wrap gap-1.5">
                      {activeCase.symptoms.length > 0 ? (
                        activeCase.symptoms.map((s) => (
                          <span
                            key={s}
                            className="px-2 py-0.5 rounded-md bg-slate-100 text-slate-700 text-[11px] font-medium"
                          >
                            {s}
                          </span>
                        ))
                      ) : (
                        <span className="text-xs text-slate-500">None reported</span>
                      )}
                    </div>
                  </div>
                  {activeCase.patient_notes && (
                    <div>
                      <div className="text-xs text-slate-400 mb-1">Patient Notes</div>
                      <p className="text-xs text-slate-700 bg-slate-50 rounded-lg p-2.5 border border-slate-100">
                        {activeCase.patient_notes}
                      </p>
                    </div>
                  )}
                </div>

                {/* Doctor Decision Form */}
                <form
                  onSubmit={handleReviewSubmit}
                  className="xl:col-span-7 bg-white rounded-2xl border border-slate-200 shadow-sm p-5 space-y-3.5"
                >
                  <div className="flex items-center gap-2">
                    <FileCheck2 className="w-4 h-4 text-teal-600" />
                    <h3 className="text-sm font-semibold text-slate-900">
                      Dermatologist Sign-Off & Patient Response
                    </h3>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div>
                      <label className="block text-xs font-medium text-slate-700 mb-1">
                        Attending Physician
                      </label>
                      <input
                        type="text"
                        value={doctorName}
                        onChange={(e) => setDoctorName(e.target.value)}
                        className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
                      />
                    </div>

                    <div>
                      <label className="block text-xs font-medium text-slate-700 mb-1">
                        Confirmed / Override Diagnosis
                      </label>
                      <select
                        value={diagCode}
                        onChange={(e) => setDiagCode(e.target.value)}
                        className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-teal-500"
                      >
                        {DIAGNOSIS_CATALOG.map((d) => (
                          <option key={d.code} value={d.code}>
                            {d.name}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="sm:col-span-2">
                      <label className="block text-xs font-medium text-slate-700 mb-1">
                        Recommended Clinical Action
                      </label>
                      <select
                        value={action}
                        onChange={(e) => setAction(e.target.value)}
                        className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-teal-500"
                      >
                        {ACTION_OPTIONS.map((opt) => (
                          <option key={opt} value={opt}>
                            {opt}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="sm:col-span-2">
                      <label className="block text-xs font-medium text-slate-700 mb-1">
                        Clinical Notes for Patient
                      </label>
                      <textarea
                        rows={3}
                        value={notes}
                        onChange={(e) => setNotes(e.target.value)}
                        placeholder="Provide clinical impression, follow-up instructions, or biopsy guidance..."
                        className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
                      />
                    </div>
                  </div>

                  {errorMessage && (
                    <div className="flex items-center gap-2 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
                      <AlertTriangle className="w-4 h-4 shrink-0" />
                      <span>{errorMessage}</span>
                    </div>
                  )}

                  {saveMessage && (
                    <div className="flex items-center gap-2 text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">
                      <CheckCircle2 className="w-4 h-4 shrink-0" />
                      <span>{saveMessage}</span>
                    </div>
                  )}

                  <div className="flex items-center justify-end gap-2 no-print">
                    <button
                      type="submit"
                      disabled={saving}
                      className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:bg-slate-500 text-white text-sm font-semibold transition-colors"
                    >
                      {saving ? (
                        <>
                          <Loader2 className="w-4 h-4 animate-spin" />
                          <span>Saving...</span>
                        </>
                      ) : (
                        <>
                          <RefreshCw className="w-4 h-4" />
                          <span>Approve & Send to Patient</span>
                        </>
                      )}
                    </button>
                  </div>
                </form>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
