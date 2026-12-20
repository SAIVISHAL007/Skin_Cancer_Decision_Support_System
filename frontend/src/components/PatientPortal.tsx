import React, { useEffect, useState } from "react";
import {
  AlertCircle,
  Calendar,
  CheckCircle2,
  Clock,
  FileText,
  Loader2,
  MapPin,
  Printer,
  Send,
  ShieldCheck,
  Upload,
  User,
} from "lucide-react";
import { submitPatientCase } from "../api";
import { ClinicalCase, ModelMode, UserAccount } from "../types";

interface PatientPortalProps {
  currentUser: UserAccount;
  token: string;
  cases: ClinicalCase[];
  defaultModelMode: ModelMode;
  onCaseCreated: (newCase: ClinicalCase) => void;
}

const SYMPTOM_OPTIONS = [
  "Itching",
  "Bleeding",
  "Color Change",
  "Rapid Growth",
  "Pain / Tenderness",
  "Crusting / Ulcer",
];

const LOCALIZATION_OPTIONS = [
  "unknown",
  "face",
  "scalp",
  "ear",
  "neck",
  "chest",
  "back",
  "abdomen",
  "trunk",
  "upper extremity",
  "lower extremity",
  "hand",
  "foot",
  "genital",
];

const DURATION_OPTIONS = [
  "Less than 1 month",
  "1 - 6 months",
  "6 - 12 months",
  "More than 1 year",
  "Unsure",
];

export const PatientPortal: React.FC<PatientPortalProps> = ({
  currentUser,
  token,
  cases,
  defaultModelMode,
  onCaseCreated,
}) => {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");
  const [patientName, setPatientName] = useState(currentUser.full_name);
  const [age, setAge] = useState<number>(45);
  const [sex, setSex] = useState("unknown");
  const [localization, setLocalization] = useState("unknown");
  const [duration, setDuration] = useState("1 - 6 months");
  const [symptoms, setSymptoms] = useState<string[]>([]);
  const [patientNotes, setPatientNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [successCode, setSuccessCode] = useState("");

  useEffect(() => {
    setPatientName(currentUser.full_name);
  }, [currentUser.full_name]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileChange = (selected: File | null) => {
    setErrorMsg("");
    setSuccessCode("");
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    if (selected) {
      setPreviewUrl(URL.createObjectURL(selected));
    } else {
      setPreviewUrl("");
    }
  };

  const toggleSymptom = (sym: string) => {
    setSymptoms((prev) =>
      prev.includes(sym) ? prev.filter((item) => item !== sym) : [...prev, sym]
    );
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setErrorMsg("Please upload a lesion photograph before submitting.");
      return;
    }
    setSubmitting(true);
    setErrorMsg("");
    setSuccessCode("");
    try {
      const created = await submitPatientCase(
        {
          file,
          patient_name: patientName,
          age,
          sex,
          localization,
          duration,
          symptoms,
          patient_notes: patientNotes,
          model_mode: defaultModelMode,
        },
        token
      );
      onCaseCreated(created);
      setSuccessCode(created.case_code);
      setFile(null);
      setPreviewUrl("");
      setSymptoms([]);
      setPatientNotes("");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to submit checkup.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
      {/* Left: Submit New Checkup */}
      <div className="lg:col-span-5 no-print">
        <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-100 bg-slate-50/70 flex items-center gap-2.5">
            <Upload className="w-5 h-5 text-teal-600" />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                New Lesion Checkup
              </h2>
              <p className="text-xs text-slate-500">
                Upload a clear photo and clinical history for dermatologist review
              </p>
            </div>
          </div>

          <form onSubmit={handleSubmit} className="p-6 space-y-4">
            {/* Image Drop / Preview */}
            <div>
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-600 mb-2">
                Lesion Photograph
              </label>
              <label className="flex flex-col items-center justify-center w-full h-44 border-2 border-dashed border-slate-300 rounded-xl cursor-pointer bg-slate-50 hover:bg-teal-50/40 hover:border-teal-400 transition-colors overflow-hidden">
                {previewUrl ? (
                  <img
                    src={previewUrl}
                    alt="Selected lesion preview"
                    className="h-full w-full object-contain p-2"
                  />
                ) : (
                  <div className="flex flex-col items-center justify-center text-center px-4">
                    <Upload className="w-8 h-8 text-slate-400 mb-2" />
                    <span className="text-sm font-medium text-slate-700">
                      Click to upload lesion image
                    </span>
                    <span className="text-xs text-slate-400 mt-1">
                      JPG, PNG, or WEBP
                    </span>
                  </div>
                )}
                <input
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  className="hidden"
                  onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
                />
              </label>
            </div>

            {/* Patient Details */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="sm:col-span-2">
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Patient Name / Identifier
                </label>
                <div className="relative">
                  <User className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
                  <input
                    type="text"
                    value={patientName}
                    onChange={(e) => setPatientName(e.target.value)}
                    className="w-full pl-9 pr-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
                    placeholder="e.g., Patient #104 or Full Name"
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Age (Years)
                </label>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={age}
                  onChange={(e) => setAge(Number(e.target.value) || 1)}
                  className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Biological Sex
                </label>
                <select
                  value={sex}
                  onChange={(e) => setSex(e.target.value)}
                  className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-teal-500"
                >
                  <option value="unknown">Prefer not to say / Unknown</option>
                  <option value="female">Female</option>
                  <option value="male">Male</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Body Location
                </label>
                <select
                  value={localization}
                  onChange={(e) => setLocalization(e.target.value)}
                  className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-teal-500"
                >
                  {LOCALIZATION_OPTIONS.map((loc) => (
                    <option key={loc} value={loc}>
                      {loc.charAt(0).toUpperCase() + loc.slice(1)}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-700 mb-1">
                  Duration
                </label>
                <select
                  value={duration}
                  onChange={(e) => setDuration(e.target.value)}
                  className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg bg-white focus:outline-none focus:ring-2 focus:ring-teal-500"
                >
                  {DURATION_OPTIONS.map((d) => (
                    <option key={d} value={d}>
                      {d}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Symptoms */}
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">
                Reported Symptoms
              </label>
              <div className="flex flex-wrap gap-1.5">
                {SYMPTOM_OPTIONS.map((sym) => {
                  const active = symptoms.includes(sym);
                  return (
                    <button
                      type="button"
                      key={sym}
                      onClick={() => toggleSymptom(sym)}
                      className={`px-2.5 py-1 rounded-full text-xs font-medium border transition-colors ${
                        active
                          ? "bg-teal-600 text-white border-teal-600"
                          : "bg-slate-50 text-slate-600 border-slate-200 hover:border-teal-300"
                      }`}
                    >
                      {sym}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Notes */}
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Additional Notes for Doctor
              </label>
              <textarea
                rows={2}
                value={patientNotes}
                onChange={(e) => setPatientNotes(e.target.value)}
                placeholder="Describe any recent changes, sun exposure, or family history..."
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
              />
            </div>

            {errorMsg && (
              <div className="flex items-center gap-2 text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-3 py-2">
                <AlertCircle className="w-4 h-4 shrink-0" />
                <span>{errorMsg}</span>
              </div>
            )}

            {successCode && (
              <div className="flex items-center gap-2 text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>
                  Case <strong>{successCode}</strong> submitted and queued for dermatologist review.
                </span>
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-teal-600 hover:bg-teal-700 disabled:bg-teal-400 text-white text-sm font-semibold shadow-sm transition-colors"
            >
              {submitting ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Running AI Screening & Submitting...</span>
                </>
              ) : (
                <>
                  <Send className="w-4 h-4" />
                  <span>Submit for Specialist Review</span>
                </>
              )}
            </button>

            <div className="flex items-start gap-2 text-[11px] text-slate-500 bg-slate-50 rounded-lg p-2.5 border border-slate-100">
              <ShieldCheck className="w-4 h-4 text-teal-600 shrink-0 mt-0.5" />
              <span>
                Your clinical metadata is stored strictly for physician reference. Final medical interpretation is provided by a dermatologist.
              </span>
            </div>
          </form>
        </div>
      </div>

      {/* Right: Submitted Cases & Doctor Feedback */}
      <div className="lg:col-span-7 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              My Submissions & Specialist Feedback
            </h2>
            <p className="text-xs text-slate-500">
              Track review status and view confirmed clinical guidance from your doctor
            </p>
          </div>
          <span className="text-xs font-medium text-slate-600 bg-white border border-slate-200 px-3 py-1 rounded-full">
            {cases.length} {cases.length === 1 ? "Case" : "Cases"}
          </span>
        </div>

        {cases.length === 0 ? (
          <div className="bg-white rounded-2xl border border-slate-200 p-10 text-center">
            <FileText className="w-10 h-10 text-slate-300 mx-auto mb-3" />
            <p className="text-sm font-medium text-slate-700">No submissions yet</p>
            <p className="text-xs text-slate-500 mt-1">
              Upload a lesion photograph on the left to begin a clinical checkup.
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            {cases.map((c) => (
              <div
                key={c.id}
                className="bg-white rounded-2xl border border-slate-200 shadow-sm p-5"
              >
                <div className="flex flex-col sm:flex-row gap-4">
                  <img
                    src={`data:image/jpeg;base64,${c.original_image_b64}`}
                    alt={c.case_code}
                    className="w-24 h-24 rounded-xl object-cover border border-slate-200 shrink-0"
                  />
                  <div className="flex-1 min-w-0">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-bold text-slate-900">
                          {c.case_code}
                        </span>
                        <span className="text-xs text-slate-500">
                          {c.patient_name} ({c.age}y, {c.sex})
                        </span>
                      </div>
                      {c.status === "reviewed" ? (
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200">
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          Reviewed by Specialist
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-50 text-amber-700 border border-amber-200">
                          <Clock className="w-3.5 h-3.5" />
                          Pending Dermatologist Review
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-4 text-xs text-slate-500 mt-2">
                      <span className="inline-flex items-center gap-1">
                        <MapPin className="w-3.5 h-3.5" />
                        {c.localization}
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Calendar className="w-3.5 h-3.5" />
                        {c.created_at}
                      </span>
                    </div>

                    {c.symptoms.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 mt-2">
                        {c.symptoms.map((s) => (
                          <span
                            key={s}
                            className="px-2 py-0.5 rounded-md bg-slate-100 text-slate-600 text-[11px] font-medium"
                          >
                            {s}
                          </span>
                        ))}
                      </div>
                    )}

                    {/* Doctor Response */}
                    {c.status === "reviewed" ? (
                      <div className="mt-4 rounded-xl bg-emerald-50/60 border border-emerald-200 p-3.5 space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold uppercase tracking-wider text-emerald-800">
                            Confirmed Clinical Assessment
                          </span>
                          <button
                            type="button"
                            onClick={() => window.print()}
                            className="no-print inline-flex items-center gap-1 text-xs font-medium text-emerald-700 hover:text-emerald-900"
                          >
                            <Printer className="w-3.5 h-3.5" />
                            Print
                          </button>
                        </div>
                        <div className="text-sm font-semibold text-slate-900">
                          {c.doctor_diagnosis_name}
                        </div>
                        <div className="text-xs font-medium text-teal-800 bg-white/80 border border-emerald-200 rounded-lg px-2.5 py-1.5 inline-block">
                          Recommended Next Step: {c.doctor_action}
                        </div>
                        {c.doctor_notes && (
                          <p className="text-xs text-slate-700 leading-relaxed">
                            <span className="font-semibold">Doctor Notes:</span> {c.doctor_notes}
                          </p>
                        )}
                        <p className="text-[11px] text-slate-500">
                          Signed by {c.doctor_name} on {c.reviewed_at}
                        </p>
                      </div>
                    ) : (
                      <div className="mt-3 rounded-xl bg-slate-50 border border-slate-200 p-3 text-xs text-slate-600">
                        Your lesion checkup has been queued. Once the attending dermatologist completes the review, confirmed findings and recommended next steps will appear here.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
