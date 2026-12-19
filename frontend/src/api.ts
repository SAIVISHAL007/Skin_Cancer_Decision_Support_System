import { CaseSummaryCounts, ClinicalCase, HealthInfo, ModelMode } from "./types";

const API_BASE = "/api";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Request failed with status ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch(`${API_BASE}/health`);
  return handleJson<HealthInfo>(res);
}

export async function fetchCases(): Promise<{ summary: CaseSummaryCounts; cases: ClinicalCase[] }> {
  const res = await fetch(`${API_BASE}/cases`);
  return handleJson<{ summary: CaseSummaryCounts; cases: ClinicalCase[] }>(res);
}

export async function submitPatientCase(form: {
  file: File;
  patient_name: string;
  age: number;
  sex: string;
  localization: string;
  duration: string;
  symptoms: string[];
  patient_notes: string;
  model_mode: ModelMode;
}): Promise<ClinicalCase> {
  const fd = new FormData();
  fd.append("image", form.file);
  fd.append("patient_name", form.patient_name);
  fd.append("age", String(form.age));
  fd.append("sex", form.sex);
  fd.append("localization", form.localization);
  fd.append("duration", form.duration);
  fd.append("symptoms", JSON.stringify(form.symptoms));
  fd.append("patient_notes", form.patient_notes);
  fd.append("model_mode", form.model_mode);

  const res = await fetch(`${API_BASE}/cases`, {
    method: "POST",
    body: fd,
  });
  const data = await handleJson<{ case: ClinicalCase }>(res);
  return data.case;
}

export async function reanalyzeCase(caseId: number, modelMode: ModelMode): Promise<ClinicalCase> {
  const res = await fetch(`${API_BASE}/cases/${caseId}/reanalyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_mode: modelMode }),
  });
  const data = await handleJson<{ case: ClinicalCase }>(res);
  return data.case;
}

export async function submitDoctorReview(
  caseId: number,
  payload: {
    doctor_name: string;
    doctor_diagnosis_code: string;
    doctor_diagnosis_name: string;
    doctor_action: string;
    doctor_notes: string;
  }
): Promise<ClinicalCase> {
  const res = await fetch(`${API_BASE}/cases/${caseId}/review`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await handleJson<{ case: ClinicalCase }>(res);
  return data.case;
}

export async function deleteCase(caseId: number): Promise<void> {
  const res = await fetch(`${API_BASE}/cases/${caseId}`, { method: "DELETE" });
  await handleJson<{ deleted: boolean }>(res);
}
