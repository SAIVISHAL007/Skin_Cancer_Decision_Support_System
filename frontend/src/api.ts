import { CaseSummaryCounts, ClinicalCase, HealthInfo, ModelMode, UserAccount } from "./types";

const API_BASE = "/api";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) message = String(data.detail);
    } catch {
      const text = await res.text();
      if (text) message = text;
    }
    throw new Error(message);
  }
  return res.json() as Promise<T>;
}

function authHeaders(token: string): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch(`${API_BASE}/health`);
  return handleJson<HealthInfo>(res);
}

export async function signupPatient(payload: {
  full_name: string;
  email: string;
  phone: string;
  password: string;
}): Promise<{ token: string; user: UserAccount }> {
  const res = await fetch(`${API_BASE}/auth/signup`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<{ token: string; user: UserAccount }>(res);
}

export async function loginAccount(payload: {
  email: string;
  password: string;
  role: "patient" | "doctor";
}): Promise<{ token: string; user: UserAccount }> {
  const res = await fetch(`${API_BASE}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleJson<{ token: string; user: UserAccount }>(res);
}

export async function fetchCurrentUser(token: string): Promise<UserAccount> {
  const res = await fetch(`${API_BASE}/auth/me`, {
    headers: authHeaders(token),
  });
  const data = await handleJson<{ user: UserAccount }>(res);
  return data.user;
}

export async function logoutAccount(token: string): Promise<void> {
  await fetch(`${API_BASE}/auth/logout`, {
    method: "POST",
    headers: authHeaders(token),
  });
}

export async function fetchCases(
  token: string
): Promise<{ summary: CaseSummaryCounts; cases: ClinicalCase[] }> {
  const res = await fetch(`${API_BASE}/cases`, {
    headers: authHeaders(token),
  });
  return handleJson<{ summary: CaseSummaryCounts; cases: ClinicalCase[] }>(res);
}

export async function submitPatientCase(
  form: {
    file: File;
    patient_name: string;
    age: number;
    sex: string;
    localization: string;
    duration: string;
    symptoms: string[];
    patient_notes: string;
    model_mode: ModelMode;
  },
  token: string
): Promise<ClinicalCase> {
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
    headers: authHeaders(token),
    body: fd,
  });
  const data = await handleJson<{ case: ClinicalCase }>(res);
  return data.case;
}

export async function reanalyzeCase(
  caseId: number,
  modelMode: ModelMode,
  token: string
): Promise<ClinicalCase> {
  const res = await fetch(`${API_BASE}/cases/${caseId}/reanalyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(token) },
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
  },
  token: string
): Promise<ClinicalCase> {
  const res = await fetch(`${API_BASE}/cases/${caseId}/review`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json", ...authHeaders(token) },
    body: JSON.stringify(payload),
  });
  const data = await handleJson<{ case: ClinicalCase }>(res);
  return data.case;
}

export async function deleteCase(caseId: number, token: string): Promise<void> {
  const res = await fetch(`${API_BASE}/cases/${caseId}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
  await handleJson<{ deleted: boolean }>(res);
}
