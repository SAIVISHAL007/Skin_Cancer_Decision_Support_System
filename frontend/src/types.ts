export type ModelMode = "clinical_9" | "ham7_v29";

export interface UserAccount {
  id: number;
  role: "patient" | "doctor";
  full_name: string;
  email: string;
  phone: string;
  created_at: string;
}

export interface TopCandidate {
  rank: number;
  class_code: string;
  class_name: string;
  probability: number;
}

export interface CaseSummaryCounts {
  total: number;
  pending: number;
  urgent: number;
  reviewed: number;
}

export interface HealthInfo {
  status: string;
  device: string;
  cuda_available: boolean;
  gpu_name: string;
  trained_checkpoint_loaded: boolean;
  model_mode: string;
  ham7_available: boolean;
  classes: string[];
}

export interface ClinicalCase {
  id: number;
  case_code: string;
  created_at: string;
  updated_at: string;
  status: "pending" | "reviewed";
  patient_name: string;
  age: number;
  sex: string;
  localization: string;
  duration: string;
  symptoms: string[];
  patient_notes: string;
  model_mode: ModelMode;
  top1_class: string;
  top1_name: string;
  top1_prob: number;
  risk_tier: "high" | "moderate" | "low";
  review_recommended: boolean;
  top3: TopCandidate[];
  probabilities: Record<string, number>;
  uncertainty: {
    p_top1: number;
    margin_12: number;
    predictive_entropy: number;
    epistemic_variance: number;
  };
  review_flag: {
    review_recommended: boolean;
    status_label: string;
    triggers: string[];
  };
  abcde_cues: Record<string, unknown>;
  original_image_b64: string;
  roi_image_b64: string;
  gradcam_overlay_b64: string;
  segmentation_mask_b64: string;
  doctor_name: string;
  doctor_diagnosis_code: string;
  doctor_diagnosis_name: string;
  doctor_action: string;
  doctor_notes: string;
  reviewed_at: string;
}

export const DIAGNOSIS_CATALOG: { code: string; name: string }[] = [
  { code: "mel", name: "Melanoma (MEL)" },
  { code: "bcc", name: "Basal Cell Carcinoma (BCC)" },
  { code: "scc", name: "Squamous Cell Carcinoma (SCC)" },
  { code: "ak", name: "Actinic Keratosis (AK)" },
  { code: "bkl", name: "Benign Keratosis-like Lesion (BKL)" },
  { code: "df", name: "Dermatofibroma (DF)" },
  { code: "nv", name: "Melanocytic Nevi (NV)" },
  { code: "vasc", name: "Vascular Lesion (VASC)" },
  { code: "rash", name: "Inflammatory / Benign Dermatosis (RASH)" },
];
