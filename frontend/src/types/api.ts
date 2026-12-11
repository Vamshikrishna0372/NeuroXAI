export type UserRole = "doctor" | "admin";

export type WorkspaceTab =
  | "workbench"
  | "longitudinal"
  | "history"
  | "benchmarks"
  | "admin"
  | "profile";

export type TumorClassName = "Glioma" | "Meningioma" | "Pituitary" | "No-Tumor" | string;

export interface UserResponse {
  id: string;
  full_name: string;
  email: string;
  role: UserRole;
  specialization: string;
  auth_provider?: string;
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  user: UserResponse;
}

export interface UserRegisterPayload {
  full_name: string;
  email: string;
  password: string;
  specialization: string;
}

export interface UserLoginPayload {
  email: string;
  password: string;
}

export interface ProfileUpdatePayload {
  full_name: string;
  specialization?: string;
}

export interface PasswordChangePayload {
  current_password: string;
  new_password: string;
}

export interface PasswordChangeResponse {
  message: string;
}

export interface GradcamMetrics {
  peak_activation: number;
  hotspot_coverage_pct: number;
  primary_quadrant: string;
}

export interface ScanStagesDataUrls {
  original?: string;
  resized?: string;
  denoised?: string;
  clahe?: string;
  gradcam?: string;
}

export interface LesionAnnotation {
  id: string;
  x1_norm: number;
  y1_norm: number;
  x2_norm: number;
  y2_norm: number;
  length_px: number;
  length_mm?: number | null;
  label: string;
}

export interface ScanRecord {
  id: string;
  scan_id: string;
  scan_code: string;
  user_id: string;
  doctor_name: string;
  doctor_email: string;
  patient_label: string;
  tesla_strength: string;
  original_filename: string;
  predicted_class: TumorClassName;
  confidence: number;
  probabilities: Record<string, number>;
  selected_features: number;
  total_features: number;
  inference_time_ms: number;
  raw_image_url: string;
  clahe_image_url: string;
  gradcam_image_url: string;
  gradcam_metrics?: GradcamMetrics | null;
  stages_data_urls?: ScanStagesDataUrls | null;
  clinical_notes: string;
  lesion_annotations?: LesionAnnotation[];
  peer_review_flagged?: boolean;
  peer_review_note?: string | null;
  created_at: string;
  updated_at?: string | null;
}

export interface PeerReviewUpdateRequest {
  flagged: boolean;
  note?: string | null;
}

export interface StressTestRequest {
  noise_level: number;
  blur_level: number;
  motion_level: number;
}

export interface StressTestResponse {
  scan_id: string;
  clean_class: string;
  clean_confidence: number;
  degraded_class: string;
  degraded_confidence: number;
  confidence_delta: number;
  prediction_flipped: boolean;
  probabilities: Record<string, number>;
  inference_time_ms: number;
  noise_level: number;
  blur_level: number;
  motion_level: number;
  gradcam_metrics?: GradcamMetrics | null;
  degraded_clahe_data_url?: string | null;
  degraded_gradcam_data_url: string;
}

export interface ClinicalNotesUpdateRequest {
  clinical_notes: string;
}

export interface AdminOverview {
  total_scans: number;
  total_users: number;
  active_users: number;
  active_doctors: number;
  class_distribution: Record<string, number>;
  average_confidence: number;
  model_loaded: boolean;
  selected_features: number;
  total_features: number;
  recent_scans: ScanRecord[];
}

export interface AdminUserItem {
  id: string;
  full_name: string;
  email: string;
  role: UserRole;
  specialization: string;
  auth_provider?: string;
  is_active: boolean;
  scan_count: number;
  created_at: string;
}

export interface UserStatusToggleResponse {
  id: string;
  email: string;
  role: UserRole;
  is_active: boolean;
  message: string;
}

export interface UserRoleUpdateResponse {
  id: string;
  email: string;
  role: UserRole;
  message: string;
}

export interface AdminScanDeleteResponse {
  scan_id: string;
  deleted_files: number;
  message: string;
}

export interface ArtifactFileStatus {
  filename: string;
  exists: boolean;
  size_bytes: number;
}

export interface AdminArtifactsStatusResponse {
  model_loaded: boolean;
  selected_features: number;
  total_features: number;
  artifacts_dir: string;
  load_error?: string | null;
  files: ArtifactFileStatus[];
}

export interface HealthStatus {
  status: string;
  model_status?: "ready" | "pending" | string;
  model_ready?: boolean;
  database?: string;
  database_connected: boolean;
  db_ping_ms?: number | null;
  storage_mode?: "mongodb_atlas" | "local_mongo" | "in_memory" | string;
  model_loaded: boolean;
  selected_features: number;
  total_features: number;
  load_error?: string | null;
}

export interface GWOConvergencePoint {
  iteration: number;
  best_fitness: number;
  val_accuracy: number;
  selected_features: number;
  a: number;
}

export interface PerClassBenchmark {
  precision: number;
  recall: number;
  specificity?: number;
  roc_auc?: number;
  f1_score: number;
  support: number;
}

export interface BranchBenchmarkMetrics {
  test_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  macro_roc_auc: number;
  roc_auc_computed?: boolean;
  per_class: Record<string, PerClassBenchmark>;
  confusion_matrix: number[][];
}

export interface ArtifactRobustnessItem {
  key: string;
  condition: string;
  noise_level: number;
  blur_level: number;
  motion_level: number;
  baseline_accuracy: number;
  gwo_accuracy: number;
}

export interface BenchmarksData {
  benchmarks_available: boolean;
  model_loaded: boolean;
  message?: string;
  model_name?: string;
  created_at?: string;
  class_names?: string[];
  dataset_splits?: {
    train: { total: number; per_class: Record<string, number>; samples_per_class_target?: number };
    val: { total: number; per_class: Record<string, number> };
    test: { total: number; per_class: Record<string, number> };
  };
  training_history?: {
    epochs: number[];
    train_accuracy: number[];
    val_accuracy: number[];
    train_loss: number[];
    val_loss: number[];
  };
  gwo_optimization?: {
    n_wolves: number;
    max_iter: number;
    total_features: number;
    selected_features: number;
    reduction_percent: number;
    best_fitness: number;
    val_accuracy: number;
    convergence_history: GWOConvergencePoint[];
  };
  baseline_hybrid?: BranchBenchmarkMetrics;
  hybrid_gwo?: BranchBenchmarkMetrics;
  model_comparison?: Array<{
    model: string;
    feature_dim: number;
    test_accuracy: number;
    macro_f1: number;
    macro_roc_auc: number;
  }>;
  artifact_robustness?: ArtifactRobustnessItem[];
}
