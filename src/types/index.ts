export type SensorData = {
  mq2: number;   // Combustible Gas (Methane)
  mq3: number;   // Alcohol (Ethanol)
  mq135: number; // Air Quality (CO2/VOC)
};

export type SensorHistoryPoint = SensorData & { time: string };

export type WeatherData = {
  temperature: number;
  humidity: number;
  pressure: number | null;
};

export type Diagnosis = string;

export type Confidence = {
  healthy: number;
  fungal_blight: number;
  fermentation_rot: number;
  harvest_shock: number;
  unripe: number;
};

export type ReadingContext = 'soil' | 'air' | 'canopy' | 'fruit' | 'other';

export type HarvestStatus = 'in_soil' | 'harvested';

export type ScanRecord = {
  id: number;
  timestamp: string;
  mq2: number;
  mq3: number;
  mq135: number;
  temperature: number | null;
  humidity: number | null;
  pressure?: number | null;
  diagnosis: string;
  diagnosis_display?: string | null;
  confidence: Confidence | null;
  label: string | null;
  label_display?: string | null;
  severity: number | null;
  notes: string | null;
  baseline?: SensorData | null;
  baseline_name?: string | null;
  baseline_last_captured?: string | null;
  details?: string | null;
  image_file?: string | null;
  image_url?: string | null;
  crop_label?: string | null;
  reading_context?: ReadingContext | null;
  harvest_status?: HarvestStatus | null;
  project_name?: string | null;
  location_name?: string | null;
  sensor_history?: SensorHistoryPoint[] | null;
};

export type ModelStatus = {
  version: string;
  accuracy: number | null;
  precision?: number | null;
  recall?: number | null;
  f1_score?: number | null;
  training_samples: number;
  real_training_samples?: number | null;
  status: 'idle' | 'training' | 'done' | 'error';
  message: string | null;
  last_trained: string | null;
  logs?: string[] | null;
  cv_scores?: number[] | null;
  per_class_metrics?: Record<string, {
    precision: number;
    recall: number;
    f1_score: number;
    support: number;
  }> | null;
  confusion_matrix?: {
    labels: string[];
    matrix: number[][];
  } | null;
  dataset_summary?: {
    reviewed_total: number;
    validated_total: number;
    rejected_total: number;
    training_ready_total: number;
    labeled_total: number;
    included_total: number;
    included_breakdown: Record<string, number>;
    excluded_breakdown: Record<string, number>;
  } | null;
  training_lineage?: {
    lineage_hash: string;
    included_scan_count: number;
    included_scan_ids: number[];
    included_scan_ids_preview: number[];
    source_breakdown: Record<string, number>;
    label_breakdown: Record<string, number>;
    weighted_scan_ids: Record<string, number[]>;
  } | null;
};

export type TrainingRun = {
  id: number;
  version: string;
  trained_at: string;
  accuracy: number | null;
  precision_macro: number | null;
  recall_macro: number | null;
  f1_macro: number | null;
  training_samples: number | null;
  real_training_samples: number | null;
  cv_scores: number[];
  per_class: Record<string, { precision: number; recall: number; f1_score: number; support: number }>;
  label_breakdown: Record<string, number>;
  source_breakdown: Record<string, number>;
  evaluation_mode: string | null;
  lineage_hash: string | null;
  notes: string | null;
};

export type HardwareMode = 'wifi' | 'usb' | 'simulation';
export type ActiveTab = 'home' | 'dashboard' | 'label' | 'review' | 'explore' | 'train' | 'csto' | 'diagnostics';
export const DIAG_COLORS: Record<string, string> = {
  'Healthy': '#10b981',
  'healthy': '#10b981',
  'Confirmed Blight': '#f43f5e',
  'fungal_blight': '#f43f5e',
  'High Ethanol - Fermentation/Rot': '#f59e0b',
  'fermentation_rot': '#f59e0b',
  'Harvest Shock / Bruising': '#f97316',
  'Accelerated Post-Harvest Degradation (Bruising)': '#f97316',
  'harvest_shock': '#f97316',
  'Unripe': '#eab308',
  'unripe': '#eab308',
  'Bacterial Infection': '#3b82f6',
  'bacterial': '#3b82f6',
  'Viral Infection': '#8b5cf6',
  'viral': '#8b5cf6',
  'Unknown': '#6b7280',
  'unknown': '#6b7280',
};
