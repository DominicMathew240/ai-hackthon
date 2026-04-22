import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

const KL_DATE_TIME_FORMATTER = new Intl.DateTimeFormat('en-MY', {
  timeZone: 'Asia/Kuala_Lumpur',
  hour12: false,
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
});

export function formatKlDateTime(ts: string) {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return KL_DATE_TIME_FORMATTER.format(d);
}

const VERDICT_LABELS: Record<string, string> = {
  healthy: 'Healthy',
  fungal_blight: 'Confirmed Blight',
  fermentation_rot: 'High Ethanol - Fermentation/Rot',
  harvest_shock: 'Harvest Shock / Bruising',
  unripe: 'Unripe',
  bacterial: 'Bacterial Infection',
  viral: 'Viral Infection',
  unknown: 'Unknown',
};

export type DiagnosisTone = 'neutral' | 'healthy' | 'warning' | 'alert';

function normalizeDiagnosisValue(value?: string | null) {
  return value?.trim().toLowerCase() ?? '';
}

export function getDiagnosisTone(value?: string | null): DiagnosisTone {
  const normalized = normalizeDiagnosisValue(value);
  if (!normalized || normalized === 'waiting for scan...' || normalized === 'scanning...') {
    return 'neutral';
  }
  if (normalized.includes('healthy') || normalized.includes('normal')) {
    return 'healthy';
  }
  if (normalized.includes('unripe') || normalized.includes('bruising') || normalized.includes('harvest shock')) {
    return 'warning';
  }
  if (normalized.includes('blight') || normalized.includes('rot') || normalized.includes('high ethanol')) {
    return 'alert';
  }
  return 'neutral';
}

export function isDiagnosisOperationalAlert(value?: string | null) {
  const normalized = normalizeDiagnosisValue(value);
  const tone = getDiagnosisTone(normalized);
  return tone === 'alert' || normalized.includes('bruising') || normalized.includes('harvest shock');
}

function humanizeRawLabel(value: string) {
  return value
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

export function formatVerdictLabel(value?: string | null) {
  if (!value) return 'Unknown';
  const normalized = value.trim();
  if (!normalized) return 'Unknown';

  const verdict = VERDICT_LABELS[normalized.toLowerCase()];
  if (verdict) return verdict;

  if (normalized.includes('_') || normalized.includes('-') || normalized === normalized.toLowerCase()) {
    return humanizeRawLabel(normalized);
  }

  return normalized;
}

export function getEffectiveDiagnosis(scan: {
  label?: string | null;
  label_display?: string | null;
  diagnosis?: string | null;
  diagnosis_display?: string | null;
}) {
  return scan.label_display || scan.diagnosis_display || formatVerdictLabel(scan.label || scan.diagnosis);
}
