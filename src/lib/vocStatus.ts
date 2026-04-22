/**
 * VOC sensor status thresholds and display helpers.
 *
 * Thresholds mirror server/ml/sensor_config.py UI_* constants — keep in sync.
 * normal   → green  (within healthy baseline)
 * elevated → amber  (early warning, possible early-stage infection)
 * critical → red    (threshold crossed, classification triggered)
 */

export type VocStatus = 'normal' | 'elevated' | 'critical';

const THRESHOLDS = {
  mq2:   { elevated:  40, critical:  80 },
  mq3:   { elevated:  25, critical: 150 },
  mq135: { elevated:  60, critical: 180 },
} as const;

export function getVocStatus(sensor: 'mq2' | 'mq3' | 'mq135', value: number): VocStatus {
  const t = THRESHOLDS[sensor];
  if (value >= t.critical) return 'critical';
  if (value >= t.elevated) return 'elevated';
  return 'normal';
}

export const VOC_STATUS_STYLES: Record<VocStatus, { text: string; badge: string; dot: string }> = {
  normal:   { text: 'text-emerald-400', badge: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30', dot: 'bg-emerald-400' },
  elevated: { text: 'text-amber-400',   badge: 'bg-amber-500/15   text-amber-400   border-amber-500/30',   dot: 'bg-amber-400'   },
  critical: { text: 'text-rose-400',    badge: 'bg-rose-500/15    text-rose-400    border-rose-500/30',    dot: 'bg-rose-400'    },
};

export const VOC_SENSOR_LABELS: Record<'mq2' | 'mq3' | 'mq135', { name: string; role: string }> = {
  mq2:   { name: 'MQ-2',   role: 'Ethylene / Gas' },
  mq3:   { name: 'MQ-3',   role: 'Alcohol / Ethanol' },
  mq135: { name: 'MQ-135', role: 'VOCs / Air Quality' },
};
