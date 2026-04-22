import React from 'react';
import { cn } from '../../lib/utils';
import { getVocStatus, VOC_STATUS_STYLES, VOC_SENSOR_LABELS, VocStatus } from '../../lib/vocStatus';

interface VocReadingsProps {
  mq2: number;
  mq3: number;
  mq135: number;
  /** compact=true → 3-column grid for scan list cards; false → full rows for detail views */
  compact?: boolean;
  /** Optional baseline readings captured in clean air — shown to contextualise raw values */
  baseline?: { mq2: number; mq3: number; mq135: number } | null;
}

const SENSORS = ['mq2', 'mq3', 'mq135'] as const;

/**
 * Per-sensor thresholds for baseline-corrected values.
 * Aligned with server/ml/sensor_config.py UI_* constants.
 * - MQ-2: Critical at 80 ppm (ethylene/surges)
 * - MQ-3: Critical at 150 ppm (fermentation/rot)
 * - MQ-135: Critical at 180 ppm (fungal/bacterial)
 */
const CORRECTED_THRESHOLDS = {
  mq2:   { elevated: 40, critical: 80 },
  mq3:   { elevated: 25, critical: 150 },
  mq135: { elevated: 60, critical: 180 },
} as const;

/**
 * Get status based on baseline-corrected value for a specific sensor.
 * Thresholds are for corrected values (raw - baseline) and vary by sensor type
 * to match the ML model's classification behavior.
 */
function getCorrectedStatus(sensor: typeof SENSORS[number], correctedValue: number): VocStatus {
  const t = CORRECTED_THRESHOLDS[sensor];
  if (correctedValue >= t.critical) return 'critical';
  if (correctedValue >= t.elevated) return 'elevated';
  return 'normal';
}

/**
 * Get the more severe (worst) status between two statuses.
 * Priority: critical > elevated > normal
 */
function getWorstStatus(a: VocStatus, b: VocStatus): VocStatus {
  const severity = { normal: 0, elevated: 1, critical: 2 };
  return severity[a] >= severity[b] ? a : b;
}

/**
 * Get combined status considering BOTH raw AND corrected values.
 * When baseline is available, returns the worst of (raw_status, corrected_status).
 * This ensures we don't mask high raw readings that might still indicate issues.
 */
function getCombinedStatus(
  sensor: typeof SENSORS[number],
  rawValue: number,
  correctedValue: number | null
): VocStatus {
  const rawStatus = getVocStatus(sensor, rawValue);
  if (correctedValue === null) {
    return rawStatus;
  }
  const correctedStatus = getCorrectedStatus(sensor, correctedValue);
  return getWorstStatus(rawStatus, correctedStatus);
}

export function VocReadings({ mq2, mq3, mq135, compact = false, baseline }: VocReadingsProps) {
  const values: Record<typeof SENSORS[number], number> = { mq2, mq3, mq135 };

  if (compact) {
    return (
      <div className="grid grid-cols-3 gap-1.5">
        {SENSORS.map((key) => {
          const value  = values[key];
          const bValue = baseline?.[key] ?? null;
          const corrected = bValue !== null ? Math.max(0, value - bValue) : null;
          // Use combined status considering both raw AND corrected values
          const status = getCombinedStatus(key, value, corrected);
          const styles = VOC_STATUS_STYLES[status];
          const meta   = VOC_SENSOR_LABELS[key];
          return (
            <div
              key={key}
              className="bg-zinc-950/40 rounded-lg p-1.5 text-center border border-zinc-800/40"
            >
              <div className={cn('text-sm font-mono font-bold tabular-nums leading-none', styles.text)}>
                {value.toFixed(0)}
              </div>
              <div className="text-[9px] font-mono text-zinc-500 uppercase mt-0.5">{meta.name}</div>
              <span
                className={cn(
                  'inline-block mt-0.5 rounded-full px-1.5 py-0 text-[8px] font-mono border',
                  styles.badge,
                )}
              >
                {status}
              </span>
            </div>
          );
        })}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      {SENSORS.map((key) => {
        const value  = values[key];
        const bValue = baseline?.[key] ?? null;
        const corrected = bValue !== null ? Math.max(0, value - bValue) : null;
        // Use combined status considering both raw AND corrected values
        const status = getCombinedStatus(key, value, corrected);
        const styles = VOC_STATUS_STYLES[status];
        const meta   = VOC_SENSOR_LABELS[key];
        return (
          <div key={key} className="flex flex-col gap-0.5">
            <div
              className="flex items-center justify-between bg-zinc-950/40 rounded-lg px-3 py-2 border border-zinc-800/40"
            >
              <div className="flex items-center gap-2">
                <span className={cn('w-1.5 h-1.5 rounded-full flex-shrink-0', styles.dot)} />
                <span className="text-xs font-mono text-zinc-300 font-semibold w-12">{meta.name}</span>
                <span className="text-[10px] font-mono text-zinc-500">{meta.role}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className={cn('text-sm font-mono font-bold tabular-nums', styles.text)}>
                  {value.toFixed(1)} ppm
                </span>
                <span className={cn('rounded-full px-2 py-0.5 text-[9px] font-mono border', styles.badge)}>
                  {status}
                </span>
              </div>
            </div>
            {bValue !== null && (
              <div className="flex items-center gap-3 px-3 py-1 bg-zinc-900/40 rounded-b-md border border-t-0 border-zinc-800/30 text-[10px] font-mono">
                <span className="text-zinc-600">baseline</span>
                <span className="text-zinc-400">{bValue.toFixed(1)} ppm</span>
                <span className="text-zinc-600 mx-0.5">→</span>
                <span className="text-zinc-600">corrected</span>
                <span className={cn(
                  'font-bold tabular-nums',
                  corrected !== null && getCorrectedStatus(key, corrected) === 'critical'
                    ? 'text-rose-400'
                    : corrected !== null && getCorrectedStatus(key, corrected) === 'elevated'
                      ? 'text-amber-400'
                      : 'text-emerald-400',
                )}>
                  {corrected !== null ? corrected.toFixed(1) : '—'} ppm
                </span>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
