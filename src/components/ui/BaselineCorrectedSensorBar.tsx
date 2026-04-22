/**
 * BaselineCorrectedSensorBar — V3.md Fractional Response Display
 * 
 * Implements Layer 1 of V3.md: Fractional response transformation
 * Formula: response = (Rs - Rs_baseline) / Rs_baseline
 * 
 * This normalizes sensor readings against a clean-air baseline,
 * making readings meaningful even as absolute resistance drifts.
 */

import React from 'react';
import { motion } from 'motion/react';
import { cn } from '../../lib/utils';
import { CheckCircle2, AlertTriangle } from 'lucide-react';

export type SensorType = 'mq2' | 'mq3' | 'mq135';

interface BaselineCorrectedSensorBarProps {
  sensor: SensorType;
  label: string;
  value: number;
  baseline: number | null;
  max?: number;
  colorClass?: string;
}

// V3.md fractional response thresholds
// Normal: < 0.5 (50% above baseline)
// Elevated: 0.5 - 1.0 (50-100% above baseline)  
// Critical: > 1.0 (100%+ above baseline)
const FRACTIONAL_THRESHOLDS = {
  normal: 0.5,
  elevated: 1.0,
} as const;

type FractionalStatus = 'normal' | 'elevated' | 'critical';

function getFractionalStatus(fractionalResponse: number): FractionalStatus {
  if (fractionalResponse >= FRACTIONAL_THRESHOLDS.elevated) return 'critical';
  if (fractionalResponse >= FRACTIONAL_THRESHOLDS.normal) return 'elevated';
  return 'normal';
}

const STATUS_STYLES: Record<FractionalStatus, { 
  text: string; 
  badge: string; 
  bar: string;
  label: string;
}> = {
  normal: { 
    text: 'text-emerald-400', 
    badge: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
    bar: 'bg-emerald-500',
    label: 'Normal',
  },
  elevated: { 
    text: 'text-amber-400', 
    badge: 'bg-amber-500/15 text-amber-400 border-amber-500/30',
    bar: 'bg-amber-500',
    label: 'Elevated',
  },
  critical: { 
    text: 'text-rose-400', 
    badge: 'bg-rose-500/15 text-rose-400 border-rose-500/30',
    bar: 'bg-rose-500',
    label: 'Critical',
  },
};

const SENSOR_META: Record<SensorType, { name: string; unit: string; description: string }> = {
  mq2: { 
    name: 'MQ-2', 
    unit: 'ppm',
    description: 'Combustible Gas / Ethylene',
  },
  mq3: { 
    name: 'MQ-3', 
    unit: 'ppm',
    description: 'Alcohol / Ethanol',
  },
  mq135: { 
    name: 'MQ-135', 
    unit: 'ppm',
    description: 'VOCs / Air Quality',
  },
};

export function BaselineCorrectedSensorBar({
  sensor,
  label,
  value,
  baseline,
  max = 500,
  colorClass = 'bg-blue-500',
}: BaselineCorrectedSensorBarProps) {
  const meta = SENSOR_META[sensor];
  
  // Calculate fractional response per V3.md
  // response = (Rs - Rs_baseline) / Rs_baseline
  const hasBaseline = baseline !== null && baseline > 0;
  const fractionalResponse = hasBaseline 
    ? (value - baseline) / baseline 
    : null;
  
  // Determine status based on fractional response (if baseline available)
  // or raw value (fallback)
  let status: FractionalStatus;
  if (fractionalResponse !== null) {
    status = getFractionalStatus(fractionalResponse);
  } else {
    // Fallback to raw value thresholds
    const rawPercentage = (value / max) * 100;
    if (rawPercentage >= 80) status = 'critical';
    else if (rawPercentage >= 50) status = 'elevated';
    else status = 'normal';
  }
  
  const styles = STATUS_STYLES[status];
  
  // Display percentage for bar (capped at 100%)
  const displayPercentage = hasBaseline && fractionalResponse !== null
    ? Math.min(100, Math.max(0, fractionalResponse * 100))
    : Math.min(100, Math.max(0, (value / max) * 100));

  return (
    <div className="flex flex-col gap-2 p-3 bg-zinc-950/40 rounded-xl border border-zinc-800/60">
      {/* Header: Label + Baseline Status */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs text-zinc-300 font-semibold">{label}</span>
          <span className="text-[10px] font-mono text-zinc-500">({meta.description})</span>
        </div>
        {hasBaseline ? (
          <div className="flex items-center gap-1 text-[10px] font-mono text-emerald-400">
            <CheckCircle2 className="w-3 h-3" />
            <span>baseline ✓</span>
          </div>
        ) : (
          <div className="flex items-center gap-1 text-[10px] font-mono text-amber-400">
            <AlertTriangle className="w-3 h-3" />
            <span>no baseline</span>
          </div>
        )}
      </div>

      {/* Values Row */}
      <div className="grid grid-cols-3 gap-2 text-center">
        {/* Raw Value */}
        <div className="bg-zinc-900/50 rounded-lg p-2">
          <div className="text-[10px] font-mono text-zinc-500 uppercase">Raw</div>
          <div className="text-sm font-mono font-bold text-zinc-200 tabular-nums">
            {value.toFixed(0)} <span className="text-[10px] text-zinc-500">{meta.unit}</span>
          </div>
        </div>
        
        {/* Baseline Value */}
        <div className={cn(
          "rounded-lg p-2",
          hasBaseline ? "bg-emerald-500/10" : "bg-zinc-900/50"
        )}>
          <div className="text-[10px] font-mono text-zinc-500 uppercase">Baseline</div>
          <div className={cn(
            "text-sm font-mono font-bold tabular-nums",
            hasBaseline ? "text-emerald-400" : "text-zinc-600"
          )}>
            {hasBaseline ? (
              <>{baseline.toFixed(0)} <span className="text-[10px] text-zinc-500">{meta.unit}</span></>
            ) : (
              <span>—</span>
            )}
          </div>
        </div>
        
        {/* Fractional Response */}
        <div className={cn(
          "rounded-lg p-2",
          hasBaseline ? "bg-zinc-900/50" : "bg-zinc-900/30 opacity-50"
        )}>
          <div className="text-[10px] font-mono text-zinc-500 uppercase">Fractional</div>
          <div className={cn("text-sm font-mono font-bold tabular-nums", hasBaseline ? styles.text : "text-zinc-600")}>
            {hasBaseline && fractionalResponse !== null ? (
              <>{(fractionalResponse * 100).toFixed(0)}%</>
            ) : (
              <span>—</span>
            )}
          </div>
        </div>
      </div>

      {/* Status Bar */}
      <div className="flex items-center gap-3">
        <div className="flex-1 h-2.5 bg-zinc-900 rounded-full overflow-hidden border border-zinc-800">
          <motion.div 
            className={cn("h-full rounded-full", hasBaseline ? styles.bar : colorClass)}
            initial={{ width: 0 }}
            animate={{ width: `${Math.min(100, displayPercentage)}%` }}
            transition={{ type: "spring", stiffness: 50, damping: 15 }}
          />
        </div>
        <span className={cn("font-mono text-xs font-bold min-w-[80px] text-right", styles.text)}>
          {hasBaseline ? (
            <>{styles.label} <span className="text-zinc-500 font-normal">({displayPercentage.toFixed(0)}%)</span></>
          ) : (
            <>{styles.label} <span className="text-zinc-500 font-normal">(raw)</span></>
          )}
        </span>
      </div>

      {/* Formula hint (expert mode) */}
      {hasBaseline && (
        <div className="text-[9px] font-mono text-zinc-600 text-center">
          V3.md: ({value.toFixed(0)} − {baseline.toFixed(0)}) ÷ {baseline.toFixed(0)} = {fractionalResponse?.toFixed(2)}×
        </div>
      )}
    </div>
  );
}

/**
 * Compact version for smaller displays
 */
export function BaselineCorrectedSensorBarCompact({
  sensor,
  value,
  baseline,
}: {
  sensor: SensorType;
  value: number;
  baseline: number | null;
}) {
  const meta = SENSOR_META[sensor];
  const hasBaseline = baseline !== null && baseline > 0;
  const fractionalResponse = hasBaseline 
    ? (value - baseline) / baseline 
    : null;
  
  let status: FractionalStatus;
  if (fractionalResponse !== null) {
    status = getFractionalStatus(fractionalResponse);
  } else {
    const rawPercentage = (value / 500) * 100;
    if (rawPercentage >= 80) status = 'critical';
    else if (rawPercentage >= 50) status = 'elevated';
    else status = 'normal';
  }
  
  const styles = STATUS_STYLES[status];

  return (
    <div className="bg-zinc-950/40 rounded-lg p-2 text-center border border-zinc-800/40">
      <div className="text-[9px] font-mono text-zinc-500 uppercase mb-1">
        {meta.name} {hasBaseline && <span className="text-emerald-500">✓</span>}
      </div>
      <div className="text-lg font-mono font-bold tabular-nums leading-none">
        {hasBaseline && fractionalResponse !== null ? (
          <span className={styles.text}>{(fractionalResponse * 100).toFixed(0)}%</span>
        ) : (
          <span className={styles.text}>{value.toFixed(0)}</span>
        )}
      </div>
      <div className="mt-1">
        <span className={cn(
          'inline-block rounded-full px-1.5 py-0 text-[8px] font-mono border',
          styles.badge,
        )}>
          {STATUS_STYLES[status].label}
        </span>
      </div>
    </div>
  );
}
