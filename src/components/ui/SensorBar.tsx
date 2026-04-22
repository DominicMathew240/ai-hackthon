import React from 'react';
import { motion } from 'motion/react';
import { cn } from '../../lib/utils';

export function SensorBar({ label, value, max, colorClass }: { label: string; value: number; max: number; colorClass: string }) {
  const percentage = Math.min(100, Math.max(0, (value / max) * 100));
  
  let statusLabel = 'Normal';
  let statusColor = 'text-emerald-400';
  if (value >= 300) {
    statusLabel = 'Critical';
    statusColor = 'text-rose-400';
  } else if (value >= 150) {
    statusLabel = 'Elevated';
    statusColor = 'text-amber-400';
  }

  return (
    <div className="flex flex-col gap-1">
      <div className="flex justify-between items-end">
        <span className="font-mono text-xs text-zinc-400 uppercase tracking-wider">{label}</span>
        <span className={cn("font-mono text-xs font-bold", statusColor)}>
          {statusLabel} <span className="text-zinc-500 font-normal">({percentage.toFixed(0)}%)</span>
        </span>
      </div>
      <div className="h-2 w-full bg-zinc-900 rounded-full overflow-hidden border border-zinc-800">
        <motion.div 
          className={cn("h-full rounded-full", colorClass)}
          initial={{ width: 0 }}
          animate={{ width: `${percentage}%` }}
          transition={{ type: "spring", stiffness: 50, damping: 15 }}
        />
      </div>
    </div>
  );
}
