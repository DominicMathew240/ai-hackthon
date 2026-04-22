import { ScanRecord } from '../types';

export function generateXAISuggestion(scan: ScanRecord): { label: string; reason: string } {
  // Use heuristic thresholds as a stand-in for model inference
  // These are roughly based on common gas profiles we've been using

  const { mq2, mq3, mq135 } = scan;

  // Extremely high scores across the board often indicate fermentation rot (strong ethanol/VOC mix)
  if (mq3 > 600 && mq135 > 500) {
    return {
      label: 'fermentation_rot',
      reason: `Highly elevated MQ-3 (Alcohol, ${mq3.toFixed(0)}) and MQ-135 (Air Quality/Ammonia, ${mq135.toFixed(0)}) indicates late-stage anaerobic breakdown and fermentation.`,
    };
  }

  // High MQ-2 (Smoke/Combustible) alongside high VOCs suggests fungal breakdown which produces complex airborne particles
  if (mq2 > 450 && mq135 > 400) {
    return {
      label: 'fungal_blight',
      reason: `Elevated MQ-2 (Combustibles, ${mq2.toFixed(0)}) and MQ-135 (${mq135.toFixed(0)}) pattern is typical of fungal spore release and tissue necrosis.`,
    };
  }

  // Slightly elevated VOCs (MQ-135) without significant alcohol (MQ-3) indicates early bacterial infection / decay
  if (mq135 > 300 && mq3 < 300 && mq2 < 300) {
    return {
      label: 'bacterial',
      reason: `Isolated elevation in MQ-135 (VOCs, ${mq135.toFixed(0)}) without corresponding alcohol/smoke spikes suggests early bacterial colonization.`,
    };
  }

  // Low sensor readings across all sensors -> Healthy
  if (mq2 < 200 && mq3 < 200 && mq135 < 200) {
    return {
      label: 'healthy',
      reason: `All sensor readings (MQ2: ${mq2.toFixed(0)}, MQ3: ${mq3.toFixed(0)}, MQ135: ${mq135.toFixed(0)}) are well within the normal baseline ranges for healthy specimens.`,
    };
  }

  // Ambiguous patterns
  return {
    label: 'unknown',
    reason: `The sensor signature does not match the most common pathogenic profiles. Further manual inspection is required.`,
  };
}
