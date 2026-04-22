import React, { useState, useEffect } from 'react';
import { motion } from 'motion/react';
import { Activity, CheckCircle2, AlertTriangle } from 'lucide-react';
import { TreeStructure, Basket } from '@phosphor-icons/react';
import { cn, formatKlDateTime, formatVerdictLabel, getDiagnosisTone, getEffectiveDiagnosis } from '../../lib/utils';
import { ScanRecord } from '../../types';

const LABEL_OPTIONS = ['healthy', 'fungal_blight', 'fermentation_rot', 'harvest_shock', 'unripe', 'bacterial', 'viral', 'unknown'] as const;

export function ScanDetail({ 
  scanId, 
  onClose, 
  backendOnline, 
  savedBaselines, 
  applySavedBaseline, 
  onSaved, 
  isExpertMode = false,
  onAskCsto,
}: { 
  scanId: number; 
  onClose: () => void; 
  backendOnline: boolean; 
  savedBaselines: any[]; 
  applySavedBaseline: (id: number) => void; 
  onSaved?: () => void; 
  isExpertMode?: boolean;
  onAskCsto?: (id: number) => void;
}) {
  const [scan, setScan] = useState<ScanRecord | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deepReasoning, setDeepReasoning] = useState<string | null>(null);
  const [reasoningLoading, setReasoningLoading] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [label, setLabel] = useState<string>('');
  const [severity, setSeverity] = useState<number>(0);
  const [notes, setNotes] = useState<string>('');
  const [baseline, setBaseline] = useState<{mq2: number, mq3: number, mq135: number} | null>(null);
  const [harvestStatus, setHarvestStatus] = useState<'in_soil' | 'harvested' | ''>('');
  const [isSaving, setIsSaving] = useState(false);
  const [selectedSavedBaseline, setSelectedSavedBaseline] = useState<number | null>(null);
  const [appliedBaselineName, setAppliedBaselineName] = useState<string | null>(null);
  const [isImageOpen, setIsImageOpen] = useState(false);

  const load = async () => {
    setIsLoading(true);
    setError(null);
    try {
      const res = await fetch(`/api/scans/${scanId}`);
      if (!res.ok) throw new Error('Scan not found');
      const data = await res.json();
      setScan(data);
    } catch (err: any) {
      console.error('Failed to load scan', err);
      setError('Failed to load scan');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => { 
    load(); 
    // eslint-disable-next-line react-hooks/exhaustive-deps 
  }, [scanId]);

  useEffect(() => {
    if (scan?.baseline && savedBaselines.length > 0) {
      const match = savedBaselines.find((sb: any) =>
        sb.baseline &&
        Math.abs(sb.baseline.mq2 - scan.baseline!.mq2) < 0.1 &&
        Math.abs(sb.baseline.mq3 - scan.baseline!.mq3) < 0.1 &&
        Math.abs(sb.baseline.mq135 - scan.baseline!.mq135) < 0.1
      );
      if (match) setAppliedBaselineName(match.name);
    }
  }, [scan?.baseline, savedBaselines]);

  const handleSaveLabel = async () => {
    if (!scan) return;
    setIsSaving(true);
    try {
      const body: any = { severity, notes };
      if (label) {
        body.label = label;
      }
      if (harvestStatus) {
        body.harvest_status = harvestStatus;
      }
      if (baseline) {
        body.baseline = baseline;
        body.baseline_last_captured = new Date().toISOString();
      }
      const res = await fetch(`/api/scans/${scan.id}/label`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error('Save failed');
      const updated = await res.json();
      setScan(updated);
      if (onSaved) onSaved();
      setIsEditing(false);
    } catch (err) {
      alert('Failed to save label');
    } finally {
      setIsSaving(false);
    }
  };

  const handleApplySavedBaseline = async () => {
    if (!selectedSavedBaseline) { alert('Pick a saved baseline'); return; }
    const b = savedBaselines.find((x: any) => x.id === selectedSavedBaseline);
    if (!b) { alert('Baseline not found'); return; }

    // Update local device state (for future scans)
    applySavedBaseline(selectedSavedBaseline);

    // Persist baseline to this scan record
    try {
      const payload = {
        baseline: b.baseline,
        baseline_last_captured: b.baseline_last_captured ?? new Date().toISOString(),
      };
      const res = await fetch(`/api/scans/${scan.id}/label`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const text = await res.text().catch(() => `HTTP ${res.status}`);
        console.error('[ScanDetail] Baseline PATCH failed:', res.status, text);
        throw new Error(`${res.status}: ${text}`);
      }
      const updated = await res.json();
      setScan(updated);
      setBaseline(b.baseline);
      setAppliedBaselineName(b.name || null);
      if (onSaved) onSaved();
      alert('Applied baseline to local device state and updated scan');
    } catch (err: any) {
      console.error('[ScanDetail] Baseline PATCH error:', err);
      alert('Failed to update scan baseline. Make sure the backend server is running (npm run server). Error: ' + (err?.message || 'Unknown'));
    }
  };

  if (isLoading) {
    return (
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60">
        <div className="bg-zinc-900 p-6 rounded-2xl border border-zinc-800 text-zinc-400">Loading scan…</div>
      </div>
    );
  }

  if (error || !scan) {
    return (
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60">
        <div className="bg-zinc-900 p-6 rounded-2xl border border-zinc-800 text-zinc-400">
          <div className="mb-4">Failed to load scan.</div>
          <div className="flex gap-2">
            <button onClick={onClose} className="px-3 py-2 bg-zinc-800 rounded">Close</button>
          </div>
        </div>
      </div>
    );
  }

  const imgSrc = (scan as any).image_url ?? ((scan as any).image_file ? `/media/${(scan as any).image_file}` : null);
  const b = (scan as any).baseline ?? null;
  const bmq2 = b ? (b.mq2 ?? 0) : null;
  const bmq3 = b ? (b.mq3 ?? 0) : null;
  const bmq135 = b ? (b.mq135 ?? 0) : null;
  // scan.mq2/mq3/mq135 are the raw readings as stored in DB.
  // The corrected value (what the ML model uses) = raw - baseline.
  const mq2Corrected = bmq2 !== null ? Math.max(0, scan.mq2 - bmq2) : scan.mq2;
  const mq3Corrected = bmq3 !== null ? Math.max(0, scan.mq3 - bmq3) : scan.mq3;
  const mq135Corrected = bmq135 !== null ? Math.max(0, scan.mq135 - bmq135) : scan.mq135;

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center p-4 bg-black/60 overflow-auto">
      <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 20 }} className="w-full max-w-4xl bg-zinc-900 rounded-2xl p-6 border border-zinc-800">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-3">
            <button onClick={onClose} className="text-zinc-400 hover:text-zinc-200 px-2 py-1 rounded-md border border-zinc-800">← Back</button>
            <h3 className="font-bold text-zinc-100">Scan #{scan.id}</h3>
            <div className="text-xs font-mono text-zinc-500 ml-3">{formatKlDateTime(scan.timestamp)}</div>
          </div>
          <div className="flex items-center gap-2">
            {onAskCsto && (
              <button
                data-testid="ask-csto-button"
                onClick={() => { console.log('[ScanDetail] Ask CSTO clicked for scan', scanId); onAskCsto(scanId); }}
                className="text-xs font-mono px-3 py-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20 transition-colors"
              >
                Ask CSTO
              </button>
            )}
            <a href={imgSrc ?? '#'} target="_blank" rel="noreferrer" className="text-xs font-mono text-zinc-400 hover:text-zinc-200">Open Image</a>
            <button onClick={() => { setIsEditing(p => !p); setLabel(scan.label ?? ''); setSeverity(scan.severity ?? 0); setNotes(scan.notes ?? ''); setHarvestStatus(scan.harvest_status ?? ''); }} className="text-xs font-mono px-3 py-1 rounded-md border border-zinc-800 bg-zinc-900/30">Edit Label</button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-6">
            <div className="bg-black rounded-lg border border-zinc-800 overflow-hidden aspect-4/3">
              {imgSrc ? (
                <img src={imgSrc} alt={`Scan ${scan.id}`} className="w-full h-full object-cover cursor-pointer" onClick={() => setIsImageOpen(true)} />
              ) : (
                <div className="w-full h-full flex items-center justify-center text-zinc-500 font-mono">No image available</div>
              )}
            </div>
            {isImageOpen && imgSrc && (
              <div className="fixed inset-0 z-60 bg-black/90 flex items-center justify-center p-4" onClick={() => setIsImageOpen(false)}>
                <div className="relative max-w-[calc(100vw-2rem)] max-h-[calc(100vh-2rem)]" onClick={(e) => e.stopPropagation()}>
                  <button onClick={() => setIsImageOpen(false)} className="absolute -right-2 -top-2 z-10 text-zinc-200 bg-zinc-800/80 hover:bg-zinc-700 rounded-full w-8 h-8 flex items-center justify-center text-sm border border-zinc-700">×</button>
                  <img src={imgSrc} alt={`Scan ${scan.id}`} className="max-w-full max-h-[calc(100vh-4rem)] object-contain rounded-lg" />
                </div>
              </div>
            )}

            {/* Deep Reasoning Panel */}
            {imgSrc && (
              <div className="mt-4 p-4 bg-zinc-950/40 border border-zinc-800/80 rounded-xl font-mono text-xs">
                <div className="flex items-start gap-2 mb-2">
                  <Activity className="w-4 h-4 text-emerald-400 mt-0.5 flex-shrink-0" />
                  <div className="text-[10px] font-bold text-emerald-400 uppercase tracking-widest leading-relaxed">
                    Vision + Sensor Deep Reasoning
                  </div>
                </div>
                {reasoningLoading ? (
                  <div className="text-zinc-500 ml-6 italic animate-pulse">
                    Requesting CSTO AI Analysis...
                  </div>
                ) : deepReasoning ? (
                  <div className="text-zinc-400 leading-relaxed ml-6 whitespace-pre-wrap">
                    {deepReasoning.split('\n').map((line, i) => (
                      <p key={i} className={line.startsWith('**') ? "text-zinc-300 font-bold block mb-1 mt-2" : "mb-1"}>
                        {line.replace(/\*\*/g, '')}
                      </p>
                    ))}
                  </div>
                ) : (
                  <div className="text-zinc-500 leading-relaxed ml-6 italic">
                    <p className="mb-3">
                      Deep reasoning and visual AI analysis are specifically deferred for this record to conserve agricultural compute resources. Standard olfactory classification remains complete.
                    </p>
                    <button 
                      onClick={async () => {
                        setReasoningLoading(true);
                        try {
                          const res = await fetch(`/api/scans/${scan.id}/deep-reasoning`, { method: 'POST' });
                          if (res.ok) {
                            const data = await res.json();
                            setDeepReasoning(data.reasoning);
                          } else {
                            setDeepReasoning("Analysis failed. CSTO might be experiencing high load.");
                          }
                        } catch (err) {
                          setDeepReasoning("Analysis failed. Connection error.");
                        } finally {
                          setReasoningLoading(false);
                        }
                      }} 
                      className="text-emerald-400 hover:text-emerald-300 not-italic font-bold underline decoration-emerald-500/30 underline-offset-4 transition-colors"
                    >
                      Trigger Deep CSTO Analysis
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="lg:col-span-6 space-y-4">
            <div className="bg-zinc-950/40 rounded-xl p-4 border border-zinc-800/80 text-xs font-mono text-zinc-400 space-y-1">
              <div className="text-[10px] uppercase tracking-widest text-zinc-500 mb-1">Scan metadata</div>
              {scan.project_name ? <div><span className="text-zinc-500">Project:</span> {scan.project_name}</div> : null}
              {scan.location_name ? <div><span className="text-zinc-500">Location:</span> {scan.location_name}</div> : null}
              {scan.crop_label ? <div><span className="text-zinc-500">Crop:</span> {scan.crop_label}</div> : null}
              {scan.reading_context ? (
                <div><span className="text-zinc-500">Context:</span> {String(scan.reading_context).replace(/_/g, ' ')}</div>
              ) : null}
              {scan.harvest_status ? (
                <div className="flex items-center gap-1.5">
                  <span className="text-zinc-500">Harvest Status:</span>
                  <span className={cn(
                    "inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-mono",
                    scan.harvest_status === 'in_soil'
                      ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                      : "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                  )}>
                    {scan.harvest_status === 'in_soil' ? (
                      <><TreeStructure size={10} /> In Soil</>
                    ) : (
                      <><Basket size={10} /> Harvested</>
                    )}
                  </span>
                </div>
              ) : null}
              <div>
                <span className="text-zinc-500">Env:</span>{' '}
                {scan.temperature != null ? `${scan.temperature.toFixed(1)} °C` : '—'}
                {' · '}
                {scan.humidity != null ? `${scan.humidity.toFixed(0)}% RH` : '—'}
                {' · '}
                {scan.pressure != null ? `${scan.pressure.toFixed(1)} hPa` : '—'}
              </div>
            </div>

            {isExpertMode ? (
              <div className="bg-zinc-950/40 rounded-xl p-4 border border-zinc-800/80">
                <div className="flex items-center gap-2 mb-3 pb-2 border-b border-zinc-800/80">
                  <Activity className="w-4 h-4 text-purple-500" />
                  <div className="text-[10px] font-mono font-bold text-purple-400 uppercase tracking-widest">Pathology & Biochem Report</div>
                </div>
                <div className="text-sm font-mono font-bold text-zinc-100 mb-3">{getEffectiveDiagnosis(scan)}</div>
                <div className="grid grid-cols-3 gap-2 mb-4">
                  <div className="bg-zinc-900/50 p-2 rounded-lg text-center border border-zinc-800/50">
                    <div className="text-xl font-mono font-bold">{scan.mq2.toFixed(0)}</div>
                    <div className="text-[9px] font-mono text-zinc-500 uppercase leading-tight">
                      MQ2
                      {bmq2 !== null && (
                        <div className="text-zinc-500 normal-case">
                          raw {scan.mq2.toFixed(0)} · corr {mq2Corrected.toFixed(0)} · b {bmq2.toFixed(0)}
                        </div>
                      )}
                    </div>
                  </div>
                  <div className="bg-zinc-900/50 p-2 rounded-lg text-center border border-zinc-800/50">
                    <div className="text-xl font-mono font-bold">{scan.mq3.toFixed(0)}</div>
                    <div className="text-[9px] font-mono text-zinc-500 uppercase leading-tight">
                      MQ3
                      {bmq3 !== null && (
                        <div className="text-zinc-500 normal-case">
                          raw {scan.mq3.toFixed(0)} · corr {mq3Corrected.toFixed(0)} · b {bmq3.toFixed(0)}
                        </div>
                      )}
                    </div>
                  </div>
                  <div className="bg-zinc-900/50 p-2 rounded-lg text-center border border-zinc-800/50">
                    <div className="text-xl font-mono font-bold">{scan.mq135.toFixed(0)}</div>
                    <div className="text-[9px] font-mono text-zinc-500 uppercase leading-tight">
                      MQ135
                      {bmq135 !== null && (
                        <div className="text-zinc-500 normal-case">
                          raw {scan.mq135.toFixed(0)} · corr {mq135Corrected.toFixed(0)} · b {bmq135.toFixed(0)}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
                {getDiagnosisTone(getEffectiveDiagnosis(scan)) === 'alert' && (
                  <div className="text-[11px] font-mono text-zinc-400 leading-relaxed bg-zinc-900/30 p-3 rounded-lg border border-zinc-800/50">
                    <span className="text-emerald-400 font-bold block mb-1">Volatile Signature:</span>
                    {getEffectiveDiagnosis(scan).toLowerCase().includes('rot') 
                      ? "High Ethanol vapor concentration detected, confirming severe anaerobic respiration and cellular breakdown by fermentative pathogens."
                      : "Elevated Complex VOCs and localized particulate generation indicates microbial/fungal manipulation."}
                  </div>
                )}
              </div>
            ) : (
              <div className="bg-zinc-950/40 rounded-xl p-6 flex flex-col items-center justify-center text-center border border-zinc-800/80">
                <div className="w-12 h-12 rounded-full mb-3 flex items-center justify-center bg-zinc-900 border border-zinc-800">
                   {getDiagnosisTone(getEffectiveDiagnosis(scan)) === 'healthy' ? <CheckCircle2 className="w-6 h-6 text-emerald-500" /> : <AlertTriangle className={cn("w-6 h-6", getDiagnosisTone(getEffectiveDiagnosis(scan)) === 'warning' ? 'text-orange-500' : 'text-rose-500')} />}
                </div>
                <div className="text-lg font-bold text-zinc-100 mb-2">{getEffectiveDiagnosis(scan)}</div>
                <div className="text-sm text-zinc-400 max-w-sm">
                  {getDiagnosisTone(getEffectiveDiagnosis(scan)) === 'healthy'
                    ? "The specimen is healthy. No action required."
                    : getDiagnosisTone(getEffectiveDiagnosis(scan)) === 'warning'
                      ? "The specimen appears immature or mechanically stressed. Re-check maturity and handling before treatment decisions."
                      : "Anomalous compounds detected. Inspect sample immediately and consider treatment."}
                </div>
              </div>
            )}

            {isExpertMode && (
              <div className="bg-zinc-950/40 p-4 rounded-xl border border-zinc-800/80">
                <div className="text-xs font-mono text-zinc-500 mb-2">Simulation Baseline Metadata</div>
                {b ? (
                  <div className="text-sm font-mono text-zinc-200">
                    {appliedBaselineName ? (
                      <div className="font-bold text-emerald-400 mb-1">Baseline: {appliedBaselineName}</div>
                    ) : null}
                    MQ2 {bmq2!.toFixed(0)} · MQ3 {bmq3!.toFixed(0)} · MQ135 {bmq135!.toFixed(0)}
                    <div className="text-[10px] text-zinc-500">Captured: {scan.baseline_last_captured ? formatKlDateTime(scan.baseline_last_captured) : '—'}</div>
                  </div>
                ) : (
                  <div className="text-xs font-mono text-zinc-500">No baseline recorded for this scan.</div>
                )}

                <div className="mt-3 flex gap-2">
                  <select value={selectedSavedBaseline ?? ''} onChange={(e) => setSelectedSavedBaseline(e.target.value ? Number(e.target.value) : null)} className="bg-zinc-900/40 border border-zinc-800 rounded-md px-2 py-1 text-xs font-mono">
                    <option value="">Select saved baseline</option>
                    {savedBaselines.map((sb: any) => <option key={sb.id} value={sb.id}>{sb.name}</option>)}
                  </select>
                  <button onClick={handleApplySavedBaseline} className="px-3 py-1 text-xs font-mono rounded-md border border-emerald-500 text-emerald-400">Apply</button>
                </div>
              </div>
            )}

            <div className="bg-zinc-950/40 p-4 rounded-xl">
              <div className="flex items-center justify-between mb-2">
                <div className="text-xs font-mono text-zinc-500">Ground Truth Label</div>
                {!isEditing && <div className="text-xs font-mono text-zinc-400">{scan.label ?? 'Unlabeled'}</div>}
              </div>
              {isEditing ? (
                <div className="space-y-2">
                  {scan.harvest_status && (
                    <div className="mb-1 flex items-center gap-2">
                      <span className={cn(
                        "text-[10px] font-mono uppercase px-2 py-1 rounded-full border inline-flex items-center gap-1.5",
                        scan.harvest_status === 'in_soil'
                          ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20"
                          : "bg-amber-500/10 text-amber-400 border-amber-500/20"
                      )}>
                        {scan.harvest_status === 'in_soil' ? (
                          <><TreeStructure size={12} /> In Soil — Root Zone</>
                        ) : (
                          <><Basket size={12} /> Harvested — Post-Harvest</>
                        )}
                      </span>
                      <span className="text-[10px] font-mono text-zinc-500">
                        Context determines MQ-2 interpretation
                      </span>
                    </div>
                  )}
                  <div className="grid grid-cols-2 gap-2">
                    {LABEL_OPTIONS.map(opt => (
                      <button key={opt} onClick={() => setLabel(opt)} className={cn("px-3 py-2 rounded-lg text-xs font-mono uppercase tracking-wide border transition-colors", label === opt ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-400" : "bg-zinc-950/50 border-zinc-800 text-zinc-400 hover:border-zinc-600")} >{formatVerdictLabel(opt)}</button>
                    ))}
                  </div>
                  <div className="text-[10px] font-mono text-zinc-500">Severity</div>
                  <div className="flex gap-2">
                    {[0,1,2,3,4,5].map(s => <button key={s} onClick={() => setSeverity(s)} className={cn("flex-1 py-2 rounded-md text-xs font-mono border", severity === s ? "bg-amber-500/20 border-amber-500/40 text-amber-400" : "bg-zinc-950/50 border-zinc-800 text-zinc-400")} >{s}</button>)}
                  </div>
                  
                  <div className="text-[10px] font-mono text-zinc-500 pt-2 border-t border-zinc-800">Harvest Status (for Palm Oil FFB)</div>
                  <div className="flex gap-2">
                    <button
                      onClick={() => setHarvestStatus('in_soil')}
                      className={cn(
                        "flex-1 py-2 rounded-lg text-xs font-mono border transition-colors flex items-center justify-center gap-2",
                        harvestStatus === 'in_soil'
                          ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-400"
                          : "bg-zinc-950/50 border-zinc-800 text-zinc-400 hover:border-zinc-600"
                      )}
                    >
                      <TreeStructure size={14} />
                      In Soil
                    </button>
                    <button
                      onClick={() => setHarvestStatus('harvested')}
                      className={cn(
                        "flex-1 py-2 rounded-lg text-xs font-mono border transition-colors flex items-center justify-center gap-2",
                        harvestStatus === 'harvested'
                          ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-400"
                          : "bg-zinc-950/50 border-zinc-800 text-zinc-400 hover:border-zinc-600"
                      )}
                    >
                      <Basket size={14} />
                      Harvested
                    </button>
                  </div>
                  <p className="text-[10px] font-mono text-zinc-600">
                    Affects MQ-2 interpretation: waterlogging vs. bruising
                  </p>
                  
                  <div className="text-[10px] font-mono text-zinc-500 pt-2 border-t border-zinc-800">Baseline Values (optional)</div>
                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      <label className="text-[10px] text-zinc-500 block mb-1">MQ2</label>
                      <input 
                        type="number" 
                        value={baseline?.mq2 ?? 0} 
                        onChange={(e) => setBaseline(prev => ({...prev!, mq2: Number(e.target.value)}))}
                        className="w-full bg-zinc-900/40 border border-zinc-800 rounded-md px-2 py-1 text-xs font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[10px] text-zinc-500 block mb-1">MQ3</label>
                      <input 
                        type="number" 
                        value={baseline?.mq3 ?? 0} 
                        onChange={(e) => setBaseline(prev => ({...prev!, mq3: Number(e.target.value)}))}
                        className="w-full bg-zinc-900/40 border border-zinc-800 rounded-md px-2 py-1 text-xs font-mono"
                      />
                    </div>
                    <div>
                      <label className="text-[10px] text-zinc-500 block mb-1">MQ135</label>
                      <input 
                        type="number" 
                        value={baseline?.mq135 ?? 0} 
                        onChange={(e) => setBaseline(prev => ({...prev!, mq135: Number(e.target.value)}))}
                        className="w-full bg-zinc-900/40 border border-zinc-800 rounded-md px-2 py-1 text-xs font-mono"
                      />
                    </div>
                  </div>
                  
                  <textarea value={notes} onChange={(e) => setNotes(e.target.value)} rows={3} className="w-full bg-zinc-900/40 border border-zinc-800 rounded-md p-2 text-xs font-mono" />
                  <div className="flex gap-2">
                    <button onClick={handleSaveLabel} disabled={isSaving} className="px-3 py-2 bg-emerald-500 text-zinc-900 rounded-md text-xs font-mono">{isSaving ? 'Saving…' : 'Save'}</button>
                    <button onClick={() => setIsEditing(false)} className="px-3 py-2 bg-zinc-800 rounded-md text-xs font-mono">Cancel</button>
                  </div>
                </div>
              ) : (
                <div className="space-y-2 text-sm font-mono text-zinc-200">
                  <div>Label: {scan.label ?? 'Unlabeled'}</div>
                  <div>Severity: {scan.severity ?? '-'}</div>
                  {scan.harvest_status && (
                    <div className="flex items-center gap-2">
                      <span>Harvest Status:</span>
                      <span className={cn(
                        "inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-xs font-mono",
                        scan.harvest_status === 'in_soil'
                          ? "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                          : "bg-amber-500/10 text-amber-400 border border-amber-500/20"
                      )}>
                        {scan.harvest_status === 'in_soil' ? (
                          <><TreeStructure size={10} /> In Soil</>
                        ) : (
                          <><Basket size={10} /> Harvested</>
                        )}
                      </span>
                    </div>
                  )}
                  <div className="text-xs text-zinc-500">Notes: {scan.notes ?? '—'}</div>
                </div>
              )}
            </div>
          </div>
        </div>
      </motion.div>
    </div>
  );
}
