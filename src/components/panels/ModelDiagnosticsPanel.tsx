/**
 * ModelDiagnosticsPanel — V3.md ML Pipeline Enhancement Dashboard
 * 
 * Features:
 * - Model diagnostics overview (dataset, reviews, environmental distribution)
 * - Semi-supervised learning controls and stats
 * - Continuous learning monitoring
 * - Validation framework status (SRS compliance)
 * - Enhanced training (V2) with hierarchical classification
 */

import React, { useCallback, useEffect, useState } from 'react';
import { 
  Activity, Brain, CheckCircle2, AlertTriangle, BarChart3, 
  Thermometer, Droplets, RefreshCw, Play, Pause, Info,
  ChevronDown, ChevronRight, Target, Zap, Database
} from 'lucide-react';
import { cn } from '../../lib/utils';
import { ModelDiagnostics, SemiSupervisedStats, SRSCompliance, ValidationReport, ContinuousLearningCheck } from '../../types/v3';

function formatPercent(value?: number | null) {
  return value === null || value === undefined ? 'N/A' : `${(value * 100).toFixed(1)}%`;
}

function formatNumber(value?: number | null) {
  return value === null || value === undefined ? 'N/A' : value.toLocaleString();
}

export function ModelDiagnosticsPanel({
  backendOnline,
}: {
  backendOnline: boolean;
}) {
  // ═══════════════════════════════════════════════════════════════════════════════
  // State: Diagnostics Data
  // ═══════════════════════════════════════════════════════════════════════════════
  const [diagnostics, setDiagnostics] = useState<ModelDiagnostics | null>(null);
  const [diagnosticsLoading, setDiagnosticsLoading] = useState(false);
  
  // ═══════════════════════════════════════════════════════════════════════════════
  // State: Semi-Supervised Learning
  // ═══════════════════════════════════════════════════════════════════════════════
  const [sslStats, setSslStats] = useState<SemiSupervisedStats | null>(null);
  const [sslLoading, setSslLoading] = useState(false);
  const [sslResult, setSslResult] = useState<{success: boolean; message: string} | null>(null);
  const [useAutoencoder, setUseAutoencoder] = useState(true);
  const [useSelfTraining, setUseSelfTraining] = useState(true);
  const [useLabelPropagation, setUseLabelPropagation] = useState(true);
  
  // ═══════════════════════════════════════════════════════════════════════════════
  // State: Continuous Learning
  // ═══════════════════════════════════════════════════════════════════════════════
  const [clCheck, setClCheck] = useState<ContinuousLearningCheck | null>(null);
  const [clLoading, setClLoading] = useState(false);
  const [incorporatingReviews, setIncorporatingReviews] = useState(false);
  const [incorporateResult, setIncorporateResult] = useState<{success: boolean; message: string} | null>(null);
  
  // ═══════════════════════════════════════════════════════════════════════════════
  // State: Validation Framework
  // ═══════════════════════════════════════════════════════════════════════════════
  const [validationReport, setValidationReport] = useState<ValidationReport | null>(null);
  const [srsCompliance, setSrsCompliance] = useState<SRSCompliance | null>(null);
  const [validationLoading, setValidationLoading] = useState(false);
  
  // ═══════════════════════════════════════════════════════════════════════════════
  // State: Enhanced Training (V2)
  // ═══════════════════════════════════════════════════════════════════════════════
  const [useHierarchical, setUseHierarchical] = useState(true);
  const [useSmote, setUseSmote] = useState(true);
  const [trainingV2Loading, setTrainingV2Loading] = useState(false);
  
  // ═══════════════════════════════════════════════════════════════════════════════
  // State: UI
  // ═══════════════════════════════════════════════════════════════════════════════
  const [expandedSection, setExpandedSection] = useState<string | null>('diagnostics');

  // ═══════════════════════════════════════════════════════════════════════════════
  // Fetch Functions
  // ═══════════════════════════════════════════════════════════════════════════════
  
  const fetchDiagnostics = useCallback(async () => {
    if (!backendOnline) return;
    setDiagnosticsLoading(true);
    try {
      const res = await fetch('/api/model/diagnostics');
      if (res.ok) {
        const data = await res.json();
        setDiagnostics(data);
      }
    } catch (err) {
      console.error('Failed to fetch diagnostics:', err);
    } finally {
      setDiagnosticsLoading(false);
    }
  }, [backendOnline]);

  const fetchSslStats = useCallback(async () => {
    if (!backendOnline) return;
    setSslLoading(true);
    try {
      const res = await fetch('/api/ml/semi-supervised/stats');
      if (res.ok) {
        const data = await res.json();
        setSslStats(data);
      }
    } catch (err) {
      console.error('Failed to fetch SSL stats:', err);
    } finally {
      setSslLoading(false);
    }
  }, [backendOnline]);

  const fetchContinuousLearningStatus = useCallback(async () => {
    if (!backendOnline) return;
    setClLoading(true);
    try {
      const res = await fetch('/api/continuous-learning/check', { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setClCheck(data);
      }
    } catch (err) {
      console.error('Failed to fetch CL status:', err);
    } finally {
      setClLoading(false);
    }
  }, [backendOnline]);

  const fetchValidationReport = useCallback(async () => {
    if (!backendOnline) return;
    setValidationLoading(true);
    try {
      const [reportRes, srsRes] = await Promise.all([
        fetch('/api/validation/report'),
        fetch('/api/validation/srs-compliance'),
      ]);
      if (reportRes.ok) {
        const reportData = await reportRes.json();
        setValidationReport(reportData);
      }
      if (srsRes.ok) {
        const srsData = await srsRes.json();
        setSrsCompliance(srsData);
      }
    } catch (err) {
      console.error('Failed to fetch validation report:', err);
    } finally {
      setValidationLoading(false);
    }
  }, [backendOnline]);

  // ═══════════════════════════════════════════════════════════════════════════════
  // Action Functions
  // ═══════════════════════════════════════════════════════════════════════════════

  const runSemiSupervisedLearning = async () => {
    if (!backendOnline) return;
    setSslLoading(true);
    setSslResult(null);
    try {
      const res = await fetch('/api/ml/semi-supervised/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          use_autoencoder: useAutoencoder,
          use_self_training: useSelfTraining,
          use_label_propagation: useLabelPropagation,
        }),
      });
      const data = await res.json();
      if (res.ok) {
        setSslResult({ success: true, message: 'Semi-supervised learning completed successfully!' });
        fetchSslStats();
      } else {
        setSslResult({ success: false, message: data.detail || 'Failed to run semi-supervised learning' });
      }
    } catch (err) {
      setSslResult({ success: false, message: 'Network error while running semi-supervised learning' });
    } finally {
      setSslLoading(false);
    }
  };

  const incorporateReviews = async () => {
    if (!backendOnline) return;
    setIncorporatingReviews(true);
    setIncorporateResult(null);
    try {
      const res = await fetch('/api/continuous-learning/incorporate-reviews?dry_run=false', {
        method: 'POST',
      });
      const data = await res.json();
      if (res.ok) {
        setIncorporateResult({ 
          success: true, 
          message: `Incorporated ${data.stats.total} reviews: ${data.stats.approved} approved, ${data.stats.modified} modified, ${data.stats.rejected} rejected` 
        });
        fetchDiagnostics();
      } else {
        setIncorporateResult({ success: false, message: data.detail || 'Failed to incorporate reviews' });
      }
    } catch (err) {
      setIncorporateResult({ success: false, message: 'Network error while incorporating reviews' });
    } finally {
      setIncorporatingReviews(false);
    }
  };

  const triggerEnhancedTraining = async () => {
    if (!backendOnline) return;
    setTrainingV2Loading(true);
    try {
      const res = await fetch('/api/train/v2', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          use_hierarchical: useHierarchical,
          use_smote: useSmote,
        }),
      });
      if (res.ok) {
        alert('Enhanced training (V3.md) started! Check the Training tab for progress.');
      } else {
        const data = await res.json();
        alert(data.detail || 'Failed to start enhanced training');
      }
    } catch (err) {
      alert('Network error while starting enhanced training');
    } finally {
      setTrainingV2Loading(false);
    }
  };

  // ═══════════════════════════════════════════════════════════════════════════════
  // Effects
  // ═══════════════════════════════════════════════════════════════════════════════

  useEffect(() => {
    if (backendOnline) {
      fetchDiagnostics();
      fetchSslStats();
      fetchContinuousLearningStatus();
      fetchValidationReport();
    }
  }, [backendOnline, fetchDiagnostics, fetchSslStats, fetchContinuousLearningStatus, fetchValidationReport]);

  // ═══════════════════════════════════════════════════════════════════════════════
  // Render Helpers
  // ═══════════════════════════════════════════════════════════════════════════════

  const SectionHeader = ({ 
    id, 
    icon: Icon, 
    title, 
    subtitle 
  }: { 
    id: string; 
    icon: React.ElementType; 
    title: string; 
    subtitle?: string;
  }) => (
    <button
      onClick={() => setExpandedSection(expandedSection === id ? null : id)}
      className="w-full flex items-center justify-between p-4 hover:bg-zinc-800/30 transition-colors"
    >
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
          <Icon className="w-5 h-5 text-emerald-500" />
        </div>
        <div className="text-left">
          <h3 className="text-sm font-semibold text-zinc-200">{title}</h3>
          {subtitle && <p className="text-xs text-zinc-500">{subtitle}</p>}
        </div>
      </div>
      {expandedSection === id ? (
        <ChevronDown className="w-5 h-5 text-zinc-500" />
      ) : (
        <ChevronRight className="w-5 h-5 text-zinc-500" />
      )}
    </button>
  );

  // ═══════════════════════════════════════════════════════════════════════════════
  // Main Render
  // ═══════════════════════════════════════════════════════════════════════════════

  if (!backendOnline) {
    return (
      <main className="max-w-6xl mx-auto p-4 py-6">
        <div className="p-4 bg-amber-500/10 border border-amber-500/20 rounded-xl text-amber-400 text-sm font-mono">
          Backend offline — run <code className="bg-zinc-800 px-1 rounded">npm run server</code> to use model diagnostics.
        </div>
      </main>
    );
  }

  return (
    <main className="max-w-6xl mx-auto p-4 py-6 space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-zinc-100">Model Diagnostics (V3.md)</h1>
          <p className="text-sm text-zinc-500 mt-1">
            Advanced ML pipeline monitoring and continuous learning controls
          </p>
        </div>
        <button
          onClick={() => {
            fetchDiagnostics();
            fetchSslStats();
            fetchContinuousLearningStatus();
            fetchValidationReport();
          }}
          disabled={diagnosticsLoading || sslLoading || clLoading || validationLoading}
          className="flex items-center gap-2 px-4 py-2 bg-zinc-800 hover:bg-zinc-700 text-zinc-300 rounded-lg text-sm font-mono transition-colors disabled:opacity-50"
        >
          <RefreshCw className={cn("w-4 h-4", (diagnosticsLoading || sslLoading || clLoading || validationLoading) && "animate-spin")} />
          Refresh All
        </button>
      </div>

      {/* ═══════════════════════════════════════════════════════════════════════════════
          Section 1: Model Diagnostics Overview
      ═══════════════════════════════════════════════════════════════════════════════ */}
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl overflow-hidden">
        <SectionHeader 
          id="diagnostics" 
          icon={BarChart3} 
          title="Dataset & Review Metrics" 
          subtitle="Overview of training data distribution and expert review statistics"
        />
        
        {expandedSection === 'diagnostics' && (
          <div className="p-4 border-t border-zinc-800 space-y-4">
            {diagnosticsLoading ? (
              <div className="text-center py-8 text-zinc-500 font-mono">Loading diagnostics…</div>
            ) : diagnostics ? (
              <>
                {/* Dataset Summary */}
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                    <div className="text-2xl font-bold font-mono text-zinc-100">
                      {formatNumber(diagnostics.dataset_summary.total_scans)}
                    </div>
                    <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Total Scans</div>
                  </div>
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                    <div className="text-2xl font-bold font-mono text-emerald-400">
                      {formatNumber(diagnostics.dataset_summary.labeled_scans)}
                    </div>
                    <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Labeled</div>
                  </div>
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                    <div className="text-2xl font-bold font-mono text-amber-400">
                      {formatNumber(diagnostics.dataset_summary.unlabeled_scans)}
                    </div>
                    <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Unlabeled</div>
                  </div>
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                    <div className="text-2xl font-bold font-mono text-blue-400">
                      {formatNumber(diagnostics.dataset_summary.training_ready_scans)}
                    </div>
                    <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Training Ready</div>
                  </div>
                </div>

                {/* Review Metrics */}
                <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                  <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">
                    Expert Review Statistics
                  </h4>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                    <div className="text-center">
                      <div className="text-xl font-bold font-mono text-zinc-100">
                        {formatNumber(diagnostics.review_metrics.total_reviews)}
                      </div>
                      <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Total Reviews</div>
                    </div>
                    <div className="text-center">
                      <div className="text-xl font-bold font-mono text-emerald-400">
                        {formatPercent(diagnostics.review_metrics.approval_rate)}
                      </div>
                      <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Approval Rate</div>
                    </div>
                    <div className="text-center">
                      <div className="text-xl font-bold font-mono text-amber-400">
                        {formatPercent(diagnostics.review_metrics.modification_rate)}
                      </div>
                      <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Modification Rate</div>
                    </div>
                    <div className="text-center">
                      <div className="text-xl font-bold font-mono text-rose-400">
                        {formatPercent(diagnostics.review_metrics.rejection_rate)}
                      </div>
                      <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Rejection Rate</div>
                    </div>
                  </div>
                </div>

                {/* Label Distribution */}
                {Object.keys(diagnostics.label_distribution).length > 0 && (
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                    <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">
                      Label Distribution
                    </h4>
                    <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
                      {Object.entries(diagnostics.label_distribution).map(([label, count]) => (
                        <div 
                          key={label} 
                          className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/40 px-3 py-2"
                        >
                          <span className="text-xs font-mono text-zinc-300 capitalize">
                            {label.replace(/_/g, ' ')}
                          </span>
                          <span className="text-xs font-mono text-zinc-100 tabular-nums">{count}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Environmental Distribution */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                    <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3 flex items-center gap-2">
                      <Thermometer className="w-3.5 h-3.5" />
                      Temperature Distribution
                    </h4>
                    {diagnostics.environmental_distribution.temperature.mean !== null ? (
                      <>
                        <div className="grid grid-cols-3 gap-2 mb-3">
                          <div className="text-center">
                            <div className="text-sm font-bold font-mono text-zinc-100">
                              {diagnostics.environmental_distribution.temperature.min?.toFixed(1)}°C
                            </div>
                            <div className="text-[10px] font-mono text-zinc-500">Min</div>
                          </div>
                          <div className="text-center">
                            <div className="text-sm font-bold font-mono text-emerald-400">
                              {diagnostics.environmental_distribution.temperature.mean?.toFixed(1)}°C
                            </div>
                            <div className="text-[10px] font-mono text-zinc-500">Mean</div>
                          </div>
                          <div className="text-center">
                            <div className="text-sm font-bold font-mono text-zinc-100">
                              {diagnostics.environmental_distribution.temperature.max?.toFixed(1)}°C
                            </div>
                            <div className="text-[10px] font-mono text-zinc-500">Max</div>
                          </div>
                        </div>
                        <div className="space-y-1">
                          {(() => {
                            const bins = diagnostics.environmental_distribution.temperature.bins;
                            const binEntries = Object.entries(bins) as [string, number][];
                            const maxCount = Math.max(...Object.values(bins) as number[]);
                            return binEntries.map(([bin, count]) => (
                              <div key={bin} className="flex items-center gap-2">
                                <span className="text-xs font-mono text-zinc-500 w-16">{bin}</span>
                                <div className="flex-1 h-2 bg-zinc-800 rounded-full overflow-hidden">
                                  <div 
                                    className="h-full bg-emerald-500/50 rounded-full"
                                    style={{ width: `${Math.max(0, Math.min(100, (count / maxCount) * 100))}%` }}
                                  />
                                </div>
                                <span className="text-xs font-mono text-zinc-400 w-8 text-right">{count}</span>
                              </div>
                            ));
                          })()}
                        </div>
                      </>
                    ) : (
                      <div className="text-sm text-zinc-500 font-mono">No temperature data available</div>
                    )}
                  </div>

                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                    <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3 flex items-center gap-2">
                      <Droplets className="w-3.5 h-3.5" />
                      Humidity Distribution
                    </h4>
                    {diagnostics.environmental_distribution.humidity.mean !== null ? (
                      <>
                        <div className="grid grid-cols-3 gap-2 mb-3">
                          <div className="text-center">
                            <div className="text-sm font-bold font-mono text-zinc-100">
                              {diagnostics.environmental_distribution.humidity.min?.toFixed(0)}%
                            </div>
                            <div className="text-[10px] font-mono text-zinc-500">Min</div>
                          </div>
                          <div className="text-center">
                            <div className="text-sm font-bold font-mono text-blue-400">
                              {diagnostics.environmental_distribution.humidity.mean?.toFixed(0)}%
                            </div>
                            <div className="text-[10px] font-mono text-zinc-500">Mean</div>
                          </div>
                          <div className="text-center">
                            <div className="text-sm font-bold font-mono text-zinc-100">
                              {diagnostics.environmental_distribution.humidity.max?.toFixed(0)}%
                            </div>
                            <div className="text-[10px] font-mono text-zinc-500">Max</div>
                          </div>
                        </div>
                        <div className="space-y-1">
                          {(() => {
                            const bins = diagnostics.environmental_distribution.humidity.bins;
                            const binEntries = Object.entries(bins) as [string, number][];
                            const maxCount = Math.max(...Object.values(bins) as number[]);
                            return binEntries.map(([bin, count]) => (
                              <div key={bin} className="flex items-center gap-2">
                                <span className="text-xs font-mono text-zinc-500 w-16">{bin}</span>
                                <div className="flex-1 h-2 bg-zinc-800 rounded-full overflow-hidden">
                                  <div 
                                    className="h-full bg-blue-500/50 rounded-full"
                                    style={{ width: `${Math.max(0, Math.min(100, (count / maxCount) * 100))}%` }}
                                  />
                                </div>
                                <span className="text-xs font-mono text-zinc-400 w-8 text-right">{count}</span>
                              </div>
                            ));
                          })()}
                        </div>
                      </>
                    ) : (
                      <div className="text-sm text-zinc-500 font-mono">No humidity data available</div>
                    )}
                  </div>
                </div>

                {/* Recommendations */}
                {diagnostics.recommendations.filter(Boolean).length > 0 && (
                  <div className="bg-amber-500/5 border border-amber-500/20 rounded-xl p-4">
                    <h4 className="text-xs font-mono text-amber-500 uppercase tracking-widest mb-2 flex items-center gap-2">
                      <Info className="w-3.5 h-3.5" />
                      Recommendations
                    </h4>
                    <ul className="space-y-1">
                      {diagnostics.recommendations.filter(Boolean).map((rec, i) => (
                        <li key={i} className="text-xs font-mono text-amber-400/80">• {rec}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            ) : (
              <div className="text-center py-8 text-zinc-500 font-mono">No diagnostics data available</div>
            )}
          </div>
        )}
      </div>

      {/* ═══════════════════════════════════════════════════════════════════════════════
          Section 2: Semi-Supervised Learning
      ═══════════════════════════════════════════════════════════════════════════════ */}
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl overflow-hidden">
        <SectionHeader 
          id="semi-supervised" 
          icon={Brain} 
          title="Semi-Supervised Learning" 
          subtitle="Leverage unlabeled scans to improve model accuracy"
        />
        
        {expandedSection === 'semi-supervised' && (
          <div className="p-4 border-t border-zinc-800 space-y-4">
            {sslStats && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                  <div className="text-2xl font-bold font-mono text-emerald-400">
                    {formatNumber(sslStats.labeled_count)}
                  </div>
                  <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Labeled</div>
                </div>
                <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                  <div className="text-2xl font-bold font-mono text-amber-400">
                    {formatNumber(sslStats.unlabeled_count)}
                  </div>
                  <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Unlabeled</div>
                </div>
                <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                  <div className="text-2xl font-bold font-mono text-blue-400">
                    {formatNumber(sslStats.potential_pseudo_labels)}
                  </div>
                  <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Potential Labels</div>
                </div>
                <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4 text-center">
                  <div className="text-2xl font-bold font-mono text-purple-400">
                    {sslStats.estimated_accuracy_improvement}
                  </div>
                  <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">Est. Improvement</div>
                </div>
              </div>
            )}

            <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
              <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">Methods</h4>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <label className="flex items-center gap-3 p-3 rounded-lg border border-zinc-800 bg-zinc-900/40 cursor-pointer hover:bg-zinc-800/50 transition-colors">
                  <input
                    type="checkbox"
                    checked={useAutoencoder}
                    onChange={(e) => setUseAutoencoder(e.target.checked)}
                    className="w-4 h-4 rounded border-zinc-600 bg-zinc-700 text-emerald-500 focus:ring-emerald-500/20"
                  />
                  <div>
                    <div className="text-sm font-mono text-zinc-200">Autoencoder</div>
                    <div className="text-xs text-zinc-500">Learn latent representations</div>
                  </div>
                </label>
                <label className="flex items-center gap-3 p-3 rounded-lg border border-zinc-800 bg-zinc-900/40 cursor-pointer hover:bg-zinc-800/50 transition-colors">
                  <input
                    type="checkbox"
                    checked={useSelfTraining}
                    onChange={(e) => setUseSelfTraining(e.target.checked)}
                    className="w-4 h-4 rounded border-zinc-600 bg-zinc-700 text-emerald-500 focus:ring-emerald-500/20"
                  />
                  <div>
                    <div className="text-sm font-mono text-zinc-200">Self-Training</div>
                    <div className="text-xs text-zinc-500">High-confidence pseudo-labels</div>
                  </div>
                </label>
                <label className="flex items-center gap-3 p-3 rounded-lg border border-zinc-800 bg-zinc-900/40 cursor-pointer hover:bg-zinc-800/50 transition-colors">
                  <input
                    type="checkbox"
                    checked={useLabelPropagation}
                    onChange={(e) => setUseLabelPropagation(e.target.checked)}
                    className="w-4 h-4 rounded border-zinc-600 bg-zinc-700 text-emerald-500 focus:ring-emerald-500/20"
                  />
                  <div>
                    <div className="text-sm font-mono text-zinc-200">Label Propagation</div>
                    <div className="text-xs text-zinc-500">Graph-based diffusion</div>
                  </div>
                </label>
              </div>
            </div>

            <button
              onClick={runSemiSupervisedLearning}
              disabled={sslLoading}
              className="w-full py-3 bg-purple-600 hover:bg-purple-500 disabled:opacity-50 disabled:cursor-not-allowed text-white font-bold rounded-xl transition-colors font-mono text-sm flex items-center justify-center gap-2"
            >
              {sslLoading ? (
                <><Activity className="w-4 h-4 animate-spin" /> Running…</>
              ) : (
                <><Brain className="w-4 h-4" /> Run Semi-Supervised Learning</>
              )}
            </button>

            {sslResult && (
              <div className={cn(
                "p-4 rounded-xl font-mono text-sm",
                sslResult.success 
                  ? "bg-emerald-500/10 border border-emerald-500/20 text-emerald-400" 
                  : "bg-rose-500/10 border border-rose-500/20 text-rose-400"
              )}>
                {sslResult.success ? <CheckCircle2 className="w-4 h-4 inline mr-2" /> : <AlertTriangle className="w-4 h-4 inline mr-2" />}
                {sslResult.message}
              </div>
            )}
          </div>
        )}
      </div>

      {/* ═══════════════════════════════════════════════════════════════════════════════
          Section 3: Continuous Learning
      ═══════════════════════════════════════════════════════════════════════════════ */}
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl overflow-hidden">
        <SectionHeader 
          id="continuous-learning" 
          icon={Zap} 
          title="Continuous Learning" 
          subtitle="Monitor and trigger model updates from expert reviews"
        />
        
        {expandedSection === 'continuous-learning' && (
          <div className="p-4 border-t border-zinc-800 space-y-4">
            {clCheck && (
              <div className={cn(
                "p-4 rounded-xl",
                clCheck.triggered 
                  ? "bg-amber-500/10 border border-amber-500/20" 
                  : "bg-emerald-500/10 border border-emerald-500/20"
              )}>
                <div className="flex items-center gap-2 mb-2">
                  {clCheck.triggered ? (
                    <AlertTriangle className="w-5 h-5 text-amber-500" />
                  ) : (
                    <CheckCircle2 className="w-5 h-5 text-emerald-500" />
                  )}
                  <span className={cn(
                    "font-semibold font-mono",
                    clCheck.triggered ? "text-amber-400" : "text-emerald-400"
                  )}>
                    {clCheck.triggered ? 'Retraining Recommended' : 'Model Up to Date'}
                  </span>
                </div>
                <div className="text-sm font-mono text-zinc-400 space-y-1">
                  <div>New reviews since last training: <span className="text-zinc-200">{clCheck.new_reviews_since_last_training}</span></div>
                  <div>Days since last training: <span className="text-zinc-200">{clCheck.days_since_last_training ?? 'N/A'}</span></div>
                  {clCheck.reason && <div className="text-amber-400/80 mt-2">{clCheck.reason}</div>}
                </div>
              </div>
            )}

            <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
              <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">
                Incorporate Existing Reviews
              </h4>
              <p className="text-sm text-zinc-400 mb-4">
                Process the existing expert reviews (approved, modified, rejected) and add them to the training pipeline. 
                Modified labels receive 1.2× weight as valuable boundary cases.
              </p>
              <button
                onClick={incorporateReviews}
                disabled={incorporatingReviews}
                className="w-full py-3 bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 disabled:cursor-not-allowed text-white font-bold rounded-xl transition-colors font-mono text-sm flex items-center justify-center gap-2"
              >
                {incorporatingReviews ? (
                  <><Activity className="w-4 h-4 animate-spin" /> Processing…</>
                ) : (
                  <><Database className="w-4 h-4" /> Incorporate Reviews</>
                )}
              </button>
            </div>

            {incorporateResult && (
              <div className={cn(
                "p-4 rounded-xl font-mono text-sm",
                incorporateResult.success 
                  ? "bg-emerald-500/10 border border-emerald-500/20 text-emerald-400" 
                  : "bg-rose-500/10 border border-rose-500/20 text-rose-400"
              )}>
                {incorporateResult.success ? <CheckCircle2 className="w-4 h-4 inline mr-2" /> : <AlertTriangle className="w-4 h-4 inline mr-2" />}
                {incorporateResult.message}
              </div>
            )}
          </div>
        )}
      </div>

      {/* ═══════════════════════════════════════════════════════════════════════════════
          Section 4: SRS Compliance & Validation
      ═══════════════════════════════════════════════════════════════════════════════ */}
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl overflow-hidden">
        <SectionHeader 
          id="validation" 
          icon={Target} 
          title="SRS Compliance & Validation" 
          subtitle="Track compliance with Software Requirements Specification"
        />
        
        {expandedSection === 'validation' && (
          <div className="p-4 border-t border-zinc-800 space-y-4">
            {validationLoading ? (
              <div className="text-center py-8 text-zinc-500 font-mono">Loading validation report…</div>
            ) : srsCompliance ? (
              <>
                <div className={cn(
                  "p-4 rounded-xl",
                  srsCompliance.all_compliant 
                    ? "bg-emerald-500/10 border border-emerald-500/20" 
                    : "bg-amber-500/10 border border-amber-500/20"
                )}>
                  <div className="flex items-center gap-2">
                    {srsCompliance.all_compliant ? (
                      <CheckCircle2 className="w-5 h-5 text-emerald-500" />
                    ) : (
                      <AlertTriangle className="w-5 h-5 text-amber-500" />
                    )}
                    <span className={cn(
                      "font-semibold font-mono",
                      srsCompliance.all_compliant ? "text-emerald-400" : "text-amber-400"
                    )}>
                      {srsCompliance.all_compliant ? 'All SRS Requirements Met' : 'Some Requirements Not Met'}
                    </span>
                  </div>
                </div>

                {/* Overall Accuracy */}
                <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-sm font-mono text-zinc-300">Overall Accuracy</span>
                    <span className={cn(
                      "text-sm font-mono font-bold",
                      srsCompliance.overall_accuracy.compliant ? "text-emerald-400" : "text-rose-400"
                    )}>
                      {formatPercent(srsCompliance.overall_accuracy.current)} / {formatPercent(srsCompliance.overall_accuracy.target)}
                    </span>
                  </div>
                  <div className="h-2 bg-zinc-800 rounded-full overflow-hidden">
                    <div 
                      className={cn(
                        "h-full rounded-full",
                        srsCompliance.overall_accuracy.compliant ? "bg-emerald-500" : "bg-rose-500"
                      )}
                      style={{ width: `${Math.min(100, (srsCompliance.overall_accuracy.current ?? 0) * 100)}%` }}
                    />
                  </div>
                </div>

                {/* Per-Class Metrics */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Precision */}
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                    <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">
                      Per-Class Precision ≥ 80%
                    </h4>
                    <div className="space-y-2">
                      {Object.entries(srsCompliance.per_class_precision.classes).map(([cls, metrics]: [string, any]) => (
                        <div key={cls} className="flex items-center justify-between">
                          <span className="text-xs font-mono text-zinc-400 capitalize">{cls.replace(/_/g, ' ')}</span>
                          <span className={cn(
                            "text-xs font-mono font-bold",
                            metrics.compliant ? "text-emerald-400" : "text-rose-400"
                          )}>
                            {formatPercent(metrics.current)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Recall */}
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                    <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">
                      Per-Class Recall ≥ 80%
                    </h4>
                    <div className="space-y-2">
                      {Object.entries(srsCompliance.per_class_recall.classes).map(([cls, metrics]: [string, any]) => (
                        <div key={cls} className="flex items-center justify-between">
                          <span className="text-xs font-mono text-zinc-400 capitalize">{cls.replace(/_/g, ' ')}</span>
                          <span className={cn(
                            "text-xs font-mono font-bold",
                            metrics.compliant ? "text-emerald-400" : "text-rose-400"
                          )}>
                            {formatPercent(metrics.current)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Healthy FPR */}
                <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-sm font-mono text-zinc-300">Healthy False Positive Rate (target &lt; 10%)</span>
                    <span className={cn(
                      "text-sm font-mono font-bold",
                      srsCompliance.healthy_fpr.compliant ? "text-emerald-400" : "text-rose-400"
                    )}>
                      {formatPercent(srsCompliance.healthy_fpr.current)}
                    </span>
                  </div>
                  <div className="h-2 bg-zinc-800 rounded-full overflow-hidden">
                    <div 
                      className={cn(
                        "h-full rounded-full",
                        srsCompliance.healthy_fpr.compliant ? "bg-emerald-500" : "bg-rose-500"
                      )}
                      style={{ width: `${Math.min(100, (srsCompliance.healthy_fpr.current ?? 0) * 100 * 10)}%` }}
                    />
                  </div>
                </div>

                {/* Validation Stages */}
                {validationReport && validationReport.stages.length > 0 && (
                  <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
                    <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">
                      Four-Stage Validation Progress
                    </h4>
                    <div className="space-y-2">
                      {validationReport.stages.map((stage) => (
                        <div key={stage.stage} className="flex items-center gap-3 p-2 rounded-lg border border-zinc-800 bg-zinc-900/40">
                          <div className={cn(
                            "w-2 h-2 rounded-full",
                            stage.status === 'completed' ? "bg-emerald-500" :
                            stage.status === 'in_progress' ? "bg-blue-500 animate-pulse" :
                            stage.status === 'failed' ? "bg-rose-500" :
                            "bg-zinc-600"
                          )} />
                          <div className="flex-1">
                            <div className="text-sm font-mono text-zinc-200">{stage.name}</div>
                            <div className="text-xs text-zinc-500">{stage.description}</div>
                          </div>
                          <div className="text-xs font-mono text-zinc-400">
                            {stage.samples_collected} / {stage.target_samples}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="text-center py-8 text-zinc-500 font-mono">No validation data available</div>
            )}
          </div>
        )}
      </div>

      {/* ═══════════════════════════════════════════════════════════════════════════════
          Section 5: Enhanced Training (V2)
      ═══════════════════════════════════════════════════════════════════════════════ */}
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl overflow-hidden">
        <SectionHeader 
          id="enhanced-training" 
          icon={Activity} 
          title="Enhanced Training (V3.md)" 
          subtitle="Advanced training with hierarchical classification and SMOTE"
        />
        
        {expandedSection === 'enhanced-training' && (
          <div className="p-4 border-t border-zinc-800 space-y-4">
            <div className="bg-blue-500/5 border border-blue-500/20 rounded-xl p-4">
              <h4 className="text-xs font-mono text-blue-500 uppercase tracking-widest mb-2">
                About Enhanced Training
              </h4>
              <p className="text-sm text-zinc-400 leading-relaxed">
                V3.md enhanced training includes hierarchical classification (healthy vs abnormal → disease subtype) 
                and SMOTE oversampling for minority classes. This addresses the class imbalance problem and 
                improves accuracy on rare conditions like fungal blight.
              </p>
            </div>

            <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
              <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3">Options</h4>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <label className="flex items-center gap-3 p-3 rounded-lg border border-zinc-800 bg-zinc-900/40 cursor-pointer hover:bg-zinc-800/50 transition-colors">
                  <input
                    type="checkbox"
                    checked={useHierarchical}
                    onChange={(e) => setUseHierarchical(e.target.checked)}
                    className="w-4 h-4 rounded border-zinc-600 bg-zinc-700 text-emerald-500 focus:ring-emerald-500/20"
                  />
                  <div>
                    <div className="text-sm font-mono text-zinc-200">Hierarchical Classification</div>
                    <div className="text-xs text-zinc-500">Stage 1: Healthy vs Abnormal → Stage 2: Disease type</div>
                  </div>
                </label>
                <label className="flex items-center gap-3 p-3 rounded-lg border border-zinc-800 bg-zinc-900/40 cursor-pointer hover:bg-zinc-800/50 transition-colors">
                  <input
                    type="checkbox"
                    checked={useSmote}
                    onChange={(e) => setUseSmote(e.target.checked)}
                    className="w-4 h-4 rounded border-zinc-600 bg-zinc-700 text-emerald-500 focus:ring-emerald-500/20"
                  />
                  <div>
                    <div className="text-sm font-mono text-zinc-200">SMOTE Oversampling</div>
                    <div className="text-xs text-zinc-500">Generate synthetic samples for minority classes</div>
                  </div>
                </label>
              </div>
            </div>

            <button
              onClick={triggerEnhancedTraining}
              disabled={trainingV2Loading}
              className="w-full py-3 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 disabled:cursor-not-allowed text-white font-bold rounded-xl transition-colors font-mono text-sm flex items-center justify-center gap-2"
            >
              {trainingV2Loading ? (
                <><Activity className="w-4 h-4 animate-spin" /> Starting…</>
              ) : (
                <><Play className="w-4 h-4" /> Start Enhanced Training</>
              )}
            </button>
          </div>
        )}
      </div>
    </main>
  );
}
