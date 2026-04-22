import React, { useState, useEffect } from 'react';
import { AlertCircle, RefreshCw, ChevronDown, ChevronUp, Lightbulb, BarChart3 } from 'lucide-react';
import { Brain, X, Scan, Thermometer, Drop, Gauge, Folder, MapPin, Plant, Notebook, Info, Robot } from '@phosphor-icons/react';
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Cell } from 'recharts';
import { cn, formatKlDateTime } from '../../lib/utils';

interface ClusterInsight {
  cluster_id: number;
  size: number;
  percentage: number;
  avg_mq2: number;
  avg_mq3: number;
  avg_mq135: number;
  dominant_diagnosis: string | null;
  diagnosis_breakdown: Record<string, number>;
  interpretation: string;
  recommendations: string[];
}

interface Outlier {
  scan_id: number;
  diagnosis: string;
  mq2: number;
  mq3: number;
  mq135: number;
  cluster: number;
  distance_from_center: number;
  reason: string;
}

interface ScanCoordinate {
  scan_id: number;
  x: number;
  y: number;
  mq2: number;
  mq3: number;
  mq135: number;
  cluster_id: number;
  diagnosis: string | null;
}

interface ClusteringResponse {
  total_scans: number;
  n_clusters: number;
  clusters: ClusterInsight[];
  outliers: Outlier[];
  feature_importance: Record<string, number>;
  scan_coordinates: ScanCoordinate[];
  dataset_scope: string;
  dataset_summary: {
    reviewed_total: number;
    validated_total: number;
    rejected_total: number;
    training_ready_total: number;
  };
}

interface ClusteringPreview {
  total_scans: number;
  diagnosis_distribution: Record<string, number>;
  label_distribution: Record<string, number>;
  sufficient_data: boolean;
  recommended_clusters: number;
  dataset_scope: string;
  dataset_summary: {
    reviewed_total: number;
    validated_total: number;
    rejected_total: number;
    training_ready_total: number;
  };
}

interface VocClusteringProps {
  backendOnline: boolean;
  onSelectForCsto?: (scanId: number) => void;
  datasetScope: 'reviewed_db' | 'training_ready';
}

const CLUSTER_COLORS = [
  { bg: 'bg-blue-500/10', border: 'border-blue-500/30', text: 'text-blue-400', bar: 'bg-blue-500', hex: '#3b82f6' },
  { bg: 'bg-emerald-500/10', border: 'border-emerald-500/30', text: 'text-emerald-400', bar: 'bg-emerald-500', hex: '#10b981' },
  { bg: 'bg-amber-500/10', border: 'border-amber-500/30', text: 'text-amber-400', bar: 'bg-amber-500', hex: '#f59e0b' },
  { bg: 'bg-purple-500/10', border: 'border-purple-500/30', text: 'text-purple-400', bar: 'bg-purple-500', hex: '#a855f7' },
];

export function VocClustering({ backendOnline, onSelectForCsto, datasetScope }: VocClusteringProps) {
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [nClusters, setNClusters] = useState(3);
  const [result, setResult] = useState<ClusteringResponse | null>(null);
  const [preview, setPreview] = useState<ClusteringPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedClusters, setExpandedClusters] = useState<Set<number>>(new Set());
  const [showOutliers, setShowOutliers] = useState(false);
  const [showGraph, setShowGraph] = useState(true);
  
  // Selected scan for detail view
  const [selectedScan, setSelectedScan] = useState<ScanCoordinate | null>(null);
  const [scanDetail, setScanDetail] = useState<any>(null);
  const [isLoadingScan, setIsLoadingScan] = useState(false);
  
  // XAI Insights expanded
  const [showXaiInsights, setShowXaiInsights] = useState(true);

  useEffect(() => {
    if (backendOnline) {
      fetchPreview();
    }
  }, [backendOnline, datasetScope]);

  const fetchPreview = async () => {
    try {
      const params = new URLSearchParams({ dataset_scope: datasetScope });
      const res = await fetch(`/api/clustering/preview?${params.toString()}`);
      if (res.ok) {
        const data = await res.json();
        setPreview(data);
        setNClusters(data.recommended_clusters || 3);
      }
    } catch (err) {
      console.error('Failed to fetch clustering preview', err);
    }
  };

  const runAnalysis = async () => {
    if (!backendOnline) return;
    
    setIsAnalyzing(true);
    setError(null);
    
    try {
      const res = await fetch('/api/clustering/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ n_clusters: nClusters, dataset_scope: datasetScope }),
      });
      
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      
      const data = await res.json();
      setResult(data);
      // Expand first cluster by default
      if (data.clusters.length > 0) {
        setExpandedClusters(new Set([data.clusters[0].cluster_id]));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const toggleCluster = (id: number) => {
    setExpandedClusters(prev => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };
  
  const handlePointClick = async (coord: ScanCoordinate) => {
    setSelectedScan(coord);
    setIsLoadingScan(true);
    try {
      const res = await fetch(`/api/scans/${coord.scan_id}`);
      if (res.ok) {
        const data = await res.json();
        setScanDetail(data);
      }
    } catch (err) {
      console.error('Failed to fetch scan detail', err);
    } finally {
      setIsLoadingScan(false);
    }
  };
  
  const closeScanDetail = () => {
    setSelectedScan(null);
    setScanDetail(null);
  };

  if (!backendOnline) {
    return (
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-xl p-6 text-center">
        <Brain size={32} className="text-zinc-600 mx-auto mb-3" />
        <p className="text-zinc-500 font-mono text-sm">Connect to backend to use VOC clustering</p>
      </div>
    );
  }

  if (preview && !preview.sufficient_data) {
    return (
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-xl p-6">
        <div className="flex items-center gap-3 mb-4">
          <Brain size={20} className="text-zinc-500" />
          <h3 className="font-bold text-zinc-300">VOC Pattern Clustering</h3>
        </div>
        <div className="bg-amber-500/10 border border-amber-500/20 rounded-lg p-4">
          <div className="flex items-start gap-3">
            <AlertCircle size={18} className="text-amber-400 shrink-0 mt-0.5" />
            <div>
              <p className="text-sm text-amber-300 font-medium">Not enough data for clustering</p>
              <p className="text-xs text-amber-400/80 mt-1">
                Need at least 6 scans with MQ sensor values. Currently have {preview.total_scans}.
              </p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="bg-zinc-900/50 border border-zinc-800 rounded-xl p-4">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <Brain size={20} className="text-emerald-500" />
            <div>
              <h3 className="font-bold text-zinc-200">VOC Pattern Clustering</h3>
              <p className="text-xs text-zinc-500 font-mono">
                {preview ? `${preview.total_scans} scans available` : 'Loading...'}
              </p>
            </div>
          </div>
          
          <div className="flex flex-wrap items-center gap-2">
            <span className={cn(
              'rounded-full border px-2.5 py-1 text-[10px] font-mono uppercase tracking-wider',
              datasetScope === 'reviewed_db'
                ? 'border-amber-500/30 bg-amber-500/10 text-amber-300'
                : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
            )}>
              {datasetScope === 'reviewed_db' ? 'Reviewed DB Scope' : 'Training Ready Scope'}
            </span>
            <span className="rounded-full border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[10px] font-mono text-zinc-400">
              Rejected: {preview?.dataset_summary?.rejected_total ?? 0}
            </span>
            <span className="rounded-full border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[10px] font-mono text-zinc-400">
              Training Ready: {preview?.dataset_summary?.training_ready_total ?? 0}
            </span>
            <label className="text-xs text-zinc-500 font-mono">Clusters:</label>
            <select
              value={nClusters}
              onChange={(e) => setNClusters(parseInt(e.target.value))}
              disabled={isAnalyzing}
              className="bg-zinc-950 border border-zinc-800 rounded-lg px-2 py-1 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
            >
              <option value={2}>2</option>
              <option value={3}>3</option>
              <option value={4}>4</option>
            </select>
            
            <button
              onClick={runAnalysis}
              disabled={isAnalyzing}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:bg-zinc-800 disabled:text-zinc-500 text-white text-xs font-mono transition-colors"
            >
              {isAnalyzing ? (
                <RefreshCw size={12} className="animate-spin" />
              ) : (
                <Brain size={12} />
              )}
              {isAnalyzing ? 'Analyzing...' : 'Run Analysis'}
            </button>
          </div>
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="bg-rose-500/10 border border-rose-500/20 rounded-xl p-4">
          <div className="flex items-center gap-2 text-rose-400 text-sm">
            <AlertCircle size={14} />
            {error}
          </div>
        </div>
      )}

      {/* Results */}
      {result && result.clusters.length > 0 && (
        <div className="space-y-3">
          {/* Graph Visualization */}
          {showGraph && result.scan_coordinates.length > 0 && (
            <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
              <div className="mb-3 flex flex-wrap gap-2">
                <span className="rounded-full border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[10px] font-mono text-zinc-400">
                  Scope: {result.dataset_scope}
                </span>
                <span className="rounded-full border border-rose-500/20 bg-rose-500/10 px-2.5 py-1 text-[10px] font-mono text-rose-300">
                  Rejected visible: {result.dataset_summary?.rejected_total ?? 0}
                </span>
                <span className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-2.5 py-1 text-[10px] font-mono text-emerald-300">
                  Training ready: {result.dataset_summary?.training_ready_total ?? 0}
                </span>
              </div>
              <div className="flex items-center justify-between mb-3">
                <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-wider flex items-center gap-2">
                  <BarChart3 size={12} />
                  Cluster Visualization
                </h4>
                <div className="flex items-center gap-3 flex-wrap">
                  {result.clusters.map((c, idx) => (
                    <div key={c.cluster_id} className="flex items-center gap-1.5">
                      <div 
                        className="w-2.5 h-2.5 rounded-full" 
                        style={{ backgroundColor: CLUSTER_COLORS[idx % CLUSTER_COLORS.length].hex }}
                      />
                      <span className="text-[10px] text-zinc-500 font-mono">
                        Pattern {c.cluster_id + 1}
                      </span>
                    </div>
                  ))}
                  {result.outliers.length > 0 && (
                    <div className="flex items-center gap-1.5">
                      <div className="w-2.5 h-2.5 rounded-full bg-amber-500" />
                      <span className="text-[10px] text-zinc-500 font-mono">
                        Outliers ({result.outliers.length})
                      </span>
                    </div>
                  )}
                </div>
              </div>
              
              <div className="h-64" style={{ height: 256, minHeight: 256 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                    <XAxis 
                      type="number" 
                      dataKey="x" 
                      name="MQ-3/MQ-2 Ratio" 
                      stroke="#52525b"
                      fontSize={10}
                      label={{ value: 'Ethanol Signature (MQ-3/MQ-2)', position: 'insideBottom', offset: -5, style: { fontSize: '10px', fill: '#71717a' } }}
                    />
                    <YAxis 
                      type="number" 
                      dataKey="y" 
                      name="MQ-135/MQ-2 Ratio" 
                      stroke="#52525b"
                      fontSize={10}
                      label={{ value: 'VOC Signature (MQ-135/MQ-2)', angle: -90, position: 'insideLeft', offset: 10, style: { fontSize: '10px', fill: '#71717a' } }}
                    />
                    <Tooltip 
                      contentStyle={{ 
                        backgroundColor: '#09090b', 
                        borderColor: '#27272a', 
                        borderRadius: '8px', 
                        fontSize: '11px' 
                      }}
                      formatter={(value: any, name: string) => {
                        if (name === 'x') return [`${Number(value).toFixed(2)}`, 'Ethanol Ratio'];
                        if (name === 'y') return [`${Number(value).toFixed(2)}`, 'VOC Ratio'];
                        return [value, name];
                      }}
                      labelFormatter={(label: any, payload: any) => {
                        if (payload && payload[0]) {
                          const p = payload[0].payload;
                          const isOutlier = p.is_outlier ? ' (Outlier)' : '';
                          return `Scan #${p.scan_id}${isOutlier} | ${p.diagnosis || 'Unknown'}`;
                        }
                        return '';
                      }}
                    />
                    <ReferenceLine x={1} stroke="#3f3f46" strokeDasharray="3 3" />
                    <ReferenceLine y={1} stroke="#3f3f46" strokeDasharray="3 3" />
                    
                    {/* Render regular cluster points */}
                    <Scatter 
                      data={result.scan_coordinates.filter(c => !result.outliers.some(o => o.scan_id === c.scan_id))}
                      fill="#8884d8"
                      onClick={(data: any) => {
                        if (data && data.payload) {
                          handlePointClick(data.payload as ScanCoordinate);
                        }
                      }}
                      style={{ cursor: 'pointer' }}
                    >
                      {result.scan_coordinates
                        .filter(c => !result.outliers.some(o => o.scan_id === c.scan_id))
                        .map((coord, idx) => {
                          const colorIdx = coord.cluster_id % CLUSTER_COLORS.length;
                          return <Cell key={`cell-${idx}`} fill={CLUSTER_COLORS[colorIdx].hex} />;
                        })}
                    </Scatter>
                    
                    {/* Render outliers with distinct color */}
                    {result.outliers.length > 0 && (
                      <Scatter 
                        data={result.scan_coordinates
                          .filter(c => result.outliers.some(o => o.scan_id === c.scan_id))
                          .map(c => ({ ...c, is_outlier: true }))}
                        fill="#f59e0b"
                        onClick={(data: any) => {
                          if (data && data.payload) {
                            handlePointClick(data.payload as ScanCoordinate);
                          }
                        }}
                        style={{ cursor: 'pointer' }}
                      />
                    )}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
              
              <div className="mt-2 flex items-center justify-between text-[10px] text-zinc-500 font-mono">
                <span>X-axis: MQ-3/MQ-2 (higher = more fermentation signature)</span>
                <span>Y-axis: MQ-135/MQ-2 (higher = more VOC/bacterial signature)</span>
              </div>
              
              {/* Click hint */}
              <div className="mt-3 flex items-center gap-2 text-xs text-zinc-400 bg-zinc-900/30 rounded-lg px-3 py-2">
                <Info size={14} className="text-blue-400" />
                <span>Click any point to view detailed scan information</span>
              </div>
            </div>
          )}
          
          {/* XAI Insights */}
          {result && (
            <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl overflow-hidden">
              <button
                onClick={() => setShowXaiInsights(!showXaiInsights)}
                className="w-full p-4 flex items-center justify-between"
              >
                <div className="flex items-center gap-3">
                  <Brain size={18} weight="duotone" className="text-purple-400" />
                  <div className="text-left">
                    <span className="font-bold text-zinc-200">VOC XAI Insights</span>
                    <p className="text-xs text-zinc-500">Understanding your sensor signatures</p>
                  </div>
                </div>
                {showXaiInsights ? (
                  <ChevronUp size={16} className="text-zinc-500" />
                ) : (
                  <ChevronDown size={16} className="text-zinc-500" />
                )}
              </button>
              
              {showXaiInsights && (
                <div className="px-4 pb-4 space-y-4">
                  {/* Signature Guide */}
                  <div className="bg-zinc-900/50 rounded-lg p-3">
                    <h5 className="text-xs font-mono text-zinc-400 mb-3">VOC Signature Interpretation Guide</h5>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      <div className="flex items-start gap-2">
                        <div className="w-2 h-2 rounded-full bg-amber-500 mt-1.5 shrink-0" />
                        <div>
                          <p className="text-xs font-medium text-zinc-300">High MQ-3/MQ-2 (&gt;2.0)</p>
                          <p className="text-[10px] text-zinc-500">Indicates fermentation/rot signature. Elevated ethanol suggests anaerobic respiration, waterlogging, or rotting tissue.</p>
                        </div>
                      </div>
                      <div className="flex items-start gap-2">
                        <div className="w-2 h-2 rounded-full bg-emerald-500 mt-1.5 shrink-0" />
                        <div>
                          <p className="text-xs font-medium text-zinc-300">Low MQ-3/MQ-2 (&lt;1.0)</p>
                          <p className="text-[10px] text-zinc-500">Normal ethanol levels. Typical of healthy plants with normal aerobic respiration.</p>
                        </div>
                      </div>
                      <div className="flex items-start gap-2">
                        <div className="w-2 h-2 rounded-full bg-blue-500 mt-1.5 shrink-0" />
                        <div>
                          <p className="text-xs font-medium text-zinc-300">High MQ-135/MQ-2 (&gt;3.0)</p>
                          <p className="text-[10px] text-zinc-500">Bacterial stress or VOC anomaly. Elevated broad-spectrum volatiles from protein breakdown.</p>
                        </div>
                      </div>
                      <div className="flex items-start gap-2">
                        <div className="w-2 h-2 rounded-full bg-purple-500 mt-1.5 shrink-0" />
                        <div>
                          <p className="text-xs font-medium text-zinc-300">Balanced Ratios (≈1.0)</p>
                          <p className="text-[10px] text-zinc-500">Stable signature. Healthy baseline or consistent environmental conditions.</p>
                        </div>
                      </div>
                    </div>
                  </div>
                  
                  {/* Pattern Analysis */}
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
                    {result.clusters.map((cluster, idx) => {
                      const colors = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
                      const mq3Ratio = cluster.avg_mq3 / (cluster.avg_mq2 + 1);
                      const mq135Ratio = cluster.avg_mq135 / (cluster.avg_mq2 + 1);
                      
                      let signature = 'Balanced';
                      if (mq3Ratio > 2 && mq135Ratio < 2) signature = 'Fermentation-Heavy';
                      else if (mq3Ratio < 2 && mq135Ratio > 3) signature = 'Bacterial/VOC-Heavy';
                      else if (mq3Ratio > 2 && mq135Ratio > 3) signature = 'Severe Stress';
                      else if (mq3Ratio < 1 && mq135Ratio < 2) signature = 'Healthy/Stable';
                      
                      return (
                        <div key={cluster.cluster_id} className={cn("rounded-lg p-3 border", colors.bg, colors.border)}>
                          <div className="flex items-center gap-2 mb-2">
                            <div className={cn("w-2 h-2 rounded-full", colors.bar)} />
                            <span className={cn("text-xs font-bold", colors.text)}>Pattern {cluster.cluster_id + 1}</span>
                          </div>
                          <p className="text-sm text-zinc-200 mb-1">{signature} Signature</p>
                          <p className="text-[10px] text-zinc-400">
                            MQ-3/MQ-2: {mq3Ratio.toFixed(2)} | MQ-135/MQ-2: {mq135Ratio.toFixed(2)}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                  
                  {/* Key Findings */}
                  <div className="bg-purple-500/5 border border-purple-500/20 rounded-lg p-3">
                    <h5 className="text-xs font-mono text-purple-400 mb-2 flex items-center gap-1.5">
                      <Lightbulb size={10} />
                      Key Findings from Your Data
                    </h5>
                    <ul className="space-y-1.5">
                      {result.clusters.map((cluster) => {
                        const mq3Ratio = cluster.avg_mq3 / (cluster.avg_mq2 + 1);
                        const mq135Ratio = cluster.avg_mq135 / (cluster.avg_mq2 + 1);
                        
                        if (mq3Ratio > 2) {
                          return (
                            <li key={cluster.cluster_id} className="text-xs text-zinc-400 flex items-start gap-2">
                              <span className="text-amber-500">•</span>
                              Pattern {cluster.cluster_id + 1} shows fermentation signatures ({cluster.percentage}% of scans). Consider checking for waterlogging or root rot.
                            </li>
                          );
                        }
                        if (mq135Ratio > 3) {
                          return (
                            <li key={cluster.cluster_id} className="text-xs text-zinc-400 flex items-start gap-2">
                              <span className="text-blue-500">•</span>
                              Pattern {cluster.cluster_id + 1} shows elevated VOCs ({cluster.percentage}% of scans). Possible bacterial stress or infection.
                            </li>
                          );
                        }
                        return (
                          <li key={cluster.cluster_id} className="text-xs text-zinc-400 flex items-start gap-2">
                            <span className="text-emerald-500">•</span>
                            Pattern {cluster.cluster_id + 1} represents stable readings ({cluster.percentage}% of scans). Likely healthy baseline.
                          </li>
                        );
                      })}
                      {result.outliers.length > 0 && (
                        <li className="text-xs text-zinc-400 flex items-start gap-2">
                          <span className="text-purple-500">•</span>
                          {result.outliers.length} outlier scans detected. These may represent unusual conditions or sensor errors worth investigating.
                        </li>
                      )}
                    </ul>
                  </div>
                </div>
              )}
            </div>
          )}
          
          {/* Summary */}
          <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl p-4">
            <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-wider mb-3">Analysis Summary</h4>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <div className="bg-zinc-900/50 rounded-lg p-3">
                <div className="text-2xl font-bold text-zinc-100">{result.total_scans}</div>
                <div className="text-xs text-zinc-500 font-mono">Total Scans</div>
              </div>
              <div className="bg-zinc-900/50 rounded-lg p-3">
                <div className="text-2xl font-bold text-emerald-400">{result.n_clusters}</div>
                <div className="text-xs text-zinc-500 font-mono">Clusters Found</div>
              </div>
              <div className="bg-zinc-900/50 rounded-lg p-3">
                <div className="text-2xl font-bold text-amber-400">{result.outliers.length}</div>
                <div className="text-xs text-zinc-500 font-mono">Outliers</div>
              </div>
              <div className="bg-zinc-900/50 rounded-lg p-3">
                <div className="text-2xl font-bold text-purple-400">
                  {Object.keys(result.feature_importance).length}
                </div>
                <div className="text-xs text-zinc-500 font-mono">Features</div>
              </div>
            </div>
          </div>

          {/* Cluster Cards */}
          <div className="space-y-2">
            <h4 className="text-xs font-mono text-zinc-500 uppercase tracking-wider px-1">Discovered Patterns</h4>
            {result.clusters.map((cluster, idx) => {
              const colors = CLUSTER_COLORS[idx % CLUSTER_COLORS.length];
              const isExpanded = expandedClusters.has(cluster.cluster_id);
              
              return (
                <div
                  key={cluster.cluster_id}
                  className={cn(
                    "border rounded-xl overflow-hidden transition-all",
                    colors.bg,
                    colors.border
                  )}
                >
                  {/* Header */}
                  <button
                    onClick={() => toggleCluster(cluster.cluster_id)}
                    className="w-full p-4 flex items-center justify-between"
                  >
                    <div className="flex items-center gap-3">
                      <div className={cn("w-3 h-3 rounded-full", colors.bar)} />
                      <div className="text-left">
                        <div className="flex items-center gap-2">
                          <span className={cn("font-bold", colors.text)}>
                            Pattern {cluster.cluster_id + 1}
                          </span>
                          <span className="text-xs text-zinc-500 font-mono">
                            {cluster.size} scans ({cluster.percentage}%)
                          </span>
                        </div>
                        <div className="text-xs text-zinc-400 mt-0.5">
                          Dominant: {cluster.dominant_diagnosis || 'Unknown'}
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-3">
                      {/* Mini bar chart */}
                      <div className="hidden sm:flex items-end gap-1 h-8">
                        <div 
                          className={cn("w-3 rounded-t", colors.bar)}
                          style={{ height: `${Math.min(100, (cluster.avg_mq2 / 500) * 100)}%`, opacity: 0.6 }}
                        />
                        <div 
                          className={cn("w-3 rounded-t", colors.bar)}
                          style={{ height: `${Math.min(100, (cluster.avg_mq3 / 500) * 100)}%`, opacity: 0.8 }}
                        />
                        <div 
                          className={cn("w-3 rounded-t", colors.bar)}
                          style={{ height: `${Math.min(100, (cluster.avg_mq135 / 500) * 100)}%` }}
                        />
                      </div>
                      {isExpanded ? (
                        <ChevronUp size={16} className="text-zinc-500" />
                      ) : (
                        <ChevronDown size={16} className="text-zinc-500" />
                      )}
                    </div>
                  </button>
                  
                  {/* Expanded Content */}
                  {isExpanded && (
                    <div className="px-4 pb-4 space-y-4">
                      {/* Sensor Values */}
                      <div className="grid grid-cols-3 gap-2">
                        <div className="bg-black/20 rounded-lg p-2 text-center">
                          <div className="text-lg font-bold text-zinc-200">{cluster.avg_mq2.toFixed(0)}</div>
                          <div className="text-[10px] text-zinc-500 font-mono uppercase">MQ-2</div>
                        </div>
                        <div className="bg-black/20 rounded-lg p-2 text-center">
                          <div className="text-lg font-bold text-zinc-200">{cluster.avg_mq3.toFixed(0)}</div>
                          <div className="text-[10px] text-zinc-500 font-mono uppercase">MQ-3</div>
                        </div>
                        <div className="bg-black/20 rounded-lg p-2 text-center">
                          <div className="text-lg font-bold text-zinc-200">{cluster.avg_mq135.toFixed(0)}</div>
                          <div className="text-[10px] text-zinc-500 font-mono uppercase">MQ-135</div>
                        </div>
                      </div>
                      
                      {/* Ratios */}
                      <div className="flex items-center gap-4 text-xs font-mono text-zinc-400">
                        <span>MQ-3/MQ-2: <span className="text-zinc-200">{(cluster.avg_mq3 / (cluster.avg_mq2 + 1)).toFixed(2)}</span></span>
                        <span>MQ-135/MQ-2: <span className="text-zinc-200">{(cluster.avg_mq135 / (cluster.avg_mq2 + 1)).toFixed(2)}</span></span>
                      </div>
                      
                      {/* Diagnosis Breakdown */}
                      {Object.keys(cluster.diagnosis_breakdown).length > 1 && (
                        <div>
                          <h5 className="text-xs font-mono text-zinc-500 mb-2">Diagnosis Breakdown</h5>
                          <div className="flex flex-wrap gap-1.5">
                            {Object.entries(cluster.diagnosis_breakdown).map(([diag, count]) => (
                              <span
                                key={diag}
                                className="text-[10px] px-2 py-0.5 rounded-full bg-zinc-900/50 border border-zinc-700 text-zinc-400"
                              >
                                {diag}: {count}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}
                      
                      {/* Interpretation */}
                      <div>
                        <h5 className="text-xs font-mono text-zinc-500 mb-1">Analysis</h5>
                        <p className="text-sm text-zinc-300 leading-relaxed">{cluster.interpretation}</p>
                      </div>
                      
                      {/* Recommendations */}
                      {cluster.recommendations.length > 0 && (
                        <div>
                          <h5 className="text-xs font-mono text-zinc-500 mb-2 flex items-center gap-1.5">
                            <Lightbulb size={10} />
                            Recommendations
                          </h5>
                          <ul className="space-y-1">
                            {cluster.recommendations.map((rec, i) => (
                              <li key={i} className="text-xs text-zinc-400 flex items-start gap-2">
                                <span className="text-emerald-500 mt-0.5">•</span>
                                {rec}
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* Outliers */}
          {result.outliers.length > 0 && (
            <div className="bg-zinc-950/50 border border-zinc-800 rounded-xl overflow-hidden">
              <button
                onClick={() => setShowOutliers(!showOutliers)}
                className="w-full p-4 flex items-center justify-between"
              >
                <div className="flex items-center gap-3">
                  <AlertCircle size={16} className="text-amber-400" />
                  <span className="font-bold text-zinc-200">Outliers Detected</span>
                  <span className="text-xs text-zinc-500 font-mono">{result.outliers.length} unusual patterns</span>
                </div>
                {showOutliers ? (
                  <ChevronUp size={16} className="text-zinc-500" />
                ) : (
                  <ChevronDown size={16} className="text-zinc-500" />
                )}
              </button>
              
              {showOutliers && (
                <div className="px-4 pb-4 space-y-2">
                  {result.outliers.filter((o, idx, self) => 
                    idx === self.findIndex((t) => t.scan_id === o.scan_id)
                  ).map((outlier) => (
                    <div
                      key={outlier.scan_id}
                      className="bg-amber-500/5 border border-amber-500/20 rounded-lg p-3"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-sm text-zinc-300">Scan #{outlier.scan_id}</span>
                          <span className="text-[10px] px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-400">
                            {outlier.diagnosis}
                          </span>
                        </div>
                        <span className="text-xs font-mono text-amber-400">
                          Distance: {outlier.distance_from_center.toFixed(2)}
                        </span>
                      </div>
                      <div className="flex items-center gap-4 mt-2 text-xs font-mono text-zinc-500">
                        <span>MQ2: {outlier.mq2.toFixed(0)}</span>
                        <span>MQ3: {outlier.mq3.toFixed(0)}</span>
                        <span>MQ135: {outlier.mq135.toFixed(0)}</span>
                      </div>
                      <p className="text-xs text-amber-400/80 mt-1.5">{outlier.reason}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Empty State */}
      {!result && !isAnalyzing && !error && (
        <div className="bg-zinc-950/30 border border-dashed border-zinc-800 rounded-xl p-8 text-center">
          <Brain size={32} className="text-zinc-700 mx-auto mb-3" />
          <p className="text-sm text-zinc-500">Click &quot;Run Analysis&quot; to discover VOC patterns in your scans</p>
          <p className="text-xs text-zinc-600 mt-1 font-mono">
            Uses K-Means clustering on normalized sensor ratios
          </p>
        </div>
      )}
      
      {/* Scan Detail Modal */}
      {selectedScan && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70" onClick={closeScanDetail}>
          <div 
            className="bg-zinc-900 border border-zinc-700 rounded-2xl w-full max-w-lg max-h-[80vh] overflow-y-auto shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="p-4 border-b border-zinc-800 flex items-center justify-between sticky top-0 bg-zinc-900/95 backdrop-blur z-10">
              <div className="flex items-center gap-3">
                <Scan size={20} weight="duotone" className="text-blue-400" />
                <div>
                  <h3 className="font-bold text-zinc-100">Scan #{selectedScan.scan_id}</h3>
                  <p className="text-xs text-zinc-500 font-mono">
                    {selectedScan.diagnosis || 'Unknown diagnosis'}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                {onSelectForCsto && (
                  <button
                    onClick={() => {
                      onSelectForCsto(selectedScan.scan_id);
                      closeScanDetail();
                    }}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium transition-colors"
                  >
                    <Robot size={14} weight="duotone" />
                    Ask CSTO
                  </button>
                )}
                <button
                  onClick={closeScanDetail}
                  className="p-1.5 rounded-lg hover:bg-zinc-800 text-zinc-400 hover:text-zinc-200 transition-colors"
                >
                  <X size={18} />
                </button>
              </div>
            </div>
            
            {/* Modal Content */}
            <div className="p-4 space-y-4">
              {isLoadingScan ? (
                <div className="text-center py-8">
                  <RefreshCw size={24} className="text-zinc-600 mx-auto mb-2 animate-spin" />
                  <p className="text-sm text-zinc-500">Loading scan details...</p>
                </div>
              ) : scanDetail ? (
                <>
                  {/* Image */}
                  {(scanDetail.image_url || scanDetail.image_file) && (
                    <div className="rounded-lg overflow-hidden border border-zinc-800">
                      <img
                        src={scanDetail.image_url || `/media/${scanDetail.image_file}`}
                        alt={`Scan ${scanDetail.id}`}
                        className="w-full h-48 object-cover"
                      />
                    </div>
                  )}
                  
                  {/* VOC Ratios */}
                  <div className="bg-blue-500/5 border border-blue-500/20 rounded-lg p-3">
                    <h4 className="text-xs font-mono text-blue-400 mb-2">VOC Signature Ratios</h4>
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <p className="text-[10px] text-zinc-500">MQ-3/MQ-2 (Ethanol)</p>
                        <p className="text-lg font-mono font-bold text-zinc-200">
                          {(selectedScan.mq3 / (selectedScan.mq2 + 0.01)).toFixed(2)}
                        </p>
                      </div>
                      <div>
                        <p className="text-[10px] text-zinc-500">MQ-135/MQ-2 (VOCs)</p>
                        <p className="text-lg font-mono font-bold text-zinc-200">
                          {(selectedScan.mq135 / (selectedScan.mq2 + 0.01)).toFixed(2)}
                        </p>
                      </div>
                    </div>
                  </div>
                  
                  {/* Sensor Values */}
                  <div className="grid grid-cols-3 gap-2">
                    <div className="bg-zinc-950/50 rounded-lg p-3 text-center border border-zinc-800">
                      <p className="text-xl font-mono font-bold text-zinc-200">{Math.round(selectedScan.mq2)}</p>
                      <p className="text-[10px] text-zinc-500 uppercase">MQ-2</p>
                    </div>
                    <div className="bg-zinc-950/50 rounded-lg p-3 text-center border border-zinc-800">
                      <p className="text-xl font-mono font-bold text-zinc-200">{Math.round(selectedScan.mq3)}</p>
                      <p className="text-[10px] text-zinc-500 uppercase">MQ-3</p>
                    </div>
                    <div className="bg-zinc-950/50 rounded-lg p-3 text-center border border-zinc-800">
                      <p className="text-xl font-mono font-bold text-zinc-200">{Math.round(selectedScan.mq135)}</p>
                      <p className="text-[10px] text-zinc-500 uppercase">MQ-135</p>
                    </div>
                  </div>
                  
                  {/* Environmental */}
                  {(scanDetail.temperature != null || scanDetail.humidity != null) && (
                    <div className="flex items-center gap-4 text-xs font-mono text-zinc-400">
                      {scanDetail.temperature != null && (
                        <span className="inline-flex items-center gap-1.5">
                          <Thermometer size={12} weight="duotone" className="text-orange-400" />
                          {scanDetail.temperature.toFixed(1)}°C
                        </span>
                      )}
                      {scanDetail.humidity != null && (
                        <span className="inline-flex items-center gap-1.5">
                          <Drop size={12} weight="duotone" className="text-blue-400" />
                          {scanDetail.humidity.toFixed(0)}%
                        </span>
                      )}
                      {scanDetail.pressure != null && (
                        <span className="inline-flex items-center gap-1.5">
                          <Gauge size={12} weight="duotone" className="text-emerald-400" />
                          {scanDetail.pressure.toFixed(0)} hPa
                        </span>
                      )}
                    </div>
                  )}
                  
                  {/* Metadata */}
                  {(scanDetail.project_name || scanDetail.location_name || scanDetail.crop_label) && (
                    <div className="flex flex-wrap items-center gap-2">
                      {scanDetail.project_name && (
                        <span className="inline-flex items-center gap-1.5 text-[10px] font-mono text-zinc-400 bg-zinc-950/50 rounded px-2 py-1 border border-zinc-800">
                          <Folder size={10} weight="duotone" />{scanDetail.project_name}
                        </span>
                      )}
                      {scanDetail.location_name && (
                        <span className="inline-flex items-center gap-1.5 text-[10px] font-mono text-zinc-400 bg-zinc-950/50 rounded px-2 py-1 border border-zinc-800">
                          <MapPin size={10} weight="duotone" />{scanDetail.location_name}
                        </span>
                      )}
                      {scanDetail.crop_label && (
                        <span className="inline-flex items-center gap-1.5 text-[10px] font-mono text-zinc-400 bg-zinc-950/50 rounded px-2 py-1 border border-zinc-800">
                          <Plant size={10} weight="duotone" />{scanDetail.crop_label}
                        </span>
                      )}
                      {scanDetail.reading_context && (
                        <span className="inline-flex items-center gap-1.5 text-[10px] font-mono text-zinc-400 bg-zinc-950/50 rounded px-2 py-1 border border-zinc-800">
                          <Notebook size={10} weight="duotone" />{scanDetail.reading_context.replace(/_/g, ' ')}
                        </span>
                      )}
                    </div>
                  )}
                  
                  {/* Timestamp */}
                  <p className="text-[10px] text-zinc-500 font-mono">
                    Scanned: {formatKlDateTime(scanDetail.timestamp)}
                  </p>
                  
                  {/* Cluster Info */}
                  {result && (
                    <div className="bg-zinc-950/50 rounded-lg p-3 border border-zinc-800">
                      <p className="text-xs text-zinc-400">
                        Belongs to <span className="text-zinc-200 font-medium">Pattern {selectedScan.cluster_id + 1}</span>
                      </p>
                      <p className="text-[10px] text-zinc-500 mt-1">
                        This scan was grouped with similar VOC signatures based on MQ-3/MQ-2 and MQ-135/MQ-2 ratios.
                      </p>
                    </div>
                  )}
                </>
              ) : (
                <div className="text-center py-8">
                  <p className="text-sm text-zinc-500">Failed to load scan details</p>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
