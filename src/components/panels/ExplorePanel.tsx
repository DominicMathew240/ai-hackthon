import React, { useState, useEffect, useCallback } from 'react';
import { motion } from 'motion/react';
import { Activity, MapPin, Grid3X3, Shield, FileText, Clock, Gauge } from 'lucide-react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { cn, formatKlDateTime, getDiagnosisTone } from '../../lib/utils';
import { DIAG_COLORS } from '../../types';
import { loadReplayCache, fetchTimeseries } from '../../lib/playback';
import { VocClustering } from '../explore/VocClustering';

export function ExplorePanel({ backendOnline, onSelectForCsto }: { backendOnline: boolean; onSelectForCsto?: (scanId: number) => void }) {
  // ── All hooks must be declared before any conditional returns ──
  const [stats, setStats] = useState<any>(null);
  const [correlations, setCorrelations] = useState<any>(null);
  const [anomalies, setAnomalies] = useState<any>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [activeSection, setActiveSection] = useState<'overview' | 'trends' | 'insights' | 'sensors' | 'anomalies' | 'clustering'>('overview');
  const [datasetScope, setDatasetScope] = useState<'reviewed_db' | 'training_ready'>('reviewed_db');

  // Replay / Timeseries view state (moved to top)
  const [replayView, setReplayView] = useState<'timeseries' | 'replay'>('timeseries');
  const [replayData, setReplayData] = useState<any[] | null>(null);
  const [timeseriesData, setTimeseriesData] = useState<any[] | null>(null);
  const [isLoadingTimeseries, setIsLoadingTimeseries] = useState(false);

  const loadReplayFromCache = useCallback(() => {
    setReplayData(loadReplayCache());
  }, []);

  const loadTimeseries = useCallback(async () => {
    setIsLoadingTimeseries(true);
    try {
      const data = await fetchTimeseries(backendOnline);
      setTimeseriesData(data);
    } catch (err) {
      console.error('Failed to load timeseries', err);
      setTimeseriesData([]);
    } finally {
      setIsLoadingTimeseries(false);
    }
  }, [backendOnline]);

  // Load cached replay & timeseries on mount/when backend toggles
  useEffect(() => {
    loadReplayFromCache();
    loadTimeseries();
  }, [loadReplayFromCache, loadTimeseries]);

  const fetchData = useCallback(async () => {
    if (!backendOnline) return;
    setIsLoading(true);
    try {
      const params = new URLSearchParams({ dataset_scope: datasetScope });
      const [statsRes, corrRes, anomRes] = await Promise.all([
        fetch(`/api/scans/stats?${params.toString()}`),
        fetch(`/api/scans/correlations?${params.toString()}`),
        fetch(`/api/scans/anomalies?${params.toString()}`),
      ]);
      if (statsRes.ok) setStats(await statsRes.json());
      if (corrRes.ok) setCorrelations(await corrRes.json());
      if (anomRes.ok) setAnomalies(await anomRes.json());
    } catch (err) {
      console.error('Failed to fetch explore data', err);
    } finally {
      setIsLoading(false);
    }
  }, [backendOnline, datasetScope]);

  useEffect(() => { fetchData(); }, [fetchData]);

  // ── Conditional renders after all hooks ──
  if (!backendOnline) {
    return (
      <main className="max-w-5xl mx-auto p-4 py-6">
        <div className="p-6 bg-amber-500/10 border border-amber-500/20 rounded-2xl text-amber-400 text-sm font-mono text-center">
          Backend offline — run <code className="bg-zinc-800 px-1 rounded">npm run server</code> to explore your data.
        </div>
      </main>
    );
  }

  if (isLoading || !stats) {
    return (
      <main className="max-w-5xl mx-auto p-4 py-6">
        <div className="flex items-center justify-center py-16">
          <div className="flex items-center gap-3 text-zinc-500 font-mono text-sm">
            <Activity className="w-5 h-5 animate-spin" />
            Loading your data insights…
          </div>
        </div>
      </main>
    );
  }

  const total = stats.total || 0;
  const diagDist = stats.diagnosis_distribution || {};
  const healthyCount = diagDist['Healthy'] || 0;
  const diseasedCount = total - healthyCount;
  const healthyPct = total > 0 ? Math.round((healthyCount / total) * 100) : 0;
  const diseasedPct = total > 0 ? Math.round((diseasedCount / total) * 100) : 0;

  const riskLevel = diseasedPct >= 40 ? 'high' : diseasedPct >= 15 ? 'medium' : 'low';
  const riskColors = {
    high: 'bg-rose-500/15 border-rose-500/30 text-rose-400',
    medium: 'bg-amber-500/15 border-amber-500/30 text-amber-400',
    low: 'bg-emerald-500/15 border-emerald-500/30 text-emerald-400',
  };
  const riskLabel = { high: 'High Risk', medium: 'Moderate', low: 'All Clear' };
  const riskIcon = { high: '🔴', medium: '🟡', low: '🟢' };

  const donutData = Object.entries(diagDist).map(([name, count]) => ({
    name: name.replace(/_/g, ' '),
    value: count as number,
    fill: DIAG_COLORS[name] || '#6b7280',
  }));

  const scansPerDay = stats.scans_per_day || [];
  const corrMatrix = correlations?.correlation_matrix || {};
  const corrPoints = correlations?.points || [];
  const scatterData = corrPoints.map((p: any) => ({ ...p, fill: DIAG_COLORS[p.diagnosis] || '#6b7280' }));
  const anomalyList = anomalies?.anomalies || [];
  const smartInsights = anomalies?.insights || [];
  const hotZones = anomalies?.hot_zones || [];
  const sensorStats = anomalies?.sensor_stats || {};

  const navItems: { key: typeof activeSection; label: string; icon: string }[] = [
    { key: 'overview', label: 'Overview', icon: '📊' },
    { key: 'trends', label: 'Trends', icon: '📈' },
    { key: 'insights', label: 'Smart Insights', icon: '🔍' },
    { key: 'sensors', label: 'Sensor Patterns', icon: '📉' },
    { key: 'clustering', label: 'VOC Clustering', icon: '🧠' },
    { key: 'anomalies', label: 'Anomalies', icon: '⚡' },
  ];

  return (
    <main className="max-w-5xl mx-auto p-4 py-6">
      {/* Section Navigation */}
      <div className="flex gap-2 mb-6 overflow-x-auto pb-2">
        {navItems.map(item => (
          <button
            key={item.key}
            onClick={() => setActiveSection(item.key)}
            className={cn(
              "flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-mono uppercase tracking-wider border transition-all whitespace-nowrap",
              activeSection === item.key
                ? "bg-emerald-500/15 border-emerald-500/30 text-emerald-400 shadow-lg shadow-emerald-500/10"
                : "bg-zinc-900/50 border-zinc-800 text-zinc-500 hover:text-zinc-300 hover:border-zinc-600"
            )}
          >
            <span>{item.icon}</span> {item.label}
          </button>
        ))}
        <div className="ml-auto flex items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-900/40 px-2 py-1">
          {[
            { key: 'reviewed_db' as const, label: 'Reviewed DB' },
            { key: 'training_ready' as const, label: 'Training Ready' },
          ].map(option => (
            <button
              key={option.key}
              onClick={() => setDatasetScope(option.key)}
              className={cn(
                'rounded-lg px-3 py-1.5 text-[10px] font-mono uppercase tracking-wider transition-colors',
                datasetScope === option.key
                  ? 'bg-emerald-500/15 text-emerald-400'
                  : 'text-zinc-500 hover:text-zinc-300'
              )}
              data-testid={`explore-dataset-scope-${option.key}`}
            >
              {option.label}
            </button>
          ))}
        </div>
        <button onClick={fetchData} className="ml-auto px-3 py-2 rounded-xl text-xs font-mono text-zinc-500 border border-zinc-800 hover:text-zinc-300 hover:border-zinc-600 transition-colors">↻ Refresh</button>
      </div>

      {total === 0 && (
        <div className="p-8 bg-zinc-900/50 border border-zinc-800 rounded-2xl text-center">
          <div className="text-4xl mb-4">🌱</div>
          <h3 className="text-lg font-bold text-zinc-200 mb-2">No Data In Current Scope</h3>
          <p className="text-sm text-zinc-500 font-mono max-w-md mx-auto">
            {datasetScope === 'reviewed_db'
              ? 'No reviewed scans match the current scope yet. Approve, modify, or reject scans in Label Review, or switch to Training Ready.'
              : 'No training-ready scans match the current scope yet. Validate reviews or keep legacy manual labels to build the training set.'}
          </p>
        </div>
      )}

      {total > 0 && activeSection === 'overview' && (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          {/* Risk Badge */}
          <div className={cn("mb-6 p-4 rounded-2xl border flex items-center gap-4", riskColors[riskLevel])}>
            <span className="text-2xl">{riskIcon[riskLevel]}</span>
            <div>
              <div className="text-sm font-bold uppercase tracking-wide">{riskLabel[riskLevel]}</div>
              <div className="text-xs opacity-80 mt-0.5">
                {riskLevel === 'low' && `${healthyPct}% of your scans are healthy — excellent specimen conditions!`}
                {riskLevel === 'medium' && `${diseasedPct}% of scans show potential issues — monitor closely.`}
                {riskLevel === 'high' && `${diseasedPct}% of scans indicate anomalies — action recommended.`}
              </div>
            </div>
          </div>

          {/* Big Metric Cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
            <motion.div initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ delay: 0.05 }} className="bg-zinc-900/60 border border-zinc-800 rounded-2xl p-5 text-center">
              <div className="text-3xl font-bold text-zinc-100 tabular-nums">{total}</div>
              <div className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mt-2">Total Scans</div>
            </motion.div>
            <motion.div initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ delay: 0.1 }} className="bg-emerald-500/8 border border-emerald-500/20 rounded-2xl p-5 text-center">
              <div className="text-3xl font-bold text-emerald-400 tabular-nums">{healthyPct}%</div>
              <div className="text-[10px] font-mono text-emerald-500/70 uppercase tracking-widest mt-2">Healthy</div>
            </motion.div>
            <motion.div initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ delay: 0.15 }} className="bg-rose-500/8 border border-rose-500/20 rounded-2xl p-5 text-center">
              <div className="text-3xl font-bold text-rose-400 tabular-nums">{diseasedPct}%</div>
              <div className="text-[10px] font-mono text-rose-500/70 uppercase tracking-widest mt-2">Issues Detected</div>
            </motion.div>
            <motion.div initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ delay: 0.2 }} className="bg-zinc-900/60 border border-zinc-800 rounded-2xl p-5 text-center">
              <div className="text-3xl font-bold text-amber-400 tabular-nums">{stats.unlabeled}</div>
              <div className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mt-2">Need Labeling</div>
            </motion.div>
          </div>

          <div className="mb-6 grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-4">
              <div className="text-[10px] font-mono uppercase tracking-widest text-zinc-500">Scope</div>
              <div className="mt-2 text-sm font-semibold text-zinc-200">
                {datasetScope === 'reviewed_db' ? 'Reviewed DB' : 'Training Ready'}
              </div>
              <p className="mt-2 text-xs font-mono text-zinc-500">
                {datasetScope === 'reviewed_db'
                  ? 'Includes approved, modified, and rejected reviewed scans.'
                  : 'Includes validated reviewed data plus legacy manual labels. Rejected data stays out.'}
              </p>
            </div>
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-4">
              <div className="text-[10px] font-mono uppercase tracking-widest text-zinc-500">Rejected Visible</div>
              <div className="mt-2 text-2xl font-bold text-rose-400 tabular-nums">
                {stats?.dataset_summary?.rejected_total ?? 0}
              </div>
              <p className="mt-2 text-xs font-mono text-zinc-500">
                Rejected rows are visible in reviewed exploration but excluded from training.
              </p>
            </div>
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-4">
              <div className="text-[10px] font-mono uppercase tracking-widest text-zinc-500">Training Ready</div>
              <div className="mt-2 text-2xl font-bold text-emerald-400 tabular-nums">
                {stats?.dataset_summary?.training_ready_total ?? 0}
              </div>
              <p className="mt-2 text-xs font-mono text-zinc-500">
                These samples are eligible for model retraining.
              </p>
            </div>
          </div>

          {/* Diagnosis Distribution + Data Sources */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
              <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
                <Grid3X3 className="w-4 h-4" /> Diagnosis Breakdown
              </h3>
              <div className="h-52" style={{ height: 208, minHeight: 208 }}>
                    <ResponsiveContainer width="100%" height="100%" debounce={50}>
                      <LineChart data={donutData} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
                    <XAxis dataKey="name" stroke="#52525b" fontSize={10} angle={-20} textAnchor="end" height={50} />
                    <YAxis stroke="#52525b" fontSize={10} />
                    <Tooltip contentStyle={{ backgroundColor: '#09090b', borderColor: '#27272a', borderRadius: '8px', fontSize: '12px' }} />
                    <Line type="monotone" dataKey="value" stroke="#10b981" strokeWidth={2} dot={{ r: 6, fill: '#10b981' }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div className="mt-4 flex flex-wrap gap-3">
                {donutData.map((d: any) => (
                  <div key={d.name} className="flex items-center gap-1.5">
                    <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: d.fill }} />
                    <span className="text-[10px] font-mono text-zinc-400">{d.name}: {d.value}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
              <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
                <Shield className="w-4 h-4" /> Data Sources
              </h3>
              <div className="space-y-3 mb-6">
                {Object.entries(stats.source_distribution || {}).map(([src, count]) => {
                  const pct = total > 0 ? Math.round((count as number) / total * 100) : 0;
                  return (
                    <div key={src}>
                      <div className="flex justify-between items-center mb-1">
                        <span className="text-xs font-mono text-zinc-400 uppercase">{src}</span>
                        <span className="text-xs font-mono text-zinc-300">{count as number} ({pct}%)</span>
                      </div>
                      <div className="h-2 bg-zinc-900 rounded-full overflow-hidden border border-zinc-800">
                        <motion.div initial={{ width: 0 }} animate={{ width: `${pct}%` }} transition={{ duration: 0.8, ease: 'easeOut' }} className={cn("h-full rounded-full", src === 'wifi' ? 'bg-emerald-500' : src === 'usb' ? 'bg-blue-500' : 'bg-zinc-600')} />
                      </div>
                    </div>
                  );
                })}
              </div>
              <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3 flex items-center gap-2 mt-6">
                <FileText className="w-4 h-4" /> Label Status
              </h3>
              <div className="grid grid-cols-2 gap-3">
                <div className="bg-emerald-500/8 border border-emerald-500/20 rounded-xl p-3 text-center">
                  <div className="text-lg font-bold text-emerald-400 tabular-nums">{stats.labeled}</div>
                  <div className="text-[9px] font-mono text-emerald-500/70 uppercase">Labeled</div>
                </div>
                <div className="bg-amber-500/8 border border-amber-500/20 rounded-xl p-3 text-center">
                  <div className="text-lg font-bold text-amber-400 tabular-nums">{stats.unlabeled}</div>
                  <div className="text-[9px] font-mono text-amber-500/70 uppercase">Unlabeled</div>
                </div>
              </div>
            </div>
          </div>

          {/* Projects & Locations */}
          {(stats.projects?.length > 0 || stats.locations?.length > 0) && (
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
              <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3 flex items-center gap-2">
                <MapPin className="w-4 h-4" /> Coverage
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {stats.projects?.length > 0 && (
                  <div>
                    <div className="text-[10px] font-mono text-zinc-500 uppercase mb-2">Projects ({stats.projects.length})</div>
                    <div className="flex flex-wrap gap-2">
                      {stats.projects.map((p: string) => (
                        <span key={p} className="text-xs font-mono px-2.5 py-1 bg-zinc-800 rounded-lg text-zinc-300 border border-zinc-700">{p}</span>
                      ))}
                    </div>
                  </div>
                )}
                {stats.locations?.length > 0 && (
                  <div>
                    <div className="text-[10px] font-mono text-zinc-500 uppercase mb-2">Locations ({stats.locations.length})</div>
                    <div className="flex flex-wrap gap-2">
                      {stats.locations.map((l: string) => (
                        <span key={l} className="text-xs font-mono px-2.5 py-1 bg-zinc-800 rounded-lg text-zinc-300 border border-zinc-700">{l}</span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </motion.div>
      )}

      {total > 0 && activeSection === 'trends' && (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 mb-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              <Clock className="w-4 h-4" /> Scan Activity Over Time
            </h3>
            {scansPerDay.length > 0 ? (
              <div className="h-56" style={{ height: 224, minHeight: 224 }}>
                <ResponsiveContainer width="100%" height="100%" debounce={50}>
                  <LineChart data={scansPerDay} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
                    <XAxis dataKey="date" stroke="#52525b" fontSize={10} angle={-30} textAnchor="end" height={55} tickFormatter={(v) => v.slice(5)} />
                    <YAxis stroke="#52525b" fontSize={10} allowDecimals={false} />
                    <Tooltip contentStyle={{ backgroundColor: '#09090b', borderColor: '#27272a', borderRadius: '8px', fontSize: '12px' }} />
                    <Line type="monotone" dataKey="count" name="Scans" stroke="#10b981" strokeWidth={2.5} dot={{ r: 4, fill: '#10b981' }} activeDot={{ r: 6, stroke: '#10b981', strokeWidth: 2 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="text-center py-8 text-zinc-600 text-sm font-mono">No timeline data available.</div>
            )}
          </div>

          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              <Activity className="w-4 h-4" /> Average Sensor Readings by Diagnosis
            </h3>
            {Object.keys(stats.avg_sensors_by_diagnosis || {}).length > 0 ? (
              <div className="h-56" style={{ height: 224, minHeight: 224 }}>
                <ResponsiveContainer width="100%" height="100%" debounce={50}>
                  <LineChart
                    data={Object.entries(stats.avg_sensors_by_diagnosis).map(([name, vals]: [string, any]) => ({
                      name: name.replace(/_/g, ' ').substring(0, 20),
                      mq2: vals.mq2, mq3: vals.mq3, mq135: vals.mq135, count: vals.count,
                    }))}
                    margin={{ top: 5, right: 10, left: -15, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
                    <XAxis dataKey="name" stroke="#52525b" fontSize={10} />
                    <YAxis stroke="#52525b" fontSize={10} />
                    <Tooltip contentStyle={{ backgroundColor: '#09090b', borderColor: '#27272a', borderRadius: '8px', fontSize: '12px' }} />
                    <Legend wrapperStyle={{ fontSize: '10px', paddingTop: '10px' }} />
                    <Line type="monotone" dataKey="mq2" name="MQ-2 Avg" stroke="#a855f7" strokeWidth={2} dot={{ r: 5, fill: '#a855f7' }} />
                    <Line type="monotone" dataKey="mq3" name="MQ-3 Avg" stroke="#f43f5e" strokeWidth={2} dot={{ r: 5, fill: '#f43f5e' }} />
                    <Line type="monotone" dataKey="mq135" name="MQ-135 Avg" stroke="#f59e0b" strokeWidth={2} dot={{ r: 5, fill: '#f59e0b' }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="text-center py-8 text-zinc-600 text-sm font-mono">Not enough data.</div>
            )}
          </div>
        </motion.div>
      )}

      {total > 0 && activeSection === 'insights' && (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 mb-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              🔍 What You Should Know
            </h3>
            {smartInsights.length > 0 ? (
              <div className="space-y-3">
                {smartInsights.map((insight: string, i: number) => {
                  const isWarning = insight.includes('⚠') || insight.includes('increasing') || insight.includes('Hot zone');
                  const isGood = insight.includes('✓') || insight.includes('decreasing');
                  return (
                    <motion.div key={i} initial={{ opacity: 0, x: -12 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.08 }}
                      className={cn("p-4 rounded-xl border flex items-start gap-3",
                        isWarning ? "bg-amber-500/8 border-amber-500/20" : isGood ? "bg-emerald-500/8 border-emerald-500/20" : "bg-zinc-900/80 border-zinc-800"
                      )}
                    >
                      <span className="text-lg mt-0.5">{isWarning ? '⚠️' : isGood ? '✅' : '💡'}</span>
                      <p className={cn("text-sm leading-relaxed", isWarning ? "text-amber-300" : isGood ? "text-emerald-300" : "text-zinc-300")}>{insight}</p>
                    </motion.div>
                  );
                })}
              </div>
            ) : (
              <div className="text-center py-8">
                <div className="text-3xl mb-3">👍</div>
                <p className="text-sm text-zinc-500 font-mono">No specific insights yet. Run more scans to get personalized recommendations.</p>
              </div>
            )}
          </div>

          {hotZones.length > 0 && (
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 mb-6">
              <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
                🔥 Hot Zones — Locations Needing Attention
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {hotZones.map((hz: any, i: number) => (
                  <div key={i} className="bg-rose-500/8 border border-rose-500/20 rounded-xl p-4 flex items-center gap-4">
                    <div className="w-12 h-12 rounded-full bg-rose-500/15 flex items-center justify-center shrink-0">
                      <MapPin className="w-5 h-5 text-rose-400" />
                    </div>
                    <div>
                      <div className="text-sm font-bold text-rose-300">{hz.location}</div>
                      <div className="text-xs text-rose-400/80 font-mono">{hz.disease_rate}% disease rate · {hz.total_scans} scans</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              🗺️ How to Use This Data
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="bg-zinc-950/60 border border-zinc-800 rounded-xl p-4">
                <div className="text-lg mb-2">1️⃣</div>
                <div className="text-xs font-bold text-zinc-200 mb-1">Check Overview</div>
                <p className="text-[11px] text-zinc-500 leading-relaxed">Start by looking at your overall health percentage. Green means good, red means attention needed.</p>
              </div>
              <div className="bg-zinc-950/60 border border-zinc-800 rounded-xl p-4">
                <div className="text-lg mb-2">2️⃣</div>
                <div className="text-xs font-bold text-zinc-200 mb-1">Watch Trends</div>
                <p className="text-[11px] text-zinc-500 leading-relaxed">Check if problems are increasing or decreasing over time. Rising numbers need quick response.</p>
              </div>
              <div className="bg-zinc-950/60 border border-zinc-800 rounded-xl p-4">
                <div className="text-lg mb-2">3️⃣</div>
                <div className="text-xs font-bold text-zinc-200 mb-1">Act on Anomalies</div>
                <p className="text-[11px] text-zinc-500 leading-relaxed">Unusual readings are flagged automatically. Investigate these first — they might reveal hidden issues.</p>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {total > 0 && activeSection === 'sensors' && (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 mb-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              <Gauge className="w-4 h-4" /> Sensor Statistics
            </h3>
            <div className="grid grid-cols-3 gap-4">
              {(['mq2', 'mq3', 'mq135'] as const).map((sensor) => {
                const s = sensorStats[sensor] || { mean: 0, std: 0 };
                const colors = { mq2: 'text-purple-400', mq3: 'text-rose-400', mq135: 'text-amber-400' };
                const labels = { mq2: 'MQ-2 (Gas)', mq3: 'MQ-3 (Ethanol)', mq135: 'MQ-135 (VOC)' };
                return (
                  <div key={sensor} className="bg-zinc-950/60 border border-zinc-800 rounded-xl p-4 text-center">
                    <div className={cn("text-xl font-bold tabular-nums", colors[sensor])}>{s.mean.toFixed(1)}</div>
                    <div className="text-[10px] font-mono text-zinc-500 uppercase mt-1">{labels[sensor]}</div>
                    <div className="text-[9px] font-mono text-zinc-600 mt-0.5">σ = {s.std.toFixed(1)}</div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 mb-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              <Grid3X3 className="w-4 h-4" /> Sensor Correlations
            </h3>
            <p className="text-[11px] text-zinc-500 mb-4">Values close to 1.0 mean sensors move together; close to 0 means independent; negative means they move opposite.</p>
            <div className="grid grid-cols-3 gap-2 max-w-md">
              {[
                { label: 'MQ2 ↔ MQ3', key: 'mq2_mq3' },
                { label: 'MQ2 ↔ MQ135', key: 'mq2_mq135' },
                { label: 'MQ3 ↔ MQ135', key: 'mq3_mq135' },
              ].map(({ label, key }) => {
                const val = corrMatrix[key] ?? 0;
                const absVal = Math.abs(val);
                const bg = absVal > 0.7 ? 'bg-emerald-500/20 border-emerald-500/30' : absVal > 0.4 ? 'bg-amber-500/15 border-amber-500/25' : 'bg-zinc-900/80 border-zinc-800';
                return (
                  <div key={key} className={cn("rounded-xl p-3 border text-center", bg)}>
                    <div className="text-lg font-bold text-zinc-100 tabular-nums">{val.toFixed(2)}</div>
                    <div className="text-[9px] font-mono text-zinc-500 mt-1">{label}</div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              <Activity className="w-4 h-4" /> MQ-2 vs MQ-3 (colored by diagnosis)
            </h3>
            {scatterData.length > 0 ? (
              <div className="h-64" style={{ height: 256, minHeight: 256 }}>
                <ResponsiveContainer width="100%" height="100%" debounce={50}>
                  <LineChart data={scatterData.slice(0, 200)} margin={{ top: 5, right: 10, left: -15, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                    <XAxis dataKey="mq2" name="MQ-2" stroke="#52525b" fontSize={10} label={{ value: 'MQ-2', position: 'insideBottom', offset: -5, style: { fontSize: '10px', fill: '#71717a' } }} />
                    <YAxis dataKey="mq3" name="MQ-3" stroke="#52525b" fontSize={10} label={{ value: 'MQ-3', angle: -90, position: 'insideLeft', offset: 15, style: { fontSize: '10px', fill: '#71717a' } }} />
                    <Tooltip contentStyle={{ backgroundColor: '#09090b', borderColor: '#27272a', borderRadius: '8px', fontSize: '11px' }} formatter={(val: any, name: string) => [typeof val === 'number' ? val.toFixed(1) : val, name]} />
                    <Line type="monotone" dataKey="mq3" stroke="#a855f7" strokeWidth={0} dot={{ r: 3, fill: '#a855f7', strokeWidth: 0 }} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="text-center py-8 text-zinc-600 text-sm font-mono">Not enough data for scatter plot.</div>
            )}
            <div className="mt-4 flex flex-wrap gap-3">
              {Object.entries(DIAG_COLORS).filter(([k]) => !k.includes('_')).map(([name, color]) => (
                <div key={name} className="flex items-center gap-1.5">
                  <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color as string }} />
                  <span className="text-[10px] font-mono text-zinc-400">{name}</span>
                </div>
              ))}
            </div>
          </div>
          {/* Replay / Time-series viewer */}
          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest flex items-center gap-2">
                <Clock className="w-4 h-4" /> Replay / Time-series
              </h3>
              <div className="flex items-center gap-2">
                <button onClick={() => { setReplayView('timeseries'); loadTimeseries(); }} className={cn("text-xs font-mono px-3 py-1 rounded-lg border", replayView === 'timeseries' ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-300' : 'bg-zinc-900/40 border-zinc-800 text-zinc-300')}>Time series</button>
                <button onClick={() => { setReplayView('replay'); loadReplayFromCache(); }} className={cn("text-xs font-mono px-3 py-1 rounded-lg border", replayView === 'replay' ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-300' : 'bg-zinc-900/40 border-zinc-800 text-zinc-300')}>Replay cache</button>
                <button onClick={() => { loadReplayFromCache(); loadTimeseries(); }} className="text-xs font-mono px-3 py-1 rounded-lg border bg-zinc-900/30 border-zinc-800 text-zinc-300">Refresh</button>
              </div>
            </div>

            {replayView === 'timeseries' ? (
              <div>
                {isLoadingTimeseries ? (
                  <div className="text-center py-8 text-zinc-500 font-mono">Loading time series…</div>
                ) : (timeseriesData && timeseriesData.length > 0 ? (
                  <div className="h-64" style={{ height: 256, minHeight: 256 }}>
                    <ResponsiveContainer width="100%" height="100%" debounce={50}>
                      <LineChart data={timeseriesData.slice(-2000)} margin={{ top: 5, right: 10, left: -15, bottom: 20 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                        <XAxis dataKey="time" stroke="#52525b" fontSize={10} tick={{ fontSize: 10 }} interval={'preserveStartEnd'} />
                        <YAxis stroke="#52525b" fontSize={10} />
                        <Tooltip contentStyle={{ backgroundColor: '#09090b', borderColor: '#27272a', borderRadius: '8px', fontSize: '12px' }} />
                        <Legend wrapperStyle={{ fontSize: '10px' }} />
                        <Line type="monotone" dataKey="mq2" name="MQ-2" stroke="#a855f7" strokeWidth={2} dot={false} isAnimationActive={false} />
                        <Line type="monotone" dataKey="mq3" name="MQ-3" stroke="#f43f5e" strokeWidth={2} dot={false} isAnimationActive={false} />
                        <Line type="monotone" dataKey="mq135" name="MQ-135" stroke="#f59e0b" strokeWidth={2} dot={false} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="text-center py-8 text-zinc-600 text-sm font-mono">No time-series data available.</div>
                ))}
              </div>
            ) : (
              <div className="max-h-56 overflow-y-auto font-mono text-xs text-zinc-300 bg-zinc-900/30 border border-zinc-800 rounded p-3">
                {replayData && replayData.length > 0 ? (
                  replayData.slice(-500).reverse().map((r: any, i: number) => (
                    <div key={i} className="mb-2">
                      <div className="text-[11px] text-zinc-400">{r.time ?? r.timestamp ?? '(no time)'}</div>
                      <div>MQ2: {Number(r.mq2 ?? r.mq_2 ?? 0).toFixed(1)} · MQ3: {Number(r.mq3 ?? r.mq_3 ?? 0).toFixed(1)} · MQ135: {Number(r.mq135 ?? r.mq_135 ?? 0).toFixed(1)}</div>
                    </div>
                  ))
                ) : (
                  <div className="text-center py-4 text-zinc-500">No cached replay available.</div>
                )}
              </div>
            )}
          </div>
        </motion.div>
      )}

      {total > 0 && activeSection === 'clustering' && (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          <VocClustering backendOnline={backendOnline} onSelectForCsto={onSelectForCsto} datasetScope={datasetScope} />
        </motion.div>
      )}

      {total > 0 && activeSection === 'anomalies' && (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }}>
          <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6">
            <h3 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-4 flex items-center gap-2">
              ⚡ Unusual Readings
            </h3>
            <p className="text-[11px] text-zinc-500 mb-4">These scans have sensor values that differ significantly from the average. They may indicate real problems or sensor noise.</p>
            {anomalyList.length === 0 ? (
              <div className="text-center py-8">
                <div className="text-3xl mb-3">✨</div>
                <p className="text-sm text-zinc-500 font-mono">No anomalies detected — your readings are consistent.</p>
              </div>
            ) : (
              <div className="space-y-3 max-h-125 overflow-y-auto">
                {anomalyList.filter((a: any, idx: number, self: any[]) => 
                  idx === self.findIndex((t: any) => t.scan_id === a.scan_id)
                ).map((a: any, i: number) => (
                  <motion.div key={a.scan_id} initial={{ opacity: 0, x: -8 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.05 }}
                    className="bg-rose-500/5 border border-rose-500/15 rounded-xl p-4"
                  >
                    <div className="flex items-start justify-between mb-2">
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-mono text-zinc-300">Scan #{a.scan_id}</span>
                        <span className="text-[10px] font-mono text-zinc-600">{a.timestamp ? formatKlDateTime(a.timestamp) : ''}</span>
                      </div>
                      <span className={cn(
                        "text-[9px] font-mono uppercase px-2 py-0.5 rounded-full border",
                        getDiagnosisTone(a.diagnosis) === 'healthy'
                          ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400"
                          : getDiagnosisTone(a.diagnosis) === 'warning'
                            ? "bg-orange-500/10 border-orange-500/20 text-orange-400"
                            : "bg-rose-500/10 border-rose-500/20 text-rose-400"
                      )}>{a.diagnosis}</span>
                    </div>
                    <div className="grid grid-cols-3 gap-2 mb-2">
                      <div className="text-xs font-mono"><span className="text-zinc-600">MQ2:</span> <span className="text-zinc-300">{a.mq2?.toFixed(1)}</span></div>
                      <div className="text-xs font-mono"><span className="text-zinc-600">MQ3:</span> <span className="text-zinc-300">{a.mq3?.toFixed(1)}</span></div>
                      <div className="text-xs font-mono"><span className="text-zinc-600">MQ135:</span> <span className="text-zinc-300">{a.mq135?.toFixed(1)}</span></div>
                    </div>
                    <div className="space-y-1">
                      {a.reasons.map((r: string, j: number) => (
                        <p key={j} className="text-[11px] text-amber-400/90 flex items-center gap-1.5">
                          <span className="text-amber-500">→</span> {r}
                        </p>
                      ))}
                    </div>
                    {a.location && <div className="text-[10px] font-mono text-zinc-600 mt-2">📍 {a.location}</div>}
                  </motion.div>
                ))}
              </div>
            )}
          </div>
        </motion.div>
      )}
    </main>
  );
}
