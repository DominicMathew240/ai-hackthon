import React, { useState, useEffect, useMemo } from 'react';
import { X, Filter, CheckSquare, Square, Search } from 'lucide-react';
import { cn, formatKlDateTime, formatVerdictLabel, getDiagnosisTone, getEffectiveDiagnosis } from '../../lib/utils';

interface Scan {
  id: number;
  timestamp: string;
  diagnosis: string;
  diagnosis_display?: string | null;
  mq2: number;
  mq3: number;
  mq135: number;
  location_name?: string | null;
  project_name?: string | null;
  label?: string | null;
  label_display?: string | null;
  // Optional fields from API
  temperature?: number | null;
  humidity?: number | null;
  pressure?: number | null;
  image_file?: string | null;
  notes?: string | null;
}

interface ScanPickerProps {
  isOpen: boolean;
  onClose: () => void;
  selectedIds: number[];
  onSelect: (ids: number[]) => void;
  backendOnline: boolean;
}

export function ScanPicker({
  isOpen,
  onClose,
  selectedIds,
  onSelect,
  backendOnline,
}: ScanPickerProps) {
  const [scans, setScans] = useState<Scan[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  
  // Filters
  const [diagnosisFilter, setDiagnosisFilter] = useState<string>('all');
  const [locationFilter, setLocationFilter] = useState<string>('all');
  const [projectFilter, setProjectFilter] = useState<string>('all');
  const [dateRange, setDateRange] = useState<{ from: string; to: string }>({ from: '', to: '' });

  useEffect(() => {
    if (!isOpen || !backendOnline) return;
    fetchScans();
  }, [isOpen, backendOnline]);

  const fetchScans = async () => {
    setIsLoading(true);
    try {
      const res = await fetch('/api/scans?limit=100&offset=0');
      if (res.ok) {
        const data = await res.json();
        // API returns array directly, not {items: [...]}
        const scansArray = Array.isArray(data) ? data : data.items || [];
        // Deduplicate by scan ID
        const seen = new Set<number>();
        const uniqueScans = scansArray.filter((scan: Scan) => {
          if (seen.has(scan.id)) return false;
          seen.add(scan.id);
          return true;
        });
        setScans(uniqueScans);
      }
    } catch (err) {
      console.error('Failed to fetch scans', err);
    } finally {
      setIsLoading(false);
    }
  };

  // Extract unique filter options
  const diagnoses = useMemo(() => {
    const unique = new Set(scans.map(s => getEffectiveDiagnosis(s)).filter(Boolean));
    return Array.from(unique).sort();
  }, [scans]);

  const locations = useMemo(() => {
    const unique = new Set(scans.map(s => s.location_name).filter(Boolean));
    return Array.from(unique).sort();
  }, [scans]);

  const projects = useMemo(() => {
    const unique = new Set(scans.map(s => s.project_name).filter(Boolean));
    return Array.from(unique).sort();
  }, [scans]);

  // Apply filters
  const filteredScans = useMemo(() => {
    return scans.filter(scan => {
      if (searchTerm && !scan.id.toString().includes(searchTerm)) return false;
      if (diagnosisFilter !== 'all' && getEffectiveDiagnosis(scan) !== diagnosisFilter) return false;
      if (locationFilter !== 'all' && scan.location_name !== locationFilter) return false;
      if (projectFilter !== 'all' && scan.project_name !== projectFilter) return false;
      if (dateRange.from) {
        const scanDate = new Date(scan.timestamp);
        if (scanDate < new Date(dateRange.from)) return false;
      }
      if (dateRange.to) {
        const scanDate = new Date(scan.timestamp);
        if (scanDate > new Date(dateRange.to)) return false;
      }
      return true;
    });
  }, [scans, searchTerm, diagnosisFilter, locationFilter, projectFilter, dateRange]);

  const toggleScan = (id: number) => {
    if (selectedIds.includes(id)) {
      onSelect(selectedIds.filter(sid => sid !== id));
    } else {
      onSelect([...selectedIds, id]);
    }
  };

  const clearSelection = () => {
    onSelect([]);
  };

  const selectAllFiltered = () => {
    onSelect(filteredScans.map(s => s.id));
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm">
      <div className="w-full max-w-4xl max-h-[85vh] bg-zinc-900 border border-zinc-700 rounded-2xl flex flex-col shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between p-4 border-b border-zinc-800">
          <div>
            <h2 className="font-bold text-zinc-100">Select Scans for Analysis</h2>
            <p className="text-xs text-zinc-500 font-mono mt-1">
              {selectedIds.length} scan{selectedIds.length !== 1 ? 's' : ''} selected
            </p>
          </div>
          <button onClick={onClose} className="text-zinc-400 hover:text-zinc-200">
            <X size={20} />
          </button>
        </div>

        {/* Filters */}
        <div className="p-4 border-b border-zinc-800 space-y-3">
          <div className="flex items-center gap-2 text-xs font-mono text-zinc-500 uppercase tracking-wider">
            <Filter size={12} /> Filters
          </div>
          
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            {/* Search */}
            <div className="relative">
              <Search size={14} className="absolute left-2.5 top-2 text-zinc-500" />
              <input
                type="text"
                placeholder="Scan ID..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="w-full bg-zinc-950 border border-zinc-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
              />
            </div>

            {/* Diagnosis */}
            <select
              value={diagnosisFilter}
              onChange={(e) => setDiagnosisFilter(e.target.value)}
              className="bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
            >
              <option value="all">All Diagnoses</option>
              {diagnoses.map(d => (
                <option key={d} value={d}>{d}</option>
              ))}
            </select>

            {/* Location */}
            <select
              value={locationFilter}
              onChange={(e) => setLocationFilter(e.target.value)}
              className="bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
            >
              <option value="all">All Locations</option>
              {locations.map(l => (
                <option key={l} value={l}>{l}</option>
              ))}
            </select>

            {/* Project */}
            <select
              value={projectFilter}
              onChange={(e) => setProjectFilter(e.target.value)}
              className="bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
            >
              <option value="all">All Projects</option>
              {projects.map(p => (
                <option key={p} value={p}>{p}</option>
              ))}
            </select>
          </div>

          {/* Date Range */}
          <div className="flex items-center gap-3">
            <input
              type="date"
              value={dateRange.from}
              onChange={(e) => setDateRange(prev => ({ ...prev, from: e.target.value }))}
              className="bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
            />
            <span className="text-zinc-500 text-xs">to</span>
            <input
              type="date"
              value={dateRange.to}
              onChange={(e) => setDateRange(prev => ({ ...prev, to: e.target.value }))}
              className="bg-zinc-950 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
            />
            {(dateRange.from || dateRange.to) && (
              <button
                onClick={() => setDateRange({ from: '', to: '' })}
                className="text-xs text-zinc-500 hover:text-zinc-300"
              >
                Clear dates
              </button>
            )}
          </div>

          {/* Selection Actions */}
          <div className="flex items-center gap-2 pt-2 border-t border-zinc-800">
            <button
              onClick={selectAllFiltered}
              className="text-xs font-mono px-3 py-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20 transition-colors"
            >
              Select All ({filteredScans.length})
            </button>
            <button
              onClick={clearSelection}
              className="text-xs font-mono px-3 py-1.5 rounded-lg border border-zinc-700 bg-zinc-900/50 text-zinc-400 hover:text-zinc-200 transition-colors"
            >
              Clear All
            </button>
          </div>
        </div>

        {/* Scan List */}
        <div className="flex-1 overflow-y-auto p-4 space-y-2">
          {isLoading ? (
            <div className="text-center py-8 text-zinc-500 font-mono text-sm">Loading scans...</div>
          ) : filteredScans.length === 0 ? (
            <div className="text-center py-8 text-zinc-500 font-mono text-sm">
              No scans match the current filters.
            </div>
          ) : (
            filteredScans.map(scan => {
              const isSelected = selectedIds.includes(scan.id);
              const diagnosisDisplay = getEffectiveDiagnosis(scan);
              return (
                <div
                  key={scan.id}
                  onClick={() => toggleScan(scan.id)}
                  className={cn(
                    "flex items-center gap-3 p-3 rounded-xl border cursor-pointer transition-all",
                    isSelected
                      ? "bg-emerald-500/10 border-emerald-500/30"
                      : "bg-zinc-950/50 border-zinc-800 hover:border-zinc-600"
                  )}
                >
                  <div className="shrink-0">
                    {isSelected ? (
                      <CheckSquare size={18} className="text-emerald-400" />
                    ) : (
                      <Square size={18} className="text-zinc-600" />
                    )}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-sm font-bold text-zinc-100">#{scan.id}</span>
                      <span className={cn(
                        "text-[10px] px-2 py-0.5 rounded-full border",
                        getDiagnosisTone(diagnosisDisplay) === 'healthy'
                          ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400"
                          : getDiagnosisTone(diagnosisDisplay) === 'alert'
                            ? "bg-rose-500/10 border-rose-500/20 text-rose-400"
                            : "bg-amber-500/10 border-amber-500/20 text-amber-400"
                      )}>
                        {diagnosisDisplay}
                      </span>
                      {scan.label && (
                        <span className="text-[10px] px-2 py-0.5 rounded-full bg-blue-500/10 border border-blue-500/20 text-blue-400">
                          {scan.label_display ?? formatVerdictLabel(scan.label)}
                        </span>
                      )}
                    </div>
                    <div className="flex items-center gap-3 mt-1 text-xs text-zinc-500 font-mono">
                      <span>{formatKlDateTime(scan.timestamp)}</span>
                      {scan.location_name && <span>📍 {scan.location_name}</span>}
                      {scan.project_name && <span>📁 {scan.project_name}</span>}
                    </div>
                    <div className="flex items-center gap-3 mt-1.5 text-xs font-mono text-zinc-400">
                      <span>MQ2: {scan.mq2.toFixed(0)}</span>
                      <span>MQ3: {scan.mq3.toFixed(0)}</span>
                      <span>MQ135: {scan.mq135.toFixed(0)}</span>
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between p-4 border-t border-zinc-800">
          <div className="text-xs text-zinc-500 font-mono">
            Showing {filteredScans.length} of {scans.length} scans
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="px-4 py-2 rounded-xl border border-zinc-700 bg-zinc-900/50 text-zinc-300 text-sm font-mono hover:bg-zinc-800 transition-colors"
            >
              Cancel
            </button>
            <button
              onClick={onClose}
              className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-mono transition-colors"
            >
              Done ({selectedIds.length} selected)
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
