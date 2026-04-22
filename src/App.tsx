// =========================================================================================
// MONOLITHIC APP ARCHITECTURE: GOOGLE CLOUD RUN DEPLOYMENT
// =========================================================================================
// This component acts as the orchestrator for the entire frontend application. 
// It is designed to compile via Vite into static assets that are served directly by the 
// FastAPI backend. 
//
// NOTE: Unused editor panels (Labeling, Training, Review) have been removed to enforce a 
// "Hackathon Mode". This mode enables full interactivity (ML predictions, sensor streaming, 
// and CSTO Gemini Chat) while preventing database writes, essential for a stateless public 
// Cloud Run deployment where database bloat needs to be minimized.
// =========================================================================================
import React, { useState, useEffect, useRef, useCallback } from 'react';
import { 
  Camera, Thermometer, Wind, Activity, CheckCircle2, AlertTriangle, Gauge,
  Wifi, WifiOff, MapPin, Droplets, Clock, FileText, Cpu, Battery, Shield, Crosshair, Grid3X3 
} from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, Brush } from 'recharts';

import jsPDF from 'jspdf';

import { cn, formatKlDateTime, getDiagnosisTone, isDiagnosisOperationalAlert } from './lib/utils';
import { SensorData, SensorHistoryPoint, WeatherData, Diagnosis, Confidence, ScanRecord, ModelStatus, HardwareMode, ActiveTab, ReadingContext, HarvestStatus } from './types';
import { ModelDiagnosticsPanel } from './components/panels/ModelDiagnosticsPanel';
import { LedMatrix } from './components/ui/LedMatrix';
import { SensorBar } from './components/ui/SensorBar';
import { BaselineCorrectedSensorBar } from './components/ui/BaselineCorrectedSensorBar';
import { ConfidenceBar } from './components/ui/ConfidenceBar';
import { CameraFeed } from './components/scanner/CameraFeed';
import { HardwareSettingsModal } from './components/scanner/HardwareSettingsModal';
import { ExplorePanel } from './components/panels/ExplorePanel';
import { ScanDetail } from './components/panels/ScanDetail';
import ChatAdvisor from './pages/ChatAdvisor';
import LandingPage from './pages/LandingPage';

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [isConnected, setIsConnected] = useState(false);
  const [isScanning, setIsScanning] = useState(false);
  const [sensorData, setSensorData] = useState<SensorData>({ mq2: 0, mq3: 0, mq135: 0 });
  const [sensorHistory, setSensorHistory] = useState<SensorHistoryPoint[]>([]);
  const [playbackMode, setPlaybackMode] = useState(false);
  const [playbackData, setPlaybackData] = useState<SensorHistoryPoint[]>([]);
  const [playbackIndex, setPlaybackIndex] = useState(0);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [playbackStart, setPlaybackStart] = useState('');
  const [playbackEnd, setPlaybackEnd] = useState('');
  const [isPlaying, setIsPlaying] = useState(false);
  const [isLoadingPlayback, setIsLoadingPlayback] = useState(false);
  const [playbackSource, setPlaybackSource] = useState<'live' | 'cached' | null>(null);
  const [playbackCacheMeta, setPlaybackCacheMeta] = useState<{ cachedAt: string; start: string | null; end: string | null } | null>(null);
  const [weatherData, setWeatherData] = useState<WeatherData | null>(null);
  const [diagnosis, setDiagnosis] = useState<string>('Waiting for Scan...');
  const [diagnosisDetails, setDiagnosisDetails] = useState<string | null>(null);
  const [locationError, setLocationError] = useState<string | null>(null);
  const [locationName, setLocationName] = useState<string>("LOCATING...");
  const [locationCoords, setLocationCoords] = useState<{lat: number, lng: number} | null>(null);
  const [projectName, setProjectName] = useState<string>("");
  const [cropLabel, setCropLabel] = useState<string>("");
  const [cropSuggestions, setCropSuggestions] = useState<string[]>([]);
  const [readingContext, setReadingContext] = useState<ReadingContext | "">("");
  const [harvestStatus, setHarvestStatus] = useState<HarvestStatus | "">("");
  const [filterLocation, setFilterLocation] = useState<string>("");
  const [filterLabel, setFilterLabel] = useState<string>("");
  const [time, setTime] = useState(new Date());

  const PLAYBACK_CACHE_KEY = 'sensorHistoryCache';
  
  // Hardware Integration States
  const [wandIp, setWandIp] = useState<string>("");
  const [isLive, setIsLive] = useState(false);
  const [hardwareError, setHardwareError] = useState<string | null>(null);

  const matrixStatus = !isConnected ? 'connecting' : isScanning ? 'scanning' : isDiagnosisOperationalAlert(diagnosis) ? 'alert' : 'ready';

  // Buffer for time-series sensor data during scan
  const [scanSensorHistory, setScanSensorHistory] = useState<SensorHistoryPoint[]>([]);

  // Track if scan is actively collecting readings
  const [isScanCollecting, setIsScanCollecting] = useState(false);
  const [scanCollectCountdown, setScanCollectCountdown] = useState(0);
  // Debug panel visibility
  const [showDebugPanel, setShowDebugPanel] = useState(false);
  // Minimum required time-series points for a scan
  const MIN_TIME_SERIES_POINTS = 5;

  const fetchCropSuggestions = useCallback(async () => {
    try {
      const res = await fetch('/api/scans/crops');
      if (!res.ok) throw new Error('Failed to fetch crop suggestions');
      const data = await res.json();
      setCropSuggestions(Array.isArray(data.crops) ? data.crops : []);
    } catch (err) {
      console.error('Error fetching crop suggestions:', err);
    }
  }, []);

  // Generate PDF Report
  const generateReport = async () => {
    if (isGeneratingReport) return;
    setIsGeneratingReport(true);
    
    try {
      const doc = new jsPDF('p', 'pt', 'a4');
      const pageWidth = doc.internal.pageSize.getWidth();
      const margin = 40;
      let yPos = margin;

      // Header
      doc.setFontSize(24);
      doc.setTextColor(16, 185, 129); // Emerald 500
      doc.text('Sense By TUAI - Analysis Report', margin, yPos);
      yPos += 30;

      // Timestamp & Location
      doc.setFontSize(12);
      doc.setTextColor(100, 100, 100);
      doc.text(`Date & Time: ${time.toLocaleString()}`, margin, yPos);
      yPos += 20;
      doc.text(`Location: ${locationName}`, margin, yPos);
      if (locationCoords) {
        doc.text(`Coordinates: ${locationCoords.lat.toFixed(6)}, ${locationCoords.lng.toFixed(6)}`, margin, yPos + 15);
        yPos += 15;
      }
      yPos += 30;

      // Add Map if coordinates exist
      if (locationCoords) {
        try {
          const zoom = 15;
          const lat = locationCoords.lat;
          const lon = locationCoords.lng;
          const x = Math.floor((lon + 180) / 360 * Math.pow(2, zoom));
          const y = Math.floor((1 - Math.log(Math.tan(lat * Math.PI / 180) + 1 / Math.cos(lat * Math.PI / 180)) / Math.PI) / 2 * Math.pow(2, zoom));
          
          // Fetch 3x3 tiles around the center
          const mapWidth = 300;
          const mapHeight = 300;
          
          // We'll just fetch the center tile for simplicity and draw a dot
          const tileUrl = `https://tile.openstreetmap.org/${zoom}/${x}/${y}.png`;
          const response = await fetch(tileUrl);
          const blob = await response.blob();
          const base64Map = await new Promise<string>((resolve) => {
            const reader = new FileReader();
            reader.onloadend = () => resolve(reader.result as string);
            reader.readAsDataURL(blob);
          });

          doc.setFontSize(14);
          doc.setTextColor(0, 0, 0);
          doc.text('GPS Location Map', margin, yPos);
          yPos += 15;

          // Draw the map tile
          doc.addImage(base64Map, 'PNG', margin, yPos, mapWidth, mapHeight);
          
          // Draw a red dot in the center of the tile
          // Calculate exact pixel position within the tile
          const n = Math.pow(2, zoom);
          const exactX = ((lon + 180) / 360 * n);
          const exactY = ((1 - Math.log(Math.tan(lat * Math.PI / 180) + 1 / Math.cos(lat * Math.PI / 180)) / Math.PI) / 2 * n);
          const pixelX = (exactX - x) * mapWidth;
          const pixelY = (exactY - y) * mapHeight;
          
          doc.setFillColor(239, 68, 68); // Red 500
          doc.circle(margin + pixelX, yPos + pixelY, 5, 'F');
          doc.setDrawColor(255, 255, 255);
          doc.setLineWidth(2);
          doc.circle(margin + pixelX, yPos + pixelY, 5, 'S');

          yPos += mapHeight + 30;
        } catch (mapErr) {
          console.error("Failed to load map for PDF", mapErr);
        }
      }

      const checkPageBreak = (needed: number) => {
        if (yPos + needed > doc.internal.pageSize.getHeight() - margin) {
          doc.addPage();
          yPos = margin;
        }
      };

      checkPageBreak(180);
      // Olfactory Data
      doc.setFontSize(16);
      doc.setTextColor(0, 0, 0);
      doc.text('Olfactory Sensor Breakdown (The Wand)', margin, yPos);
      yPos += 20;

      // MQ-2
      doc.setFontSize(12);
      doc.setTextColor(50, 50, 50);
      const mq2Status = sensorData.mq2 > 30 ? 'Elevated' : 'Normal';
      doc.text(`• MQ-2 (Combustible Gas/Smoke): ${sensorData.mq2} ppm [${mq2Status}]`, margin, yPos);
      yPos += 15;
      doc.setFontSize(10);
      doc.setTextColor(100, 100, 100);
      doc.text('  Detects combustible gases and smoke. High levels may indicate fire risk or rot.', margin, yPos);
      yPos += 20;

      // MQ-3
      doc.setFontSize(12);
      doc.setTextColor(50, 50, 50);
      const mq3Status = sensorData.mq3 > 100 ? 'High' : 'Normal';
      doc.text(`• MQ-3 (Alcohol/Ethanol): ${sensorData.mq3} ppm [${mq3Status}]`, margin, yPos);
      yPos += 15;
      doc.setFontSize(10);
      doc.setTextColor(100, 100, 100);
      doc.text('  Detects ethanol vapor. Elevated levels strongly correlate with fermentation and tissue/fruit rot.', margin, yPos);
      yPos += 20;

      // MQ-135
      doc.setFontSize(12);
      doc.setTextColor(50, 50, 50);
      const mq135Status = sensorData.mq135 > 150 ? 'Poor' : 'Good';
      doc.text(`• MQ-135 (Air Quality/VOC): ${sensorData.mq135} ppm [${mq135Status}]`, margin, yPos);
      yPos += 15;
      doc.setFontSize(10);
      doc.setTextColor(100, 100, 100);
      doc.text('  Detects broad volatile organic compounds (VOCs) and general air quality.', margin, yPos);
      yPos += 30;

      checkPageBreak(120);
      // Thermal Data
      doc.setFontSize(16);
      doc.setTextColor(0, 0, 0);
      doc.text('Thermal & Environmental Data', margin, yPos);
      yPos += 20;
      
      doc.setFontSize(12);
      doc.setTextColor(50, 50, 50);
      if (weatherData) {
        doc.text(`• Ambient Temperature: ${weatherData.temperature}°C`, margin, yPos);
        yPos += 20;
        doc.text(`• Simulated Surface Thermal Reading: ${(weatherData.temperature + (Math.random() * 2.5)).toFixed(1)}°C`, margin, yPos);
        yPos += 20;
        doc.text(`• Relative Humidity: ${weatherData.humidity}%`, margin, yPos);
        yPos += 20;
        if (weatherData.pressure !== null) {
          doc.text(`• Pressure: ${weatherData.pressure.toFixed(2)} hPa`, margin, yPos);
          yPos += 20;
        }
        yPos += 10;
      } else {
        doc.text(`• Ambient Temperature: N/A`, margin, yPos);
        yPos += 20;
        doc.text(`• Simulated Surface Thermal Reading: 24.5°C`, margin, yPos);
        yPos += 20;
        doc.text(`• Relative Humidity: N/A`, margin, yPos);
        yPos += 30;
      }

      checkPageBreak(150);
      // Diagnosis
      doc.setFontSize(16);
      doc.setTextColor(0, 0, 0);
      doc.text('AI Diagnosis Findings', margin, yPos);
      yPos += 20;

      doc.setFontSize(14);
      const isAlert = isDiagnosisOperationalAlert(diagnosis);
      doc.setTextColor(isAlert ? 239 : 16, isAlert ? 68 : 185, isAlert ? 68 : 129);
      doc.text(`Primary Status: ${diagnosis}`, margin, yPos);
      yPos += 20;

      if (diagnosisDetails) {
        doc.setFontSize(12);
        doc.setTextColor(50, 50, 50);
        const splitDetails = doc.splitTextToSize(diagnosisDetails, pageWidth - margin * 2);
        doc.text(splitDetails, margin, yPos);
      }

      // Save PDF
      doc.save(`Sense_TUAI_Report_${new Date().getTime()}.pdf`);

    } catch (err) {
      console.error("Failed to generate PDF:", err);
      alert("Failed to generate PDF report.");
    } finally {
      setIsGeneratingReport(false);
    }
  };

  const handleScan = async () => {
    if (!isConnected || isScanning || baselineActive) return;

    // READ-ONLY LOCK: Smallholder Farmers only view existing data
    // To enable, set isExpertMode=true or hardwareMode!=='simulation'
    if (!isExpertMode && hardwareMode === 'simulation') {
      alert("Mission Mode: Real-time scanning is prioritized for connected 'The Wand' hardware. Simulation mode is currently view-only to maintain data integrity for smallholder farmers. Please connect your hardware to capture new field data.");
      return;
    }

    if (!isScanCollecting) {
      setScanSensorHistory([]);
      setIsScanCollecting(true);
      setScanCollectCountdown(MIN_TIME_SERIES_POINTS);
      setDiagnosis('Collecting...');
      setDiagnosisDetails(`Collecting sensor readings. Please hold the scanner steady... (${MIN_TIME_SERIES_POINTS} left)`);
      return;
    }

    // If already collecting, allow manual submit
    submitScan(scanSensorHistory);
  };

  // Clock
  useEffect(() => {
    const timer = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);

  // Baseline capture (5 minutes) — used to capture ambient baseline before labeling/scanning
  const [baselineActive, setBaselineActive] = useState(false);
  const [baselineSecondsLeft, setBaselineSecondsLeft] = useState(300);
  const [baselineSamples, setBaselineSamples] = useState<SensorData[]>([]);
  const [baselineAverage, setBaselineAverage] = useState<SensorData | null>(null);
  const [baselineAverageName, setBaselineAverageName] = useState<string | null>(null);
  const [baselineLastCaptured, setBaselineLastCaptured] = useState<string | null>(null);
  const baselineTimerRef = useRef<number | null>(null);

  // Deterministic scan sampler and latest-sensor ref
  const scanSamplerRef = useRef<number | null>(null);
  const sensorDataRef = useRef<SensorData>(sensorData);
  useEffect(() => { sensorDataRef.current = sensorData; }, [sensorData]);

  // Load baseline from localStorage on startup
  useEffect(() => {
    try {
      const raw = localStorage.getItem('baselineAverage');
      const ts = localStorage.getItem('baselineLastCaptured');
      const nm = localStorage.getItem('baselineAverageName');
      if (raw) setBaselineAverage(JSON.parse(raw));
      if (ts) setBaselineLastCaptured(ts);
      if (nm) setBaselineAverageName(nm);
    } catch {
      // ignore
    }
  }, []);

  // Load playback cache metadata on startup
  useEffect(() => {
    try {
      const raw = localStorage.getItem(PLAYBACK_CACHE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (parsed && Array.isArray(parsed.data) && parsed.data.length) {
        setPlaybackCacheMeta({
          cachedAt: parsed.cachedAt,
          start: parsed.start ?? null,
          end: parsed.end ?? null,
        });
      }
    } catch {
      // ignore
    }
  }, []);

  // When baseline is active, accumulate samples from the current sensorData
  useEffect(() => {
    if (!baselineActive) return;
    setBaselineSamples(prev => {
      const next = [...prev, sensorData];
      // keep memory bounded
      if (next.length > 2000) return next.slice(-1500);
      return next;
    });
  }, [sensorData, baselineActive]);

  // Timer management for baseline capture
  useEffect(() => {
    if (!baselineActive) {
      // ensure timer cleared
      if (baselineTimerRef.current) {
        window.clearInterval(baselineTimerRef.current);
        baselineTimerRef.current = null;
      }
      return;
    }

    // start countdown
    setBaselineSecondsLeft(300);
    baselineTimerRef.current = window.setInterval(() => {
      setBaselineSecondsLeft(prev => {
        if (prev <= 1) {
          if (baselineTimerRef.current) {
            window.clearInterval(baselineTimerRef.current);
            baselineTimerRef.current = null;
          }
          // stop baseline mode; compute average in separate effect
          setBaselineActive(false);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);

    return () => {
      if (baselineTimerRef.current) {
        window.clearInterval(baselineTimerRef.current);
        baselineTimerRef.current = null;
      }
    };
  }, [baselineActive]);

  // Compute baseline average when countdown completed
  useEffect(() => {
    if (baselineActive) return; // wait until baseline stops
    if (baselineSecondsLeft !== 0) return; // only compute when it reached zero

    const samples = baselineSamples.length ? baselineSamples : [sensorData];
    const n = Math.max(1, samples.length);
    const sums = samples.reduce((acc, s) => ({
      mq2: acc.mq2 + (s.mq2 ?? 0),
      mq3: acc.mq3 + (s.mq3 ?? 0),
      mq135: acc.mq135 + (s.mq135 ?? 0),
    }), { mq2: 0, mq3: 0, mq135: 0 });

    const avg: SensorData = {
      mq2: sums.mq2 / n,
      mq3: sums.mq3 / n,
      mq135: sums.mq135 / n,
    };

    setBaselineAverage(avg);
    setBaselineAverageName(null);  // live capture has no named profile
    const ts = new Date().toISOString();
    setBaselineLastCaptured(ts);
    try {
      localStorage.setItem('baselineAverage', JSON.stringify(avg));
      localStorage.removeItem('baselineAverageName');
      localStorage.setItem('baselineLastCaptured', ts);
    } catch {
      // ignore
    }

    // Sync baseline to server when backend is available
    if (backendOnline) {
      (async () => {
        try {
          const res = await fetch('/api/baselines', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              name: `auto-baseline-${new Date().toISOString()}`,
              baseline: avg,
              baseline_last_captured: ts,
            }),
          });
          if (res.ok) {
            const saved = await res.json();
            setSavedBaselines((prev: any[]) => [saved, ...(prev || [])]);
          }
        } catch (err) {
          console.error('Failed to auto-sync baseline to server', err);
        }
      })();
    }
    setBaselineSamples([]);
    // reset countdown state for next baseline session
    setBaselineSecondsLeft(300);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baselineActive, baselineSecondsLeft]);

  // ── New backend-connected state ──────────────────────────────────────────
  const [confidence, setConfidence] = useState<Confidence | null>(null);
  const [scans, setScans] = useState<ScanRecord[]>([]);
  const [scansPage, setScansPage] = useState(0);
  const [scansHasNext, setScansHasNext] = useState(false);
  const [isLoadingScans, setIsLoadingScans] = useState(false);
  const [viewAllScans, setViewAllScans] = useState(false);
  const [labelStatusFilter, setLabelStatusFilter] = useState<'all' | 'unlabeled' | 'labeled'>('all');
  const [modelStatus, setModelStatus] = useState<ModelStatus | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>('home');
  const [backendOnline, setBackendOnline] = useState(false);
  const [showHardwareModal, setShowHardwareModal] = useState(false);
  const [hardwareMode, setHardwareMode] = useState<HardwareMode>('simulation');
  const [savedBaselines, setSavedBaselines] = useState<any[]>([]);
  const [selectedBaselineId, setSelectedBaselineId] = useState<number | null>(null);
  const [isSavingBaseline, setIsSavingBaseline] = useState(false);
  const [isSavingBaselineSample, setIsSavingBaselineSample] = useState(false);
  const [scanDetailId, setScanDetailId] = useState<number | null>(null);
  const [cstoScanId, setCstoScanId] = useState<number | null>(null);

  const isExpertMode = false;

  // ── Backend health check (every 5 s) ────────────────────────────────────
  useEffect(() => {
    const check = async () => {
      try {
        const res = await fetch('/api/health');
        setBackendOnline(res.ok);
      } catch {
        setBackendOnline(false);
      }
    };
    check();
    const iv = setInterval(check, 5000);
    return () => clearInterval(iv);
  }, []);

  useEffect(() => {
    if (!backendOnline) return;
    (async () => {
      try {
        const res = await fetch('/api/sensors/current');
        if (!res.ok) return;
        const row = await res.json();
        if (row && row.temperature !== null && row.temperature !== undefined && row.humidity !== null && row.humidity !== undefined) {
          setWeatherData({
            temperature: row.temperature,
            humidity: row.humidity,
            pressure: row.pressure ?? null,
          });
        }
      } catch {
        // ignore
      }
    })();
  }, [backendOnline]);

  // ── SSE live sensor stream (when backend is online) ──────────────────────
  useEffect(() => {
    if (!backendOnline || playbackMode) return;
    setIsConnected(true);
    const es = new EventSource('/api/sensors/stream');
    es.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data) as SensorData & { temperature?: number; humidity?: number; pressure?: number; source?: string; type?: string };

        // Handle explicit connection events first
        if (data.type) {
          if (data.type === 'connected') return;
          if (data.type === 'connection_lost') {
            setHardwareError(`Wand unreachable: ${data.source}`);
            setIsLive(false);
            setIsConnected(false);
            return;
          }
          if (data.type === 'connection_restored') {
            setHardwareError(null);
            // restored — the next reading will be the fresh payload
            return;
          }
        }

        const now = new Date().toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
        const reading = { mq2: data.mq2 ?? 0, mq3: data.mq3 ?? 0, mq135: data.mq135 ?? 0 };
        setSensorData(reading);
        setSensorHistory(prev => [...prev.slice(-300), { time: now, ...reading }]);

        // Only accept and display thermal/weather values when they come from hardware.
        if (data.source === 'wifi' || data.source === 'usb') {
          if (data.temperature !== undefined && data.humidity !== undefined && data.temperature !== null && data.humidity !== null) {
            setWeatherData({ temperature: data.temperature, humidity: data.humidity, pressure: data.pressure ?? null });
          }
          setIsLive(true);
          setIsConnected(true);
          setHardwareError(null);
        } else {
          // Simulation: do not overwrite last-known hardware weather values
          setIsLive(false);
        }
      } catch { /* parse error - ignore */ }
    };
    es.onerror = () => { setHardwareError('Lost SSE connection to backend'); setIsConnected(false); setIsLive(false); };
    return () => es.close();
  }, [backendOnline, playbackMode]);

  const formatHistoryTime = (ts: string) => {
    const d = new Date(ts);
    if (Number.isNaN(d.getTime())) return ts;
    return d.toLocaleString([], {
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    });
  };

  const applyPlaybackFrame = useCallback((idx: number, data: SensorHistoryPoint[]) => {
    const point = data[idx];
    if (!point) return;
    setSensorData({ mq2: point.mq2, mq3: point.mq3, mq135: point.mq135 });
    setSensorHistory(data.slice(0, idx + 1));
  }, []);

  // ── Playback driver ───────────────────────────────────────────────────────
  useEffect(() => {
    if (!playbackMode || !isPlaying || playbackData.length === 0) return;
    const intervalMs = Math.max(50, 1000 / playbackSpeed);
    const iv = window.setInterval(() => {
      setPlaybackIndex(prev => {
        const next = prev + 1;
        if (next >= playbackData.length) {
          setIsPlaying(false);
          return prev;
        }
        return next;
      });
    }, intervalMs);
    return () => window.clearInterval(iv);
  }, [playbackMode, isPlaying, playbackData.length, playbackSpeed]);

  useEffect(() => {
    if (!playbackMode) return;
    if (!playbackData.length) return;
    if (playbackIndex < 0 || playbackIndex >= playbackData.length) return;
    applyPlaybackFrame(playbackIndex, playbackData);
  }, [playbackMode, playbackData, playbackIndex, applyPlaybackFrame]);

  // ── Fetch helpers ────────────────────────────────────────────────────────
  const SCANS_PAGE_SIZE = 10;

  const fetchScans = async (page = scansPage, all = viewAllScans, labelFilter = labelStatusFilter, searchQuery = filterLabel) => {
    if (!backendOnline) return;
    setIsLoadingScans(true);
    try {
      // When viewing all, fetch up to 500 scans; otherwise use pagination
      const limit = all ? 5000 : SCANS_PAGE_SIZE + 1;
      const offset = all ? 0 : Math.max(0, page) * SCANS_PAGE_SIZE;
      const params = new URLSearchParams();
      params.set('limit', String(limit));
      params.set('offset', String(offset));
      if (projectName) params.set('project', projectName);
      // Use explicit filter location only when provided by the user
      // Do NOT fallback to the device GPS location so users can view all scans
      if (filterLocation) params.set('location', filterLocation);
      // Allow searching by scan ID, label, or crop/fruit type.
      if (searchQuery) params.set('search', searchQuery);
      // Filter by label presence
      if (labelFilter === 'unlabeled') {
        params.set('has_label', 'false');
      } else if (labelFilter === 'labeled') {
        params.set('has_label', 'true');
      }
      const url = `/api/scans?${params.toString()}`;
      const res = await fetch(url);
      if (res.ok) {
        const rows = await res.json();
        if (all) {
          // In "View All" mode, show all scans without pagination
          setScans(rows);
          setScansHasNext(false);
          setScansPage(0);
        } else {
          // Paginated mode
          const hasNext = rows.length > SCANS_PAGE_SIZE;
          setScans(rows.slice(0, SCANS_PAGE_SIZE));
          setScansHasNext(hasNext);
          setScansPage(Math.max(0, page));
        }
      }
    } catch { /* ignore */ }
    finally { setIsLoadingScans(false); }
  };

  const handleScansPageChange = (page: number) => {
    if (!backendOnline) return;
    fetchScans(page);
  };

  const loadPlaybackHistory = async () => {
    if (!backendOnline) {
      alert('Backend offline — cannot load history');
      return;
    }
    setIsLoadingPlayback(true);
    try {
      const params = new URLSearchParams();
      if (playbackStart) {
        const startIso = new Date(playbackStart).toISOString();
        params.set('start', startIso);
      }
      if (playbackEnd) {
        const endIso = new Date(playbackEnd).toISOString();
        params.set('end', endIso);
      }
      params.set('max_points', '5000');
      const url = `/api/sensors/history${params.toString() ? `?${params.toString()}` : ''}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`History request failed (${res.status})`);
      const rows = await res.json();
      const data: SensorHistoryPoint[] = rows.map((r: any) => ({
        time: formatHistoryTime(r.timestamp),
        mq2: r.mq2 ?? 0,
        mq3: r.mq3 ?? 0,
        mq135: r.mq135 ?? 0,
      }));
      setPlaybackData(data);
      setPlaybackIndex(0);
      setPlaybackMode(true);
      setIsPlaying(false);
      setPlaybackSource('live');
      const cachePayload = {
        cachedAt: new Date().toISOString(),
        start: playbackStart ? new Date(playbackStart).toISOString() : null,
        end: playbackEnd ? new Date(playbackEnd).toISOString() : null,
        data,
      };
      try {
        localStorage.setItem(PLAYBACK_CACHE_KEY, JSON.stringify(cachePayload));
        setPlaybackCacheMeta({
          cachedAt: cachePayload.cachedAt,
          start: cachePayload.start,
          end: cachePayload.end,
        });
      } catch {
        // ignore cache write errors
      }
      if (data.length) {
        applyPlaybackFrame(0, data);
      } else {
        setSensorHistory([]);
      }
    } catch (err: any) {
      console.error('Failed to load playback history', err);
      alert('Failed to load playback history');
    } finally {
      setIsLoadingPlayback(false);
    }
  };

  const loadPlaybackFromCache = () => {
    try {
      const raw = localStorage.getItem(PLAYBACK_CACHE_KEY);
      if (!raw) {
        alert('No cached playback data available');
        return;
      }
      const parsed = JSON.parse(raw);
      if (!parsed || !Array.isArray(parsed.data) || parsed.data.length === 0) {
        alert('No cached playback data available');
        return;
      }
      const data: SensorHistoryPoint[] = parsed.data;
      setPlaybackData(data);
      setPlaybackIndex(0);
      setPlaybackMode(true);
      setIsPlaying(false);
      setPlaybackSource('cached');
      setPlaybackCacheMeta({
        cachedAt: parsed.cachedAt,
        start: parsed.start ?? null,
        end: parsed.end ?? null,
      });
      applyPlaybackFrame(0, data);
    } catch {
      alert('Failed to load cached playback data');
    }
  };

  const stopPlayback = () => {
    setIsPlaying(false);
    setPlaybackIndex(0);
    if (playbackData.length) {
      applyPlaybackFrame(0, playbackData);
    }
  };

  const exitPlayback = () => {
    setIsPlaying(false);
    setPlaybackMode(false);
    setPlaybackData([]);
    setPlaybackIndex(0);
    setSensorHistory([]);
    setPlaybackSource(null);
  };


  // Fetch saved baselines when backend is available
  useEffect(() => {
    if (!backendOnline) return;
    (async () => {
      try {
        const res = await fetch('/api/baselines');
        if (res.ok) setSavedBaselines(await res.json());
      } catch (err) {
        console.warn('Failed to fetch baselines', err);
        setSavedBaselines([]);
      }
    })();
  }, [backendOnline]);


  const handleSaveBaseline = async () => {
    if (!baselineAverage) { alert('No baseline captured to save'); return; }
    const name = prompt('Baseline name (e.g., office):', `baseline-${Date.now()}`);
    if (!name) return;
    const payload = {
      name,
      baseline: baselineAverage,
      baseline_last_captured: baselineLastCaptured ?? null,
      notes: '',
    };
    setIsSavingBaseline(true);
    try {
      const res = await fetch('/api/baselines', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      if (!res.ok) {
        const text = await res.text().catch(() => null);
        throw new Error(text || `Save failed (${res.status})`);
      }
      const saved = await res.json();
      setSavedBaselines(prev => [saved, ...(prev || [])]);
      alert('Baseline saved');
    } catch (err: any) {
      console.error('Failed to save baseline', err);
      alert('Failed to save baseline: ' + (err?.message || 'Unknown error'));
    } finally {
      setIsSavingBaseline(false);
    }
  };


  const applySavedBaseline = (id: number | null) => {
    if (!id) return;
    const b = savedBaselines.find(x => x.id === id);
    if (!b) return;
    try {
      setBaselineAverage(b.baseline);
      setBaselineAverageName(b.name ?? null);
      setBaselineLastCaptured(b.baseline_last_captured ?? new Date().toISOString());
      localStorage.setItem('baselineAverage', JSON.stringify(b.baseline));
      localStorage.setItem('baselineAverageName', b.name ?? '');
      localStorage.setItem('baselineLastCaptured', b.baseline_last_captured ?? new Date().toISOString());
    } catch {}
  };

  const handleEditSelectedBaseline = async () => {
    if (!selectedBaselineId) { alert('Select a saved baseline to edit'); return; }
    const b = savedBaselines.find((x: any) => x.id === selectedBaselineId);
    if (!b) return;
    const newName = prompt('Edit baseline name:', b.name);
    if (!newName || newName === b.name) return;
    try {
      const res = await fetch(`/api/baselines/${selectedBaselineId}`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: newName })
      });
      if (!res.ok) {
        const text = await res.text().catch(() => null);
        throw new Error(text || `Update failed (${res.status})`);
      }
      const updated = await res.json();
      setSavedBaselines(prev => prev.map((p:any) => p.id === updated.id ? updated : p));
      alert('Baseline name updated');
    } catch (err: any) {
      console.error('Failed to update baseline', err);
      alert('Failed to update baseline: ' + (err?.message || 'Unknown error'));
    }
  };

  const handleSaveBaselineAsLabeledSample = async () => {
    if (!baselineAverage) { alert('No baseline captured to save as sample'); return; }
    if (!backendOnline) { alert('Backend is offline — cannot save sample'); return; }
    setIsSavingBaselineSample(true);
    try {
      const payload = {
        mq2: 0,
        mq3: 0,
        mq135: 0,
        temperature: weatherData?.temperature ?? null,
        humidity: weatherData?.humidity ?? null,
        pressure: weatherData?.pressure ?? null,
        baseline: baselineAverage,
        baseline_last_captured: baselineLastCaptured ?? null,
        project_name: projectName || null,
        location_name: locationName || null,
        latitude: locationCoords?.lat ?? null,
        longitude: locationCoords?.lng ?? null,
        crop_label: cropLabel.trim() || null,
        reading_context: readingContext || null,
        // Track data source for provenance
        source: hardwareMode === 'wifi' ? 'wifi' : hardwareMode === 'usb' ? 'usb' : null,
      } as any;

      const res = await fetch('/api/scans', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
      if (!res.ok) {
        const text = await res.text().catch(() => null);
        throw new Error(text || `Scan create failed (${res.status})`);
      }
      const created = await res.json();

      // Label it as healthy
      const lblRes = await fetch(`/api/scans/${created.id}/label`, {
        method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ label: 'healthy', severity: 0, notes: 'Saved from baseline (ambient)' })
      });
      if (!lblRes.ok) {
        const text = await lblRes.text().catch(() => null);
        throw new Error(text || `Labeling failed (${lblRes.status})`);
      }

      alert('Baseline saved as labeled training sample');
      fetchScans(0);
    } catch (err: any) {
      console.error('Failed to save baseline as labeled sample', err);
      alert('Failed to save baseline as labeled sample: ' + (err?.message || 'Unknown error'));
    } finally {
      setIsSavingBaselineSample(false);
    }
  };

  const fetchModelStatus = async () => {
    if (!backendOnline) return;
    try {
      const res = await fetch('/api/model/status');
      if (res.ok) setModelStatus(await res.json());
    } catch { /* ignore */ }
  };

  const triggerTraining = async () => {
    if (!backendOnline) return;
    try {
      await fetch('/api/train', { method: 'POST' });
      fetchModelStatus();
    } catch { /* ignore */ }
  };

  useEffect(() => {
    if (backendOnline) { fetchScans(0); fetchModelStatus(); }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline]);

  // Poll model status every 3 s while a training job is running
  useEffect(() => {
    if (!backendOnline || modelStatus?.status !== 'training') return;
    const iv = setInterval(fetchModelStatus, 3000);
    return () => clearInterval(iv);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backendOnline, modelStatus?.status]);

  // NOTE: Removed automatic simulated connect. Connection is now explicit
  // and derived from the selected `hardwareMode` and reachability checks.

  // Handle Data from Wand (Real or Simulated) — operate only when backend is offline.
  useEffect(() => {
    if (backendOnline || playbackMode) return; // backend SSE handles live data when available

    // Reset connection state when backend toggles offline
    setIsConnected(false);
    setHardwareError(null);

    const interval = setInterval(async () => {
      const now = new Date().toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });

      if (hardwareMode === 'wifi') {
        if (!wandIp) {
          setIsLive(false);
          setIsConnected(false);
          setHardwareError('No Wand IP configured');
          return;
        }

        try {
          const res = await fetch(`http://${wandIp}/?status=${matrixStatus}`, { cache: 'no-store' });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          const newData = {
            mq2: data.mq2 || 0,
            mq3: data.mq3 || 0,
            mq135: data.mq135 || 0,
          };
          setSensorData(newData);
          setSensorHistory(prev => [...prev.slice(-300), { time: now, ...newData }]);
          if (data.temperature !== undefined && data.humidity !== undefined && data.temperature !== null && data.humidity !== null) {
            setWeatherData({ temperature: data.temperature, humidity: data.humidity, pressure: data.pressure ?? null });
          }
          setIsLive(true);
          setIsConnected(true);
          setHardwareError(null);
        } catch (err: any) {
          console.error('Failed to fetch from Wand IP:', err);
          setIsLive(false);
          setIsConnected(false);
          setHardwareError(`Wand unreachable: ${wandIp}`);
        }

      } else if (hardwareMode === 'usb') {
        // USB mode requires the backend to be running to access serial ports.
        setIsLive(false);
        setIsConnected(false);
        setHardwareError('USB mode requires backend server to be running');

      } else {
        // Simulation mode — generate synthetic readings locally.
        setHardwareError(null);
        setIsLive(false);
        setIsConnected(true);
        setSensorData(prev => {
          const noise = () => (Math.random() - 0.5) * 5;
          const baseMultiplier = isScanning ? 2.5 : 1;
          const newData = {
            mq2: Math.max(0, Math.min(500, prev.mq2 * 0.85 + (15 * baseMultiplier) + noise())),
            mq3: Math.max(0, Math.min(500, prev.mq3 * 0.8 + (20 * baseMultiplier) + noise())),
            mq135: Math.max(0, Math.min(500, prev.mq135 * 0.9 + (40 * baseMultiplier) + noise())),
          };
          setSensorHistory(history => [...history.slice(-300), { time: now, ...newData }]);
          return newData;
        });
      }
    }, 1000);

    return () => clearInterval(interval);
  }, [hardwareMode, wandIp, isScanning, matrixStatus, backendOnline, playbackMode]);

  useEffect(() => {
    if (!backendOnline) {
      setCropSuggestions([]);
      return;
    }
    fetchCropSuggestions();
  }, [backendOnline, fetchCropSuggestions]);

  // Fetch Thermal/Weather Data & Reverse Geocoding
  useEffect(() => {
    try {
      const p = localStorage.getItem('projectName');
      if (p) setProjectName(p);
      const c = localStorage.getItem('sense_crop_label');
      if (c) setCropLabel(c);
      const rc = localStorage.getItem('sense_reading_context');
      if (rc && ['soil', 'air', 'canopy', 'fruit', 'other'].includes(rc)) setReadingContext(rc as ReadingContext);
      const hs = localStorage.getItem('sense_harvest_status');
      if (hs && ['in_soil', 'harvested'].includes(hs)) setHarvestStatus(hs as HarvestStatus);
    } catch {}

    if (!navigator.geolocation) {
      setLocationError("Geolocation is not supported by your browser");
      setLocationName("UNSUPPORTED");
      return;
    }

    let mounted = true;
    const controller = new AbortController();
    const timeoutMs = 8000;
    const timeout = window.setTimeout(() => controller.abort(), timeoutMs);

    navigator.geolocation.getCurrentPosition(
      async (position) => {
        try {
          const { latitude, longitude } = position.coords;

          // Basic validation to avoid malformed coordinates being used in fetch URLs.
          const isValidCoord = (lat: number, lon: number) => {
            return Number.isFinite(lat) && Number.isFinite(lon) && lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180;
          };

          if (!isValidCoord(latitude, longitude)) {
            console.warn('Received invalid geolocation coordinates, skipping remote requests', { latitude, longitude });
            if (!mounted) return;
            setLocationError('Invalid GPS coordinates');
            setLocationName('UNKNOWN LOCATION');
            return;
          }

          if (!mounted) return;
          setLocationCoords({ lat: latitude, lng: longitude });

          // 1. Fetch Weather (fail gracefully, log detailed error)
          try {
            const weatherUrl = `https://api.open-meteo.com/v1/forecast?latitude=${encodeURIComponent(latitude)}&longitude=${encodeURIComponent(longitude)}&current=temperature_2m,relative_humidity_2m,surface_pressure`;
            const res = await fetch(weatherUrl, { method: 'GET', signal: controller.signal });
            if (!res.ok) {
              const txt = await res.text().catch(() => null);
              console.error('Weather API returned non-OK:', res.status, txt);
            } else {
              const data = await res.json().catch((e) => { throw e; });
              if (data && data.current) {
                if (!mounted) return;
                setWeatherData({
                  temperature: data.current.temperature_2m,
                  humidity: data.current.relative_humidity_2m,
                  pressure: typeof data.current.surface_pressure === 'number' ? data.current.surface_pressure : null,
                });
              }
            }
          } catch (err: any) {
            // Provide more visibility into the failure
            if (err && err.name === 'AbortError') {
              console.error('Weather fetch aborted (timeout)');
            } else {
              console.error('Weather fetch failed:', err && err.name, err && err.message, err);
            }
          }

          // 2. Fetch Location Name (Reverse Geocoding) — fail independently of weather
          try {
            const geoUrl = `https://api.bigdatacloud.net/data/reverse-geocode-client?latitude=${encodeURIComponent(latitude)}&longitude=${encodeURIComponent(longitude)}&localityLanguage=en`;
            const geoRes = await fetch(geoUrl, { method: 'GET', signal: controller.signal });
            if (!geoRes.ok) {
              const txt = await geoRes.text().catch(() => null);
              console.error('Reverse-geocode API returned non-OK:', geoRes.status, txt);
              if (!mounted) return;
              setLocationName(`${latitude.toFixed(2)}, ${longitude.toFixed(2)}`);
            } else {
              const geoData = await geoRes.json().catch((e) => { throw e; });
              if (!mounted) return;
              if (geoData.city || geoData.locality) {
                setLocationName(`${geoData.principalSubdivision || geoData.countryCode}, ${geoData.city || geoData.locality}`.toUpperCase());
              } else {
                setLocationName(`${latitude.toFixed(2)}, ${longitude.toFixed(2)}`);
              }
            }
          } catch (err: any) {
            if (err && err.name === 'AbortError') {
              console.error('Reverse-geocode fetch aborted (timeout)');
            } else {
              console.error('Reverse-geocode fetch failed:', err && err.name, err && err.message, err);
            }
            if (!mounted) return;
            setLocationName(`${latitude.toFixed(2)}, ${longitude.toFixed(2)}`);
          }

        } catch (err) {
          console.error("Failed to fetch environmental data:", err);
          if (!mounted) return;
          setLocationError("Failed to fetch environmental data");
          setLocationName("UNKNOWN LOCATION");
        }
      },
      (err) => {
        console.error("Geolocation error:", err);
        if (!mounted) return;
        setLocationError("Location access denied");
        setLocationName("LOCATION DENIED");
      }
    );

    return () => {
      mounted = false;
      controller.abort();
      clearTimeout(timeout);
    };
  }, []);

  const [isGeneratingReport, setIsGeneratingReport] = useState(false);

  const captureScanImage = () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return null;
    const videoWidth = video.videoWidth || video.clientWidth;
    const videoHeight = video.videoHeight || video.clientHeight;
    if (!videoWidth || !videoHeight) return null;
    const container = video.parentElement;
    const containerWidth = container?.clientWidth || video.clientWidth || videoWidth;
    const containerHeight = container?.clientHeight || video.clientHeight || videoHeight;
    const targetAspect = containerWidth > 0 && containerHeight > 0 ? containerWidth / containerHeight : (4 / 3);
    const videoAspect = videoWidth / videoHeight;
    let sx = 0;
    let sy = 0;
    let sWidth = videoWidth;
    let sHeight = videoHeight;
    if (videoAspect > targetAspect) {
      sWidth = Math.round(videoHeight * targetAspect);
      sx = Math.round((videoWidth - sWidth) / 2);
    } else if (videoAspect < targetAspect) {
      sHeight = Math.round(videoWidth / targetAspect);
      sy = Math.round((videoHeight - sHeight) / 2);
    }
    const outputWidth = 960;
    const outputHeight = Math.round(outputWidth / targetAspect);
    const canvas = document.createElement('canvas');
    canvas.width = outputWidth;
    canvas.height = outputHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(video, sx, sy, sWidth, sHeight, 0, 0, outputWidth, outputHeight);
    return canvas.toDataURL('image/jpeg', 0.85);
  };

  // Handle Scanning Logic
  const submitScan = async (readingsArg?: SensorHistoryPoint[]) => {
    if (!isConnected || isScanning || baselineActive) return;

    const readings = readingsArg ?? scanSensorHistory;

    if (readings.length < MIN_TIME_SERIES_POINTS) {
      setDiagnosis('Scan Error');
      setDiagnosisDetails(`Please collect at least ${MIN_TIME_SERIES_POINTS} sensor readings before submitting a scan. Try scanning for a few more seconds.`);
      setIsScanCollecting(false);
      return;
    }

    setIsScanning(true);
    setDiagnosis('Scanning...');
    setDiagnosisDetails(null);
    setConfidence(null);

    let finalDiagnosis = 'Healthy';

    if (backendOnline) {
      // ── Block simulation data from being saved ─────────────────────────
      if (hardwareMode === 'simulation') {
        await new Promise(resolve => setTimeout(resolve, 1500));
        // Palm Oil FFB contextual simulation
        if (harvestStatus === 'harvested') {
          // Harvested: elevated MQ-2 with normal MQ-3/MQ-135 = bruising/shock
          setSensorData({ mq2: 48, mq3: 15, mq135: 26 });
          finalDiagnosis = 'Accelerated Post-Harvest Degradation (Bruising)';
          setDiagnosisDetails('⚠ Simulation mode — Harvested Palm Oil FFB showing elevated MQ-2 (ethylene surge from bruising). Process immediately.');
        } else if (harvestStatus === 'in_soil') {
          // In-soil: elevated MQ-2 with normal MQ-3/MQ-135 = waterlogging
          setSensorData({ mq2: 55, mq3: 18, mq135: 45 });
          finalDiagnosis = 'Abiotic Stress: Severe Waterlogging';
          setDiagnosisDetails('⚠ Simulation mode — In-soil plant showing anaerobic root conditions (methanogenesis). Check drainage.');
        } else {
          const r = Math.random();
          if (r > 0.6) {
            finalDiagnosis = 'Confirmed Blight';
            setDiagnosisDetails('⚠ Simulation mode — data NOT saved. Connect WiFi/USB hardware to persist real scans.');
          } else if (r > 0.3) {
            finalDiagnosis = 'High Ethanol - Fermentation/Rot';
            setDiagnosisDetails('⚠ Simulation mode — data NOT saved. Connect WiFi/USB hardware to persist real scans.');
          } else {
            finalDiagnosis = 'Healthy';
            setDiagnosisDetails('⚠ Simulation mode — data NOT saved. Connect WiFi/USB hardware to persist real scans.');
          }
        }
        setDiagnosis(finalDiagnosis);
        setIsScanning(false);
        setIsScanCollecting(false);
        setScanSensorHistory([]);
        return;
      }

      // ── Real ML inference via backend (baseline-aware) ───────────────
      try {
        const imageData = captureScanImage();
        const payload: any = {
          mq2: sensorData.mq2,
          mq3: sensorData.mq3,
          mq135: sensorData.mq135,
          temperature: weatherData?.temperature ?? null,
          humidity: weatherData?.humidity ?? null,
          pressure: weatherData?.pressure ?? null,
          baseline: baselineAverage ?? null,
          baseline_name: baselineAverageName ?? null,
          baseline_last_captured: baselineLastCaptured ?? null,
          image_data: imageData,
          project_name: projectName || null,
          location_name: locationName || null,
          latitude: locationCoords?.lat ?? null,
          longitude: locationCoords?.lng ?? null,
          crop_label: cropLabel.trim() || null,
          reading_context: readingContext || null,
          harvest_status: harvestStatus || null,
          source: hardwareMode === 'wifi' ? 'wifi' : hardwareMode === 'usb' ? 'usb' : null,
          sensor_history: readings,
        };

        const res = await fetch('/api/scans', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (!res.ok) {
          let detail = `Scan API returned ${res.status}`;
          try {
            const errBody = await res.json();
            if (errBody?.detail) detail = errBody.detail;
          } catch { /* non-JSON body */ }
          throw new Error(detail);
        }
        const scanResult = await res.json();
        finalDiagnosis = scanResult.diagnosis_display ?? scanResult.diagnosis;
        setDiagnosis(scanResult.diagnosis_display ?? scanResult.diagnosis);
        setDiagnosisDetails(scanResult.details ?? null);
        setConfidence(scanResult.confidence ?? null);
        fetchScans(0);
        fetchCropSuggestions();
      } catch (err: any) {
        finalDiagnosis = 'Scan Error';
        setDiagnosis('Scan Error');
        const msg = err?.message || '';
        setDiagnosisDetails(
          msg && msg !== 'Scan API returned 422'
            ? msg
            : 'Could not reach backend. Is the server running on port 8000?'
        );
      }
    } else {
      if (wandIp) {
        fetch(`http://${wandIp}/?status=scanning`).catch(() => {});
      }
      await new Promise(resolve => setTimeout(resolve, 1500));
      // Palm Oil FFB contextual simulation when backend offline
      if (harvestStatus === 'harvested') {
        finalDiagnosis = 'Accelerated Post-Harvest Degradation (Bruising)';
        setDiagnosisDetails('Harvested Palm Oil FFB showing elevated MQ-2 (ethylene surge from bruising). Process immediately.');
        if (!wandIp) setSensorData({ mq2: 48, mq3: 15, mq135: 26 });
      } else if (harvestStatus === 'in_soil') {
        finalDiagnosis = 'Abiotic Stress: Severe Waterlogging';
        setDiagnosisDetails('In-soil plant showing anaerobic root conditions (methanogenesis). Check drainage.');
        if (!wandIp) setSensorData({ mq2: 55, mq3: 18, mq135: 45 });
      } else {
        const r = Math.random();
        if (r > 0.6) {
          finalDiagnosis = 'Confirmed Blight';
          setDiagnosisDetails('Elevated VOC readings combined with combustion gas traces suggest fungal infection. Immediate attention recommended.');
          if (!wandIp) setSensorData({ mq2: 45, mq3: 60, mq135: 280 });
        } else if (r > 0.3) {
          finalDiagnosis = 'High Ethanol - Fermentation/Rot';
          setDiagnosisDetails('High alcohol vapor levels indicate active fermentation or decay process. Check for rotting tissue.');
          if (!wandIp) setSensorData({ mq2: 20, mq3: 350, mq135: 120 });
        } else {
          finalDiagnosis = 'Healthy';
          setDiagnosisDetails('All olfactory sensor readings indicate healthy sample status. Continue standard monitoring.');
          if (!wandIp) setSensorData({ mq2: 10, mq3: 15, mq135: 40 });
        }
      }
      setDiagnosis(finalDiagnosis);
    }

    if (wandIp) {
      const ledStatus = isDiagnosisOperationalAlert(finalDiagnosis) ? 'alert' : 'ready';
      fetch(`http://${wandIp}/?status=${ledStatus}`).catch(() => {});
    }

    setIsScanning(false);
    setIsScanCollecting(false);
    setScanSensorHistory([]);
  };

  // Deterministic sampler: snapshot `sensorDataRef` at a fixed interval while collecting.
  // This is more reliable than relying on sensorData change events alone.
  useEffect(() => {
    if (!isScanCollecting) {
      if (scanSamplerRef.current) {
        window.clearInterval(scanSamplerRef.current);
        scanSamplerRef.current = null;
      }
      return;
    }

    const SAMPLE_MS = 250; // configurable sample rate (ms)
    // Start interval sampler
    scanSamplerRef.current = window.setInterval(() => {
      setScanSensorHistory(prev => {
        if (prev.length >= MIN_TIME_SERIES_POINTS) {
          // stop sampler
          if (scanSamplerRef.current) {
            window.clearInterval(scanSamplerRef.current);
            scanSamplerRef.current = null;
          }
          return prev;
        }
        const now = new Date().toISOString(); // use ms-resolution timestamp
        const latest = sensorDataRef.current;
        const updated = [...prev, { time: now, mq2: latest.mq2, mq3: latest.mq3, mq135: latest.mq135 }];
        const readingsLeft = Math.max(0, MIN_TIME_SERIES_POINTS - updated.length);
        setScanCollectCountdown(readingsLeft);
        setDiagnosisDetails(readingsLeft > 0
          ? `Collecting sensor readings. Please hold the scanner steady... (${readingsLeft} left)`
          : 'Collection complete. Submitting scan...');
        if (updated.length >= MIN_TIME_SERIES_POINTS) {
          setTimeout(() => submitScan(updated), 300);
        }
        return updated;
      });
    }, SAMPLE_MS);

    return () => {
      if (scanSamplerRef.current) {
        window.clearInterval(scanSamplerRef.current);
        scanSamplerRef.current = null;
      }
    };
  }, [isScanCollecting]);


  if (activeTab === 'home') {
    return (
      <LandingPage 
        onStart={() => setActiveTab('csto')} 
        onViewScanner={() => setActiveTab('dashboard')} 
      />
    );
  }

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 font-sans selection:bg-emerald-500/30 pb-12">
      {/* Top Navigation Bar */}
      <header className="border-b border-zinc-800 bg-zinc-950/80 backdrop-blur-xl sticky top-0 z-50">
        <div className="max-w-5xl mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center">
              <Activity className="w-5 h-5 text-emerald-500" />
            </div>
            <div>
              <h1 className="font-bold tracking-tight text-zinc-100 leading-tight">CONTROL HUB</h1>
              <p className="text-[9px] font-mono text-zinc-500 uppercase tracking-widest">Sense By TUAI</p>
            </div>
          </div>
          
          <div className="flex items-center gap-3">
            <div className="hidden md:flex items-center gap-3 mr-4 text-xs font-mono text-zinc-400">
              <div className="flex items-center gap-1.5 bg-zinc-900 px-2.5 py-1.5 rounded-md border border-zinc-800">
                <MapPin className="w-3.5 h-3.5 text-emerald-500" />
                {locationName}
              </div>
              <div className="flex items-center gap-1.5 bg-zinc-900 px-2.5 py-1.5 rounded-md border border-zinc-800">
                <Clock className="w-3.5 h-3.5 text-emerald-500" />
                {time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
              </div>
            </div>

            {backendOnline && (
              <div className="hidden sm:flex items-center gap-1.5 bg-emerald-500/10 border border-emerald-500/20 px-2.5 py-1 rounded-full">
                <div className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                <span className="text-[10px] font-mono text-emerald-400 uppercase tracking-wider">ML Online</span>
              </div>
            )}

            <button 
              onClick={() => setShowHardwareModal(true)}
              className={cn(
                "flex items-center gap-2 px-3 py-1.5 rounded-full border text-xs font-mono uppercase tracking-wider transition-colors cursor-pointer",
                hardwareMode !== 'simulation' && isLive ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400" :
                isConnected ? "bg-blue-500/10 border-blue-500/20 text-blue-400" : 
                "bg-amber-500/10 border-amber-500/20 text-amber-400"
              )}
            >
              {hardwareMode !== 'simulation' && isLive ? <Wifi className="w-3.5 h-3.5" /> : isConnected ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">
                {hardwareMode === 'usb' ? 'USB Serial' : hardwareMode === 'wifi' ? (wandIp ? (isLive ? 'Wand Linked (Live)' : 'Wand Unreachable') : 'WiFi (no IP)') : 'Simulation'}
              </span>
              {hardwareError && (
                <span className="hidden sm:inline ml-3 text-xs font-mono text-rose-400">{hardwareError}</span>
              )}
            </button>
          </div>
        </div>
        
        {/* Mobile Location/Time Bar */}
        <div className="md:hidden border-t border-zinc-800/50 bg-zinc-900/30 px-4 py-2 flex justify-between items-center text-[10px] font-mono text-zinc-400">
          <div className="flex items-center gap-1.5 truncate mr-2">
            <MapPin className="w-3 h-3 text-emerald-500 shrink-0" /> <span className="truncate">{locationName}</span>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <Clock className="w-3 h-3 text-emerald-500" /> {time.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          </div>
        </div>
      </header>

      {/* Tab Navigation */}
      <nav className="border-b border-zinc-800 bg-zinc-950/90 sticky top-16 z-40 backdrop-blur-xl">
        <div className="max-w-5xl mx-auto px-4 flex overflow-x-auto no-scrollbar">
          {(['home', 'dashboard', 'csto', 'explore', 'diagnostics'] as ActiveTab[]).map(tab => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={cn(
                "px-4 py-3 text-xs font-mono uppercase tracking-widest border-b-2 transition-colors whitespace-nowrap",
                activeTab === tab
                  ? (tab === 'diagnostics' ? "border-purple-500 text-purple-400" : "border-emerald-500 text-emerald-400")
                  : "border-transparent text-zinc-500 hover:text-zinc-300"
              )}
            >
              {tab === 'home' ? 'Home' : tab === 'dashboard' ? 'Scanner' : tab === 'label' ? 'Label' : tab === 'review' ? 'Review' : tab === 'explore' ? 'Explore' : tab === 'train' ? 'Train' : tab === 'diagnostics' ? 'Diagnostics' : 'CSTO'}
            </button>
          ))}
        </div>
      </nav>

      <AnimatePresence mode="wait">
        
      </AnimatePresence>

      {/* Hardware Settings Modal */}
      <AnimatePresence>
        {showHardwareModal && (
          <HardwareSettingsModal
            onClose={(mode, ip) => {
              if (mode) setHardwareMode(mode);
              if (ip !== undefined) setWandIp(ip);
              setShowHardwareModal(false);
            }}
            currentMode={hardwareMode}
            currentIp={wandIp}
            backendOnline={backendOnline}
          />
        )}
      </AnimatePresence>

      {activeTab === 'dashboard' && (
      <main className="max-w-5xl mx-auto p-4 py-6">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          
          {/* Left Column: Camera Feed & Hardware Specs */}
          <div className="lg:col-span-7 flex flex-col gap-6">
            <div className="flex-1 min-h-100 lg:min-h-125 relative">
              <CameraFeed isScanning={isScanning} diagnosis={diagnosis} videoRef={videoRef} isExpertMode={isExpertMode} />
              {/* Scan Button Overlay (mobile/sm) or below (lg) */}
              <div
                className={
                  cn(
                    "z-20",
                    "lg:static lg:mt-6 lg:flex lg:justify-center lg:items-center",
                    "absolute bottom-24 left-1/2 -translate-x-1/2",
                    "lg:translate-x-0 lg:bottom-0 lg:left-0"
                  )
                }
              >
                <button
                  onClick={handleScan}
                  disabled={(hardwareMode !== 'simulation' && !isConnected) || isScanning || baselineActive || isScanCollecting}
                  className={cn(
                    "relative group flex items-center justify-center w-20 h-20 rounded-full border-4 transition-all duration-300 shadow-2xl",
                    !isConnected ? "border-zinc-700 opacity-50 cursor-not-allowed" :
                    isScanning ? "border-emerald-500/50 scale-95" : "border-emerald-500 hover:scale-105 hover:border-emerald-400"
                  )}
                >
                  <div className={cn(
                    "absolute inset-1 rounded-full transition-all duration-300",
                    !isConnected ? "bg-zinc-800" :
                    isScanning ? "bg-emerald-500/20 animate-pulse" : "bg-emerald-500/10 group-hover:bg-emerald-500/20"
                  )} />
                  <div className={cn(
                    "w-12 h-12 rounded-full transition-all duration-300 z-10 flex items-center justify-center",
                    !isConnected ? "bg-zinc-700" :
                    isScanning ? "bg-emerald-500 scale-75" : "bg-emerald-500"
                  )}>
                    {!isScanning && isConnected && <Crosshair className="w-6 h-6 text-zinc-950" />}
                  </div>
                </button>
                {isScanCollecting && (
                  <div className="mt-2 text-xs font-mono text-amber-400 animate-pulse">
                    Collecting sensor data: {scanCollectCountdown} reading{scanCollectCountdown === 1 ? '' : 's'} left
                    <div className="bg-zinc-900 border border-zinc-800 rounded px-2 py-1 mt-2 text-amber-300">
                      <div>DEBUG: scanSensorHistory.length = {scanSensorHistory.length}</div>
                      <div>DEBUG: isScanCollecting = {String(isScanCollecting)}</div>
                      <div>DEBUG: sensorData = {JSON.stringify(sensorData)}</div>
                    </div>
                  </div>
                )}
                {/* Persistent diagnostics panel (toggleable) */}
                {showDebugPanel && (
                  <div className="mt-3 w-full bg-zinc-900/40 border border-zinc-800 rounded-md p-3 text-xs font-mono text-zinc-300">
                    <div className="flex items-center justify-between mb-2">
                      <div className="text-amber-300">Diagnostics</div>
                      <button onClick={() => setShowDebugPanel(false)} className="text-[10px] text-zinc-400 hover:text-zinc-200">Hide</button>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <div>backendOnline:</div><div className="text-right">{String(backendOnline)}</div>
                      <div>isConnected:</div><div className="text-right">{String(isConnected)}</div>
                      <div>hardwareMode:</div><div className="text-right">{hardwareMode}</div>
                      <div>isLive:</div><div className="text-right">{String(isLive)}</div>
                      <div>isScanning:</div><div className="text-right">{String(isScanning)}</div>
                      <div>isScanCollecting:</div><div className="text-right">{String(isScanCollecting)}</div>
                      <div>scanSensorHistory.len:</div><div className="text-right">{scanSensorHistory.length}</div>
                      <div>sensorHistory.len:</div><div className="text-right">{sensorHistory.length}</div>
                    </div>
                    <div className="mt-2 text-[11px] text-amber-300">
                      <div>Last scanSensorHistory (up to 3): {scanSensorHistory.length ? JSON.stringify(scanSensorHistory.slice(-3)) : '[]'}</div>
                      <div className="mt-1">Last sensorHistory (up to 3): {sensorHistory.length ? JSON.stringify(sensorHistory.slice(-3)) : '[]'}</div>
                    </div>
                  </div>
                )}
                {/* Baseline controls */}
                <div className="mt-3 flex flex-col items-center text-center">
                  {!baselineActive ? (
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => { setBaselineSamples([]); setBaselineSecondsLeft(300); setBaselineActive(true); }}
                        className="text-xs font-mono px-3 py-2 rounded-md bg-zinc-900/60 border border-zinc-800 text-zinc-300 hover:bg-zinc-800"
                      >Start Baseline (5:00)</button>
                      {baselineAverage && (
                        <div className="flex items-center gap-2">
                          <button
                            onClick={() => { setBaselineAverage(null); setBaselineAverageName(null); setBaselineLastCaptured(null); localStorage.removeItem('baselineAverage'); localStorage.removeItem('baselineAverageName'); localStorage.removeItem('baselineLastCaptured'); }}
                            className="text-xs font-mono px-3 py-2 rounded-md bg-zinc-900/40 border border-zinc-800 text-rose-400"
                          >Reset</button>

                          <button
                            onClick={handleSaveBaseline}
                            disabled={isSavingBaseline}
                            className={cn(
                              "text-xs font-mono px-3 py-2 rounded-md border",
                              isSavingBaseline ? "bg-zinc-900/20 border-zinc-800/30 text-zinc-500 cursor-not-allowed" : "bg-zinc-900/40 border border-zinc-800 text-emerald-400"
                            )}
                          >{isSavingBaseline ? 'Saving…' : 'Save'}</button>

                          <button
                            onClick={handleSaveBaselineAsLabeledSample}
                            disabled={!backendOnline || isSavingBaselineSample}
                            className={cn(
                              "text-xs font-mono px-3 py-2 rounded-md border",
                              (!backendOnline || isSavingBaselineSample) ? "bg-zinc-900/20 border-zinc-800/30 text-zinc-500 cursor-not-allowed" : "bg-zinc-900/40 border border-zinc-800 text-emerald-400"
                            )}
                          >{isSavingBaselineSample ? 'Saving…' : 'Save as Sample'}</button>

                          {savedBaselines && savedBaselines.length > 0 && (
                            <div className="flex items-center gap-2">
                              <select value={selectedBaselineId ?? ''} onChange={(e) => setSelectedBaselineId(e.target.value ? Number(e.target.value) : null)} className="text-xs font-mono px-2 py-2 rounded-md bg-zinc-900/60 border border-zinc-800 text-zinc-300">
                                <option value=''>Saved</option>
                                {savedBaselines.map((b:any) => (
                                  <option key={b.id} value={b.id}>{b.name}</option>
                                ))}
                              </select>
                              <button onClick={() => applySavedBaseline(selectedBaselineId)} className="text-xs font-mono px-3 py-2 rounded-md bg-zinc-900/40 border border-zinc-800 text-emerald-400">Apply</button>
                              <button onClick={handleEditSelectedBaseline} disabled={!selectedBaselineId || isSavingBaseline} className={cn("text-xs font-mono px-3 py-2 rounded-md border", (!selectedBaselineId || isSavingBaseline) ? "bg-zinc-900/20 border-zinc-800/30 text-zinc-500 cursor-not-allowed" : "bg-zinc-900/40 border border-zinc-800 text-emerald-400")}>Edit</button>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="flex items-center gap-3">
                      <div className="text-xs font-mono bg-zinc-900/60 px-3 py-2 rounded-md border border-zinc-800">
                        Baseline: {Math.floor(baselineSecondsLeft/60).toString().padStart(1,'0')}:{(baselineSecondsLeft%60).toString().padStart(2,'0')}
                      </div>
                      <button
                        onClick={() => { setBaselineActive(false); setBaselineSecondsLeft(300); setBaselineSamples([]); }}
                        className="text-xs font-mono px-3 py-2 rounded-md bg-rose-600/10 border border-rose-600/20 text-rose-400"
                      >Cancel</button>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Hardware Specs Panel */}
            <div className="bg-zinc-900/30 border border-zinc-800/50 rounded-2xl p-4">
              <div className="flex flex-col sm:flex-row gap-6 items-start sm:items-center justify-between">
                <div className="flex-1">
                  <h2 className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mb-3 flex items-center gap-2">
                    <Cpu className="w-4 h-4" />
                    The Wand (Connected Hardware)
                  </h2>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] text-zinc-400 font-mono">
                     <div className="flex items-center gap-2 bg-zinc-950/50 p-2.5 rounded-lg border border-zinc-800/50">
                       <Cpu className="w-3.5 h-3.5 text-emerald-500 shrink-0"/> Arduino Uno R4 WiFi
                     </div>
                     <div className="flex items-center gap-2 bg-zinc-950/50 p-2.5 rounded-lg border border-zinc-800/50">
                       <Battery className="w-3.5 h-3.5 text-emerald-500 shrink-0"/> 5000mAh 18650 Li-Ion
                     </div>
                     <div className="flex items-center gap-2 bg-zinc-950/50 p-2.5 rounded-lg border border-zinc-800/50">
                       <Shield className="w-3.5 h-3.5 text-emerald-500 shrink-0"/> Stainless Micromesh
                     </div>
                     <div className="flex items-center gap-2 bg-zinc-950/50 p-2.5 rounded-lg border border-zinc-800/50">
                       <Crosshair className="w-3.5 h-3.5 text-emerald-500 shrink-0"/> ASA/PETG Body
                     </div>
                  </div>
                </div>
                
                <div className="flex flex-col items-center gap-2 bg-zinc-950/50 p-3 rounded-xl border border-zinc-800/50">
                  <div className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest flex items-center gap-1.5">
                    <Grid3X3 className="w-3.5 h-3.5" />
                    12x8 Matrix Sync
                  </div>
                  <LedMatrix status={matrixStatus} />
                </div>
              </div>
            </div>
          </div>

          {/* Right Column: Data & Analysis */}
          <div className="lg:col-span-5 flex flex-col gap-6">

            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-4">
              <h2 className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mb-3">Scan metadata (optional)</h2>
              <p className="text-[10px] font-mono text-zinc-500 mb-3 leading-relaxed">
                Tag crop or fruit and where you sampled (soil headspace, canopy air, etc.). Values are stored with each scan and exports.
              </p>
              <div className="space-y-3">
                <div>
                  <label className="text-[10px] font-mono text-zinc-500 block mb-1">Crop / species</label>
                  <input
                    value={cropLabel}
                    onChange={(e) => setCropLabel(e.target.value)}
                    onBlur={() => { try { localStorage.setItem('sense_crop_label', cropLabel.trim()); } catch {} }}
                    list="sense-crop-suggestions"
                    maxLength={150}
                    placeholder="e.g. Tomato, oil palm, mango"
                    className="w-full bg-zinc-950/50 border border-zinc-800 rounded-lg px-3 py-2 text-xs font-mono text-zinc-200 focus:outline-none focus:border-emerald-500/40"
                  />
                  {cropSuggestions.length > 0 && (
                    <datalist id="sense-crop-suggestions">
                      {cropSuggestions.map((crop) => (
                        <option key={crop} value={crop} />
                      ))}
                    </datalist>
                  )}
                </div>
                <div>
                  <label className="text-[10px] font-mono text-zinc-500 block mb-1">Reading context</label>
                  <select
                    value={readingContext}
                    onChange={(e) => {
                      const v = e.target.value as ReadingContext | "";
                      setReadingContext(v);
                      try { if (v) localStorage.setItem('sense_reading_context', v); else localStorage.removeItem('sense_reading_context'); } catch {}
                    }}
                    className="w-full bg-zinc-950/50 border border-zinc-800 rounded-lg px-3 py-2 text-xs font-mono text-zinc-200 focus:outline-none focus:border-emerald-500/40"
                  >
                    <option value="">— Not set —</option>
                    <option value="soil">Soil / headspace</option>
                    <option value="air">Ambient air</option>
                    <option value="canopy">Canopy / foliage</option>
                    <option value="fruit">Fruit / tissue</option>
                    <option value="other">Other</option>
                  </select>
                </div>
                <div>
                  <label className="text-[10px] font-mono text-zinc-500 block mb-1">Harvest status (for Palm Oil FFB)</label>
                  <select
                    value={harvestStatus}
                    onChange={(e) => {
                      const v = e.target.value as HarvestStatus | "";
                      setHarvestStatus(v);
                      try { if (v) localStorage.setItem('sense_harvest_status', v); else localStorage.removeItem('sense_harvest_status'); } catch {}
                    }}
                    className="w-full bg-zinc-950/50 border border-zinc-800 rounded-lg px-3 py-2 text-xs font-mono text-zinc-200 focus:outline-none focus:border-emerald-500/40"
                  >
                    <option value="">— Not set —</option>
                    <option value="in_soil">🌳 In Soil (attached to tree)</option>
                    <option value="harvested">🧺 Harvested (detached bunch)</option>
                  </select>
                  <p className="text-[10px] font-mono text-zinc-600 mt-1.5">
                    Affects MQ-2 interpretation: waterlogging vs. bruising
                  </p>
                </div>
                <div>
                  <label className="text-[10px] font-mono text-zinc-500 block mb-1">Project name (filters lists & exports)</label>
                  <div className="flex gap-2">
                    <input
                      value={projectName}
                      onChange={(e) => setProjectName(e.target.value)}
                      maxLength={100}
                      placeholder="Field trial, farm block…"
                      className="flex-1 bg-zinc-950/50 border border-zinc-800 rounded-lg px-3 py-2 text-xs font-mono text-zinc-200 focus:outline-none focus:border-emerald-500/40"
                    />
                    <button
                      type="button"
                      onClick={() => { try { localStorage.setItem('projectName', projectName.trim()); alert('Project saved locally'); } catch {} }}
                      className="shrink-0 text-xs font-mono px-3 py-2 rounded-lg border border-zinc-700 bg-zinc-900 text-zinc-300 hover:border-zinc-500"
                    >Save</button>
                  </div>
                </div>
              </div>
            </div>
            
            {/* Data Fusion Card */}
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 backdrop-blur-sm relative overflow-hidden">
              <div className="absolute top-0 left-0 w-full h-1 bg-linear-to-r from-emerald-500 via-blue-500 to-rose-500 opacity-50" />
              
              <h2 className="text-xs font-mono text-zinc-500 uppercase tracking-widest mb-3 flex items-center gap-2">
                <Activity className="w-4 h-4" />
                {isExpertMode ? "Data Fusion Engine (Expert)" : "Sample Health Status"}
              </h2>
              <p className="text-[11px] font-mono text-zinc-400 mb-6 leading-relaxed border-b border-zinc-800/50 pb-4">
                {isExpertMode 
                  ? "GPS, THERMAL (Simulated), and OLFACTORY (Wand) inputs combine to produce the OVERALL STATUS." 
                  : "Live environmental analysis detecting pathogens and air quality."}
              </p>
              
              {(() => {
                const diagnosisTone = getDiagnosisTone(diagnosis);
                return (
              <div className="flex items-start gap-4 mb-6">
                <div className={cn(
                  "w-12 h-12 rounded-xl flex items-center justify-center shrink-0 border",
                  diagnosis === 'Waiting for Scan...' || diagnosis === 'Scanning...' ? "bg-blue-500/10 border-blue-500/20 text-blue-500" :
                  diagnosisTone === 'healthy' ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-500" :
                  diagnosisTone === 'warning' ? "bg-orange-500/10 border-orange-500/20 text-orange-500" :
                  "bg-rose-500/10 border-rose-500/20 text-rose-500"
                )}>
                  {diagnosis === 'Waiting for Scan...' ? <Activity className="w-6 h-6" /> :
                   diagnosis === 'Scanning...' ? <Activity className="w-6 h-6 animate-pulse" /> :
                   diagnosisTone === 'healthy' ? <CheckCircle2 className="w-6 h-6" /> :
                   <AlertTriangle className="w-6 h-6" />}
                </div>
                <div>
                  <div className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mb-1">Overall Status</div>
                  <div className={cn(
                    "text-xl font-bold leading-tight",
                    diagnosisTone === 'alert' ? "text-rose-400" :
                    diagnosisTone === 'warning' ? "text-orange-400" : "text-zinc-100"
                  )}>
                    {diagnosis}
                  </div>
                </div>
              </div>
                );
              })()}

              {diagnosisDetails && (
                <div className="mb-4 p-4 bg-zinc-950/50 border border-zinc-800/50 rounded-xl text-sm text-zinc-300 leading-relaxed">
                  {diagnosisDetails}
                </div>
              )}

              {isExpertMode && confidence && (
                <div className="mb-6 space-y-3 p-4 bg-zinc-950/80 border border-zinc-800 rounded-xl">
                  <div className="flex items-center gap-2 mb-2">
                    <Cpu className="w-4 h-4 text-purple-500" />
                    <span className="text-[10px] font-mono text-purple-400 uppercase tracking-widest">ML Confidence & Feature Weights</span>
                  </div>
                  <ConfidenceBar label="Healthy" value={confidence.healthy} colorClass="bg-emerald-500" />
                  <ConfidenceBar label="Fungal Blight" value={confidence.fungal_blight} colorClass="bg-red-500" />
                  <ConfidenceBar label="Ferment / Rot" value={confidence.fermentation_rot} colorClass="bg-amber-500" />
                  <ConfidenceBar label="Harvest Shock" value={confidence.harvest_shock} colorClass="bg-orange-500" />
                  <ConfidenceBar label="Unripe" value={confidence.unripe} colorClass="bg-yellow-500" />
                  
                  {diagnosis !== 'Healthy' && diagnosis !== 'Waiting for Scan...' && (
                    <div className="mt-4 pt-3 border-t border-zinc-800/80">
                      <div className="text-[10px] font-mono text-emerald-400 uppercase tracking-widest mb-2">Biochemist Breakdown</div>
                      <p className="text-[11px] font-mono text-zinc-400 leading-relaxed">
                        {diagnosis.toLowerCase().includes('blight')
                          ? `Significant elevated VOCs (MQ135: ${sensorData.mq135}ppm) paired with trace combustible gases (MQ2: ${sensorData.mq2}ppm) suggests the pathogen is actively breaking down cell walls, releasing complex alkanes and localized heat.`
                          : diagnosis.toLowerCase().includes('bruising')
                          ? `Elevated ethylene (MQ2: ${sensorData.mq2}ppm) with normal alcohols (MQ3: ${sensorData.mq3}ppm) and VOCs (MQ135: ${sensorData.mq135}ppm) indicates mechanical shock and early lipolysis. Process immediately to prevent oil quality loss.`
                          : diagnosis.toLowerCase().includes('unripe')
                          ? `Low ethanol (MQ3: ${sensorData.mq3}ppm) and muted VOC development (MQ135: ${sensorData.mq135}ppm) indicate the fruit is still immature and has not entered an active ripening or decay phase.`
                          : `High concentrations of ethanol vapor (MQ3: ${sensorData.mq3}ppm) confirm anaerobic respiration. The high sugar content in the tissue is being rapidly fermented by opportunistic yeasts/bacteria.`}
                      </p>
                    </div>
                  )}
                </div>
              )}

              {baselineAverage && (
                <div className="mb-4 p-3 bg-zinc-950/50 border border-zinc-800/50 rounded-xl text-xs font-mono flex items-center justify-between">
                  <div>
                    <div className="text-[10px] text-zinc-400 uppercase">Baseline (ambient)</div>
                    <div className="text-sm font-mono text-zinc-100 tabular-nums">
                      MQ2: {baselineAverage.mq2.toFixed(0)} · MQ3: {baselineAverage.mq3.toFixed(0)} · MQ135: {baselineAverage.mq135.toFixed(0)}
                    </div>
                    <div className="text-[10px] text-zinc-500 mt-1">{baselineLastCaptured ? new Date(baselineLastCaptured).toLocaleString() : ''}</div>
                  </div>
                  <div className="flex flex-col gap-2">
                    <button onClick={() => { setBaselineSamples([]); setBaselineSecondsLeft(300); setBaselineActive(true); }} className="text-xs font-mono px-3 py-2 rounded-md bg-zinc-800/50 border border-zinc-700 text-zinc-300">Re-run</button>
                    <button onClick={() => { setBaselineAverage(null); setBaselineAverageName(null); setBaselineLastCaptured(null); localStorage.removeItem('baselineAverage'); localStorage.removeItem('baselineAverageName'); localStorage.removeItem('baselineLastCaptured'); }} className="text-xs font-mono px-3 py-2 rounded-md bg-zinc-900/50 border border-zinc-700 text-rose-400">Reset</button>
                  </div>
                </div>
              )}

              <AnimatePresence>
                {diagnosis !== 'Waiting for Scan...' && diagnosis !== 'Scanning...' && (
                  <motion.button 
                    onClick={generateReport}
                    disabled={isGeneratingReport}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="w-full flex items-center justify-center gap-2 bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 disabled:cursor-not-allowed text-zinc-950 font-bold py-3 px-4 rounded-xl transition-colors shadow-[0_0_20px_rgba(16,185,129,0.2)]"
                  >
                    {isGeneratingReport ? <Activity className="w-5 h-5 animate-spin" /> : <FileText className="w-5 h-5" />}
                    {isGeneratingReport ? 'Generating...' : 'Generate Report'}
                  </motion.button>
                )}
              </AnimatePresence>
            </div>

            {/* Olfactory Data (The Wand) */}
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 backdrop-blur-sm">
              <div className="flex items-center justify-between mb-6">
                <h2 className="text-xs font-mono text-zinc-500 uppercase tracking-widest flex items-center gap-2">
                  <Wind className="w-4 h-4" />
                  {isExpertMode ? 'Raw Sensor Data (Wand)' : 'Environment Checks'}
                </h2>
                <div className="flex items-center gap-1.5">
                  <div className={cn("w-2 h-2 rounded-full", (wandIp && isLive) ? "bg-emerald-500 animate-pulse" : isConnected ? "bg-blue-500 animate-pulse" : "bg-zinc-600")} />
                  <span className="text-[10px] font-mono text-zinc-500 uppercase">{wandIp && isLive ? 'Live Sensor Data' : 'Simulated Data'}</span>
                </div>
              </div>

              {isExpertMode ? (
                <div className="space-y-4">
                  <BaselineCorrectedSensorBar 
                    sensor="mq2"
                    label="MQ-2" 
                    value={sensorData.mq2}
                    baseline={baselineAverage?.mq2 ?? null}
                    max={500}
                    colorClass="bg-purple-500"
                  />
                  <BaselineCorrectedSensorBar 
                    sensor="mq3"
                    label="MQ-3" 
                    value={sensorData.mq3}
                    baseline={baselineAverage?.mq3 ?? null}
                    max={500}
                    colorClass="bg-rose-500"
                  />
                  <BaselineCorrectedSensorBar 
                    sensor="mq135"
                    label="MQ-135" 
                    value={sensorData.mq135}
                    baseline={baselineAverage?.mq135 ?? null}
                    max={500}
                    colorClass="bg-amber-500"
                  />
                  {!baselineAverage && (
                    <div className="p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg">
                      <div className="flex items-center gap-2 text-amber-400 text-xs font-mono">
                        <AlertTriangle className="w-4 h-4" />
                        <span>No baseline set. Click "Start Baseline (5:00)" below for accurate readings.</span>
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div className="bg-zinc-950/50 py-4 px-2 rounded-xl border border-zinc-800 flex flex-col items-center">
                    <span className="text-[10px] uppercase font-mono tracking-widest text-zinc-500 mb-2">Fire Risk</span>
                    {sensorData.mq2 > 50 ? <span className="text-amber-500 font-bold text-sm">WARNING</span> : <span className="text-emerald-500 font-bold text-sm">SECURE</span>}
                  </div>
                  <div className="bg-zinc-950/50 py-4 px-2 rounded-xl border border-zinc-800 flex flex-col items-center">
                    <span className="text-[10px] uppercase font-mono tracking-widest text-zinc-500 mb-2">Fermentation</span>
                    {sensorData.mq3 > 100 ? <span className="text-rose-500 font-bold text-sm">DETECTED</span> : <span className="text-emerald-500 font-bold text-sm">CLEAR</span>}
                  </div>
                  <div className="bg-zinc-950/50 py-4 px-2 rounded-xl border border-zinc-800 flex flex-col items-center">
                    <span className="text-[10px] uppercase font-mono tracking-widest text-zinc-500 mb-2">Air Quality</span>
                    {sensorData.mq135 > 150 ? <span className="text-amber-500 font-bold text-sm">POOR</span> : <span className="text-emerald-500 font-bold text-sm">GOOD</span>}
                  </div>
                </div>
              )}

              {/* Playback Controls */}
              <div className="mt-6 p-3 bg-zinc-950/50 border border-zinc-800 rounded-xl">
                <div className="flex items-center justify-between mb-3">
                  <div className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest">History Playback</div>
                  <div className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest">
                    {playbackMode ? 'Playback' : 'Live'}
                  </div>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <label className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest">
                    Start
                    <input
                      type="datetime-local"
                      value={playbackStart}
                      onChange={(e) => setPlaybackStart(e.target.value)}
                      className="mt-1 w-full bg-zinc-950/50 border border-zinc-800 rounded-md px-2 py-1 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
                    />
                  </label>
                  <label className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest">
                    End
                    <input
                      type="datetime-local"
                      value={playbackEnd}
                      onChange={(e) => setPlaybackEnd(e.target.value)}
                      className="mt-1 w-full bg-zinc-950/50 border border-zinc-800 rounded-md px-2 py-1 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
                    />
                  </label>
                </div>
                <div className="flex flex-wrap gap-2 items-center mt-3">
                  <button
                    onClick={loadPlaybackHistory}
                    disabled={!backendOnline || isLoadingPlayback}
                    className="px-3 py-1.5 rounded-md text-xs font-mono uppercase tracking-wider border border-zinc-700 bg-zinc-900/50 text-zinc-300 hover:border-zinc-500 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {isLoadingPlayback ? 'Loading…' : 'Load History'}
                  </button>
                  <button
                    onClick={() => setIsPlaying(p => !p)}
                    disabled={!playbackMode || playbackData.length === 0}
                    className="px-3 py-1.5 rounded-md text-xs font-mono uppercase tracking-wider border border-emerald-500/30 bg-emerald-500/10 text-emerald-400 hover:border-emerald-500/60 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {isPlaying ? 'Pause' : 'Play'}
                  </button>
                  <button
                    onClick={stopPlayback}
                    disabled={!playbackMode}
                    className="px-3 py-1.5 rounded-md text-xs font-mono uppercase tracking-wider border border-amber-500/30 bg-amber-500/10 text-amber-400 hover:border-amber-500/60 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    Stop
                  </button>
                  <button
                    onClick={exitPlayback}
                    disabled={!playbackMode}
                    className="px-3 py-1.5 rounded-md text-xs font-mono uppercase tracking-wider border border-blue-500/30 bg-blue-500/10 text-blue-400 hover:border-blue-500/60 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    Live
                  </button>
                  <select
                    value={playbackSpeed}
                    onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
                    disabled={!playbackMode}
                    className="ml-auto bg-zinc-950/50 border border-zinc-800 rounded-md px-2 py-1 text-xs text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50 disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {[0.25, 0.5, 1, 2, 4].map(s => (
                      <option key={s} value={s}>{s}x</option>
                    ))}
                  </select>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, playbackData.length - 1)}
                  value={playbackIndex}
                  onChange={(e) => setPlaybackIndex(Number(e.target.value))}
                  disabled={!playbackMode || playbackData.length === 0}
                  className="mt-3 w-full"
                />
                <div className="mt-1 text-[10px] font-mono text-zinc-500">
                  {playbackMode && playbackData.length
                    ? `Frame ${playbackIndex + 1} / ${playbackData.length}`
                    : 'Live stream active'}
                </div>
              </div>

              {/* Real-time Line Chart */}
              <div className="h-48 mt-8 w-full">
                <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 1, height: 1 }}>
                  <LineChart data={sensorHistory} margin={{ top: 5, right: 5, left: -25, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#27272a" vertical={false} />
                    <XAxis dataKey="time" stroke="#52525b" fontSize={10} tickMargin={8} />
                    <YAxis stroke="#52525b" fontSize={10} domain={[0, 500]} tickCount={6} tickFormatter={(val) => `${Math.round((val/500)*100)}%`} />
                    <Tooltip 
                      contentStyle={{ backgroundColor: '#09090b', borderColor: '#27272a', borderRadius: '8px', fontSize: '12px' }}
                      itemStyle={{ color: '#e4e4e7' }}
                      formatter={(value: number) => [`${Math.round((value/500)*100)}%`, undefined]}
                    />
                    <Legend wrapperStyle={{ fontSize: '10px', paddingTop: '10px' }} />
                    <Brush dataKey="time" height={30} stroke="#52525b" fill="#09090b" tickFormatter={() => ''} />
                    <Line type="monotone" dataKey="mq2" name="MQ-2" stroke="#a855f7" strokeWidth={2} dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="mq3" name="MQ-3" stroke="#f43f5e" strokeWidth={2} dot={false} isAnimationActive={false} />
                    <Line type="monotone" dataKey="mq135" name="MQ-135" stroke="#f59e0b" strokeWidth={2} dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Thermal Data (Smartphone Simulated) */}
            <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-6 backdrop-blur-sm">
              <h2 className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mb-3 flex items-center gap-3 leading-relaxed">
                <Thermometer className="w-4 h-4 shrink-0" />
                <div className="flex flex-col">
                  <span className="uppercase text-[11px]">Thermal Data</span>
                  <div className="mt-1">
                    <span className={cn(
                      "text-xs font-mono px-2 py-0.5 rounded-md border",
                      (hardwareMode !== 'simulation' && isLive) ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400" :
                      (hardwareMode !== 'simulation' && !isLive) ? "bg-amber-500/10 border-amber-500/20 text-amber-400" :
                      "bg-zinc-800/20 border-zinc-700 text-zinc-300"
                    )}>
                      {hardwareMode !== 'simulation'
                        ? (isLive ? 'Source: Wand (BME280) — live' : 'Source: Wand (BME280) — unreachable')
                        : 'Source: Open-Meteo (fused)'}
                    </span>
                  </div>
                </div>
              </h2>

              {locationError ? (
                <div className="text-sm text-amber-400/80 bg-amber-400/10 border border-amber-400/20 rounded-lg p-3 flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  <p>{locationError}</p>
                </div>
              ) : weatherData ? (
                <div className="grid grid-cols-3 gap-4">
                  <div className="bg-zinc-950 border border-zinc-800 rounded-xl p-4 flex flex-col items-center justify-center text-center">
                    <Thermometer className="w-6 h-6 text-orange-400 mb-2" />
                    <span className="text-2xl font-semibold text-zinc-100">{weatherData.temperature.toFixed(1)}°C</span>
                    <span className="text-[10px] font-mono text-zinc-500 uppercase tracking-wider mt-1">Ambient Temp</span>
                  </div>
                  <div className="bg-zinc-950 border border-zinc-800 rounded-xl p-4 flex flex-col items-center justify-center text-center">
                    <Droplets className="w-6 h-6 text-blue-400 mb-2" />
                    <span className="text-2xl font-semibold text-zinc-100">{weatherData.humidity}%</span>
                    <span className="text-[10px] font-mono text-zinc-500 uppercase tracking-wider mt-1">Relative Humidity</span>
                  </div>
                  <div className="bg-zinc-950 border border-zinc-800 rounded-xl p-4 flex flex-col items-center justify-center text-center">
                    <Gauge className="w-6 h-6 text-emerald-400 mb-2" />
                    <span className="text-2xl font-semibold text-zinc-100">
                      {weatherData.pressure !== null ? `${weatherData.pressure.toFixed(2)} hPa` : 'N/A'}
                    </span>
                    <span className="text-[10px] font-mono text-zinc-500 uppercase tracking-wider mt-1">Pressure</span>
                  </div>
                </div>
              ) : (
                <div className="flex items-center justify-center py-8">
                  <div className="flex items-center gap-2 text-zinc-500">
                    <MapPin className="w-4 h-4 animate-bounce" />
                    <span className="text-sm font-mono">Locating...</span>
                  </div>
                </div>
              )}
            </div>

          </div>
        </div>
      </main>
      )}

      
      <AnimatePresence>
        {scanDetailId && (
          <div key={`scan-detail-${scanDetailId}`}>
            <ScanDetail
              scanId={scanDetailId}
              onClose={() => setScanDetailId(null)}
              backendOnline={backendOnline}
              savedBaselines={savedBaselines}
              applySavedBaseline={applySavedBaseline}
              onSaved={() => { fetchScans(scansPage); setScanDetailId(null); }}
              isExpertMode={isExpertMode}
              onAskCsto={(id) => { console.log('[App] onAskCsto called with scan', id); setCstoScanId(id); setScanDetailId(null); setActiveTab('csto'); }}
            />
          </div>
        )}
      </AnimatePresence>
      
      {activeTab === 'explore' && (
        <ExplorePanel 
          backendOnline={backendOnline} 
          onSelectForCsto={(id) => { setCstoScanId(id); setActiveTab('csto'); }}
        />
      )}
      
      {activeTab === 'csto' && (
        <main className="max-w-5xl mx-auto p-4 py-6 h-[calc(100vh-120px)]">
          <ChatAdvisor initialScanId={cstoScanId} onClearScanId={() => setCstoScanId(null)} backendOnline={backendOnline} />
        </main>
      )}
      {activeTab === 'diagnostics' && (
        <ModelDiagnosticsPanel backendOnline={backendOnline} />
      )}
    </div>
  );
}
