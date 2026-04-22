import React, { useState, useEffect } from 'react';
import { motion } from 'motion/react';
import { cn } from '../../lib/utils';
import { HardwareMode } from '../../types';

type HardwareStatus = {
  mode: string;
  connected: boolean;
  port_or_ip: string;
  last_reading?: any;
  last_successful_reading?: any;
  error_count?: number;
  last_error?: string | null;
  last_changed_at?: string | null;
};

export function HardwareSettingsModal({
  onClose,
  currentMode,
  currentIp,
  backendOnline,
}: {
  onClose: (mode?: HardwareMode, ip?: string) => void;
  currentMode: HardwareMode;
  currentIp: string;
  backendOnline: boolean;
}) {
  const [mode, setMode] = useState<HardwareMode>(currentMode);
  const [wifiIp, setWifiIp] = useState(currentIp);
  const [serialPorts, setSerialPorts] = useState<string[]>([]);
  const [selectedPort, setSelectedPort] = useState('');
  const [isConnecting, setIsConnecting] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [isError, setIsError] = useState(false);
  const [diagnostics, setDiagnostics] = useState<string | null>(null);
  const [hwStatus, setHwStatus] = useState<HardwareStatus | null>(null);

  useEffect(() => {
    if (!backendOnline) return;
    let isMounted = true;
    fetch('/api/hardware/serial-ports')
      .then(r => r.json())
      .then(d => { if (isMounted) setSerialPorts(d.ports ?? []); })
      .catch(() => {});
    return () => { isMounted = false; };
  }, [backendOnline]);

  useEffect(() => {
    if (!backendOnline) return;
    let isMounted = true;
    fetch('/api/hardware/status')
      .then(r => r.json())
      .then(d => { if (isMounted) setHwStatus(d); })
      .catch(() => {});
    return () => { isMounted = false; };
  }, [backendOnline]);

  const runConnect = async () => {
    setIsConnecting(true);
    setStatusMsg(null);
    setIsError(false);
    setDiagnostics(null);

    try {
      if (backendOnline) {
        const body =
          mode === 'wifi' ? { mode: 'wifi', ip: wifiIp } :
          mode === 'usb'  ? { mode: 'usb',  port: selectedPort } :
                            { mode: 'simulation' };

        const res = await fetch('/api/hardware/connect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        const data: any = await res.json();
        if (!res.ok) {
          setIsError(true);
          let msg = 'Connection failed';
          let detail = '';
          if (data?.detail) {
            if (Array.isArray(data.detail)) {
              msg = data.detail.map((d: any) => {
                if (typeof d === 'string') return d;
                if (d && typeof d.msg === 'string') return d.msg;
                try { return JSON.stringify(d); } catch { return String(d); }
              }).join('; ');
            } else if (typeof data.detail === 'string') {
              detail = data.detail;
              msg = detail;
            } else {
              try { msg = JSON.stringify(data.detail); } catch { msg = String(data.detail); }
            }
          } else if (data?.message) {
            msg = String(data.message);
          }
          setStatusMsg(msg);
          setDiagnostics(detail || msg);
          // Refresh status so error_count is current
          try {
            const st = await fetch('/api/hardware/status').then(r => r.json());
            setHwStatus(st);
          } catch {}
          return;
        }
        setStatusMsg(String(data?.message ?? 'Connected'));
        setHwStatus(data);
        setTimeout(() => onClose(mode, mode === 'wifi' ? wifiIp : ''), 800);
      } else {
        // Backend offline fallback: WiFi direct mode only
        onClose(mode, mode === 'wifi' ? wifiIp : '');
      }
    } catch {
      setIsError(true);
      setStatusMsg('Request failed');
      setDiagnostics('Could not reach the backend server. Make sure uvicorn is running.');
    } finally {
      setIsConnecting(false);
    }
  };

  const hasHwError = hwStatus && (hwStatus.error_count ?? 0) > 0 && hwStatus.last_error;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm">
      <motion.div
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        exit={{ opacity: 0, scale: 0.95 }}
        className="w-full max-w-md bg-zinc-900 border border-zinc-700 rounded-2xl p-6 shadow-2xl"
      >
        <div className="flex items-center justify-between mb-6">
          <h2 className="font-bold text-zinc-100 font-sans">Hardware Settings</h2>
          <button onClick={() => onClose()} className="text-zinc-500 hover:text-zinc-300 transition-colors text-2xl leading-none">&times;</button>
        </div>

        <div className="space-y-5">
          {/* Current status / error warning */}
          {hwStatus && (
            <div className={cn(
              "text-xs font-mono p-3 rounded-xl border",
              hasHwError
                ? "bg-amber-500/10 border-amber-500/20 text-amber-400"
                : hwStatus.connected
                  ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400"
                  : "bg-zinc-950/50 border-zinc-800 text-zinc-400"
            )}>
              <div className="flex items-center justify-between">
                <span className="font-semibold uppercase tracking-wide">
                  {hasHwError ? 'Hardware Warning' : hwStatus.connected ? 'Connected' : 'Disconnected'}
                </span>
                <span className="text-[10px] opacity-80">{hwStatus.mode}</span>
              </div>
              {hasHwError && (
                <div className="mt-2">
                  <div className="text-amber-300/90">{hwStatus.last_error}</div>
                  <div className="mt-1 text-[10px] opacity-70">Consecutive errors: {hwStatus.error_count}</div>
                </div>
              )}
              {!hasHwError && hwStatus.port_or_ip && (
                <div className="mt-1 opacity-80">{hwStatus.port_or_ip}</div>
              )}
            </div>
          )}

          {/* Mode */}
          <div>
            <p className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mb-2">Connection Mode</p>
            <div className="grid grid-cols-3 gap-2">
              {(['wifi', 'usb', 'simulation'] as [HardwareMode, HardwareMode, HardwareMode]).map((m) => (
                <button
                  key={m}
                  onClick={() => setMode(m)}
                  className={cn(
                    "py-2.5 rounded-xl text-xs font-mono uppercase tracking-wide border transition-colors",
                    mode === m
                      ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-400"
                      : "bg-zinc-950/60 border-zinc-800 text-zinc-400 hover:border-zinc-600"
                  )}
                >
                  {m === 'wifi' ? 'WiFi' : m === 'usb' ? 'USB Serial' : 'Simulate'}
                </button>
              ))}
            </div>
          </div>

          {/* WiFi IP */}
          {mode === 'wifi' && (
            <div>
              <p className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mb-2">Arduino IP Address</p>
              <input
                type="text"
                value={wifiIp}
                onChange={e => setWifiIp(e.target.value)}
                placeholder="192.168.1.100"
                maxLength={45}
                className="w-full bg-zinc-950/80 border border-zinc-800 rounded-xl px-4 py-3 text-sm text-zinc-200 font-mono focus:outline-none focus:border-emerald-500/50"
              />
            </div>
          )}

          {/* USB Port */}
          {mode === 'usb' && (
            <div>
              <p className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest mb-2">Serial Port</p>
              {!backendOnline
                ? <p className="text-xs font-mono text-zinc-500 p-3 bg-zinc-950/50 rounded-xl">Start the backend server to detect USB ports.</p>
                : serialPorts.length === 0
                  ? <p className="text-xs font-mono text-zinc-500 p-3 bg-zinc-950/50 rounded-xl">No Arduino ports detected. Connect The Wand via USB.</p>
                  : (
                    <div className="space-y-1">
                      {serialPorts.map(p => (
                        <button
                          key={p}
                          onClick={() => setSelectedPort(p)}
                          className={cn(
                            "w-full text-left px-4 py-2.5 rounded-xl text-sm font-mono border transition-colors",
                            selectedPort === p
                              ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-400"
                              : "bg-zinc-950/50 border-zinc-800 text-zinc-400 hover:border-zinc-600"
                          )}
                        >{p}</button>
                      ))}
                    </div>
                  )
              }
            </div>
          )}

          {statusMsg && (
            <div className={cn(
              "text-xs font-mono p-3 rounded-xl border",
              isError
                ? "bg-rose-500/10 border-rose-500/20 text-rose-400"
                : "bg-emerald-500/10 border-emerald-500/20 text-emerald-400"
            )}>
              <div className="font-semibold">{isError ? 'Connection Error' : 'Success'}</div>
              <div className="mt-1 opacity-90">{statusMsg}</div>
              {isError && diagnostics && diagnostics !== statusMsg && (
                <div className="mt-2 text-[11px] opacity-80 border-t border-rose-500/20 pt-2">
                  {diagnostics}
                </div>
              )}
              {isError && (
                <div className="mt-3 flex gap-2">
                  <button
                    onClick={runConnect}
                    disabled={isConnecting}
                    className="px-3 py-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20 text-[11px] font-mono"
                  >
                    {isConnecting ? 'Retrying…' : 'Retry'}
                  </button>
                  <button
                    onClick={() => onClose()}
                    className="px-3 py-1.5 rounded-lg border border-zinc-700 bg-zinc-900/50 text-zinc-300 hover:bg-zinc-800 text-[11px] font-mono"
                  >
                    Close
                  </button>
                </div>
              )}
            </div>
          )}

          <button
            onClick={runConnect}
            disabled={
              isConnecting ||
              (mode === 'wifi' && !wifiIp.trim()) ||
              (mode === 'usb' && !selectedPort && backendOnline)
            }
            className="w-full py-3 bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 disabled:cursor-not-allowed text-zinc-950 font-bold rounded-xl transition-colors font-mono text-sm"
          >
            {isConnecting ? 'Applying…' : 'Apply'}
          </button>
        </div>
      </motion.div>
    </div>
  );
}
