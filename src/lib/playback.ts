import { formatKlDateTime } from './utils';

export const PLAYBACK_CACHE_KEY = 'sensorHistoryCache';

export type HistoryRow = {
  timestamp: string;
  mq2?: number;
  mq3?: number;
  mq135?: number;
};

export type ReplayPoint = {
  time: string;
  mq2: number;
  mq3: number;
  mq135: number;
};

export type ReplayCache = {
  data?: ReplayPoint[];
};

export function loadReplayCache(): ReplayPoint[] | null {
  try {
    const raw = localStorage.getItem(PLAYBACK_CACHE_KEY);
    if (!raw) return null;
    const parsed: ReplayCache = JSON.parse(raw);
    if (Array.isArray(parsed.data)) return parsed.data;
    return null;
  } catch {
    return null;
  }
}

export async function fetchTimeseries(backendOnline: boolean): Promise<ReplayPoint[]> {
  try {
    if (backendOnline) {
      const res = await fetch('/api/sensors/history?max_points=5000');
      if (!res.ok) return [];
      const rows: HistoryRow[] = await res.json();
      return rows.map((r) => ({
        time: formatKlDateTime(r.timestamp),
        mq2: r.mq2 ?? 0,
        mq3: r.mq3 ?? 0,
        mq135: r.mq135 ?? 0,
      }));
    }

    const cached = loadReplayCache();
    return cached ?? [];
  } catch {
    return [];
  }
}
