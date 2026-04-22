"""MQ + environment (BME280) feature construction for training and inference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import server.ml.sensor_config as sensor_config
from server.ml.sensor_config import DEFAULT_IMPUTE  # noqa: F401 — re-exported for callers

MODELS_DIR = Path(__file__).parent.parent / "data" / "models"
META_PATH = MODELS_DIR / "metadata.json"


def mq_part(mq2: float, mq3: float, mq135: float) -> list[float]:
    mq2c = max(mq2, 0.01)
    mq3c = max(mq3, 0.01)
    mq135c = max(mq135, 0.01)
    return [
        float(mq2),
        float(mq3),
        float(mq135),
        min(mq3c / mq2c, 100.0),
        min(mq135c / mq2c, 100.0),
        min(mq135c / mq3c, 100.0),
    ]


def load_meta() -> dict:
    if META_PATH.exists():
        try:
            return json.loads(META_PATH.read_text())
        except Exception:
            pass
    return {}


def feature_dims(meta: Optional[dict] = None) -> int:
    m = meta if meta is not None else load_meta()
    return int(m.get("feature_dims", 6))


def env_z_scores(
    temperature: Optional[float],
    humidity: Optional[float],
    pressure: Optional[float],
    meta: dict,
) -> tuple[float, float, float]:
    imp = meta.get("env_imputation") or DEFAULT_IMPUTE
    norm = meta.get("env_norm") or {}
    mean = list(norm.get("mean", [
        sensor_config.ENV_TEMP_DEFAULT,
        sensor_config.ENV_HUM_DEFAULT,
        sensor_config.ENV_PRES_DEFAULT,
    ]))
    std = list(norm.get("std", [10.0, 15.0, 10.0]))
    defaults_mean = [
        sensor_config.ENV_TEMP_DEFAULT,
        sensor_config.ENV_HUM_DEFAULT,
        sensor_config.ENV_PRES_DEFAULT,
    ]
    defaults_std = [10.0, 15.0, 10.0]
    for i in range(3):
        if i >= len(mean):
            mean.append(defaults_mean[i])
        if i >= len(std):
            std.append(defaults_std[i])
    t = float(temperature) if temperature is not None else float(imp.get("temperature", DEFAULT_IMPUTE["temperature"]))
    h = float(humidity) if humidity is not None else float(imp.get("humidity", DEFAULT_IMPUTE["humidity"]))
    p = float(pressure) if pressure is not None else float(imp.get("pressure", DEFAULT_IMPUTE["pressure"]))
    out = []
    for val, mn, sd in ((t, mean[0], std[0]), (h, mean[1], std[1]), (p, mean[2], std[2])):
        s = float(sd) if sd and float(sd) > 1e-9 else 1e-6
        out.append((float(val) - float(mn)) / s)
    return out[0], out[1], out[2]


def vector_nd(
    mq2: float,
    mq3: float,
    mq135: float,
    temperature: Optional[float],
    humidity: Optional[float],
    pressure: Optional[float],
    meta: dict,
) -> tuple[np.ndarray, int]:
    dims = feature_dims(meta)
    mq = mq_part(mq2, mq3, mq135)
    if dims >= 9:
        zt, zh, zp = env_z_scores(temperature, humidity, pressure, meta)
        return np.array(mq + [zt, zh, zp], dtype=np.float32).reshape(1, -1), 9
    return np.array(mq, dtype=np.float32).reshape(1, -1), 6


def compute_env_imputation_and_norm(
    rows: List[Tuple[Optional[float], Optional[float], Optional[float]]],
) -> Tuple[dict, List[float], List[float]]:
    """Median imputation per channel, then mean/std on imputed env for z-scoring."""

    def _median(vals: List[Optional[float]]) -> Optional[float]:
        arr = [float(v) for v in vals if v is not None]
        if not arr:
            return None
        return float(np.median(arr))

    temps = [r[0] for r in rows]
    hums = [r[1] for r in rows]
    press = [r[2] for r in rows]
    mt, mh, mp = _median(temps), _median(hums), _median(press)
    imp = {
        "temperature": mt if mt is not None else DEFAULT_IMPUTE["temperature"],
        "humidity": mh if mh is not None else DEFAULT_IMPUTE["humidity"],
        "pressure": mp if mp is not None else DEFAULT_IMPUTE["pressure"],
    }
    imputed = []
    for t, h, p in rows:
        imputed.append(
            [
                float(t) if t is not None else imp["temperature"],
                float(h) if h is not None else imp["humidity"],
                float(p) if p is not None else imp["pressure"],
            ]
        )
    env_arr = np.array(imputed, dtype=np.float64)
    mean = env_arr.mean(axis=0).tolist()
    std = (env_arr.std(axis=0) + 1e-6).tolist()
    return imp, mean, std
