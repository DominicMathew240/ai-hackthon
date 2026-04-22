from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from server.ml import features as feat
from server.ml.inference import predict as predict_sensor

PredictedClass = Literal["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]


_NEUTRAL_HEALTHY = {
    "mq2": 18.0,
    "mq3": 16.0,
    "mq135": 55.0,
}


def _argmax_class(conf: dict[str, float]) -> PredictedClass:
    best = "healthy"
    best_v = float(conf.get("healthy", 0.0))
    for k in ("fungal_blight", "fermentation_rot", "harvest_shock", "unripe"):
        v = float(conf.get(k, 0.0))
        if v > best_v:
            best, best_v = k, v
    return best  # type: ignore[return-value]


def _clip01(x: float) -> float:
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return float(x)


def _one_predict(
    mq2: float,
    mq3: float,
    mq135: float,
    *,
    temperature: Optional[float],
    humidity: Optional[float],
    pressure: Optional[float],
) -> tuple[PredictedClass, dict[str, float], float]:
    out = predict_sensor(
        float(mq2),
        float(mq3),
        float(mq135),
        temperature=temperature,
        humidity=humidity,
        pressure=pressure,
    )
    conf = out.get("confidence") if isinstance(out, dict) else None
    conf = conf if isinstance(conf, dict) else {}
    if not conf:
        pc: PredictedClass = "healthy"
        conf = {"healthy": 0.0, "fungal_blight": 0.0, "fermentation_rot": 0.0, "harvest_shock": 0.0, "unripe": 0.0}
    else:
        pc = _argmax_class(conf)
    base_pred_prob = float(conf.get(pc, 0.0))
    return pc, conf, base_pred_prob


@dataclass(frozen=True)
class XAIResult:
    scan_id: int
    diagnosis: str
    predicted_class: PredictedClass
    confidence: dict[str, float] | None
    summary: str
    evidence: list[dict]
    experts: dict[str, str]
    disclaimers: list[str]


def explain_scan(
    *,
    scan_id: int,
    mq2: float,
    mq3: float,
    mq135: float,
    diagnosis: str | None = None,
    temperature: Optional[float] = None,
    humidity: Optional[float] = None,
    pressure: Optional[float] = None,
) -> XAIResult:
    meta = feat.load_meta()
    dims = feat.feature_dims(meta)
    imp = meta.get("env_imputation") or dict(feat.DEFAULT_IMPUTE)

    predicted_class, conf, base_pred_prob = _one_predict(
        mq2, mq3, mq135,
        temperature=temperature,
        humidity=humidity,
        pressure=pressure,
    )
    diagnosis_out = str(diagnosis or _diagnosis_label(predicted_class))

    evidence: list[dict] = []

    for name in ("mq2", "mq3", "mq135"):
        occluded_val = float(_NEUTRAL_HEALTHY[name])
        omq2, omq3, omq135 = float(mq2), float(mq3), float(mq135)
        if name == "mq2":
            omq2 = occluded_val
        elif name == "mq3":
            omq3 = occluded_val
        else:
            omq135 = occluded_val
        occl = predict_sensor(
            omq2, omq3, omq135,
            temperature=temperature,
            humidity=humidity,
            pressure=pressure,
        )
        occl_conf = occl.get("confidence") if isinstance(occl, dict) else {}
        occl_pred_prob = float(occl_conf.get(predicted_class, 0.0))
        delta = max(0.0, base_pred_prob - occl_pred_prob)
        evidence.append({
            "feature": name,
            "original_value": float({"mq2": mq2, "mq3": mq3, "mq135": mq135}[name]),
            "occluded_value": occluded_val,
            "predicted_class": predicted_class,
            "predicted_prob_base": _clip01(base_pred_prob),
            "predicted_prob_occluded": _clip01(occl_pred_prob),
            "delta": _clip01(delta),
        })

    if dims >= 9:
        env_occlusions = [
            ("temperature", temperature, float(imp.get("temperature", feat.DEFAULT_IMPUTE["temperature"]))),
            ("humidity", humidity, float(imp.get("humidity", feat.DEFAULT_IMPUTE["humidity"]))),
            ("pressure", pressure, float(imp.get("pressure", feat.DEFAULT_IMPUTE["pressure"]))),
        ]
        for fname, cur, occ in env_occlusions:
            ot, oh, op = temperature, humidity, pressure
            if fname == "temperature":
                ot = occ
            elif fname == "humidity":
                oh = occ
            else:
                op = occ
            occl = predict_sensor(
                float(mq2), float(mq3), float(mq135),
                temperature=ot,
                humidity=oh,
                pressure=op,
            )
            occl_conf = occl.get("confidence") if isinstance(occl, dict) else {}
            occl_pred_prob = float(occl_conf.get(predicted_class, 0.0))
            delta = max(0.0, base_pred_prob - occl_pred_prob)
            evidence.append({
                "feature": fname,
                "original_value": float(cur) if cur is not None else float(occ),
                "occluded_value": float(occ),
                "predicted_class": predicted_class,
                "predicted_prob_base": _clip01(base_pred_prob),
                "predicted_prob_occluded": _clip01(occl_pred_prob),
                "delta": _clip01(delta),
            })

    evidence.sort(key=lambda e: float(e.get("delta", 0.0)), reverse=True)

    top = evidence[0]["feature"] if evidence else "mq135"
    top_delta = float(evidence[0]["delta"]) if evidence else 0.0
    confidence_pct = int(round(_clip01(base_pred_prob) * 100))

    summary = (
        f"Prediction: {diagnosis_out} ({confidence_pct}% confidence). "
        f"Most influential input: {str(top).upper()} "
        f"(importance ≈ {int(round(top_delta * 100))}% by occlusion test)."
    )

    experts = {
        "biologist": (
            f"{diagnosis_out} is consistent with the VOC/gas signature detected. "
            "Use this as a screening signal, then confirm with visible symptoms and field context "
            "(leaf lesions, mold, tissue softness, odor)."
        ),
        "chemist": (
            "These MQ sensors respond to mixtures of volatile compounds, not a single chemical. "
            f"The model relied most on {str(top).upper()}, which suggests that signal drove the decision. "
            "Treat this as a proxy signal and avoid over-interpreting single-sensor readings."
        ),
        "agronomist": (
            "Recommended next steps: allow the fruit to ripen further before harvest or sale, and re-check readings as sugars and VOCs develop."
            if predicted_class == "unripe"
            else
            "Recommended next steps: isolate the affected area, reduce moisture/humidity exposure if relevant, "
            "and inspect neighboring plants. If symptoms match blight/rot, remove affected material and document conditions."
            if predicted_class != "harvest_shock"
            else "Recommended next steps: process the harvested fruit immediately to prevent lipolysis and oil quality loss. "
            "Check handling procedures to reduce mechanical bruising in future harvests."
        ),
        "ml_expert": (
            f"Local XAI: occlusion — replace one input with a neutral value and measure drop in predicted-class probability. "
            f"Predicted class: {predicted_class} (p={_clip01(base_pred_prob):.2f}). "
            + (f" Model uses {dims} features (MQ + BME280 z-scores)." if dims >= 9 else " Model uses 6 MQ-derived features.")
        ),
        "image_processing": (
            "Image is used here for documentation and quality checks (not for prediction). "
            "Ensure good lighting, avoid motion blur, keep the subject centered, and capture multiple angles if possible."
        ),
        "full_stack": (
            "Workflow: (1) review XAI evidence + image QC, (2) assign ground-truth label, "
            "(3) accumulate labeled samples, (4) retrain model in the Train tab, and (5) re-check confidence distribution."
        ),
    }

    disclaimers = [
        "Prediction uses MQ gas sensors"
        + (" and BME280 (temperature, humidity, pressure) when the trained model includes env features." if dims >= 9 else ".")
        + " The photo is not used for prediction.",
        "Occlusion importance is an approximate, local explanation (not a guarantee of causality).",
    ]

    return XAIResult(
        scan_id=scan_id,
        diagnosis=diagnosis_out,
        predicted_class=predicted_class,
        confidence={k: float(conf.get(k, 0.0)) for k in ("healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe")},
        summary=summary,
        evidence=evidence,
        experts=experts,
        disclaimers=disclaimers,
    )


_DISPLAY = {
    "healthy": "Healthy",
    "fungal_blight": "Confirmed Blight",
    "fermentation_rot": "High Ethanol - Fermentation/Rot",
    "harvest_shock": "Accelerated Post-Harvest Degradation (Bruising)",
    "unripe": "Unripe",
}


def _diagnosis_label(pc: PredictedClass) -> str:
    return _DISPLAY.get(pc, "Unknown")
