import ipaddress
import re
from datetime import datetime
from typing import Optional, Literal, Dict

from pydantic import BaseModel, Field, field_validator

from server.ml.sensor_config import (
    ENV_TEMP_MIN, ENV_TEMP_MAX,
    ENV_HUM_MIN,  ENV_HUM_MAX,
    ENV_PRES_MIN, ENV_PRES_MAX,
)


# ── Sensor reading ────────────────────────────────────────────────────────────

class SensorReadingOut(BaseModel):
    id: int
    timestamp: datetime
    mq2: float
    mq3: float
    mq135: float
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    pressure: Optional[float] = None
    source: str

    model_config = {"from_attributes": True}


# ── Scan ─────────────────────────────────────────────────────────────────────

ReadingContext = Literal["soil", "air", "canopy", "fruit", "other"]

HarvestStatus = Literal["in_soil", "harvested"]


class ScanCreate(BaseModel):
    # New: time-series sensor data (list of dicts)
    sensor_history: Optional[list[dict]] = None
    mq2: float = Field(..., ge=0, le=1000)
    mq3: float = Field(..., ge=0, le=1000)
    mq135: float = Field(..., ge=0, le=1000)
    temperature: Optional[float] = Field(None, ge=ENV_TEMP_MIN, le=ENV_TEMP_MAX,
                                         description="Ambient °C; None if BME280 absent")
    humidity:    Optional[float] = Field(None, ge=ENV_HUM_MIN,  le=ENV_HUM_MAX,
                                         description="Relative humidity %; None if absent")
    pressure:    Optional[float] = Field(None, ge=ENV_PRES_MIN, le=ENV_PRES_MAX,
                                         description="hPa; None if absent")
    baseline: Optional[dict[str, float]] = None
    baseline_name: Optional[str] = Field(None, max_length=100)
    baseline_last_captured: Optional[datetime] = None
    image_data: Optional[str] = Field(None, max_length=5_000_000)
    project_name: Optional[str] = Field(None, min_length=1, max_length=100)
    location_name: Optional[str] = Field(None, min_length=1, max_length=150)
    latitude: Optional[float] = Field(None)
    longitude: Optional[float] = Field(None)
    source: Optional[str] = Field(None, pattern="^(wifi|usb|simulation)$")
    crop_label: Optional[str] = Field(None, max_length=150)
    reading_context: Optional[ReadingContext] = None
    harvest_status: Optional[HarvestStatus] = Field(None, description="For Palm Oil FFB: 'in_soil' (attached to tree) or 'harvested' (detached fruit bunch)")

    @field_validator("baseline")
    @classmethod
    def validate_baseline(cls, v: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError("baseline must be an object with mq2/mq3/mq135 numeric values")
        # ensure expected keys and sane numeric ranges
        for k in ("mq2", "mq3", "mq135"):
            if k not in v:
                raise ValueError("baseline must include mq2, mq3, mq135")
            val = v[k]
            if not isinstance(val, (int, float)) or val < 0 or val > 1000:
                raise ValueError("baseline values must be numeric between 0 and 1000")
        return v

    @field_validator("project_name")
    @classmethod
    def validate_project_name_in(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        return v or None

    @field_validator("location_name")
    @classmethod
    def validate_location_name_in(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        return v or None

    @field_validator("crop_label")
    @classmethod
    def validate_crop_label_in(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        return v or None

    @field_validator("latitude")
    @classmethod
    def validate_latitude_in(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if v < -90 or v > 90:
            raise ValueError("latitude must be between -90 and 90")
        return v

    @field_validator("longitude")
    @classmethod
    def validate_longitude_in(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if v < -180 or v > 180:
            raise ValueError("longitude must be between -180 and 180")
        return v


class ConfidenceOut(BaseModel):
    healthy: float
    fungal_blight: float
    fermentation_rot: float
    harvest_shock: float
    unripe: float


XAIExpertRole = Literal[
    "biologist",
    "chemist",
    "agronomist",
    "ml_expert",
    "image_processing",
    "full_stack",
]


XaiFeatureName = Literal["mq2", "mq3", "mq135", "temperature", "humidity", "pressure"]
XaiPredictedClass = Literal["healthy", "fungal_blight", "fermentation_rot", "harvest_shock", "unripe"]


class FeatureEvidence(BaseModel):
    feature: XaiFeatureName
    original_value: float
    occluded_value: float
    predicted_class: XaiPredictedClass
    predicted_prob_base: float
    predicted_prob_occluded: float
    delta: float  # base - occluded, clipped to >= 0


class ScanXAIOut(BaseModel):
    scan_id: int
    diagnosis: str
    predicted_class: XaiPredictedClass
    confidence: Optional[ConfidenceOut] = None
    summary: str
    evidence: list[FeatureEvidence]
    experts: dict[XAIExpertRole, str]
    disclaimers: list[str]


class ScanOut(BaseModel):
    id: int
    timestamp: datetime
    mq2: float
    mq3: float
    mq135: float
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    pressure: Optional[float] = None
    diagnosis: str
    diagnosis_display: Optional[str] = None
    confidence: Optional[ConfidenceOut] = None
    details: Optional[str] = None
    label: Optional[str] = None
    label_display: Optional[str] = None
    severity: Optional[int] = None
    notes: Optional[str] = None
    baseline: Optional[dict[str, float]] = None
    baseline_name: Optional[str] = None
    baseline_last_captured: Optional[datetime] = None
    image_file: Optional[str] = None
    image_url: Optional[str] = None
    project_name: Optional[str] = None
    location_name: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    source: Optional[str] = None
    crop_label: Optional[str] = None
    reading_context: Optional[ReadingContext] = None
    harvest_status: Optional[str] = None

    # New: time-series sensor data (list of dicts)
    sensor_history: Optional[list[dict]] = None

    model_config = {"from_attributes": True}


    @field_validator("project_name")
    @classmethod
    def validate_project_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        return v or None

    @field_validator("location_name")
    @classmethod
    def validate_location_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        return v or None

    @field_validator("crop_label")
    @classmethod
    def validate_crop_label(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        v = v.strip()
        return v or None

    @field_validator("latitude")
    @classmethod
    def validate_latitude(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if v < -90 or v > 90:
            raise ValueError("latitude must be between -90 and 90")
        return v

    @field_validator("longitude")
    @classmethod
    def validate_longitude(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if v < -180 or v > 180:
            raise ValueError("longitude must be between -180 and 180")
        return v


_ALLOWED_LABELS = frozenset(
    {"healthy", "fungal_blight", "fermentation_rot", "bacterial", "viral", "unknown", "harvest_shock", "unripe"}
)

_ALLOWED_LABELS_TEXT = ", ".join(sorted(_ALLOWED_LABELS))


def normalize_supported_label(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None

    normalized = re.sub(r"[\s-]+", "_", value.strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or None


def is_supported_label(value: Optional[str]) -> bool:
    normalized = normalize_supported_label(value)
    return bool(normalized and normalized in _ALLOWED_LABELS)


def validate_supported_label(value: Optional[str], *, field_name: str = "label") -> Optional[str]:
    if value is None:
        return None

    normalized = normalize_supported_label(value)
    if not normalized:
        raise ValueError(f"{field_name} is required")
    if normalized not in _ALLOWED_LABELS:
        raise ValueError(f"{field_name} must be one of: {_ALLOWED_LABELS_TEXT}")
    return normalized


class ScanLabel(BaseModel):
    label: Optional[str] = Field(None, min_length=1, max_length=50)
    severity: Optional[int] = Field(None, ge=0, le=5)
    notes: Optional[str] = Field(None, max_length=500)
    baseline: Optional[Dict[str, float]] = None  # mq2, mq3, mq135 baseline values
    baseline_name: Optional[str] = Field(None, max_length=100)
    baseline_last_captured: Optional[datetime] = None
    harvest_status: Optional[str] = Field(None, pattern="^(in_soil|harvested)$")

    @field_validator("label")
    @classmethod
    def validate_label(cls, v: Optional[str]) -> Optional[str]:
        return validate_supported_label(v, field_name="label")


# ── Model status ──────────────────────────────────────────────────────────────

class ModelStatusOut(BaseModel):
    version: str
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    training_samples: int
    real_training_samples: Optional[int] = None
    status: str
    message: Optional[str] = None
    last_trained: Optional[datetime] = None
    logs: Optional[list[str]] = None
    cv_scores: Optional[list[float]] = None
    per_class_metrics: Optional[dict[str, dict[str, float | int]]] = None
    confusion_matrix: Optional[dict[str, list]] = None
    dataset_summary: Optional[dict[str, object]] = None
    training_lineage: Optional[dict[str, object]] = None

    model_config = {"from_attributes": True}


# ── Baseline schemas ────────────────────────────────────────────────────────


class BaselineCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    baseline: dict[str, float]
    temperature: Optional[float] = Field(None, ge=-20, le=80, description="Ambient temperature at capture (°C)")
    humidity: Optional[float] = Field(None, ge=0, le=100, description="Relative humidity at capture (%)")
    baseline_last_captured: Optional[datetime] = None
    notes: Optional[str] = Field(None, max_length=500)

    @field_validator("baseline")
    @classmethod
    def validate_baseline(cls, v: dict[str, float]) -> dict[str, float]:
        if not isinstance(v, dict):
            raise ValueError("baseline must be an object with mq2/mq3/mq135 numeric values")
        for k in ("mq2", "mq3", "mq135"):
            if k not in v:
                raise ValueError("baseline must include mq2, mq3, mq135")
            val = v[k]
            if not isinstance(val, (int, float)) or val < 0 or val > 1000:
                raise ValueError("baseline values must be numeric between 0 and 1000")
        return v


class BaselineOut(BaseModel):
    id: int
    name: str
    baseline: dict[str, float]
    mq2: Optional[float] = None
    mq3: Optional[float] = None
    mq135: Optional[float] = None
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    baseline_last_captured: Optional[datetime] = None
    notes: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class BaselineUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    baseline: Optional[dict[str, float]] = None
    temperature: Optional[float] = Field(None, ge=-20, le=80, description="Ambient temperature at capture (°C)")
    humidity: Optional[float] = Field(None, ge=0, le=100, description="Relative humidity at capture (%)")
    baseline_last_captured: Optional[datetime] = None
    notes: Optional[str] = Field(None, max_length=500)

    @field_validator("baseline")
    @classmethod
    def validate_baseline_optional(cls, v: Optional[dict[str, float]]) -> Optional[dict[str, float]]:
        if v is None:
            return v
        if not isinstance(v, dict):
            raise ValueError("baseline must be an object with mq2/mq3/mq135 numeric values")
        for k in ("mq2", "mq3", "mq135"):
            if k not in v:
                raise ValueError("baseline must include mq2, mq3, mq135")
            val = v[k]
            if not isinstance(val, (int, float)) or val < 0 or val > 1000:
                raise ValueError("baseline values must be numeric between 0 and 1000")
        return v


# ── Hardware ──────────────────────────────────────────────────────────────────

_SERIAL_PORT_PATTERNS = [
    r"^/dev/cu\.\w[\w.-]{0,50}$",      # macOS
    r"^/dev/ttyUSB\d{1,4}$",           # Linux USB-Serial
    r"^/dev/ttyACM\d{1,4}$",           # Linux ACM (Arduino)
    r"^COM\d{1,3}$",                    # Windows
]


class HardwareConnectRequest(BaseModel):
    mode: str = Field(..., pattern="^(wifi|usb|simulation)$")
    ip: Optional[str] = Field(None, max_length=45)
    port: Optional[str] = Field(None, max_length=64)

    @field_validator("ip")
    @classmethod
    def validate_ip(cls, v: Optional[str]) -> Optional[str]:
        """Only private / loopback IPs are permitted to prevent SSRF."""
        if v is None:
            return v
        try:
            addr = ipaddress.ip_address(v)
        except ValueError:
            raise ValueError("Invalid IP address")
        if not (addr.is_private or addr.is_loopback):
            raise ValueError("Only private-network IP addresses are allowed")
        return v

    @field_validator("port")
    @classmethod
    def validate_port(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if not any(re.match(p, v) for p in _SERIAL_PORT_PATTERNS):
            raise ValueError("Invalid or disallowed serial port path")
        return v


class HardwareStatusOut(BaseModel):
    mode: str
    connected: bool
    port_or_ip: str
    last_reading: Optional[dict] = None
    last_successful_reading: Optional[dict] = None
    error_count: int = 0
    last_error: Optional[str] = None
    last_changed_at: Optional[datetime] = None
