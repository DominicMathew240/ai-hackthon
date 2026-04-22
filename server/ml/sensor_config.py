"""
sensor_config.py — Single source of truth for VOC thresholds and sensor bounds.

Import from here everywhere; never hardcode these magic numbers elsewhere.
This keeps the system easy to tune — change a threshold once, it applies everywhere.
"""

# ── Environment imputation defaults ────────────────────────────────────────────
# Used when env data is missing (BME280 absent) during ML inference
ENV_TEMP_DEFAULT  = 25.0      # °C  (tropical ambient)
ENV_HUM_DEFAULT   = 60.0      # %RH
ENV_PRES_DEFAULT  = 1013.25   # hPa (sea level)

DEFAULT_IMPUTE = {
    "temperature": ENV_TEMP_DEFAULT,
    "humidity":    ENV_HUM_DEFAULT,
    "pressure":    ENV_PRES_DEFAULT,
}

# ── Environment plausibility bounds ────────────────────────────────────────────
# Based on BME280 operating range + realistic field deployment conditions.
# Values outside these are treated as "sensor absent" (stored as NULL, not 0).
ENV_TEMP_MIN  = -20.0    # °C
ENV_TEMP_MAX  =  80.0    # °C
ENV_HUM_MIN   =   0.0    # %
ENV_HUM_MAX   = 100.0    # %
ENV_PRES_MIN  = 870.0    # hPa  (roughly ~4000 m altitude maximum)
ENV_PRES_MAX  = 1085.0   # hPa  (extreme sea-level high pressure)

# ── VOC export signature thresholds ────────────────────────────────────────────
# Used in /api/sensors/export to label each reading with a VOC pattern.
# Ratios are mq3/mq2 and mq135/mq2 respectively.
VOC_MQ3_RATIO_THRESHOLD   = 2.0    # mq3/mq2 ≥ this → ethanol spike (fermentation)
VOC_MQ135_RATIO_THRESHOLD = 3.0    # mq135/mq2 ≥ this → bacterial VOC signal
VOC_RATIO_MAX             = 100.0  # cap raw ratios to prevent blow-up when mq2 ≈ 0

# ── Generic rule-based classification thresholds ───────────────────────────────
# Actual trigger levels used in inference.py _rule_based_fallback().
# These are the values that fire a classification, not early-warning levels.
RULE_MQ2_HIGH              =  40    # ppm — ethylene surge / soil anaerobiosis
RULE_FERMENTATION_MQ3      = 150    # ppm — active fermentation / advanced decay
RULE_FUNGAL_MQ135          = 180    # ppm — fungal/bacterial colonisation
RULE_PALM_MQ3_LIMIT        = 150    # ppm — above this → fermentation, not harvest shock
RULE_PALM_MQ135_LIMIT      = 180    # ppm — above this → fermentation, not harvest shock

# Unripe fingerprint — ALL three sensors must be below these simultaneously
RULE_UNRIPE_MQ2_MAX        =  22    # ppm
RULE_UNRIPE_MQ3_MAX        =  14    # ppm
RULE_UNRIPE_MQ135_MAX      =  45    # ppm

# ── Baseline-relative co-elevation thresholds (fractional response scale) ──────
# Applied only when a user-captured baseline exists.
# Values are fractional responses: 0.20 = 20% above baseline, 0.05 = 5% above.
FERM_DUAL_SENSOR_FRAC      =  0.20  # both MQ2 AND MQ3 > this → fermentation_rot (any crop)
PINEAPPLE_RIPE_MQ2_FRAC    =  0.05  # pineapple + MQ2 > this → Ripe

# ── Mango-specific thresholds ──────────────────────────────────────────────────
# Used by inference.py _mango_rule_based_result(). Two sets: with/without baseline.
MANGO_FERM_MQ3_WITH_BL     =  60.0  # ppm — fermentation with baseline correction
MANGO_FERM_MQ135_WITH_BL   =  40.0
MANGO_FUNGAL_MQ135_WITH_BL =  80.0
MANGO_FUNGAL_MQ3_WITH_BL   =  20.0
MANGO_FUNGAL_MQ2_WITH_BL   =  20.0
MANGO_FERM_MQ3_NO_BL       =  90.0  # ppm — fermentation without baseline
MANGO_FERM_MQ135_NO_BL     =  55.0
MANGO_FUNGAL_MQ135_NO_BL   = 110.0
MANGO_FUNGAL_MQ3_NO_BL     =  30.0
MANGO_FUNGAL_MQ2_NO_BL     =  30.0
MANGO_UNRIPE_MQ2_MAX       =  20.0  # ppm
MANGO_UNRIPE_MQ3_MAX       =  15.0
MANGO_UNRIPE_MQ135_MAX     =  45.0

# ── UI display thresholds ──────────────────────────────────────────────────────
# Amber/red badge breakpoints shown to users in the Label and Review pages.
# Keep in sync with src/lib/vocStatus.ts THRESHOLDS constant.
UI_MQ2_ELEVATED   =  40    # ppm — amber badge
UI_MQ2_CRITICAL   =  80    # ppm — red badge
UI_MQ3_ELEVATED   =  25    # ppm — early fermentation warning
UI_MQ3_CRITICAL   = 150    # ppm — active rot threshold
UI_MQ135_ELEVATED =  60    # ppm — elevated VOC
UI_MQ135_CRITICAL = 180    # ppm — fungal/bacterial colonisation
