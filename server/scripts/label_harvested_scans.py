"""
Auto-label all unlabeled harvested Palm Oil FFB scans using CSTO Rule B.

Rule B — Harvested / Detached FFB:
1. MQ-3 > 150  → fermentation_rot (active fermentation)
2. MQ-135 > 180 → fungal_blight (fungal/bacterial colonization)
3. MQ-2 > 40 with normal MQ-3/MQ-135 → harvest_shock (bruising)
4. Otherwise → healthy
"""
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from server.db.models import Scan

DB_PATH = Path(__file__).parent.parent / "data" / "sensebytuai.db"
engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionLocal = sessionmaker(bind=engine)


def classify_harvested(scan: Scan) -> tuple[str, int, str]:
    mq2 = scan.mq2
    mq3 = scan.mq3
    mq135 = scan.mq135

    if mq3 > 150:
        label = "fermentation_rot"
        severity = 3
        note = (
            f"[CSTO Rule B — Harvested FFB] MQ-3 ({mq3:.1f} ppm) > 150 indicates active fermentation. "
            "Sugars are converting to ethanol; tissue is actively spoiling. Process immediately."
        )
    elif mq135 > 180:
        label = "fungal_blight"
        severity = 3
        note = (
            f"[CSTO Rule B — Harvested FFB] MQ-135 ({mq135:.1f} ppm) > 180 indicates fungal/bacterial colonization. "
            "Complex decay VOCs and ammonia from protein breakdown detected. Isolate affected bunches."
        )
    elif mq2 > 40 and mq3 <= 150 and mq135 <= 180:
        label = "harvest_shock"
        severity = 2
        note = (
            f"[CSTO Rule B — Harvested FFB] Elevated MQ-2 ({mq2:.1f} ppm) with normal MQ-3 ({mq3:.1f} ppm) "
            f"and MQ-135 ({mq135:.1f} ppm) indicates harvest shock/bruising. Ethylene surge from mechanical damage. "
            "Process immediately to prevent oil quality loss."
        )
    else:
        label = "healthy"
        severity = 0
        note = (
            f"[CSTO Rule B — Harvested FFB] All readings within normal range "
            f"(MQ-2: {mq2:.1f}, MQ-3: {mq3:.1f}, MQ-135: {mq135:.1f}). No post-harvest degradation detected."
        )

    return label, severity, note


def main():
    db = SessionLocal()
    try:
        rows = (
            db.query(Scan)
            .filter(Scan.harvest_status == "harvested")
            .filter(Scan.label.is_(None))
            .all()
        )

        if not rows:
            print("No unlabeled harvested scans found.")
            return

        print(f"Found {len(rows)} unlabeled harvested scan(s). Labeling…")

        counts: dict[str, int] = {}
        for scan in rows:
            label, severity, note = classify_harvested(scan)
            scan.label = label
            scan.severity = severity
            scan.notes = note
            counts[label] = counts.get(label, 0) + 1
            print(f"  Scan #{scan.id} → {label} (MQ2={scan.mq2:.1f}, MQ3={scan.mq3:.1f}, MQ135={scan.mq135:.1f})")

        db.commit()
        print("\nDone. Summary:")
        for lbl, cnt in counts.items():
            print(f"  {lbl}: {cnt}")
    except Exception as exc:
        db.rollback()
        print(f"Error: {exc}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
