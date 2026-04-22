#!/usr/bin/env python3
"""
Batch relabeling script for harvested produce.

Usage:
    # Preview changes (dry run)
    python server/scripts/relabel_harvested.py --dry-run
    
    # Apply labels with default confidence threshold (0.6)
    python server/scripts/relabel_harvested.py
    
    # Apply with higher confidence threshold
    python server/scripts/relabel_harvested.py --min-confidence 0.75
    
    # Label only Palm Oil crops
    python server/scripts/relabel_harvested.py --crop "Palm Oil"
    
    # Label only harvested items
    python server/scripts/relabel_harvested.py --harvest-status harvested

"""
import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from server.db.database import SessionLocal
from server.db.models import Scan
from server.ml.auto_label import infer_label_from_scan


def main():
    parser = argparse.ArgumentParser(
        description="Auto-label harvested produce based on MQ sensor patterns"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without applying them"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.6,
        help="Minimum confidence threshold (0-1) to apply label"
    )
    parser.add_argument(
        "--crop",
        type=str,
        default=None,
        help="Filter by crop label (substring match)"
    )
    parser.add_argument(
        "--harvest-status",
        type=str,
        choices=["harvested", "in_soil"],
        default=None,
        help="Filter by harvest status"
    )
    parser.add_argument(
        "--include-labeled",
        action="store_true",
        help="Include scans that already have labels"
    )
    parser.add_argument(
        "--include-calibration",
        action="store_true",
        help="Include scans with zero MQ readings (calibration)"
    )
    
    args = parser.parse_args()
    
    db = SessionLocal()
    
    # Build query
    query = db.query(Scan)
    
    if not args.include_labeled:
        from sqlalchemy import or_
        query = query.filter(
            or_(Scan.label == "unknown", Scan.label.is_(None), Scan.label == "")
        )
    
    if args.harvest_status:
        query = query.filter(Scan.harvest_status == args.harvest_status)
    
    if args.crop:
        query = query.filter(Scan.crop_label.ilike(f"%{args.crop}%"))
    
    scans = query.all()
    
    print(f"Found {len(scans)} scans to process")
    print(f"Filters: harvest_status={args.harvest_status}, crop={args.crop}")
    print(f"Min confidence: {args.min_confidence}")
    print(f"Mode: {'DRY RUN' if args.dry_run else 'APPLY'}")
    print("-" * 80)
    
    stats = {
        "processed": 0,
        "labeled": 0,
        "skipped": 0,
        "calibration": 0,
        "by_label": {}
    }
    
    for scan in scans:
        stats["processed"] += 1
        
        result = infer_label_from_scan(scan)
        
        if not result:
            print(f"[SKIP] Scan {scan.id}: Could not infer label")
            stats["skipped"] += 1
            continue
        
        # Handle calibration
        if result.label == "calibration" and not args.include_calibration:
            print(f"[CALIBRATION] Scan {scan.id}: Zero MQ readings, skipping")
            stats["calibration"] += 1
            continue
        
        # Check confidence
        if result.confidence < args.min_confidence:
            print(f"[LOW_CONF] Scan {scan.id}: {result.label} ({result.confidence:.0%}) - {result.reason}")
            stats["skipped"] += 1
            continue
        
        # Apply or preview
        action = "WOULD APPLY" if args.dry_run else "APPLYING"
        print(f"[{action}] Scan {scan.id}: '{scan.label}' -> '{result.label}' ({result.confidence:.0%})")
        print(f"         Crop: {scan.crop_label}, Harvest: {scan.harvest_status}")
        print(f"         MQ: ({scan.mq2:.0f}, {scan.mq3:.0f}, {scan.mq135:.0f})")
        print(f"         Reason: {result.reason}")
        
        stats["by_label"][result.label] = stats["by_label"].get(result.label, 0) + 1
        
        if not args.dry_run:
            scan.label = result.label
            note = f"[Auto-labeled: {result.label} (conf={result.confidence:.0%}) - {result.reason}]"
            if scan.notes:
                scan.notes = f"{scan.notes}\n{note}"
            else:
                scan.notes = note
            stats["labeled"] += 1
        else:
            stats["labeled"] += 1  # Count as "would be labeled"
        
        print()
    
    # Commit if not dry run
    if not args.dry_run and stats["labeled"] > 0:
        try:
            db.commit()
            print(f"✓ Committed {stats['labeled']} label changes to database")
        except Exception as e:
            db.rollback()
            print(f"✗ Error committing changes: {e}")
            sys.exit(1)
    
    # Print summary
    print("-" * 80)
    print("SUMMARY")
    print("-" * 80)
    print(f"Total processed: {stats['processed']}")
    print(f"Labeled: {stats['labeled']}")
    print(f"Skipped (low conf/no match): {stats['skipped']}")
    print(f"Calibration (zero MQ): {stats['calibration']}")
    print()
    print("Labels applied:")
    for label, count in sorted(stats["by_label"].items()):
        print(f"  {label}: {count}")
    
    if args.dry_run:
        print()
        print("This was a DRY RUN. No changes were applied.")
        print(f"Run without --dry-run to apply the {stats['labeled']} predicted labels.")


if __name__ == "__main__":
    main()
