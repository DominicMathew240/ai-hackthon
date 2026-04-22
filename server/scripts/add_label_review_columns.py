#!/usr/bin/env python3
"""
Database migration: Add Label Review System columns to scans table.

Run this script to add the new columns for the label review system:
    python server/scripts/add_label_review_columns.py
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from sqlalchemy import text
from server.db.database import engine


def migrate():
    """Add label review columns to scans table."""
    
    columns_to_add = [
        ("label_review_status", "VARCHAR(20)"),
        ("ai_suggested_label", "VARCHAR(100)"),
        ("ai_confidence", "FLOAT"),
        ("ai_reasoning", "TEXT"),
        ("ai_used_image", "VARCHAR(10)"),
        ("ai_visual_analysis", "TEXT"),
        ("label_reviewed_at", "TIMESTAMP"),
        ("label_reviewed_by", "VARCHAR(100)"),
        ("label_review_notes", "TEXT"),
    ]
    
    with engine.connect() as conn:
        # Check existing columns
        result = conn.execute(text("PRAGMA table_info(scans)"))
        existing_columns = {row[1] for row in result}
        
        print("Checking scans table columns...")
        
        for col_name, col_type in columns_to_add:
            if col_name in existing_columns:
                print(f"  ✓ Column '{col_name}' already exists")
            else:
                print(f"  + Adding column '{col_name}' ({col_type})")
                conn.execute(text(f"ALTER TABLE scans ADD COLUMN {col_name} {col_type}"))
        
        conn.commit()
    
    print("\nMigration complete!")
    print("\nNew columns added:")
    print("  - label_review_status: Track review state (pending/ai_suggested/approved/rejected/modified)")
    print("  - ai_suggested_label: AI's label suggestion")
    print("  - ai_confidence: Confidence score (0-1)")
    print("  - ai_reasoning: AI's explanation")
    print("  - ai_used_image: Whether image was used (yes/no/uncertain)")
    print("  - ai_visual_analysis: AI's visual description")
    print("  - label_reviewed_at: Timestamp of review")
    print("  - label_reviewed_by: Who reviewed it")
    print("  - label_review_notes: User's review notes")


if __name__ == "__main__":
    migrate()
