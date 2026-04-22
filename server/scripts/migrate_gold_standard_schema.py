"""
Database Migration Script: Gold Standard Schema Updates

Adds new columns to ModelMeta and TrainingRun tables for the gold standard
implementation. Run this script before starting the server after updating
to the gold standard schema.

Usage:
    python server/scripts/migrate_gold_standard_schema.py

This script is safe to run multiple times - it will only add columns that
don't already exist.
"""
import logging
import sqlite3
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Path to database
DB_PATH = Path(__file__).parent.parent / "data" / "sensebytuai.db"

# Columns to add to ModelMeta table
MODELMETA_COLUMNS = [
    ("ema_baseline_state_json", "TEXT"),
    ("ema_baseline_updated_at", "DATETIME"),
    ("drift_metrics_json", "TEXT"),
    ("drift_last_checked", "DATETIME"),
    ("champion_status", "BOOLEAN DEFAULT 1"),
    ("model_quality_metrics_json", "TEXT"),
]

# Columns to add to TrainingRun table
TRAININGRUN_COLUMNS = [
    ("cohens_kappa", "FLOAT"),
    ("matthews_cc", "FLOAT"),
    ("auc_roc", "FLOAT"),
    ("validation_method", "VARCHAR(50)"),
    ("training_config_json", "TEXT"),
    ("voc_signature_stats_json", "TEXT"),
    ("passes_gold_standard", "BOOLEAN"),
]


def column_exists(conn: sqlite3.Connection, table: str, column: str) -> bool:
    """Check if a column exists in a table."""
    cursor = conn.execute(f"PRAGMA table_info({table})")
    columns = [row[1] for row in cursor.fetchall()]
    return column in columns


def add_column(conn: sqlite3.Connection, table: str, column: str, dtype: str):
    """Add a column to a table if it doesn't exist."""
    if column_exists(conn, table, column):
        logger.info(f"  Column '{column}' already exists in {table}")
        return False
    
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {dtype}")
        conn.commit()
        logger.info(f"  ✓ Added column '{column}' ({dtype}) to {table}")
        return True
    except sqlite3.OperationalError as e:
        logger.error(f"  ✗ Failed to add column '{column}': {e}")
        return False


def migrate():
    """Run the migration."""
    logger.info("=" * 60)
    logger.info("Gold Standard Schema Migration")
    logger.info("=" * 60)
    
    if not DB_PATH.exists():
        logger.error(f"Database not found at {DB_PATH}")
        logger.info("Database will be created automatically on first run")
        return
    
    logger.info(f"Database: {DB_PATH}")
    
    conn = sqlite3.connect(DB_PATH)
    
    try:
        # Migrate ModelMeta table
        logger.info("\nMigrating ModelMeta table...")
        modelmeta_added = 0
        for column, dtype in MODELMETA_COLUMNS:
            if add_column(conn, "model_meta", column, dtype):
                modelmeta_added += 1
        
        # Migrate TrainingRun table
        logger.info("\nMigrating TrainingRun table...")
        trainingrun_added = 0
        for column, dtype in TRAININGRUN_COLUMNS:
            if add_column(conn, "training_runs", column, dtype):
                trainingrun_added += 1
        
        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("Migration Summary")
        logger.info("=" * 60)
        logger.info(f"ModelMeta columns added: {modelmeta_added}/{len(MODELMETA_COLUMNS)}")
        logger.info(f"TrainingRun columns added: {trainingrun_added}/{len(TRAININGRUN_COLUMNS)}")
        
        if modelmeta_added + trainingrun_added == 0:
            logger.info("\n✓ All columns already exist - no migration needed")
        else:
            logger.info(f"\n✓ Migration complete - added {modelmeta_added + trainingrun_added} new columns")
        
        logger.info("\nYou can now start the server:")
        logger.info("  python -m uvicorn server.main:app --reload --port 8000")
        
    finally:
        conn.close()


if __name__ == "__main__":
    migrate()
