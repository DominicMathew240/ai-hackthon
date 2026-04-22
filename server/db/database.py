from pathlib import Path
import logging

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import NullPool

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "sensebytuai.db"
try:
    # Ensure the DB file exists so permission errors are raised early
    DB_PATH.touch(exist_ok=True)
except Exception:
    logging.getLogger(__name__).exception("Unable to create DB file at %s", DB_PATH)

engine = create_engine(
    f"sqlite:///{DB_PATH.resolve()}",
    connect_args={"check_same_thread": False},
    poolclass=NullPool
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
