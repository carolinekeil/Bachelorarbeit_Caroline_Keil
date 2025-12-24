from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR   = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "output.zip"

CACHE_DIR = PROJECT_ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)

DF_CACHE_PATH       = CACHE_DIR / "df_cache.pkl"
PERSONAS_CACHE_PATH = CACHE_DIR / "personas_cache.pkl"
BASE_CACHE_PATH = CACHE_DIR / "baseline_cache.pkl"
BASE_PERSONA_PATH = CACHE_DIR / "baseline_persona_cache.pkl"