from pathlib import Path

import pandas as pd

from src.config import DATA_RAW_PATH
from src.data.validate import validate_raw_data
from src.logger import get_logger

logger = get_logger(__name__)


def load_raw_data(path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV, validate it, and return the DataFrame."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw data file not found: {path}")

    df = pd.read_csv(path)
    validate_raw_data(df)
    logger.info("Loaded raw data from %s | shape=%s", path, df.shape)
    return df
