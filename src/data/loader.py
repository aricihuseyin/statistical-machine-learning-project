"""
Data loader module: raw encounters and the id mapping file shipped with the dataset.
"""

import io
import zipfile
import urllib.request
from typing import Dict

import numpy as np
import pandas as pd

from src.config import UCI_DATASET_ID, RAW_DATA_PATH, PROJECT_ROOT, IDS_MAPPING_PATH, UCI_ZIP_URL
from src.utils.logging_utils import logger

NA_VALUES = ["?", "", "nan", "NaN", "NULL"]


def _read_local(path) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=NA_VALUES, keep_default_na=False, low_memory=False)
    return df.replace({"?": np.nan, "": np.nan})


def load_raw_data(force_download: bool = False) -> pd.DataFrame:
    """
    Loads the raw Diabetes 130-US Hospitals data.
    1. Local copy at data/diabetic_data.csv (or the project root), unless force_download is set.
    2. Otherwise the ucimlrepo package (fetch_ucirepo(id=296)); the result is cached locally.
    Missing values are coded as '?' in the source and are converted to NaN.
    """
    candidates = [RAW_DATA_PATH, PROJECT_ROOT / "diabetic_data.csv"]

    if not force_download:
        for candidate in candidates:
            if candidate.exists():
                logger.info(f"Loading raw data from local copy: {candidate}")
                df = _read_local(candidate)
                logger.info(f"Loaded {len(df):,} records from local file.")
                return df

    logger.info(f"Fetching dataset id={UCI_DATASET_ID} via ucimlrepo...")
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=UCI_DATASET_ID)
        df = dataset.data.original.copy().replace({"?": np.nan, "": np.nan})
        try:
            RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(RAW_DATA_PATH, index=False)
            logger.info(f"Saved local copy to {RAW_DATA_PATH}")
        except Exception as cache_err:
            logger.warning(f"Could not save a local copy: {cache_err}")
        logger.info(f"Loaded {len(df):,} records from ucimlrepo.")
        return df
    except Exception as e:
        logger.error(f"Failed to fetch from ucimlrepo: {e}")
        for candidate in candidates:
            if candidate.exists():
                logger.info(f"Falling back to local file: {candidate}")
                return _read_local(candidate)
        raise RuntimeError(f"Could not load data from ucimlrepo or local files: {e}")


def load_ids_mapping() -> Dict[str, pd.DataFrame]:
    """
    Reads IDS_mapping.csv, the file shipped with the dataset that describes the codes of
    admission_type_id, discharge_disposition_id and admission_source_id.
    The file holds three tables separated by blank rows. Returns one DataFrame (id, description)
    per column name. If the file is not in data/, it is extracted from the UCI archive.
    """
    if not IDS_MAPPING_PATH.exists():
        logger.info("IDS_mapping.csv not found locally; downloading the UCI archive...")
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=120) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        IDS_MAPPING_PATH.write_bytes(archive.read("IDS_mapping.csv"))
        logger.info(f"Saved {IDS_MAPPING_PATH}")

    raw = pd.read_csv(IDS_MAPPING_PATH, header=None, names=["id", "description"],
                      dtype=str, keep_default_na=False)
    tables: Dict[str, pd.DataFrame] = {}
    current = None
    for _, row in raw.iterrows():
        key, desc = row["id"].strip(), row["description"].strip()
        if key == "" and desc == "":
            current = None
        elif not key.isdigit():
            current = key                     # header row of a block, e.g. "discharge_disposition_id"
            tables[current] = []
        elif current is not None:
            tables[current].append({"id": int(key), "description": desc})
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}
