"""Data loading for every supported source, shared by the CLI and the API."""

from __future__ import annotations

import io
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from autoinsight.errors import InputValidationError

FILE_TYPES = {".csv", ".xlsx", ".xls", ".json", ".parquet"}


def _read_csv(data: bytes) -> pd.DataFrame:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] == 1:  # probably another delimiter
        header = text.split("\n", 1)[0]
        for sep in (";", "\t", "|"):
            if sep in header:
                return pd.read_csv(io.StringIO(text), sep=sep)
    return df


def _read_json(data: bytes) -> pd.DataFrame:
    try:
        return pd.read_json(io.BytesIO(data))
    except ValueError:
        return pd.read_json(io.BytesIO(data), lines=True)


_READERS = {
    ".csv": _read_csv,
    ".json": _read_json,
    ".xlsx": lambda data: pd.read_excel(io.BytesIO(data)),
    ".xls": lambda data: pd.read_excel(io.BytesIO(data)),
    ".parquet": lambda data: pd.read_parquet(io.BytesIO(data)),
}


def _parse(data: bytes, suffix: str, label: str) -> pd.DataFrame:
    if suffix not in _READERS:
        raise InputValidationError(
            f"Unsupported file type '{suffix or 'none'}'. Supported: {', '.join(sorted(FILE_TYPES))}."
        )
    if not data.strip():
        raise InputValidationError(f"{label} is empty.")
    try:
        return _READERS[suffix](data)
    except Exception as exc:
        raise InputValidationError(f"Could not read {label} as {suffix[1:].upper()}: {exc}") from exc


def load_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise InputValidationError(f"File not found: {path}")
    return _parse(path.read_bytes(), path.suffix.lower(), path.name)


def load_url(url: str) -> pd.DataFrame:
    import requests

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise InputValidationError("The URL must start with http:// or https://.")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise InputValidationError(f"Could not download {url}: {exc}") from exc

    content_type = response.headers.get("content-type", "")
    if "html" in content_type:
        raise InputValidationError("The URL returned a web page, not a dataset. Is it private or a preview link?")
    suffix = Path(parsed.path).suffix.lower()
    if suffix not in FILE_TYPES:
        suffix = ".json" if "json" in content_type else ".csv"
    return _parse(response.content, suffix, url)


def load_google_sheet(url: str) -> pd.DataFrame:
    match = re.search(r"/d/([a-zA-Z0-9_-]+)", url)
    if not match:
        raise InputValidationError("Invalid Google Sheets URL: no sheet ID found.")
    parsed = urlparse(url)
    gid = (parse_qs(parsed.fragment) or parse_qs(parsed.query)).get("gid", ["0"])[0]
    return load_url(f"https://docs.google.com/spreadsheets/d/{match.group(1)}/export?format=csv&gid={gid}")
