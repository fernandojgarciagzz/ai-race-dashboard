"""
Fetch every data source and check it still looks the way we expect.

Why this file exists
--------------------
v1 broke silently: Epoch renamed one column (`model_group` -> `model`) and the
headline chart showed an error to every visitor for weeks. Nobody noticed.

The fix is a "contract" per source: the columns we depend on, a minimum number
of rows, and how fresh the data must be. If a source breaks its contract, we
raise SourceError. In the daily GitHub Action that makes the run fail, GitHub
emails you, and the live site keeps serving yesterday's (still correct) data.

Fail loudly in the pipeline, never in front of a visitor.
"""

import io
import zipfile
from datetime import datetime, timezone

import pandas as pd
import requests

TIMEOUT = 60
HEADERS = {"User-Agent": "ai-race-dashboard (fernandogarciag.com)"}

ECI_URL = "https://epoch.ai/data/eci_scores.csv"
CHIP_SALES_URL = "https://epoch.ai/data/ai_chip_sales.zip"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_RANKINGS_URL = "https://openrouter.ai/api/v1/datasets/exports/rankings-daily/latest.csv"


class SourceError(RuntimeError):
    """A source is unreachable or no longer matches its contract."""


def _get(url: str) -> requests.Response:
    try:
        resp = requests.get(url, timeout=TIMEOUT, headers=HEADERS)
        resp.raise_for_status()
        return resp
    except requests.RequestException as exc:
        raise SourceError(f"Could not download {url}: {exc}") from exc


def _check(df: pd.DataFrame, name: str, columns: list[str], min_rows: int,
           date_col: str | None = None, max_age_days: int | None = None) -> pd.DataFrame:
    """Enforce a source's contract. Returns the DataFrame unchanged if it passes."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SourceError(
            f"{name}: expected columns {missing} are missing. "
            f"Columns now are: {list(df.columns)}. The source probably changed its format."
        )
    if len(df) < min_rows:
        raise SourceError(f"{name}: only {len(df)} rows, expected at least {min_rows}.")
    if date_col and max_age_days:
        newest = pd.to_datetime(df[date_col], errors="coerce").max()
        age = (pd.Timestamp.now(tz=None) - newest).days
        if pd.isna(newest) or age > max_age_days:
            raise SourceError(f"{name}: newest row is {newest:%Y-%m-%d} ({age} days old), "
                              f"limit is {max_age_days} days. The source may have stopped updating.")
    return df


# ── Epoch AI: Epoch Capabilities Index (one score per model) ──────────────────
def get_eci() -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(_get(ECI_URL).text))
    return _check(
        df, "Epoch ECI",
        columns=["Model", "Display name", "eci", "eci_ci_low", "eci_ci_high", "date",
                 "Organization", "Country (of organization)", "Accessibility group"],
        min_rows=150, date_col="date", max_age_days=60,
    )


# ── Epoch AI: AI chip sales, compute shipped per quarter ─────────────────────
def get_chip_sales() -> pd.DataFrame:
    archive = zipfile.ZipFile(io.BytesIO(_get(CHIP_SALES_URL).content))
    if "timelines_by_chip.csv" not in archive.namelist():
        raise SourceError(f"Epoch chip sales: timelines_by_chip.csv missing, files are {archive.namelist()}")
    df = pd.read_csv(archive.open("timelines_by_chip.csv"))
    return _check(
        df, "Epoch chip sales",
        columns=["Chip manufacturer", "Start date", "End date", "Compute estimate in H100e (median)"],
        min_rows=80, date_col="End date", max_age_days=365,
    )


# ── OpenRouter: list prices for every model they serve ───────────────────────
def get_openrouter_models() -> pd.DataFrame:
    try:
        rows = _get(OPENROUTER_MODELS_URL).json()["data"]
    except (ValueError, KeyError) as exc:
        raise SourceError(f"OpenRouter models: unexpected response shape ({exc})") from exc
    df = pd.DataFrame([{
        "id": m.get("id"),
        "name": m.get("name"),
        "prompt": (m.get("pricing") or {}).get("prompt"),
        "completion": (m.get("pricing") or {}).get("completion"),
    } for m in rows])
    return _check(df, "OpenRouter models", columns=["id", "name", "prompt", "completion"], min_rows=100)


# ── OpenRouter: daily token share of the top models, last 30 days ────────────
def get_openrouter_usage() -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(_get(OPENROUTER_RANKINGS_URL).text))
    return _check(
        df, "OpenRouter rankings",
        columns=["date", "model_permaslug", "total_tokens", "share_of_daily_tokens"],
        min_rows=300, date_col="date", max_age_days=10,
    )


def fetched_at() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
