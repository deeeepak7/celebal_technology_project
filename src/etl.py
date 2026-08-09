"""
ETL layer: loads the raw Kaggle files and produces one clean, merged
half-hourly table ready for feature engineering.

Handles the real-world quirks of this dataset:
  - energy(kWh/hh) sometimes contains the literal string "Null"
  - halfhourly_dataset/ is split into many block_*.csv files
  - weather is hourly -> needs to be joined on the truncated hour
  - bank holidays is a bare date list -> becomes a boolean flag
"""
import glob
import logging
import pandas as pd
import config as cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("etl")


def load_households() -> pd.DataFrame:
    df = pd.read_csv(cfg.HOUSEHOLDS_CSV)
    keep = [cfg.HH_ID_COL, "stdorToU", "Acorn", "Acorn_grouped"]
    df = df[[c for c in keep if c in df.columns]].drop_duplicates(cfg.HH_ID_COL)
    log.info("Loaded households: %d records", len(df))
    return df


def load_weather() -> pd.DataFrame:
    df = pd.read_csv(cfg.WEATHER_CSV, parse_dates=[cfg.WEATHER_TIME_COL])
    cols = [cfg.WEATHER_TIME_COL] + [c for c in cfg.WEATHER_FEATURES if c in df.columns]
    df = df[cols].rename(columns={cfg.WEATHER_TIME_COL: "hour_ts"})
    df["hour_ts"] = df["hour_ts"].dt.floor("h")
    log.info("Loaded weather: %d hourly records", len(df))
    return df


def load_holidays() -> pd.Series:
    df = pd.read_csv(cfg.HOLIDAYS_CSV, parse_dates=[cfg.HOLIDAY_DATE_COL])
    dates = pd.to_datetime(df[cfg.HOLIDAY_DATE_COL]).dt.normalize()
    log.info("Loaded %d bank holidays", len(dates))
    return set(dates)


def load_halfhourly(sample_blocks: int | None = None, household_ids: list | None = None) -> pd.DataFrame:
    """
    sample_blocks: limit to first N block_*.csv files (useful for the full
                   real dataset, which has 112 blocks / ~3.5GB).
    household_ids: optionally restrict to a specific list of LCLids.
    """
    files = sorted(glob.glob(str(cfg.HALFHOURLY_DIR / "block_*.csv")))
    if sample_blocks:
        files = files[:sample_blocks]
    if not files:
        raise FileNotFoundError(f"No block_*.csv files found in {cfg.HALFHOURLY_DIR}")

    frames = []
    for f in files:
        df = pd.read_csv(f)
        # the real file uses the literal string "Null" for missing reads
        df[cfg.HH_ENERGY_COL] = pd.to_numeric(df[cfg.HH_ENERGY_COL], errors="coerce")
        df[cfg.HH_TSTAMP_COL] = pd.to_datetime(df[cfg.HH_TSTAMP_COL])
        if household_ids:
            df = df[df[cfg.HH_ID_COL].isin(household_ids)]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=[cfg.HH_ENERGY_COL])
    out = out.rename(columns={cfg.HH_TSTAMP_COL: "timestamp", cfg.HH_ENERGY_COL: "energy_kwh"})
    log.info("Loaded half-hourly readings: %d rows across %d meters",
              len(out), out[cfg.HH_ID_COL].nunique())
    return out


def build_merged_dataset(sample_blocks: int | None = None, household_ids: list | None = None) -> pd.DataFrame:
    hh_meta = load_households()
    weather = load_weather()
    holidays = load_holidays()
    readings = load_halfhourly(sample_blocks=sample_blocks, household_ids=household_ids)

    df = readings.merge(hh_meta, on=cfg.HH_ID_COL, how="left")

    df["hour_ts"] = df["timestamp"].dt.floor("h")
    df = df.merge(weather, on="hour_ts", how="left")
    for col in cfg.WEATHER_FEATURES:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()

    df["date"] = df["timestamp"].dt.normalize()
    df["is_holiday"] = df["date"].isin(holidays).astype(int)

    df = df.sort_values([cfg.HH_ID_COL, "timestamp"]).reset_index(drop=True)
    df = df.drop(columns=["hour_ts", "date"])
    log.info("Merged dataset ready: %d rows, %d columns", *df.shape)
    return df


if __name__ == "__main__":
    merged = build_merged_dataset()
    out_path = cfg.OUTPUTS_DIR / "merged_halfhourly.parquet"
    cfg.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_path, index=False)
    print(merged.head())
    print("Saved:", out_path, "shape:", merged.shape)
