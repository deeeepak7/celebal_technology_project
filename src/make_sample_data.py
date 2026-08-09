"""
Generates small synthetic files that mimic the REAL schema of the Kaggle
"Smart meters in London" dataset. This lets you test the whole pipeline
end-to-end before plugging in the real, full-size CSVs.

Run once:
    python src/make_sample_data.py
Then run the real pipeline the same way you would on the real data:
    python src/run_pipeline.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
import config as cfg

rng = np.random.default_rng(cfg.RANDOM_STATE)


def make_households(n=6):
    acorns = ["ACORN-A", "ACORN-B", "ACORN-E", "ACORN-Q", "ACORN-U"]
    tariffs = ["Std", "ToU"]
    rows = []
    for i in range(n):
        rows.append({
            "LCLid": f"MAC{100000+i}",
            "stdorToU": tariffs[i % 2],
            "Acorn": acorns[i % len(acorns)],
            "Acorn_grouped": "Affluent" if i % 2 == 0 else "Comfortable",
            "file": f"block_{i}",
        })
    df = pd.DataFrame(rows)
    df.to_csv(cfg.HOUSEHOLDS_CSV, index=False)
    return df["LCLid"].tolist()


def make_weather(start, end):
    idx = pd.date_range(start, end, freq="h")
    base_temp = 12 + 8 * np.sin(2 * np.pi * (idx.dayofyear / 365))
    temp = base_temp + rng.normal(0, 2, len(idx)) + 4 * np.sin(2 * np.pi * idx.hour / 24)
    df = pd.DataFrame({
        "time": idx,
        "temperature": temp,
        "apparentTemperature": temp - rng.uniform(0, 2, len(idx)),
        "humidity": np.clip(rng.normal(0.7, 0.15, len(idx)), 0.1, 1.0),
        "pressure": rng.normal(1015, 8, len(idx)),
        "windSpeed": np.abs(rng.normal(4, 2, len(idx))),
        "dewPoint": temp - rng.uniform(1, 5, len(idx)),
        "cloudCover": np.clip(rng.normal(0.5, 0.3, len(idx)), 0, 1),
        "visibility": np.abs(rng.normal(10, 2, len(idx))),
        "uvIndex": np.clip(rng.normal(2, 2, len(idx)), 0, 10),
        "precipType": rng.choice(["rain", "none"], len(idx), p=[0.2, 0.8]),
        "summary": "Partly Cloudy",
        "icon": "partly-cloudy-day",
        "windBearing": rng.uniform(0, 360, len(idx)),
    })
    df.to_csv(cfg.WEATHER_CSV, index=False)


def make_holidays(start, end):
    all_days = pd.date_range(start, end, freq="D")
    holidays = rng.choice(all_days, size=max(1, len(all_days) // 60), replace=False)
    df = pd.DataFrame({"Bank holidays": sorted(holidays), "Type": "England and Wales"})
    df.to_csv(cfg.HOLIDAYS_CSV, index=False)


def make_halfhourly_and_daily(hh_ids, start, end):
    idx = pd.date_range(start, end, freq="30min")
    hour = idx.hour.to_numpy()
    minute = idx.minute.to_numpy()
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy()
    weather_temp = 12 + 8 * np.sin(2 * np.pi * (doy / 365))

    for block_i, hh in enumerate(hh_ids):
        base_load = rng.uniform(0.1, 0.3)
        daily_pattern = 0.15 * np.sin(2 * np.pi * (hour * 2 + minute / 30) / 48 - 2)
        evening_peak = 0.25 * np.exp(-0.5 * ((hour - 19) / 2) ** 2)
        weekend_boost = np.where(dow >= 5, 0.05, 0.0)
        heating_effect = np.clip((15 - weather_temp) * 0.01, 0, None)
        noise = rng.normal(0, 0.03, len(idx))
        energy = base_load + daily_pattern + evening_peak + weekend_boost + heating_effect + noise
        energy = np.clip(energy, 0.01, None).astype(float)

        # inject a handful of anomalies (spikes / dropouts) to prove detection works
        n_anom = max(2, len(idx) // 1500)
        anom_idx = rng.choice(len(idx), n_anom, replace=False)
        for ai in anom_idx:
            if rng.random() < 0.5:
                energy[ai] *= rng.uniform(4, 8)   # spike
            else:
                energy[ai] = 0.0                  # dropout / fault

        hh_df = pd.DataFrame({
            "LCLid": hh,
            "tstp": idx,
            "energy(kWh/hh)": np.round(energy, 4),
        })
        Path(cfg.HALFHOURLY_DIR).mkdir(parents=True, exist_ok=True)
        hh_df.to_csv(cfg.HALFHOURLY_DIR / f"block_{block_i}.csv", index=False)

        # matching daily aggregation, same schema as the real daily_dataset/
        daily = (
            hh_df.assign(day=hh_df["tstp"].dt.date)
            .groupby("day")["energy(kWh/hh)"]
            .agg(energy_median="median", energy_mean="mean", energy_max="max",
                 energy_count="count", energy_std="std", energy_sum="sum",
                 energy_min="min")
            .reset_index()
        )
        daily.insert(0, "LCLid", hh)
        Path(cfg.DAILY_DIR).mkdir(parents=True, exist_ok=True)
        daily.to_csv(cfg.DAILY_DIR / f"block_{block_i}.csv", index=False)


if __name__ == "__main__":
    cfg.DATA_DIR.mkdir(parents=True, exist_ok=True)
    start, end = "2013-01-01", "2013-04-30 23:30"
    hh_ids = make_households(n=6)
    make_weather(start, end)
    make_holidays(start, end)
    make_halfhourly_and_daily(hh_ids, start, end)
    print("Synthetic sample data created under:", cfg.DATA_DIR)
