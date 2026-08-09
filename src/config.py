"""
Central configuration for the Smart Meter AI Platform.
Column names below match the ACTUAL schema of the Kaggle
"Smart meters in London" dataset (jeanmidev/smart-meters-in-london).

    halfhourly_dataset/block_*.csv : LCLid, tstp, energy(kWh/hh)
    daily_dataset/block_*.csv      : LCLid, day, energy_median, energy_mean,
                                      energy_max, energy_count, energy_std,
                                      energy_sum, energy_min
    informations_households.csv    : LCLid, stdorToU, Acorn, Acorn_grouped, file
    weather_hourly_darksky.csv     : time, temperature, apparentTemperature,
                                      humidity, pressure, windSpeed, dewPoint,
                                      cloudCover, visibility, uvIndex, precipType,
                                      summary, icon, windBearing
    uk_bank_holidays.csv           : Bank holidays, Type
"""

from pathlib import Path

# ---- Paths --------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
HALFHOURLY_DIR = DATA_DIR / "halfhourly_dataset"
DAILY_DIR = DATA_DIR / "daily_dataset"
HOUSEHOLDS_CSV = DATA_DIR / "informations_households.csv"
WEATHER_CSV = DATA_DIR / "weather_hourly_darksky.csv"
HOLIDAYS_CSV = DATA_DIR / "uk_bank_holidays.csv"

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"

# ---- Column names ---------------------------------------------------------
HH_ID_COL = "LCLid"
HH_TSTAMP_COL = "tstp"
HH_ENERGY_COL = "energy(kWh/hh)"

DAILY_DATE_COL = "day"
DAILY_SUM_COL = "energy_sum"
DAILY_MEAN_COL = "energy_mean"
DAILY_MAX_COL = "energy_max"
DAILY_MIN_COL = "energy_min"
DAILY_STD_COL = "energy_std"
DAILY_COUNT_COL = "energy_count"

WEATHER_TIME_COL = "time"
WEATHER_FEATURES = [
    "temperature",
    "apparentTemperature",
    "humidity",
    "pressure",
    "windSpeed",
    "dewPoint",
    "cloudCover",
    "visibility",
    "uvIndex",
]

HOLIDAY_DATE_COL = "Bank holidays"

# ---- Modelling settings ---------------------------------------------------
RANDOM_STATE = 42
FORECAST_HORIZON_STEPS = 48       # predict next 48 half-hour steps (24h ahead)
LAG_STEPS = [1, 2, 4, 8, 48, 96, 336]   # 30min,1h,2h,4h,1d,2d,7d (in 30-min steps)
ROLLING_WINDOWS = [48, 336]        # 1 day, 7 days (in 30-min steps)
ANOMALY_ZSCORE_THRESHOLD = 3.0
