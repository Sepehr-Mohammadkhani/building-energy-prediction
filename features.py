"""Load the WiDS 2022 building data and build features."""
import pandas as pd

TARGET = "site_eui"
YEAR = "Year_Factor"
CATEGORICAL = ["State_Factor", "building_class", "facility_type"]

# The data has no building identifier across years, so we match on these columns.
# Some matches may be wrong.
BUILDING_KEY = CATEGORICAL + ["floor_area", "year_built"]

DAYS = {"january": 31, "february": 28.25, "march": 31, "april": 30, "may": 31, "june": 30,
        "july": 31, "august": 31, "september": 30, "october": 31, "november": 30, "december": 31}


def base_features(df):
    """Building and weather columns, with categories one-hot encoded.

    The target is dropped by name: the last column of train.csv is `id`, not site_eui.
    """
    X = df.drop(columns=[TARGET, "id", YEAR], errors="ignore")
    return pd.get_dummies(X, columns=CATEGORICAL, dtype=float)


def past_energy(df, history):
    """Earlier energy use of the matching building: latest value, mean and number of years.

    For each row, only years before that row's year are used.
    """
    history = history.assign(key=_key(history))
    yearly = history.groupby(["key", YEAR])[TARGET].mean().reset_index()
    key = _key(df)
    parts = []
    for year in sorted(df[YEAR].unique()):
        earlier = yearly[yearly[YEAR] < year].sort_values(YEAR)
        stats = earlier.groupby("key")[TARGET].agg(["last", "mean", "count"])
        rows = key[df[YEAR] == year]
        part = stats.reindex(rows.values)
        part.index = rows.index
        parts.append(part)
    out = pd.concat(parts).loc[df.index]
    return out.rename(columns={"last": "past_last", "mean": "past_mean", "count": "past_years"})


def temperature_indices(df, heating_threshold=39, cooling_threshold=67):
    """Our heating and cooling indices, built from monthly temperatures."""
    heating = sum(d * (heating_threshold - df[f"{m}_min_temp"]).clip(lower=0) for m, d in DAYS.items())
    cooling = sum(d * (df[f"{m}_avg_temp"] - cooling_threshold).clip(lower=0) for m, d in DAYS.items())
    return heating, cooling


def _key(df):
    return df[BUILDING_KEY].fillna(-1).astype(str).agg("|".join, axis=1)
