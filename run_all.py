"""Rebuild every number and figure in the README. Needs data/train.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from features import BUILDING_KEY, TARGET, YEAR, base_features, past_energy, temperature_indices
from models import all_models, xgboost

TEST_YEAR = 6
WITH_PAST = "XGBoost + past energy use"


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def compare(X, y, train, test):
    """RMSE of each model on the test rows."""
    return {name: rmse(y[test], model.fit(X.loc[train], y[train]).predict(X.loc[test]))
            for name, model in all_models().items()}


def main():
    df = pd.read_csv("data/train.csv")
    X, y = base_features(df), df[TARGET]

    random_train, random_test = train_test_split(df.index, test_size=0.2, random_state=42)
    year_train, year_test = df.index[df[YEAR] < TEST_YEAR], df.index[df[YEAR] == TEST_YEAR]

    random_scores = compare(X, y, random_train, random_test)
    year_scores = compare(X, y, year_train, year_test)

    # Past energy use is tested on the held-out year only. In a random split, a test
    # building's own readings from other years could reach the model.
    past = past_energy(df, df)
    predicted = xgboost().fit(X.join(past).loc[year_train], y[year_train]).predict(X.join(past).loc[year_test])
    year_scores[WITH_PAST] = rmse(y[year_test], predicted)

    table = pd.DataFrame({"random_split_rmse": random_scores, "held_out_year_rmse": year_scores})
    table = table.loc[list(year_scores)]
    table["mse_cut_vs_mean_pct"] = 100 * (1 - (table["held_out_year_rmse"] / year_scores["Mean baseline"]) ** 2)
    table.round(1).to_csv("results/model_comparison.csv", index_label="model")
    print(table.round(1).to_string(), "\n")

    matched = past.loc[year_test, "past_last"].notna().to_numpy()
    actual = y[year_test].to_numpy()
    history = pd.Series({
        "share of held-out rows with a match": matched.mean(),
        "RMSE with a match": rmse(actual[matched], predicted[matched]),
        "RMSE without a match": rmse(actual[~matched], predicted[~matched]),
    })
    history.round(3).to_csv("results/past_energy.csv", header=["value"], index_label="measure")
    print(history.round(3), "\n")

    seen = set(map(tuple, df.loc[random_train, BUILDING_KEY].astype(str).to_numpy()))
    repeated = np.mean([tuple(row) in seen for row in df.loc[random_test, BUILDING_KEY].astype(str).to_numpy()])
    print(f"Random-split test rows whose building is also in training: {repeated:.0%}\n")

    heating, cooling = temperature_indices(df)
    fits = {
        "our heating and cooling indices": r_squared([heating, cooling], y),
        "heating and cooling degree days": r_squared([df["heating_degree_days"], df["cooling_degree_days"]], y),
    }
    pd.Series(fits, name="r_squared").round(4).to_csv("results/temperature_indices.csv", index_label="features")
    print(pd.Series(fits).round(4))

    plot(table["held_out_year_rmse"])


def r_squared(columns, y):
    A = np.column_stack([np.ones(len(y)), *columns])
    residual = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return 1 - residual.var() / y.var()


def plot(scores):
    scores = scores.sort_values(ascending=False)
    colors = ["#2a78d6" if name == WITH_PAST else "#b9b8b0" for name in scores.index]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh(scores.index, scores, color=colors, height=0.62)
    ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE on the held-out year (lower is better)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("figures/model_comparison.png", dpi=160)


if __name__ == "__main__":
    main()
