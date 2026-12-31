"""Train on all six labelled years and write results/submission.csv for Kaggle (year 7)."""
import pandas as pd

from features import TARGET, base_features, past_energy
from models import xgboost

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
X = base_features(train).join(past_energy(train, train))
X_test = base_features(test).join(past_energy(test, train)).reindex(columns=X.columns, fill_value=0.0)
prediction = xgboost().fit(X, train[TARGET]).predict(X_test)
pd.DataFrame({"id": test["id"], TARGET: prediction}).to_csv("results/submission.csv", index=False)
print(f"Wrote {len(test)} predictions to results/submission.csv")
