# Predicting building energy use (WiDS Datathon 2022 data)

We predict a building's annual energy use per square foot (`site\_eui`) from its characteristics and local weather. The data has 75,757 labelled building-year records across six years.

**Result:** XGBoost reaches an RMSE of 43.4 on a held-out year, against 57.2 for predicting the mean. Adding each building's own past energy use lowers it to 37.4, more than any change of model did.

!\[RMSE by model on the held-out year](figures/model\_comparison.png)

## Why we hold out a whole year

A random split makes the models look better than they are. The same buildings appear in several years, so 87% of randomly chosen test rows match a building in the training set. Training on years 1-5 and testing on year 6 is closer to the real task, which is to predict a new year.

|Model|RMSE, random 20%|RMSE, held-out year|MSE cut against the mean, held-out year|
|-|-|-|-|
|Mean baseline|58.5|57.2|0%|
|Decision tree (depth 10)|46.1|47.8|30%|
|k-nearest neighbors (k = 20)|47.1|45.2|38%|
|Ridge regression|47.1|44.8|39%|
|XGBoost|39.5|43.4|42%|
|XGBoost + past energy use|not tested|37.4|57%|

The ranking changes between the two tests: the decision tree beats ridge regression on the random split and loses to it on a new year.

## Past energy use

The data has no building ID, so we match records on state, building class, facility type, floor area and year built. For each record we add the matching building's latest and average energy use from earlier years only.

About 79% of the held-out rows have a match. Their RMSE is 25.8, against 64.5 for rows without one, so the remaining error is mostly in buildings with no history.

## What did not help

We built heating and cooling indices from monthly temperatures. A linear fit on them explains 2.7% of the variance in energy use, slightly less than the 3.0% from the standard degree days already in the data.

## Limitations

* Building matches may be wrong when two buildings share all five values.
* The held-out year is not typical: one state makes up 58% of its rows.
* Model settings are mostly defaults and were not tuned.
* We tested past energy use on one held-out year.

## Run it

Download the data as described in [`data/README.md`](data/README.md), then:

```
pip install -r requirements.txt
python run\_all.py
python make\_submission.py
```

`run\_all.py` takes about 30 seconds. `make\_submission.py` trains on all six years and writes a Kaggle submission file for year 7.

|File|Contents|
|-|-|
|`features.py`|Base features, past energy use and temperature indices|
|`models.py`|The models and their preprocessing|
|`run\_all.py`|Rebuilds `results/` and `figures/`|
|`make\_submission.py`|Predictions for the Kaggle test set|

## Credits

This was originally a two-person project, done with a teammate in the INMAS program. The code here was later reworked with AI help. The data comes from the [WiDS Datathon 2022](https://www.kaggle.com/competitions/widsdatathon2022) and is not included here.

