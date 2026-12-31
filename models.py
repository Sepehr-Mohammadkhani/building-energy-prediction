"""Models. Imputers and scalers sit inside pipelines, so they are fitted on training rows only."""
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


def all_models():
    return {
        "Mean baseline": DummyRegressor(),
        "k-nearest neighbors": _scaled(KNeighborsRegressor(n_neighbors=20)),
        "Decision tree": DecisionTreeRegressor(max_depth=10, random_state=0),
        "Ridge regression": _scaled(RidgeCV(alphas=[1, 10, 100, 1000, 10000])),
        "XGBoost": xgboost(),
    }


def xgboost():
    return XGBRegressor(random_state=0)


def _scaled(model):
    return make_pipeline(SimpleImputer(add_indicator=True), StandardScaler(), model)
