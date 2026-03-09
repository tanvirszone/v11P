import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn import tree
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression

# Load processed data
df = pd.read_csv("data/brooklyn_processed.csv")

y = df["DAILY_INJURIES"]
X = df.drop(columns=["CRASH DATE","DAILY_INJURIES"])

split_index = int(len(df)*0.8)

X_train = X.iloc[:split_index]
y_train = y.iloc[:split_index]

# KNN
knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor())
])

param_knn = {"knn__n_neighbors": range(3,31)}

tscv = TimeSeriesSplit(n_splits=5)

grid_knn = GridSearchCV(
    knn_pipeline,
    param_knn,
    cv=tscv,
    scoring="neg_root_mean_squared_error"
)

grid_knn.fit(X_train,y_train)
best_knn = grid_knn.best_estimator_

# SVR
svr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svr", SVR())
])

param_svr = {
    "svr__kernel":["rbf","linear"],
    "svr__C":[0.1,1,10,100],
    "svr__epsilon":[0.1,0.5,1],
    "svr__gamma":["scale","auto"]
}

grid_svr = GridSearchCV(
    svr_pipeline,
    param_svr,
    cv=tscv,
    scoring="neg_root_mean_squared_error"
)

grid_svr.fit(X_train,y_train)
best_svr = grid_svr.best_estimator_

# Decision Tree
dtr = tree.DecisionTreeRegressor(
    criterion="squared_error",
    max_depth=4,
    min_samples_split=0.1,
    min_samples_leaf=10,
    random_state=123
)

dtr.fit(X_train,y_train)

# Stacking model
stack = StackingRegressor(
    estimators=[
        ("knn",best_knn),
        ("svr",best_svr),
        ("dt",dtr)
    ],
    final_estimator=LinearRegression()
)

stack.fit(X_train,y_train)

# Save models
with open("models/trained_models.pkl","wb") as f:
    pickle.dump({
        "knn":best_knn,
        "svr":best_svr,
        "dt":dtr,
        "stack":stack
    },f)