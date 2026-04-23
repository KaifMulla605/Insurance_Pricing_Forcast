import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_utils import load_data, build_preprocessor

data = load_data("data/insurance.csv")

X = data.drop("expenses",axis=1)
y = data["expenses"]

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

preprocessor = build_preprocessor()

model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)

pipeline = Pipeline([
    ("prep",preprocessor),
    ("model",model)
])

pipeline.fit(X_train,y_train)

joblib.dump(pipeline,"models/xgboost_model.pkl")

print("Model trained and saved.")