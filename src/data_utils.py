import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error

def load_data(path):
    return pd.read_csv(path)

def build_preprocessor():

    categorical = ['sex','smoker','region']
    numeric = ['age','bmi','children']

    encoder = OneHotEncoder(drop='first')

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat",encoder,categorical),
            ("num","passthrough",numeric)
        ]
    )

    return preprocessor


def evaluate_model(y_true,y_pred):

    mae = mean_absolute_error(y_true,y_pred)

    rmse = np.sqrt(mean_squared_error(y_true,y_pred))

    return mae,rmse