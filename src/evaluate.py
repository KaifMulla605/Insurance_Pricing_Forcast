import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from data_utils import load_data, evaluate_model


# create reports folder if not exists
os.makedirs("reports", exist_ok=True)

# load dataset
data = load_data("data/insurance.csv")

X = data.drop("expenses", axis=1)
y = data["expenses"]

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# load trained model
model = joblib.load("models/xgboost_model.pkl")

# predictions
y_pred = model.predict(X_test)

# evaluation
mae, rmse = evaluate_model(y_test, y_pred)

print("MAE:", mae)
print("RMSE:", rmse)

# save metrics
with open("reports/metrics.txt", "w") as f:
    f.write(f"MAE: {mae}\n")
    f.write(f"RMSE: {rmse}\n")



# -----------------------------
# 1 Heatmap
# -----------------------------

plt.figure(figsize=(8,6))

sns.heatmap(
    data.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

plt.savefig("reports/heatmap.png")

plt.close()



# -----------------------------
# 2 Expense Distribution
# -----------------------------

plt.figure(figsize=(8,5))

sns.histplot(
    data["expenses"],
    bins=30,
    kde=True
)

plt.title("Distribution of Insurance Expenses")

plt.savefig("reports/expense_distribution.png")

plt.close()



# -----------------------------
# 3 Smoking vs Cost
# -----------------------------

plt.figure(figsize=(7,5))

sns.boxplot(
    x="smoker",
    y="expenses",
    data=data
)

plt.title("Insurance Cost vs Smoking Status")

plt.savefig("reports/smoker_vs_cost.png")

plt.close()



# -----------------------------
# 4 BMI vs Cost
# -----------------------------

plt.figure(figsize=(7,5))

sns.scatterplot(
    x="bmi",
    y="expenses",
    hue="smoker",
    data=data
)

plt.title("BMI vs Insurance Cost")

plt.savefig("reports/bmi_vs_cost.png")

plt.close()



# -----------------------------
# 5 Actual vs Predicted
# -----------------------------

plt.figure(figsize=(6,6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted Insurance Prices")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
)

plt.savefig("reports/prediction_vs_actual.png")

plt.close()


print("Evaluation complete. Charts saved to reports/") 