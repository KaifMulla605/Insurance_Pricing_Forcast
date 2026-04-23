Insurance Pricing Forecast using XGBoost

Project Overview

This project predicts insurance premiums using machine learning techniques with XGBoost regression.

The model uses demographic and health-related features such as:

- Age
- BMI
- Smoking status
- Region
- Number of children

to estimate medical insurance expenses.

----------------------------------------------------------------------------------------

Technologies Used

- Python
- Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn

------------------------------------------------------------------------------------------

Features

- Data preprocessing and encoding
- Insurance price prediction
- MAE and RMSE evaluation
- Automated visualization reports
- Trained model artifact saving

------------------------------------------------------------------------------------------

Generated Reports

The project automatically generates:

- Correlation heatmap
- Expense distribution plot
- Smoking vs insurance cost analysis
- BMI vs cost visualization
- Actual vs predicted comparison

All reports are saved inside the `reports/` folder.

------------------------------------------------------------------------------------------

Model Performance

Example metrics:

- MAE: 2467
- RMSE: 4492

------------------------------------------------------------------------------------------

Run the Project

Install dependencies
pip install -r requirements.txt

Train model
python src/train.py
Generate evaluation reports
python src/evaluate.py
