#  1. Import Libraries
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# 2. Load Dataset
df = pd.read_csv("global_food_wastage_dataset_cleaned.csv")

# 3. Encode Categorical Columns
le_country = LabelEncoder()
le_category = LabelEncoder()
df['Country_enc'] = le_country.fit_transform(df['Country'])
df['Food_Category_enc'] = le_category.fit_transform(df['Food Category'])

# 4. Define Features (X) and Target (y)
X = df[['Year', 'Country_enc', 'Food_Category_enc',
        'Population (Million)', 'Household Waste (%)',
        'Economic Loss (Million $)']]
y = df['Total Waste (Tons)']

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train Random Forest Regressor
rf_model = RandomForestRegressor(
    n_estimators=200,   # number of trees
    max_depth=None,     # allow trees to grow fully
    random_state=42
)
rf_model.fit(X_train, y_train)

# 7. Predictions
y_train_pred = rf_model.predict(X_train)
y_test_pred  = rf_model.predict(X_test)

# 8. Evaluation Metrics Function
def print_metrics(y_true, y_pred, dataset_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{dataset_name} Metrics:")
    print(f"  MAE: {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  R² Score: {r2:.4f}\n")

# 9. Print Metrics
print_metrics(y_train, y_train_pred, "TRAINING")
print_metrics(y_test, y_test_pred, "TESTING")
joblib.dump(rf_model, "food_waste_rf_model.pkl")
