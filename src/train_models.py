import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("../dataset/student_data.csv")

# Features and target
X = data.drop("Score", axis=1)
y = data["Score"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(n_estimators=100),
    "SVR": SVR(),
    "KNN": KNeighborsRegressor()
}

results = []

print("\nModel Performance Comparison\n")

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    results.append([name, mae, rmse, r2])

    print(f"{name}")
    print("MAE:", round(mae,2))
    print("RMSE:", round(rmse,2))
    print("R2:", round(r2,2))
    print("-"*30)

# Save results
df = pd.DataFrame(results, columns=["Model","MAE","RMSE","R2"])
df.to_csv("../results/model_results.csv", index=False)

print("\nResults saved to results/model_results.csv")
