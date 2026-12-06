
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error

X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv")
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv")

numerical_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

preprocessor = make_column_transformer(
    (StandardScaler(), numerical_features),
    (OneHotEncoder(handle_unknown="ignore"), categorical_features),
    remainder="passthrough"
)

model = xgb.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3
)

pipeline = make_pipeline(preprocessor, model)
grid = GridSearchCV(
    pipeline,
    param_grid={
        "xgbregressor__n_estimators": [50, 100, 150],
        "xgbregressor__learning_rate": [0.01, 0.1, 0.2],
        "xgbregressor__max_depth": [3, 4, 5]
    },
    cv=5,
    scoring="neg_mean_squared_error",
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("Best Params:", grid.best_params_)
print("Best Score:", grid.best_score_)

y_pred = best_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print("MSE:", mse)

# Save model
joblib.dump(best_model, "deployment/best_insurance_model_v1.joblib")
print("Model saved to deployment/best_insurance_model_v1.joblib")
