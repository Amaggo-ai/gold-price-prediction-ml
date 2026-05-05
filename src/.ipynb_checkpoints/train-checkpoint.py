from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

from data_loader import load_data
from features import create_features
from model import train_model

# Load data
df = load_data("../data/GLD.csv")

# Features
X, y, df = create_features(df)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Train
model = train_model(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)
