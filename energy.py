import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error

# Create simple dataset (no CSV needed)
data = pd.DataFrame({
    'hour': list(range(24)) * 10,
    'day': [i % 7 for i in range(240)],
    'Energy': [50 + i % 24 + (i % 7)*2 for i in range(240)]
})

# Features & target
X = data[['hour', 'day']]
y = data['Energy']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = MLPRegressor(hidden_layer_sizes=(50,50), max_iter=500)
model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Error
mae = mean_absolute_error(y_test, pred)
print("Mean Absolute Error:", mae)

# Plot
plt.scatter(y_test, pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Energy Forecasting")
plt.show()