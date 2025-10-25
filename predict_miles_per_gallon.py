import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import seaborn as sns

data_url = "mpg.csv"
df = pd.read_csv(data_url, na_values='?')


#drop rows with missing values
df = df.dropna()
features = ['horsepower', 'weight', 'displacement', 'acceleration', 'cylinders']
target = 'mpg'

correlation_matrix = df[features + [target]].corr()

#heatmap of feature importance
plt.figure(figsize=(8,6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation heatmap for Feature Importance")
plt.show()

X = df[['horsepower', 'weight', 'displacement', 'cylinders']].values
Y = df['mpg'].values

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)
mse = mean_squared_error(Y_test, Y_pred) 
print(f"mean squared error: {mse:.2f}")

#plot the true vs predicted mpg
plt.figure(figsize=(8,6))
plt.scatter(Y_test, Y_pred, alpha=0.75, color='blue', label='Predicted vs True')
plt.plot([min(Y_test), max(Y_test)], [min(Y_test), max(Y_test)], color='red', linestyle='--', label='Ideal Prediction Line')

for (true_value, predicted_value) in zip(Y_test, Y_pred):
    plt.plot([true_value, true_value], [true_value, predicted_value], color='gray', linestyle='-', linewidth=0.5)

plt.xlabel('True MPG')
plt.ylabel("Predicted MPG")
plt.title("True MPG vs Predicted MPG with prediction Errors")
plt.legend()
plt.grid(True)
plt.show()
df.info()