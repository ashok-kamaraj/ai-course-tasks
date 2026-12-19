# Your practice file: follow README.md in this folder, one step at a time.
# Type your code below. Save and run it at the lesson's checkpoints.

from sklearn.linear_model import LinearRegression
import numpy as np

X = [[1], [2], [3], [4], [5]]
y = [40, 50, 60, 70, 80]

model = LinearRegression()
model.fit(X, y)

print(f"Slope: {model.coef_}")
print(f"Slope: {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
