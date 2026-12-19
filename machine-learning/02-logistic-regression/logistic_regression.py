# Your practice file: follow README.md in this folder, one step at a time.
# Type your code below. Save and run it at the lesson's checkpoints.

from sklearn.linear_model import LogisticRegression

X = [[1], [2], [3], [4], [5], [6]]
y = [0, 0, 0, 1, 1, 1]

model = LogisticRegression()
model.fit(X, y)

print(f"Coefficient: {model.coef_}")
print(f"Intercept: {model.intercept_}")
print(f"Classes: {model.classes_}")

new_hours = [[4.5], [1.2], [6.8]]
predictions = model.predict(new_hours)  
print(f"Predictions for {new_hours}: {predictions}")

probabilities = model.predict_proba(new_hours)
print(f"Probabilities for {new_hours}: {probabilities}")

print(f"Probability of fail: {probabilities[0][0]:.2%}")
print(f"Probability of pass: {probabilities[0][1]:.2%}")