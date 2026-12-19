# Your practice file: follow README.md in this folder, one step at a time.
# Type your code below. Save and run it at the lesson's checkpoints.

from sklearn.linear_model import LinearRegression

X = [[1, 1], [2, 1], [1, 2], [3, 2], [2, 3], [4, 3]]
y = [35, 45, 40, 60, 55, 75]

model = LinearRegression()
model.fit(X, y)

print(f"Coefficient: {model.coef_}")
print(f"Intercept: {model.intercept_}")

predictions = model.predict([[3, 1], [5, 2], [2, 4]])
print(f"Predictions: {predictions}")

# Practice 1: change one feature at a time, using the same trained model.
new_student = [[2.5, 2]]
original_score = model.predict(new_student)[0]
print(f"Original input {new_student[0]}: {original_score:.2f}")

# One extra quiz, with study hours unchanged: expect 5 more points.
new_student = [[2.5, 3]]
score = model.predict(new_student)[0]
print(f"One extra quiz {new_student[0]}: {score:.2f} (change: {score - original_score:+.2f})")

# One extra study hour, with quizzes at the original value: expect 10 more points.
new_student = [[3.5, 2]]
score = model.predict(new_student)[0]
print(f"One extra hour {new_student[0]}: {score:.2f} (change: {score - original_score:+.2f})")

# predict() uses the learned parameters; it does not change them.
print(f"Coefficients after prediction: {model.coef_}")
print(f"Intercept after prediction: {model.intercept_:.2f}")


#practice 2: understand column order
new_student = [[2, 2.5]]
predicted_score = model.predict(new_student)
print(f"Predicted score for {new_student[0]}: {predicted_score[0]:.2f}")

#practice 3: Change the training examples
new_student = [[2.5, 2]]
y = [38, 45, 40, 60, 55, 75]

model = LinearRegression()
model.fit(X, y)

print(f"New Coefficient: {model.coef_}")
print(f"New Intercept: {model.intercept_}")

predicted_score = model.predict(new_student)
print(f"Predicted score for {new_student[0]} after changing training data: {predicted_score[0]:.2f}")