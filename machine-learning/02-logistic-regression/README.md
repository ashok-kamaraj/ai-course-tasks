# Lesson 2: Build a logistic regression model yourself

You will type the code in `logistic_regression.py`. This README is your guide.
The Python file starts with comments only, leaving the implementation to you.

## How to use this lesson

1. Open this README's **Preview to the Side** beside your Python file.
2. Read one step and explain its purpose in your own words.
3. Type each snippet below the previous step.
4. Predict the result at each checkpoint, save, and run.
5. Open the answer after trying, then compare it with your result.

From the workspace root, run your saved file with:

```powershell
.\.venv\Scripts\python.exe .\machine-learning\02-logistic-regression\logistic_regression.py
```

This uses the same environment and scikit-learn installation as Lesson 1.

## The problem we are solving

Previously, we predicted an exam score. Now we predict whether a student
passes: a **classification** problem. These examples are made up for learning,
not evidence about real students.

| Study hours | Result | Target label |
| --- | --- | --- |
| 1 | Fail | 0 |
| 2 | Fail | 0 |
| 3 | Fail | 0 |
| 4 | Pass | 1 |
| 5 | Pass | 1 |
| 6 | Pass | 1 |

Study hours are our single **feature**. Pass/fail is our **target**.
Each row is a **sample**. Two possible classes make this binary classification.
The numbers 0 and 1 encode categories; they are not exam scores.

Despite its name, logistic regression is used for classification. In this
binary example, it learns a linear score and converts it into a probability:

```text
z = coefficient * study hours + intercept
probability of class 1 = 1 / (1 + exp(-z))
```

The second expression is the **sigmoid** function. `exp` is the exponential
function. Sigmoid turns any real-valued score into a value between 0 and 1.
At `z = 0`, the probability is 0.5. Larger positive scores approach 1;
more negative scores approach 0. You do not need to implement it yourself here.

## Step 1: Import the model

```python
from sklearn.linear_model import LogisticRegression
```

**What and why:** This imports the class that provides training and prediction.
The package is named `scikit-learn`, but its import name is `sklearn`.

**Run checkpoint:** Save and run. No printed output is expected yet.

## Step 2: Provide the inputs

```python
X = [[1], [2], [3], [4], [5], [6]]
```

**What and why:** As in Lesson 1, rows are samples and columns are features.
The nested lists provide the two-dimensional table scikit-learn expects.

**Think first:** What is the shape of this table?

<details>
<summary>Check your answer</summary>

`(6, 1)`: six samples, one feature. `[3]` represents one sample with three hours.

</details>

## Step 3: Provide the known answers

```python
y = [0, 0, 0, 1, 1, 1]
```

**What and why:** Each label matches the input at the same position.
For example, `X[2]` is `[3]` and `y[2]` is `0`: the three-hour example failed.
This is supervised learning because the training examples include answers.

**Think first:** Why should we avoid using the old exam scores as `y` here?

<details>
<summary>Check your answer</summary>

Our task is now to predict pass/fail categories. Logistic regression treats
distinct target labels as classes, rather than fitting a continuous exam score.

</details>

## Step 4: Create the model

```python
model = LogisticRegression()
```

**What and why:** This creates an untrained model. Creating it does not yet
calculate its coefficient or intercept.

## Step 5: Train the model

```python
model.fit(X, y)
```

**What and why:** Training adjusts the coefficient and intercept using the
inputs and labels. Binary logistic regression uses log loss, which penalizes
confident wrong probabilities strongly. With the default configuration,
training also includes regularization: a penalty that discourages large
coefficients. It does not minimize the squared score errors from Lesson 1.

**Think first:** Does `fit` return a pass/fail prediction for a new student?

<details>
<summary>Check your answer</summary>

No. It learns parameters from the provided examples and returns the fitted
model. We use prediction methods afterward for new inputs.

</details>

## Step 6: Inspect what the model learned

```python
print(f"Coefficient: {model.coef_[0][0]:.2f}")
print(f"Intercept: {model.intercept_[0]:.2f}")
print(f"Classes: {model.classes_}")
```

**What and why:** For this binary model with one feature, `coef_` has one row
and one column, so `[0][0]` selects the coefficient. `intercept_` is an array
with one entry, selected by `[0]`. These shapes differ from Lesson 1.
`classes_` tells us the order used by the probability columns later.
Trailing underscores indicate attributes learned during fitting.
`.2f` displays two decimal places without changing the stored values.

**Run checkpoint:** Predict whether the coefficient should be positive or
negative, then save and run.

<details>
<summary>Check the output and interpretation</summary>

```text
Coefficient: 1.12
Intercept: -3.92
Classes: [0 1]
```

The positive coefficient means that more study hours increase the model's
linear score and its predicted probability of passing. It does not mean
each hour adds 1.12 to the probability: the sigmoid relationship is nonlinear.
Small numerical differences can occur across library versions.

</details>

## Step 7: Predict a class

```python
new_hours = [[4.5]]
predicted_classes = model.predict(new_hours)
print(f"Predicted class: {predicted_classes[0]}")
```

**What and why:** `[[4.5]]` is one sample with one feature. `predict` returns
one class label per row; `[0]` retrieves our single prediction.
Prediction uses the fitted parameters without retraining the model.

**Run checkpoint:** Which class do you expect?

<details>
<summary>Check your answer</summary>

```text
Predicted class: 1
```

Class 1 means pass according to our label mapping. It is a prediction, not a
known outcome for this new example.

</details>

## Step 8: Inspect the probabilities

```python
probabilities = model.predict_proba(new_hours)
print(f"Probability of fail: {probabilities[0][0]:.2%}")
print(f"Probability of pass: {probabilities[0][1]:.2%}")
```

**What and why:** `predict_proba` returns one row per sample and one column
per class, ordered by `model.classes_`. Here the first column is class 0
and the second is class 1. The two probabilities sum to 1.
`.2%` formats a fraction as a percentage with two decimal places.

For this binary model, a class-1 probability above 0.5 produces class 1;
below 0.5 produces class 0. An exact tie selects class 0 in this model.

**Run checkpoint:** Save and run your completed script.

<details>
<summary>Check the complete output</summary>

```text
Coefficient: 1.12
Intercept: -3.92
Classes: [0 1]
Predicted class: 1
Probability of fail: 24.59%
Probability of pass: 75.41%
```

75.41% is the model's estimated probability for this input. It is not a
measurement of the model's accuracy, or a guarantee about a real student.

</details>

## Practice 1: Change the input

Change only `new_hours` to `[[2.5]]`. Predict the class and whether the
probability of passing should rise or fall. Should the parameters change?

<details>
<summary>Check your answer</summary>

The predicted class becomes 0, with approximately 24.59% probability of
passing. The parameters stay the same because the training examples have
not changed. Running the script fits a fresh model on the same data.

</details>

## Practice 2: Predict several examples

Replace the code from Step 7 onward with:

```python
new_hours = [[2.5], [4.5], [5.5]]
predicted_classes = model.predict(new_hours)
probabilities = model.predict_proba(new_hours)

for hours, label, probs in zip(new_hours, predicted_classes, probabilities):
    print(f"Hours: {hours[0]}, class: {label}, pass probability: {probs[1]:.2%}")
```

`zip` groups corresponding rows together. The loop prints each input with
its label and probability. Predict the order of the passing probabilities.

<details>
<summary>Check your answer</summary>

The labels are 0, 1, and 1. Passing probabilities increase with study hours
because the learned coefficient is positive. Two inputs can have the same
predicted class while having different probabilities.

</details>

## Practice 3: Rebuild and explain

Close the README and create `practice_recall.py` in this folder. Try to:

1. Import logistic regression.
2. Define features and binary labels.
3. Create and train the model.
4. Predict a class and its probabilities for one new input.
5. Explain the difference between those two outputs.

Substitute `practice_recall.py` in the run command to execute this file.
Reopen the relevant step whenever you need it.

## Before moving on

- How does classification differ from regression?
- Why do we still use a two-dimensional `X`?
- What does the sigmoid do?
- How do `fit`, `predict`, and `predict_proba` differ?
- Why must we check `classes_` when interpreting probability columns?
- Why is a predicted probability not the same as accuracy?

This lesson demonstrates training and prediction, not evaluation on unseen
data. Our tiny invented dataset cannot establish real-world performance.
A later lesson can introduce train/test splits, accuracy, and confusion matrices.

## If something goes wrong

- **Missing `sklearn`:** Use the `.venv` interpreter in the run command above.
- **`NameError`:** Check spelling, capitalization, and the order of your lines.
- **`NotFittedError`:** Run `model.fit(X, y)` before predicting.
- **An error about a 2D array:** Check the nested brackets in your inputs.
- **An error about only one class:** Training needs examples of both classes here.
- **Unexpected probabilities:** Check `model.classes_` and the column you selected.
- **No output:** Save your file and make sure you have added the print statements.
