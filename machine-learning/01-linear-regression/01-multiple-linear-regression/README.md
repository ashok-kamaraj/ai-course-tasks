# Lesson 3: Build a multiple linear regression model yourself

You will type the code in `multiple_linear_regression.py`. This README is
your guide. The Python file starts with comments only so you can build it yourself.

## How to use this lesson

1. Open this README's **Preview to the Side** beside your Python file.
2. Read each step and explain its purpose in your own words.
3. Type each snippet below the previous step.
4. Predict the result at each checkpoint, save, and run.
5. Open the answer after trying and compare it with your result.

From the workspace root, run your saved file with:

```powershell
.\.venv\Scripts\python.exe .\machine-learning\01-linear-regression\03-multiple-linear-regression\multiple_linear_regression.py
```

This uses the same Python environment and libraries as the earlier lessons.

## The problem we are solving

In Lesson 1, we predicted an exam score using study hours alone. Now we add
a second feature: the number of practice quizzes completed.
These values are invented for learning, not evidence about real students.

| Study hours | Practice quizzes | Observed score |
| --- | --- | --- |
| 1 | 1 | 35 |
| 2 | 1 | 45 |
| 1 | 2 | 40 |
| 3 | 2 | 60 |
| 2 | 3 | 55 |
| 4 | 3 | 75 |

Each row is one **sample**. Study hours and practice quizzes are our two
**features**. The exam score is our single **target**.

**Multiple linear regression** predicts a numeric target using more than
one feature. It does not mean predicting multiple targets or training a
separate model for each feature. Unlike logistic regression, this model
predicts a score rather than a class or probability.

```text
predicted score = coefficient_1 * study hours
                + coefficient_2 * practice quizzes
                + intercept
```

The model learns one coefficient per feature and one intercept. With two
features, its predictions form a plane rather than the line from Lesson 1.

## Step 1: Import the model

```python
from sklearn.linear_model import LinearRegression
```

**What and why:** We use the same class as simple linear regression.
It supports multiple features without a different import.

**Run checkpoint:** Save and run. No printed output is expected yet.

## Step 2: Provide both input features

```python
X = [[1, 1], [2, 1], [1, 2], [3, 2], [2, 3], [4, 3]]
```

**What and why:** Each inner list is one sample. The first value is study
hours; the second is practice quizzes. For example, `[3, 2]` represents
three study hours and two quizzes.

Keep the column order consistent for every training and prediction row.
The model receives numbers and does not know what their names mean.

**Think first:** What is the shape of `X`? How is it different from Lesson 1?

<details>
<summary>Check your answer</summary>

The shape is `(6, 2)`: six samples and two features. Lesson 1 had one
feature per row. Adding a feature adds a column, not a new target.

</details>

## Step 3: Provide the known answers

```python
y = [35, 45, 40, 60, 55, 75]
```

**What and why:** There is one exam score per sample, in the same order
as `X`. `X[3]`, which is `[3, 2]`, pairs with `y[3]`, which is `60`.
Even with two features, our target list remains one-dimensional.

**Think first:** Should we supply two targets per row because we have two features?

<details>
<summary>Check your answer</summary>

No. We use two inputs to predict one output: the exam score.
The number of features does not determine the number of targets.

</details>

## Step 4: Create the model

```python
model = LinearRegression()
```

**What and why:** This creates an untrained model. By default it includes
an intercept. It has not learned any coefficients yet.

## Step 5: Train the model

```python
model.fit(X, y)
```

**What and why:** Training calculates both coefficients and the intercept
together to minimize the sum of squared prediction errors, just as in Lesson 1.

```text
error = observed score - predicted score
squared error = error * error
```

Each prediction uses both features. The model fits their combined relationship
to the target, rather than fitting each column independently.

**Think first:** Which values does training learn, and which do we provide?

<details>
<summary>Check your answer</summary>

We provide the feature values and observed scores. Training learns two
coefficients and one intercept. It does not change the examples we supplied.

</details>

## Step 6: Inspect what the model learned

```python
print(f"Study-hours coefficient: {model.coef_[0]:.2f}")
print(f"Practice-quizzes coefficient: {model.coef_[1]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
```

**What and why:** For this single-target model, `coef_` contains one value
per feature, in the same order as the columns of `X`. `[0]` selects the
study-hours coefficient and `[1]` selects the quiz coefficient.
`intercept_` is a single number. `.2f` displays two decimal places.

**Run checkpoint:** Compare the first two table rows: only hours change.
Then compare the first and third rows: only quizzes change. Predict the
coefficients before running.

<details>
<summary>Check the output and interpretation</summary>

```text
Study-hours coefficient: 10.00
Practice-quizzes coefficient: 5.00
Intercept: 20.00
```

The learned equation is:

```text
predicted score = 10 * study hours + 5 * practice quizzes + 20
```

Holding the quiz count fixed, one additional study hour increases the
model's predicted score by 10. Holding hours fixed, one additional quiz
increases it by 5. These are model relationships, not proof of causal effects.

The intercept is the prediction when both features are zero. We have no
such example, so it is not an independently verified score.

These invented examples fit the equation exactly, apart from floating-point
rounding. Real data generally will not fit a plane perfectly.

</details>

## Step 7: Make a prediction

```python
new_student = [[2.5, 2]]
predicted_scores = model.predict(new_student)
```

**What and why:** The new input has one row and two columns: 2.5 study
hours and two quizzes. It must use the same feature order as training.
`predict` returns one prediction per row and does not retrain the model.

**Think first:** Use the learned equation to calculate the expected score.

<details>
<summary>Check your answer</summary>

`10 * 2.5 + 5 * 2 + 20 = 55`.
The target is unknown at prediction time; we supply only the features.

</details>

## Step 8: Display the prediction

```python
print(f"Predicted score: {predicted_scores[0]:.2f}")
```

**What and why:** `[0]` selects the prediction for the first and only input row.

**Run checkpoint:** Save and run your completed script.

<details>
<summary>Check the complete output</summary>

```text
Study-hours coefficient: 10.00
Practice-quizzes coefficient: 5.00
Intercept: 20.00
Predicted score: 55.00
```

</details>

## Practice 1: Change one feature at a time

Change only `new_student` to `[[2.5, 3]]`. Predict the change in score.
Then try `[[3.5, 2]]` and compare it with the original input.
Should the learned parameters change?

<details>
<summary>Check your answer</summary>

`[[2.5, 3]]` predicts 60: one extra quiz adds 5.
`[[3.5, 2]]` predicts 65: one extra hour adds 10.
The parameters stay the same because the training examples have not changed.

</details>

## Practice 2: Understand column order

Try `new_student = [[2, 2.5]]`. Calculate the prediction first.
Would Python know if you accidentally swapped hours and quizzes?

<details>
<summary>Check your answer</summary>

The prediction is `10 * 2 + 5 * 2.5 + 20 = 52.5`.
The model still interprets the first value as hours and the second as quizzes.
It accepts the numbers without knowing you swapped their meaning. Although
2.5 completed quizzes is not a natural count here, the numeric model accepts it.
Correct dimensions alone do not guarantee correct input meaning.

</details>

## Practice 3: Change the training examples

Restore `new_student` to `[[2.5, 2]]`. Change the first target from 35 to 38,
leaving the other targets unchanged. Predict whether the coefficients might
change, then run and inspect them.

<details>
<summary>Check your answer</summary>

The parameters change because fitting now balances a different set of errors.
The examples no longer lie on the original plane. Changing one target can
affect both coefficients and the intercept because they are fitted together.
Restore the original target before continuing if you want the earlier output.

</details>

## Practice 4: Rebuild and explain

Close the README and create `practice_recall.py` in this folder. Try to:

1. Import the model.
2. Define two features per sample and one target per sample.
3. Create and train the model.
4. Print both coefficients and the intercept.
5. Predict a score for one new sample.

Explain what each line contributes. Reopen the relevant step when needed.
Substitute `practice_recall.py` in the run command to execute that file.

## Before moving on

- What does “multiple” refer to in multiple linear regression?
- Why does each prediction row need two values?
- How do you match a coefficient to its feature?
- What does “holding the other feature fixed” mean?
- Why can swapping columns silently produce incorrect predictions?
- Why does a perfect fit on these examples not prove good performance on new data?

Adding features does not automatically improve predictions on unseen data.
Features that duplicate each other or are strongly related can make individual
coefficients difficult to interpret. For example, supplying study time in both
hours and minutes does not provide two independent sources of information.
Our example varies hours and quizzes separately so their contributions can be learned.

Coefficient sizes also depend on units: a coefficient per hour cannot be
compared directly with one per minute as a measure of feature importance.
Linear regression does not enforce score limits such as 0 to 100.

This lesson demonstrates fitting and prediction. We have no observed score
for our new student, so we have not measured prediction error on unseen data.
A later lesson can introduce a train/test split and regression error metrics.

## If something goes wrong

- **Missing `sklearn`:** Use the `.venv` interpreter in the run command above.
- **`NameError`:** Check spelling, capitalization, and the order of your lines.
- **`NotFittedError`:** Run `model.fit(X, y)` before predicting.
- **An error about a 2D array:** Use nested lists, including for one new sample.
- **An error about the number of features:** Every input row needs two values.
- **Inconsistent sample counts:** `X` and `y` must contain the same number of samples.
- **Unexpected predictions:** Check the column order and input units.
- **No output:** Save your file and make sure you have added the print statements.
