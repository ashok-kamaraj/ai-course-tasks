# Lesson 1: Build a linear regression model yourself

You will type the code in `linear_regression.py`. This README is your guide.
The Python file starts with comments only, leaving the implementation to you.

## How to use this lesson

1. Keep this README beside your Python file. In VS Code, use **Open Preview to the Side** for the README.
2. Read one step and explain its purpose in your own words.
3. Type the small snippet yourself. Add it below the previous step unless told to change a line.
4. At each checkpoint, predict what will happen, save your file, and run it.
5. Open the answer after you have tried. If your result differs, inspect the code and error.

Typing is one part of the practice. Predicting results, changing examples, and
explaining why a line exists will help you check your understanding.
You do not need to memorize every method name immediately.

## Before you start

Open `ai-course-tasks` as your workspace and open
`machine-learning/01-linear-regression/linear_regression.py`.
The Python environment and scikit-learn are already installed for this workspace.

To run your saved file, use this command in VS Code's terminal **from the workspace root**:

```powershell
.\.venv\Scripts\python.exe .\machine-learning\01-linear-regression\linear_regression.py
```

The first path selects this project's Python environment. The second selects
your script. Reuse this command at every run checkpoint.

## The problem we are solving

We want to predict an exam score from study hours. These values are made up
for learning; they are not evidence about real students.

| Study hours | Observed score |
| --- | --- |
| 1 | 40 |
| 2 | 50 |
| 3 | 60 |
| 4 | 70 |
| 5 | 80 |

- A **sample** is one example: one row in this table.
- A **feature** is an input used for prediction: study hours here.
- A **target** is the known answer we want the model to learn to predict: the score.
- **Supervised learning** means training with examples that include known targets.
- **Regression** means predicting a numeric value.

We use **simple linear regression**: one feature and a straight-line model.

```text
predicted score = slope * study hours + intercept
```

The slope controls the change in the prediction for one extra study hour.
The intercept is the line's prediction at zero hours.
These are the model's two **parameters**: values calculated during training.

Your goal is to train the model, inspect those parameters, and predict a score
for 3.5 hours.

## Step 1: Import the model

Type:

```python
from sklearn.linear_model import LinearRegression
```

**What and why:** This imports the class that supplies linear regression's
fitting and prediction operations. The installed package is called
`scikit-learn`; its Python import name is `sklearn`.

**Run checkpoint:** Save and run your file. No printed output is expected yet.
Finishing without an error confirms that this interpreter can import the library.

## Step 2: Provide the inputs

Add:

```python
X = [[1], [2], [3], [4], [5]]
```

**What and why:** `X` is the conventional name for the input feature table.
Scikit-learn expects rows to represent samples and columns to represent
features. Each inner list is one row. `[3]` is one sample with one feature
whose value is 3.

**Think first:** Why do we use nested lists when we have only one feature?
How many rows and columns does this input have?

<details>
<summary>Check your answer</summary>

The table still needs both a sample dimension and a feature dimension.
There are five rows and one column, giving a shape of `(5, 1)`.
Using `[1, 2, 3, 4, 5]` would provide a one-dimensional input instead of the
two-dimensional feature table this model expects.

</details>

## Step 3: Provide the known answers

Add:

```python
y = [40, 50, 60, 70, 80]
```

**What and why:** `y` contains the targets in the same order as `X`.
`X[0]`, which is `[1]`, pairs with `y[0]`, which is `40`.
There is one target per sample, so a one-dimensional list works here.

**Think first:** What would go wrong if you rearranged only `y`?

<details>
<summary>Check your answer</summary>

You would pair inputs with different answers and change what the model learns.
The code could still run, but it would be learning from incorrectly matched data.

</details>

## Step 4: Create the model

Add:

```python
model = LinearRegression()
```

**What and why:** This creates a model configured to fit a line, including an
intercept by default. Creating it does not teach it the relationship in your data.

**Checkpoint:** The model exists now, but it has not seen `X` or `y` yet.
It is not ready to predict.

## Step 5: Train the model

Add:

```python
model.fit(X, y)
```

**What and why:** `fit` trains the model using the features and known targets.
It calculates the slope and intercept that minimize the sum of squared errors.

For each sample:

```text
error = actual score - predicted score
squared error = error * error
```

For an actual score of 60 and a prediction of 55, the squared error is 25.
Squaring prevents positive and negative errors from cancelling and gives
larger mistakes more weight. Adding these squared errors gives the quantity
that training minimizes.

**Think first:** Why does `fit` need both `X` and `y`?

<details>
<summary>Check your answer</summary>

`X` provides the inputs, and `y` provides the answers against which predictions
are compared. Together they define the relationship the model should learn.
`fit` stores the learned parameters on `model`.

</details>

## Step 6: Inspect what the model learned

Add:

```python
print(f"Slope: {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")
```

**First line:** `coef_` contains the learned coefficients, one per feature.
With one feature, its only coefficient is the slope; `[0]` selects it.

**Second line:** `intercept_` is the learned constant added to the feature's
contribution. It allows the fitted line to have a nonzero value at zero hours.

The trailing underscore in these attribute names follows scikit-learn's
convention for values learned during fitting. `.2f` displays two decimal
places; it does not change the stored values.

**Run checkpoint:** Looking at the table, how much does the score increase
for each extra hour? Use that to predict the slope. Then save and run.

<details>
<summary>Check the output and interpret it</summary>

```text
Slope: 10.00
Intercept: 30.00
```

The model learned this equation:

```text
predicted score = 10 * study hours + 30
```

Try substituting any training input. For 2 hours, `10 * 2 + 30 = 50`, which
matches its target. All five examples lie on this line, so the training errors
are zero. We supplied the examples; training calculated 10 and 30.

The intercept is a prediction at zero hours. There is no zero-hour sample in
our table, so 30 is not an independently verified score.

</details>

## Step 7: Make a prediction

Add:

```python
new_hours = [[3.5]]
predicted_scores = model.predict(new_hours)
```

**First line:** Supplies a new input in the same format as `X`: one sample,
one feature. Its shape is `(1, 1)`.

**Second line:** Uses the learned parameters to calculate a prediction.
`predict` returns an array with one prediction per input row. Here it contains
one prediction. This operation does not retrain the model.

**Think first:** Why do we pass only the inputs to `predict`, while `fit`
needed inputs and targets? What number should this prediction contain?

<details>
<summary>Check your answer</summary>

At prediction time, the model already has its learned parameters. The unknown
target is what we want it to estimate. It calculates `10 * 3.5 + 30 = 65`.
Because 3.5 lies within the training input range, this is called interpolation.

</details>

## Step 8: Display the prediction

Add:

```python
print(f"Predicted score for {new_hours[0][0]} study hours: {predicted_scores[0]:.2f}")
```

**What and why:** This displays the input and the corresponding prediction
so you can inspect the result.

- `new_hours[0][0]` retrieves the first row's first feature: 3.5.
- `predicted_scores[0]` retrieves the prediction for that row.
- `.2f` again formats the displayed number to two decimal places.

**Run checkpoint:** Save and run your completed script.

<details>
<summary>Check the complete output</summary>

```text
Slope: 10.00
Intercept: 30.00
Predicted score for 3.5 study hours: 65.00
```

</details>

## Practice 1: Change the input

Change only the `new_hours` line to use 4.5 hours. Before running:

1. Calculate the expected prediction yourself.
2. Decide whether the slope and intercept should change.
3. Run the script and explain the result in your own words.

<details>
<summary>Check your answer</summary>

The prediction becomes 75. The slope remains 10 and the intercept remains 30.
Running the script trains a fresh model, but it uses the same training examples,
so the learned parameters stay the same.

</details>

## Practice 2: Change the training examples

Restore the prediction input to 3.5 hours. Replace only the `y` line with:

```python
y = [42, 49, 61, 68, 80]
```

These targets no longer follow one perfect line. Before running, decide
whether you expect the learned parameters to stay the same. Run and inspect them.

<details>
<summary>Check your answer</summary>

The slope becomes 9.50, the intercept becomes 31.50, and the prediction becomes
64.75. The fitted line is a compromise that minimizes the sum of squared errors;
it does not pass through every training point.

</details>

## Practice 3: Rebuild and explain

Close the README temporarily and create your own `practice_recall.py` beside
`linear_regression.py`. Try to rebuild the original example from these goals:

1. Import the model.
2. Define the features and targets.
3. Create and train the model.
4. Predict for a new input.
5. Display the learned parameters and prediction.

For each line, say what it contributes. Reopen the relevant step when needed.
To run this second file, substitute `practice_recall.py` for
`linear_regression.py` in the terminal command.

## Before moving on

Try answering these without looking back:

- What is a feature, and what is a target?
- Why is `X` two-dimensional?
- What does training calculate?
- How does `fit` differ from `predict`?
- Why can changing the training targets change a later prediction?

This lesson demonstrates fitting and prediction. It does not measure how
accurately the model predicts unseen examples: we have no observed target
for 3.5 hours to compare against. A later lesson will introduce a train/test
split and an error metric.

## If something goes wrong

- **`ModuleNotFoundError: No module named 'sklearn'`:** Use the run command above so you select the project's `.venv` interpreter.
- **`NameError`:** Check spelling, capitalization (`X` versus `x`), and whether the variable was defined above the line using it.
- **`NotFittedError`:** Make sure `model.fit(X, y)` runs before prediction.
- **`AttributeError` for `coef_` or `intercept_`:** Check their spelling and make sure fitting has already run.
- **An error about a 2D array:** Check the nested brackets in `X` and `new_hours`.
- **No output:** The early steps do not print anything. After adding the print statements, save the file and run it again.

If the environment needs recreating later, run these from the workspace root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\machine-learning\requirements.txt
```

The first command creates the project environment. The second installs the
libraries listed in `requirements.txt` into it.

Optional API reference: [scikit-learn LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html).
