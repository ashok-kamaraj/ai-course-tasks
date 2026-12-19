# Course example: Car mileage prediction

Build a multiple linear regression model using the `Cars.csv` dataset and the
workflow from `Cars_Mileage_Prediction.ipynb`. Work through one step at a time.
Type each snippet yourself, run it, and explain what you observe before moving on.

## Before you start

Create `cars_mileage_prediction.py` in this folder beside `Cars.csv` and this
README. Open the README preview to the side in VS Code. Each code block below
continues the previous one unless a step says otherwise.

The workspace already has NumPy and scikit-learn in `.venv`. Install the three
additional libraries needed for this example from the workspace root.

```powershell
.\.venv\Scripts\python.exe -m pip install pandas matplotlib seaborn
```

Run your saved script from the workspace root after each step.

```powershell
.\.venv\Scripts\python.exe .\machine-learning\01-linear-regression\course-examples\cars_mileage_prediction.py
```

Close plot windows to allow the script to continue. In a notebook, the same
snippets can be run in separate cells in order.

## What are we predicting?

Each CSV row describes one car. The goal is to estimate its fuel economy
(`MPG`, miles per gallon), using four numeric features.

| Column | Meaning | Role |
| --- | --- | --- |
| `HP` | Horsepower | Feature |
| `VOL` | Volume measurement | Feature |
| `SP` | Speed measurement | Feature |
| `WT` | Weight measurement | Feature |
| `MPG` | Miles per gallon | Target |

The CSV does not document the exact units of `VOL`, `SP`, or `WT`. Keep the
original measurement scale when supplying values to the model.

The model learns this equation from the existing cars.

```text
predicted MPG = intercept + b1 * HP + b2 * VOL + b3 * SP + b4 * WT
```

## Step 1. Import the libraries

```python
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
```

- `Path` helps locate the CSV relative to your script.
- `pandas` loads tabular data and calculates summaries.
- `matplotlib.pyplot` displays plots and provides plot controls.
- `seaborn` makes statistical plots from DataFrames.
- `LinearRegression` calculates the intercept and coefficients during training.

**Checkpoint:** Run the file. Successful imports produce no printed output.

## Step 2. Load the dataset

```python
csv_path = Path(__file__).with_name("Cars.csv")
cars_data = pd.read_csv(csv_path)
print(cars_data.head())
```

`__file__` contains the script's path. `with_name` selects the CSV beside it,
so the script works even when launched from the workspace root. If you are
working in a notebook instead, use `Path("Cars.csv")` with the notebook's
working directory set to this folder.

`read_csv` returns a pandas DataFrame, a table with named columns. `head()`
shows the first five rows. Unlike a notebook, a Python script needs `print()`
to display these values in the terminal.

**Think first:** Which column would you try to predict if someone supplied
horsepower, volume, speed and weight?

## Step 3. Understand the data

```python
print(cars_data.shape)
print(cars_data.isna().sum())
print(cars_data.dtypes)
print(cars_data.describe())
```

- `shape` returns `(rows, columns)`.
- `isna()` marks missing values, and `sum()` counts them column by column.
- `dtypes` reports each column's data type.
- `describe()` summarizes numeric columns using counts, means, standard
  deviations, percentiles, and minimum and maximum values.

**Checkpoint:** Predict the number of columns before running.

<details>
<summary>Check your results</summary>

There are 81 rows and 5 columns. Missing-value counts are zero in every column.
`HP` and `VOL` are integer columns, and the remaining columns contain decimals.
The average MPG is approximately 34.42, with values from 12.10 to 53.70.

</details>

## Step 4. Explore linear regression assumptions

The notebook explores the data before training and examines residuals after
training. Treat the plots as diagnostic evidence. They help you investigate
whether a linear model describes the data adequately.

### 4.1 Linearity

```python
for feature in ["HP", "VOL", "SP", "WT"]:
    sns.lmplot(data=cars_data, x=feature, y="MPG")
    plt.show()
```

`lmplot` shows the actual observations and a fitted straight line for one
feature at a time. Look for curved patterns, unusual observations and how
closely the points follow the line. The loop repeats the same plot for each
feature.

**Think first:** Does MPG appear to increase or decrease as HP increases?

The notebook reports a failed linearity check. These plots can suggest
nonlinear relationships, but they describe one feature at a time. The
multiple regression assumption concerns the conditional mean of MPG given all
four features. Residual plots after fitting are useful for checking that.

### 4.2 Feature distributions and normality

```python
for feature in ["HP", "SP", "VOL", "WT"]:
    plt.figure()
    sns.histplot(data=cars_data, x=feature, kde=True)
    plt.title(f"Distribution of {feature}")
    plt.show()
```

A histogram groups values into bins and counts how many fall in each bin.
`kde=True` adds a smoothed density curve. Look for skewness and multiple peaks.
This uses `histplot` in place of the older `distplot` call in the notebook.

The notebook calls non-normal feature distributions a failed normality test.
Linear regression permits non-normal predictors. For traditional inference,
such as certain confidence intervals and hypothesis tests, investigate the
distribution of the model's errors using residuals after fitting.

### 4.3 Multicollinearity

```python
corr_matrix = cars_data.corr()
print(corr_matrix)
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.show()
```

Correlation measures the strength and direction of a linear relationship
between two variables. Its values range from -1 to +1. `annot=True` displays
the numbers inside the heatmap.

**Think first:** Find the largest positive correlation between two different
feature columns. Why might two closely related inputs be difficult to separate?

<details>
<summary>Check your results</summary>

- `VOL` and `WT` correlate at approximately 0.999.
- `HP` and `SP` correlate at approximately 0.974.
- `HP` and `MPG` correlate at approximately -0.725.

The first two pairs suggest strong multicollinearity. The model can still fit
and predict, but individual coefficients may be unstable or difficult to
interpret when features carry similar information. Pairwise correlation is
an initial diagnostic.

</details>

### 4.4 Independence of errors

The notebook labels this check "AutoRegression Passed" without showing a test.
The relevant assumption is that errors are independent. For example, with
observations collected over time, one error may be correlated with earlier
errors. This is called autocorrelation.

There is no documented time or sampling-order column in this CSV. The
independence assumption requires knowledge of how the data was collected,
so record its status as unknown for this exercise.

## Step 5. Prepare features and target

```python
X = cars_data[["HP", "VOL", "SP", "WT"]]
y = cars_data["MPG"]
print(X.shape)
print(y.shape)
```

Double brackets select multiple columns as a two-dimensional DataFrame.
Single brackets select one column as a one-dimensional Series. Every row in
`X` corresponds to the same car's observed MPG in `y`.

**Checkpoint:** The expected shapes are `(81, 4)` and `(81,)`.
All features are numeric and have no missing values, so basic ordinary least
squares fitting can proceed without encoding or missing-value imputation.

## Step 6. Create and train the model

```python
linear_model = LinearRegression()
linear_model.fit(X, y)
print("Intercept:", linear_model.intercept_)
print(pd.Series(linear_model.coef_, index=X.columns))
```

`LinearRegression()` creates an untrained model. `fit(X, y)` learns the
parameters that minimize the sum of squared residuals on the training data.
The intercept is a single constant. `coef_` stores one coefficient for each
feature in the same order as the columns of `X`.

<details>
<summary>Check the learned parameters</summary>

| Parameter | Approximate value |
| --- | ---: |
| Intercept | 30.67734 |
| HP | -0.20544 |
| VOL | -0.33605 |
| SP | 0.39563 |
| WT | 0.40057 |

Holding the other features fixed, increasing HP by one unit decreases the
model's predicted MPG by approximately 0.20544. The highly correlated
features identified in Step 4 make individual coefficient interpretations
particularly uncertain. These coefficients describe fitted relationships.

</details>

## Step 7. Predict mileage

```python
linear_model_predictions = linear_model.predict(X)
print(linear_model_predictions[:5])
```

`predict` returns one estimated MPG value per car. This reproduces the
notebook's predictions using all 81 rows that were used for fitting.
For an estimate of performance on unseen cars, use the train/test split in
Step 9.

**Checkpoint:** The first three predictions are approximately 43.44, 42.39 and
42.28. Compare the first prediction against the actual MPG in the CSV.

## Step 8. Evaluate the model and inspect residuals

### 8.1 Calculate residuals and metrics

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

error = y - linear_model_predictions
results = cars_data.copy()
results["Predicted_MPG"] = linear_model_predictions
results["Error"] = error
print(results[["MPG", "Predicted_MPG", "Error"]].head())
print("MAE:", mean_absolute_error(y, linear_model_predictions))
print("RMSE:", mean_squared_error(y, linear_model_predictions) ** 0.5)
print("R2:", r2_score(y, linear_model_predictions))
```

A residual is actual MPG minus predicted MPG. A positive residual means the
model underestimated mileage. A negative residual means it overestimated.

- **MAE** is the mean absolute error in MPG.
- **RMSE** is the square root of the mean squared error, also in MPG. It gives
  large errors more weight.
- **R2** compares squared prediction error with the error from predicting the
  mean target. A perfect fit scores 1, and a negative score is possible.

<details>
<summary>Check your training metrics</summary>

MAE is about 3.268 MPG, RMSE is about 4.347 MPG, and R2 is about 0.771.
These values describe the training data.

The `results` copy keeps the original feature table intact and avoids the
notebook's error of deleting the residual column before trying to plot it.

</details>

### 8.2 Homoscedasticity (constant error variance)

```python
sns.scatterplot(data=results, x="Predicted_MPG", y="Error")
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted MPG")
plt.ylabel("Residual (MPG)")
plt.show()
```

Look for a cloud of points above and below zero with roughly constant vertical
spread across predictions. A funnel-shaped cloud suggests changing error
variance, called heteroscedasticity. A curved pattern suggests that the
linear model may miss some structure.

For the notebook's feature-specific plots, try changing the `x` column to
`HP` or `WT`. Compare the shapes of the clouds before concluding whether the
constant-variance assumption appears reasonable.

### 8.3 Zero residual mean and residual normality

```python
print("Mean residual:", error.mean())
sns.histplot(error, kde=True)
plt.xlabel("Residual (MPG)")
plt.show()
```

With an intercept, ordinary least squares training residuals have a mean of
zero up to floating-point rounding. The value here should be close to zero
(around 10^-14 in magnitude). The notebook's actual-versus-predicted scatter
plot does not measure the residual mean, so calculate it directly.

Inspect the residual distribution for strong asymmetry and unusually extreme
values. A histogram is an initial visual check of normality. A near-zero mean
alone cannot establish that the full error assumptions hold.

To compare actual and predicted mileage visually, reproduce the notebook's
scatter plot and add a diagonal reference line.

```python
plt.scatter(y, linear_model_predictions)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.show()
```

Points on the diagonal represent exact predictions. Their distance from it
shows the discrepancy between actual and predicted mileage.

### 8.4 Run the six assumption checks yourself

Add these snippets after creating `results` in Step 8.1. They use the same
variable names as your script. NumPy and SciPy are available in the existing
scikit-learn environment.

```python
import numpy as np
from scipy import stats
```

#### 1. Linearity of the conditional mean

```python
sns.regplot(data=results, x="Predicted_MPG", y="Error", order=2, ci=None)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted MPG")
plt.ylabel("Residual (MPG)")
plt.show()
```

The quadratic trend line helps reveal curvature. It should stay approximately
horizontal around zero. A curved pattern suggests the conditional mean may
need a different functional form. Compare the line with the actual spread of
residuals, since this trend checks for quadratic curvature specifically.

#### 2. Normality of residuals

```python
stats.probplot(error, dist="norm", plot=plt)
plt.title("Normal Q-Q plot of residuals")
plt.show()

statistic, p_value = stats.shapiro(error)
print("Shapiro-Wilk statistic:", statistic)
print("Shapiro-Wilk p-value:", p_value)
```

A Q-Q plot compares ordered residuals with theoretical normal quantiles.
Points roughly along the reference line are consistent with normality.
Shapiro-Wilk tests the null hypothesis of a normal distribution. A p-value
below 0.05 suggests evidence against normality; a larger p-value does not
establish normality. Since these are estimated regression residuals, treat
this result as an approximate diagnostic alongside the plot.

**Checkpoint:** The statistic is approximately 0.962 and the p-value is
0.0166. The normality diagnostic suggests a departure from normality.

#### 3. Multicollinearity (variance inflation factor)

```python
for feature in X.columns:
    other_features = X.drop(columns=feature)
    auxiliary_model = LinearRegression()
    auxiliary_model.fit(other_features, X[feature])
    r_squared = auxiliary_model.score(other_features, X[feature])
    vif = np.inf if r_squared >= 1 else 1 / (1 - r_squared)
    print(f"{feature}: VIF = {vif:.2f}")
```

VIF measures how well the remaining features can explain each feature.
A value near 1 suggests little linear dependence. Values above 5 warrant
investigation, and values above 10 indicate substantial multicollinearity
according to common rules of thumb. Perfect linear dependence gives an
infinite VIF.

**Checkpoint:** HP is about 19.93, VOL is 638.81, SP is 20.01, and WT is
639.53. All four exceed 10, especially VOL and WT.

#### 4. Independence of errors (autocorrelation)

```python
plt.scatter(range(len(error)), error)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("CSV row position")
plt.ylabel("Residual (MPG)")
plt.show()
```

For observations in a meaningful time or sequence order, this plot can reveal
runs and trends in adjacent residuals. A Durbin-Watson statistic can also
help diagnose first-order autocorrelation when the observation order is known.

```python
if np.sum(error ** 2) > 0:
    durbin_watson = np.sum(np.diff(error) ** 2) / np.sum(error ** 2)
    print("Durbin-Watson:", durbin_watson)
```

The statistic ranges from 0 to 4, with values near 2 suggesting little
first-order autocorrelation in a meaningful sequence. The CSV's row order
has no documented temporal meaning. Although this calculation gives about
1.403, the independence of errors remains undetermined.

#### 5. Homoscedasticity (constant residual variance)

Use the scatter plot from Step 8.2 first. Then calculate the Koenker version
of the Breusch-Pagan diagnostic, using an auxiliary regression of squared
residuals on the four features.

```python
squared_error = error ** 2
variance_model = LinearRegression()
variance_model.fit(X, squared_error)
variance_r2 = variance_model.score(X, squared_error)
lm_statistic = len(X) * variance_r2
p_value = stats.chi2.sf(lm_statistic, df=X.shape[1])
print("LM statistic:", lm_statistic)
print("Homoscedasticity p-value:", p_value)
```

The null hypothesis is constant error variance. A small p-value suggests
that the variance changes with the features. The test uses an asymptotic
chi-square approximation and assumes independent observations.

**Checkpoint:** LM is about 29.112 and p is about 0.00000742, suggesting
heteroscedasticity under the test assumptions.

#### 6. Zero mean residuals

```python
mean_error = error.mean()
print("Mean residual:", mean_error)
print("Approximately zero:", np.isclose(mean_error, 0, atol=1e-10))
```

The mean should be approximately zero for this training fit with an intercept.
`np.isclose` allows for rounding in floating-point calculations. A zero sample
residual mean is a property of ordinary least squares with an intercept.
The stronger assumption that the conditional error mean is zero given the
features cannot be established by this check alone.

## Step 9. Test on unseen cars

Extend the notebook with a proper held-out evaluation. First split the data,
then fit a new model only on the training portion.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
test_model = LinearRegression()
test_model.fit(X_train, y_train)
test_predictions = test_model.predict(X_test)
print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("Test MAE:", mean_absolute_error(y_test, test_predictions))
print("Test RMSE:", mean_squared_error(y_test, test_predictions) ** 0.5)
print("Test R2:", r2_score(y_test, test_predictions))
```

`test_size=0.2` reserves about 20% of the cars for evaluation.
`random_state=42` makes this split reproducible. The test targets are used
only when checking predictions from `test_model`.

For this learning exercise, Step 4 already examined the full dataset. In a
formal evaluation, reserve test data before exploratory modelling and make
feature-selection decisions using the training data.

<details>
<summary>Check your test results</summary>

Training shape is `(64, 4)` and test shape is `(17, 4)`.
Test MAE is about 4.114 MPG, RMSE is about 5.654 MPG, and R2 is about 0.675.
A single split of this small dataset gives an estimate of unseen-data
performance that can vary with the selected test cars.

</details>

## Step 10. Save and reload the model

The notebook calls this model deployment. Here you will save the fitted
model locally and reload it to make predictions later.

```python
import pickle

model_path = csv_path.with_name("linear_intelligence_file.pkl")
with model_path.open("wb") as file:
    pickle.dump(linear_model, file)

with model_path.open("rb") as file:
    loaded_model = pickle.load(file)

print(loaded_model.predict(X.head(3)))
```

`wb` opens a binary file for writing and `rb` opens it for reading.
The `with` statement closes each file automatically. `dump` stores the model's
learned state and `load` restores it so you can predict without fitting again.
Only load pickle files you trust, since loading one can execute code.

This reproduces the notebook's full-data model persistence after the separate
held-out experiment. The three predictions should match Step 7.

Try predicting mileage for one hypothetical car using the same feature names,
measurement scales and order as training.

```python
new_car = pd.DataFrame([[100, 100, 120, 33]], columns=X.columns)
print(loaded_model.predict(new_car))
```

There is one input row with four columns. Predict the direction of the change
if you increase HP alone, then try it. Compare the change with the HP coefficient.

## Practice on your own

1. Rebuild the dataset loading and training steps without looking at the README.
2. Explain the difference between `X`, `y`, `linear_model_predictions`, and `error`.
3. Try a model using only `HP` to see how simple regression compares with all
   four features. Use the same train/test split and compare the metrics.
4. Try retaining one feature from each highly correlated pair. Compare the
   training coefficients and test metrics yourself.
5. Explain why normality of predictors and normality of residuals are different
   questions, and why fitting and evaluating on the same cars can be misleading.

## Common problems

| Error or symptom | What to check |
| --- | --- |
| `ModuleNotFoundError` | Use the workspace `.venv` and install the libraries listed above. |
| `FileNotFoundError` | Keep `Cars.csv` beside your script and check the filename. |
| `NameError` | Run or type previous steps in order and check capitalization. |
| Plot blocks execution | Close the plot window or continue in the notebook. |
| `KeyError: 'Error'` | Use the `results` DataFrame containing the residual column. |
| Feature-name or shape error | Pass a DataFrame with `HP`, `VOL`, `SP`, `WT` in training order. |
| `NotFittedError` | Call `fit` before `predict`. |


