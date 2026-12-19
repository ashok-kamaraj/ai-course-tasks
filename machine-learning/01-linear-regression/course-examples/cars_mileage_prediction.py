from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

csv_path = Path(__file__).with_name("Cars.csv")
cars_data = pd.read_csv(csv_path)
print(cars_data.head())

print(cars_data.shape)
print(cars_data.isna().sum())
print(cars_data.dtypes)
print(cars_data.describe())

# for feature in ["HP", "VOL", "SP", "WT"]:
#     sns.lmplot(data=cars_data, x=feature, y="MPG")
#     plt.show()

# for feature in ["HP", "SP", "VOL", "WT"]:
#     plt.figure()
#     sns.histplot(data=cars_data, x=feature, kde=True)
#     plt.title(f"Distribution of {feature}")
#     plt.show()

# corr_matrix = cars_data.corr()
# print(corr_matrix)
# sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
# plt.show()

X = cars_data[["HP", "VOL", "SP", "WT"]]
y = cars_data["MPG"]
print(X.shape)
print(y.shape)

linear_model = LinearRegression()
linear_model.fit(X, y)

print("Coefficients:", linear_model.coef_)
print("Intercept:", linear_model.intercept_)
print(pd.Series(linear_model.coef_, index=X.columns))

linear_model_predictions = linear_model.predict(X)
print("Predictions:", linear_model_predictions[:5])

error = y - linear_model_predictions
results = cars_data.copy()
results["Predicted_MPG"] = linear_model_predictions
results["Error"] = error
print(results.head())

print("Mean Absolute Error (MAE):", mean_absolute_error(y, linear_model_predictions))
print("Mean Squared Error (MSE):", mean_squared_error(y, linear_model_predictions))
print("Root Mean Squared Error (RMSE):", mean_squared_error(y, linear_model_predictions) ** 0.5)
print("R-squared (R2):", r2_score(y, linear_model_predictions))

# sns.scatterplot(data=results, x="Predicted_MPG", y="Error")
# plt.axhline(0, color="red", linestyle="--")
# plt.xlabel("Predicted MPG")
# plt.ylabel("Residual (MPG)")
# plt.show()


# print("Mean residual:", error.mean())
# sns.histplot(error, kde=True)
# plt.xlabel("Residual (MPG)")
# plt.show()

plt.scatter(y, linear_model_predictions)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color="red")
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.show()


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



new_car = pd.DataFrame([[100, 100, 120, 33]], columns=X.columns)
print("New car features:", new_car)
print(test_model.predict(new_car))