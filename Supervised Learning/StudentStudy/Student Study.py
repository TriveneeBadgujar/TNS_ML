# Importing required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# Load dataset
df = pd.read_csv("StudentsPerformance.csv")

# Display initial info
print(df.head())
print(df.info())

# -------------------- Data Preprocessing --------------------

# Check for missing values
print("\nChecking for missing values:")
print(df.isnull().sum())
df.dropna(inplace=True)

# Encode categorical features
le_race = LabelEncoder()
le_parent = LabelEncoder()
le_testprep = LabelEncoder()

df['race/ethnicity'] = le_race.fit_transform(df['race/ethnicity'])
df['parental level of education'] = le_parent.fit_transform(df['parental level of education'])
df['test preparation course'] = le_testprep.fit_transform(df['test preparation course'])

# Create target: average of three scores
df['Final exam score'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)

# -------------------- Feature Selection --------------------
X = df[['race/ethnicity', 'parental level of education', 'test preparation course']]
y = df['Final exam score']

# -------------------- Train-Test Split --------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------- Model Training --------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------- Predictions --------------------
y_pred = model.predict(X_test)

# -------------------- Evaluation --------------------
print("\n📊 Evaluation Metrics:")
print("Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("Root Mean Squared Error (RMSE):", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R² Score:", r2_score(y_test, y_pred))

# -------------------- Visualization --------------------
plt.figure(figsize=(8, 5))
sns.scatterplot(x=y_test, y=y_pred, color='green')
plt.xlabel("Actual Final Scores")
plt.ylabel("Predicted Final Scores")
plt.title("Actual vs Predicted Final Exam Scores")
plt.grid(True)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.show()
