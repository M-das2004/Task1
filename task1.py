import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import os

# --- Step 1: Import the dataset and explore basic info ---

# Check if the file exists and load the Titanic dataset
file_path = 'Titanic-Dataset.csv'
if not os.path.exists(file_path):
    raise FileNotFoundError(f"The file {file_path} does not exist in the current directory.")

df = pd.read_csv(file_path)

print("--- Initial Data Exploration ---")
print("First 5 rows of the dataset:")
print(df.head())

print("\nBasic information about the data (data types, non-null counts):")
df.info()

print("\nNumber of missing values per column:")
print(df.isnull().sum())

# --- Step 2: Handle missing values ---

# Fill missing 'Age' values with the mean
mean_age = df['Age'].mean()
df = df.assign(Age=df['Age'].fillna(mean_age))
print("\n'Age' missing values filled with the mean.")

# Fill missing 'Embarked' values with the mode
mode_embarked = df['Embarked'].mode()[0]
df = df.assign(Embarked=df['Embarked'].fillna(mode_embarked))
print("'Embarked' missing values filled with the mode.")

# Drop the 'Cabin' column due to excessive missing values
df = df.drop(columns=['Cabin'])
print("'Cabin' column dropped due to too many missing values.")

print("\nMissing values after handling:")
print(df.isnull().sum())

# --- Step 3: Convert categorical features into numerical using encoding ---

# Convert 'Sex' column to numerical values: 0 for male, 1 for female
df = df.assign(Sex=df['Sex'].map({'male': 0, 'female': 1}))
print("\n'Sex' column converted to numerical (0 for male, 1 for female).")

# Convert 'Embarked' column using one-hot encoding
df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked', drop_first=True, dtype=int)
print("'Embarked' column one-hot encoded.")

print("\nDataFrame after converting categorical features:")
print(df.head())

# --- Step 4: Normalize/standardize the numerical features ---

# Standardize 'Age' and 'Fare'
scaler = StandardScaler()
numerical_cols = ['Age', 'Fare']
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
print("\n'Age' and 'Fare' columns standardized.")

# --- Step 5: Visualize outliers and remove them ---

print("\n--- Visualizing Outliers in 'Fare' ---")
# Boxplot for 'Fare' before outlier removal
plt.figure(figsize=(8, 6))
sns.boxplot(x=df['Fare'], color='skyblue')
plt.title('Boxplot of Fare (Before Outlier Removal)')
plt.grid(True, axis='x', linestyle='--', alpha=0.7)
plt.show()

# Function to remove outliers using the IQR method
def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_outliers_removed = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
    return df_outliers_removed

# Remove outliers from 'Fare'
original_rows = len(df)
df = remove_outliers_iqr(df, 'Fare')
new_rows = len(df)
print(f"Removed {original_rows - new_rows} outliers from the 'Fare' column.")

# Boxplot for 'Fare' after outlier removal
plt.figure(figsize=(8, 6))
sns.boxplot(x=df['Fare'], color='lightgreen')
plt.title('Boxplot of Fare (After Outlier Removal)')
plt.grid(True, axis='x', linestyle='--', alpha=0.7)
plt.show()

# --- Final check of the preprocessed data ---

print("\n--- Final Preprocessed Data ---")
print("First 5 rows of the cleaned and preprocessed dataset:")
print(df.head())
print("\nInformation on the final dataset:")
df.info()