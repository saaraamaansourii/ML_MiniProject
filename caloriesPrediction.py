# --Importing the Dependencies
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn import metrics

# --Loading Data
calories = pd.read_csv(r'D:\apply\FINAL\Accepted\Deg-DM\SecondSemester\MLDL\Mini Project\calories.csv')
# print (calories.head())


exercise_data = pd.read_csv(r"D:\apply\FINAL\Accepted\Deg-DM\SecondSemester\MLDL\Mini Project\exercise.csv")

# print (exercise_data.head())


# --.head() is a Pandas DataFrame method that shows the first 5 rows of your dataset
# To quickly check if the data loaded correctly
# To see column names
# To understand what the dataset looks like


# add calories colomn to to exercise_data => combining the two dataframes

calories_data = pd.concat([exercise_data, calories['Calories']], axis =1)
# print (calories_data.head())
# --axis = 1 refers to colomn and 0 refers to row

# --number of rows and colomns
calories_data.shape
# print(calories_data.shape)

# getting info 
calories_data.info()
# print (calories_data.info())

# checking missing values
# --calories_data.isnull() → Returns a DataFrame of True/False where True = missing (NaN)
# .sum() → Counts how many missing values are in each column
# print() → Shows the result

calories_data.isnull().sum()
# print(calories_data.isnull().sum())


# Analysing Data 

# getting some statistical measures about the data
calories_data.describe()
# print(calories_data.describe())

# mean is average, std is how spread out values are = standard deviation (how much data varies from the mean), min is minimum , 50% is median
# max is maximum
# 50% of people in this dataset have the age less than 39 




# finding distribution of all columns
sns.set()

# plotting the gender_column in count plot
sns.countplot(calories_data['Gender'])
# print(sns.countplot(calories_data['Gender']))



# finding the distribution of Age column 
sns.displot(calories_data['Age'])
sns.displot(calories_data['Height'])
sns.displot(calories_data['Weight'])
sns.displot(calories_data['Duration'])
sns.displot(calories_data['Heart_Rate'])
sns.displot(calories_data['Body_Temp'])
sns.displot(calories_data['Calories'])



# finding corellation -> two types -> positive and negative

# converting text data to numerical data 

calories_data['Gender'] = calories_data['Gender'].map({'male': 0, 'female': 1})
calories_data.head()
# print(calories_data.head())



correlation = calories_data.corr()
# constructing a heatmap to understand the correlation
plt.figure(figsize=(10,10))
sns.heatmap(correlation, cbar=True, square=True, fmt='.1f', annot=True, annot_kws={'size':8}, cmap='Reds')



#separating Features and Target
X = calories_data.drop(columns=['User_ID','Calories'], axis=1)
Y = calories_data['Calories']
# print(X)
# print(Y)


# Splitting the data into Training data and Test data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
print(X.shape, X_train.shape, X_test.shape)


# model trainig 

# -------------- Linear Regression
lin_reg_model = LinearRegression()
lin_reg_model.fit(X_train, Y_train)

lin_pred = lin_reg_model.predict(X_test)
lin_mae = metrics.mean_absolute_error(Y_test, lin_pred)
lin_r2 = metrics.r2_score(Y_test, lin_pred)

print("\n----- Linear Regression -----")
print("MAE:", lin_mae)
print("R2 Score:", lin_r2)


# ------------------ Decision Tree Regressor
dt_model = DecisionTreeRegressor()
dt_model.fit(X_train, Y_train)

dt_pred = dt_model.predict(X_test)
dt_mae = metrics.mean_absolute_error(Y_test, dt_pred)
dt_r2 = metrics.r2_score(Y_test, dt_pred)

print("\n----- Decision Tree Regressor -----")
print("MAE:", dt_mae)
print("R2 Score:", dt_r2)


# -------------- XGBRegressor
model = XGBRegressor()
model.fit(X_train, Y_train)

xgb_pred = model.predict(X_test)
xgb_mae = metrics.mean_absolute_error(Y_test, xgb_pred)
xgb_r2 = metrics.r2_score(Y_test, xgb_pred)

print("\n----- XGBRegressor -----")
print("MAE:", xgb_mae)
print("R2 Score:", xgb_r2)


# --------------------------------------------------------------
# COMPARISON TABLE
# print("\n===== MODEL COMPARISON =====")


# print(f"Linear Regression  → MAE: {lin_mae:.4f}, R2: {lin_r2:.4f}")
# print(f"Decision Tree      → MAE: {dt_mae:.4f}, R2: {dt_r2:.4f}")
# print(f"XGBoost            → MAE: {xgb_mae:.4f}, R2: {xgb_r2:.4f}")


# --------------------------------------------------------------