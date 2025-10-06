''' import kagglehub and download the latest version of the dataset '''
# import kagglehub

''' Download latest version'''
# path = kagglehub.dataset_download("nabeelqureshitiii/student-performance-dataset")
# print("Path to dataset files:", path)


''' import necessary libraries '''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score , mean_absolute_error
from sklearn.model_selection import train_test_split


''' Load the and make sure its correctly imported dataset '''
data = pd.read_csv("student_performance.csv")
# print(data.head())


''' Check for missing values '''
# print(data.isnull().sum())
''' ok nice no missing values '''


''' input and output features '''
# X = data[['weekly_self_study_hours']]
# y = data['total_score']


''' Split the dataset into training and testing sets '''
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


''' Create and train the model '''
# model = LinearRegression()
# model.fit(X_train, y_train)
# predicted_scores = model.predict(X)


''' valid regression metrics '''
# mae = mean_absolute_error(y, predicted_scores)
# mse = mean_squared_error(y, predicted_scores)
# rmse = np.sqrt(mse)
# r2 = r2_score(y, predicted_scores)
''' r2 score is 0.66 which means predictions are good but not perfect as it is not close to 1 '''


''' Print the regression metrics '''
# print("Mean Absolute Error (MAE):", round(mae, 2))
# print("Mean Squared Error (MSE):", round(mse, 2))
# print("Root Mean Squared Error (RMSE):", round(rmse, 2))
# print("R-squared (R2):", round(r2, 2))
''' the round () function is used to limit the decimal points '''


''' Histogram of study scores '''
# plt.figure(figsize=(10, 6))
# plt.hist(data['total_score'], bins=30, color='skyblue', edgecolor='black')
# plt.title('Distribution of Total Scores')
# plt.xlabel('Total Score')
# plt.ylabel('No of Students')
# plt.grid(True)
# plt.savefig('score_distribution.png')  
# plt.show()


'''scatter plot of actual study hours vs actual scores along with line plot of predicted scores'''
# plt.figure(figsize=(10, 6))
# plt.scatter(X, y, color='blue', label='Actual Scores')
# plt.plot(X, predicted_scores, color='red', linewidth=2, label='Predicted Scores')
# plt.title('Model Prediction: Study Hours vs Total Scores and Regression Line vs Actual Scores')
# plt.xlabel('Weekly Self Study Hours')
# plt.ylabel('Total Score')
# plt.legend()
# plt.grid(True)
# plt.savefig('study_hours_vs_scores_model_vs_actual.png')
# plt.show()


''' summary of the model '''
# our model predicts that for every additional hour a student studies per week, their total score increases
# but wait even for 0 hours of study the model predicts a score of around 50 which means there are other factors
# such as attendance percentage , participation in class and even more factors not mentioned in the dataset 
# and which cant be measured like learning ability , IQ , family support etc which also play a role in determining the final score

# hence this is a simple linear regression model and can be improved by adding more features and giving in more data possible 
# lets try that 

''' input and output features '''
X = data[['weekly_self_study_hours', 'attendance_percentage', 'class_participation']]
y = data['total_score']
# print(X.head())


''' Split the dataset into training and testing sets '''
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


''' Create and train the model '''
model = LinearRegression()
model.fit(X_train, y_train)
predicted_scores = model.predict(X)


''' valid regression metrics '''
mae = mean_absolute_error(y, predicted_scores)
mse = mean_squared_error(y, predicted_scores)
rmse = np.sqrt(mse)
r2 = r2_score(y, predicted_scores)


''' Print the regression metrics '''
# print("Mean Absolute Error (MAE):", round(mae, 2))
# print("Mean Squared Error (MSE):", round(mse, 2))
# print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R-squared (R2):", round(r2, 2))
''' r2 score is 0.66 which means predictions are good but not perfect as it is not close to 1 '''


'''scatter plot of actual study hours vs actual scores along with line plot of predicted scores'''
# plt.figure(figsize=(10, 6))
# plt.scatter(data['weekly_self_study_hours'], y, color='blue', label='Actual Scores')
# plt.plot(data['weekly_self_study_hours'], predicted_scores, color='red', linewidth=2, label='Predicted Scores')
# plt.title('Model Prediction: Study Hours vs Total Scores and Regression Line vs Actual Scores')
# plt.xlabel('Weekly Self Study Hours')
# plt.ylabel('Total Score')
# plt.legend()
# plt.grid(True)
# plt.savefig('updated_study_hours_vs_scores_model_vs_actual.png')
# plt.show()


''' matplotlib error fix for large datasets cant plot wayy too many points at once'''
import matplotlib as mpl
mpl.rcParams['agg.path.chunksize'] = 10000


''' scatter plot of attendance percentage vs actual scores along with line plot of predicted scores'''
# plt.figure(figsize=(10, 6))
# plt.scatter(data['attendance_percentage'], y, color='blue', label='Actual Scores')
# plt.plot(data['attendance_percentage'], predicted_scores, color='red', linewidth=2, label='Predicted Scores')
# plt.title('Model Prediction: Attendance Percentage vs Total Scores and Regression Line vs Actual Scores')
# plt.xlabel('Attendance Percentage')
# plt.ylabel('Total Score')
# plt.legend()
# plt.grid(True)
# plt.savefig('attendance_vs_scores_model_vs_actual.png')
# plt.show()


''' scatter plot of class participation vs actual scores along with line plot of predicted scores'''
plt.figure(figsize=(10, 6))
plt.scatter(data['class_participation'], y, color='blue', label='Actual Scores')
plt.plot(data['class_participation'], predicted_scores, color='red', linewidth=2, label='Predicted Scores')
plt.title('Model Prediction: Class Participation vs Total Scores and Regression Line vs Actual Scores')
plt.xlabel('Class Participation')
plt.ylabel('Total Score')
plt.legend()
plt.grid(True)
plt.savefig('class_participation_vs_scores_model_vs_actual.png')
plt.show()


''' summary of the model '''
# final score majorly depends on weekly self study hours as for atendance percentage and class participation
# it showes a very weak correlation with the final score as seen by visuals
# hence this is a simple linear regression model and can be improved by adding more features and giving in more data possible