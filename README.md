# student-score-prediction-project
Developed a student score prediction model using Linear Regression, analyzing over 1,000,000 rows of data based on weekly study hours, attendance, and participation. Visualized feature trends and evaluated performance using R², MAE, and MSE, achieving an R² score of 0.66 with study hours as the strongest predictor.
📋 Project Description:

This project aims to predict students’ final exam scores based on multiple academic performance factors using a Linear Regression model. The dataset includes features such as:
Weekly Study Hours
Attendance Percentage
Class Participation Level

The model was initially trained using weekly study hours as the primary independent variable and final exam scores as the target variable. A clear upward trend was observed between study hours and final scores, indicating a strong positive correlation.

To explore deeper insights, additional features like attendance and participation were introduced. However, after visualizing the relationships between each feature and final scores through scatter plots, it was observed that only study hours exhibited a clear linear trend, while attendance and participation showed random distributions, implying weaker or no correlation.

The final Linear Regression model was trained using all three features, and performance was evaluated using standard regression metrics such as:
R² Score (Coefficient of Determination)
Mean Absolute Error (MAE)
Mean Squared Error (MSE)
Despite including multiple features, the model’s R² score remained at 0.66, indicating that study hours alone were the most significant predictor of student performance.

📊 Key Steps in the Project:
Data preprocessing and feature selection.
Exploratory data analysis (EDA) — plotting relationships between features and final scores.
Model training using Linear Regression.
Evaluation of model accuracy and regression metrics.
Interpretation of feature importance and performance insights.

✅ Conclusion:
The project successfully demonstrated that the number of weekly study hours has a direct and strong impact on final exam performance. Other factors such as attendance and participation contributed little to the prediction accuracy, reinforcing that focused study time is the primary determinant of better academic outcomes.
