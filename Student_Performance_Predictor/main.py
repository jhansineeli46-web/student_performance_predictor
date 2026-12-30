import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Student dataset
data = {
    'Study_Hours': [2, 3, 4, 5, 6, 7, 8, 9, 1, 10],
    'Attendance': [50, 55, 60, 65, 70, 75, 80, 90, 40, 95],
    'Previous_Marks': [40, 45, 50, 55, 60, 65, 70, 80, 35, 90],
    'Final_Marks': [42, 48, 55, 60, 65, 70, 78, 88, 30, 95]
}

df = pd.DataFrame(data)

# Input and output
X = df[['Study_Hours', 'Attendance', 'Previous_Marks']]
y = df['Final_Marks']

# Train model
model = LinearRegression()
model.fit(X, y)

# Get student details
print("STUDENT PERFORMANCE PREDICTION")

study = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous = float(input("Enter previous marks: "))

# Predict marks
new_student = pd.DataFrame(
    [[study, attendance, previous]],
    columns=['Study_Hours', 'Attendance', 'Previous_Marks']
)

prediction = model.predict(new_student)

print("Predicted Final Marks:", round(prediction[0], 2))