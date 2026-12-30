
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from flask import Flask, render_template, request
import sqlite3
from datetime import datetime

app = Flask(__name__)
# Create database
def create_database():
    conn = sqlite3.connect("student_history.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            study_hours REAL,
            attendance REAL,
            previous_marks REAL,
            predicted_marks REAL,
            performance TEXT,
            date_time TEXT
        )
    """)

    conn.commit()
    conn.close()

create_database()

# Student dataset
# Load student dataset from CSV file
df = pd.read_csv("dataset/student_data.csv")

# Display first 5 records
print(df.head())

# Input and output
X = df[['Study_Hours', 'Attendance', 'Previous_Marks']]
y = df['Final_Marks']

# Train machine learning model
# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train machine learning model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))


# Home page
# Home page
@app.route("/")
def home():
    return render_template(
        "index.html",
        mae=round(mae, 2),
        r2=round(r2, 2)
    )

@app.route("/predict", methods=["POST"])
def predict():
    study = float(request.form["study_hours"])
    attendance = float(request.form["attendance"])
    previous = float(request.form["previous_marks"])

    new_student = pd.DataFrame(
        [[study, attendance, previous]],
        columns=['Study_Hours', 'Attendance', 'Previous_Marks']
    )

    prediction = model.predict(new_student)
    marks = round(prediction[0], 2)

    if marks >= 90:
        performance = "Excellent"
    elif marks >= 75:
        performance = "Very Good"
    elif marks >= 60:
        performance = "Good"
    elif marks >= 40:
        performance = "Average"
    else:
        performance = "Needs Improvement"

    # Save prediction in database
    conn = sqlite3.connect("student_history.db")
    cursor = conn.cursor()

    cursor.execute(
        """INSERT INTO predictions
        (study_hours, attendance, previous_marks,
         predicted_marks, performance, date_time)
        VALUES (?, ?, ?, ?, ?, ?)""",
        (
            study,
            attendance,
            previous,
            marks,
            performance,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )

    conn.commit()
    conn.close()

    return render_template(
        "result.html",
        marks=marks,
        performance=performance
    )
# Prediction history page
@app.route("/history")
def history():
    conn = sqlite3.connect("student_history.db")
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM predictions ORDER BY id DESC"
    )

    records = cursor.fetchall()
    conn.close()

    return render_template(
        "history.html",
        records=records
    )


# Run Flask application
if __name__ == "__main__":
    app.run(debug=True)
  