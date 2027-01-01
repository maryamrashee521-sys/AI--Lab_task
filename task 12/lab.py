
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("iris_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    if request.method == "POST":
        try:
            flower_id = float(request.form["Id"])
            sepal_length = float(request.form["SepalLengthCm"])
            sepal_width = float(request.form["SepalWidthCm"])
            petal_length = float(request.form["PetalLengthCm"])
            petal_width = float(request.form["PetalWidthCm"])

            input_data = pd.DataFrame([[
                flower_id,
                sepal_length,
                sepal_width,
                petal_length,
                petal_width
            ]], columns=[
                "Id",
                "SepalLengthCm",
                "SepalWidthCm",
                "PetalLengthCm",
                "PetalWidthCm"
            ])

            prediction = model.predict(input_data)[0]

        except ValueError:
            error = "Please enter valid numbers in all fields."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(debug=True)

