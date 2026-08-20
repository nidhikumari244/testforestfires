import pickle
import traceback
import os
import numpy as np
from flask import Flask, request, render_template

application = Flask(__name__)
app = application

# ---- Load model and scaler ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Models", "ridge.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "Models", "scaler.pkl")

ridge_Model = pickle.load(open(MODEL_PATH, "rb"))
standard_scaler = pickle.load(open(SCALER_PATH, "rb"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    try:
        if request.method == "POST":
            # ---- Get values from HTML form ----
            Temperature = float(request.form.get("Temperature"))
            RH = float(request.form.get("RH"))
            Ws = float(request.form.get("Ws"))
            Rain = float(request.form.get("Rain"))
            FFMC = float(request.form.get("FFMC"))
            DMC = float(request.form.get("DMC"))
            ISI = float(request.form.get("ISI"))
            Classes = float(request.form.get("Classes"))
            Region = float(request.form.get("Region"))

            # ---- Build input array (order MUST match training order) ----
            input_data = np.array([[
                Temperature,
                RH,
                Ws,
                Rain,
                FFMC,
                DMC,
                ISI,
                Classes,
                Region
            ]])

            # ---- Scale + predict ----
            new_data_scaled = standard_scaler.transform(input_data)
            result = ridge_Model.predict(new_data_scaled)

            return render_template("home.html", results=round(float(result[0]), 2))

        # GET request -> just show the empty form
        return render_template("home.html")

    except Exception as e:
        traceback.print_exc()  # prints full traceback to terminal
        return f"<h2>Error occurred:</h2><pre>{e}</pre>", 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True)