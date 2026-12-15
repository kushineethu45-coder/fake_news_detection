
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("news_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None
    news = ""
    error = None

    if request.method == "POST":

        news = request.form.get("news", "").strip()

        if not news:
            error = "Please enter news."

        else:
            try:
                # Predict news
                prediction = int(model.predict([news])[0])

                # Get prediction probabilities
                probabilities = model.predict_proba([news])[0]

                # Get REAL news probability
                real_index = list(model.classes_).index(1)

                confidence = round(
                    float(probabilities[real_index]) * 100, 2
                )

                # Display result
                if prediction == 1:
                    result = "REAL"
                else:
                    result = "FAKE"

            except Exception as e:
                error = str(e)

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        news=news,
        error=error
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
