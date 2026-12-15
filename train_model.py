import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
# Read dataset
data = pd.read_csv("news.csv")
# Clean column names
data.columns = data.columns.str.strip().str.lower()
# Check columns
if "news" not in data.columns or "label" not in data.columns:
    raise ValueError("CSV must contain news and label columns")
# Clean data
data["news"] = data["news"].fillna("").astype(str).str.strip()
data["label"] = data["label"].fillna("").astype(str).str.strip().str.upper()
# Convert labels
data["label"] = data["label"].map({
    "REAL": 1,
    "FAKE": 0
})
data = data.dropna()
data = data[data["news"] != ""]
if data["label"].nunique() != 2:
    raise ValueError("Dataset must contain REAL and FAKE news")
# Training data
X = data["news"]
y = data["label"].astype(int)
# Create model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])
# Train model
model.fit(X, y)
# Save model
joblib.dump(model, "news_model.pkl")
print("MODEL TRAINED SUCCESSFULLY!")
print("Total news:", len(data))
print("Real news:", sum(y == 1))
print("Fake news:", sum(y == 0))
print("Model saved successfully!")