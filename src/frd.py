import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# ── 1. Load Data ─────────────────────────────────────────────
df = pd.read_csv("fake reviews dataset.csv")
df.rename(columns={"text_": "text"}, inplace=True)

print("Dataset shape:", df.shape)
print(df["label"].value_counts())

# ── 2. Prepare Features & Labels ─────────────────────────────
# Convert label: OR → 0 (Genuine),  CG → 1 (Fake)
df["label_enc"] = (df["label"] == "CG").astype(int)

X = df["text"].fillna("")
y = df["label_enc"]

# ── 3. Train/Test Split ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 4. TF-IDF Vectorization ───────────────────────────────────
tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec  = tfidf.transform(X_test)

# ── 5. Train Model ────────────────────────────────────────────
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ── 6. Evaluate ───────────────────────────────────────────────
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Genuine", "Fake"]))

# ── 7. Confusion Matrix Plot ──────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Genuine", "Fake"],
            yticklabels=["Genuine", "Fake"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
# plt.show()  # Uncomment to display the plot
print("Confusion matrix saved as confusion_matrix.png")

# ── 8. Show Examples from the Dataset ─────────────────────────
print("\n--- Examples of Genuine Reviews (OR) ---")
genuine_reviews = df[df["label"] == "OR"].head(3)
for idx, row in genuine_reviews.iterrows():
    print(f"- {row['text'][:200]}...")

print("\n--- Examples of Fake Reviews (CG) ---")
fake_reviews = df[df["label"] == "CG"].head(3)
for idx, row in fake_reviews.iterrows():
    print(f"- {row['text'][:200]}...")

# ── 9. Predict a New Review ───────────────────────────────────
def predict_review(review_text):
    vec = tfidf.transform([review_text])
    pred = model.predict(vec)[0]
    label = "FAKE" if pred == 1 else "GENUINE"
    print(f"\nReview : {review_text}")
    print(f"Prediction : {label}")

predict_review("This product is absolutely amazing!! Best purchase ever!!")
predict_review("The product stopped working after 2 days. Very disappointing.")