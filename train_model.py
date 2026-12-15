from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_spam.csv")

# Remove empty messages
data = data.dropna(subset=["processed_message", "label"])

# Remove empty text
data = data[data["processed_message"].str.strip() != ""]

# Separate messages and labels
X = data["processed_message"]
y = data["label"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert text into numerical features
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Create Naive Bayes model
model = MultinomialNB()

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Training Completed!")
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=["ham", "spam"],
    target_names=["Not Spam", "Spam"],
    zero_division=0
))

# Generate Confusion Matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["ham", "spam"]
)

print("\nConfusion Matrix:")
print(cm)

# Save trained model and vectorizer
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nModel and Vectorizer Saved Successfully!")
