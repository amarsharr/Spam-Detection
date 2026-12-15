import streamlit as st
import joblib

from preprocess import preprocess_text

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page settings
st.set_page_config(
    page_title="Spam Detection System",
    page_icon="📩",
    layout="centered"
)

# Website heading
st.title("📩 Spam Detection System")

st.write(
    "Enter a message below to check whether "
    "it is Spam or Not Spam."
)

# Message input
message = st.text_area(
    "Enter Your Message:",
    placeholder="Type your message here..."
)

# Check button
if st.button("Check Message"):

    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        # Preprocess message
        processed_message = preprocess_text(message)

        if processed_message.strip() == "":
            st.warning("Please enter a meaningful text message.")

        else:
            # Convert text into numerical features
            message_vector = vectorizer.transform(
                [processed_message]
            )

            # Predict message category
            prediction = model.predict(message_vector)

            # Display result
            if prediction[0] == "spam":
                st.error("🚨 This message is SPAM!")

            else:
                st.success("✅ This message is NOT SPAM!")

# Footer
st.divider()
st.caption("NLP Project | Naive Bayes Classification")