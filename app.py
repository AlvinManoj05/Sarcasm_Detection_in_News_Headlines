import html
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Headline Sarcasm Detector", page_icon="📰")

@st.cache_resource
def load_artifacts():
    bundle = joblib.load("/content/sarcasm_model.joblib")
    return bundle["model"], bundle["vectorizer"]

model, vectorizer = load_artifacts()

# Use the same cleaning steps as in Task 2.
def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def predict_headline(headline):
    features = vectorizer.transform([clean_text(headline)])
    scores = model.predict_proba(features)[0]
    probabilities = {
        int(label): float(score)
        for label, score in zip(model.classes_, scores)
    }
    prediction = int(model.predict(features)[0])
    return prediction, probabilities, features

def home_page():
    st.title("Headline Sarcasm Detector")
    st.write(
        "Enter a media headline to classify it as sarcastic or "
        "non-sarcastic and see which words influenced the prediction."
    )

def predict_page():
    st.title("Predict")
    headline = st.text_area("Enter a headline")

    if st.button("Predict"):
        if not headline.strip():
            st.warning("Please enter a headline.")
            st.session_state.pop("result", None)
        else:
            prediction, probabilities, _ = predict_headline(headline)
            st.session_state["result"] = {
                "headline": headline,
                "prediction": prediction,
                "probabilities": probabilities,
            }

    result = st.session_state.get("result")
    if result:
        prediction = result["prediction"]
        probabilities = result["probabilities"]
        label = "Sarcastic" if prediction == 1 else "Not sarcastic"

        st.subheader(f"Prediction: {label}")
        st.metric("Confidence estimate", f"{probabilities[prediction]:.1%}")
        left, right = st.columns(2)
        left.metric("Not sarcastic (0)", f"{probabilities[0]:.1%}")
        right.metric("Sarcastic (1)", f"{probabilities[1]:.1%}")

def explain_page():
    st.title("Explain")
    result = st.session_state.get("result")

    if not result:
        st.info("Make a prediction first, then open this page.")
        return

    headline = result["headline"]
    prediction = result["prediction"]
    _, _, features = predict_headline(headline)

    feature_names = vectorizer.get_feature_names_out()
    coefficients = model.coef_.ravel()
    indices = features.indices
    contributions = features.data * coefficients[indices]

    # Positive contributions support class 1; negative support class 0.
    if prediction == 1:
        selected = np.flatnonzero(contributions > 0)
        selected = selected[np.argsort(contributions[selected])[::-1]]
        class_name = "Sarcastic"
    else:
        selected = np.flatnonzero(contributions < 0)
        selected = selected[np.argsort(contributions[selected])]
        class_name = "Not sarcastic"

    st.write(f"Features supporting **{class_name}** for: *{headline}*")
    selected = selected[:10]

    if len(selected) == 0:
        st.info("No words in this headline matched features learned by the model.")
        return

    terms = [feature_names[indices[i]] for i in selected]
    values = [float(contributions[i]) for i in selected]
    chart = pd.DataFrame(
        {"Contribution": values},
        index=terms
    )
    st.bar_chart(chart)
    st.caption("Features can be individual words or two-word phrases.")

def about_page():
    st.title("About")
    st.write("**Dataset:** 26,709 headlines.")
    st.write("**Labels:** 0 = non-sarcastic; 1 = sarcastic.")
    st.write("**Model:** Logistic Regression.")
    st.write(
        "**Text features:** TF-IDF from the fitted Task 2 vectorizer "
        "(unigrams and bigrams)."
    )
    st.caption("Probabilities are model estimates, not guarantees.")

page = st.navigation([
    st.Page(home_page, title="Home"),
    st.Page(predict_page, title="Predict"),
    st.Page(explain_page, title="Explain"),
    st.Page(about_page, title="About"),
])
page.run()
