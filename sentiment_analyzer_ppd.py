from textblob import TextBlob
import streamlit as st
import pandas as pd
import nltk
nltk.download('stopwords')

st.header("BeBella Mood Tracker 🤍")

# Analyze Text
with st.expander("Analyze Text"):
    text = st.text_input("Text here: ")
    if text:
        blob = TextBlob(text)
        # Amplifying the polarity score
        polarity_score = round((blob.sentiment.polarity ** 2) * 100, 2)
        st.write("Polarity: ", polarity_score)
        st.write("Subjectivity: ", round(blob.sentiment.subjectivity, 2))

# Analyze Journal Entry
with st.expander("Analyze Journal Entry"):
    upl = st.file_uploader("Upload file")

    def score(x):
        blob1 = TextBlob(x)
        # Amplifying the polarity score
        return round((blob1.sentiment.polarity ** 2) * 100, 2)

    def analyze(x):
        if x >= 50:
            return "feeling great"
        elif x <= 10:
            return "not feeling the best"
        else:
            return "feeling neutral"
    
    if upl: 
        df = pd.read_excel(upl)
        df["score"] = df["diary entries"].apply(score)
        df["analysis"] = df["score"].apply(analyze)
        st.write(df.head())

        @st.cache
        def convert_df(df):
            return df.to_csv().encode("utf-8")

        csv = convert_df(df)

        st.download_button(
            label="Download data as CSV", 
            data=csv,
            file_name="bebella.csv", 
            mime="text/csv",
        )

