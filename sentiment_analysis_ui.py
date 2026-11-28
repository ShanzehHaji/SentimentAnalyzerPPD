import streamlit as st
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk_data_path = "/Users/shanzehhaji/Desktop/Sentiment analysis/vader_lexicon.txt" 
nltk.data.path.append(nltk_data_path)

try:
    sia = SentimentIntensityAnalyzer()
except LookupError:
    try:
        # Manually loading the lexicon
        with open(f"{nltk_data_path}") as lex_file:
            lexicon = lex_file.read()
        sia = SentimentIntensityAnalyzer(lexicon)
    except Exception as e:
        st.error(f"Error loading the VADER lexicon: {e}. Please check the NLTK data path and try again.")


# Analyze Text
with st.expander("Analyze Text"):
    text = st.text_input("Text here: ")
    if text and 'sia' in locals():
        # Using VADER
        scores = sia.polarity_scores(text)
        st.write("Negative: ", scores['neg'] * 100)
        st.write("Neutral: ", scores['neu'] * 100)
        st.write("Positive: ", scores['pos'] * 100)
        st.write("Compound: ", scores['compound'] * 100)

# Function to calculate VADER score
def calculate_vader_score(text):
    return sia.polarity_scores(text)['compound'] * 100

# Analyze Journal Entry
with st.expander("Analyze Journal Entry"):
    upl = st.file_uploader("Upload file")

    if upl and 'sia' in locals(): 
        df = pd.read_excel(upl)
        df["VADER Score"] = df["diary entries"].apply(calculate_vader_score)
        st.write(df.head())

        @st.cache
        def convert_df(df):
            return df.to_csv().encode("utf-8")

        csv = convert_df(df)

        st.download_button(
            label="Download data as CSV", 
            data=csv,
            file_name="journal_analysis.csv", 
            mime="text/csv",
        )

