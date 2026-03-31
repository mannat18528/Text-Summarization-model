import streamlit as st

from models.extractive_model import ExtractiveSummarizer
from models.abstractive_model import AbstractiveSummarizer

st.title("AI Text Summarization System")

st.write("Enter an article and generate summaries using Extractive and Abstractive models.")

text = st.text_area("Enter your article here")

if st.button("Generate Summary"):

    extractive = ExtractiveSummarizer()
    abstractive = AbstractiveSummarizer()

    ext_summary = extractive.summarize(text)
    abs_summary = abstractive.summarize(text)

    st.subheader("Extractive Summary")
    st.write(ext_summary)

    st.subheader("Abstractive Summary")
    st.write(abs_summary)