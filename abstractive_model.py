import torch
import logging
from transformers import pipeline


class AbstractiveSummarizer:

    def __init__(
        self,
        model_name="facebook/bart-large-cnn",
        max_input_length=1024,
        max_summary_length=130,
        min_summary_length=30
    ):

        self.device = 0 if torch.cuda.is_available() else -1

        self.max_input_length = max_input_length
        self.max_summary_length = max_summary_length
        self.min_summary_length = min_summary_length

        logging.basicConfig(level=logging.INFO)

        logging.info(f"Loading model: {model_name}")

        self.summarizer = pipeline(
            "summarization",
            model=model_name,
            device=self.device
        )

    def clean_text(self, text):

        text = text.replace("\n", " ")
        text = text.replace("\t", " ")
        text = " ".join(text.split())

        return text


    def split_text(self, text):

        words = text.split()

        chunks = []
        for i in range(0, len(words), self.max_input_length):
            chunk = " ".join(words[i:i + self.max_input_length])
            chunks.append(chunk)

        return chunks


    def summarize_chunk(self, text_chunk):

        summary = self.summarizer(
            text_chunk,
            max_length=self.max_summary_length,
            min_length=self.min_summary_length,
            do_sample=False
        )

        return summary[0]["summary_text"]


    def summarize(self, text):

        try:

            text = self.clean_text(text)

            chunks = self.split_text(text)

            logging.info(f"Text split into {len(chunks)} chunks")

            summaries = []

            for chunk in chunks:
                summary = self.summarize_chunk(chunk)
                summaries.append(summary)

            final_summary = " ".join(summaries)

            return final_summary

        except Exception as e:

            logging.error("Error during summarization")
            return str(e)