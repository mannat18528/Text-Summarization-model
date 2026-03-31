import numpy as np
import networkx as nx
import logging
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize


class ExtractiveSummarizer:

    def __init__(
        self,
        num_sentences=3,
        max_features=5000,
        stop_words="english"
    ):

        self.num_sentences = num_sentences

        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words=stop_words
        )

        logging.basicConfig(level=logging.INFO)

    def clean_text(self, text):

        text = re.sub(r'\s+', ' ', text)
        text = text.replace("\n", " ")

        return text.strip()


    def get_sentences(self, text):

        sentences = sent_tokenize(text)

        sentences = [s.strip() for s in sentences if len(s) > 20]

        return sentences


    def build_similarity_matrix(self, sentences):

        tfidf_matrix = self.vectorizer.fit_transform(sentences)

        similarity_matrix = cosine_similarity(tfidf_matrix)

        np.fill_diagonal(similarity_matrix, 0)

        return similarity_matrix


    def rank_sentences(self, similarity_matrix):

        graph = nx.from_numpy_array(similarity_matrix)

        scores = nx.pagerank(graph)

        return scores


    def summarize(self, text):

        try:

            text = self.clean_text(text)

            sentences = self.get_sentences(text)

            if len(sentences) <= self.num_sentences:
                return text

            similarity_matrix = self.build_similarity_matrix(sentences)

            scores = self.rank_sentences(similarity_matrix)

            ranked_sentences = sorted(
                ((scores[i], i, s) for i, s in enumerate(sentences)),
                reverse=True
            )

            top_sentences = sorted(
                ranked_sentences[:self.num_sentences],
                key=lambda x: x[1]
            )

            summary = " ".join([s[2] for s in top_sentences])

            return summary

        except Exception as e:

            logging.error("Summarization error")

            return str(e)