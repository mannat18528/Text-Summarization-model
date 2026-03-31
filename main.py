from models.extractive_model import ExtractiveSummarizer
from models.abstractive_model import AbstractiveSummarizer

def main():

    print("\n==============================")
    print("TEXT SUMMARIZATION SYSTEM")
    print("==============================\n")

    print("Paste your article below:")
    print("(Press ENTER twice when finished)\n")

    # Read multi-line input
    lines = []
    while True:
        line = input()
        if line == "":
            break
        lines.append(line)

    article = " ".join(lines)

    if len(article.strip()) == 0:
        print("No article entered.")
        return

    print("\nGenerating summaries...\n")

    # Initialize models
    extractive_model = ExtractiveSummarizer()
    abstractive_model = AbstractiveSummarizer()

    # Extractive summary
    extractive_summary = extractive_model.summarize(article)

    # Abstractive summary
    abstractive_summary = abstractive_model.summarize(article)

    print("\n==============================")
    print("EXTRACTIVE SUMMARY")
    print("==============================\n")
    print(extractive_summary)

    print("\n==============================")
    print("ABSTRACTIVE SUMMARY")
    print("==============================\n")
    print(abstractive_summary)


if __name__ == "__main__":
    main()