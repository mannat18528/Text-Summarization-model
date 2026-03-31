def analyze_scores(rouge):

    if rouge["r1_ext"] > rouge["r1_abs"]:
        return "Extractive model performs better on this input."
    else:
        return "Abstractive model performs better on this input."