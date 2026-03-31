from rouge_score import rouge_scorer


def compute_rouge(original, extractive, abstractive):

    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=True
    )

    ext = scorer.score(original, extractive)
    abs = scorer.score(original, abstractive)

    return {
        "r1_ext": ext["rouge1"].fmeasure,
        "r1_abs": abs["rouge1"].fmeasure,
        "r2_ext": ext["rouge2"].fmeasure,
        "r2_abs": abs["rouge2"].fmeasure,
        "rl_ext": ext["rougeL"].fmeasure,
        "rl_abs": abs["rougeL"].fmeasure
    }