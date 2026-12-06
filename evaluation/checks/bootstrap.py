"""Poster bootstrap intervals over posts, stratified by subreddit."""


def interval(values, subreddits):
    import numpy as np

    scores = np.asarray(values, dtype=float)
    groups = np.asarray(subreddits)
    if scores.ndim != 1 or scores.shape != groups.shape or not scores.size:
        raise ValueError("Expected one score and subreddit for each post")
    rng = np.random.default_rng(42)
    totals = np.zeros(10_000)
    for subreddit in np.unique(groups):
        within = scores[groups == subreddit]
        totals += rng.choice(within, (len(totals), len(within)), replace=True).sum(axis=1)
    return np.quantile(totals / len(scores), [.025, .975]).tolist()
