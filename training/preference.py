"""Compute the score-ratio and length weights used in the final experiments."""

import math


METHODS = ("vanilla_dpo", "score_ratio_weighted", "length_balanced_dpo")


def score_ratio_weights(ratios):
    """Normalize log ratios over the fixed training pool, then cap at three."""
    if not ratios or any(not math.isfinite(ratio) or ratio < 1 for ratio in ratios):
        raise ValueError("Score ratios must be finite and at least one")
    logs = [math.log(ratio) for ratio in ratios]
    mean_log_ratio = math.fsum(logs) / len(logs)
    if mean_log_ratio <= 0:
        raise ValueError("Score weighting needs a positive mean log ratio")
    return [min(3.0, value / mean_log_ratio) for value in logs]


def length_gap_groups(chosen_lengths, rejected_lengths):
    """Group pairs by whether the preferred reply is shorter, similar, or longer."""
    groups = [[], [], []]
    for index, (chosen, rejected) in enumerate(zip(chosen_lengths, rejected_lengths, strict=True)):
        gap = chosen - rejected
        group = 0 if gap <= -20 else 2 if gap >= 20 else 1
        groups[group].append(index)
    if any(not group for group in groups):
        raise ValueError("Length balancing requires at least one pair in each length group")
    return groups


def length_balanced_weights(chosen_lengths, rejected_lengths):
    """Split weight equally between uniform pairs and uniform length groups."""
    groups = length_gap_groups(chosen_lengths, rejected_lengths)
    n = sum(map(len, groups))
    weights = [0.0] * n
    for members in groups:
        weight = 0.5 + 0.5 * n / (len(groups) * len(members))
        for index in members:
            weights[index] = weight
    return weights


def weighted_sigmoid_loss(chosen, rejected, ref_chosen, ref_rejected, weights, beta):
    """Multiply each DPO pair loss by its training weight."""
    from torch.nn import functional as F

    margins = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    pair_losses = -F.logsigmoid(margins)
    return (weights * pair_losses).mean(), pair_losses.mean(), margins
