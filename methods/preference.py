"""Preference weights and length sampling from the project proposal."""

import math


SCORE_WEIGHTED = {"score_ratio_weighted", "score_ratio_weighted_length_balanced"}
LENGTH_BALANCED = {"length_balanced", "score_ratio_weighted_length_balanced"}
METHODS = sorted({"vanilla_dpo"} | SCORE_WEIGHTED | LENGTH_BALANCED)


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
    """Group pairs by the chosen-minus-rejected reply length in tokens."""
    groups = [[], [], []]
    for index, (chosen, rejected) in enumerate(zip(chosen_lengths, rejected_lengths, strict=True)):
        gap = chosen - rejected
        group = 0 if gap <= -20 else 2 if gap >= 20 else 1
        groups[group].append(index)
    if any(not group for group in groups):
        raise ValueError("Length balancing requires at least one pair in each length group")
    return groups


def sample_length_balanced(groups, draws, generator):
    """Independently choose a group, then a pair within it, with replacement."""
    import torch

    assignments = torch.randint(len(groups), (draws,), generator=generator)
    order = torch.empty(draws, dtype=torch.long)
    for group_id, members in enumerate(groups):
        positions = (assignments == group_id).nonzero(as_tuple=True)[0]
        choices = torch.randint(len(members), (len(positions),), generator=generator)
        order[positions] = torch.tensor(members, dtype=torch.long)[choices]
    return order.tolist()


def weighted_sigmoid_loss(chosen, rejected, ref_chosen, ref_rejected, weights, beta):
    """Take the ordinary mean of per-pair DPO losses multiplied by fixed weights."""
    from torch.nn import functional as F

    margins = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    pair_losses = -F.logsigmoid(margins)
    return (weights * pair_losses).mean(), pair_losses.mean(), margins
