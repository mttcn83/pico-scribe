"""Optional token weighting for manually verified interior word cuts."""

import torch
import torch.nn.functional as F

from .layout import require


def anchor_body_loss(logp, labels, teacher, teacher_weight, verified, eos):
    """Student log probabilities and clean posteriors already exclude masked positions."""
    require(0 < teacher_weight < 1, "Expected a teacher weight strictly between zero and one")
    require(labels.ndim == 2 and len(verified) == labels.shape[0]
            and all(type(flag) is bool for flag in verified),
            "Expected one boolean cut flag per example")
    require(logp.ndim == 2 and logp.shape == teacher.shape and len(logp) > 0,
            "Expected matching nonempty student and teacher token distributions")

    valid = labels != -100
    position = valid.cumsum(dim=1)
    marked = torch.as_tensor(verified, device=labels.device)[:, None]
    focus = (marked & (position <= 2) & (labels != eos))[valid].float()
    target_loss = F.nll_loss(logp, labels[valid], reduction="none")
    teacher_loss = -(teacher.detach() * logp).sum(dim=-1)

    # The first two supervised tokens of cuts use 90% labels at fivefold weight.
    alpha = (1 - teacher_weight) + (teacher_weight - 0.10) * focus
    weight = 1 + 4 * focus
    mixed = teacher_loss + alpha * (target_loss - teacher_loss)
    return (weight * mixed).sum() / weight.sum()
