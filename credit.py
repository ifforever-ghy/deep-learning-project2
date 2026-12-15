"""Single-update GRPO with prefix-conditional credit. Requires TRL 0.18.1."""
import torch
from trl import GRPOTrainer


@torch.no_grad()
def correction(ids, mask, advantage, group_size, mass):
    """Return uniform credit and the signed correction. No gradient through rewards.

    Each consecutive group_size rows is one problem. Two sequences stay
    together until the first different token or the end of either sequence.
    The residual conserves each trajectory's total signed advantage.
    """
    mask = mask.float()
    a = advantage.reshape(-1, 1).float()
    length = mask.sum(-1, keepdim=True).clamp_min(1)
    uniform = a * mask / length
    x = ids.reshape(-1, group_size, ids.size(-1))
    live = mask.reshape_as(x).bool()
    same = (x[:, :, None] == x[:, None, :]) & (live[:, :, None] == live[:, None, :])
    same = (same.logical_not().long().cumsum(-1) == 0).float()
    means = (same * a.reshape(-1, 1, group_size, 1)).sum(2) / same.sum(2).clamp_min(1)
    initial = a.reshape(-1, group_size, 1).mean(1, keepdim=True).expand(-1, group_size, 1)
    change = torch.diff(means, dim=-1, prepend=initial).reshape_as(mask) * mask
    local = change + (a - change.sum(-1, keepdim=True)) * mask / length
    shift = mass * (local - uniform)
    assert torch.isfinite(shift).all() and shift.sum(-1).abs().max() < 1e-5
    return uniform, shift


def coefficients(ids, mask, advantage, group_size, mass):
    base, shift = correction(ids, mask, advantage, group_size, mass)
    return base, base + shift


def dynamic_mass(k):
    """k counts exact predictions on this question in the current batch."""
    if k in (0, 8):
        return 0.
    if k == 1:
        return .35
    return .25 if k <= 5 else .10


class PrefixTrainer(GRPOTrainer):
    """Use TRL's reference KL and sampling. Change only the policy gradient."""
    def _get_train_sampler(self, *args, **kwargs):
        # The stream is already in question order, including the seeded shuffle.
        return [i for i in range(len(self.train_dataset)) for _ in range(self.num_generations)]

    def _get_per_token_logps(self, *args, **kwargs):
        p = super()._get_per_token_logps(*args, **kwargs)
        if p.requires_grad and getattr(self, "capture", False):
            self.lp = p
        return p

    def _compute_loss(self, model, inputs):
        if self.mix == 0:
            return super()._compute_loss(model, inputs)
        assert self.num_iterations == 1 and inputs["old_per_token_logps"] is None
        self.capture = True
        try:
            loss = super()._compute_loss(model, inputs)
        finally:
            self.capture = False
        p, self.lp = self.lp, None
        mass = self.mix
        if mass == "dynamic":
            counts = self.counts[-(p.size(0) // self.num_generations):]
            mass = torch.tensor([dynamic_mass(k) for k in counts], device=p.device)
            mass = mass.repeat_interleave(self.num_generations).view(-1, 1)
        _, shift = correction(inputs["completion_ids"], inputs["completion_mask"],
                                   inputs["advantages"], self.num_generations, mass)
        return loss - ((p - p.detach()) * shift).sum(-1).mean()

