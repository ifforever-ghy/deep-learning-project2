"""Sanity checks on token weights and the sign of the loss correction."""
import torch
from credit import coefficients, dynamic_mass
from train import score
from model.reward import INVALID

# One branch splits 2:2 at token two. The other group never diverges.
ids = torch.tensor([[1,2,3], [1,2,4], [1,5,0], [1,5,9]] + [[8,8,8]]*4)
mask = ids.ne(0)
a = torch.tensor([1.,1.,-1.,-1.,0.,0.,0.,0.])
base, w = coefficients(ids, mask, a, 4, .18)
torch.testing.assert_close(w.sum(-1), a)
torch.testing.assert_close(w[:4, 1], (.82 * base[:4, 1]) + .18 * a[:4])
assert w[2, 2] == 0 and w[4:].abs().sum() == 0
lp = torch.randn_like(w, requires_grad=True)
loss = -(base * lp).sum(-1).mean()
correction = -((lp - lp.detach()) * (w - base)).sum(-1).mean()
assert correction.item() == 0.
(loss + correction).backward()
torch.testing.assert_close(lp.grad, -w / len(a))
assert [dynamic_mass(i) for i in range(9)] == [0., .35, .25, .25, .25, .25, .10, .10, 0.]
assert score(INVALID, 7, True) == 0 and score(7, 7) == 1 and score(-7, 7, True) == .1
assert score(27, 17) == .1 and abs(score(27, 17, True) - .175) < 1e-7
print("Passed credit conservation, padding, ties, gradient, dynamic weighting and reward checks.")


def test_trl():
    """Drive the real TRL loss on a synthetic logit tensor, without model weights."""
    from collections import defaultdict
    from types import SimpleNamespace
    from credit import PrefixTrainer

    class Logits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.zeros(8, 4, 10))

        def forward(self, **kwargs):
            return SimpleNamespace(logits=self.value)

    model = Logits()
    trainer = object.__new__(PrefixTrainer)
    trainer.beta, trainer.temperature = .02, .9
    trainer.model, trainer.ref_model = model, Logits()
    trainer.num_iterations, trainer.num_generations = 1, 4
    trainer.epsilon_low = trainer.epsilon_high = .2
    trainer.mix, trainer.loss_type = .18, "grpo"
    trainer.accelerator = SimpleNamespace(gather=lambda v: v)
    trainer._metrics = {"train": defaultdict(list)}
    trainer.args = SimpleNamespace(delta=None, report_to=[])
    prompt = torch.ones((8, 1), dtype=torch.long)
    inputs = dict(prompt_ids=prompt, prompt_mask=prompt, completion_ids=ids,
                  completion_mask=mask.long(), advantages=a, old_per_token_logps=None)
    loss = trainer._compute_loss(model, inputs)
    loss.backward()
    expected = -w[:, :, None] * (torch.nn.functional.one_hot(ids, 10) - .1) / (8 * .9)
    torch.testing.assert_close(model.value.grad[:, :-1], expected)
    print("TRL single-batch gradient agrees with the analytical token coefficients.")


test_trl()

