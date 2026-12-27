"""CPU-only checks of the opt-in objective. No model or recordings required."""

import importlib.util
import unittest

if importlib.util.find_spec("torch"):
    import torch
    from training.focus import anchor_body_loss
else:
    torch = None


@unittest.skipIf(torch is None, "Install PyTorch to check the focused loss and gradients")
class TestFocus(unittest.TestCase):
    def test_weighted_value_and_gradient(self):
        # Row two is a one-token cut. Its EOS receives ordinary supervision.
        labels = torch.tensor([[-100, 1, 2, 0, 3, -100],
                               [-100, -100, 2, 3, -100, -100],
                               [-100, 1, 0, 3, -100, -100]])
        logits = torch.tensor([[0.4, -0.3, 0.0, 1.2]] * 9, requires_grad=True)
        teacher = torch.tensor([[0.1, 0.2, 0.4, 0.3]] * 9, requires_grad=True)
        loss = anchor_body_loss(logits.log_softmax(-1), labels, teacher, 0.92,
                                [True, True, False], eos=3)

        # Independent dense target mixture and analytic gradient of cross entropy.
        targets = torch.eye(4)[[1, 2, 0, 3, 2, 3, 1, 0, 3]]
        mix = torch.tensor([.10, .10, .92, .92, .10, .92, .92, .92, .92])[:, None]
        weights = torch.tensor([5, 5, 1, 1, 5, 1, 1, 1, 1])[:, None] / 21
        expected = targets * (1 - mix) + teacher.detach() * mix
        probs = logits.detach().softmax(-1)
        torch.testing.assert_close(loss.detach(), -(weights * expected * probs.log()).sum())
        loss.backward()
        torch.testing.assert_close(logits.grad, weights * (probs - expected))
        self.assertIsNone(teacher.grad)

    def test_complete_recordings(self):
        labels = torch.tensor([[-100, 0, 3]])
        teacher = torch.tensor([[.1, .1, .7, .1], [.2, .3, .4, .1]])
        logp = torch.tensor([[.2, .1, .2, .5], [.1, .1, .1, .7]]).log()
        actual = anchor_body_loss(logp, labels, teacher, .30, [False], eos=3)
        expected = -.70 * (logp[0, 0] + logp[1, 3]) / 2 - .30 * (teacher * logp).sum() / 2
        torch.testing.assert_close(actual, expected)

    def test_misaligned_flags_are_rejected(self):
        p = torch.full((2, 4), .25)
        for flags in ([], [True, True], ["false"]):
            with self.assertRaisesRegex(ValueError, "boolean"):
                anchor_body_loss(p.log(), torch.tensor([[1, 3]]), p, .92, flags, eos=3)
