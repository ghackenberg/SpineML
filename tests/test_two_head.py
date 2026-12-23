import unittest

import torch
from SpineML.Control.RLPolicy.MonteCarlo.MonteCarloPolicy import MonteCarloPolicy


class TwoHeadTest(unittest.TestCase):
    def test_joint_mass_and_gradients(self):
        group = torch.tensor([[0., 0.], [1., 2.], [2., 1.]], requires_grad=True)
        scores = torch.tensor([[0., 0., 9., 7.]] * 3, requires_grad=True)
        wait = torch.tensor([[False, False, True, False]] * 3)
        mask = torch.tensor([[True, True, True, False], [False, False, True, False],
                             [True, True, False, False]])
        logits = MonteCarloPolicy.joint_logits(group, scores, wait, mask)
        torch.testing.assert_close(logits.exp(), torch.tensor([
            [.25, .25, .5, 0.], [0., 0., 1., 0.], [.5, .5, 0., 0.]]))
        (-logits[0, 0] - logits[1, 2] - logits[2, 1]).backward()
        torch.testing.assert_close(group.grad, torch.tensor([[-.5, .5], [0., 0.], [0., 0.]]))
        torch.testing.assert_close(scores.grad, torch.tensor([
            [-.5, .5, 0., 0.], [0., 0., 0., 0.], [.5, -.5, 0., 0.]]))

    def test_wait_does_not_update_work_scores(self):
        scores = torch.randn(1, 3, requires_grad=True)
        logits = MonteCarloPolicy.joint_logits(torch.zeros(1, 2), scores,
            torch.tensor([[True, False, False]]), torch.ones(1, 3, dtype=torch.bool))
        (-logits[0, 0]).backward()
        torch.testing.assert_close(scores.grad, torch.zeros_like(scores))
