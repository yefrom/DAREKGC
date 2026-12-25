import unittest
from types import SimpleNamespace

import torch

from brnq import BackwardNegativeQueue


def example(relation, target):
    return SimpleNamespace(relation=relation, tail_id=target)


def mask(rows, history):
    return torch.tensor([[h.tail_id not in {r.tail_id, "known"} for h in history]
                         for r in rows])


class QueueTest(unittest.TestCase):
    def test_filter_and_backprop_after_overwrite(self):
        queue = BackwardNegativeQueue(capacity=4, topk=2, weight=1., hidden_size=2)
        old = [example("inverse r", name) for name in ("a", "b", "known")]
        old += [example("inverse s", "c"), example("r", "d")]
        targets = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [1., 0.], [1., 0.]],
                               requires_grad=True)
        self.assertIsNone(queue(targets, targets, old, 1., mask))
        self.assertEqual([ex.tail_id for ex in queue.examples], ["a", "b", "known", "c"])
        rows = [example("r", "x"), example("inverse r", "b"), example("inverse z", "y")]
        q = torch.ones(3, 2, requires_grad=True)
        logits = queue(q, q, rows, 1., mask)
        self.assertEqual(logits[1, 0].item(), 1.)
        self.assertEqual((logits > -1e4).sum().item(), 1)
        logits.sum().backward()
        self.assertEqual(q.grad.tolist(), [[0., 0.], [1., 0.], [0., 0.]])
        self.assertIsNone(targets.grad)
        self.assertEqual([ex.tail_id for ex in queue.examples], ["known", "c", "b", "y"])

    def test_wraparound_topk_and_eval(self):
        queue = BackwardNegativeQueue(capacity=3, topk=1, weight=1., hidden_size=2)
        rows = [example("inverse r", t) for t in "abcd"]
        vec = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        queue(vec[:2], vec[:2], rows[:2], 1., mask)
        queue(vec[2:], vec[2:], rows[2:], 1., mask)
        out = queue(vec[1:2], vec[1:2], rows[1:2], 1., mask)
        self.assertEqual(out.tolist(), [[0.]])
        queue.eval()
        self.assertIsNone(queue(vec, vec, rows, 1., mask))
        self.assertEqual([ex.tail_id for ex in queue.examples], ["c", "d", "b"])
        self.assertFalse(queue.state_dict())
