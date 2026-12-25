"""Relation-matched historical negatives for inverse queries."""
from collections import deque

import torch
from torch import nn


class BackwardNegativeQueue(nn.Module):
    def __init__(self, capacity, topk, weight, hidden_size):
        super().__init__()
        if capacity < 1 or topk < 1 or weight <= 0:
            raise ValueError("Queue capacity, retrieval limit and logit scale must be positive")
        self.topk = topk
        self.weight = weight
        self.examples = deque(maxlen=capacity)
        self.register_buffer("vectors", torch.zeros(capacity, hidden_size), persistent=False)
        self.offset = 0

    def forward(self, queries, targets, examples, inv_t, mask_fn):
        if not self.training:
            return None
        inverse = [i for i, ex in enumerate(examples) if ex.relation.startswith("inverse ")]
        if not inverse:
            return None

        extra = None
        if self.examples:
            # The physical ring starts at offset when full. Read a snapshot before
            # updating it: autograd needs the old values for query gradients.
            history = list(self.examples)
            bank = self.vectors[:len(history)].detach().roll(-self.offset, dims=0).to(queries)
            rows = [examples[i] for i in inverse]
            same_relation = torch.tensor([
                [ex.relation == past.relation for past in history] for ex in rows
            ], dtype=torch.bool)
            valid = (same_relation & mask_fn(rows, history)).to(queries.device)
            scores = queries[inverse].mm(bank.t()) * (inv_t * self.weight)
            k = min(self.topk, len(history))
            selected = scores.masked_fill(~valid, -1e4).topk(k, dim=1).values
            extra = queries.new_full((len(examples), k), -1e4)
            extra[inverse] = selected.to(queries.dtype)

        self._enqueue(targets, examples, inverse)
        return extra

    @torch.no_grad()
    def _enqueue(self, targets, examples, inverse):
        capacity = self.vectors.size(0)
        indices = inverse[-capacity:]
        positions = (torch.arange(len(indices), device=self.vectors.device) + self.offset) % capacity
        self.vectors.index_copy_(0, positions, targets[indices].detach().to(self.vectors))
        self.examples.extend(examples[i] for i in indices)
        self.offset = (self.offset + len(indices)) % capacity
