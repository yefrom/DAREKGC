from copy import deepcopy
import json

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, List

from transformers import AutoModel, AutoConfig
from dict_hub import get_cotail_graph, get_dynamic_cache
from triplet_mask import construct_mask
from brnq import BackwardNegativeQueue
import torch.nn.functional as F


def build_model(args) -> nn.Module:
    return DRAM(args)


@dataclass
class ModelOutput:
    logits: torch.tensor
    labels: torch.tensor
    inv_t: torch.tensor
    hr_vector: torch.tensor
    tail_vector: torch.tensor


class GNNLayer(nn.Module):
    def __init__(self, hidden_size, num_heads=4, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=False
        )

        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_size, hidden_size),
        )
        self.guide_proj = nn.Linear(hidden_size * 2, hidden_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):

        for layer in [self.attention, self.ffn]:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
        nn.init.xavier_uniform_(self.guide_proj.weight)
        nn.init.constant_(self.guide_proj.bias, 0.0)

    def forward(self,
                query: torch.Tensor,
                neighbors: torch.Tensor,
                guide: torch.Tensor = None) -> torch.Tensor:

        if neighbors.size(0) == 0:
            return query

        if guide is not None:
            attn_query = torch.tanh(self.guide_proj(torch.cat([query, guide], dim=-1)))
        else:
            attn_query = query

        query_3d = query.view(1, 1, -1)
        attn_query_3d = attn_query.view(1, 1, -1)
        neighbors_3d = neighbors.unsqueeze(1)  # [K, 1, D]

        attn_output, _ = self.attention(
            query=attn_query_3d,  # [1, 1, D]
            key=neighbors_3d,  # [K, 1, D]
            value=neighbors_3d,  # [K, 1, D]
            need_weights=False
        )

        query_3d = self.norm1(query_3d + self.dropout(attn_output))  # [1, 1, D]

        ffn_output = self.ffn(query_3d)
        output = self.norm2(query_3d + self.dropout(ffn_output))  # [1, 1, D]

        return output.squeeze(0).squeeze(0)  # [D]


class DRAM(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.config = AutoConfig.from_pretrained(args.pretrained_model)
        self.log_inv_t = torch.nn.Parameter(torch.tensor(1.0 / args.t).log(), requires_grad=args.finetune_t)
        self.add_margin = args.additive_margin
        self.batch_size = args.batch_size
        self.pre_batch = args.pre_batch
        num_pre_batch_vectors = max(1, self.pre_batch) * self.batch_size
        random_vector = torch.randn(num_pre_batch_vectors, self.config.hidden_size)
        self.register_buffer("pre_batch_vectors",
                             nn.functional.normalize(random_vector, dim=1),
                             persistent=False)
        self.offset = 0
        self.pre_batch_exs = [None for _ in range(num_pre_batch_vectors)]

        self.hr_bert = AutoModel.from_pretrained(args.pretrained_model)
        self.tail_bert = deepcopy(self.hr_bert)
        self.hr_gnn = GNNLayer(self.config.hidden_size)
        self.tail_gnn = GNNLayer(self.config.hidden_size)

        self.relation_to_idx = self._build_relation_vocab()
        self.unk_relation_idx = self.relation_to_idx.get('<unk>', 0)
        self.relation_embeddings = nn.Embedding(len(self.relation_to_idx),
                                                self.config.hidden_size)
        self.relation_memory_attention = nn.MultiheadAttention(
            embed_dim=self.config.hidden_size,
            num_heads=args.relation_memory_heads,
            dropout=args.dropout,
            batch_first=True,
        )
        self.relation_memory_ffn = nn.Sequential(
            nn.Linear(self.config.hidden_size, 4 * self.config.hidden_size),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(4 * self.config.hidden_size, self.config.hidden_size),
        )
        self.relation_memory_norm1 = nn.LayerNorm(self.config.hidden_size)
        self.relation_memory_norm2 = nn.LayerNorm(self.config.hidden_size)
        self.relation_memory_dropout = nn.Dropout(args.dropout)
        self.brnq = None
        if getattr(args, 'use_brnq', False) and not args.is_test:
            self.brnq = BackwardNegativeQueue(
                args.brnq_size, args.brnq_topk, args.brnq_weight, self.config.hidden_size)

    def _build_relation_vocab(self) -> Dict[str, int]:
        relations = {'<unk>'}
        with open(self.args.train_path, encoding="utf-8") as f:
            for ex in json.load(f):
                relation = str(ex['relation'])
                relations.add(relation)
                relations.add(self._inverse_relation(relation))
        return {relation: idx for idx, relation in enumerate(sorted(relations))}

    @staticmethod
    def _inverse_relation(relation: str) -> str:
        return relation[len('inverse '):] if relation.startswith('inverse ') else 'inverse {}'.format(relation)

    @staticmethod
    def _current_batch_items(full_items, current_batch_size):
        if not full_items:
            return []
        if torch.cuda.device_count() > 1 and len(full_items) > current_batch_size:
            device_idx = torch.cuda.current_device()
            start_idx = device_idx * current_batch_size
            end_idx = start_idx + current_batch_size
            return full_items[start_idx:end_idx]
        return full_items[:current_batch_size]

    def _relation_memory(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        relation_vectors = self.relation_embeddings.weight.to(device=device, dtype=dtype)

        memory_input = relation_vectors.unsqueeze(0)
        memory_output, _ = self.relation_memory_attention(memory_input,
                                                          memory_input,
                                                          memory_input,
                                                          need_weights=False)
        memory = self.relation_memory_norm1(
            memory_input + self.relation_memory_dropout(memory_output))
        memory_ffn = self.relation_memory_ffn(memory)
        memory = self.relation_memory_norm2(
            memory + self.relation_memory_dropout(memory_ffn))
        return memory.squeeze(0)

    def _relation_ids_batch(self,
                            batch_data: List,
                            current_batch_size: int,
                            device: torch.device) -> torch.Tensor:
        if not batch_data:
            return torch.full((current_batch_size,),
                              self.unk_relation_idx,
                              device=device,
                              dtype=torch.long)

        relation_indices = [
            self.relation_to_idx.get(str(ex.relation), self.unk_relation_idx)
            for ex in batch_data[:current_batch_size]
        ]
        while len(relation_indices) < current_batch_size:
            relation_indices.append(self.unk_relation_idx)
        return torch.LongTensor(relation_indices[:current_batch_size]).to(device)

    def _relation_context_batch(self,
                                batch_data: List,
                                current_batch_size: int,
                                device: torch.device,
                                dtype: torch.dtype) -> torch.Tensor:
        if not batch_data:
            return torch.zeros(current_batch_size, self.config.hidden_size, device=device, dtype=dtype)

        relation_memory = self._relation_memory(device=device, dtype=dtype)
        relation_tensor = self._relation_ids_batch(batch_data, current_batch_size, device)
        return relation_memory.index_select(0, relation_tensor).to(dtype=dtype)

    def _module_mask_batch(self,
                           batch_data: List,
                           current_batch_size: int,
                           device: torch.device,
                           dtype: torch.dtype) -> torch.Tensor:
        values = []
        for ex in batch_data[:current_batch_size]:
            is_backward = str(ex.relation).startswith('inverse ')
            values.append(1.0 if is_backward else 0.0)
        while len(values) < current_batch_size:
            values.append(0.0)
        return torch.tensor(values, device=device, dtype=dtype).view(current_batch_size, 1)

    def _encode(self, encoder, token_ids, mask, token_type_ids):
        outputs = encoder(input_ids=token_ids,
                          attention_mask=mask,
                          token_type_ids=token_type_ids,
                          return_dict=True)

        last_hidden_state = outputs.last_hidden_state
        cls_output = last_hidden_state[:, 0, :]
        cls_output = _pool_output(self.args.pooling, cls_output, mask, last_hidden_state)

        return cls_output

    def compute_logits(self, output_dict: dict, batch_dict: dict) -> dict:
        hr_vector, tail_vector = output_dict['hr_vector'], output_dict['tail_vector']
        batch_size = hr_vector.size(0)
        labels = torch.arange(batch_size).to(hr_vector.device)

        logits = hr_vector.mm(tail_vector.t())
        if self.training:
            logits -= torch.zeros(logits.size()).fill_diagonal_(self.add_margin).to(logits.device)
        logits *= self.log_inv_t.exp()

        triplet_mask = batch_dict.get('triplet_mask', None)
        if triplet_mask is not None:
            logits.masked_fill_(~triplet_mask, -1e4)

        if self.pre_batch > 0 and self.training:
            pre_batch_logits = self._compute_pre_batch_logits(hr_vector, tail_vector, batch_dict)
            logits = torch.cat([logits, pre_batch_logits], dim=-1)

        if self.args.use_self_negative and self.training:
            head_vector = output_dict['head_vector']
            self_neg_logits = torch.sum(hr_vector * head_vector, dim=1) * self.log_inv_t.exp()
            self_negative_mask = batch_dict['self_negative_mask']
            self_neg_logits.masked_fill_(~self_negative_mask, -1e4)
            logits = torch.cat([logits, self_neg_logits.unsqueeze(1)], dim=-1)

        if self.training and self.brnq is not None:
            extra = self.brnq(hr_vector, tail_vector, batch_dict['batch_data'],
                              self.log_inv_t.exp(), construct_mask)
            if extra is not None:
                logits = torch.cat([logits, extra], dim=-1)

        result = {'logits': logits,
                  'labels': labels,
                  'inv_t': self.log_inv_t.detach().exp(),
                  'hr_vector': hr_vector.detach(),
                  'tail_vector': tail_vector.detach()}
        return result

    def _compute_pre_batch_logits(self, hr_vector: torch.tensor,
                                  tail_vector: torch.tensor,
                                  batch_dict: dict) -> torch.tensor:
        assert tail_vector.size(0) == self.batch_size
        batch_exs = batch_dict['batch_data']
        # batch_size x num_neg
        pre_batch_logits = hr_vector.mm(self.pre_batch_vectors.clone().t())
        pre_batch_logits *= self.log_inv_t.exp() * self.args.pre_batch_weight
        if self.pre_batch_exs[-1] is not None:
            pre_triplet_mask = construct_mask(batch_exs, self.pre_batch_exs).to(hr_vector.device)
            pre_batch_logits.masked_fill_(~pre_triplet_mask, -1e4)

        self.pre_batch_vectors[self.offset:(self.offset + self.batch_size)] = tail_vector.data.clone()
        self.pre_batch_exs[self.offset:(self.offset + self.batch_size)] = batch_exs
        self.offset = (self.offset + self.batch_size) % len(self.pre_batch_exs)

        return pre_batch_logits

    @torch.no_grad()
    def predict_ent_embedding(self, tail_token_ids, tail_mask, tail_token_type_ids, **kwargs) -> dict:
        ent_vectors = self._encode(self.tail_bert,
                                   token_ids=tail_token_ids,
                                   mask=tail_mask,
                                   token_type_ids=tail_token_type_ids)
        return {'ent_vectors': ent_vectors.detach()}

    def _aggregate(self, vectors, examples, query_side):
        graph = get_cotail_graph()
        cache = get_dynamic_cache()
        lookup = cache.get_hr_vectors if query_side else cache.get_tail_vectors
        layer = self.hr_gnn if query_side else self.tail_gnn
        result = []
        for vector, ex in zip(vectors, examples):
            node = ex.head_id if query_side else ex.tail_id
            neighbors = graph.get_cotail_neighbors(node)
            features = [v for v in lookup(neighbors) if v is not None]
            if features:
                vector = layer(vector, torch.stack(features).to(vector))
            result.append(vector)
        return F.normalize(torch.stack(result), dim=1)

    def forward(self, hr_token_ids, hr_mask, hr_token_type_ids,
                tail_token_ids, tail_mask, tail_token_type_ids,
                head_token_ids, head_mask, head_token_type_ids,
                use_gnn=True,
                only_ent_embedding=False, **kwargs) -> dict:
        if only_ent_embedding:
            result = self.predict_ent_embedding(tail_token_ids=tail_token_ids,
                                                tail_mask=tail_mask,
                                                tail_token_type_ids=tail_token_type_ids)
            return result

        hr_text_vector = self._encode(self.hr_bert,
                                      token_ids=hr_token_ids,
                                      mask=hr_mask,
                                      token_type_ids=hr_token_type_ids)
        tail_text_vector = self._encode(self.tail_bert,
                                        token_ids=tail_token_ids,
                                        mask=tail_mask,
                                        token_type_ids=tail_token_type_ids)
        head_vector = self._encode(self.tail_bert,
                                   token_ids=head_token_ids,
                                   mask=head_mask,
                                   token_type_ids=head_token_type_ids)

        if not use_gnn:
            return {'hr_vector': hr_text_vector,
                    'tail_vector': tail_text_vector,
                    'head_vector': head_vector}

        current_batch_size = hr_text_vector.size(0)
        batch_data = self._current_batch_items(kwargs.get('batch_data', []), current_batch_size)
        device, dtype = hr_text_vector.device, hr_text_vector.dtype
        module_mask = self._module_mask_batch(batch_data,
                                              current_batch_size,
                                              device,
                                              dtype)

        relation_context = self._relation_context_batch(batch_data,
                                                        current_batch_size,
                                                        device,
                                                        dtype)
        if len(batch_data) != current_batch_size:
            raise ValueError("Missing relation metadata for structural encoding")
        hr_text_vector = F.normalize(
            hr_text_vector + module_mask * self.args.relation_memory_weight * relation_context,
            p=2,
            dim=1)

        return {
            'hr_vector': self._aggregate(hr_text_vector, batch_data, query_side=True),
            'tail_vector': self._aggregate(tail_text_vector, batch_data, query_side=False),
            'head_vector': head_vector,
        }


def _pool_output(pooling: str,
                 cls_output: torch.tensor,
                 mask: torch.tensor,
                 last_hidden_state: torch.tensor) -> torch.tensor:
    if pooling == 'cls':
        output_vector = cls_output
    elif pooling == 'max':
        input_mask_expanded = mask.unsqueeze(-1).expand(last_hidden_state.size()).long()
        last_hidden_state[input_mask_expanded == 0] = -1e4
        output_vector = torch.max(last_hidden_state, 1)[0]
    elif pooling == 'mean':
        input_mask_expanded = mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-4)
        output_vector = sum_embeddings / sum_mask
    else:
        assert False, 'Unknown pooling mode: {}'.format(pooling)

    output_vector = nn.functional.normalize(output_vector, dim=1)
    return output_vector
