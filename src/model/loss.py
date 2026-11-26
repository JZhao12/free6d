import torch
import torch.nn.functional as F
from torch import nn


class Similarity(nn.Module):
    def __init__(self, metric="cosine", chunk_size=64):
        super().__init__()
        if metric != "cosine":
            raise ValueError(f"Unsupported similarity metric: {metric!r}")
        self.metric = metric
        self.chunk_size = chunk_size

    def forward(self, query, reference):
        query = F.normalize(query.float(), dim=-1)
        reference = F.normalize(reference.float(), dim=-1)
        similarity = F.cosine_similarity(query, reference, dim=-1)
        return similarity.clamp(min=0.0, max=1.0)


class PairwiseSimilarity(nn.Module):
    def __init__(self, metric="cosine", chunk_size=64):
        super().__init__()
        if metric != "cosine":
            raise ValueError(f"Unsupported similarity metric: {metric!r}")
        self.metric = metric
        self.chunk_size = chunk_size

    def forward(self, query, reference):
        q = F.normalize(query.float(), dim=-1)
        r = F.normalize(reference.float(), dim=-1)
        return torch.einsum("qd,otd->qot", q, r).clamp(min=0.0, max=1.0)
