"""EX2 retrieval metrics without importing TorchMetrics' optional text models.

Valid-input semantics match TorchMetrics 1.5.1 retrieval precision and AP:
P@K divides by the requested K (adaptive_k=False); AP@K averages precision
at relevant ranks INSIDE the retained top K, not over all gallery positives.
Rank selection uses torch.topk, including its handling of equal scores.
"""

import torch


def _ranked_relevance(preds, target, top_k):
    if preds.shape != target.shape or preds.ndim == 0 or preds.numel() == 0:
        raise ValueError('Retrieval scores and targets must have equal, nonempty shapes')
    if not preds.is_floating_point():
        raise ValueError('Retrieval scores must be floating point')
    if target.dtype not in (torch.bool, torch.int64, torch.int32):
        raise ValueError('Retrieval targets must be boolean or integer')
    if ((target != 0) & (target != 1)).any():
        raise ValueError('Retrieval targets must be binary')
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0):
        raise ValueError('top_k must be a positive integer or None')
    scores = preds.flatten().float()
    relevance = target.flatten().bool()
    requested = scores.numel() if top_k is None else top_k
    order = torch.topk(scores, k=min(requested, scores.numel()), sorted=True).indices
    return relevance[order].float(), requested


def retrieval_precision(preds, target, top_k=None, adaptive_k=False):
    """Fraction of relevant results, with the original fixed-K denominator."""
    if not isinstance(adaptive_k, bool):
        raise ValueError('adaptive_k must be boolean')
    hits, requested = _ranked_relevance(preds, target, top_k)
    denominator = len(hits) if adaptive_k else requested
    return hits.sum() / denominator


def retrieval_average_precision(preds, target, top_k=None):
    """Mean precision at relevant ranks within the requested cutoff."""
    hits, _ = _ranked_relevance(preds, target, top_k)
    ranks = torch.arange(1, len(hits) + 1, dtype=torch.float32, device=hits.device)
    relevant_ranks = ranks[hits.bool()]
    if relevant_ranks.numel() == 0:
        return hits.sum()
    # Avoid floating CUDA cumsum, which is nondeterministic in some torch versions.
    counts = torch.arange(1, len(relevant_ranks) + 1, dtype=torch.float32, device=hits.device)
    return (counts / relevant_ranks).mean()
