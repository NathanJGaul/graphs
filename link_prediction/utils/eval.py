import enum

import torch
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision


class Metric(enum.Enum):
  ROC_AUC = (
    "Area Under the Receiver Operating Characteristic Curve",
    """This measures how well the model ranks positive edges above negative ones across all possible classification thresholds. Imagine sweeping a threshold from the highest score to the lowest. At each threshold, you compute the true positive rate (what fraction of real edges did you catch) and the false positive rate (what fraction of non-edges did you incorrectly flag). Plot TPR vs FPR and the area under that curve is the AUC.
    A score of 0.5 means random guessing — the model can't distinguish real edges from fake ones. A score of 1.0 means perfect separation. The key property is that it's threshold-invariant — it tells you about ranking quality without committing to a specific decision boundary. The downside is that it can be overly optimistic when the class balance is heavily skewed, which is exactly the situation in link prediction (the number of possible non-edges vastly outnumbers actual edges).""",
  )
  AVERAGE_PRECISION = (
    "Average Precision (AP)",
    """This is the area under the Precision-Recall curve, which is a better fit for imbalanced problems. Precision asks "of the pairs I predicted as links, how many actually are?" and recall asks "of all the real links, how many did I find?" AP summarizes this tradeoff across all thresholds, weighting each precision value by the change in recall at that step.
    AP is harsher than AUC because it focuses on the positive class. If your model ranks most positives highly but sprinkles a bunch of false positives among them, AUC might still look good (because the FPR denominator is huge), but AP will punish you for it. For Noteagotchi, AP is arguably the more important metric — you'd rather show the user 5 high-confidence correct links than 20 links where half are noise.""",
  )
  HITS_AT_10 = (
    "Hits@10",
    """Hits@K measures what fraction of true positive edges appear in the top K predictions. For example, Hits@10 asks: if you rank all candidate pairs by score and look at the top 10, how often is the real edge in there? This is the most operationally relevant metric for Noteagotchi because Nibbles isn't classifying every possible pair — it's surfacing a small set of suggested connections. You care about precision at the top of the ranked list, not performance across the full score distribution. Common values are K=1, 3, 10, 20.
Mean Reciprocal Rank (MRR) takes each true positive edge, finds where it ranks in the sorted candidate list, and averages 1/rank across all positives. If a true edge is ranked 1st, it contributes 1.0; ranked 5th, it contributes 0.2; ranked 100th, basically nothing. MRR rewards models that put the correct answer near the very top, which aligns with a UI where Nibbles presents its single best guess prominently and the rest are secondary. It's more granular than Hits@K because it distinguishes between ranking a true edge 2nd vs 10th, whereas Hits@10 treats both as successes.""",
  )
  HITS_AT_50 = (
    "Hits@50",
    """This measures the proportion of relevant items among the top-50 predictions. It's a simple but effective metric for evaluating ranking quality.""",
  )
  MEAN_RECIPROCAL_RANK = (
    "Mean Reciprocal Rank (MRR)",
    """This measures the average reciprocal rank of the first relevant item found. It's a robust metric that penalizes models for finding relevant items later in the ranking.""",
  )
  MEAN_AVERAGE_PRECISION = (
    "Mean Average Precision (MAP)",
    """This measures the average precision across all queries, providing a comprehensive evaluation of ranking quality.""",
  )


def evaluate(
  scores: torch.Tensor, labels: torch.Tensor, source_nodes: torch.Tensor
) -> dict[Metric, float]:
  """
  Evaluate using ROC-AUC, Average Precision, and Mean Average Precision.

  Args:
      scores: Predicted scores.
      labels: Binary labels (1 for positive, 0 for negative).
      source_nodes: Source node IDs for each edge.
  Returns:
      Dict with metrics.
  """

  # Ensure tensors are on the same device
  scores = scores.float()
  labels_float = labels.float()
  labels_int = labels.long()

  auroc = BinaryAUROC()
  average_precision = BinaryAveragePrecision()

  # Global metrics

  return {
    Metric.ROC_AUC: auroc(scores, labels_int).item(),
    Metric.AVERAGE_PRECISION: average_precision(scores, labels_int).item(),
    Metric.HITS_AT_10: hits_at_k(scores, labels_float, k=10),
    Metric.HITS_AT_50: hits_at_k(scores, labels_float, k=50),
    Metric.MEAN_RECIPROCAL_RANK: mean_reciprocal_rank(scores, labels_float, source_nodes),
    Metric.MEAN_AVERAGE_PRECISION: mean_average_precision(scores, labels_int, source_nodes),
  }


def print_metrics(split_name: str, metrics: dict[Metric, float]) -> None:
  """
  Print metrics in a readable format.

  Args:
      split_name: Name of the split.
      metrics: Metrics dict.
  """
  print(f"{split_name} Metrics:")
  for metric, value in metrics.items():
    name, _ = metric.value
    print(f"  {name}: {value:.4f}")


def hits_at_k(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
  """
  Compute Hits@K metric.

  Args:
      scores: Predicted scores.
      labels: Binary labels (1 for positive, 0 for negative).
      k: Number of top predictions to consider. Clamped to len(scores) if
         the candidate set is smaller than k (e.g. on small evaluation splits).
  Returns:
      Hits@K value.
  """
  effective_k = min(k, len(scores))
  if effective_k == 0:
    return 0.0
  _, indices = torch.topk(scores, effective_k)
  hits = labels[indices].sum().item()
  return hits / k  # denominator is always the requested k, not the clamped value


def mean_reciprocal_rank(
  scores: torch.Tensor, labels: torch.Tensor, source_nodes: torch.Tensor
) -> float:
  """
  Compute Mean Reciprocal Rank (MRR) per source node.

  For each source node, candidates are ranked independently and the reciprocal
  rank of the first (highest-ranked) positive is recorded. MRR is the mean
  across all source nodes that have at least one positive candidate.

  Args:
      scores: Predicted scores.
      labels: Binary labels (1 for positive, 0 for negative).
      source_nodes: Source node ID for each scored pair.
  Returns:
      MRR value in [0, 1].
  """
  reciprocal_ranks = []
  for src in torch.unique(source_nodes):
    mask = source_nodes == src
    src_scores = scores[mask]
    src_labels = labels[mask]
    if src_labels.sum() == 0:
      continue
    sorted_labels = src_labels[torch.argsort(src_scores, descending=True)]
    first_hit = (sorted_labels > 0).nonzero(as_tuple=True)[0]
    if len(first_hit) > 0:
      reciprocal_ranks.append(1.0 / (first_hit[0].item() + 1))
  return sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0


def mean_average_precision(
  scores: torch.Tensor, labels: torch.Tensor, source_nodes: torch.Tensor
) -> float:
  """
  Compute Mean Average Precision (MAP) per source node.

  Args:
      scores: Predicted scores.
      labels: Binary labels (1 for positive, 0 for negative).
      source_nodes: Source node IDs for each edge.
  Returns:
      MAP value.
  """
  unique_sources = torch.unique(source_nodes)
  average_precisions = []

  for src in unique_sources:
    mask = source_nodes == src
    if mask.sum() > 0:
      ap = BinaryAveragePrecision()(scores[mask], labels[mask])
      average_precisions.append(ap.item())

  return (
    sum(average_precisions) / len(average_precisions) if average_precisions else 0.0
  )
