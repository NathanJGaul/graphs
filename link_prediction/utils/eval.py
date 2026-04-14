import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
  """
  Evaluate using ROC-AUC and Average Precision.

  Args:
      scores: Predicted scores.
      labels: Binary labels (1 for positive, 0 for negative).
  Returns:
      Dict with 'roc_auc' and 'average_precision'.
  """
  y_true = labels.cpu().numpy()
  y_scores = scores.cpu().numpy()
  return {
    "roc_auc": roc_auc_score(y_true, y_scores),
    "average_precision": average_precision_score(y_true, y_scores),
  }  # type: ignore


def print_metrics(split_name: str, metrics: dict[str, float]) -> None:
  """
  Print metrics in a readable format.

  Args:
      split_name: Name of the split.
      metrics: Metrics dict.
  """
  print(f"{split_name} Metrics:")
  for name, value in metrics.items():
    print(f"  {name}: {value:.4f}")
