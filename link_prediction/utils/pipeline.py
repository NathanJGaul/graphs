import numpy as np
import torch
from torch_geometric.transforms import RandomLinkSplit

from link_prediction.utils.data import Dataset
from link_prediction.utils.eval import evaluate, print_metrics


def create_splits(
  data: Dataset,
  num_val: float = 0.1,
  num_test: float = 0.1,
  is_undirected: bool = True,
  add_negative_train_samples: bool = True,
  neg_sampling_ratio: float = 1.0,
) -> tuple:
  """
  Split data into train, val, test.

  Args:
      data: Original data.
  Returns:
      Tuple of train_data, val_data, test_data.
  """
  splitter = RandomLinkSplit(
    num_val=num_val,
    num_test=num_test,
    is_undirected=is_undirected,
    add_negative_train_samples=add_negative_train_samples,
    neg_sampling_ratio=neg_sampling_ratio,
  )
  return splitter(data)


def evaluate_predictor(predictor, splits: dict) -> dict:
  """
  Evaluate predictor on all splits.

  Args:
      predictor: Link prediction predictor instance.
      splits: Dict of split names to data objects.
  Returns:
      Dict mapping split name to metrics dict.
  """
  results = {}
  for name, split_data in splits.items():
    scores = predictor.score_edges(split_data.edge_label_index)
    metrics = evaluate(scores, split_data.edge_label, split_data.edge_label_index[0])
    print_metrics(name.capitalize(), metrics)
    results[name] = metrics
  return results


def inspect_top_predictions(
  predictor, train_data, num_candidates: int = 500, top_k: int = 10
) -> None:
  """
  Inspect top predicted missing links.

  Args:
      predictor: AdamicAdarPredictor instance.
      train_data: Training data.
      num_candidates: Number of nodes to sample for candidates.
      top_k: Number of top predictions to show.
  """
  print("\n--- Top Predicted Missing Links ---")

  # Sample candidate nodes
  rng = np.random.default_rng(42)
  sample_nodes = rng.choice(
    train_data.num_nodes, size=min(num_candidates, train_data.num_nodes), replace=False
  )

  # Generate candidate edges not in training graph
  existing_edges = set(
    zip(train_data.edge_index[0].tolist(), train_data.edge_index[1].tolist())
  )
  candidates_src, candidates_dst = [], []
  for i, u in enumerate(sample_nodes):
    for v in sample_nodes[i + 1 :]:
      if (u, v) not in existing_edges and (v, u) not in existing_edges:
        candidates_src.append(u)
        candidates_dst.append(v)

  if not candidates_src:
    print("No candidate edges found.")
    return

  candidate_edges = torch.tensor([candidates_src, candidates_dst], dtype=torch.long)
  candidate_scores = predictor.score_edges(candidate_edges)

  # Get top predictions
  top_scores, top_indices = candidate_scores.topk(min(top_k, len(candidate_scores)))
  for rank, idx in enumerate(top_indices.tolist(), 1):
    u, v = candidates_src[idx], candidates_dst[idx]
    print(f"  {rank:>2d}. ({u:>4d}, {v:>4d})  score={candidate_scores[idx]:.4f}")
