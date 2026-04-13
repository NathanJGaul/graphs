"""
Adamic-Adar Link Prediction with PyTorch Geometric - Cora Dataset

The Cora dataset is a citation network consisting of 2,708 scientific publications
classified into one of seven classes. The citation network consists of 5,429 links.
Each publication in the dataset is described by a 0/1-valued word vector indicating
the absence/presence of the corresponding word from the dictionary. The dictionary
consists of 1,433 unique words.

Implements the Adamic-Adar heuristic for link prediction:

Adamic-Adar(u, v) = sum_{w in N(u) ∩ N(v)} 1 / log(degree(w))

Where N(u) is the set of neighbors of node u and degree(w) is the degree of node w.

Shared neighbors with low degree contribute more to the score, as they are more informative
for predicting a link between u and v.
"""

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import RandomLinkSplit

# ---
# Core: Adamic-Adar scoring
# ---


class AdamicAdarPredictor:
  """
  Computes Adamic-Adar scores over a graph stored as a PyG edge_index.

  Builds an adjacency-list representation once, then scores arbitrary (source, target) pairs
  using batch neighbor-set intersection.
  """

  def __init__(self, edge_index: torch.Tensor, num_nodes: int):
    self.num_nodes = num_nodes
    self.adj = self._build_adj(edge_index, num_nodes)
    self.degrees = {node: len(neighbors) for node, neighbors in self.adj.items()}

  @staticmethod
  def _build_adj(edge_index: torch.Tensor, num_nodes: int) -> dict[int, set[int]]:
    """
    Convert edge_index to adjacency dict: {node: set(neighbors)}.

    Args:
        edge_index: Tensor of shape [2, num_edges].
        num_nodes: Total number of nodes.
    Returns:
        Dictionary mapping each node to its neighbors.
    """
    adj = {i: set() for i in range(num_nodes)}
    sources, targets = edge_index
    for source, target in zip(sources.tolist(), targets.tolist()):
      adj[source].add(target)
      adj[target].add(source)  # Undirected graph
    return adj

  def score_pair(self, source: int, target: int) -> float:
    """
    Compute Adamic-Adar score for a single pair.

    AA(u, v) = sum_{w in N(u) ∩ N(v)} 1 / log(degree(w))

    Args:
        source: Source node index.
        target: Target node index.
    Returns:
        Adamic-Adar score.
    """
    common_neighbors = self.adj[source].intersection(self.adj[target])
    score = 0.0
    for neighbor in common_neighbors:
      degree = self.degrees[neighbor]
      if degree > 1:  # Avoid log(1) = 0
        score += 1.0 / np.log(degree)
    return score

  def score_batch(self, sources: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute scores for batches of node pairs.

    Args:
        sources: Tensor of shape [batch_size].
        targets: Tensor of shape [batch_size].
    Returns:
        Tensor of shape [batch_size] with scores.
    """
    scores = [
      self.score_pair(src, tgt) for src, tgt in zip(sources.tolist(), targets.tolist())
    ]
    return torch.tensor(scores, dtype=torch.float)

  def score_edges(self, edge_label_index: torch.Tensor) -> torch.Tensor:
    """
    Score candidate edges.

    Args:
        edge_label_index: Tensor of shape [2, num_edges].
    Returns:
        Tensor of shape [num_edges] with scores.
    """
    sources, targets = edge_label_index
    return self.score_batch(sources, targets)


# ---
# Evaluation Helpers
# ---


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


# ---
# Pipeline Functions
# ---


def load_dataset() -> tuple:
  """
  Load the Cora dataset.

  Returns:
      Dataset and data objects.
  """
  dataset = Planetoid(root="/tmp/Cora", name="Cora")
  data = dataset[0]
  return dataset, data


def create_splits(data) -> tuple:
  """
  Split data into train, val, test.

  Args:
      data: Original data.
  Returns:
      Tuple of train_data, val_data, test_data.
  """
  splitter = RandomLinkSplit(
    num_val=0.1,
    num_test=0.1,
    is_undirected=True,
    add_negative_train_samples=True,
    neg_sampling_ratio=1.0,
  )
  return splitter(data)


def evaluate_predictor(predictor, splits: dict) -> None:
  """
  Evaluate predictor on all splits.

  Args:
      predictor: AdamicAdarPredictor instance.
      splits: Dict of split names to data objects.
  """
  print("\n--- Adamic-Adar Link Prediction on Cora ---")
  for name, split_data in splits.items():
    scores = predictor.score_edges(split_data.edge_label_index)
    metrics = evaluate(scores, split_data.edge_label)
    print_metrics(name.capitalize(), metrics)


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


def main() -> None:
  """
  Main pipeline: Load data, split, train predictor, evaluate, inspect predictions.
  """
  # Load dataset
  dataset, data = load_dataset()
  print("Dataset: Cora")
  print(f"  Nodes: {data.num_nodes}, Edges: {data.edge_index.size(1)}")
  print(f"  Features: {data.num_node_features}, Classes: {dataset.num_classes}")
  print(f"  Undirected: {data.is_undirected()}, Self-loops: {data.has_self_loops()}")

  # Create splits
  train_data, val_data, test_data = create_splits(data)
  splits = {"train": train_data, "validation": val_data, "test": test_data}
  print(
    f"Splits: Train {train_data.edge_label_index.size(1)}, Val {val_data.edge_label_index.size(1)}, Test {test_data.edge_label_index.size(1)}"
  )

  # Build predictor
  predictor = AdamicAdarPredictor(train_data.edge_index, train_data.num_nodes)

  # Evaluate
  evaluate_predictor(predictor, splits)

  # Inspect top predictions
  inspect_top_predictions(predictor, train_data)


if __name__ == "__main__":
  main()
