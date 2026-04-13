"""
Adamic-Adar Link Prediction with PyTorch Geometric - Cora Dataset

Implements the Adamic-Adar heristic for link prediction:

Adamic-Adar(u, v) = sum_{w in N(u) ∩ N(v)} 1 / log(degree(w))

* Where N(u) is the set of neighbors of node u and degree(w) is the degree of node w.

Shared neighbors with low degree contribute more to the score, as they are more informative for predicting a link between u and v.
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

  Builds an adjacency-list representation once, then scores arbitrary (source, target) pairs in batch neighbor-set intersection.
  """

  def __init__(self, edge_index: torch.Tensor, num_nodes: int):
    self.num_nodes = num_nodes
    self.adj = self._build_adj(edge_index, num_nodes)
    self.deg = {node: len(neighbors) for node, neighbors in self.adj.items()}

  # --- Internal Helpers ---

  @staticmethod
  def _build_adj(edge_index: torch.Tensor, num_nodes: int) -> dict[int, set[int]]:
    """
    Convert edge_index to {node: set(neighbors)} adjacency dict.

    Args:
      edge_index: Tensor of shape [2, num_edges] representing the graph's edges.
      num_nodes: Total number of nodes in the graph.
    Returns:
      A dictionary mapping each node to a set of its neighbors.
    """
    adj: dict[int, set[int]] = {i: set() for i in range(num_nodes)}
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    for u, v in zip(src, dst):
      adj[u].add(v)
      adj[v].add(u)  # Undirected graph
    return adj

  # --- Scoring ---

  def score_pair(self, u: int, v: int) -> float:
    """
    AA(u, v) = sum_{w in N(u) ∩ N(v)} 1 / log(degree(w))

    Arguments:
      u: Source node index.
      v: Target node index.
    Returns:
      Adamic-Adar score for the pair (u, v).
    """
    common = self.adj[u].intersection(self.adj[v])
    score = 0.0
    for w in common:
      deg_w = self.deg[w]
      if deg_w > 1:  # Avoid division by zero or log(1) = 0
        score += 1.0 / np.log(deg_w)
    return score

  def score_batch(self, sources: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute Adamic-Adar scores for batches of source and target nodes.

    Arguments:
      sources: Tensor of shape [batch_size] containing source node indices.
      targets: Tensor of shape [batch_size] containing target node indices.
    Returns:
      Tensor of shape [batch_size] containing Adamic-Adar scores for each pair.
    """
    scores = []
    for u, v in zip(sources.tolist(), targets.tolist()):
      scores.append(self.score_pair(u, v))
    return torch.tensor(scores, dtype=torch.float)

  def score_edges(self, edge_label_index: torch.Tensor) -> torch.Tensor:
    """
    Score a batch of candidate edges.

    Arguments:
      edge_label_index: Tensor of shape [2, num_edges] containing source and target node indices for candidate edges.
    Returns:
      Tensor of shape [num_edges] containing Adamic-Adar scores for each candidate edge.
    """
    sources, targets = edge_label_index
    return self.score_batch(sources, targets)


# ---
# Evaluation Helpers
# ---


def evaluate(scores: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
  """
  Evaluate link prediction performance using ROC-AUC and Average Precision.

  Arguments:
    scores: Tensor of shape [num_edges] containing predicted scores for candidate edges.
    labels: Tensor of shape [num_edges] containing binary labels (1 for positive edges, 0 for negative edges).
  Returns:
    A dictionary containing 'roc_auc' and 'average_precision' metrics.
  """
  y_true = labels.cpu().numpy()
  y_scores = scores.cpu().numpy()
  return {
    "roc_auc": float(roc_auc_score(y_true, y_scores)),
    "average_precision": float(average_precision_score(y_true, y_scores)),
  }


def print_metrics(split_name: str, metrics: dict[str, float]) -> None:
  """
  Print evaluation metrics in a readable format.

  Arguments:
    split_name: Name of the data split (e.g., 'Validation', 'Test').
    metrics: Dictionary containing evaluation metrics to print.
  """
  print(f"{split_name} Metrics:")
  for metric_name, value in metrics.items():
    print(f"  {metric_name}: {value:.4f}")


# ---
# Main Pipeline
# ---


def main():
  # 1. Load Cora dataset
  dataset = Planetoid(root="/tmp/Cora", name="Cora")
  data = dataset[0]

  print(
    "The Cora dataset consists of a single graph of scientific publications, where nodes represent papers and edges represent citations. Each node has a feature vector derived from the paper's content, and a class label indicating the paper's topic. The Cora dataset is commonly used for node classification tasks, but here we will use it for link prediction by hiding some edges and evaluating our Adamic-Adar predictor's ability to recover them."
  )
  print(
    f"nodes: {data.num_nodes}, edges: {data.edge_index.size(1)}, features: {data.num_node_features}, classes: {dataset.num_classes}"
  )
  print(
    f"Is undirected: {data.is_undirected()}, Has self loops: {data.has_self_loops()}"
  )

  # 2. Train / Val / test split
  splitter = RandomLinkSplit(
    # We will use 10% of the edges for validation and 10% for testing, leaving 80% for training. This allows us to evaluate our predictor's performance on unseen edges while still having enough data to learn from.
    num_val=0.1,
    num_test=0.1,
    is_undirected=True,  # Cora is an undirected graph, so we set this to True to ensure the splits are consistent with the graph's structure.
    add_negative_train_samples=True,  # Whether to add negative samples to the training set (default: False). If False, the training set will only contain positive edges. If True, an equal number of negative samples will be added to the training set.
    neg_sampling_ratio=1.0,  # Equal number of negative samples to positive samples
  )
  train_data, val_data, test_data = splitter(data)

  print(
    f"Training edges: {train_data.edge_label_index.size(1)}, Validation edges: {val_data.edge_label_index.size(1)}, Test edges: {test_data.edge_label_index.size(1)}"
  )

  # 3. Build predictor on training graph
  predictor = AdamicAdarPredictor(
    train_data.edge_index,
    num_nodes=train_data.num_nodes,
  )

  # 4. Score validation edges and evaluate
  print("\n--- Adamic-Adar link prediction on Cora ---")

  for name, split in [("train", train_data), ("val", val_data), ("test", test_data)]:
    scores = predictor.score_edges(split.edge_label_index)
    metrics = evaluate(scores, split.edge_label)
    print_metrics(name, metrics)

    # 5. Optional: inspect top predicted links ----------------------------
    #    Score all node pairs that are NOT already connected in training.
    print("\n--- Top 10 predicted missing links ---")

    # Sample a manageable candidate set (all pairs is O(n²) on 2.7k nodes).
    rng = np.random.default_rng(42)
    candidates_src, candidates_dst = [], []
    existing = set(
      zip(train_data.edge_index[0].tolist(), train_data.edge_index[1].tolist())
    )

    sample_nodes = rng.choice(
      train_data.num_nodes, size=min(500, train_data.num_nodes), replace=False
    )
    for i, u in enumerate(sample_nodes):
      for v in sample_nodes[i + 1 :]:
        if (u, v) not in existing and (v, u) not in existing:
          candidates_src.append(u)
          candidates_dst.append(v)

    candidate_edges = torch.tensor([candidates_src, candidates_dst], dtype=torch.long)
    candidate_scores = predictor.score_edges(candidate_edges)

    topk = candidate_scores.topk(min(10, len(candidate_scores)))
    for rank, idx in enumerate(topk.indices.tolist(), 1):
      u, v = candidates_src[idx], candidates_dst[idx]
      print(f"  {rank:>2d}. ({u:>4d}, {v:>4d})  score={candidate_scores[idx]:.4f}")


if __name__ == "__main__":
  main()
