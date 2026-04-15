"""
Base class for heuristic-based link prediction predictors.

Provides common functionality for building adjacency lists and batch scoring.
Subclasses should implement the score_pair method for specific heuristics.
"""

from abc import ABC, abstractmethod
from typing import Dict, Set

import torch


class BaseHeuristicPredictor(ABC):
  """
  Base class for heuristic link prediction predictors.

  Builds an adjacency-list representation once, then scores arbitrary (source, target) pairs
  using batch neighbor-set intersection.

  Subclasses must define the following class attributes so the experiment runner
  can export them to the dashboard automatically:
    KEY         - short identifier used as the key in results.json (e.g. "AdamicAdar")
    NAME        - human-readable display name (e.g. "Adamic-Adar")
    DESCRIPTION - prose explanation of the heuristic
    FORMULA     - mathematical formula as a Unicode string
  """

  KEY: str = ""
  NAME: str = ""
  DESCRIPTION: str = ""
  FORMULA: str = ""

  def __init__(self, edge_index: torch.Tensor, num_nodes: int):
    self.num_nodes = num_nodes
    self.adj = self._build_adj(edge_index, num_nodes)
    self.degrees = {node: len(neighbors) for node, neighbors in self.adj.items()}

  @staticmethod
  def _build_adj(edge_index: torch.Tensor, num_nodes: int) -> Dict[int, Set[int]]:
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

  @abstractmethod
  def score_pair(self, source: int, target: int) -> float:
    """
    Compute heuristic score for a single pair.

    Args:
        source: Source node index.
        target: Target node index.
    Returns:
        Heuristic score.
    """
    pass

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
