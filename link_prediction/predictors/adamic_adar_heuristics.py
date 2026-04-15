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

Shared neighbors with low degree contribute more to the score, as they are more informative for predicting a link between u and v.
"""

import numpy as np

from link_prediction.predictors.base_predictor import BaseHeuristicPredictor


class AdamicAdarPredictor(BaseHeuristicPredictor):
  """
  Computes Adamic-Adar scores over a graph stored as a PyG edge_index.

  Builds an adjacency-list representation once, then scores arbitrary (source, target) pairs
  using batch neighbor-set intersection.
  """

  KEY = "AdamicAdar"
  NAME = "Adamic-Adar"
  DESCRIPTION = (
    "Scores a candidate edge (u, v) by summing the inverse log-degree of every common "
    "neighbor. The intuition is that a shared neighbor with a low degree is a stronger "
    "signal than a high-degree hub: if two papers both cite a niche workshop paper, that "
    "is more informative than both citing a textbook cited by thousands. "
    "Introduced by Lada Adamic and Eytan Adar (2003) in the context of social-network "
    "friend prediction."
  )
  FORMULA = "AA(u,v) = Σ_{w ∈ N(u)∩N(v)}  1 / log(deg(w))"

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
