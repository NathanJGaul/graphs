"""
Resource Allocation Link Prediction with PyTorch Geometric - Wiki-CS Dataset

The Wiki-CS dataset is a citation network consisting of 11,701 scientific publications classified into one of ten classes. The citation network consists of 216,123 links. Each publication in the dataset is described by a 0/1-valued word vector indicating the absence/presence of the corresponding word from the dictionary. The dictionary consists of 5,000 unique words.

Implements the Resource Allocation heuristic for link prediction:

Resource-Allocation(u, v) = sum_{w in N(u) ∩ N(v)} 1 / degree(w)

Where N(u) is the set of neighbors of node u and degree(w) is the degree of node w.

Compared to Adamic-Adar, the Resource Allocation heuristic gives more weight to shared neighbors with low degree, as they are more likely to be informative for predicting a link between u and v.
"""

from link_prediction.predictors.base_predictor import BaseHeuristicPredictor


class ResourceAllocationPredictor(BaseHeuristicPredictor):
  """
  Computes Resource Allocation scores over a graph stored as a PyG edge_index.

  Builds an adjacency-list representation once, then scores arbitrary (source, target) pairs
  using batch neighbor-set intersection.
  """

  KEY = "ResourceAllocation"
  NAME = "Resource Allocation"
  DESCRIPTION = (
    "Models each common neighbor as a router that distributes one unit of "
    "resource equally among all its neighbors. The score for (u, v) is the total "
    "resource received at v when u sends one unit through every shared neighbor. "
    "This is equivalent to summing 1/deg(w) over common neighbors — more aggressive "
    "than Adamic-Adar in penalising high-degree hubs because it uses the raw reciprocal "
    "degree rather than its logarithm. Proposed by Tao Zhou et al. (2009)."
  )
  FORMULA = "RA(u,v) = Σ_{w ∈ N(u)∩N(v)}  1 / deg(w)"

  def score_pair(self, source: int, target: int) -> float:
    """
    Compute Resource Allocation score for a single pair.

    RA(u, v) = sum_{w in N(u) ∩ N(v)} 1 / degree(w)

    Args:
        source: Source node index.
        target: Target node index.
    Returns:
        Resource Allocation score.
    """
    common_neighbors = self.adj[source].intersection(self.adj[target])
    score = 0.0
    for neighbor in common_neighbors:
      degree = self.degrees[neighbor]
      score += 1.0 / degree
    return score
