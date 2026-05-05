import enum
from abc import ABC, abstractmethod

from torch_geometric.datasets import Planetoid, WikiCS


class BaseDataset(ABC):
  """
  Abstract base class for datasets.
  """

  @abstractmethod
  def load(self):
    """
    Load the dataset and return a data object.
    """
    pass


class DatasetName(enum.Enum):
  """
  Each member value is a tuple of (display_name, description, stats).
  _value_ is set to display_name so existing code using .value is unaffected.

  To add a new dataset, add a member here with its description and stats dict,
  then handle loading in Dataset.load().
  """

  description: str
  stats: dict

  def __new__(cls, display_name: str, description: str, stats: dict | None = None):
    obj = object.__new__(cls)
    obj._value_ = display_name
    obj.description = description
    obj.stats = stats or {}
    return obj

  CORA = (
    "Cora",
    "A citation network of 2,708 scientific papers classified into 7 topics "
    "(case-based reasoning, genetic algorithms, neural networks, probabilistic methods, "
    "reinforcement learning, rule learning, and theory). Edges are citations between papers; "
    "each node is described by a 1,433-dimensional binary bag-of-words feature vector. "
    "A standard sparse benchmark for node classification and link prediction.",
    {"nodes": 2_708, "edges": 5_429, "classes": 7, "node_features": 1_433},
  )
  WIKICS = (
    "WikiCS",
    "A graph of 11,701 Wikipedia articles about computer science topics, classified into "
    "10 categories. Edges are hyperlinks between articles; node features are 300-dimensional "
    "GloVe embeddings computed from article text. Significantly larger and denser than Cora, "
    "making it a useful benchmark for testing scalability.",
    {"nodes": 11_701, "edges": 216_123, "classes": 10, "node_features": 300},
  )


class Dataset:
  """
  Dataset loader and holder.
  Args:
      name: Name of the dataset to load.
  """

  def __init__(self, name: DatasetName):
    self.name = name
    self.data = None

  def load(self):
    if self.name == DatasetName.CORA:
      dataset = Planetoid(root="./data/Cora", name="Cora")
    elif self.name == DatasetName.WIKICS:
      dataset = WikiCS(root="./data/WikiCS", is_undirected=False)
    else:
      raise ValueError(f"Unknown dataset: {self.name}")
    self.data = dataset[0]
    return self
