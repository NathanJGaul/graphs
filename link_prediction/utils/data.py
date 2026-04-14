import enum

from torch_geometric.datasets import Planetoid, WikiCS


class DatasetName(enum.Enum):
  CORA = "Cora"
  WIKICS = "WikiCS"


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
      dataset = WikiCS(root="./data/WikiCS")
    else:
      raise ValueError(f"Unknown dataset: {self.name}")
    self.data = dataset[0]
