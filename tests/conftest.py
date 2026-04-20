"""
Shared fixtures for the link prediction test suite.

Graph topology reference
────────────────────────
triangle (4 nodes):
    0 ─ 1
    │ ╲ │
    2 ─ ╌   (node 3 is isolated)
    N(0)={1,2}  N(1)={0,2}  N(2)={0,1}  N(3)={}

star (5 nodes):
    1, 2, 3, 4 all connect to hub 0
    N(0)={1,2,3,4}  N(1)=N(2)=N(3)=N(4)={0}

path (4 nodes):  0 ─ 1 ─ 2 ─ 3

ring (20 nodes, PyG Data):
    used for split testing where we need enough edges
"""

import pytest
import torch
from torch_geometric.data import Data


# ── Small graph fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def triangle_graph():
  """Triangle 0-1-2 plus isolated node 3. Returns (edge_index, num_nodes)."""
  edge_index = torch.tensor(
    [[0, 1, 1, 2, 2, 0],
     [1, 0, 2, 1, 0, 2]], dtype=torch.long
  )
  return edge_index, 4


@pytest.fixture
def star_graph():
  """Hub-and-spoke: node 0 connected to nodes 1-4. Returns (edge_index, num_nodes)."""
  edge_index = torch.tensor(
    [[0, 0, 0, 0, 1, 2, 3, 4],
     [1, 2, 3, 4, 0, 0, 0, 0]], dtype=torch.long
  )
  return edge_index, 5


@pytest.fixture
def path_graph():
  """Linear path 0-1-2-3. Returns (edge_index, num_nodes)."""
  edge_index = torch.tensor(
    [[0, 1, 1, 2, 2, 3],
     [1, 0, 2, 1, 3, 2]], dtype=torch.long
  )
  return edge_index, 4


@pytest.fixture
def ring_pyg_data():
  """20-node ring graph as a PyG Data object, for split testing."""
  torch.manual_seed(42)
  n = 20
  src = torch.arange(n)
  dst = (torch.arange(n) + 1) % n
  edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
  x = torch.randn(n, 8)
  return Data(x=x, edge_index=edge_index, num_nodes=n)


# ── Eval / score fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def perfect_binary():
  """Scores perfectly separate positives from negatives."""
  scores      = torch.tensor([0.9, 0.8, 0.1, 0.05])
  labels      = torch.tensor([1,   1,   0,   0  ], dtype=torch.long)
  source_nodes = torch.tensor([0, 1, 0, 1])
  return scores, labels, source_nodes


@pytest.fixture
def inverted_binary():
  """Scores are worst possible — negatives rank above positives."""
  scores      = torch.tensor([0.1, 0.05, 0.9, 0.8])
  labels      = torch.tensor([1,   1,    0,   0  ], dtype=torch.long)
  source_nodes = torch.tensor([0, 1, 0, 1])
  return scores, labels, source_nodes


@pytest.fixture
def multi_source():
  """Six edges spread across three source nodes."""
  scores      = torch.tensor([0.9, 0.3, 0.7, 0.1, 0.8, 0.2])
  labels      = torch.tensor([1,   0,   1,   0,   0,   1  ], dtype=torch.long)
  source_nodes = torch.tensor([0,  0,   1,   1,   2,   2  ])
  return scores, labels, source_nodes
