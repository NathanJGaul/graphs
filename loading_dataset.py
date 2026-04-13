from torch_geometric.datasets import TUDataset

dataset = TUDataset(root="/tmp/ENZYMES", name="ENZYMES")

print(f"Number of graphs: {len(dataset)}")

print(f"Number of classes: {dataset.num_classes}")

print(f"Number of node features: {dataset.num_node_features}")

# Accessing the first graph in the dataset
data = dataset[0]

print(f"Number of nodes: {data.num_nodes}")
print(f"Number of edges: {data.num_edges}")
print(data)
print(f"data is undirected: {data.is_undirected()}")
print(f"data has self loops: {data.has_self_loops()}")
print(f"number of edges in undirected graph: {data.num_edges // 2}")

dataset = dataset.shuffle()

# Split the dataset into training and testing sets
train_dataset = dataset[:540]
test_dataset = dataset[540:]

print(f"Number of training graphs: {len(train_dataset)}")
print(f"Number of testing graphs: {len(test_dataset)}")
