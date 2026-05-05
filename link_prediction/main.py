from link_prediction.predictors.adamic_adar_heuristics import AdamicAdarPredictor
from link_prediction.predictors.resource_allocation_heuristic import ResourceAllocationPredictor
from link_prediction.utils.data import Dataset, DatasetName
from link_prediction.utils.pipeline import create_splits, evaluate_predictor


def main():
  print("Loading datasets...")
  datasets = [
    Dataset(DatasetName.CORA).load(),
    Dataset(DatasetName.WIKICS).load(),
  ]

  for dataset in datasets:
    print(f"\n=== {dataset.name.value} ===")
    train_data, val_data, test_data = create_splits(dataset.data)
    splits = {"train": train_data, "val": val_data, "test": test_data}

    predictors = [
      AdamicAdarPredictor(train_data.edge_index, train_data.num_nodes),
      ResourceAllocationPredictor(train_data.edge_index, train_data.num_nodes),
    ]

    for predictor in predictors:
      print(f"\n--- {predictor.__class__.__name__} ---")
      evaluate_predictor(predictor, splits)


if __name__ == "__main__":
  main()
