from link_prediction.utils.data import Dataset, DatasetName


def main():
  print("Loading dataset...")
  datasets = [
    Dataset(DatasetName.CORA).load(),
    Dataset(DatasetName.WIKICS).load(),
  ]

  print("Initializing predictors...")
  predictors = [
    
  ]



if __name__ == "__main__":
  main()
