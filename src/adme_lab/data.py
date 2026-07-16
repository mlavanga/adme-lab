import pandas as pd

DIR = "data/tdc_csv"


def load(name, split):
    return pd.read_csv(f"{DIR}/{name}_{split}.csv")
