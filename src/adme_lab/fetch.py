import os

from .endpoints import NAMES

OUT = "data/tdc_csv"


def main():
    from tdc.benchmark_group import admet_group  # heavy, optional dep
    g = admet_group(path="data/tdc/")
    os.makedirs(OUT, exist_ok=True)
    for name in NAMES:
        b = g.get(name)
        for split, df in [("dev", b["train_val"]), ("test", b["test"])]:
            df[["Drug", "Y"]].rename(columns={"Drug": "smiles", "Y": "y"}).to_csv(
                f"{OUT}/{name}_{split}.csv", index=False
            )
        print(f"{name}: dev {len(b['train_val'])}  test {len(b['test'])}")


if __name__ == "__main__":
    main()
