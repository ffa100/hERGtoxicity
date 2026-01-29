import pandas as pd
from tdc.single_pred import Tox

def load_tox_dataset(name="hERG"):
    """
    دریافت دیتاست از TDC و تقسیم train/valid/test
    """
    data = Tox(name=name)
    df = data.get_data()

    split = data.get_split(method="random")
    train_df = split["train"]
    valid_df = split["valid"]
    test_df  = split["test"]

    print("Train:", len(train_df), "Valid:", len(valid_df), "Test:", len(test_df))
    return train_df, valid_df, test_df
