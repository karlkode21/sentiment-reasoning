import random
import numpy as np
import torch
import pandas as pd

from outperform.utils.seeds import set_global_seed
from outperform.utils.io import read_parquet, write_parquet
from outperform.utils.logging import JsonlLogger


def test_set_global_seed_reproducible():
    set_global_seed(42)
    a = (random.random(), float(np.random.rand()), torch.rand(1).item())
    set_global_seed(42)
    b = (random.random(), float(np.random.rand()), torch.rand(1).item())
    assert a == b


def test_jsonl_logger_roundtrip(tmp_path):
    log = JsonlLogger(tmp_path / "log.jsonl")
    log.write({"event": "start", "n": 1})
    log.write({"event": "end", "n": 2})
    lines = (tmp_path / "log.jsonl").read_text().strip().split("\n")
    assert len(lines) == 2
    assert '"event": "start"' in lines[0]


def test_parquet_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    path = tmp_path / "test.parquet"
    write_parquet(df, path)
    df2 = read_parquet(path)
    pd.testing.assert_frame_equal(df, df2)
