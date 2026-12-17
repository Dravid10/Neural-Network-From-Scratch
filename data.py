"""Download + parse MNIST from the original IDX files.

The IDX format is simple: a magic number, the dimensions as big-endian int32,
then raw uint8 pixels. No need for any library to read it.
"""

import gzip
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"
# mirror of the files from yann.lecun.com (the original site often blocks downloads)
BASE_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def download():
    DATA_DIR.mkdir(exist_ok=True)
    for fname in FILES.values():
        path = DATA_DIR / fname
        if not path.exists():
            print(f"downloading {fname}...")
            urllib.request.urlretrieve(BASE_URL + fname, path)


def read_idx(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[0:4], "big")
    ndim = magic & 0xFF          # last byte = number of dimensions
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(val_size=5000, seed=0):
    """Returns dict with train/val/test splits. Images are flattened to 784
    floats in [0, 1]."""
    download()
    x_train = read_idx(DATA_DIR / FILES["train_x"]).reshape(-1, 784).astype(np.float32) / 255
    y_train = read_idx(DATA_DIR / FILES["train_y"]).astype(np.int64)
    x_test = read_idx(DATA_DIR / FILES["test_x"]).reshape(-1, 784).astype(np.float32) / 255
    y_test = read_idx(DATA_DIR / FILES["test_y"]).astype(np.int64)

    idx = np.random.default_rng(seed).permutation(len(x_train))
    val, tr = idx[:val_size], idx[val_size:]
    return {
        "train": (x_train[tr], y_train[tr]),
        "val": (x_train[val], y_train[val]),
        "test": (x_test, y_test),
    }


if __name__ == "__main__":
    d = load_mnist()
    for k, (x, y) in d.items():
        print(k, x.shape, np.bincount(y))
