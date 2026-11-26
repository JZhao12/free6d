import json
import os

import numpy as np


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save_json(path, info):
    with open(path, "w") as f:
        json.dump(info, f, indent=4)


def save_json_bop23(path, info):
    with open(path, "w") as f:
        json.dump(info, f)


def save_npz(path, info):
    np.savez_compressed(path, **info)


def get_root_project():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
