from functools import partial

from .calvin import CALVINDataPreprocessor
from .libero import LiberoDataPreprocessor
from .robotwin2 import RoboTwinDataPreprocessor


def fetch_data_preprocessor(dataset_name):
    dataset_name = dataset_name.lower()
    if 'calvin' in dataset_name:
        return partial(CALVINDataPreprocessor, orig_imsize=200)
    if 'libero' in dataset_name:
        return partial(LiberoDataPreprocessor, orig_imsize=224)
    if 'robotwin2' in dataset_name:
        return partial(RoboTwinDataPreprocessor, orig_imsize=224)
    return None
