from .calvin import CALVINDepth2Cloud
from .libero import LiberoDepth2Cloud
from .robotwin2 import RoboTwinDepth2Cloud


def fetch_depth2cloud(dataset_name):
    dataset_name = dataset_name.lower()
    if 'calvin' in dataset_name:
        return CALVINDepth2Cloud((200, 200))
    if 'libero' in dataset_name:
        return LiberoDepth2Cloud((224, 224))
    if 'robotwin2' in dataset_name:
        return RoboTwinDepth2Cloud((224, 224))
    return None
