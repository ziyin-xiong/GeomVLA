from .calvin import CALVINDataset, CALVINJointDataset
from .libero import LIBERODataset, LIBEROJointDataset
from .robotwin2 import RoboTwin2Dataset, RoboTwin2JointDataset

def fetch_dataset_class(dataset_name):
    dataset_classes = {
        'Calvin': CALVINDataset,
        "Libero": LIBERODataset,
        "RoboTwin2": RoboTwin2Dataset,
        'CalvinJoint': CALVINJointDataset,
        "LiberoJoint": LIBEROJointDataset,
        "RoboTwin2Joint": RoboTwin2JointDataset,
    }
    if dataset_name not in dataset_classes:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return dataset_classes[dataset_name]
