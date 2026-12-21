from .calvin import CALVINTrainTester, CALVINJointTrainer
from .libero import LiberoTrainTester, LiberoJointTrainer
from .robotwin2 import RoboTwinTrainTester, RoboTwinJointTrainer

def fetch_train_tester(dataset_name):
    dataset_name = dataset_name.lower()
    if 'calvin' in dataset_name:
        return CALVINJointTrainer if 'joint' in dataset_name else CALVINTrainTester
    if 'libero' in dataset_name:
        return LiberoJointTrainer if 'joint' in dataset_name else LiberoTrainTester
    if 'robotwin2' in dataset_name:
        return RoboTwinJointTrainer if 'joint' in dataset_name else RoboTwinTrainTester
    return None
