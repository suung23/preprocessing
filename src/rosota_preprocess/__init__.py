"""Turn recorded surgical teleoperation into a training-ready dataset.

The pipeline is four stages, each of which writes down what it did so the next
one can refuse to run on something it does not understand:

    to_lerobot        raw HDF5 sessions          -> LeRobot dataset
    label_substeps    LeRobot dataset            -> sub-step labels + setpoints
    phase_anchors     labelled dataset + horizon -> the exact training population
    controller_*      absolute poses             -> controller-native deltas

Every stage is separately runnable and separately testable. Nothing here
imports a training framework: the output is a dataset and a set of contracts,
and what consumes them is not this repository's concern.
"""

__all__ = [
    "action_space",
    "controller_dataset",
    "controller_timeline",
    "phase_anchors",
    "to_lerobot",
]
