from sklearn import preprocessing
import numpy as np
from .policy import WorldModelPolicy

OGBCUBE_PROPRIO_KEYS = (
    'proprio/joint_pos', 'proprio/joint_vel', 'proprio/effector_pos',
    'proprio/effector_yaw', 'proprio/gripper_opening',
    'proprio/gripper_vel', 'proprio/gripper_contact',
)


def processor_from_stats(mean, scale):
    processor = preprocessing.StandardScaler()
    processor.mean_ = np.asarray(mean, dtype=np.float64).reshape(-1)
    processor.scale_ = np.asarray(scale, dtype=np.float64).reshape(-1)
    processor.var_ = processor.scale_**2
    processor.n_features_in_ = len(processor.mean_)
    processor.n_samples_seen_ = 1
    return processor


class OGBCubeWorldModelPolicy(WorldModelPolicy):
    """Construct the 19-D proprio vector used by OGBench C-JEPA training."""

    def _prepare_info(self, info_dict):
        info_dict = dict(info_dict)
        for prefix in ('', 'goal_'):
            target = f'{prefix}proprio'
            keys = [f'{prefix}{key}' for key in OGBCUBE_PROPRIO_KEYS]
            if target not in info_dict and all(key in info_dict for key in keys):
                info_dict[target] = np.concatenate(
                    [np.asarray(info_dict[key]) for key in keys], axis=-1
                )
        return super()._prepare_info(info_dict)
