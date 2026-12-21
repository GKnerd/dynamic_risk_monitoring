from typing import List

import numpy as np
import pinocchio as pin


class RobotModel:
    """
    Forward kinematics of the robot from its URDF: positions and linear velocity Jacobians of points fixed in named
    frames, expressed in the frame the base pose is given in.
    """

    def __init__(self, robot_description: str, base_pose: np.ndarray, frames: List[str], offsets: np.ndarray):
        """
        :param robot_description: URDF text. Meshes are not needed.
        :param base_pose: (4, 4) pose of the robot root in the common frame.
        :param frames: the frame of each point.
        :param offsets: (P, 3) the points in their frames.
        """
        self.model  = pin.buildModelFromXML(robot_description)
        self.data   = self.model.createData()
        unknown = sorted({name for name in frames if not self.model.existFrame(name)})
        if unknown:
            raise ValueError(f"Frames {unknown} are not in the robot description.")
        self._frame_ids = [self.model.getFrameId(name) for name in frames]
        self._offsets   = np.asarray(offsets, dtype=float)
        self._rotation  = base_pose[:3, :3]
        self._origin    = base_pose[:3, 3]

        joints = [i for i in range(1, self.model.njoints) if self.model.joints[i].nq == 1]
        if len(joints) != self.model.njoints - 1:
            raise ValueError("Only joints with one value (revolute, prismatic) are supported.")
        # Joint names in the order of the configuration vector q
        self.joint_names = [self.model.names[i] for i in joints]
        self._q_columns  = [self.model.joints[i].idx_q for i in joints]
        self._v_columns  = [self.model.joints[i].idx_v for i in joints]

    def point_motion(self, q: np.ndarray):
        """
        `q` (K, n): joint positions in the order of `joint_names`. Returns the positions (K, P, 3) and the linear
        velocity Jacobians (K, P, 3, n) of the points; the velocity of a point is J q_dot.
        """
        positions = np.empty((len(q), len(self._frame_ids), 3))
        jacobians = np.empty((len(q), len(self._frame_ids), 3, len(self.joint_names)))
        config    = np.zeros(self.model.nq)
        for k in range(len(q)):
            config[self._q_columns] = q[k]
            pin.computeJointJacobians(self.model, self.data, config)
            pin.updateFramePlacements(self.model, self.data)
            for p, (frame_id, offset) in enumerate(zip(self._frame_ids, self._offsets)):
                placement       = self.data.oMf[frame_id]
                frame           = pin.getFrameJacobian(self.model, self.data, frame_id, pin.LOCAL_WORLD_ALIGNED)
                positions[k, p] = placement.act(offset)
                # A point away from the frame origin moves with v + w x r
                lever           = positions[k, p] - placement.translation
                jacobians[k, p] = (frame[:3] - pin.skew(lever) @ frame[3:])[:, self._v_columns]
        return positions @ self._rotation.T + self._origin, np.einsum("ij,kpjn->kpin", self._rotation, jacobians)
