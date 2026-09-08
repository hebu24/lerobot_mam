"""
FR3 inverse kinematics solver using pybullet.

Converts absolute EE pose [x,y,z,rx,ry,rz] (Euler XYZ, R=Rx@Ry@Rz) to
7-DOF joint angles [j1,...,j7] for Franka FR3 (fr3_link0 → fr3_link8, no end-effector).

Usage:
    solver = FR3IKSolver(urdf_path=..., mesh_search_path=...)
    joints = solver.solve(target_pos=[0.4, 0.0, 0.4], target_euler=[0,0,0], seed_joints=[...])
"""

import os
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation as R

_DEFAULT_MESH_PATH = str(Path(__file__).resolve().parents[3] / "assets" / "fr3_urdf")
_DEFAULT_URDF = str(Path(_DEFAULT_MESH_PATH) / "fr3_noee.urdf")

JOINT_LOWER = [-0.50, -0.55, -0.85, -3.10, -0.45, 1.50, -1.05]
JOINT_UPPER = [0.80, 1.25, 0.35, -0.95, 0.95, 3.30, 0.50]


class FR3IKSolver:
    """Persistent pybullet IK solver for FR3. Initialize once, reuse across calls."""

    def __init__(self, urdf_path=_DEFAULT_URDF, mesh_search_path=_DEFAULT_MESH_PATH):
        self._client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(mesh_search_path, physicsClientId=self._client)
        self._robot = p.loadURDF(urdf_path, useFixedBase=True, physicsClientId=self._client)
        self._joint_indices = [3, 6, 9, 12, 15, 18, 19]
        self._link8_idx = 20
        self._last_seed = None

    def fk(self, joint_angles):
        """Forward kinematics: joints → (position[3], quat_wxyz[4])."""
        for ji, val in zip(self._joint_indices, joint_angles):
            p.resetJointState(self._robot, ji, val, physicsClientId=self._client)
        state = p.getLinkState(self._robot, self._link8_idx, computeForwardKinematics=True,
                               physicsClientId=self._client)
        pos = np.array(state[0], dtype=np.float64)
        quat_xyzw = np.array(state[1], dtype=np.float64)
        quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
        return pos, quat_wxyz

    def solve(self, target_pos, target_euler_xyz=None, target_quat_wxyz=None, seed_joints=None):
        """Solve IK for absolute EE pose.

        Args:
            target_pos: [x,y,z] in meters (fr3_link0 frame)
            target_euler_xyz: [rx,ry,rz] Euler angles (R=Rx@Ry@Rz, radians)
            target_quat_wxyz: [qw,qx,qy,qz] (alternative to euler)
            seed_joints: [j1,...,j7] initial guess (uses last solution if None)

        Returns:
            np.ndarray [7] joint angles in radians, or None if IK fails.
        """
        if target_quat_wxyz is not None:
            qw, qx, qy, qz = target_quat_wxyz
            target_quat_xyzw = [qx, qy, qz, qw]
        elif target_euler_xyz is not None:
            # scipy uses lowercase sequences for extrinsic rotations, where
            # ``xyz`` composes as Rz @ Ry @ Rx. The training data explicitly
            # uses R = Rx @ Ry @ Rz, which is scipy's intrinsic ``XYZ`` form.
            r = R.from_euler('XYZ', target_euler_xyz)
            qx, qy, qz, qw = r.as_quat()
            target_quat_xyzw = [qx, qy, qz, qw]
        else:
            raise ValueError("must provide target_euler_xyz or target_quat_wxyz")

        if seed_joints is None:
            seed_joints = self._last_seed if self._last_seed is not None else \
                [0.0, -0.3, 0.0, -2.0, 0.0, 1.5, 0.0]

        # Fix quaternion sign ambiguity: ensure target quat is in the same
        # hemisphere as the seed's FK quaternion (q and -q represent the same
        # rotation, but pybullet IK treats them as different targets).
        for ji, val in zip(self._joint_indices, seed_joints):
            p.resetJointState(self._robot, ji, val, physicsClientId=self._client)
        seed_state = p.getLinkState(self._robot, self._link8_idx, computeForwardKinematics=True,
                                    physicsClientId=self._client)
        seed_quat_xyzw = seed_state[1]
        dot = sum(a * b for a, b in zip(target_quat_xyzw, seed_quat_xyzw))
        if dot < 0:
            target_quat_xyzw = [-c for c in target_quat_xyzw]

        joint_angles = p.calculateInverseKinematics(
            self._robot, self._link8_idx,
            targetPosition=list(target_pos),
            targetOrientation=target_quat_xyzw,
            lowerLimits=JOINT_LOWER,
            upperLimits=JOINT_UPPER,
            jointDamping=[0.01] * 7,
            restPoses=list(seed_joints),
            maxNumIterations=200,
            residualThreshold=1e-6,
            physicsClientId=self._client,
        )
        result = np.array([joint_angles[i] for i in range(7)], dtype=np.float64)
        result = np.clip(result, JOINT_LOWER, JOINT_UPPER)
        self._last_seed = result.tolist()
        return result

    def close(self):
        p.disconnect(physicsClientId=self._client)
