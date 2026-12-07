from __future__ import annotations

import coal
import numpy as np
import pinocchio as pin
from scipy.spatial import ConvexHull


def _convex_hull(vertices: np.ndarray) -> coal.Convex:
    # Built with scipy: the robotpkg coal has no qhull, and its buildConvexRepresentation keeps the raw
    # (non-convex) mesh adjacency, which gives wrong GJK distances.
    hull = ConvexHull(vertices)
    index = {v: i for i, v in enumerate(hull.vertices)}
    points = coal.StdVec_Vec3s()
    for v in hull.vertices:
        points.append(vertices[v])
    triangles = coal.StdVec_Triangle()
    for a, b, c in hull.simplices:
        triangles.append(coal.Triangle(index[a], index[b], index[c]))
    return coal.Convex(points, triangles)


class RobotModel:
    def __init__(
        self,
        urdf_xml: str,
        ee_frames: dict[str, str],
    ):
        self.model = pin.buildModelFromXML(urdf_xml)
        self.data = self.model.createData()
        self._fix_joint_limits()

        self.ee_frames = dict(ee_frames)
        self.ee_frame_ids: dict[str, int] = {}
        for arm, frame in self.ee_frames.items():
            if not self.model.existFrame(frame):
                raise ValueError(f"end-effector frame '{frame}' (arm '{arm}') not found in URDF")
            self.ee_frame_ids[arm] = self.model.getFrameId(frame)

        self.joint_names = list(self.model.names[1:])  # names[0] == "universe"
        self._idx_q = self._build_index(lambda j: j.idx_q)
        self._idx_v = self._build_index(lambda j: j.idx_v)
        missing = [n for n in self.joint_names if n not in self._idx_q]
        if missing:
            raise ValueError(f"joint(s) not found in URDF or not 1-DoF: {missing}")

        self.collision_model: pin.GeometryModel | None = None
        self.collision_data: pin.GeometryData | None = None

    def build_collision_model(
        self, urdf_xml: str, srdf_xml: str, margin: float, always_colliding: float = 0.75, samples: int = 500
    ) -> list[tuple[str, str]]:
        """Convex-hull collision model for the IK barrier: meshes are far too slow to query at 50 Hz
        (~50-80 ms), hulls keep each part's shape (never smaller than the mesh) for ~0.3 ms. Works for any
        URDF. Keeps the pairs the SRDF allows that involve at least one link moved by the IK, except pairs
        within one arm (the controller's mesh check covers self-collision), minus the pairs closer than
        `margin` in more than `always_colliding` of random configurations (mounting contacts, or concave
        environment parts whose hull swallows the workspace: they could never be honored). Returns the
        names of those disabled pairs."""
        chains = []
        for fid in self.ee_frame_ids.values():
            chain, j = set(), self.model.frames[fid].parentJoint
            while j > 0:
                chain.add(j)
                j = self.model.parents[j]
            chains.append(chain)
        moving = set().union(*chains)

        geom = pin.buildGeomFromUrdfString(self.model, urdf_xml, pin.GeometryType.COLLISION)
        for obj in geom.geometryObjects:
            if isinstance(obj.geometry, coal.BVHModelBase):
                obj.geometry = _convex_hull(np.array(obj.geometry.vertices()))
        geom.addAllCollisionPairs()
        pin.removeCollisionPairsFromXML(self.model, geom, srdf_xml)
        # An arm = its moving links + the fixed body its first joint is mounted on (its base).
        bases = []
        for chain in chains:
            root = next(j for j in chain if self.model.parents[j] not in chain)
            bases.append(self.model.frames[self.model.getFrameId(self.model.names[root], pin.FrameType.JOINT)].parentFrame)

        def carried_by(joint: int) -> set[int]:
            # Arms whose chain is an ancestor of `joint`: links past the end-effector (gripper fingers on
            # their own joints) move with the arm too.
            arms = set()
            while joint > 0:
                arms |= {i for i, c in enumerate(chains) if joint in c}
                joint = self.model.parents[joint]
            return arms

        def arms_of(obj) -> set[int]:
            return carried_by(obj.parentJoint) | {i for i in range(len(chains)) if obj.parentFrame == bases[i]}

        def keep(cp) -> bool:
            a, b = geom.geometryObjects[cp.first], geom.geometryObjects[cp.second]
            moved = carried_by(a.parentJoint) or carried_by(b.parentJoint)
            return bool(moved) and not (arms_of(a) & arms_of(b))

        pairs = [cp for cp in geom.collisionPairs if keep(cp)]
        geom.removeAllCollisionPairs()
        for cp in pairs:
            geom.addCollisionPair(cp)
        gdata = pin.GeometryData(geom)

        rng = np.random.default_rng(0)
        idx = [self.model.joints[j].idx_q for j in moving]
        lo, hi = self.model.lowerPositionLimit[idx], self.model.upperPositionLimit[idx]
        hits = np.zeros(len(pairs))
        q = self.neutral()
        for _ in range(samples):
            q[idx] = rng.uniform(lo, hi)
            pin.computeDistances(self.model, self.data, geom, gdata, q)
            hits += [r.min_distance < margin for r in gdata.distanceResults]
        disabled = [pairs[k] for k in np.flatnonzero(hits > always_colliding * samples)]
        for cp in disabled:
            geom.removeCollisionPair(cp)

        self.collision_model = geom
        self.collision_data = pin.GeometryData(geom)
        names = geom.geometryObjects
        return [(names[cp.first].name, names[cp.second].name) for cp in disabled]

    def _fix_joint_limits(self) -> None:
        """Replace non-finite position limits (continuous joints) with +-pi so the QP gets a finite box."""
        lo = np.array(self.model.lowerPositionLimit, dtype=float)
        hi = np.array(self.model.upperPositionLimit, dtype=float)
        lo[~np.isfinite(lo)] = -np.pi
        hi[~np.isfinite(hi)] = np.pi
        self.model.lowerPositionLimit = lo
        self.model.upperPositionLimit = hi

    def _build_index(self, pick) -> dict[str, int]:
        idx = {}
        for i in range(1, self.model.njoints):
            j = self.model.joints[i]
            if j.nq == 1:  # only 1-DoF joints are addressable by name this way
                idx[self.model.names[i]] = pick(j)
        return idx

    def arm_q_indices(self, arm: str) -> np.ndarray:
        """Configuration indices of the 1-DoF joints from the base to `arm`'s end-effector frame."""
        idx, j = [], self.model.frames[self.ee_frame_ids[arm]].parentJoint
        while j > 0:
            if self.model.joints[j].nq == 1:
                idx.append(self.model.joints[j].idx_q)
            j = self.model.parents[j]
        return np.array(sorted(idx), dtype=int)

    def min_collision_distance(self, q: np.ndarray) -> float:
        """Smallest distance between the pairs of the collision model (inf without one)."""
        if self.collision_model is None or not self.collision_model.collisionPairs:
            return float("inf")
        pin.computeDistances(self.model, self.data, self.collision_model, self.collision_data, q)
        return min(r.min_distance for r in self.collision_data.distanceResults)

    def idx_q(self, joint_name: str) -> int:
        return self._idx_q[joint_name]

    def neutral(self) -> np.ndarray:
        return pin.neutral(self.model)

    def clip_to_limits(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, self.model.lowerPositionLimit, self.model.upperPositionLimit)

    def integrate(self, q: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
        """q (+) v*dt on the model's Lie group - correct for non-Euclidean joints, unlike q += v * dt."""
        return pin.integrate(self.model, q, v * dt)

    def forward_kinematics(self, q: np.ndarray, arm: str) -> pin.SE3:
        """Pose of `arm`'s end-effector frame, in the model's base frame, for configuration q."""
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.ee_frame_ids[arm]].copy()

    def positions_by_name(self, q: np.ndarray) -> dict[str, float]:
        return {n: float(q[self._idx_q[n]]) for n in self.joint_names}

    def velocities_by_name(self, v: np.ndarray) -> dict[str, float]:
        return {n: float(v[self._idx_v[n]]) for n in self.joint_names}