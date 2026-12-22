from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np

EXTENSIONS = (".stl", ".obj", ".ply", ".off")

# Area relative to the squared mesh diagonal.
DEGENERATE_AREA_REL_TOL = 1e-12
MAX_IMPORT_FACES = 1_000_000
MAX_IMPORT_BYTES = 128 * 1024**2


class MeshModel:
    def __init__(self, vertices, faces, name: str = "model", watertight: bool | None = None):
        self.vertices = np.asarray(vertices)
        self.faces = np.asarray(faces)

        self.name = name
        self.flap_indices = None
        self.reference_vertices = None
        self.reference_area = None
        self._watertight = watertight

        structural_errors = self.validate_structure()

        if structural_errors:
            raise ValueError("; ".join(structural_errors))

        self.vertices = self.vertices.astype(float, copy=False)
        self.faces = self.faces.astype(int, copy=False)

        tri = self.vertices[self.faces]

        edge_ab = tri[:, 1] - tri[:, 0]
        edge_ac = tri[:, 2] - tri[:, 0]

        cross = np.cross(edge_ab, edge_ac)
        norm = np.linalg.norm(cross, axis=1)

        self.face_areas = norm / 2.0
        self.face_normals = (cross / np.maximum(norm, np.finfo(float).tiny)[:, None])
        self.face_centroids = tri.mean(axis=1)

        geometry_errors = self.validate_geometry()

        if geometry_errors:
            raise ValueError("; ".join(geometry_errors))

    @classmethod
    def from_file(cls, path) -> MeshModel:
        from .drs import DRS_FILE, identify_flap

        path = Path(path)
        if path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Unsupported file type {path.suffix!r}. Use {', '.join(EXTENSIONS)}")
        
        if not path.is_file():
            raise FileNotFoundError(f"Mesh file not found: {path.name}")
        
        if not path.stat().st_size:
            raise ValueError(f"{path.name} is empty.")

        size = path.stat().st_size
        if size > MAX_IMPORT_BYTES:
            raise ValueError("Mesh exceeds the 128 MiB import limit. Simplify it before loading.")
        
        count = 0
        if path.suffix.lower() == ".stl" and size >= 84:
            with path.open("rb") as stream:
                count = int.from_bytes(stream.read(84)[80:], "little")

            if 84 + 50 * count != size:
                count = 0

            if count > MAX_IMPORT_FACES:
                raise ValueError("Reduce the STL to at most one million faces before import.")

        try:
            import trimesh
        except ModuleNotFoundError as exc:
            if not count or exc.name != "trimesh":
                raise RuntimeError("Install the AeroFlux environment to load this mesh format.") from exc
            
            # Minimal installations can still run the bundled binary STL examples.
            model = cls._binary_surface(path, count)
            return identify_flap(model) if path.resolve() == DRS_FILE else model

        try:
            mesh = trimesh.load(path, force="mesh", process=False)
            if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
                raise ValueError("No triangular surface found.")
            
            if len(mesh.faces) > MAX_IMPORT_FACES or len(mesh.vertices) > 3 * MAX_IMPORT_FACES:
                raise ValueError("Reduce the model to at most one million faces before import.")
            
            if not np.isfinite(mesh.vertices).all():
                raise ValueError("Non-finite vertex coordinates.")
            
            if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
                raise ValueError("Invalid triangle indices.")
            
            mesh.remove_unreferenced_vertices()
            mesh.merge_vertices(merge_tex=True, merge_norm=True)
            watertight = bool(mesh.is_watertight)

            if watertight:
                mesh.fix_normals(multibody=True)

        except (ValueError, IndexError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
            raise ValueError(f"Cannot read {path.name}. Check its format and geometry. {exc}") from exc

        model = cls(mesh.vertices, mesh.faces, path.stem, watertight)
        return identify_flap(model) if path.resolve() == DRS_FILE else model

    @classmethod
    def _binary_surface(cls, path, count):
        records = np.fromfile(path, offset=84, count=count, dtype=[("n", "<f4", 3), ("p", "<f4", (3, 3)), ("attr", "<u2")])
        if len(records) != count or count > 24000:
            raise ValueError("Install trimesh for large files or check the binary STL length.")
        
        vertices, ids = np.unique(records["p"].reshape(-1, 3), axis=0, return_inverse=True)
        model = cls(vertices, ids.reshape(-1, 3), path.stem)
        report = model.diagnostics

        if report.boundary_edges or report.non_manifold_edges or report.inconsistent_edges:
            raise ValueError("Install trimesh to process an open or inconsistently oriented STL.")
        
        centre = model.bounds.mean(axis=0)
        for group in model.connected_components():
            centres = model.face_centroids[group] - centre

            if np.sum(centres * model.face_normals[group] * model.face_areas[group, None]) <= 0:
                raise ValueError("Install trimesh to repair inward-facing normals.")
            
        model._watertight = True
        return model

    @classmethod
    def demo(cls) -> MeshModel:
        return cls.from_file(Path(__file__).resolve().parents[1] / "assets/meshes/STL/square.stl")

    @property
    def bounds(self) -> np.ndarray:
        return np.array([self.vertices.min(axis=0), self.vertices.max(axis=0)])

    @property
    def extent(self) -> np.ndarray:
        low, high = self.bounds
        return high - low

    @property
    def length(self) -> float:
        return float(self.extent.max())

    @cached_property
    def diagnostics(self):
        from .diagnostics import analyze_mesh
        return analyze_mesh(self)

    @property
    def projected_area(self) -> float:
        """Largest one-sided projection along a model axis."""
        positive = self.face_areas @ np.maximum(self.face_normals, 0)
        negative = self.face_areas @ np.maximum(-self.face_normals, 0)
        return float(max(positive.max(), negative.max()))

    @property
    def is_watertight(self) -> bool:
        if self._watertight is None:
            from .diagnostics import _topology_counts
            _, boundaries, nonmanifold, _ = _topology_counts(self)
            self._watertight = not (boundaries or nonmanifold)

        return self._watertight

    def scaled_to(self, length: float) -> MeshModel:
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Target length must be finite and positive.")

        if self.length <= 0:
            raise ValueError("Cannot scale a mesh with zero length.")
        
        low, high = self.bounds
        centred = self.vertices - (low + high) / 2.0
        return MeshModel(centred * (length / self.length), self.faces, self.name, self._watertight)

    def simplified(self, max_faces: int) -> MeshModel:
        if len(self.faces) <= max_faces:
            return self

        try:
            import trimesh
        except ImportError as exc:
            raise RuntimeError("Install trimesh and fast-simplification or use Full resolution.") from exc

        mesh = trimesh.Trimesh(self.vertices, self.faces, process=False)
        reduced = mesh.simplify_quadric_decimation(face_count=int(max_faces))

        triangles = reduced.vertices[reduced.faces]
        edges_a = triangles[:, 1] - triangles[:, 0]
        edges_b = triangles[:, 2] - triangles[:, 0]

        twice_area = np.linalg.norm(np.cross(edges_a, edges_b), axis=1)
        diagonal = np.linalg.norm(np.ptp(reduced.vertices, axis=0))

        keep = np.isfinite(twice_area) & ( twice_area > 2 * DEGENERATE_AREA_REL_TOL * diagonal**2)

        if not np.all(keep):
            if not np.any(keep):
                raise ValueError("Simplification produced no usable triangles.")

            reduced.update_faces(keep)
            reduced.remove_unreferenced_vertices()

        return MeshModel(
            reduced.vertices,
            reduced.faces,
            self.name,
            bool(reduced.is_watertight),
        )

    def validate_structure(self) -> list[str]:
        """
        Validate the raw mesh arrays before performing geometry
        calculations.

        Returns:
            List of validation errors.
            An empty list means the structure is valid.
        """

        errors = list()

        if self.vertices.ndim != 2:
            errors.append(
                f"Vertices must be a 2D array with shape (N, 3), " f"got {self.vertices.shape}.")

        elif self.vertices.shape[1] != 3:
            errors.append(f"Vertices must have shape (N, 3), " f"got {self.vertices.shape}.")

        elif self.vertices.shape[0] == 0:
            errors.append("Mesh must contain at least one vertex.")

        else:
            if not np.issubdtype(self.vertices.dtype, np.number,):
                errors.append("Vertex coordinates must contain numeric values.")

            elif np.iscomplexobj(self.vertices) or not np.all(np.isfinite(self.vertices)):
                errors.append("Mesh contains NaN or infinite vertex coordinates.")

        if self.faces.ndim != 2:
            errors.append(
                f"Faces must be a 2D array with shape (N, 3), "
                f"got {self.faces.shape}."
            )

        elif self.faces.shape[1] != 3:
            errors.append(
                f"Faces must contain exactly three vertex indices, "
                f"got shape {self.faces.shape}."
            )

        elif self.faces.shape[0] == 0:
            errors.append(
                "Mesh must contain at least one triangular face."
            )

        elif not np.issubdtype(
            self.faces.dtype,
            np.integer,
        ):
            errors.append(
                "Face indices must be integers."
            )

        elif self.vertices.ndim == 2 and self.vertices.shape[0] > 0:

            if np.any(self.faces < 0):
                errors.append(
                    "Face indices cannot be negative."
                )

            if np.any(self.faces >= len(self.vertices)):
                errors.append(
                    "Mesh contains face indices that reference "
                    "non-existent vertices."
                )

        return errors

    def validate_geometry(self) -> list[str]:
        """
        Validate geometric properties after the mesh structure has
        been confirmed to be valid.

        Returns:
            List of geometry validation errors.
        """

        errors: list[str] = []

        bbox_min = np.min(self.vertices, axis=0)
        bbox_max = np.max(self.vertices, axis=0)

        # Bounding-box diagonal:
        # L = ||max - min||
        characteristic_length = np.linalg.norm(bbox_max - bbox_min)

        if not np.isfinite(characteristic_length) or not np.isfinite(self.face_areas).all():
            return ["Mesh scale overflows the geometry calculation. Rescale the model."]
        
        if characteristic_length <= 0:
            errors.append("Mesh has zero spatial extent.")

            return errors

        # Area tolerance:
        # epsilon_A = epsilon_relative * L^2
        area_tolerance = (DEGENERATE_AREA_REL_TOL * characteristic_length**2)

        degenerate_faces = np.where(self.face_areas <= area_tolerance)[0]

        if len(degenerate_faces) > 0:
            errors.append(
                f"Mesh contains {len(degenerate_faces)} "
                f"degenerate triangle(s). "
                f"First affected indices: {degenerate_faces[:10].tolist()}"
            )

        return errors

    def validate(self) -> list[str]:
        """
        Run all validation checks that are safe for an initialized
        MeshModel.

        Returns:
            List of validation errors.
            An empty list means no errors were detected.
        """

        errors = self.validate_structure()

        if errors:
            return errors

        errors.extend(self.validate_geometry())

        return errors

    def analyze_edges(self) -> dict:
        """
            Analyze mesh edge connectivity.

            Returns:
                Edge statistics and detected boundary/non-manifold edges.
        """
        
        edges = np.vstack([
            self.faces[:, [0,1]],
            self.faces[:, [1,2]],
            self.faces[:, [2,0]]
        ])

        edges = np.sort(edges, axis=1)

        unique_edges, counts = np.unique(edges, axis=0, return_counts=True)

        boundary_edges = unique_edges[counts == 1]
        interior_edges = unique_edges[counts == 2]
        non_manifold_edges = unique_edges[counts > 2]

        return {
            "total_edges": len(unique_edges),
            "unique_edges": unique_edges,
            "edge_counts": counts,
            "boundary_edges": boundary_edges,
            "interior_edges": interior_edges,
            "non_manifold_edges": non_manifold_edges,
        }

    def connected_components(self) -> list[list[int]]:
        """
            Find connected groups of triangles using shared edges with DFS
            (Depth-First-Search).

            Returns:
                Lists containing face indices for each component.
        """
        edge_to_faces = {}

        for face_id, (a, b, c) in enumerate(self.faces):
            for u, v in ((a, b), (b, c), (c, a)):
                edge = tuple(sorted((int(u), int(v))))
                edge_to_faces.setdefault(edge, []).append(face_id)

        visited = set()
        components = []

        for start_face in range(len(self.faces)):
            if start_face in visited:
                continue

            stack = [start_face]
            component = []

            while stack:
                current = stack.pop()

                if current in visited:
                    continue

                visited.add(current)
                component.append(current)

                a, b, c = self.faces[current]

                for u, v in ((a, b), (b, c), (c, a)):
                    edge = tuple(sorted((int(u), int(v))))

                    neighbors = edge_to_faces.pop(edge, [])

                    for neighbor in neighbors:
                        if neighbor not in visited:
                            stack.append(neighbor)

            components.append(component)

        return components

    def analyze_winding(self) -> dict:
        """
            Detect shared edges with inconsistent face orientation.
        """

        directed_edges = np.stack([
                self.faces[:, [0,1]],
                self.faces[:, [1,2]],
                self.faces[:, [2,0]]
            ],
            axis=1
        )

        edge_groups = {}
        for face_edges in directed_edges:
            for u, v in face_edges:
                directed = (int(u), int(v))
                undirected = tuple(sorted(directed))

                edge_groups.setdefault(undirected, []).append(directed)

        inconsistent_edges = []
        for edge, directions in edge_groups.items():
            if len(directions) != 2:
                continue

            first, second = directions

            if first == second:
                inconsistent_edges.append(edge)

        return {
            "inconsistent_edges": inconsistent_edges,
            "count": len(inconsistent_edges)
        }

    def analyze_quality(self) -> dict:
        """
        Calculate triangle quality metrics.

        Returns:
            Minimum angles, edge aspect ratios,
            and statistics for mesh diagnostics.
        """

        tri = self.vertices[self.faces]

        # edges lengths
        A = tri[:, 0, :]
        B = tri[:, 1, :]
        C = tri[:, 2, :]

        # lengths of edges (a,b,c)
        a = np.linalg.norm(B - A, axis=1)
        b = np.linalg.norm(C - B, axis=1)
        c = np.linalg.norm(A - C, axis=1)

        edges = np.stack([a, b, c], axis=1)

        shortest_edges = np.min(edges, axis=1)
        longest_edges = np.max(edges, axis=1)

        aspect_ratios = np.divide(
            longest_edges,
            shortest_edges,
            out=np.full_like(longest_edges, np.inf),
            where=shortest_edges > 0
        )

        cos_A = (a**2 + c**2 - b**2) / (2 * a * c)
        cos_B = (a**2 + b**2 - c**2) / (2 * a * b)
        cos_C = (b**2 + c**2 - a**2) / (2 * b * c)

        cos_A = np.clip(cos_A, -1.0, 1.0)
        cos_B = np.clip(cos_B, -1.0, 1.0)
        cos_C = np.clip(cos_C, -1.0, 1.0)

        angle_A = np.degrees(np.arccos(cos_A))
        angle_B = np.degrees(np.arccos(cos_B))
        angle_C = np.degrees(np.arccos(cos_C))

        angles = np.stack([angle_A, angle_B, angle_C], axis=1)

        minimum_angles = np.min(angles, axis=1)
        MIN_ANGLE_THRESHOLD = 10.0
        poor_quality_faces = np.where(minimum_angles < MIN_ANGLE_THRESHOLD)[0]

        return {
            "aspect_ratios": aspect_ratios,
            "minimum_angles": minimum_angles,
            "min_angle": float(np.min(minimum_angles)),
            "max_aspect_ratio": float(np.max(aspect_ratios)),
            "mean_aspect_ratio": float(np.mean(aspect_ratios)),
            "poor_quality_faces": poor_quality_faces,
            "poor_quality_count": len(poor_quality_faces),
        }
