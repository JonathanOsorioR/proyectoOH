from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import vrplib


_UNROUNDED_CVRPLIB_PREFIXES = ("CMT", "tai", "Golden", "Li")
_FIXED_ROUTE_COUNT_FAMILIES = {"A", "B", "E", "F", "M", "P"}
_FREE_ROUTE_COUNT_FAMILIES = {
    "AGS",
    "CMT",
    "DIMACS",
    "GOLDEN",
    "LI",
    "TAI",
    "TAILLARD",
    "X",
    "XL",
    "XML",
}


@dataclass(frozen=True)
class Instance:
    name: str
    dimension: int
    capacity: int
    fixed_vehicle_count: int | None
    coordinates: dict[int, tuple[float, float]]
    demands: dict[int, int]
    distance_matrix: tuple[memoryview, ...] = field(compare=False)
    depot: int
    distance_limit: float
    edge_weight_type: str
    reference_is_optimal: bool

    @cached_property
    def customers(self) -> tuple[int, ...]:
        return tuple(node for node in range(1, self.dimension + 1) if node != self.depot)


def _is_unrounded_cvrplib_instance(name: str) -> bool:
    return name.startswith(_UNROUNDED_CVRPLIB_PREFIXES)


def _fixed_vehicle_count(
    raw: dict[str, object],
    name: str,
    comment: str,
    family: str,
) -> int | None:
    if family in _FREE_ROUTE_COUNT_FAMILIES:
        return None

    match = re.search(
        r"\b(?:min(?:imum)?\s+)?(?:no\.?|number)\s+of\s+(?:trucks?|vehicles?)\s*:\s*(\d+)",
        comment,
        re.IGNORECASE,
    )
    if match is None and family in _FIXED_ROUTE_COUNT_FAMILIES:
        raw_vehicles = raw.get("vehicles")
        if raw_vehicles is not None:
            try:
                numeric_vehicles = float(raw_vehicles)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("fixed vehicle count must be a positive integer") from error
            if (
                not math.isfinite(numeric_vehicles)
                or not numeric_vehicles.is_integer()
                or numeric_vehicles < 1
            ):
                raise ValueError("fixed vehicle count must be a positive integer")
            return int(numeric_vehicles)

    if match is None and family in _FIXED_ROUTE_COUNT_FAMILIES:
        match = re.search(r"-k(\d+)$", name, re.IGNORECASE)
    if match is None:
        return None

    vehicles = int(match.group(1))
    if vehicles < 1:
        raise ValueError("fixed vehicle count must be a positive integer")
    return vehicles


def _build_distance_matrix(raw: dict[str, object], name: str) -> tuple[memoryview, ...]:
    edge_weights = raw.get("edge_weight")
    if edge_weights is None:
        raise ValueError("the instance does not provide computable edge weights")

    if isinstance(edge_weights, np.ndarray):
        matrix = edge_weights
    else:
        try:
            rows = list(edge_weights)
        except TypeError as error:
            raise ValueError("edge-weight matrix must be two-dimensional") from error
        if not rows:
            raise ValueError("edge-weight matrix is empty or malformed")
        if any(not isinstance(row, (list, tuple, np.ndarray)) for row in rows):
            raise ValueError("edge-weight matrix must be two-dimensional")
        if any(len(row) != len(rows) for row in rows):
            raise ValueError("edge-weight matrix must be square")
        try:
            matrix = np.asarray(rows)
        except (TypeError, ValueError) as error:
            raise ValueError("edge weights must be numeric") from error

    if matrix.ndim != 2 or matrix.size == 0:
        raise ValueError("edge-weight matrix is empty or malformed")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("edge-weight matrix must be square")

    if matrix.dtype != np.float64:
        try:
            matrix = matrix.astype(np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("edge weights must be numeric") from error

    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("edge weights must be finite and non-negative")

    edge_weight_type = str(raw.get("edge_weight_type", "")).upper()
    if edge_weight_type == "EUC_2D" and not _is_unrounded_cvrplib_instance(name):
        if not matrix.flags.writeable:
            matrix = matrix.copy()
        np.add(matrix, 0.5, out=matrix)
        np.floor(matrix, out=matrix)

    matrix = np.ascontiguousarray(matrix, dtype=np.float64)
    dimension = matrix.shape[0]
    flat = memoryview(matrix).cast("B").cast("d")
    return tuple(
        flat[inicio : inicio + dimension]
        for inicio in range(0, dimension * dimension, dimension)
    )


def load_instance(path: Path) -> Instance:
    try:
        raw = vrplib.read_instance(path, compute_edge_weights=True)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"cannot parse CVRPLib instance {path}: {error}") from error

    name = str(raw.get("name", path.stem))
    instance_type = str(raw.get("type", "CVRP")).upper()
    if instance_type != "CVRP":
        raise ValueError(f"{path}: only TYPE: CVRP is supported, found {instance_type!r}")

    try:
        dimension = int(raw["dimension"])
        capacity = int(raw["capacity"])
        depot_indices = [int(value) for value in raw["depot"]]
        demands_values = [float(value) for value in raw["demand"]]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: missing or invalid dimension, capacity, depot, or demands") from error

    if dimension < 2:
        raise ValueError(f"{path}: DIMENSION must include a depot and a customer")
    if capacity <= 0:
        raise ValueError(f"{path}: CAPACITY must be positive")
    if len(depot_indices) != 1:
        raise ValueError(f"{path}: exactly one depot is required")
    if len(demands_values) != dimension:
        raise ValueError(f"{path}: expected {dimension} customer demand values")
    if any(not value.is_integer() or value < 0 for value in demands_values):
        raise ValueError(f"{path}: CVRP demands must be non-negative integers")

    depot = depot_indices[0] + 1
    if depot != 1:
        raise ValueError(f"{path}: CVRPLib instances must use node 1 as the depot")
    if demands_values[depot - 1] != 0:
        raise ValueError(f"{path}: depot demand must be zero")

    matrix = _build_distance_matrix(raw, name)
    if len(matrix) != dimension:
        raise ValueError(
            f"{path}: edge-weight matrix dimension {len(matrix)} does not match {dimension}"
        )

    coordinates: dict[int, tuple[float, float]] = {}
    raw_coordinates = raw.get("node_coord")
    if raw_coordinates is not None:
        try:
            coordinate_rows = raw_coordinates.tolist()
            coordinates = {
                index + 1: (float(row[0]), float(row[1]))
                for index, row in enumerate(coordinate_rows)
            }
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: malformed NODE_COORD_SECTION") from error
        if len(coordinates) != dimension:
            raise ValueError(f"{path}: coordinate count does not match DIMENSION")
        if any(
            not math.isfinite(value)
            for coordinate in coordinates.values()
            for value in coordinate
        ):
            raise ValueError(f"{path}: coordinates must be finite")

    raw_distance_limit = raw.get("distance", raw.get("distance_limit", math.inf))
    try:
        distance_limit = float(raw_distance_limit)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: DISTANCE limit must be numeric") from error
    if math.isnan(distance_limit) or distance_limit <= 0:
        raise ValueError(f"{path}: DISTANCE limit must be positive and not NaN")

    comment = str(raw.get("comment", ""))
    reference_is_optimal = bool(re.search(r"\boptimal\s+value\b", comment, re.IGNORECASE))
    if path.parent.name.lower() == "instances":
        family = path.parent.parent.name.upper()
    else:
        known_families = _FIXED_ROUTE_COUNT_FAMILIES | _FREE_ROUTE_COUNT_FAMILIES
        family = next(
            (
                candidate
                for candidate in sorted(known_families, key=len, reverse=True)
                if name.upper().startswith(candidate)
            ),
            name.split("-", maxsplit=1)[0].upper(),
        )
    fixed_vehicle_count = _fixed_vehicle_count(raw, name, comment, family)

    return Instance(
        name=name,
        dimension=dimension,
        capacity=capacity,
        fixed_vehicle_count=fixed_vehicle_count,
        coordinates=coordinates,
        demands={index + 1: int(value) for index, value in enumerate(demands_values)},
        distance_matrix=matrix,
        depot=depot,
        distance_limit=distance_limit,
        edge_weight_type=str(raw.get("edge_weight_type", "")).upper(),
        reference_is_optimal=reference_is_optimal,
    )
