from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Callable

from cvrp.instance import Instance
from cvrp.solver import distance
from cvrp.validation import validate_solution


Routes = list[list[int]]
Solver = Callable[[Instance], Routes]


@dataclass(frozen=True)
class Reference:
    cost: float
    kind: str
    source: str


@dataclass(frozen=True)
class Evaluation:
    instance_name: str
    instance_path: Path
    capacity: int
    feasible: bool
    cost: float | None
    routes: Routes
    route_loads: tuple[int, ...]
    route_distances: tuple[float, ...]
    elapsed_seconds: float
    error: str | None
    reference: Reference | None

    @property
    def gap_percent(self) -> float | None:
        if self.cost is None or self.reference is None:
            return None
        return (self.cost - self.reference.cost) * 100.0 / self.reference.cost


def evaluate_instance(
    instance: Instance,
    instance_path: Path,
    solver: Solver,
    reference: Reference | None = None,
) -> Evaluation:
    started = perf_counter()

    try:
        routes = solver(instance)
        cost = validate_solution(instance, routes)
    except (ValueError, TypeError, RuntimeError) as error:
        return Evaluation(
            instance_name=instance.name,
            instance_path=instance_path,
            capacity=instance.capacity,
            feasible=False,
            cost=None,
            routes=[],
            route_loads=(),
            route_distances=(),
            elapsed_seconds=perf_counter() - started,
            error=str(error),
            reference=reference,
        )

    route_loads: list[int] = []
    route_distances: list[float] = []
    for route in routes:
        route_loads.append(sum(instance.demands[node] for node in route))
        previous = instance.depot
        route_cost = 0
        for node in route:
            route_cost += distance(instance, previous, node)
            previous = node
        route_cost += distance(instance, previous, instance.depot)
        route_distances.append(route_cost)

    return Evaluation(
        instance_name=instance.name,
        instance_path=instance_path,
        capacity=instance.capacity,
        feasible=True,
        cost=cost,
        routes=routes,
        route_loads=tuple(route_loads),
        route_distances=tuple(route_distances),
        elapsed_seconds=perf_counter() - started,
        error=None,
        reference=reference,
    )


def quality_label(gap_percent: float, reference_kind: str) -> str:
    if gap_percent < 0:
        if reference_kind == "optimal":
            return "REVISAR REFERENCIA: costo menor que el óptimo declarado"
        return "Mejora la mejor referencia registrada"
    if gap_percent == 0:
        if reference_kind == "optimal":
            return "Óptima (igual al óptimo de referencia)"
        return "Iguala la mejor solución conocida"
    if gap_percent <= 5:
        return "Excelente (brecha <= 5%)"
    if gap_percent <= 10:
        return "Buena (brecha <= 10%)"
    if gap_percent <= 20:
        return "Aceptable (brecha <= 20%)"
    return "Mejorable (brecha > 20%)"


def load_references(path: Path) -> dict[str, Reference]:
    import json

    try:
        raw_references = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise OSError(f"no se pudo leer el archivo de referencias {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON de referencias inválido en {path}: {error}") from error

    if not isinstance(raw_references, dict):
        raise ValueError("el archivo de referencias debe contener un objeto JSON")

    references: dict[str, Reference] = {}
    for name, entry in raw_references.items():
        if not isinstance(entry, dict):
            raise ValueError(f"la referencia {name!r} debe ser un objeto")
        try:
            cost = entry["cost"]
            kind = entry["type"]
            source = entry["source"]
        except KeyError as error:
            raise ValueError(
                f"la referencia {name!r} requiere los campos cost, type y source"
            ) from error
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise ValueError(f"el costo de referencia de {name!r} debe ser numérico")
        if not math.isfinite(float(cost)) or cost <= 0:
            raise ValueError(f"el costo de referencia de {name!r} debe ser positivo y finito")
        if not isinstance(kind, str) or kind not in {"optimal", "best_known"}:
            raise ValueError(
                f"el tipo de referencia de {name!r} debe ser 'optimal' o 'best_known'"
            )
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"la fuente de referencia de {name!r} no puede estar vacía")
        references[name] = Reference(cost=float(cost), kind=kind, source=source)
    return references


def load_solution_reference(path: Path, is_optimal: bool) -> Reference | None:
    if not path.is_file():
        return None

    content = path.read_text(encoding="utf-8")
    match = re.search(
        r"^\s*cost\s*:?\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*$",
        content,
        re.IGNORECASE | re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"no se encontró una línea Cost válida en {path}")

    cost = float(match.group(1))
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError(f"el costo de referencia en {path} debe ser positivo y finito")
    return Reference(
        cost=cost,
        kind="optimal" if is_optimal else "best_known",
        source=f"CVRPLIB solution file: {path}",
    )


def discover_instances(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.rglob("*.vrp")
        if path.is_file() and "xxl" not in {part.lower() for part in path.parts}
    )
