from __future__ import annotations

from collections import Counter

from cvrp.instance import Instance
from cvrp.solver import distance


def validate_solution(instance: Instance, routes: list[list[int]]) -> float:
    """Check coverage, fixed fleet count, capacity, and distance limits."""
    expected = set(instance.customers)
    visits: list[int] = []
    total_cost = 0.0
    route_violations: list[str] = []

    for route_number, route in enumerate(routes, start=1):
        if not route:
            raise ValueError(f"route {route_number} is empty")
        load = 0
        previous = instance.depot
        route_distance = 0.0

        for node in route:
            if node not in expected:
                raise ValueError(f"route {route_number} contains invalid customer {node}")
            visits.append(node)
            load += instance.demands[node]
            route_distance += distance(instance, previous, node)
            previous = node

        if load > instance.capacity:
            route_violations.append(
                f"route {route_number} exceeds capacity: {load} > {instance.capacity}"
            )
        route_distance += distance(instance, route[-1], instance.depot)
        if route_distance > instance.distance_limit:
            route_violations.append(
                f"route {route_number} exceeds distance limit: "
                f"{route_distance:g} > {instance.distance_limit:g}"
            )
        total_cost += route_distance

    duplicates = sorted(node for node, count in Counter(visits).items() if count > 1)
    missing = sorted(expected - set(visits))
    if duplicates:
        raise ValueError(f"customers visited more than once: {duplicates}")
    if missing:
        raise ValueError(f"customers not visited: {missing}")
    if (
        instance.fixed_vehicle_count is not None
        and len(routes) != instance.fixed_vehicle_count
    ):
        vehicle_label = "vehicle" if instance.fixed_vehicle_count == 1 else "vehicles"
        raise ValueError(
            f"solution must use exactly {instance.fixed_vehicle_count} "
            f"{vehicle_label}, "
            f"got {len(routes)}"
        )
    if route_violations:
        raise ValueError("; ".join(route_violations))

    return total_cost
