from __future__ import annotations

from cvrp.instance import Instance


def distance(instance: Instance, first: int, second: int) -> float:
    return instance.distance_matrix[first - 1][second - 1]


def solve(instance: Instance) -> list[list[int]]:
    """Build nearest-neighbor routes while respecting capacity and route distance."""
    remaining = set(instance.customers)
    routes: list[list[int]] = []

    while remaining:
        route: list[int] = []
        load = 0
        route_distance = 0.0
        current = instance.depot

        while True:
            feasible = [
                node
                for node in remaining
                if load + instance.demands[node] <= instance.capacity
                and route_distance
                + distance(instance, current, node)
                + distance(instance, node, instance.depot)
                <= instance.distance_limit
            ]
            if not feasible:
                if not route:
                    raise ValueError(
                        "no customer can be served within the vehicle capacity "
                        "and distance limit"
                    )
                break

            next_customer = min(
                feasible,
                key=lambda node: (distance(instance, current, node), node),
            )
            route_distance += distance(instance, current, next_customer)
            route.append(next_customer)
            load += instance.demands[next_customer]
            remaining.remove(next_customer)
            current = next_customer

        routes.append(route)

    return routes
