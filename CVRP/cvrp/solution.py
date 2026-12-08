from __future__ import annotations


def format_solution(routes: list[list[int]], cost: int | float) -> str:
    """Format routes for the CVRPLIB Solution-Checker."""
    lines = []
    for index, route in enumerate(routes, start=1):
        # CVRPLIB's checker uses zero-based internal customer IDs after depot 1.
        customer_ids = " ".join(str(node - 1) for node in route)
        lines.append(f"Route #{index}: {customer_ids}".rstrip())
    displayed_cost = str(int(cost)) if float(cost).is_integer() else f"{cost:.10g}"
    lines.append(f"Cost {displayed_cost}")
    return "\n".join(lines) + "\n"
