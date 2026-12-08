from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt

from cvrp.evaluation import (
    Evaluation,
    Reference,
    discover_instances,
    evaluate_instance,
    load_references,
    load_solution_reference,
    quality_label,
)
from cvrp.instance import load_instance
from cvrp.solver import solve


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Valida el solucionador contra el banco local de CVRPLIB."
    )
    parser.add_argument(
        "--instances-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "cvrplib",
        help="directorio del banco descargado (por defecto: data/cvrplib)",
    )
    parser.add_argument(
        "--families",
        help="filtra familias separadas por coma, por ejemplo: A,P,Golden",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="evalúa solo las primeras N instancias ordenadas (para prueba rápida)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="imprime el detalle completo de cada instancia y cada ruta",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="imprime el informe sin abrir la ventana gráfica",
    )
    return parser


def format_cost(cost: float | None) -> str:
    if cost is None:
        return "—"
    return f"{cost:.2f}" if not cost.is_integer() else str(int(cost))


def family_from_path(path: Path, instances_dir: Path) -> str:
    try:
        parts = path.relative_to(instances_dir).parts
    except ValueError:
        return "custom"
    if len(parts) >= 3 and parts[-2].lower() == "instances":
        return parts[-3]
    return "custom"


def companion_solution_path(instance_path: Path) -> Path:
    if instance_path.parent.name.lower() == "instances":
        return instance_path.parent.parent / "Solutions" / f"{instance_path.stem}.sol"
    return instance_path.with_suffix(".sol")


def print_evaluation(result: Evaluation) -> None:
    print(f"\n{'=' * 78}")
    print(f"Instancia: {result.instance_name} ({result.instance_path})")
    if not result.feasible:
        print("Resultado: NO FACTIBLE / ERROR DE FORMATO")
        print(f"Falla: {result.error}")
        print(f"Tiempo: {result.elapsed_seconds:.6f} s")
        return

    if result.cost is None:
        print("Resultado: ERROR (la evaluación no produjo un costo)")
        return

    print("Resultado: FACTIBLE")
    print(f"Costo total: {format_cost(result.cost)}")
    print(f"Rutas/vehículos usados: {len(result.routes)}")
    print(f"Tiempo (solucionador + verificación): {result.elapsed_seconds:.6f} s")
    if result.reference is None:
        print("Referencia: no disponible; no se calcula brecha.")
    else:
        reference_label = "óptimo" if result.reference.kind == "optimal" else "mejor conocido"
        gap = result.gap_percent
        if gap is not None:
            print(
                f"Referencia ({reference_label}): {format_cost(result.reference.cost)} "
                f"[{result.reference.source}]"
            )
            print(f"Brecha respecto a referencia: {gap:+.2f}%")
            print(f"Calidad: {quality_label(gap, result.reference.kind)}")

    print("Detalle de rutas:")
    for index, (route, load, route_distance) in enumerate(
        zip(result.routes, result.route_loads, result.route_distances),
        start=1,
    ):
        utilization = load / result.capacity * 100 if result.capacity else 0
        print(
            f"  Ruta {index}: clientes {route} | carga {load}/{result.capacity} "
            f"({utilization:.1f}%) | distancia {format_cost(route_distance)}"
        )


def print_compact_result(
    index: int,
    total: int,
    result: Evaluation,
    family: str,
) -> None:
    if not result.feasible:
        print(
            f"[FALLA {index}/{total}] {family}/{result.instance_name}: "
            f"{result.error}"
        )
        return
    gap = result.gap_percent
    gap_text = "sin referencia" if gap is None else f"brecha {gap:+.2f}%"
    quality_text = (
        ""
        if gap is None or result.reference is None
        else f", {quality_label(gap, result.reference.kind)}"
    )
    print(
        f"[{index}/{total}] {family}/{result.instance_name}: "
        f"costo {format_cost(result.cost)}, {gap_text}{quality_text}, "
        f"{len(result.routes)} rutas, {result.elapsed_seconds:.4f} s"
    )


def print_summary(results: list[Evaluation], families: dict[Path, str]) -> None:
    grouped: dict[str, list[Evaluation]] = defaultdict(list)
    for result in results:
        grouped[families[result.instance_path]].append(result)

    feasible = [result for result in results if result.feasible]
    failed = [result for result in results if not result.feasible]
    referenced = [result for result in feasible if result.gap_percent is not None]

    print(f"\n{'=' * 100}")
    print("RESUMEN GENERAL")
    print(
        f"Instancias evaluadas: {len(results)} | factibles: {len(feasible)} | "
        f"fallidas/no soportadas: {len(failed)} | con referencia: {len(referenced)}"
    )
    if feasible:
        print(
            "Tiempo promedio por instancia (solver + verificación): "
            f"{mean(result.elapsed_seconds for result in feasible):.6f} s"
        )
    if referenced:
        gaps = [result.gap_percent for result in referenced if result.gap_percent is not None]
        print(f"Brecha media con signo: {mean(gaps):+.2f}% | mediana: {median(gaps):+.2f}%")
        print(
            "Brecha negativa indica mejora respecto a la solución de referencia; "
            "no implica error salvo que esté marcada como óptimo."
        )
        quality_counts = Counter(
            quality_label(result.gap_percent, result.reference.kind)
            for result in referenced
            if result.gap_percent is not None and result.reference is not None
        )
        print("Calidad frente a referencias:")
        for label, count in sorted(quality_counts.items()):
            print(f"  {label}: {count}")
    unreferenced_count = len(feasible) - len(referenced)
    if unreferenced_count:
        print(f"Sin referencia para comparar: {unreferenced_count}")

    print("\nPOR FAMILIA")
    print(
        f"{'Familia':<12} {'Casos':>7} {'Factibles':>10} {'Fallidos':>9} "
        f"{'Con ref.':>9} {'Brecha media':>14} {'Tiempo medio':>14}"
    )
    for family in sorted(grouped):
        cases = grouped[family]
        family_feasible = [result for result in cases if result.feasible]
        family_gaps = [
            result.gap_percent
            for result in family_feasible
            if result.gap_percent is not None
        ]
        gap_text = f"{mean(family_gaps):+.2f}%" if family_gaps else "—"
        avg_time = (
            f"{mean(result.elapsed_seconds for result in family_feasible):.5f} s"
            if family_feasible
            else "—"
        )
        print(
            f"{family:<12} {len(cases):>7} {len(family_feasible):>10} "
            f"{len(cases) - len(family_feasible):>9} {len(family_gaps):>9} "
            f"{gap_text:>14} {avg_time:>14}"
        )

    if failed:
        print("\nFALLAS Y FORMATOS NO SOPORTADOS")
        for result in failed:
            print(f"  {result.instance_path}: {result.error}")

    worse_results = sorted(
        (
            result
            for result in referenced
            if result.gap_percent is not None and result.gap_percent > 0
        ),
        key=lambda result: result.gap_percent or 0,
        reverse=True,
    )
    if worse_results:
        print("\nMAYORES BRECHAS POSITIVAS")
        for result in worse_results[:10]:
            print(
                f"  {result.instance_name}: {result.gap_percent:+.2f}% "
                f"(costo {format_cost(result.cost)}, "
                f"ref. {format_cost(result.reference.cost if result.reference else None)})"
            )

    inconsistent_optima = [
        result
        for result in referenced
        if result.reference is not None
        and result.reference.kind == "optimal"
        and result.gap_percent is not None
        and result.gap_percent < 0
    ]
    if inconsistent_optima:
        print(
            "\nADVERTENCIA: se obtuvo un costo menor que una referencia marcada "
            "como óptima. Verifica la métrica o la etiqueta de referencia."
        )


def plot_results(results: list[Evaluation], families: dict[Path, str]) -> None:
    feasible = [result for result in results if result.feasible and result.cost is not None]
    if not feasible:
        print("No hay resultados factibles para graficar.")
        return

    family_gaps: dict[str, list[float]] = defaultdict(list)
    all_gaps: list[float] = []
    capacity_utilizations: list[float] = []
    for result in feasible:
        if result.gap_percent is not None:
            family = families[result.instance_path]
            family_gaps[family].append(result.gap_percent)
            all_gaps.append(result.gap_percent)
        if result.capacity:
            capacity_utilizations.extend(
                load / result.capacity * 100 for load in result.route_loads
            )

    figure, (family_axis, gap_axis, load_axis) = plt.subplots(3, 1, figsize=(12, 13))
    if family_gaps:
        family_names = sorted(family_gaps)
        average_gaps = [mean(family_gaps[name]) for name in family_names]
        family_axis.bar(
            family_names,
            average_gaps,
            color=["#59A14F" if gap <= 0 else "#F28E2B" for gap in average_gaps],
        )
        family_axis.axhline(0, color="black", linewidth=0.8)
        family_axis.set_ylabel("Brecha media (%)")
        family_axis.set_title("Brecha media contra óptimo/BKS por familia")
        family_axis.grid(axis="y", alpha=0.25)
    else:
        family_axis.text(
            0.5,
            0.5,
            "No hay costos de referencia para graficar brechas",
            ha="center",
            va="center",
            transform=family_axis.transAxes,
        )
        family_axis.set_axis_off()

    if all_gaps:
        gap_axis.hist(all_gaps, bins=40, color="#2878B5", edgecolor="white")
        gap_axis.axvline(0, color="#C44E52", linestyle="--", label="Igual a referencia")
        gap_axis.set_xlabel("Brecha respecto a referencia (%)")
        gap_axis.set_ylabel("Número de instancias")
        gap_axis.set_title("Distribución de brechas")
        gap_axis.grid(axis="y", alpha=0.25)
        gap_axis.legend()
    else:
        gap_axis.text(
            0.5,
            0.5,
            "No hay referencias disponibles",
            ha="center",
            va="center",
            transform=gap_axis.transAxes,
        )
        gap_axis.set_axis_off()

    if capacity_utilizations:
        load_axis.hist(
            capacity_utilizations,
            bins=20,
            range=(0, 100),
            color="#59A14F",
            edgecolor="white",
        )
        load_axis.set_xlabel("Uso de capacidad (%)")
        load_axis.set_ylabel("Número de rutas")
        load_axis.set_title("Distribución de utilización de capacidad")
        load_axis.grid(axis="y", alpha=0.25)
    else:
        load_axis.text(
            0.5,
            0.5,
            "No hay rutas factibles para graficar",
            ha="center",
            va="center",
            transform=load_axis.transAxes,
        )
        load_axis.set_axis_off()

    figure.tight_layout()
    plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit debe ser mayor que cero")

    paths = discover_instances(args.instances_dir)
    if args.families:
        requested_families = {
            family.strip().lower()
            for family in args.families.split(",")
            if family.strip()
        }
        paths = [
            path
            for path in paths
            if family_from_path(path, args.instances_dir).lower() in requested_families
        ]
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        print(
            f"error: no se encontraron instancias CVRP en {args.instances_dir}. "
            "Ejecuta primero `python scripts\\download_cvrplib.py` o indica "
            "`--instances-dir`.",
            file=sys.stderr,
        )
        return 2

    try:
        configured_references = load_references(
            PROJECT_ROOT / "data" / "reference_values.json"
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    results: list[Evaluation] = []
    families: dict[Path, str] = {}
    started = time.perf_counter()
    for index, instance_path in enumerate(paths, start=1):
        family = family_from_path(instance_path, args.instances_dir)
        families[instance_path] = family
        try:
            instance = load_instance(instance_path)
            reference = (
                configured_references.get(instance.name)
                or configured_references.get(instance_path.stem)
            )
            if reference is None:
                reference = load_solution_reference(
                    companion_solution_path(instance_path),
                    instance.reference_is_optimal,
                )
            result = evaluate_instance(instance, instance_path, solve, reference)
        except (OSError, ValueError) as error:
            result = Evaluation(
                instance_name=instance_path.stem,
                instance_path=instance_path,
                capacity=0,
                feasible=False,
                cost=None,
                routes=[],
                route_loads=(),
                route_distances=(),
                elapsed_seconds=0,
                error=str(error),
                reference=None,
            )
        results.append(result)

        if args.verbose:
            print_evaluation(result)
        elif not result.feasible:
            print_compact_result(index, len(paths), result, family)
        elif index % 250 == 0 or index == len(paths):
            feasible_count = sum(item.feasible for item in results)
            print(
                f"Progreso {index}/{len(paths)}: factibles {feasible_count}, "
                f"fallas {index - feasible_count}, "
                f"tiempo total {time.perf_counter() - started:.1f} s"
            )

    print_summary(results, families)
    if not args.no_plots:
        plot_results(results, families)
    return 0 if all(result.feasible for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
