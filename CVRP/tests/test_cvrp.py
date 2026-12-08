from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from cvrp.evaluation import Reference, evaluate_instance, load_references, quality_label
from cvrp.metaheuristicas.MH_genetico import algoritmo_genetico
from cvrp.metaheuristicas.MH_ils import busqueda_local_iterada, iterated_local_search
from cvrp.metaheuristicas.MH_ils_especializada import ils_especializada, solve_pyvrp
from cvrp.instance import load_instance
from cvrp.metaheuristicas.MH_recocido_simulado import (
    recocido_simulado,
    simulated_annealing,
)
from cvrp.neighborhood import generar_vecino
from cvrp.solution import format_solution
from cvrp.solver import solve
from cvrp.validation import validate_solution


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TINY_INSTANCE = PROJECT_ROOT / "tests" / "fixtures" / "tiny.vrp"
REFERENCE_VALUES = PROJECT_ROOT / "data" / "reference_values.json"


class CvrpTests(unittest.TestCase):
    def test_solver_returns_complete_capacity_feasible_routes(self) -> None:
        instance = load_instance(TINY_INSTANCE)

        routes = solve(instance)
        cost = validate_solution(instance, routes)

        self.assertEqual(set(node for route in routes for node in route), {2, 3, 4, 5})
        self.assertTrue(all(sum(instance.demands[node] for node in route) <= 4 for route in routes))
        self.assertGreater(cost, 0)

    def test_solution_uses_checker_customer_ids_and_cost_format(self) -> None:
        self.assertEqual(
            format_solution([[2, 3], [4, 5]], 17),
            "Route #1: 1 2\nRoute #2: 3 4\nCost 17\n",
        )

    def test_validation_rejects_duplicate_and_missing_customers(self) -> None:
        instance = load_instance(TINY_INSTANCE)

        with self.assertRaisesRegex(ValueError, "visited more than once"):
            validate_solution(instance, [[2, 5], [3, 5]])
        with self.assertRaisesRegex(ValueError, "not visited"):
            validate_solution(instance, [[2, 3]])

    def test_validation_rejects_capacity_violation(self) -> None:
        instance = load_instance(TINY_INSTANCE)

        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            validate_solution(instance, [[2, 3, 4, 5]])

    def test_parser_reads_fixed_vehicle_count_from_fixed_families(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            named_path = Path(temporary_directory) / "A-test-k2.vrp"
            named_path.write_text(source.replace("NAME : tiny", "NAME : A-test-k2"), encoding="utf-8")
            comment_path = Path(temporary_directory) / "tiny-comment.vrp"
            comment_path.write_text(
                source.replace(
                    "COMMENT : Small hand-written CVRP instance for smoke tests",
                    "COMMENT : No of trucks: 2",
                ),
                encoding="utf-8",
            )
            free_path = Path(temporary_directory) / "X-test-k2.vrp"
            free_path.write_text(source.replace("NAME : tiny", "NAME : X-test-k2"), encoding="utf-8")

            named_instance = load_instance(named_path)
            comment_instance = load_instance(comment_path)
            free_instance = load_instance(free_path)

        self.assertEqual(named_instance.fixed_vehicle_count, 2)
        self.assertEqual(comment_instance.fixed_vehicle_count, 2)
        self.assertIsNone(free_instance.fixed_vehicle_count)

    def test_validation_rejects_wrong_fixed_vehicle_count(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "A-test-k1.vrp"
            path.write_text(source.replace("NAME : tiny", "NAME : A-test-k1"), encoding="utf-8")

            instance = load_instance(path)

        with self.assertRaisesRegex(ValueError, "exactly 1 vehicle"):
            validate_solution(instance, [[2, 3], [4, 5]])

    def test_pyvrp_returns_a_locally_valid_solution(self) -> None:
        instance = load_instance(TINY_INSTANCE)
        initial_routes = solve(instance)

        routes = solve_pyvrp(
            instance,
            seed=7,
            time_limit_seconds=0.1,
            initial_routes=initial_routes,
        )

        self.assertEqual(set(node for route in routes for node in route), {2, 3, 4, 5})
        self.assertEqual(validate_solution(instance, routes), 10)

    def test_pyvrp_rejects_an_invalid_initial_solution(self) -> None:
        instance = load_instance(TINY_INSTANCE)

        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            solve_pyvrp(
                instance,
                seed=7,
                time_limit_seconds=0.1,
                initial_routes=[[2, 3, 4, 5]],
            )

    def test_pyvrp_uses_exact_fixed_fleet_count(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "A-test-k4.vrp"
            path.write_text(source.replace("NAME : tiny", "NAME : A-test-k4"), encoding="utf-8")

            instance = load_instance(path)
            routes = solve_pyvrp(instance, seed=7, time_limit_seconds=0.1)

        self.assertEqual(len(routes), 4)
        validate_solution(instance, routes)

    def test_pyvrp_rejects_invalid_time_budget(self) -> None:
        instance = load_instance(TINY_INSTANCE)

        with self.assertRaisesRegex(ValueError, "time_limit_seconds"):
            solve_pyvrp(instance, time_limit_seconds=0)

    def test_genetic_algorithm_is_reproducible_and_feasible(self) -> None:
        instance = load_instance(TINY_INSTANCE)
        options = {
            "presupuesto_segundos": 10,
            "tamano_poblacion": 6,
            "generaciones_maximas": 6,
        }
        first_history: list[float] = []
        second_history: list[float] = []

        first = algoritmo_genetico(
            instance,
            semilla=17,
            historial=first_history,
            **options,
        )
        second = algoritmo_genetico(
            instance,
            semilla=17,
            historial=second_history,
            **options,
        )

        self.assertEqual(first, second)
        self.assertEqual(first_history, second_history)
        self.assertTrue(
            all(
                earlier >= later
                for earlier, later in zip(first_history, first_history[1:])
            )
        )
        validate_solution(instance, first)

    def test_genetic_algorithm_respects_fixed_route_count(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "A-test-k4.vrp"
            path.write_text(source.replace("NAME : tiny", "NAME : A-test-k4"), encoding="utf-8")
            instance = load_instance(path)

            routes = algoritmo_genetico(
                instance,
                semilla=23,
                presupuesto_segundos=10,
                tamano_poblacion=6,
                generaciones_maximas=4,
            )

        self.assertEqual(len(routes), 4)
        validate_solution(instance, routes)

    def test_parser_rejects_unsupported_distance_type(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "unsupported.vrp"
            path.write_text(source.replace("EUC_2D", "ATT"), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "cannot parse CVRPLib"):
                load_instance(path)

    def test_validation_enforces_route_distance_limit(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "distance-limit.vrp"
            path.write_text(source.replace("CAPACITY : 4", "CAPACITY : 4\nDISTANCE : 5"), encoding="utf-8")

            instance = load_instance(path)
            with self.assertRaisesRegex(ValueError, "exceeds distance limit"):
                validate_solution(instance, [[4, 5], [2, 3]])

    def test_solver_respects_route_distance_limit(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "distance-limited.vrp"
            path.write_text(
                source.replace("CAPACITY : 4", "CAPACITY : 4\nDISTANCE : 6"),
                encoding="utf-8",
            )

            instance = load_instance(path)
            routes = solve(instance)
            annealed_routes = simulated_annealing(instance, seed=7, max_iterations=10)
            ils_routes = iterated_local_search(
                instance,
                seed=7,
                max_iterations=3,
                neighborhood_size=5,
                max_local_improvements=3,
            )

        self.assertEqual(set(node for route in routes for node in route), {2, 3, 4, 5})
        validate_solution(instance, routes)
        validate_solution(instance, annealed_routes)
        validate_solution(instance, ils_routes)

    def test_cvrp_neighborhood_moves_preserve_solution_feasibility(self) -> None:
        instance = load_instance(TINY_INSTANCE)
        initial_routes = solve(instance)

        for seed in range(40):
            with self.subTest(seed=seed):
                neighbor = generar_vecino(
                    instance,
                    initial_routes,
                    random.Random(seed),
                )
                validate_solution(instance, neighbor)

    def test_metaheuristics_are_reproducible_feasible_and_track_best_cost(self) -> None:
        instance = load_instance(TINY_INSTANCE)
        algorithms = (
            (
                simulated_annealing,
                {"max_iterations": 30},
            ),
            (
                iterated_local_search,
                {
                    "max_iterations": 3,
                    "neighborhood_size": 8,
                    "max_local_improvements": 4,
                },
            ),
        )

        for algorithm, options in algorithms:
            with self.subTest(algorithm=algorithm.__name__):
                first_history: list[float] = []
                second_history: list[float] = []
                first = algorithm(instance, seed=17, history=first_history, **options)
                second = algorithm(instance, seed=17, history=second_history, **options)

                self.assertEqual(first, second)
                self.assertEqual(first_history, second_history)
                cost = validate_solution(instance, first)
                self.assertEqual(first_history[-1], cost)
                self.assertTrue(
                    all(
                        earlier >= later
                        for earlier, later in zip(first_history, first_history[1:])
                    )
                )

    def test_metaheuristics_reject_invalid_iteration_settings(self) -> None:
        instance = load_instance(TINY_INSTANCE)

        with self.assertRaisesRegex(ValueError, "cooling_rate"):
            simulated_annealing(instance, cooling_rate=1.0)
        with self.assertRaisesRegex(ValueError, "max_iterations"):
            iterated_local_search(instance, max_iterations=0)

    def test_independent_metaheuristic_modules_return_valid_solutions(self) -> None:
        instance = load_instance(TINY_INSTANCE)
        algorithms = (
            (recocido_simulado, {"iteraciones_maximas": 8}),
            (
                busqueda_local_iterada,
                {
                    "iteraciones_maximas": 1,
                    "tamano_vecindario": 4,
                    "max_mejoras_locales": 1,
                },
            ),
            (ils_especializada, {"limite_tiempo_segundos": 0.1}),
            (
                algoritmo_genetico,
                {
                    "presupuesto_segundos": 10,
                    "tamano_poblacion": 3,
                    "generaciones_maximas": 2,
                    "tamano_vecindario": 3,
                    "max_mejoras_locales": 1,
                    "pasos_recocido": 2,
                },
            ),
        )

        for algorithm, options in algorithms:
            with self.subTest(algorithm=algorithm.__name__):
                routes = algorithm(instance, semilla=19, **options)
                validate_solution(instance, routes)

    def test_genetic_template_adaptation_supports_explicit_distance_matrix(self) -> None:
        content = (
            "NAME : P-matrix-k2\nTYPE : CVRP\nDIMENSION : 3\n"
            "EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : LOWER_ROW\n"
            "CAPACITY : 2\nEDGE_WEIGHT_SECTION\n2\n4 3\n"
            "DEMAND_SECTION\n1 0\n2 1\n3 1\nDEPOT_SECTION\n1\n-1\nEOF\n"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "P-matrix-k2.vrp"
            path.write_text(content, encoding="utf-8")
            instance = load_instance(path)

        routes = algoritmo_genetico(
            instance,
            semilla=5,
            presupuesto_segundos=1,
            tamano_poblacion=2,
            generaciones_maximas=1,
            tamano_vecindario=2,
            max_mejoras_locales=1,
            pasos_recocido=1,
        )

        self.assertEqual(len(routes), 2)
        validate_solution(instance, routes)

    def test_genetic_tracks_population_fitness_diversity(self) -> None:
        instance = load_instance(TINY_INSTANCE)
        historial_costo: list[float] = []
        historial_diversidad: list[float] = []

        routes = algoritmo_genetico(
            instance,
            semilla=11,
            presupuesto_segundos=1,
            tamano_poblacion=4,
            generaciones_maximas=2,
            tamano_vecindario=2,
            max_mejoras_locales=1,
            pasos_recocido=2,
            historial=historial_costo,
            historial_diversidad=historial_diversidad,
        )

        self.assertEqual(len(historial_diversidad), len(historial_costo))
        self.assertTrue(all(valor >= 0 for valor in historial_diversidad))
        validate_solution(instance, routes)

    def test_ils_and_annealing_repartition_to_fixed_fleet(self) -> None:
        source = (TINY_INSTANCE).read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "A-test-k3.vrp"
            path.write_text(
                source.replace("NAME : tiny", "NAME : A-test-k3"),
                encoding="utf-8",
            )
            instance = load_instance(path)

        routes_sa = recocido_simulado(instance, semilla=7, iteraciones_maximas=5)
        routes_ils = busqueda_local_iterada(
            instance,
            semilla=7,
            iteraciones_maximas=1,
            tamano_vecindario=4,
            max_mejoras_locales=1,
        )

        self.assertEqual(len(routes_sa), 3)
        self.assertEqual(len(routes_ils), 3)
        validate_solution(instance, routes_sa)
        validate_solution(instance, routes_ils)

    def test_ils_and_annealing_repair_cvrplib_fixed_fleets(self) -> None:
        instancias = (
            ("B", "B-n57-k7"),
            ("E", "E-n76-k14"),
            ("M", "M-n200-k16"),
            ("P", "P-n22-k8"),
        )
        for familia, nombre in instancias:
            instancia = load_instance(
                PROJECT_ROOT
                / "data"
                / "cvrplib"
                / familia
                / "Instances"
                / f"{nombre}.vrp"
            )
            for semilla in range(3):
                with self.subTest(instancia=nombre, semilla=semilla):
                    rutas_ils = busqueda_local_iterada(
                        instancia,
                        semilla=semilla,
                        iteraciones_maximas=1,
                        tamano_vecindario=2,
                        max_mejoras_locales=1,
                    )
                    rutas_recocido = recocido_simulado(
                        instancia,
                        semilla=semilla,
                        iteraciones_maximas=4,
                    )

                    self.assertEqual(len(rutas_ils), instancia.fixed_vehicle_count)
                    self.assertEqual(
                        len(rutas_recocido),
                        instancia.fixed_vehicle_count,
                    )
                    validate_solution(instancia, rutas_ils)
                    validate_solution(instancia, rutas_recocido)

    def test_parser_uses_cvrplib_rounding_conventions(self) -> None:
        content = (
            "NAME : A-test\nTYPE : CVRP\nDIMENSION : 3\n"
            "EDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 5\n"
            "NODE_COORD_SECTION\n1 0 0\n2 1 1\n3 1 2\n"
            "DEMAND_SECTION\n1 0\n2 1\n3 1\nDEPOT_SECTION\n1\n-1\nEOF\n"
        )
        unrounded = content.replace("A-test", "CMT-test")
        with tempfile.TemporaryDirectory() as temporary_directory:
            rounded_path = Path(temporary_directory) / "A-test.vrp"
            unrounded_path = Path(temporary_directory) / "CMT-test.vrp"
            rounded_path.write_text(content, encoding="utf-8")
            unrounded_path.write_text(unrounded, encoding="utf-8")

            rounded_instance = load_instance(rounded_path)
            unrounded_instance = load_instance(unrounded_path)

        self.assertEqual(rounded_instance.distance_matrix[0][1], 1)
        self.assertAlmostEqual(unrounded_instance.distance_matrix[0][1], 2**0.5)

    def test_parser_reads_explicit_lower_row_distances(self) -> None:
        content = (
            "NAME : explicit-test\nTYPE : CVRP\nDIMENSION : 3\n"
            "EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : LOWER_ROW\n"
            "CAPACITY : 5\nEDGE_WEIGHT_SECTION\n2\n4 3\n"
            "DEMAND_SECTION\n1 0\n2 1\n3 1\nDEPOT_SECTION\n1\n-1\nEOF\n"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "explicit-test.vrp"
            path.write_text(content, encoding="utf-8")

            instance = load_instance(path)

        self.assertEqual(instance.distance_matrix[0][1], 2)
        self.assertEqual(instance.distance_matrix[0][2], 4)
        self.assertEqual(instance.distance_matrix[1][2], 3)

    def test_evaluation_reports_reference_gap_and_quality(self) -> None:
        result = evaluate_instance(
            load_instance(TINY_INSTANCE),
            TINY_INSTANCE,
            solve,
            Reference(cost=10, kind="optimal", source="test"),
        )

        self.assertTrue(result.feasible)
        self.assertEqual(result.cost, 10)
        self.assertEqual(result.gap_percent, 0)
        self.assertEqual(
            quality_label(result.gap_percent, "optimal"),
            "Óptima (igual al óptimo de referencia)",
        )

    def test_quality_labels_use_reference_gap_thresholds(self) -> None:
        self.assertEqual(quality_label(4.5, "best_known"), "Excelente (brecha <= 5%)")
        self.assertEqual(quality_label(8, "best_known"), "Buena (brecha <= 10%)")
        self.assertEqual(quality_label(15, "best_known"), "Aceptable (brecha <= 20%)")
        self.assertEqual(quality_label(25, "best_known"), "Mejorable (brecha > 20%)")

    def test_evaluation_marks_infeasible_solver_result(self) -> None:
        result = evaluate_instance(
            load_instance(TINY_INSTANCE),
            TINY_INSTANCE,
            lambda _instance: [[2, 3, 4, 5]],
        )

        self.assertFalse(result.feasible)
        self.assertIsNone(result.cost)
        self.assertIn("exceeds capacity", result.error or "")

    def test_evaluation_reports_solver_runtime_failure(self) -> None:
        def failed_solver(_instance):
            raise RuntimeError("time budget exhausted without a feasible solution")

        result = evaluate_instance(
            load_instance(TINY_INSTANCE),
            TINY_INSTANCE,
            failed_solver,
        )

        self.assertFalse(result.feasible)
        self.assertIn("time budget exhausted", result.error or "")

    def test_reference_file_contains_exact_tiny_optimum(self) -> None:
        references = load_references(REFERENCE_VALUES)

        self.assertEqual(references["tiny"].cost, 10)
        self.assertEqual(references["tiny"].kind, "optimal")


if __name__ == "__main__":
    unittest.main()
