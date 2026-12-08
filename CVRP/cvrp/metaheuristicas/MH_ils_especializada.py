from __future__ import annotations

import math
from collections.abc import Sequence

from pyvrp import Model, Solution
from pyvrp.stop import MaxRuntime

from cvrp.instance import Instance
from cvrp.validation import validate_solution


_ESCALA_DISTANCIA_DECIMAL = 1_000


def _escala_distancia(instancia: Instance) -> int:
    if all(
        peso.is_integer()
        for fila in instancia.distance_matrix
        for peso in fila
    ):
        return 1
    return _ESCALA_DISTANCIA_DECIMAL


def resolver_con_pyvrp(
    instancia: Instance,
    semilla: int = 0,
    *,
    limite_tiempo_segundos: float = 1.0,
    rutas_iniciales: Sequence[Sequence[int]] | None = None,
) -> list[list[int]]:
    """Adapta el CVRP a la búsqueda genética híbrida de PyVRP y valida sus rutas."""
    if (
        isinstance(limite_tiempo_segundos, bool)
        or not isinstance(limite_tiempo_segundos, (int, float))
        or not math.isfinite(limite_tiempo_segundos)
        or limite_tiempo_segundos <= 0
    ):
        raise ValueError("limite_tiempo_segundos debe ser positivo y finito")

    modelo = Model()
    escala = _escala_distancia(instancia)
    ubicaciones = []
    for nodo in range(1, instancia.dimension + 1):
        x, y = instancia.coordinates.get(nodo, (float(nodo), 0.0))
        ubicaciones.append(modelo.add_location(x=x, y=y, name=str(nodo)))

    deposito = modelo.add_depot(
        ubicaciones[instancia.depot - 1],
        name="Depósito",
    )
    clientes = list(instancia.customers)
    for nodo in clientes:
        modelo.add_client(
            ubicaciones[nodo - 1],
            delivery=instancia.demands[nodo],
            name=str(nodo),
        )

    distancias_escaladas = [
        [
            math.floor(peso * escala + 0.5)
            for peso in fila
        ]
        for fila in instancia.distance_matrix
    ]
    opciones_vehiculo = {}
    if math.isfinite(instancia.distance_limit):
        opciones_vehiculo["max_distance"] = math.floor(
            instancia.distance_limit * escala
        )
    costo_fijo = 0
    if instancia.fixed_vehicle_count is not None:
        arista_maxima = max(max(fila) for fila in distancias_escaladas)
        costo_fijo = -(2 * len(clientes) * arista_maxima + 1)
    modelo.add_vehicle_type(
        num_available=instancia.fixed_vehicle_count or len(clientes),
        capacity=instancia.capacity,
        start_depot=deposito,
        end_depot=deposito,
        fixed_cost=costo_fijo,
        **opciones_vehiculo,
    )

    for primero in range(instancia.dimension):
        for segundo in range(instancia.dimension):
            modelo.add_edge(
                ubicaciones[primero],
                ubicaciones[segundo],
                distance=distancias_escaladas[primero][segundo],
            )

    solucion_inicial = None
    if rutas_iniciales is not None:
        rutas_validadas = [list(ruta) for ruta in rutas_iniciales]
        validate_solution(instancia, rutas_validadas)
        indices_cliente = {nodo: indice for indice, nodo in enumerate(clientes)}
        solucion_inicial = Solution(
            modelo.data(),
            [
                [indices_cliente[nodo] for nodo in ruta]
                for ruta in rutas_validadas
            ],
        )

    resultado = modelo.solve(
        stop=MaxRuntime(limite_tiempo_segundos),
        seed=semilla,
        display=False,
        initial_solution=solucion_inicial,
    )
    solucion = resultado.best
    if solucion is None or not solucion.is_feasible():
        raise RuntimeError(
            f"PyVRP no encontró una solución factible para {instancia.name} "
            f"en {limite_tiempo_segundos:g} segundos"
        )

    rutas = [
        [
            clientes[actividad.idx]
            for actividad in ruta
            if not actividad.is_depot()
        ]
        for ruta in solucion.routes()
    ]
    rutas = [ruta for ruta in rutas if ruta]
    validate_solution(instancia, rutas)
    return rutas


def ils_especializada(
    instancia: Instance,
    semilla: int = 0,
    *,
    limite_tiempo_segundos: float = 1.0,
    historial: list[float] | None = None,
) -> list[list[int]]:
    """Ejecuta PyVRP y registra el costo de su mejor solución factible."""
    rutas = resolver_con_pyvrp(
        instancia,
        semilla=semilla,
        limite_tiempo_segundos=limite_tiempo_segundos,
    )
    costo = validate_solution(instancia, rutas)
    if historial is not None:
        historial.append(costo)
    return rutas


def solve_pyvrp(
    instance: Instance,
    seed: int = 0,
    *,
    time_limit_seconds: float = 1.0,
    initial_routes: Sequence[Sequence[int]] | None = None,
) -> list[list[int]]:
    """Conserva la API histórica del adaptador PyVRP."""
    if (
        isinstance(time_limit_seconds, bool)
        or not isinstance(time_limit_seconds, (int, float))
        or not math.isfinite(time_limit_seconds)
        or time_limit_seconds <= 0
    ):
        raise ValueError("time_limit_seconds must be positive and finite")
    return resolver_con_pyvrp(
        instance,
        semilla=seed,
        limite_tiempo_segundos=time_limit_seconds,
        rutas_iniciales=initial_routes,
    )
