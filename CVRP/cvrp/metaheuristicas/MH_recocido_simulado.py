from __future__ import annotations

import math
import random

from cvrp.instance import Instance
from cvrp.neighborhood import (
    Rutas,
    construir_solucion_inicial,
    costo_solucion,
    generar_vecino,
    validar_entero_positivo,
)


def recocido_simulado(
    instancia: Instance,
    semilla: int = 0,
    *,
    iteraciones_maximas: int = 500,
    temperatura_inicial: float | None = None,
    tasa_enfriamiento: float = 0.99,
    historial: list[float] | None = None,
) -> Rutas:
    """Acepta vecinos con Metrópolis y enfría geométricamente, siempre dentro de la factibilidad."""
    validar_entero_positivo(iteraciones_maximas, "iteraciones_maximas")
    if (
        isinstance(tasa_enfriamiento, bool)
        or not isinstance(tasa_enfriamiento, (int, float))
        or not math.isfinite(tasa_enfriamiento)
        or not 0 < tasa_enfriamiento < 1
    ):
        raise ValueError("tasa_enfriamiento debe ser finita y estar entre 0 y 1")

    rng = random.Random(semilla)
    actual = construir_solucion_inicial(instancia, rng)
    costo_actual = costo_solucion(instancia, actual)
    mejor = [ruta.copy() for ruta in actual]
    mejor_costo = costo_actual

    temperatura = (
        max(1.0, costo_actual * 0.05)
        if temperatura_inicial is None
        else temperatura_inicial
    )
    if (
        isinstance(temperatura, bool)
        or not isinstance(temperatura, (int, float))
        or not math.isfinite(temperatura)
        or temperatura <= 0
    ):
        raise ValueError("temperatura_inicial debe ser positiva y finita")
    temperatura_final = temperatura * 0.001

    if historial is not None:
        historial.append(mejor_costo)

    for _ in range(iteraciones_maximas):
        candidato = generar_vecino(instancia, actual, rng)
        costo_candidato = costo_solucion(instancia, candidato)
        diferencia = costo_candidato - costo_actual
        if diferencia < 0 or rng.random() < math.exp(-diferencia / temperatura):
            actual = candidato
            costo_actual = costo_candidato
            if costo_actual < mejor_costo:
                mejor = [ruta.copy() for ruta in actual]
                mejor_costo = costo_actual

        if historial is not None:
            historial.append(mejor_costo)
        temperatura *= tasa_enfriamiento
        if temperatura <= temperatura_final:
            break

    return mejor


def simulated_annealing(
    instance: Instance,
    seed: int = 0,
    *,
    max_iterations: int = 500,
    initial_temperature: float | None = None,
    cooling_rate: float = 0.99,
    history: list[float] | None = None,
) -> Rutas:
    """Conserva la firma histórica en inglés para integraciones existentes."""
    if (
        isinstance(cooling_rate, bool)
        or not isinstance(cooling_rate, (int, float))
        or not math.isfinite(cooling_rate)
        or not 0 < cooling_rate < 1
    ):
        raise ValueError("cooling_rate must be finite and between 0 and 1")
    return recocido_simulado(
        instance,
        semilla=seed,
        iteraciones_maximas=max_iterations,
        temperatura_inicial=initial_temperature,
        tasa_enfriamiento=cooling_rate,
        historial=history,
    )
