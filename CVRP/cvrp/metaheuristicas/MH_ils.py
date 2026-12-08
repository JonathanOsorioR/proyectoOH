from __future__ import annotations

import random

from cvrp.instance import Instance
from cvrp.neighborhood import (
    Rutas,
    construir_solucion_inicial,
    costo_solucion,
    generar_vecino,
    validar_entero_positivo,
)


def _busqueda_local(
    instancia: Instance,
    rutas: Rutas,
    rng: random.Random,
    tamano_vecindario: int,
    max_mejoras_locales: int,
) -> Rutas:
    actual = [ruta.copy() for ruta in rutas]
    costo_actual = costo_solucion(instancia, actual)

    for _ in range(max_mejoras_locales):
        mejor_vecino = actual
        mejor_costo = costo_actual
        for _ in range(tamano_vecindario):
            candidato = generar_vecino(instancia, actual, rng)
            costo_candidato = costo_solucion(instancia, candidato)
            if costo_candidato < mejor_costo:
                mejor_vecino = candidato
                mejor_costo = costo_candidato
        if mejor_costo >= costo_actual:
            break
        actual = [ruta.copy() for ruta in mejor_vecino]
        costo_actual = mejor_costo

    return actual


def busqueda_local_iterada(
    instancia: Instance,
    semilla: int = 0,
    *,
    iteraciones_maximas: int = 100,
    fuerza_perturbacion: int = 3,
    tamano_vecindario: int = 30,
    max_mejoras_locales: int = 50,
    historial: list[float] | None = None,
) -> Rutas:
    """Alterna perturbación y búsqueda local, conservando el mejor incumbente factible."""
    validar_entero_positivo(iteraciones_maximas, "iteraciones_maximas")
    validar_entero_positivo(fuerza_perturbacion, "fuerza_perturbacion")
    validar_entero_positivo(tamano_vecindario, "tamano_vecindario")
    validar_entero_positivo(max_mejoras_locales, "max_mejoras_locales")

    rng = random.Random(semilla)
    inicial = construir_solucion_inicial(instancia, rng)
    incumbente = _busqueda_local(
        instancia,
        inicial,
        rng,
        tamano_vecindario,
        max_mejoras_locales,
    )
    costo_incumbente = costo_solucion(instancia, incumbente)
    if historial is not None:
        historial.append(costo_incumbente)

    for _ in range(iteraciones_maximas):
        perturbada = [ruta.copy() for ruta in incumbente]
        for _ in range(fuerza_perturbacion):
            perturbada = generar_vecino(instancia, perturbada, rng)
        candidata = _busqueda_local(
            instancia,
            perturbada,
            rng,
            tamano_vecindario,
            max_mejoras_locales,
        )
        costo_candidata = costo_solucion(instancia, candidata)
        if costo_candidata < costo_incumbente:
            incumbente = candidata
            costo_incumbente = costo_candidata
        if historial is not None:
            historial.append(costo_incumbente)

    return incumbente


def iterated_local_search(
    instance: Instance,
    seed: int = 0,
    *,
    max_iterations: int = 100,
    perturbation_strength: int = 3,
    neighborhood_size: int = 30,
    max_local_improvements: int = 50,
    history: list[float] | None = None,
) -> Rutas:
    """Conserva la firma histórica en inglés para integraciones existentes."""
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    return busqueda_local_iterada(
        instance,
        semilla=seed,
        iteraciones_maximas=max_iterations,
        fuerza_perturbacion=perturbation_strength,
        tamano_vecindario=neighborhood_size,
        max_mejoras_locales=max_local_improvements,
        historial=history,
    )
