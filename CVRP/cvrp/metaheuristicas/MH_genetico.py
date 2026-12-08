from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import pstdev
from time import perf_counter

from cvrp.instance import Instance
from cvrp.neighborhood import Rutas, costo_solucion, generar_vecino
from cvrp.solver import distance
from cvrp.validation import validate_solution


@dataclass(frozen=True)
class Individuo:
    recorrido: tuple[int, ...]
    rutas: tuple[tuple[int, ...], ...]
    costo: float


def _ahorros(instancia: Instance, cantidad_vecinos: int = 20) -> Rutas:
    """Construye rutas iniciales de Clarke-Wright con una lista granular."""
    rutas = {cliente: [cliente] for cliente in instancia.customers}
    cargas = {
        cliente: instancia.demands[cliente]
        for cliente in instancia.customers
    }
    propietarios = {cliente: cliente for cliente in instancia.customers}
    ahorros = set()

    for primero in instancia.customers:
        vecinos = sorted(
            (
                (distance(instancia, primero, segundo), segundo)
                for segundo in instancia.customers
                if segundo != primero
            )
        )[:cantidad_vecinos]
        for distancia_entre, segundo in vecinos:
            ahorro = (
                distance(instancia, instancia.depot, primero)
                + distance(instancia, instancia.depot, segundo)
                - distancia_entre
            )
            ahorros.add((ahorro, primero, segundo))

    for _, primero, segundo in sorted(ahorros, reverse=True):
        ruta_primera_id = propietarios[primero]
        ruta_segunda_id = propietarios[segundo]
        if ruta_primera_id == ruta_segunda_id:
            continue
        if cargas[ruta_primera_id] + cargas[ruta_segunda_id] > instancia.capacity:
            continue

        ruta_primera = rutas[ruta_primera_id]
        ruta_segunda = rutas[ruta_segunda_id]
        if primero not in (ruta_primera[0], ruta_primera[-1]):
            continue
        if segundo not in (ruta_segunda[0], ruta_segunda[-1]):
            continue
        if ruta_primera[-1] != primero:
            ruta_primera.reverse()
        if ruta_segunda[0] != segundo:
            ruta_segunda.reverse()
        combinada = ruta_primera + ruta_segunda
        if (
            costo_solucion(instancia, [combinada])
            > instancia.distance_limit
        ):
            continue

        rutas[ruta_primera_id] = combinada
        cargas[ruta_primera_id] += cargas[ruta_segunda_id]
        for cliente in ruta_segunda:
            propietarios[cliente] = ruta_primera_id
        del rutas[ruta_segunda_id]
        del cargas[ruta_segunda_id]

    return list(rutas.values())


def _decodificar(instancia: Instance, recorrido: tuple[int, ...]) -> Individuo | None:
    """Aplica Split; solo devuelve particiones que respetan demanda, flota y distancia."""
    cantidad = len(recorrido)
    if not cantidad:
        return None

    segmentos: list[list[tuple[int, float]]] = [[] for _ in recorrido]
    for inicio in range(cantidad):
        carga = 0
        costo_camino = 0.0
        anterior = instancia.depot
        for fin in range(inicio, cantidad):
            cliente = recorrido[fin]
            carga += instancia.demands[cliente]
            if carga > instancia.capacity:
                break
            costo_camino += distance(instancia, anterior, cliente)
            costo_ruta = costo_camino + distance(instancia, cliente, instancia.depot)
            if costo_ruta <= instancia.distance_limit:
                segmentos[inicio].append((fin + 1, costo_ruta))
            anterior = cliente

    cantidad_rutas = instancia.fixed_vehicle_count
    if cantidad_rutas is None:
        costos = [math.inf] * (cantidad + 1)
        anteriores: list[int | None] = [None] * (cantidad + 1)
        costos[0] = 0.0
        for inicio in range(cantidad):
            if not math.isfinite(costos[inicio]):
                continue
            for fin, costo_ruta in segmentos[inicio]:
                costo_candidato = costos[inicio] + costo_ruta
                if costo_candidato < costos[fin]:
                    costos[fin] = costo_candidato
                    anteriores[fin] = inicio
        if not math.isfinite(costos[cantidad]):
            return None
        rutas: list[tuple[int, ...]] = []
        fin = cantidad
        while fin:
            inicio = anteriores[fin]
            if inicio is None:
                return None
            rutas.append(recorrido[inicio:fin])
            fin = inicio
        rutas.reverse()
        return Individuo(recorrido, tuple(rutas), costos[cantidad])

    if cantidad_rutas > cantidad:
        return None
    costos = [[math.inf] * (cantidad + 1) for _ in range(cantidad_rutas + 1)]
    anteriores = [
        [None] * (cantidad + 1) for _ in range(cantidad_rutas + 1)
    ]
    costos[0][0] = 0.0
    for usadas in range(cantidad_rutas):
        for inicio in range(cantidad):
            if not math.isfinite(costos[usadas][inicio]):
                continue
            for fin, costo_ruta in segmentos[inicio]:
                costo_candidato = costos[usadas][inicio] + costo_ruta
                if costo_candidato < costos[usadas + 1][fin]:
                    costos[usadas + 1][fin] = costo_candidato
                    anteriores[usadas + 1][fin] = inicio
    if not math.isfinite(costos[cantidad_rutas][cantidad]):
        return None

    rutas = []
    fin = cantidad
    for usadas in range(cantidad_rutas, 0, -1):
        inicio = anteriores[usadas][fin]
        if inicio is None:
            return None
        rutas.append(recorrido[inicio:fin])
        fin = inicio
    rutas.reverse()
    return Individuo(recorrido, tuple(rutas), costos[cantidad_rutas][cantidad])


def _cruzar(
    primero: tuple[int, ...],
    segundo: tuple[int, ...],
    rng: random.Random,
) -> tuple[int, ...]:
    """Cruce de orden: conserva un segmento y completa con el otro padre."""
    if len(primero) < 2:
        return primero
    izquierda, derecha = sorted(rng.sample(range(len(primero)), 2))
    hijo: list[int | None] = [None] * len(primero)
    hijo[izquierda : derecha + 1] = primero[izquierda : derecha + 1]
    incluidos = set(primero[izquierda : derecha + 1])
    restantes = [cliente for cliente in segundo if cliente not in incluidos]
    posiciones = [
        indice
        for indice in range(len(primero))
        if indice < izquierda or indice > derecha
    ]
    for indice, cliente in zip(posiciones, restantes):
        hijo[indice] = cliente
    return tuple(cliente for cliente in hijo if cliente is not None)


def _mutar(recorrido: tuple[int, ...], rng: random.Random) -> tuple[int, ...]:
    """Aplica intercambio, inversión de segmento o inserción de un cliente."""
    if len(recorrido) < 2:
        return recorrido
    mutado = list(recorrido)
    primero, segundo = sorted(rng.sample(range(len(mutado)), 2))
    movimiento = rng.randrange(3)
    if movimiento == 0:
        mutado[primero], mutado[segundo] = mutado[segundo], mutado[primero]
    elif movimiento == 1:
        mutado[primero : segundo + 1] = reversed(mutado[primero : segundo + 1])
    else:
        cliente = mutado.pop(primero)
        mutado.insert(segundo, cliente)
    return tuple(mutado)


def _torneo(poblacion: list[Individuo], rng: random.Random) -> Individuo:
    participantes = rng.sample(poblacion, min(3, len(poblacion)))
    return min(participantes, key=lambda individuo: individuo.costo)


def _diversidad_fitness(poblacion: list[Individuo]) -> float:
    """Mide la dispersión de costos de la población para diagnosticar convergencia."""
    return pstdev(individuo.costo for individuo in poblacion)


def _educar(
    instancia: Instance,
    individuo: Individuo,
    rng: random.Random,
    tamano_vecindario: int,
    max_mejoras_locales: int,
    pasos_recocido: int,
) -> Individuo:
    """Hibridación LRH de bajo nivel: descenso local seguido de Metrópolis."""
    actual = [list(ruta) for ruta in individuo.rutas]
    costo_actual = individuo.costo
    mejor = [ruta.copy() for ruta in actual]
    mejor_costo = costo_actual

    for _ in range(max_mejoras_locales):
        mejor_vecino = actual
        mejor_vecino_costo = costo_actual
        for _ in range(tamano_vecindario):
            candidato = generar_vecino(instancia, actual, rng)
            costo_candidato = costo_solucion(instancia, candidato)
            if costo_candidato < mejor_vecino_costo:
                mejor_vecino = candidato
                mejor_vecino_costo = costo_candidato
        if mejor_vecino_costo >= costo_actual:
            break
        actual = [ruta.copy() for ruta in mejor_vecino]
        costo_actual = mejor_vecino_costo
        if costo_actual < mejor_costo:
            mejor = [ruta.copy() for ruta in actual]
            mejor_costo = costo_actual

    temperatura = max(1.0, costo_actual * 0.02)
    for paso in range(pasos_recocido):
        candidato = generar_vecino(instancia, actual, rng)
        costo_candidato = costo_solucion(instancia, candidato)
        diferencia = costo_candidato - costo_actual
        if diferencia <= 0 or rng.random() < math.exp(-diferencia / temperatura):
            actual = candidato
            costo_actual = costo_candidato
            if costo_actual < mejor_costo:
                mejor = [ruta.copy() for ruta in actual]
                mejor_costo = costo_actual
        temperatura *= 0.995
        if paso % 10 == 0 and mejor_costo < costo_actual:
            actual = [ruta.copy() for ruta in mejor]
            costo_actual = mejor_costo

    recorrido = tuple(cliente for ruta in mejor for cliente in ruta)
    resultado = _decodificar(instancia, recorrido)
    return resultado if resultado is not None else individuo


def algoritmo_genetico(
    instancia: Instance,
    semilla: int = 0,
    *,
    presupuesto_segundos: float = 1.0,
    tamano_poblacion: int = 8,
    generaciones_maximas: int = 100,
    cantidad_hijos: int = 1,
    probabilidad_cruce: float = 0.9,
    probabilidad_mutacion: float = 0.1,
    tamano_vecindario: int = 12,
    max_mejoras_locales: int = 3,
    pasos_recocido: int = 20,
    historial: list[float] | None = None,
    historial_diversidad: list[float] | None = None,
) -> Rutas:
    """Optimiza recorridos con cruce, mutación, Split y educación por recocido."""
    if (
        isinstance(presupuesto_segundos, bool)
        or not isinstance(presupuesto_segundos, (int, float))
        or not math.isfinite(presupuesto_segundos)
        or presupuesto_segundos <= 0
    ):
        raise ValueError("presupuesto_segundos debe ser positivo y finito")
    for nombre, valor in (
        ("tamano_poblacion", tamano_poblacion),
        ("generaciones_maximas", generaciones_maximas),
        ("cantidad_hijos", cantidad_hijos),
        ("tamano_vecindario", tamano_vecindario),
        ("max_mejoras_locales", max_mejoras_locales),
        ("pasos_recocido", pasos_recocido),
    ):
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
            raise ValueError(f"{nombre} debe ser un entero positivo")
    if tamano_poblacion < 2:
        raise ValueError("tamano_poblacion debe ser al menos 2")
    for nombre, valor in (
        ("probabilidad_cruce", probabilidad_cruce),
        ("probabilidad_mutacion", probabilidad_mutacion),
    ):
        if (
            isinstance(valor, bool)
            or not isinstance(valor, (int, float))
            or not math.isfinite(valor)
            or not 0 <= valor <= 1
        ):
            raise ValueError(f"{nombre} debe estar entre 0 y 1")

    rng = random.Random(semilla)
    inicio = perf_counter()
    solucion_inicial = _ahorros(instancia)
    recorrido_base = tuple(cliente for ruta in solucion_inicial for cliente in ruta)
    individuo_base = _decodificar(instancia, recorrido_base)
    if individuo_base is None:
        raise ValueError(f"No se pudo construir una solución inicial para {instancia.name}")

    poblacion: list[Individuo] = [individuo_base]
    vistos = {individuo_base.recorrido}
    for _ in range(tamano_poblacion * 3):
        recorrido = list(recorrido_base)
        rng.shuffle(recorrido)
        clave = tuple(recorrido)
        if clave in vistos:
            continue
        vistos.add(clave)
        candidato = _decodificar(instancia, clave)
        if candidato is not None:
            poblacion.append(candidato)
        if len(poblacion) >= tamano_poblacion:
            break
    poblacion = [
        _educar(
            instancia,
            individuo,
            rng,
            tamano_vecindario,
            max_mejoras_locales,
            pasos_recocido,
        )
        for individuo in poblacion
    ]
    mejor = min(poblacion, key=lambda individuo: individuo.costo)
    if historial is not None:
        historial.append(mejor.costo)
    if historial_diversidad is not None:
        historial_diversidad.append(_diversidad_fitness(poblacion))

    generacion = 0
    while (
        generacion < generaciones_maximas
        and perf_counter() - inicio < presupuesto_segundos
    ):
        for _ in range(cantidad_hijos):
            if perf_counter() - inicio >= presupuesto_segundos:
                break
            padre = _torneo(poblacion, rng)
            otro = _torneo(poblacion, rng)
            recorrido = (
                _cruzar(padre.recorrido, otro.recorrido, rng)
                if rng.random() < probabilidad_cruce
                else padre.recorrido
            )
            if rng.random() < probabilidad_mutacion:
                recorrido = _mutar(recorrido, rng)
            hijo = _decodificar(instancia, recorrido)
            if hijo is None:
                continue
            hijo = _educar(
                instancia,
                hijo,
                rng,
                tamano_vecindario,
                max_mejoras_locales,
                pasos_recocido,
            )
            peor_idx = max(
                range(len(poblacion)),
                key=lambda indice: poblacion[indice].costo,
            )
            if hijo.costo < poblacion[peor_idx].costo:
                poblacion[peor_idx] = hijo
                if hijo.costo < mejor.costo:
                    mejor = hijo
        generacion += 1
        if historial is not None:
            historial.append(mejor.costo)
        if historial_diversidad is not None:
            historial_diversidad.append(_diversidad_fitness(poblacion))

    rutas = [list(ruta) for ruta in mejor.rutas]
    validate_solution(instancia, rutas)
    return rutas
