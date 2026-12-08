from __future__ import annotations

import math
import random

from cvrp.instance import Instance
from cvrp.solver import distance, solve


Rutas = list[list[int]]


def costo_ruta(instancia: Instance, ruta: list[int]) -> float:
    matriz = instancia.distance_matrix
    deposito = instancia.depot - 1
    nodo_anterior = deposito
    costo = 0.0
    for cliente in ruta:
        costo += matriz[nodo_anterior][cliente - 1]
        nodo_anterior = cliente - 1
    return costo + matriz[nodo_anterior][deposito]


def costo_solucion(instancia: Instance, rutas: Rutas) -> float:
    total = 0
    for ruta in rutas:
        total += costo_ruta(instancia, ruta)
    return total


def particionar_recorrido(
    instancia: Instance,
    recorrido: tuple[int, ...],
) -> Rutas | None:
    """Aplica Split dinámico usando solo segmentos que cumplen capacidad y distancia."""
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

    flota = instancia.fixed_vehicle_count
    niveles = cantidad if flota is None else flota
    costos = [[math.inf] * (cantidad + 1) for _ in range(niveles + 1)]
    anteriores: list[list[int | None]] = [
        [None] * (cantidad + 1) for _ in range(niveles + 1)
    ]
    costos[0][0] = 0.0
    for rutas_usadas in range(niveles):
        for inicio in range(cantidad):
            if not math.isfinite(costos[rutas_usadas][inicio]):
                continue
            for fin, costo_ruta in segmentos[inicio]:
                costo_candidato = costos[rutas_usadas][inicio] + costo_ruta
                if costo_candidato < costos[rutas_usadas + 1][fin]:
                    costos[rutas_usadas + 1][fin] = costo_candidato
                    anteriores[rutas_usadas + 1][fin] = inicio

    if flota is None:
        costos_finales = [fila[cantidad] for fila in costos]
        nivel_final = min(range(len(costos_finales)), key=costos_finales.__getitem__)
    else:
        nivel_final = flota
    if not math.isfinite(costos[nivel_final][cantidad]):
        return None

    rutas: Rutas = []
    fin = cantidad
    for nivel in range(nivel_final, 0, -1):
        inicio = anteriores[nivel][fin]
        if inicio is None:
            return None
        rutas.append(list(recorrido[inicio:fin]))
        fin = inicio
    rutas.reverse()
    return rutas


def construir_solucion_inicial(instancia: Instance, rng: random.Random) -> Rutas:
    """Construye una solución factible y repara la flota exacta si hace falta."""
    rutas = solve(instancia)
    flota = instancia.fixed_vehicle_count
    if flota is None or len(rutas) == flota:
        return rutas

    recorrido = tuple(cliente for ruta in rutas for cliente in ruta)
    reparada = particionar_recorrido(instancia, recorrido)
    if reparada is not None:
        return reparada
    if flota > len(instancia.customers):
        raise ValueError(
            f"La flota fija de {instancia.name} supera la cantidad de clientes"
        )

    clientes = list(instancia.customers)
    for intento in range(64):
        rng.shuffle(clientes)
        if intento % 3 == 0:
            clientes.sort(
                key=lambda cliente: (
                    -instancia.demands[cliente],
                    rng.random(),
                )
            )
        elif intento % 3 == 1:
            clientes.sort(
                key=lambda cliente: (
                    distance(instancia, instancia.depot, cliente),
                    -instancia.demands[cliente],
                )
            )

        # La asignación best-fit reduce capacidad ociosa y mantiene las rutas no vacías.
        rutas_candidatas = [[cliente] for cliente in clientes[:flota]]
        cargas = [instancia.demands[ruta[0]] for ruta in rutas_candidatas]

        for cliente in clientes[flota:]:
            opciones = []
            for indice, ruta in enumerate(rutas_candidatas):
                nueva_carga = cargas[indice] + instancia.demands[cliente]
                if nueva_carga > instancia.capacity:
                    continue
                incremento = min(
                    distance(instancia, anterior, cliente)
                    + distance(instancia, cliente, siguiente)
                    - distance(instancia, anterior, siguiente)
                    for posicion in range(len(ruta) + 1)
                    for anterior, siguiente in [
                        (
                            instancia.depot if posicion == 0 else ruta[posicion - 1],
                            instancia.depot if posicion == len(ruta) else ruta[posicion],
                        )
                    ]
                )
                opciones.append(
                    (
                        instancia.capacity - nueva_carga,
                        incremento,
                        rng.random(),
                        indice,
                    )
                )
            if not opciones:
                break
            indice = min(opciones)[-1]
            rutas_candidatas[indice].append(cliente)
            cargas[indice] += instancia.demands[cliente]
        else:
            rutas_ordenadas: Rutas = []
            for ruta in rutas_candidatas:
                pendientes = set(ruta)
                ordenada = []
                anterior = instancia.depot
                while pendientes:
                    siguiente = min(
                        pendientes,
                        key=lambda cliente: (
                            distance(instancia, anterior, cliente),
                            cliente,
                        ),
                    )
                    ordenada.append(siguiente)
                    pendientes.remove(siguiente)
                    anterior = siguiente
                rutas_ordenadas.append(ordenada)

            if all(ruta_factible(instancia, ruta) for ruta in rutas_ordenadas):
                return rutas_ordenadas

    raise ValueError(
        f"No se pudo construir una solución inicial factible con "
        f"{flota} vehículos para {instancia.name}"
    )


def ruta_factible(instancia: Instance, ruta: list[int]) -> bool:
    if not ruta or sum(instancia.demands[cliente] for cliente in ruta) > instancia.capacity:
        return False
    return costo_ruta(instancia, ruta) <= instancia.distance_limit


def generar_vecino(instancia: Instance, rutas: Rutas, rng: random.Random) -> Rutas:
    """Aplica relocalización, intercambio, 2-opt y 2-opt*; rechaza violaciones duras."""
    for _ in range(40):
        candidato = [ruta.copy() for ruta in rutas]
        movimiento = rng.randrange(7)

        if movimiento == 0:
            origen_idx = rng.randrange(len(candidato))
            origen = candidato[origen_idx]
            if len(origen) < 2:
                continue
            cliente = origen.pop(rng.randrange(len(origen)))
            destinos = [idx for idx, ruta in enumerate(candidato) if ruta]
            destino_idx = rng.choice(destinos)
            destino = candidato[destino_idx]
            destino.insert(rng.randrange(len(destino) + 1), cliente)
            afectadas = {origen_idx, destino_idx}
        elif movimiento == 1:
            origen_idx = rng.randrange(len(candidato))
            origen = candidato[origen_idx]
            if len(origen) < 3:
                continue
            inicio = rng.randrange(len(origen) - 1)
            pareja = origen[inicio : inicio + 2]
            del origen[inicio : inicio + 2]
            destinos = [
                indice
                for indice, ruta in enumerate(candidato)
                if indice != origen_idx and ruta
            ]
            if not destinos:
                continue
            destino_idx = rng.choice(destinos)
            destino = candidato[destino_idx]
            posicion = rng.randrange(len(destino) + 1)
            destino[posicion:posicion] = pareja
            afectadas = {origen_idx, destino_idx}
        elif movimiento == 2:
            primera_idx = rng.randrange(len(candidato))
            segunda_idx = rng.randrange(len(candidato))
            primera = candidato[primera_idx]
            segunda = candidato[segunda_idx]
            if not primera or not segunda:
                continue
            pos_primera = rng.randrange(len(primera))
            pos_segunda = rng.randrange(len(segunda))
            if primera_idx == segunda_idx and pos_primera == pos_segunda:
                continue
            primera[pos_primera], segunda[pos_segunda] = (
                segunda[pos_segunda],
                primera[pos_primera],
            )
            afectadas = {primera_idx, segunda_idx}
        elif movimiento == 3:
            ruta_idx = rng.randrange(len(candidato))
            ruta = candidato[ruta_idx]
            if len(ruta) < 2:
                continue
            inicio, fin = sorted(rng.sample(range(len(ruta)), 2))
            ruta[inicio : fin + 1] = reversed(ruta[inicio : fin + 1])
            afectadas = {ruta_idx}
        elif movimiento in (4, 5):
            if len(candidato) < 2:
                continue
            primera_idx, segunda_idx = rng.sample(range(len(candidato)), 2)
            primera = candidato[primera_idx]
            segunda = candidato[segunda_idx]
            if len(primera) < 2 or len(segunda) < 2:
                continue
            corte_primero = rng.randrange(1, len(primera))
            corte_segundo = rng.randrange(1, len(segunda))
            cola_primera = primera[corte_primero:]
            cola_segunda = segunda[corte_segundo:]
            if movimiento == 5:
                # La variante invertida amplía el cruce de colas 2-opt*.
                cola_primera = list(reversed(cola_primera))
                cola_segunda = list(reversed(cola_segunda))
            candidato[primera_idx] = primera[:corte_primero] + cola_segunda
            candidato[segunda_idx] = segunda[:corte_segundo] + cola_primera
            afectadas = {primera_idx, segunda_idx}
        else:
            if instancia.fixed_vehicle_count is not None:
                continue
            origen_idx = rng.randrange(len(candidato))
            origen = candidato[origen_idx]
            if len(origen) < 2:
                continue
            cliente = origen.pop(rng.randrange(len(origen)))
            candidato.append([cliente])
            afectadas = {origen_idx, len(candidato) - 1}

        if all(ruta_factible(instancia, candidato[idx]) for idx in afectadas):
            return candidato

    return [ruta.copy() for ruta in rutas]


def validar_entero_positivo(valor: int, nombre: str) -> None:
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
        raise ValueError(f"{nombre} debe ser un entero positivo")
