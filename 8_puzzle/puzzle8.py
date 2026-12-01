#Zavala Arredondo Dahir Fernando
#23170375
#8 puzzle tarea 1
import heapq
import time
from collections import deque

META = (1, 2, 3, 4, 5, 6, 7, 8, 0)

MOVIMIENTOS = {
    0: [1, 3],
    1: [0, 2, 4],
    2: [1, 5],
    3: [0, 4, 6],
    4: [1, 3, 5, 7],
    5: [2, 4, 8],
    6: [3, 7],
    7: [4, 6, 8],
    8: [5, 7],
}


def vecinos(estado):
    idx = estado.index(0)
    for nuevo_idx in MOVIMIENTOS[idx]:
        lista = list(estado)
        lista[idx], lista[nuevo_idx] = lista[nuevo_idx], lista[idx]
        yield tuple(lista)


def reconstruir_camino(padres, estado_final):
    camino = []
    actual = estado_final
    while actual is not None:
        camino.append(actual)
        actual = padres[actual]
    camino.reverse()
    return camino


def bfs(inicio):
    if inicio == META:
        return [inicio], 0
    cola = deque([inicio])
    padres = {inicio: None}
    nodos_expandidos = 0

    while cola:
        actual = cola.popleft()
        nodos_expandidos += 1
        for sig in vecinos(actual):
            if sig not in padres:
                padres[sig] = actual
                if sig == META:
                    return reconstruir_camino(padres, sig), nodos_expandidos
                cola.append(sig)
    return None, nodos_expandidos


def dfs(inicio, limite_max=30):
    pila = [(inicio, 0)]
    padres = {inicio: None}
    mejor_prof = {inicio: 0}
    nodos_expandidos = 0

    while pila:
        actual, prof = pila.pop()
        nodos_expandidos += 1
        if actual == META:
            return reconstruir_camino(padres, actual), nodos_expandidos
        if prof < limite_max:
            for sig in reversed(list(vecinos(actual))):
                nueva_prof = prof + 1
                if sig not in mejor_prof or nueva_prof < mejor_prof[sig]:
                    mejor_prof[sig] = nueva_prof
                    padres[sig] = actual
                    pila.append((sig, nueva_prof))
    return None, nodos_expandidos


def costo_uniforme(inicio):
    # Costo unitario (1 por movimiento) para el 8-puzzle
    frontera = [(0, inicio)]
    padres = {inicio: None}
    costo_acumulado = {inicio: 0}
    nodos_expandidos = 0

    while frontera:
        costo_actual, actual = heapq.heappop(frontera)
        nodos_expandidos += 1

        if actual == META:
            return reconstruir_camino(padres, actual), nodos_expandidos

        if costo_actual > costo_acumulado.get(actual, float("inf")):
            continue

        for sig in vecinos(actual):
            nuevo_costo = costo_actual + 1
            if nuevo_costo < costo_acumulado.get(sig, float("inf")):
                costo_acumulado[sig] = nuevo_costo
                padres[sig] = actual
                heapq.heappush(frontera, (nuevo_costo, sig))

    return None, nodos_expandidos


def dls(inicio, limite):
    pila = [(inicio, 0)]
    padres = {inicio: None}
    visitados_prof = {inicio: 0}
    nodos_expandidos = 0

    while pila:
        actual, prof = pila.pop()
        nodos_expandidos += 1
        if actual == META:
            return reconstruir_camino(padres, actual), nodos_expandidos
        if prof < limite:
            for sig in reversed(list(vecinos(actual))):
                sig_prof = prof + 1
                if sig not in visitados_prof or sig_prof < visitados_prof[sig]:
                    visitados_prof[sig] = sig_prof
                    padres[sig] = actual
                    pila.append((sig, sig_prof))
    return None, nodos_expandidos


def busqueda_iterativa(inicio, limite_max=25):
    total_nodos = 0
    for limite in range(limite_max + 1):
        camino, nodos = dls(inicio, limite)
        total_nodos += nodos
        if camino is not None:
            return camino, total_nodos, limite
    return None, total_nodos, limite_max


def imprimir_tablero(estado):
    for i in range(0, 9, 3):
        fila = " ".join("_" if x == 0 else str(x) for x in estado[i:i + 3])
        print(f"  {fila}")
    print()


def ejecutar_pruebas():
    # Estado inicial resoluble (a pocos pasos para pruebas rápidas en todos los algoritmos)
    estado_inicial = (1, 2, 3, 4, 0, 6, 7, 5, 8)
    print("Estado inicial:")
    imprimir_tablero(estado_inicial)

    algoritmos = [
        ("BFS (Anchura)", lambda e: bfs(e)),
        ("DFS (Profundidad, lim=20)", lambda e: dfs(e, limite_max=20)),
        ("Costo Uniforme", lambda e: costo_uniforme(e)),
        ("Iterativa Limitada (max=20)", lambda e: busqueda_iterativa(e, limite_max=20)),
    ]

    for nombre, fn in algoritmos:
        t0 = time.perf_counter()
        res = fn(estado_inicial)
        dt = (time.perf_counter() - t0) * 1000

        if nombre.startswith("Iterativa"):
            camino, nodos, lim_alcanzado = res
            extra = f" | Profundidad: {lim_alcanzado}"
        else:
            camino, nodos = res
            extra = f" | Pasos: {len(camino) - 1}" if camino else ""

        encontrado = "Sí" if camino else "No"
        print(f"[{nombre}] Solución: {encontrado}{extra} | Nodos expandidos: {nodos} | Tiempo: {dt:.2f} ms")


if __name__ == "__main__":
    ejecutar_pruebas()