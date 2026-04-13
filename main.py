import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import heapq
import math

# Datos simulados de cada estación

data = {
    "estacion": [
        "Portal Norte","Calle 127","Calle 100","Héroes","Calle 72","Calle 63","Calle 45",
        "Av. Jiménez","Museo del Oro","Calle 26",
        "Portal Suba","Suba Calle 100","Suba Calle 80",
        "Portal Américas","Banderas","Marsella"
    ],
    "tiempo": [10,8,9,12,7,6,8,5,4,9,11,10,9,15,12,11],
    "conexiones": [1,2,2,3,2,2,2,3,1,2,1,2,2,1,2,2],
    "congestion": [8,7,7,10,6,6,7,9,5,8,7,7,8,9,8,8]
}

df = pd.DataFrame(data)



X = df[["tiempo","conexiones","congestion"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
df["grupo"] = kmeans.fit_predict(X_scaled)

clusters = dict(zip(df["estacion"], df["grupo"]))

#Grafo con todas las estaciones

grafo = {
    "Portal Norte": {"vecinos": [("Calle 127", 5)], "coord": (0, 10)},
    "Calle 127": {"vecinos": [("Calle 100", 5)], "coord": (1, 9)},
    "Calle 100": {"vecinos": [("Héroes", 6)], "coord": (2, 8)},
    "Héroes": {"vecinos": [("Calle 72", 4)], "coord": (3, 7)},
    "Calle 72": {"vecinos": [("Calle 63", 3)], "coord": (4, 6)},
    "Calle 63": {"vecinos": [("Calle 45", 4)], "coord": (5, 5)},
    "Calle 45": {"vecinos": [("Av. Jiménez", 5)], "coord": (6, 4)},

    "Av. Jiménez": {"vecinos": [("Museo del Oro", 2), ("Calle 26", 4)], "coord": (7, 3)},
    "Museo del Oro": {"vecinos": [], "coord": (8, 3)},
    "Calle 26": {"vecinos": [("Portal Américas", 15)], "coord": (7, 2)},

    "Portal Suba": {"vecinos": [("Suba Calle 100", 7)], "coord": (-2, 7)},
    "Suba Calle 100": {"vecinos": [("Suba Calle 80", 6)], "coord": (-1, 6)},
    "Suba Calle 80": {"vecinos": [("Héroes", 10)], "coord": (1, 7)},

    "Portal Américas": {"vecinos": [("Banderas", 6)], "coord": (8, 0)},
    "Banderas": {"vecinos": [("Marsella", 5)], "coord": (7, 1)},
    "Marsella": {"vecinos": [("Av. Jiménez", 12)], "coord": (7, 2)}
}

# se hace el grafo bidireccional

def hacer_bidireccional(grafo):
    nuevo = {}
    for nodo in grafo:
        nuevo[nodo] = {"vecinos": list(grafo[nodo]["vecinos"]), "coord": grafo[nodo]["coord"]}
    for nodo in grafo:
        for vecino, peso in grafo[nodo]["vecinos"]:
            if not any(n == nodo for n,_ in nuevo[vecino]["vecinos"]):
                nuevo[vecino]["vecinos"].append((nodo,peso))
    return nuevo


def aplicar_cluster(grafo, clusters):
    nuevo = {}

    for nodo in grafo:
        nuevo[nodo] = {"vecinos": [], "coord": grafo[nodo]["coord"]}

        for vecino, peso in grafo[nodo]["vecinos"]:
            if vecino in clusters:
                g = clusters[vecino]
                if g == 2:
                    peso *= 1.5
                elif g == 1:
                    peso *= 1.2

            nuevo[nodo]["vecinos"].append((vecino, peso))

    return nuevo


#HEURÍSTICA Y A*
def heuristica(a,b,g):
    x1,y1 = g[a]["coord"]
    x2,y2 = g[b]["coord"]
    return math.sqrt((x2-x1)**2+(y2-y1)**2)

def a_estrella(grafo,inicio,fin):
    cola=[(0,inicio)]
    costos={n:float("inf") for n in grafo}
    costos[inicio]=0
    padres={}

    while cola:
        _,actual=heapq.heappop(cola)

        if actual==fin:
            camino=[]
            while actual in padres:
                camino.append(actual)
                actual=padres[actual]
            camino.append(inicio)
            return camino[::-1],costos[fin]

        for vecino,peso in grafo[actual]["vecinos"]:
            nuevo=costos[actual]+peso
            if nuevo<costos[vecino]:
                costos[vecino]=nuevo
                prioridad=nuevo+heuristica(vecino,fin,grafo)
                heapq.heappush(cola,(prioridad,vecino))
                padres[vecino]=actual

    return None,float("inf")


grafo_base = hacer_bidireccional(grafo)
grafo_cluster = aplicar_cluster(grafo_base, clusters)

ruta, costo = a_estrella(grafo_cluster, "Portal Suba", "Portal Norte")

print("Ruta:", ruta)
print("Costo:", costo)