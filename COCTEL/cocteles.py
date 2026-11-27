import pandas as pd
import networkx as nx
from itertools import combinations

# 1. CARGA DEL DATASET
ruta = r"C:\Users\nerea\Desktop\COCTEL\mr-boston-flattened.csv"
df = pd.read_csv(ruta)

print("Dimensiones del dataset:", df.shape)
print("Columnas disponibles:", df.columns.tolist())

# 2. EXTRACCIÓN Y LIMPIEZA DE INGREDIENTES POR CÓCTEL
# Detectamos automáticamente las columnas de ingredientes (ingredient-1, ingredient-2, ...)
cols_ing = [c for c in df.columns if "ingredient" in c.lower()]
print("Columnas de ingredientes detectadas:", cols_ing)

# Ingredientes decorativos o gratuitos que distorsionan la similitud de barra
excluir = {
    "ice", "crushed ice", "water", "cold water", "hot water", "boiling water",
    "sugar", "superfine sugar", "powdered sugar", "salt",
    "lemon twist", "orange twist", "lime twist", "cherry", "maraschino cherry",
    "lemon wedge", "lime wedge", "orange slice", "lemon slice", "mint sprig"
}

recetas = {}

for _, fila in df.iterrows():
    nombre = str(fila["name"]).strip()
    ingredientes_limpios = set()
    
    for col in cols_ing:
        val = fila[col]
        if pd.notna(val):
            ing = str(val).strip().lower()
            if ing and ing not in excluir:
                ingredientes_limpios.add(ing)
                
    # Nos quedamos solo con cócteles que tengan al menos 2 ingredientes reales
    if len(ingredientes_limpios) >= 2:
        recetas[nombre] = ingredientes_limpios

print(f"\nCócteles válidos tras limpieza: {len(recetas)}")

# 3. CONSTRUCCIÓN DEL GRAFO G = (V, E, delta)
# Nodos: cócteles | Aristas: comparten al menos 'min_compartidos' ingredientes
# Peso 'weight': distancia de Jaccard = 1 - |A ∩ B| / |A ∪ B|
# Peso 'similitud': similitud de Jaccard = |A ∩ B| / |A ∪ B| (útil para Louvain)

G = nx.Graph()
min_compartidos = 2  # Subir a 2 evita un grafo demasiado denso (puedes probar con 1)

for coctel, ings in recetas.items():
    G.add_node(coctel, ingredientes=ings, num_ingredientes=len(ings))

nombres = list(recetas.keys())

for u, v in combinations(nombres, 2):
    ing_u = recetas[u]
    ing_v = recetas[v]
    interseccion = len(ing_u & ing_v)
    
    if interseccion >= min_compartidos:
        union = len(ing_u | ing_v)
        similitud = interseccion / union
        distancia = 1.0 - similitud
        G.add_edge(u, v, weight=distancia, similitud=similitud, compartidos=interseccion)

# Eliminamos nodos aislados (cócteles que no comparten ingredientes con ningún otro)
aislados = list(nx.isolates(G))
G.remove_nodes_from(aislados)

# 4. RESUMEN DEL GRAFO CONSTRUIDO
print("\n--- RESUMEN DEL GRAFO ---")
print(f"Nodos (cócteles conectados): {G.number_of_nodes()}")
print(f"Aristas: {G.number_of_edges()}")
print(f"Nodos aislados eliminados: {len(aislados)}")
print(f"Densidad del grafo: {nx.density(G):.4f}")
print(f"Componentes conexas: {nx.number_connected_components(G)}")

# Mostrar un ejemplo de arista
if G.number_of_edges() > 0:
    u, v, datos = next(iter(G.edges(data=True)))
    print(f"\nEjemplo de arista: '{u}' <--> '{v}'")
    print(f"  Distancia Jaccard: {datos['weight']:.3f} | Compartidos: {datos['compartidos']}")


# ==============================================================================
# FASE 1: MST (KRUSKAL), CLUSTERING Y AUDITORÍA CON LOUVAIN
# ==============================================================================

# 1. Extraer la componente conexa gigante para garantizar conectividad
componentes = sorted(nx.connected_components(G), key=len, reverse=True)
nodos_gigante = componentes[0]
G_gc = G.subgraph(nodos_gigante).copy()

print("\n--- COMPONENTE CONEXA GIGANTE ---")
print(f"Nodos en la componente gigante: {G_gc.number_of_nodes()} de {G.number_of_nodes()}")
print(f"Aristas en la componente gigante: {G_gc.number_of_edges()}")
print(f"Tamaños de las otras 16 componentes descartadas: {[len(c) for c in componentes[1:]]}")

# 2. Árbol Soporte de Mínimo Peso (MST) con el algoritmo de Kruskal
T = nx.minimum_spanning_tree(G_gc, weight="weight", algorithm="kruskal")
peso_total_mst = T.size(weight="weight")

print("\n--- ÁRBOL SOPORTE DE MÍNIMO PESO (MST - KRUSKAL) ---")
print(f"Número de aristas en el MST (n - 1): {T.number_of_edges()}")
print(f"Peso total acumulado del MST: {peso_total_mst:.4f}")

# 3. Clustering basado en MST: cortar las K - 1 aristas más pesadas
K = 8  # Puedes ajustar K según cuántas familias quieras explorar
aristas_ordenadas = sorted(T.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)
aristas_cortadas = aristas_ordenadas[:K - 1]

T_cut = T.copy()
for u, v, _ in aristas_cortadas:
    T_cut.remove_edge(u, v)

clusters_mst = sorted(nx.connected_components(T_cut), key=len, reverse=True)

print(f"\n--- CLUSTERING MST (K = {K} familias) ---")
print(f"Pesos de las {K - 1} aristas cortadas: {[round(d['weight'], 3) for _, _, d in aristas_cortadas]}")
for i, cl in enumerate(clusters_mst, 1):
    botellas = set().union(*(recetas[c] for c in cl))
    ratio = len(cl) / len(botellas)
    print(f"  Familia MST {i:2d}: {len(cl):3d} cócteles | {len(botellas):3d} botellas | Ratio cócteles/botella: {ratio:.2f}")

# 4. AUDITORÍA CRÍTICA (EXTRA): Detección de comunidades con Louvain
# Usamos 'similitud' (cuanto mayor, más parecidos) en lugar de distancia
comunidades_louvain = nx.community.louvain_communities(G_gc, weight="similitud", seed=42)
comunidades_louvain = sorted(comunidades_louvain, key=len, reverse=True)
modularidad_louvain = nx.community.modularity(G_gc, comunidades_louvain, weight="similitud")
modularidad_mst = nx.community.modularity(G_gc, clusters_mst, weight="similitud")

print("\n--- LOUVAIN ---")
print(f"Comunidades detectadas por Louvain: {len(comunidades_louvain)}")
print(f"Modularidad Q (Louvain): {modularidad_louvain:.4f}")
print(f"Modularidad Q (MST K={K}): {modularidad_mst:.4f}")

for i, com in enumerate(comunidades_louvain, 1):
    botellas = set().union(*(recetas[c] for c in com))
    ratio = len(com) / len(botellas)
    ejemplos = list(com)[:3]
    print(f"  Comunidad Louvain {i:2d}: {len(com):3d} cócteles | {len(botellas):3d} botellas | Ratio: {ratio:.2f} | Ej: {ejemplos}")


    import re
from fractions import Fraction

# ==============================================================================
# FASE 2: CAPACIDAD DE SERVICIO (CAP. 8 - FLUJO MÁXIMO Y CORTE MÍNIMO)
# ==============================================================================

# 1. Función auxiliar para convertir medidas reales del CSV (ej. "1 1/2 oz") a onzas
def parsear_onzas(medida):
    if pd.isna(medida):
        return 1.5
    texto = str(medida).lower().strip()
    if "oz" not in texto:
        return 1.5  # Dosis estándar por defecto si viene en dashes/splashes
    num_str = texto.split("oz")[0].strip()
    try:
        partes = num_str.split()
        total = sum(float(Fraction(p)) for p in partes)
        return total if total > 0 else 1.5
    except Exception:
        return 1.5

# Extraemos la dosis media real de cada ingrediente desde el dataset original
cols_med = [c for c in df.columns if "measur" in c.lower()]
dosis_ingrediente = {}

for _, fila in df.iterrows():
    for c_ing, c_med in zip(cols_ing, cols_med):
        if pd.notna(fila[c_ing]):
            ing = str(fila[c_ing]).strip().lower()
            if ing and ing not in excluir:
                oz = parsear_onzas(fila[c_med])
                dosis_ingrediente.setdefault(ing, []).append(oz)

dosis_media = {k: sum(v) / len(v) for k, v in dosis_ingrediente.items()}

# 2. Selección de la carta reducida R a partir de la Comunidad Louvain 4 (ratio 1.68)
comunidad_elegida = comunidades_louvain[3]  # Índice 3 = Comunidad 4 (clásicos de ginebra)
subgrafo_com = G_gc.subgraph(comunidad_elegida)

# Elegimos los 15 cócteles más centrales (mayor grado interno) para una carta realista
carta_reducida = sorted(subgrafo_com.degree(), key=lambda x: x[1], reverse=True)[:15]
carta_reducida = [nombre for nombre, _ in carta_reducida]

# Identificamos el destilado/ingrediente base principal de cada cóctel de la carta
# (el ingrediente de la receta con mayor dosis en onzas, que gobierna el consumo de botella)
base_por_coctel = {}
botellas_barra = set()

for coctel in carta_reducida:
    ings = recetas[coctel]
    base = max(ings, key=lambda x: dosis_media.get(x, 1.0))
    base_por_coctel[coctel] = base
    botellas_barra.add(base)

print("\n--- CARTA REDUCIDA SELECCIONADA (15 CÓCTELES) ---")
for c in carta_reducida:
    print(f"  - {c:30s} | Base principal: {base_por_coctel[c]} ({dosis_media.get(base_por_coctel[c], 1.5):.2f} oz)")

# 3. Construcción de la red de transporte dirigida G' = (V', U', c)
# Fuente 's' -> Botellas base 'B' -> Cócteles de la carta 'R' -> Sumidero 't'
# Stock realista de evento: 2 botellas de 750 ml (50.72 oz) por cada referencia base
STOCK_OZ_POR_BOTELLA = 50.72

G_flujo = nx.DiGraph()

for b in botellas_barra:
    dosis = dosis_media.get(b, 1.5)
    cap_dosis = int(STOCK_OZ_POR_BOTELLA // dosis)  # Capacidad entera (propiedad TUM)
    G_flujo.add_edge("s", f"BOT:{b}", capacity=cap_dosis)

for coctel in carta_reducida:
    b = base_por_coctel[coctel]
    # Capacidad alta (infinita en la práctica) entre botella y cóctel compatible
    G_flujo.add_edge(f"BOT:{b}", f"COC:{coctel}", capacity=9999)
    # Demanda máxima estimada de cada cóctel durante la noche (ej. 14 copas)
    G_flujo.add_edge(f"COC:{coctel}", "t", capacity=14)

# 4. Resolución exacta: Flujo Máximo y Corte Mínimo (Edmonds-Karp)
flujo_max, flujo_dict = nx.maximum_flow(G_flujo, "s", "t", flow_func=nx.algorithms.flow.edmonds_karp)
val_corte, (N_etiquetados, N_no_etiquetados) = nx.minimum_cut(G_flujo, "s", "t")

# Identificamos los arcos exactos del corte mínimo w+(N)
arcos_corte_min = [
    (u, v, G_flujo[u][v]["capacity"])
    for u in N_etiquetados
    for v in G_flujo.successors(u)
    if v in N_no_etiquetados
]

print("\n--- RESULTADOS FASE 2: FLUJO MÁXIMO Y CORTE MÍNIMO ---")
print(f"Flujo máximo f0* (copas totales servibles en el evento): {flujo_max}")
print(f"Capacidad del corte mínimo C(w+(N)): {val_corte}")
print("\nArcos saturados en el Corte Mínimo w+(N) (Cuellos de botella reales):")
botellas_cuello = []
for u, v, cap in arcos_corte_min:
    print(f"  {u} ---> {v}  (Capacidad saturada = {cap} copas)")
    if u == "s" and v.startswith("BOT:"):
        botellas_cuello.append(v.replace("BOT:", ""))

print("\nReparto de producción óptima por botella:")
for b in sorted(botellas_barra):
    usado = flujo_dict["s"][f"BOT:{b}"]
    cap = G_flujo["s"][f"BOT:{b}"]["capacity"]
    print(f"  {b:25s}: {usado:2d} / {cap:2d} dosis utilizadas")


# ==============================================================================
# FASE 3 (EXTRA): PLAN B DE BARRA Y CARTA 0,0 % (EQUIVALENCIA ESTRUCTURAL)
# ==============================================================================

# 1. Grafo de co-ocurrencia de ingredientes G_ing = (V_ing, E_ing) sobre todo el recetario
G_ing = nx.Graph()
for ings in recetas.values():
    for i, j in combinations(ings, 2):
        if G_ing.has_edge(i, j):
            G_ing[i][j]["weight"] += 1
        else:
            G_ing.add_edge(i, j, weight=1)

def similitud_jaccard_segundo_orden(grafo, u, v):
    vecinos_u = set(grafo.neighbors(u))
    vecinos_v = set(grafo.neighbors(v))
    union = vecinos_u | vecinos_v
    if not union:
        return 0.0
    return len(vecinos_u & vecinos_v) / len(union)

# Tomamos como ejemplo la botella más crítica del corte mínimo (o la primera disponible)
ingrediente_agotado = botellas_cuello[0] if botellas_cuello else list(botellas_barra)[0]

# Caso A: Plan B en tiempo real (buscar sustituto entre TODAS las botellas del recetario o de barra)
candidatos_plan_b = [
    v for v in G_ing.nodes()
    if v != ingrediente_agotado and G_ing.degree(v) >= 5
]
ranking_plan_b = sorted(
    [(v, similitud_jaccard_segundo_orden(G_ing, ingrediente_agotado, v)) for v in candidatos_plan_b],
    key=lambda x: x[1],
    reverse=True
)[:5]

# Caso B: Adaptación Mocktail 0,0 % (buscar sustituto no alcohólico)
palabras_sin_alcohol = ("juice", "syrup", "soda", "tonic", "ginger ale", "cola", "milk", "cream", "tea", "coffee", "grenadine")
candidatos_00 = [
    v for v in G_ing.nodes()
    if v != ingrediente_agotado and any(p in v for p in palabras_sin_alcohol)
]
ranking_00 = sorted(
    [(v, similitud_jaccard_segundo_orden(G_ing, ingrediente_agotado, v)) for v in candidatos_00],
    key=lambda x: x[1],
    reverse=True
)[:5]

print(f"\n--- FASE 3: EQUIVALENCIA ESTRUCTURAL PARA '{ingrediente_agotado.upper()}' ---")
print("1) Top 5 sustitutos funcionales (Plan B si se agota la botella):")
for cand, sim in ranking_plan_b:
    print(f"  - {cand:28s} | Similitud Jaccard 2º orden S(g,v) = {sim:.4f}")

print("\n2) Top 5 sustitutos sin alcohol (Versión Mocktail 0,0 %):")
for cand, sim in ranking_00:
    print(f"  - {cand:28s} | Similitud Jaccard 2º orden S(g,v) = {sim:.4f}")

import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

carpeta_salida = r"C:\Users\nerea\Desktop\COCTEL"

# 1. Posiciones del grafo original antes del MST
# (Si ya calculaste pos_mst, puedes cambiar la línea por pos_orig = pos_mst para comparar ambos en el mismo plano)
pos_orig = nx.spring_layout(G_gc, weight="similitud", seed=42, k=0.15, iterations=40)

# 2. Separar las aristas de mayor peso (ej. Top 50 con mayor distancia de Jaccard)
TOP_N = 50  # Puedes subir o bajar este número según cuánto quieras resaltar
aristas_por_peso = sorted(G_gc.edges(data=True), key=lambda x: x[2]["weight"], reverse=True)

aristas_pesadas = [(u, v) for u, v, _ in aristas_por_peso[:TOP_N]]
aristas_resto = [(u, v) for u, v, _ in aristas_por_peso[TOP_N:]]
umbral_peso = aristas_por_peso[TOP_N - 1][2]["weight"]

# 3. Dibujar el grafo
plt.figure(figsize=(12, 9))

# Aristas normales muy tenues para ver la densidad sin tapar nada
nx.draw_networkx_edges(
    G_gc, pos_orig, edgelist=aristas_resto,
    edge_color="#94a3b8", width=0.3, alpha=0.05
)

# Aristas de mayor peso resaltadas en rojo
nx.draw_networkx_edges(
    G_gc, pos_orig, edgelist=aristas_pesadas,
    edge_color="#dc2626", width=1.6, alpha=0.85
)

# Nodos (cócteles)
nx.draw_networkx_nodes(
    G_gc, pos_orig, node_size=18, node_color="#1d4ed8", alpha=0.85
)

# Leyenda y título
leyenda = [
    mpatches.Patch(color="#dc2626", label=f"Top {TOP_N} aristas de mayor peso (δ ≥ {umbral_peso:.3f})"),
    mpatches.Patch(color="#94a3b8", label=f"Resto de aristas ({len(aristas_resto)})"),
    mpatches.Patch(color="#1d4ed8", label=f"Cócteles ({G_gc.number_of_nodes()} nodos)")
]
plt.legend(handles=leyenda, loc="lower right", fontsize=9, frameon=True)
plt.title(
    f"Grafo original G_gc antes del MST ({G_gc.number_of_nodes()} nodos, {G_gc.number_of_edges()} aristas)\n"
    f"Resaltadas las {TOP_N} aristas con mayor distancia de Jaccard",
    fontsize=12, fontweight="bold"
)
plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(carpeta_salida, "fig0_grafo_antes_mst.png"), dpi=300, bbox_inches="tight")
plt.show()