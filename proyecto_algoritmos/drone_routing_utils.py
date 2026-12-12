import math
import random
from typing import List, Tuple, Dict, Any

Point = Tuple[float, float]

def orientation(p: Point, q: Point, r: Point) -> int:
    """0 -> Colineal, 1 -> Horario (CW), 2 -> Antihorario (CCW)."""
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if abs(val) < 1e-9:
        return 0
    return 1 if val > 0 else 2

def on_segment(p: Point, q: Point, r: Point) -> bool:
    return (q[0] <= max(p[0], r[0]) and q[0] >= min(p[0], r[0]) and
            q[1] <= max(p[1], r[1]) and q[1] >= min(p[1], r[1]))

def segments_intersect(p1: Point, q1: Point, p2: Point, q2: Point) -> bool:
    """Test de intersección de dos segmentos 2D (Tema 7)."""
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and on_segment(p1, p2, q1): return True
    if o2 == 0 and on_segment(p1, q2, q1): return True
    if o3 == 0 and on_segment(p2, p1, q2): return True
    if o4 == 0 and on_segment(p2, q1, q2): return True

    return False

def edge_intersects_polygon(p1: Point, p2: Point, polygon: List[Point]) -> bool:
    """Comprueba si el segmento p1p2 atraviesa algún borde del polígono restringido."""
    num_v = len(polygon)
    for i in range(num_v):
        q1 = polygon[i]
        q2 = polygon[(i + 1) % num_v]
        if segments_intersect(p1, p2, q1, q2):
            return True
    return False

def dominates(sol_a: List[float], sol_b: List[float]) -> bool:
    """Comprueba si sol_a domina a sol_b (para minimización)."""
    return all(a <= b for a, b in zip(sol_a, sol_b)) and any(a < b for a, b in zip(sol_a, sol_b))

def extract_pareto_front(solutions: List[List[float]]) -> List[List[float]]:
    """Filtra y devuelve solo los vectores objetivo no dominados."""
    pareto = []
    for i, sol_a in enumerate(solutions):
        is_dominated = False
        for j, sol_b in enumerate(solutions):
            if i != j and dominates(sol_b, sol_a):
                is_dominated = True
                break
        if not is_dominated and sol_a not in pareto:
            pareto.append(sol_a)
    return pareto

def calculate_hypervolume_2d(pareto_front: List[List[float]], ref_point: Tuple[float, float]) -> float:
    """Calcula el Hipervolumen acotado respecto al punto de referencia."""
    valid_pts = [p for p in pareto_front if p[0] <= ref_point[0] and p[1] <= ref_point[1]]
    if not valid_pts:
        return 0.0

    sorted_pts = sorted(valid_pts, key=lambda p: p[0])
    hypervolume = 0.0
    current_y = ref_point[1]

    for p in sorted_pts:
        x, y = p[0], p[1]
        if y < current_y:
            hypervolume += (ref_point[0] - x) * (current_y - y)
            current_y = y

    return hypervolume

def calculate_spacing_diversity(pareto_front: List[List[float]]) -> float:
    """Calcula el indicador de Espaciamiento / Diversidad entre soluciones de Pareto."""
    if len(pareto_front) <= 1:
        return 0.0

    sorted_pts = sorted(pareto_front, key=lambda p: p[0])
    distances = [
        math.sqrt((sorted_pts[i][0] - sorted_pts[i+1][0])**2 + (sorted_pts[i][1] - sorted_pts[i+1][1])**2)
        for i in range(len(sorted_pts) - 1)
    ]

    if not distances:
        return 0.0

    mean_d = sum(distances) / len(distances)
    return math.sqrt(sum((d - mean_d)**2 for d in distances) / len(distances))

def generate_drone_instance(n_destinations: int, n_recharge: int = 3, n_nofly: int = 3, grid_size: float = 100.0) -> Dict[str, Any]:
    """Genera una instancia de mapa en formato JSON."""
    random.seed(42 + n_destinations)

    hub = {"id": 0, "type": "hub", "x": grid_size / 2.0, "y": grid_size / 2.0}
    destinations = [
        {"id": i, "type": "destination", "x": round(random.uniform(5, grid_size - 5), 2), "y": round(random.uniform(5, grid_size - 5), 2)}
        for i in range(1, n_destinations + 1)
    ]
    recharge_stations = [
        {"id": i, "type": "recharge", "x": round(random.uniform(10, grid_size - 10), 2), "y": round(random.uniform(10, grid_size - 10), 2)}
        for i in range(n_destinations + 1, n_destinations + 1 + n_recharge)
    ]

    nofly_zones = []
    for k in range(n_nofly):
        cx, cy, r = random.uniform(20, grid_size - 20), random.uniform(20, grid_size - 20), random.uniform(6, 12)
        polygon = [
            [round(cx - r, 2), round(cy - r, 2)],
            [round(cx + r, 2), round(cy - r, 2)],
            [round(cx + r, 2), round(cy + r, 2)],
            [round(cx - r, 2), round(cy + r, 2)]
        ]
        nofly_zones.append({"id": k + 1, "vertices": polygon})

    return {
        "metadata": {"n_destinations": n_destinations, "n_recharge": n_recharge, "n_nofly_zones": n_nofly, "max_battery_capacity": 150.0},
        "nodes": [hub] + destinations + recharge_stations,
        "nofly_zones": nofly_zones
    }
