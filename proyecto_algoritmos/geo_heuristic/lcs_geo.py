import math
from typing import Dict, Any, List, Tuple
from drone_routing_utils import edge_intersects_polygon

class GeometricHeuristic:
    """Heurística Voraz Geométrica basadas en Vecino Más Cercano y desvío por Batería."""
    def __init__(self, instance_data: Dict[str, Any]):
        self.instance = instance_data
        self.nodes = {n["id"]: (n["x"], n["y"], n["type"]) for n in instance_data["nodes"]}
        self.destinations = [n["id"] for n in instance_data["nodes"] if n["type"] == "destination"]
        self.recharge_nodes = [n["id"] for n in instance_data["nodes"] if n["type"] == "recharge"]
        self.nofly_polygons = [[(p[0], p[1]) for p in zone["vertices"]] for zone in instance_data["nofly_zones"]]
        self.max_battery = instance_data["metadata"]["max_battery_capacity"]

    def is_valid_edge(self, u: int, v: int) -> bool:
        p1 = (self.nodes[u][0], self.nodes[u][1])
        p2 = (self.nodes[v][0], self.nodes[v][1])
        for poly in self.nofly_polygons:
            if edge_intersects_polygon(p1, p2, poly):
                return False
        return True

    def get_edge_cost(self, u: int, v: int) -> Tuple[float, float, float]:
        p1, p2 = self.nodes[u], self.nodes[v]
        dist = math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
        risk = dist * (1.2 if (p1[0] + p2[0]) / 2.0 > 50.0 else 0.8)
        consumption = dist * 1.0
        return dist, risk, consumption

    def solve(self, alpha: float = 0.5) -> List[List[float]]:
        curr = 0
        unvisited = set(self.destinations)
        d_acc, r_acc, rech_acc = 0.0, 0.0, 0
        batt = self.max_battery

        while unvisited:
            best_node = None
            best_score = float('inf')

            for candidate in unvisited:
                if not self.is_valid_edge(curr, candidate):
                    continue
                d, r, c = self.get_edge_cost(curr, candidate)
                score = alpha * d + (1.0 - alpha) * r

                if batt >= c:
                    if score < best_score:
                        best_score = score
                        best_node = candidate

            if best_node is None:
                recharge_best = None
                r_dist = float('inf')
                for r_node in self.recharge_nodes:
                    if self.is_valid_edge(curr, r_node):
                        d, r, c = self.get_edge_cost(curr, r_node)
                        if batt >= c and d < r_dist:
                            r_dist = d
                            recharge_best = r_node
                if recharge_best is not None:
                    d_r, r_r, c_r = self.get_edge_cost(curr, recharge_best)
                    curr = recharge_best
                    d_acc += d_r
                    r_acc += r_r
                    batt = self.max_battery
                    rech_acc += 1
                    continue
                else:
                    break
            else:
                d_step, r_step, c_step = self.get_edge_cost(curr, best_node)
                d_acc += d_step
                r_acc += r_step
                batt -= c_step
                curr = best_node
                unvisited.remove(best_node)

        if self.is_valid_edge(curr, 0):
            d_back, r_back, _ = self.get_edge_cost(curr, 0)
            d_acc += d_back
            r_acc += r_back

        return [[d_acc, r_acc, rech_acc]]
