import math
import random
from typing import Dict, Any, List, Tuple
from drone_routing_utils import edge_intersects_polygon, extract_pareto_front, dominates

class NSGA2DroneSolver:
    """Algoritmo Genético Multiobjetivo NSGA-II."""
    def __init__(self, instance_data: Dict[str, Any], pop_size: int = 30, generations: int = 40):
        self.instance = instance_data
        self.pop_size = pop_size
        self.generations = generations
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

    def evaluate_chromosome(self, chrom: List[int]) -> List[float]:
        curr = 0
        d_acc, r_acc, rech_acc = 0.0, 0.0, 0
        batt = self.max_battery

        for next_node in chrom:
            if not self.is_valid_edge(curr, next_node):
                d_acc += 200.0
                r_acc += 200.0
                continue

            d_step, r_step, c_step = self.get_edge_cost(curr, next_node)
            if batt < c_step:
                d_acc += 50.0
                rech_acc += 1
                batt = self.max_battery

            d_acc += d_step
            r_acc += r_step
            batt -= c_step
            curr = next_node

        if self.is_valid_edge(curr, 0):
            d_back, r_back, _ = self.get_edge_cost(curr, 0)
            d_acc += d_back
            r_acc += r_back

        return [round(d_acc, 2), round(r_acc, 2), rech_acc]

    def solve(self) -> List[List[float]]:
        population = [random.sample(self.destinations, len(self.destinations)) for _ in range(self.pop_size)]

        for gen in range(self.generations):
            scores = [self.evaluate_chromosome(ind) for ind in population]

            offspring = []
            for _ in range(self.pop_size):
                parent1, parent2 = random.sample(population, 2)
                cut1, cut2 = sorted(random.sample(range(len(self.destinations)), 2)) if len(self.destinations) >= 2 else (0, 0)
                child = [-1] * len(self.destinations)
                child[cut1:cut2] = parent1[cut1:cut2]
                fill_p = [g for g in parent2 if g not in child]
                idx = 0
                for k in range(len(child)):
                    if child[k] == -1:
                        child[k] = fill_p[idx]
                        idx += 1

                if random.random() < 0.2 and len(self.destinations) >= 2:
                    idx1, idx2 = random.sample(range(len(self.destinations)), 2)
                    child[idx1], child[idx2] = child[idx2], child[idx1]

                offspring.append(child)

            population = offspring

        final_scores = [self.evaluate_chromosome(ind) for ind in population]
        return extract_pareto_front(final_scores)
