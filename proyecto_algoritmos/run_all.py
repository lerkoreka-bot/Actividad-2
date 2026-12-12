import os
import sys
import time
import resource
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcs_experiments import run_actividad1_experiments
from drone_routing_utils import generate_drone_instance, calculate_hypervolume_2d, calculate_spacing_diversity
from exact_bb.lcs_bb import ExactBranchAndBound
from geo_heuristic.lcs_geo import GeometricHeuristic
from metaheuristic.lcs_nsga2 import NSGA2DroneSolver

def run_actividad2_experiments():
    print("\n=====================================================================================")
    print("                      ACTIVIDAD 2: EVALUACIÓN DE RUTAS DE DRONES                     ")
    print("=====================================================================================")

    instances_dir = os.path.join(os.path.dirname(__file__), "instances")
    os.makedirs(instances_dir, exist_ok=True)

    n_values = [10, 15, 20, 25]
    results = {
        "N": n_values,
        "time_bb": [], "time_geo": [], "time_nsga": [],
        "mem_bb": [], "mem_geo": [], "mem_nsga": [],
        "hv_bb": [], "hv_geo": [], "hv_nsga": [],
        "div_bb": [], "div_geo": [], "div_nsga": []
    }

    ref_point = (1000.0, 1000.0)

    for N in n_values:
        inst_data = generate_drone_instance(N)
        inst_file = os.path.join(instances_dir, f"instance_N{N}.json")
        with open(inst_file, "w") as f:
            json.dump(inst_data, f, indent=2)

        # 1. Exact Branch & Bound
        bb_solver = ExactBranchAndBound(inst_data)
        t_start = time.time()
        start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for _ in range(5):
            pf_bb = bb_solver.solve()
        t_bb = ((time.time() - t_start) / 5.0) * 1000.0
        end_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results["time_bb"].append(max(0.1, t_bb))
        results["mem_bb"].append((end_mem) / 1024.0)
        results["hv_bb"].append(calculate_hypervolume_2d(pf_bb, ref_point))
        results["div_bb"].append(calculate_spacing_diversity(pf_bb))

        # 2. Geometric Heuristic
        geo_solver = GeometricHeuristic(inst_data)
        t_start = time.time()
        start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for _ in range(5):
            pf_geo = geo_solver.solve()
        t_geo = ((time.time() - t_start) / 5.0) * 1000.0
        end_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results["time_geo"].append(max(0.1, t_geo))
        results["mem_geo"].append((end_mem) / 1024.0)
        results["hv_geo"].append(calculate_hypervolume_2d(pf_geo, ref_point))
        results["div_geo"].append(calculate_spacing_diversity(pf_geo))

        # 3. Metaheuristic NSGA-II
        nsga_solver = NSGA2DroneSolver(inst_data)
        t_start = time.time()
        start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for _ in range(5):
            pf_nsga = nsga_solver.solve()
        t_nsga = ((time.time() - t_start) / 5.0) * 1000.0
        end_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results["time_nsga"].append(max(0.1, t_nsga))
        results["mem_nsga"].append((end_mem) / 1024.0)
        results["hv_nsga"].append(calculate_hypervolume_2d(pf_nsga, ref_point))
        results["div_nsga"].append(calculate_spacing_diversity(pf_nsga))

        print(f"N={N:<2} | B&B Time: {t_bb:.1f}ms | Geo Time: {t_geo:.1f}ms | NSGA-II Time: {t_nsga:.1f}ms")

    json_path = os.path.join(os.path.dirname(__file__), "actividad2_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    plt.figure(figsize=(8, 5))
    plt.plot(n_values, results["time_bb"], "o-", label="Exact B&B", linewidth=2)
    plt.plot(n_values, results["time_geo"], "s-", label="Heurística Geométrica", linewidth=2)
    plt.plot(n_values, results["time_nsga"], "^-", label="NSGA-II (Metaheurística)", linewidth=2)
    plt.yscale("log")
    plt.title("Tiempo de Ejecución CPU vs N Destinos (Escala Logarítmica)")
    plt.xlabel("Número de Destinos (N)")
    plt.ylabel("Tiempo CPU (ms) [Log]")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "grafica_tiempo_ejecucion.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(n_values, results["hv_bb"], "o-", label="Exact B&B", linewidth=2)
    plt.plot(n_values, results["hv_geo"], "s-", label="Heurística Geométrica", linewidth=2)
    plt.plot(n_values, results["hv_nsga"], "^-", label="NSGA-II (Metaheurística)", linewidth=2)
    plt.title("Hipervolumen Dominado vs N Destinos")
    plt.xlabel("Número de Destinos (N)")
    plt.ylabel("Hipervolumen (HV)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "grafica_hipervolumen.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(n_values, results["div_bb"], "o-", label="Exact B&B", linewidth=2)
    plt.plot(n_values, results["div_geo"], "s-", label="Heurística Geométrica", linewidth=2)
    plt.plot(n_values, results["div_nsga"], "^-", label="NSGA-II (Metaheurística)", linewidth=2)
    plt.title("Diversidad / Espaciamiento de la Frontera Pareto vs N Destinos")
    plt.xlabel("Número de Destinos (N)")
    plt.ylabel("Indicador de Espaciamiento")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "grafica_diversidad.png"))
    plt.close()

    print("Gráficas y resultados JSON generados exitosamente.")

if __name__ == "__main__":
    run_actividad1_experiments()
    run_actividad2_experiments()
