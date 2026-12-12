from concurrent.futures import process
import time
import os
import psutil
import random
from typing import List, Tuple

def lcs_recursive(X: str, Y: str, m: int, n: int) -> int:
    """Versión A: Recursiva directa sin memorización - O(2^(m+n))."""
    if m == 0 or n == 0:
        return 0
    if X[m - 1] == Y[n - 1]:
        return 1 + lcs_recursive(X, Y, m - 1, n - 1)
    else:
        return max(lcs_recursive(X, Y, m, n - 1), lcs_recursive(X, Y, m - 1, n))

def lcs_dp(X: str, Y: str) -> Tuple[int, str]:
    """Versión C: Programación Dinámica Tabular - O(m*n) tiempo y memoria."""
    m, n = len(X), len(Y)
    L = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if X[i - 1] == Y[j - 1]:
                L[i][j] = L[i - 1][j - 1] + 1
            else:
                L[i][j] = max(L[i - 1][j], L[i][j - 1])

    index = L[m][n]
    lcs_chars = [""] * index
    i, j = m, n
    while i > 0 and j > 0:
        if X[i - 1] == Y[j - 1]:
            lcs_chars[index - 1] = X[i - 1]
            i -= 1
            j -= 1
            index -= 1
        elif L[i - 1][j] > L[i][j - 1]:
            i -= 1
        else:
            j -= 1

    return L[m][n], "".join(lcs_chars)

def lcs_length_row(X: str, Y: str) -> List[int]:
    """Función auxiliar para Hirschberg: calcula la última fila de la tabla DP."""
    m, n = len(X), len(Y)
    row = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = list(row)
        for j in range(1, n + 1):
            if X[i - 1] == Y[j - 1]:
                row[j] = prev[j - 1] + 1
            else:
                row[j] = max(row[j - 1], prev[j])
    return row

def lcs_hirschberg(X: str, Y: str) -> str:
    """Versión B: Divide y Conquista de Hirschberg - O(m*n) tiempo, O(min(m,n)) espacio."""
    m, n = len(X), len(Y)
    if m == 0:
        return ""
    if m == 1:
        return X[0] if X[0] in Y else ""

    i = m // 2
    X_head, X_tail = X[:i], X[i:]

    L1 = lcs_length_row(X_head, Y)
    L2 = lcs_length_row(X_tail[::-1], Y[::-1])

    max_val = -1
    k_opt = 0
    for j in range(n + 1):
        val = L1[j] + L2[n - j]
        if val > max_val:
            max_val = val
            k_opt = j

    return lcs_hirschberg(X_head, Y[:k_opt]) + lcs_hirschberg(X_tail, Y[k_opt:])

def run_actividad1_experiments():
    
    print("=" * 85)
    print("ACTIVIDAD 1: EXPERIMENTOS COMPARATIVOS LCS".center(85))
    print("=" * 85)

    alphabet = ["A", "C", "G", "T"]
    lengths = [15, 100, 500, 1000, 2000]

    random.seed(42)

    # Proceso actual para medir memoria
    process = psutil.Process(os.getpid())

    print(
        f"{'Instancia':<15} | "
        f"{'Algoritmo':<24} | "
        f"{'Tiempo CPU (ms)':<15} | "
        f"{'Memoria (MB)':<12} | "
        f"Resultado"
    )

    print("-" * 100)

    for L_len in lengths:

        X = "".join(random.choices(alphabet, k=L_len))
        Y = "".join(random.choices(alphabet, k=L_len))

        label = f"n,m={L_len}"

        # ==========================================
        # VERSION A: RECURSIVA
        # ==========================================

        if L_len <= 15:

            start_mem = process.memory_info().rss
            t0 = time.process_time()

            res_len = lcs_recursive(X, Y, L_len, L_len)

            t1 = time.process_time()
            end_mem = process.memory_info().rss

            mem_mb = max(
                0,
                (end_mem - start_mem) / (1024 * 1024)
            )

            print(
                f"{label:<15} | "
                f"{'Versión A (Recursiva)':<24} | "
                f"{(t1 - t0)*1000.0:<15.3f} | "
                f"{mem_mb:<12.4f} | "
                f"LCS len={res_len}"
            )

        else:

            print(
                f"{label:<15} | "
                f"{'Versión A (Recursiva)':<24} | "
                f"{'N/A (Exponencial)':<15} | "
                f"{'N/A':<12} | "
                f"Omitido (>25 sim)"
            )

        # ==========================================
        # VERSION C: PROGRAMACION DINAMICA
        # ==========================================

        start_mem = process.memory_info().rss
        t0 = time.process_time()

        length_c, seq_c = lcs_dp(X, Y)

        t1 = time.process_time()
        end_mem = process.memory_info().rss

        mem_c = max(
            0,
            (end_mem - start_mem) / (1024 * 1024)
        )

        print(
            f"{label:<15} | "
            f"{'Versión C (DP Tabular)':<24} | "
            f"{(t1 - t0)*1000.0:<15.3f} | "
            f"{mem_c:<12.4f} | "
            f"LCS len={length_c}"
        )

        # ==========================================
        # VERSION B: HIRSCHBERG
        # ==========================================

        start_mem = process.memory_info().rss
        t0 = time.process_time()

        seq_b = lcs_hirschberg(X, Y)

        t1 = time.process_time()
        end_mem = process.memory_info().rss

        mem_b = max(
            0,
            (end_mem - start_mem) / (1024 * 1024)
        )

        print(
            f"{label:<15} | "
            f"{'Versión B (Hirschberg)':<24} | "
            f"{(t1 - t0)*1000.0:<15.3f} | "
            f"{mem_b:<12.4f} | "
            f"LCS len={len(seq_b)}"
        )

        print("-" * 100)

if __name__ == "__main__":
    run_actividad1_experiments()
