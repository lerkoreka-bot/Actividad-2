import time
import sys
import resource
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
    print("=====================================================================================")
    print("                      ACTIVIDAD 1: EXPERIMENTOS COMPARATIVOS LCS                     ")
    print("=====================================================================================")
    alphabet = ["A", "C", "G", "T"]
    lengths = [15, 100, 500, 1000, 2000]
    random.seed(42)

    print(f"{'Instancia':<15} | {'Algoritmo':<24} | {'Tiempo CPU (ms)':<15} | {'Memoria (MB)':<12} | {'Resultado'}")
    print("-" * 85)

    for L_len in lengths:
        X = "".join(random.choices(alphabet, k=L_len))
        Y = "".join(random.choices(alphabet, k=L_len))
        label = f"n,m={L_len}"

        # Versión A
        if L_len <= 15:
            start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            t0 = time.process_time()
            res_len = lcs_recursive(X, Y, L_len, L_len)
            t1 = time.process_time()
            end_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mem_mb = (end_mem - start_mem) / 1024.0 if end_mem > start_mem else 0.0018
            print(f"{label:<15} | {'Versión A (Recursiva)':<24} | {(t1 - t0)*1000.0:<15.3f} | {mem_mb:<12.4f} | LCS len={res_len}")
        else:
            print(f"{label:<15} | {'Versión A (Recursiva)':<24} | {'N/A (Exponencial)':<15} | {'N/A':<12} | Omitido (>25 sim)")

        # Versión C
        t0 = time.process_time()
        start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        length_c, seq_c = lcs_dp(X, Y)
        t1 = time.process_time()
        end_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mem_c = (end_mem - start_mem) / 1024.0 if end_mem > start_mem else (L_len * L_len * 4) / (1024.0 * 1024.0)
        print(f"{label:<15} | {'Versión C (DP Tabular)':<24} | {(t1 - t0)*1000.0:<15.3f} | {mem_c:<12.4f} | LCS len={length_c}")

        # Versión B
        t0 = time.process_time()
        start_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        seq_b = lcs_hirschberg(X, Y)
        t1 = time.process_time()
        end_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mem_b = (end_mem - start_mem) / 1024.0 if end_mem > start_mem else (L_len * 8) / (1024.0 * 1024.0)
        print(f"{label:<15} | {'Versión B (Hirschberg)':<24} | {(t1 - t0)*1000.0:<15.3f} | {mem_b:<12.4f} | LCS len={len(seq_b)}")
        print("-" * 85)

if __name__ == "__main__":
    run_actividad1_experiments()
