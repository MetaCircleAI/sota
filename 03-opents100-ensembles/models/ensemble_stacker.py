"""Exact simplex QP and bounded regularized simplex solvers for 1 to 4 ensemble members."""
from decimal import Decimal, localcontext
from itertools import combinations
from math import fsum

import numpy as np

MIN_RELATIVE_GAIN = 0.005


def checked_gram(values, size):
    gram = np.asarray(values, dtype=np.float64)
    if gram.shape != (size, size) or not np.isfinite(gram).all() or np.any(gram.diagonal() < 0):
        raise ValueError("Invalid residual Gram dimensions or values")
    scale = np.max(np.abs(gram))
    if scale:
        normalized = gram / scale
        if (not np.allclose(normalized, normalized.T, rtol=0, atol=1e-12)
                or np.linalg.eigvalsh(normalized)[0] < -1e-11):
            raise ValueError("Residual Gram must be symmetric positive semidefinite")
    return (gram * 0.5) + (gram.T * 0.5)


def _solve_decimal_3x3(a, b):
    """Exact 3x3 linear solve in Decimal arithmetic via Cramer's rule."""
    def det3(m):
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    det = det3(a)
    if det == 0:
        return None
    out = []
    for col in range(3):
        m = [[b[r] if c == col else a[r][c] for c in range(3)] for r in range(3)]
        out.append(det3(m) / det)
    return out


def solve_simplex(gram):
    """Minimize w'Gw over the simplex for 1 to 4 members via exact face enumeration."""
    size = len(gram)
    if not 1 <= size <= 4:
        raise ValueError("Expected a simplex of size one to four")
    values = checked_gram(gram, size)
    with localcontext() as context:
        context.prec = 96
        g = [[Decimal.from_float(v) for v in row.tolist()] for row in values]
        best, minimum = None, Decimal("Infinity")
        for k in range(1, size + 1):
            for face in combinations(range(size), k):
                z = face[-1]
                a = [[g[i][j] - g[i][z] - g[z][j] + g[z][z] for j in face[:-1]] for i in face[:-1]]
                b = [g[z][z] - g[i][z] for i in face[:-1]]
                if k == 1:
                    head = []
                elif k == 2:
                    if a[0][0] == 0:
                        continue
                    head = [b[0] / a[0][0]]
                elif k == 3:
                    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
                    if det == 0:
                        continue
                    head = [
                        (b[0] * a[1][1] - b[1] * a[0][1]) / det,
                        (a[0][0] * b[1] - a[1][0] * b[0]) / det,
                    ]
                else:
                    head = _solve_decimal_3x3(a, b)
                    if head is None:
                        continue
                w = head + [Decimal(1) - sum(head)]
                if min(w) < 0:
                    continue
                value = sum(x * y * g[i][j] for i, x in zip(face, w) for j, y in zip(face, w))
                if value < minimum:
                    minimum = value
                    best = np.zeros(size)
                    best[list(face)] = [float(x) for x in w]
    return best


def _project_capped_simplex(v: np.ndarray, upper: float) -> np.ndarray:
    """Exact Euclidean projection onto {w >= 0, w <= upper, sum(w) == 1}."""
    k = len(v)
    if upper >= 1.0 - 1e-12 or k == 1:
        upper = 1.0
    if upper * k < 1.0 - 1e-12:
        return np.full(k, 1.0 / k, dtype=np.float64)
    lo = float(np.min(v)) - upper - 1.0
    hi = float(np.max(v)) + 1.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        s = float(np.clip(v - mid, 0.0, upper).sum())
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, upper)
    s = float(w.sum())
    return w / s if s > 0 else np.full(k, 1.0 / k, dtype=np.float64)


def solve_reg_simplex(gram, reg_frac: float = 0.005, max_weight: float = 1.0):
    """Regularized bounded simplex QP: min w'(G + reg*I)w s.t. 0 <= w_i <= max_weight, sum(w) = 1."""
    size = len(gram)
    g = checked_gram(gram, size)
    if size == 1:
        return np.array([1.0], dtype=np.float64)
    scale = max(float(np.mean(np.diag(g))), 1e-12)
    g_reg = g + (reg_frac * scale) * np.eye(size, dtype=np.float64)
    w = solve_simplex(g_reg)
    cap = float(max_weight)
    if cap >= 1.0 - 1e-12 or float(np.max(w)) <= cap + 1e-12:
        return w
    if cap * size <= 1.0 + 1e-12:
        return np.full(size, 1.0 / size, dtype=np.float64)
    lip = max(2.0 * float(np.linalg.eigvalsh(g_reg)[-1]), 1e-12)
    x = _project_capped_simplex(w, cap)
    y = x.copy()
    t = 1.0
    for _ in range(400):
        grad = 2.0 * (g_reg @ y)
        x_next = _project_capped_simplex(y - grad / lip, cap)
        if float(np.max(np.abs(x_next - x))) < 1e-13:
            x = x_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x, t = x_next, t_next
    return x


def choose(entries, seed_grams, min_relative_gain: float = MIN_RELATIVE_GAIN):
    """Rank singles by aligned validation diagonals and pick up to 4 distinct families."""
    if len(seed_grams) != 2 or not entries:
        raise ValueError("Selection requires two paired validation seeds")
    grams = [checked_gram(g, len(entries)) for g in seed_grams]
    singles = np.mean([g.diagonal() for g in grams], axis=0)
    ranking = sorted(range(len(entries)), key=lambda i: (singles[i], i != 0, entries[i]["candidate_id"]))
    indices, seen = [], set()
    for index in ranking:
        family = entries[index]["family"]
        if family not in seen:
            seen.add(family)
            indices.append(index)
        if len(indices) == 4:
            break
    alternatives = []
    for k in range(1, len(indices) + 1):
        subset = indices[:k]
        subgrams = [g[np.ix_(subset, subset)] for g in grams]
        weights = [solve_simplex(sub) for sub in subgrams]
        mses = [max(0.0, fsum(float(w[i]) * float(g[i, j]) * float(w[j])
                              for i in range(k) for j in range(k))) for w, g in zip(weights, subgrams)]
        alternatives.append(dict(indices=subset, weights=[w.tolist() for w in weights],
                                 seed_val_mse=mses, mean_val_mse=sum(mses) / 2))
    single = alternatives[0]["mean_val_mse"]
    winner = alternatives[0]
    for alt in alternatives[1:]:
        value = alt["mean_val_mse"]
        if single > 0 and value <= single * (1 - min_relative_gain) and value < winner["mean_val_mse"] - single * 1e-13:
            winner = alt
    return dict(indices=winner["indices"], mean_val_mse=winner["mean_val_mse"], alternatives=alternatives,
                single_ranking=[entries[i]["candidate_id"] for i in ranking],
                single_mean_val_mse=singles.tolist(), min_relative_gain=min_relative_gain)
