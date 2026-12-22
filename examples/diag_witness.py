"""The smallest hand-checkable case of the diag fault.

minimise sum(X**2) subject to A * d + 1 <= 0, where d = cp.diag(X, 1) has shape (2,) and * is NumPy broadcasting, so d is a row.
Column 0 of A gives d[0] <= -1, column 1 gives d[1] <= -1/2: the optimum is d = (-1, -0.5) with objective 1.25.
Read as a column, d would be (-1, -0.25) with objective 1.0625, and the constraint is violated by 0.5."""
import cvxpy as cp
import numpy as np

A = np.array([[1., 2.], [4., 8.]])


def solve(k=1, solver=None):
    X = cp.Variable((3, 3))
    d = cp.diag(X, k)
    p = cp.Problem(cp.Minimize(cp.sum_squares(X)), [cp.multiply(A, d) + 1 <= 0])
    p.solve(**({"solver": solver} if solver else {}))
    v = np.diag(X.value, k)
    return p.status, v, float((X.value ** 2).sum()), float((A * v + 1).max())


if __name__ == "__main__":
    status, v, objective, violation = solve()
    print(f"cvxpy {cp.__version__}: {status}, d = {v.round(4)}, objective {objective:.4f}, constraint violated by {max(violation, 0):.4f}")
    print("right answer:         d = [-1.  -0.5], objective 1.2500, constraint violated by 0.0000")
