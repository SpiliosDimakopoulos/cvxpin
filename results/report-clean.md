# cvxpin report

cvxpy 1.10.0, numpy 2.5.5, scipy 1.18.1, clarabel 0.11.1, Python 3.12.3 on aarch64 Linux
seeds 200000000..200059999, generator 1, routes default, SCIPY, COO, patch None, upper_tri True

60000 cases, 369956 solves, 7 cases with a wrong optimum, 0 crashes

Counted but not shrunk: inaccurate 7, value_shape 117, shape 114

## Operations by suspicion (Ochiai, wrong optima only)

- 0.235 `upper_tri`: 6 of its 93 cases
- 0.073 `tv`: 3 of its 243 cases
- 0.018 `sigma_max`: 1 of its 434 cases
- 0.012 `sum_smallest`: 1 of its 945 cases
- 0.011 `max`: 1 of its 1291 cases
- 0.011 `diag`: 1 of its 1175 cases

## Failure classes

Exceptions: every case is counted. Other kinds: the first 25 cases of a kind are shrunk and counted, the rest is above. "Known" is a possible match in the tracker. The repair is tried on the shrunk case only.

### raise | ValueError | reductions/solvers/nlp_solvers/diff_engine/registry.py:convert_broadcast: 1356 cases
- first shown by seed 200000048; route default; known: broadcast_to 1-D on the default route: PR #3767; gone with the diag repair: no; script checked: shows the failure
- message: `not enough values to unpack (expected 2, got 1)`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.trace(e @ C0)
v = np.trace(v @ C0)
e = cp.broadcast_to(e, (2,))
v = np.broadcast_to(v, (2,))

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | AssertionError | reductions/dcp2cone/canonicalizers/pnorm_canon.py:_pnorm_p2_canon: 170 cases
- first shown by seed 200000343; route default; known: axis with keepdims on a 1-D norm: issue #3700, PR #3617; gone with the diag repair: no; script checked: shows the failure

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.norm(e, 2, axis=0, keepdims=True)
v = np.sqrt((v ** 2).sum(axis=0, keepdims=True))

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | NotImplementedError | atoms/atom.py:graph_implementation: 60 cases
- first shown by seed 200000030; route SCIPY; known: no label; gone with the diag repair: no; script checked: shows the failure

```python
import cvxpy as cp
import numpy as np

X0 = np.array(1)
X = cp.Variable(())
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.reshape(e, (1, 1), order='C')
v = v.reshape((1, 1), order='C')
e = cp.cumsum(e, axis=0)
v = np.cumsum(v, axis=0)
C2 = np.array([[1]])
e = cp.quad_form(cp.vec(e, order='F'), C2)
v = v.flatten('F') @ C2 @ v.flatten('F')

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL, canon_backend='SCIPY')
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | ValueError | interface/numpy_interface/ndarray_interface.py:const_to_matrix: 51 cases
- first shown by seed 200000349; route default; known: no label; gone with the diag repair: no; script checked: DOES NOT show it
- message: `setting an array element with a sequence.`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.broadcast_to(e, (3, 1, 1))
v = np.broadcast_to(v, (3, 1, 1))
e = cp.sum_largest(e, 1.5)
v = np.sort(v, None)[-1] + 0.5 * np.sort(v, None)[-2]

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | NotImplementedError | atoms/affine/add_expr.py:numeric: 40 cases
- first shown by seed 200001200; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `adding a nonzero scalar to a sparse array is not supported`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.power(e + 0.18, 4.0)
v = (v + 0.18) ** 4.0

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_raise | AttributeError | atoms/sum_largest.py:numeric: 39 cases
- first shown by seed 200001003; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `'coo_array' object has no attribute 'flatten'`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1, 2]])
X = cp.Variable((1, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1, 1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.sum_largest(e, 2)
v = np.sort(v, None)[-2:].sum()

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### raise | NotImplementedError | atoms/affine/add_expr.py:numeric: 38 cases
- first shown by seed 200001200; route default; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `adding a nonzero scalar to a sparse array is not supported`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.power(e + 0.18, 4.0)
v = (v + 0.18) ** 4.0

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | NotImplementedError | reductions/solvers/nlp_solvers/diff_engine/converters.py:convert_expr: 25 cases
- first shown by seed 200000030; route default; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `Atom 'cumsum' not supported`

```python
import cvxpy as cp
import numpy as np

X0 = np.array(1)
X = cp.Variable(())
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.reshape(e, (1, 1), order='C')
v = v.reshape((1, 1), order='C')
e = cp.cumsum(e, axis=0)
v = np.cumsum(v, axis=0)
C2 = np.array([[1]])
e = cp.quad_form(cp.vec(e, order='F'), C2)
v = v.flatten('F') @ C2 @ v.flatten('F')

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | ValueError | expressions/leaf.py:_validate_value: 22 cases
- first shown by seed 200000469; route default; known: no label; gone with the diag repair: no; script checked: DOES NOT show it
- message: `Invalid dimensions (3,) for Variable value.`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.pnorm(e, 1.5, axis=None, keepdims=False)
v = (np.abs(v) ** 1.5).sum(axis=None, keepdims=False) ** (1 / 1.5)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### shape | upper_tri: 15 cases
- first shown by seed 200002847; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_raise | ValueError | atoms/pnorm.py:numeric: 14 cases
- first shown by seed 200003313; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `scipy.sparse does not support dtype object. The only supported types are: bool, int8, uint8, int16, uint16, int32, uint32, int64, uint64, longlong, ulonglong, f`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1], [2]])
X = cp.Variable((2, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1], [1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.mixed_norm(e, 2, 1)
v = np.sqrt((v ** 2).sum(1)).sum()

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### raise | ValueError | atoms/pnorm.py:numeric: 14 cases
- first shown by seed 200003313; route SCIPY; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `scipy.sparse does not support dtype object. The only supported types are: bool, int8, uint8, int16, uint16, int32, uint32, int64, uint64, longlong, ulonglong, f`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1], [2]])
X = cp.Variable((2, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1], [1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.mixed_norm(e, 2, 1)
v = np.sqrt((v ** 2).sum(1)).sum()

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL, canon_backend='SCIPY')
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value_shape | upper_tri: 12 cases
- first shown by seed 200002953; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_raise | ValueError | interface/numpy_interface/ndarray_interface.py:const_to_matrix: 12 cases
- first shown by seed 200003489; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `setting an array element with a sequence.`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.broadcast_to(e, (1, 1, 1))
v = np.broadcast_to(v, (1, 1, 1))
C2 = np.array([[[1]]])
e = cp.minimum(e, C2)
v = np.minimum(v, C2)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_raise | ValueError | atoms/affine/reshape.py:numeric: 9 cases
- first shown by seed 200000940; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a
- message: `cannot reshape array of size 2 into shape (1,)`

```python
import cvxpy as cp
import numpy as np
import scipy.special as ss

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.log_sum_exp(cp.abs(e) + 0.5, axis=0, keepdims=False)
v = ss.logsumexp((np.abs(v) + 0.5), axis=0, keepdims=False)
e = cp.vec(e, order='C')
v = v.flatten(order='C')

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### build | ValueError | atoms/affine/binary_operators.py:outer: 9 cases
- first shown by seed 200008092; route None; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `y must be a 1-d array.`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([1])
e = cp.outer(C1, e)
v = np.outer(C1, v)

obj, want = cp.sum(e), np.sum(v)
t = cp.Variable()
convex = e.is_convex()
p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", t.value, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | TypeError | atoms/norm_inf.py:numeric: 8 cases
- first shown by seed 200010817; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `_minmax_mixin.max() got an unexpected keyword argument 'keepdims'`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.norm_inf(e, axis=0, keepdims=True)
v = np.abs(v).max(axis=0, keepdims=True)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### build | ValueError | atoms/affine/conv.py:validate_arguments: 7 cases
- first shown by seed 200007541; route None; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `The arguments to conv must be scalar or 1D.`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([1])
e = cp.convolve(C1, e)
v = np.convolve(C1, v)

obj, want = cp.sum(e), np.sum(v)
t = cp.Variable()
convex = e.is_convex()
p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", t.value, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | ValueError | atoms/norm_nuc.py:numeric: 7 cases
- first shown by seed 200008941; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `Improper number of dimensions to norm.`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.normNuc(e)
v = np.linalg.norm(v, 'nuc')

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### raise | ValueError | atoms/norm_nuc.py:numeric: 7 cases
- first shown by seed 200008941; route default; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `Improper number of dimensions to norm.`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.normNuc(e)
v = np.linalg.norm(v, 'nuc')

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | TypeError | atoms/norm_inf.py:numeric: 7 cases
- first shown by seed 200010817; route default; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `_minmax_mixin.max() got an unexpected keyword argument 'keepdims'`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.norm_inf(e, axis=0, keepdims=True)
v = np.abs(v).max(axis=0, keepdims=True)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | AxisError | atoms/norm1.py:numeric: 6 cases
- first shown by seed 200016212; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `axis 1 is out of bounds for array of dimension 0`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.norm1(e, axis=1, keepdims=False)
v = np.abs(v).sum(axis=1, keepdims=False)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### raise | AxisError | atoms/norm1.py:numeric: 6 cases
- first shown by seed 200016212; route default; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `axis 1 is out of bounds for array of dimension 0`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.norm1(e, axis=1, keepdims=False)
v = np.abs(v).sum(axis=1, keepdims=False)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | ValueError | atoms/affine/reshape.py:numeric: 5 cases
- first shown by seed 200008678; route default; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `cannot reshape array of size 3 into shape (1,1,1)`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1], [2]])
X = cp.Variable((2, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1], [1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.norm1(e, axis=None, keepdims=False)
v = np.abs(v).sum(axis=None, keepdims=False)
e = cp.reshape(e, (1, 1, 1), order='F')
v = v.reshape((1, 1, 1), order='F')

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | IndexError | atoms/affine/index.py:numeric: 3 cases
- first shown by seed 200002847; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a
- message: `too many indices for array: array is 1-dimensional, but 2 were indexed`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.diff(e, axis=0)
v = np.diff(v, axis=0)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value | tv+upper_tri: 3 cases
- first shown by seed 200005099; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.tv(e)
v = np.abs(np.diff(v)).sum()

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### optimum | tv+upper_tri: 3 cases
- first shown by seed 200005099; route default; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: shows the failure

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.tv(e)
v = np.abs(np.diff(v)).sum()

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value | upper_tri+var: 3 cases
- first shown by seed 200005392; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.var(e)
v = v.var()

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### build | ValueError | atoms/affine/broadcast_to.py:validate_arguments: 3 cases
- first shown by seed 200017132; route None; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `operands could not be broadcast together with remapped shapes [original->remapped]: (3,1)  and requested shape (2,3)`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.broadcast_to(e, (2, 3))
v = np.broadcast_to(v, (2, 3))

obj, want = cp.sum(e), np.sum(v)
t = cp.Variable()
convex = e.is_convex()
p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", t.value, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | ValueError | outside cvxpy: 2 cases
- first shown by seed 200000349; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `setting an array element with a sequence.`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.broadcast_to(e, (3, 1, 1))
v = np.broadcast_to(v, (3, 1, 1))
e = cp.sum_largest(e, 1.5)
v = np.sort(v, None)[-1] + 0.5 * np.sort(v, None)[-2]
e = cp.broadcast_to(e, (1,))
v = np.broadcast_to(v, (1,))

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### shape | diag+upper_tri: 2 cases
- first shown by seed 200001190; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1])
X = cp.Variable((1,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.diag(e, 1)
v = np.diag(v, 1)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | diag+upper_tri: 2 cases
- first shown by seed 200001190; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1])
X = cp.Variable((1,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.diag(e, 1)
v = np.diag(v, 1)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### raise | AttributeError | atoms/sum_largest.py:numeric: 2 cases
- first shown by seed 200011312; route default; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `'coo_array' object has no attribute 'flatten'`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = e[[-1, 0]]
v = v[[-1, 0]]
e = cp.sum_smallest(e, 2)
v = np.sort(v, None)[:2].sum()

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | ValueError | lin_ops/backends/scipy_backend.py:broadcast_to: 2 cases
- first shown by seed 200011477; route default; known: no label; gone with the diag repair: yes; script checked: shows the failure
- message: `operands could not be broadcast together with remapped shapes [original->remapped]: (2,1)  and requested shape (3,2)`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.diag(e, 1)
v = np.diag(v, 1)
e = cp.broadcast_to(e, (3, 2))
v = np.broadcast_to(v, (3, 2))

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | ValueError | lin_ops/backends/coo_backend.py:broadcast_to: 2 cases
- first shown by seed 200011477; route COO; known: no label; gone with the diag repair: yes; script checked: shows the failure
- message: `operands could not be broadcast together with remapped shapes [original->remapped]: (2,1)  and requested shape (3,2)`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.diag(e, 1)
v = np.diag(v, 1)
e = cp.broadcast_to(e, (3, 2))
v = np.broadcast_to(v, (3, 2))

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL, canon_backend='COO')
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | ValueError | lin_ops/backends/base.py:concatenate: 2 cases
- first shown by seed 200025530; route default; known: no label; gone with the diag repair: yes; script checked: shows the failure
- message: `all the input arrays must have same number of dimensions, but the array at index 0 has 2 dimension(s) and the array at index 1 has 1 dimension(s)`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.diag(e, 1)
v = np.diag(v, 1)
e = cp.concatenate([e, 2 * e - 1], axis=0)
v = np.concatenate([v, 2 * v - 1], axis=0)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### shape | outer+upper_tri: 1 cases
- first shown by seed 200000840; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([1, 1])
e = cp.outer(C0, e)
v = np.outer(C0, v)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | outer+upper_tri: 1 cases
- first shown by seed 200000840; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([1, 1])
e = cp.outer(C0, e)
v = np.outer(C0, v)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### shape | upper_tri+vstack: 1 cases
- first shown by seed 200001907; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.vstack([e, 2 * e - 1])
v = np.vstack([v, 2 * v - 1])
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | upper_tri+vstack: 1 cases
- first shown by seed 200001907; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.vstack([e, 2 * e - 1])
v = np.vstack([v, 2 * v - 1])
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### shape | step+upper_tri: 1 cases
- first shown by seed 200002989; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4], [5, 6]])
X = cp.Variable((3, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = e[::2]
v = v[::2]
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | step+upper_tri: 1 cases
- first shown by seed 200002989; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4], [5, 6]])
X = cp.Variable((3, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = e[::2]
v = v[::2]
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | norm1+sparse_mul: 1 cases
- first shown by seed 200003171; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.norm1(e, axis=None, keepdims=False)
v = np.abs(v).sum(axis=None, keepdims=False)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### build | ValueError | atoms/affine/reshape.py:validate_arguments: 1 cases
- first shown by seed 200004281; route None; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `Invalid reshape dimensions (3, 1, 1).`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([1, 1, 1])
e = e + C1
v = v + C1
e = cp.reshape(e, (3, 1, 1), order='F')
v = v.reshape((3, 1, 1), order='F')

obj, want = cp.sum(e), np.sum(v)
t = cp.Variable()
convex = e.is_convex()
p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", t.value, " true optimum (NumPy, X is pinned):", want)
```

### shape | hstack+upper_tri: 1 cases
- first shown by seed 200006201; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1], [2]])
X = cp.Variable((2, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.hstack([e, 2 * e - 1])
v = np.hstack([v, 2 * v - 1])
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | hstack+upper_tri: 1 cases
- first shown by seed 200006201; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1], [2]])
X = cp.Variable((2, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.hstack([e, 2 * e - 1])
v = np.hstack([v, 2 * v - 1])
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### shape | concat+upper_tri: 1 cases
- first shown by seed 200006889; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1], [2]])
X = cp.Variable((2, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.concatenate([e, 2 * e - 1], axis=1)
v = np.concatenate([v, 2 * v - 1], axis=1)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | concat+upper_tri: 1 cases
- first shown by seed 200006889; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1], [2]])
X = cp.Variable((2, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.concatenate([e, 2 * e - 1], axis=1)
v = np.concatenate([v, 2 * v - 1], axis=1)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### shape | kron_right+upper_tri: 1 cases
- first shown by seed 200007224; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1, 1], [1, 1]])
e = cp.kron(e, C0)
v = np.kron(v, C0)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | kron_right+upper_tri: 1 cases
- first shown by seed 200007224; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1, 1], [1, 1]])
e = cp.kron(e, C0)
v = np.kron(v, C0)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### shape | stack+upper_tri: 1 cases
- first shown by seed 200008104; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.stack([e, 2 * e - 1], axis=1)
v = np.stack([v, 2 * v - 1], axis=1)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | stack+upper_tri: 1 cases
- first shown by seed 200008104; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.stack([e, 2 * e - 1], axis=1)
v = np.stack([v, 2 * v - 1], axis=1)
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### shape | broadcast_to+upper_tri: 1 cases
- first shown by seed 200008376; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.broadcast_to(e, (2, 2))
v = np.broadcast_to(v, (2, 2))
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | broadcast_to+upper_tri: 1 cases
- first shown by seed 200008376; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.broadcast_to(e, (2, 2))
v = np.broadcast_to(v, (2, 2))
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | pnorm+sparse_mul: 1 cases
- first shown by seed 200008990; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1]])
X = cp.Variable((1, 1))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.pnorm(e, 3.0, axis=None, keepdims=False)
v = (np.abs(v) ** 3.0).sum(axis=None, keepdims=False) ** (1 / 3.0)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value_shape | pnorm+sparse_mul+stack: 1 cases
- first shown by seed 200010257; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([1])
X = cp.Variable((1,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.stack([e, 2 * e - 1], axis=1)
v = np.stack([v, 2 * v - 1], axis=1)
C1 = np.array([[1, 1]])
e = cp.multiply(sp.csr_array(C1), e)
v = C1 * v
e = cp.pnorm(e, 2.0, axis=None, keepdims=False)
v = (np.abs(v) ** 2.0).sum(axis=None, keepdims=False) ** (1 / 2.0)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### value | add+diff+max+upper_tri: 1 cases
- first shown by seed 200011075; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([1])
e = e + C1
v = v + C1
e = cp.diff(e, axis=0)
v = np.diff(v, axis=0)
e = cp.max(e, axis=None, keepdims=False)
v = v.max(axis=None, keepdims=False)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### optimum | add+max+upper_tri: 1 cases
- first shown by seed 200011075; route default; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: shows the failure

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([0, 0, -1])
e = e + C1
v = v + C1
e = cp.max(e, axis=None, keepdims=False)
v = v.max(axis=None, keepdims=False)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | ValueError | atoms/affine/add_expr.py:numeric: 1 cases
- first shown by seed 200021603; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a
- message: `operands could not be broadcast together with shapes (8,3) (12,1) `

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.vstack([e, 2 * e - 1])
v = np.vstack([v, 2 * v - 1])
e = cp.power(e + 5.73, 4.0)
v = (v + 5.73) ** 4.0

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### raise | ValueError | lin_ops/backends/coo_backend.py:coo_mul_elem: 1 cases
- first shown by seed 200025931; route COO; known: no label; gone with the diag repair: no; script checked: DOES NOT show it
- message: `The truth value of an array with more than one element is ambiguous. Use a.any() or a.all().`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([1, 2])
X = cp.Variable((2,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([1, 1])
P0 = cp.Parameter(C0.shape, value=C0)
e = e + P0
v = v + C0
e = cp.vstack([e, 2 * e - 1])
v = np.vstack([v, 2 * v - 1])
C2 = np.array([[0]])
e = cp.multiply(sp.csr_array(C2), e)
v = C2 * v

obj, want = cp.sum(e), np.sum(v)
t = cp.Variable()
convex = e.is_convex()
p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])
p.solve(solver=cp.CLARABEL, canon_backend='COO')
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", t.value, " true optimum (NumPy, X is pinned):", want)
```

### optimum | hstack+index+norm2+upper_tri: 1 cases
- first shown by seed 200030007; route default; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: shows the failure

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.hstack([e, 2 * e - 1])
v = np.hstack([v, 2 * v - 1])
e = e[0]
v = v[0]
e = cp.norm(cp.vec(e, order='F'), 2)
v = np.sqrt((v ** 2).sum())

obj, want = cp.sum(e), np.sum(v)
t = cp.Variable()
convex = e.is_convex()
p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", t.value, " true optimum (NumPy, X is pinned):", want)
```

### optimum | diag+matmul_left+vstack: 1 cases
- first shown by seed 200036449; route SCIPY; known: no label; gone with the diag repair: yes; script checked: shows the failure

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2], [3, 4]])
X = cp.Variable((2, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.diag(e, 0)
v = np.diag(v, 0)
e = cp.vstack([e, 2 * e - 1])
v = np.vstack([v, 2 * v - 1])
C2 = np.array([[1, 2]])
e = C2 @ e
v = C2 @ v

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL, canon_backend='SCIPY')
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value_raise | ValueError | atoms/norm_inf.py:numeric: 1 cases
- first shown by seed 200040958; route None; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: n/a
- message: `The truth value of an array with more than one element is ambiguous. Use a.any() or a.all().`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1, 2]])
X = cp.Variable((1, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1, 1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.broadcast_to(e, (1, 1, 2))
v = np.broadcast_to(v, (1, 1, 2))
e = cp.norm_inf(e, axis=None, keepdims=False)
v = np.abs(v).max(axis=None, keepdims=False)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### raise | ValueError | atoms/norm_inf.py:numeric: 1 cases
- first shown by seed 200040958; route default; known: numeric methods on sparse values: PR #3614; gone with the diag repair: no; script checked: shows the failure
- message: `The truth value of an array with more than one element is ambiguous. Use a.any() or a.all().`

```python
import cvxpy as cp
import numpy as np
import scipy.sparse as sp

X0 = np.array([[1, 2]])
X = cp.Variable((1, 2))
e, v = X, X0        # the same expression in CVXPY and in NumPy
C0 = np.array([[1, 1]])
e = cp.multiply(sp.csr_array(C0), e)
v = C0 * v
e = cp.broadcast_to(e, (1, 1, 2))
v = np.broadcast_to(v, (1, 1, 2))
e = cp.norm_inf(e, axis=None, keepdims=False)
v = np.abs(v).max(axis=None, keepdims=False)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value | mul+sum_smallest+upper_tri: 1 cases
- first shown by seed 200045111; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([1])
e = cp.multiply(C1, e)
v = C1 * v
e = cp.sum_smallest(e, 2)
v = np.sort(v, None)[:2].sum()

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```

### optimum | mul+sum_smallest+upper_tri: 1 cases
- first shown by seed 200045111; route default; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: shows the failure

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([1, 1, 1])
e = cp.multiply(C1, e)
v = C1 * v
e = cp.sum_smallest(e, 2)
v = np.sort(v, None)[:2].sum()

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### build | ValueError | atoms/affine/binary_operators.py:matmul: 1 cases
- first shown by seed 200055371; route None; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `Incompatible dimensions (3, 1) (3, 1)`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
C1 = np.array([[1], [1], [1]])
e = e @ C1
v = v @ C1

obj, want = cp.sum(e), np.sum(v)
t = cp.Variable()
convex = e.is_convex()
p = cp.Problem(cp.Minimize(t) if convex else cp.Maximize(t), [obj <= t if convex else obj >= t, X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", t.value, " true optimum (NumPy, X is pinned):", want)
```

### raise | AssertionError | lin_ops/backends/scipy_backend.py:func: 1 cases
- first shown by seed 200058211; route default; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `SciPy backend does not support parametrized right operand for conv.`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1])
X = cp.Variable((1,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = e[[0, 0]]
v = v[[0, 0]]
C1 = np.array([1, 1])
P1 = cp.Parameter(C1.shape, value=C1)
e = cp.multiply(P1, e)
v = C1 * v
C2 = np.array([1])
e = cp.convolve(C2, e)
v = np.convolve(C2, v)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL)
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### raise | AssertionError | lin_ops/backends/coo_backend.py:conv_func: 1 cases
- first shown by seed 200058211; route COO; known: no label; gone with the diag repair: no; script checked: shows the failure
- message: `conv doesn't support parametrized input`

```python
import cvxpy as cp
import numpy as np

X0 = np.array([1])
X = cp.Variable((1,))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = e[[0, 0]]
v = v[[0, 0]]
C1 = np.array([1, 1])
P1 = cp.Parameter(C1.shape, value=C1)
e = cp.multiply(P1, e)
v = C1 * v
C2 = np.array([1])
e = cp.convolve(C2, e)
v = np.convolve(C2, v)

obj, want = cp.sum(e), np.sum(v)
p = cp.Problem(cp.Minimize(obj) if e.is_convex() else cp.Maximize(obj), [X == X0])
p.solve(solver=cp.CLARABEL, canon_backend='COO')
print("cvxpy", cp.__version__, p.status)
print("solver optimum:", p.solution.opt_val, " true optimum (NumPy, X is pinned):", want)
```

### value | sqrt+sum+upper_tri: 1 cases
- first shown by seed 200058908; route None; known: upper_tri declares (n, 1), its .value is (n,): issue #3558, PR #3561; gone with the diag repair: no; script checked: n/a

```python
import cvxpy as cp
import numpy as np

X0 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
X = cp.Variable((3, 3))
e, v = X, X0        # the same expression in CVXPY and in NumPy
e = cp.upper_tri(e)
v = v[np.triu_indices(v.shape[0], 1)]
e = cp.sqrt(e + 1.02)
v = np.sqrt(v + 1.02)
e = cp.sum(e, axis=None, keepdims=False)
v = np.sum(v, axis=None, keepdims=False)

X.value = X0
print("CVXPY", e.shape, e.value)
print("NumPy", np.shape(v), v)
```
