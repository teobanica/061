"""Section 3: the 10-vertex graph with G(X) < G_cyc(X) < G^+(X), and the Gram matrix
of the integer matrix (l(v)) used for the rank of the cyclic part."""
import itertools, numpy as np, networkx as nx
from common import aut_order, orbitals_from_gens, wl2
V = list(itertools.product((0, 1), repeat=2))
verts = [('v', x) for x in V] + [('A', i, e) for i in (0, 1) for e in (0, 1)] + [('B', e) for e in (0, 1)]
idx = {v: k for k, v in enumerate(verts)}; n = len(verts)
E = set()
def add(p, q): E.add(tuple(sorted((idx[p], idx[q]))))
for x in V:
    for i in (0, 1): add(('v', x), ('A', i, x[i]))
    for e in (0, 1): add(('v', x), ('B', e))
add(('A', 1, 0), ('A', 1, 1)); add(('B', 0), ('B', 1))
A = np.zeros((n, n), int)
for i, j in E: A[i, j] = A[j, i] = 1
print("vertices", n, "edges", len(E), "degrees", [int(A[idx[v]].sum()) for v in (('v',(0,0)),('A',0,0),('A',1,0),('B',0))],
      "connected", nx.is_connected(nx.from_numpy_array(A)))
order, gens, _ = aut_order(n, E)
print("|Aut| =", order, " classical orbitals", orbitals_from_gens(n, gens), " 2-WL colours", wl2(A))
for r in range(2, 7):
    vs = [v for v in itertools.product((0, 1), repeat=r) if any(v)]
    M = np.array([[sum(a * b for a, b in zip(l, v)) % 2 for v in vs] for l in vs])
    G = M @ M.T
    target = 2 ** (r - 2) * (np.eye(len(vs)) + np.ones((len(vs), len(vs))))
    print("r =", r, " M M^t = 2^(r-2)(I+J):", np.array_equal(G, target), " rank M =", np.linalg.matrix_rank(M), "of", len(vs))
