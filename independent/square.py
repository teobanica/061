"""Section 6-7: the graph Y on 114 vertices from the 2 magic square systems,
its automorphism group, the 16-dim exchange representation and the height 1 model."""
import itertools, numpy as np, networkx as nx
from common import aut_order, orbitals_from_gens, check_magic, commutes_with_adjacency, ranks

LINES = ['R1', 'R2', 'R3', 'C1', 'C2', 'C3']
def positions(line):
    k = int(line[1]) - 1
    return [(k, j) for j in range(3)] if line[0] == 'R' else [(i, k) for i in range(3)]
def product(line, s):
    return (-1) ** s if line == 'C3' else 1
def assignments(line, s):
    return [x for x in itertools.product((1, -1), repeat=3) if x[0] * x[1] * x[2] == product(line, s)]

verts = [('f', s) for s in (0, 1)]
verts += [('a', s, line, x) for s in (0, 1) for line in LINES for x in assignments(line, s)]
S = {s: [v for v in verts if v[0] == 'a' and v[1] == s and v[2] in ('R1', 'R2')] for s in (0, 1)}
verts += [('n', x, y) for x in S[0] for y in S[1]]
idx = {v: i for i, v in enumerate(verts)}
n = len(verts)
E = set()
def add(v, w):
    i, j = idx[v], idx[w]
    if i != j: E.add((min(i, j), max(i, j)))
add(('f', 0), ('f', 1))
asg = [v for v in verts if v[0] == 'a']
for v in asg:
    add(('f', v[1]), v)
for v in asg:
    for w in asg:
        if v[1] == w[1] and v[2][0] == 'R' and w[2][0] == 'C':
            i, j = int(v[2][1]) - 1, int(w[2][1]) - 1
            if v[3][j] == w[3][i]: add(v, w)
        if v[1] == w[1] and v[2] == w[2] and v[2] in ('R2', 'C2'): add(v, w)
        if v[2] == w[2] == 'R3': add(v, w)
        if v[2] == w[2] == 'C3' and v[1] != w[1]: add(v, w)
for v in verts:
    if v[0] == 'n':
        add(v, v[1]); add(v, v[2])
A = np.zeros((n, n), int)
for i, j in E: A[i, j] = A[j, i] = 1
print("vertices", n, "edges", len(E), "connected", nx.is_connected(nx.from_numpy_array(A)))
cls = lambda v: 'f' if v[0] == 'f' else (v[2] if v[0] == 'a' else 'new')
deg = {}
for i, v in enumerate(verts): deg.setdefault(cls(v), set()).add(int(A[i].sum()))
print("degrees", deg)
order, gens, orb = aut_order(n, E)
print("|Aut(Y)|", order, "= 2^8:", order == 256)

# ---------- the exchange summand: M_16 = M_4 (map 0->1) tensor M_4 (map 1->0)
Pm = np.array([[0., 1], [1, 0]]); Qm = np.array([[1., 0], [0, -1]]); I2 = np.eye(2); I4 = np.eye(4)
a4, d4, b4, c4 = np.kron(Pm, I2), np.kron(Qm, I2), np.kron(I2, Pm), np.kron(I2, Qm)
sq = {(0, 0): a4, (0, 1): b4, (0, 2): a4 @ b4, (1, 0): c4, (1, 1): d4, (1, 2): c4 @ d4,
      (2, 0): a4 @ c4, (2, 1): b4 @ d4, (2, 2): a4 @ c4 @ b4 @ d4}
for line in LINES:
    M = I4.copy()
    for p in positions(line): M = M @ sq[p]
    print("line product", line, "=", int(round(M[0, 0])), "x I" if np.allclose(M, M[0, 0] * I4) else "NOT SCALAR")
U = {0: {p: np.kron(sq[p], I4) for p in sq}, 1: {p: np.kron(I4, sq[p]) for p in sq}}
D = 16
u = np.zeros((n, n, D, D))
u[idx[('f', 0)], idx[('f', 1)]] = u[idx[('f', 1)], idx[('f', 0)]] = np.eye(D)
def W(y, x, line, s):
    """coefficient for target y (sheet 1-s) and source x (sheet s) on the same line"""
    M = np.eye(D)
    for k, p in enumerate(positions(line)[:2]):
        M = M @ (np.eye(D) + y[k] * x[k] * U[s][p]) / 2
    return M
for v in asg:
    for w in asg:
        if v[2] == w[2] and v[1] != w[1]:
            u[idx[w], idx[v]] = W(w[3], v[3], v[2], v[1])
for v in verts:
    if v[0] != 'n': continue
    x, y = v[1], v[2]
    for w in verts:
        if w[0] != 'n': continue
        x2, y2 = w[1], w[2]
        if x2[2] == y[2] and y2[2] == x[2]:
            u[idx[w], idx[v]] = u[idx[x2], idx[y]] @ u[idx[y2], idx[x]]
print("exchange summand: magic", check_magic(u), " commutes with d", commutes_with_adjacency(u, A))

# ---------- classical translations by homogeneous squares
def translation(t0, t1):
    P = np.zeros((n, n, 1, 1))
    t = {0: t0, 1: t1}
    def img(v):
        if v[0] == 'f': return v
        if v[0] == 'a':
            s, line, x = v[1], v[2], v[3]
            return ('a', s, line, tuple(x[k] * t[s][p] for k, p in enumerate(positions(line))))
        return ('n', img(v[1]), img(v[2]))
    for v in verts: P[idx[img(v)], idx[v]] = 1
    return P
def square(bits):
    x, y, z, w = [(-1) ** e for e in bits]
    return {(0, 0): x, (0, 1): y, (0, 2): x * y, (1, 0): z, (1, 1): w, (1, 2): z * w,
            (2, 0): x * z, (2, 1): y * w, (2, 2): x * y * z * w}
allsq = [square(b) for b in itertools.product((0, 1), repeat=4)]
trans = [translation(s0, s1) for s0 in allsq for s1 in allsq]
print("256 translations are automorphisms:",
      all(commutes_with_adjacency(P, A) for P in trans) and len({P.tobytes() for P in trans}) == 256)

# ---------- quantum orbits: u_ij != 0 in C(K) + M_16
supp = (np.abs(u).sum((2, 3)) > 1e-9) | (sum(P[:, :, 0, 0] for P in trans) > 0)
G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(zip(*np.nonzero(supp)))
print("quantum orbit sizes", sorted(len(c) for c in nx.connected_components(G)))

# ---------- height 1 point: pi + 16 translations [[x,y],[y,x+y]] on both sheets
four = [square((x, y, y, (x + y) % 2)) for x in (0, 1) for y in (0, 1)]
R = ranks(u) + sum(translation(s0, s1)[:, :, 0, 0].astype(int) for s0 in four for s1 in four)
sizes = {i: len(c) for c in nx.connected_components(G) for i in c}
ok = all(R[i, j] == (32 // sizes[i] if supp[i, j] else 0) for i in range(n) for j in range(n))
print("height 1 point (dim 32) balanced:", ok)
print("rank values used:", sorted(set(R[supp].tolist())))

# ---------- Theorem 6.3: first tensor legs of (pi x pi)Delta on the 8 upper left signs
legs = [U[1 - s][p] for s in (0, 1) for p in [(0, 0), (0, 1), (1, 0), (1, 1)]]
prods = []
for e in itertools.product((0, 1), repeat=8):
    M = np.eye(D)
    for k in range(8):
        if e[k]: M = M @ legs[k]
    prods.append(M.ravel())
print("256 first legs linearly independent:", np.linalg.matrix_rank(np.array(prods)) == 256)
x0, x1 = U[1][(0, 0)], U[0][(0, 0)]
print("U^0_11, U^1_11 independent (coproduct not cocommutative):",
      np.linalg.matrix_rank(np.array([x0.ravel(), x1.ravel()])) == 2)
