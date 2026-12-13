"""Section 6, Propositions 6.4 and 6.5: the graph Y_0 (both last column products +1),
an explicit 4-dim quantum isomorphism Y_0 -> Y, and the coproduct of G^+(Y) in the
twisted coset basis f^i_x of C(F), F = (Z_2^4 x Z_2^4) x| Z_2."""
import itertools, numpy as np, networkx as nx
from common import aut_order, orbitals_from_gens, wl2, check_magic

def build(sign1):
    """graph Y_b: last column product on sheet 1 is sign1 (sheet 0 always +1)"""
    LINES = ['R1', 'R2', 'R3', 'C1', 'C2', 'C3']
    pos = lambda L: [(int(L[1]) - 1, j) for j in range(3)] if L[0] == 'R' else [(i, int(L[1]) - 1) for i in range(3)]
    prod = lambda L, s: (sign1 if s == 1 else 1) if L == 'C3' else 1
    asg = lambda L, s: [x for x in itertools.product((1, -1), repeat=3) if x[0] * x[1] * x[2] == prod(L, s)]
    verts = [('f', s) for s in (0, 1)] + [('a', s, L, x) for s in (0, 1) for L in LINES for x in asg(L, s)]
    S = {s: [v for v in verts if v[0] == 'a' and v[1] == s and v[2] in ('R1', 'R2')] for s in (0, 1)}
    verts += [('n', x, y) for x in S[0] for y in S[1]]
    idx = {v: i for i, v in enumerate(verts)}
    E = set()
    def add(v, w):
        i, j = idx[v], idx[w]
        if i != j: E.add((min(i, j), max(i, j)))
    add(('f', 0), ('f', 1))
    A_ = [v for v in verts if v[0] == 'a']
    for v in A_: add(('f', v[1]), v)
    for v in A_:
        for w in A_:
            if v[1] == w[1] and v[2][0] == 'R' and w[2][0] == 'C':
                i, j = int(v[2][1]) - 1, int(w[2][1]) - 1
                if v[3][j] == w[3][i]: add(v, w)
            if v[1] == w[1] and v[2] == w[2] and v[2] in ('R2', 'C2'): add(v, w)
            if v[2] == w[2] == 'R3': add(v, w)
            if v[2] == w[2] == 'C3' and v[1] != w[1]: add(v, w)
    for v in verts:
        if v[0] == 'n': add(v, v[1]); add(v, v[2])
    A = np.zeros((len(verts), len(verts)), int)
    for i, j in E: A[i, j] = A[j, i] = 1
    return verts, idx, E, A, pos

# ---------------- Proposition 6.4
v0, i0, E0, A0, pos = build(+1)
v1, i1, E1, A1, _ = build(-1)
n = len(v0)
o0, gens0, _ = aut_order(n, E0)
print("Y_0:", n, "vertices,", len(E0), "edges, |Aut(Y_0)| =", o0, " orbitals", orbitals_from_gens(n, gens0), " 2-WL classes", wl2(A0))
G0, G1 = nx.from_numpy_array(A0), nx.from_numpy_array(A1)
print("Y_0 and Y isomorphic as graphs:", nx.is_isomorphic(G0, G1))

Pm = np.array([[0., 1], [1, 0]]); Qm = np.array([[1., 0], [0, -1]]); I2 = np.eye(2)
a4, d4, b4, c4 = np.kron(Pm, I2), np.kron(Qm, I2), np.kron(I2, Pm), np.kron(I2, Qm)
sq = {(0, 0): a4, (0, 1): b4, (0, 2): a4 @ b4, (1, 0): c4, (1, 1): d4, (1, 2): c4 @ d4,
      (2, 0): a4 @ c4, (2, 1): b4 @ d4, (2, 2): a4 @ c4 @ b4 @ d4}
D = 4
w = np.zeros((n, n, D, D))
w[i1[('f', 0)], i0[('f', 0)]] = w[i1[('f', 1)], i0[('f', 1)]] = np.eye(D)
def coef(y, x, L, s):
    if s == 0:   # sheet 0 -> sheet 0, both products +1: identity
        return np.eye(D) if y == x else np.zeros((D, D))
    M = np.eye(D)    # sheet 1 of Y_0 (+1) -> sheet 1 of Y (-1): Pauli solution
    for k, p in enumerate(pos(L)[:2]):
        M = M @ (np.eye(D) + y[k] * x[k] * sq[p]) / 2
    return M
for v in v0:
    if v[0] != 'a': continue
    for t in v1:
        if t[0] == 'a' and t[1] == v[1] and t[2] == v[2]:
            w[i1[t], i0[v]] = coef(t[3], v[3], v[2], v[1])
for v in v0:
    if v[0] != 'n': continue
    for t in v1:
        if t[0] != 'n': continue
        w[i1[t], i0[v]] = w[i1[t[1]], i0[v[1]]] @ w[i1[t[2]], i0[v[2]]]
left = np.einsum('ik,kjab->ijab', A1, w); right = np.einsum('ikab,kj->ijab', w, A0)
print("4-dim magic matrix Y_0 -> Y: magic", check_magic(w), " d_Y w = w d_Y0:", np.allclose(left, right))

# ---------------- Proposition 6.5: coproduct of G^+(Y) in the basis f^i_x
from square import u, trans, allsq, U, verts as vY    # the model C(K) + M_16 of G^+(Y)
nY = len(vY)
letters = [(0, 0), (0, 1), (1, 0), (1, 1)]            # a, b, c, d
X = list(itertools.product((0, 1), repeat=8))         # x = (x_0 at a,b,c,d ; x_1 at a,b,c,d)
tau = lambda x: x[4:] + x[:4]
# characters chi_x on K, K listed as in square.py: k = (s0, s1) over allsq x allsq
Ks = [(s0, s1) for s0 in allsq for s1 in allsq]
chi = np.array([[np.prod([(Ks[k][s][letters[m]]) ** x[4 * s + m] for s in (0, 1) for m in range(4)]) for k in range(256)] for x in X])
Ux = []
for x in X:
    M = np.eye(16)
    for s in (0, 1):
        for m in range(4):
            if x[4 * s + m]: M = M @ U[s][letters[m]]
    Ux.append(M)
Ux = np.array(Ux)
print("ordered Pauli products orthogonal:", np.allclose(np.einsum('xab,yab->xy', Ux, Ux), 16 * np.eye(256)))
uK = np.stack([P[:, :, 0, 0] for P in trans], axis=2)     # u_ij(k)
alpha0 = np.einsum('ijk,xk->ijx', uK, chi) / 256
alpha1 = np.einsum('xab,ijab->ijx', Ux, u) / 16
rng = np.random.default_rng(1)
ok = True
for trial in range(5):
    r, s_ = rng.standard_normal(256), rng.standard_normal(256)
    rt = r[[X.index(tau(x)) for x in X]]
    for a_, b_, exp in [(0, 0, alpha0 @ (r * s_)), (1, 1, alpha0 @ (rt * s_)),
                        (1, 0, alpha1 @ (r * s_)), (0, 1, alpha1 @ (rt * s_))]:
        La = [alpha0, alpha1][a_] @ r
        Lb = [alpha0, alpha1][b_] @ s_
        ok &= np.allclose(La @ Lb, exp)
print("coproduct of G^+(Y) equals the coset coproduct of the twist on all 114 x 114 entries:", ok)
