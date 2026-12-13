"""Section 12: real Pauli group on 4 qubits, the 43 Klein-type subgroups, the incidence
graph Z (before attaching paths, with block colours), the Pauli model and Lemma 12.2."""
import itertools, numpy as np, networkx as nx
from common import aut_order, orbitals_from_gens, check_magic, commutes_with_adjacency

Vsp = list(itertools.product((0, 1), repeat=8))           # v = (x_1..x_4, y_1..y_4)
q = lambda v: sum(v[i] * v[4 + i] for i in range(4)) % 2
dot = lambda s, t: sum(a * b for a, b in zip(s, t)) % 2
addv = lambda s, t: tuple((a + b) % 2 for a, b in zip(s, t))
S = [v for v in Vsp if any(v) and q(v) == 0]
print("|S| =", len(S))
X = np.array([[0., 1], [1, 0]]); Z = np.array([[1., 0], [0, -1]]); I2 = np.eye(2)
def op(site, M):
    out = np.array([[1.]])
    for i in range(4): out = np.kron(out, M if i == site else I2)
    return out
def T(v):
    M = np.eye(16)
    for i in range(4):
        if v[i]: M = M @ op(i, X)
        if v[4 + i]: M = M @ op(i, Z)
    return M
e = lambda i: tuple(1 if k == i else 0 for k in range(8))
# the 43 subgroups
subgroups = []
def partitions(s):
    if not s: yield []; return
    f, rest = s[0], s[1:]
    for p in partitions(rest): yield [(f,)] + p
    for k in range(len(rest)):
        for p in partitions(rest[:k] + rest[k + 1:]): yield [(f, rest[k])] + p
for part in partitions([0, 1, 2, 3]):
    singles = [b[0] for b in part if len(b) == 1]; pairs = [b for b in part if len(b) == 2]
    for ch in itertools.product((0, 4), repeat=len(singles)):
        gensv = [e(i + c) for i, c in zip(singles, ch)]
        for i, j in pairs: gensv += [addv(e(i), e(j)), addv(e(4 + i), e(4 + j))]
        span = {tuple([0] * 8)}
        for g in gensv: span |= {addv(s, g) for s in span}
        subgroups.append((gensv, sorted(span)))
print("number of subgroups", len(subgroups), " all of order 16:", all(len(sp) == 16 for _, sp in subgroups))
ok_tables = all(np.allclose(T(s) @ T(t), T(addv(s, t))) and q(s) == 0
                for _, sp in subgroups for s in sp for t in sp)
print("multiplication tables T_s T_t = T_(s+t), no signs, all singular:", ok_tables)
union = set().union(*[set(sp) for _, sp in subgroups])
print("union = {0} + S:", union == set(S) | {tuple([0] * 8)})

# graph Z before paths: blocks of characters, pairs for v in S
verts = [('c', k, t) for k in range(43) for t in range(16)] + [('p', v, sgn) for v in S for sgn in (1, -1)]
idx = {w: i for i, w in enumerate(verts)}; n = len(verts)
def chi(k, t, v):
    """character number t of subgroup k (t read as exponents on the 4 generators)"""
    gensv, sp = subgroups[k]
    for ex in itertools.product((0, 1), repeat=4):
        w = tuple([0] * 8)
        for g, x in zip(gensv, ex):
            if x: w = addv(w, g)
        if w == v:
            return (-1) ** sum(((t >> m) & 1) * ex[m] for m in range(4))
Edges = set()
for k, (gensv, sp) in enumerate(subgroups):
    for v in sp:
        if not any(v): continue
        for t in range(16):
            Edges.add((idx[('c', k, t)], idx[('p', v, chi(k, t, v))]))
Adj = np.zeros((n, n), int)
for i, j in Edges: Adj[i, j] = Adj[j, i] = 1
print("vertices before paths", n, " min degree", Adj.sum(1).min(), " connected", nx.is_connected(nx.from_numpy_array(Adj)))
blocks = [[idx[('c', k, t)] for t in range(16)] for k in range(43)] + [[idx[('p', v, 1)], idx[('p', v, -1)]] for v in S]
order, gens, _ = aut_order(n, Edges, colors=blocks)
print("|Aut| of the block-coloured graph:", order, "= 2^8:", order == 256)

# Pauli model as a magic matrix, checked block by block (blocks are invariant)
D = 16
def block_magic(k):
    gensv, sp = subgroups[k]
    Ts = {v: T(v) for v in sp}
    return np.array([[sum(chi(k, t1, v) * chi(k, t2, v) * Ts[v] for v in sp) / 16 for t2 in range(16)] for t1 in range(16)])
def pair_magic(v):
    Tv = T(v)
    return np.array([[(np.eye(D) + s1 * s2 * Tv) / 2 for s2 in (1, -1)] for s1 in (1, -1)])
UB = [block_magic(k) for k in range(43)]
UP = {v: pair_magic(v) for v in S}
ok_magic = all(check_magic(M) for M in UB) and all(check_magic(M) for M in UP.values())
ok_comm = True
for k, (gensv, sp) in enumerate(subgroups):
    for v in sp:
        if not any(v): continue
        inc = np.array([[1 if chi(k, t, v) == sgn else 0 for sgn in (1, -1)] for t in range(16)])
        left = np.einsum('ikab,kj->ijab', UB[k], inc)
        right = np.einsum('ik,kjab->ijab', inc, UP[v])
        ok_comm &= np.allclose(left, right)
print("Pauli model magic", ok_magic, " commutes with adjacency", ok_comm)
print("Pauli model balanced (traceless T_v for v in S):", all(abs(np.trace(T(v))) < 1e-9 for v in S))

# Lemma 12.2: Fourier formula, and the 32-character point
for t in Vsp[:: 17]:
    lhs = sum((-1) ** dot(t, v) for v in Vsp if q(v) == 0)
    assert lhs == 128 * (not any(t)) + 8 * (-1) ** q(t)
print("Fourier formula on F_2^8 checked on a sample")
f = [0, 1, 3, 6, 7, 4, 5, 2]
bits = lambda m: tuple((m >> (2 - k)) & 1 for k in range(3))
print("(x+y).(f(x)+f(y)) = 1 for x != y:",
      all(dot(addv(bits(x), bits(y)), addv(bits(f[x]), bits(f[y]))) == 1 for x in range(8) for y in range(8) if x != y))
labels = [(a1, x[0], x[1], x[2], b1, y[0], y[1], y[2]) for a1 in (0, 1) for b1 in (0, 1)
          for x, y in ((bits(m), bits(f[m])) for m in range(8))]
print("32 labels, zero label present:", len(labels), tuple([0] * 8) in labels,
      " character sums vanish on S:", all(sum((-1) ** dot(t, v) for t in labels) == 0 for v in S))
sq = sum(sum((-1) ** dot(t, v) for t in [(x + y) for x, y in ((bits(m), bits(f[m])) for m in range(8))]) ** 2
         for v in itertools.product((0, 1), repeat=6) if sum(v[i] * v[3 + i] for i in range(3)) % 2 == 0)
print("sum of squares over the 6-dim singular vectors:", sq)
