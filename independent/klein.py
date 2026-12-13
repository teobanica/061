"""Section 5: the graph X on 20 vertices built from 5 Klein planes of the
extraspecial group E of order 32, the 4-dim Pauli model and the classical points."""
import itertools, numpy as np
from common import aut_order, orbitals_from_gens, wl2, check_magic, commutes_with_adjacency, ranks

# group elements of E_ab = F_2^4 in coordinates (a,b,c,d)
a, b, c, d = (1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1)
add = lambda x, y: tuple((u + v) % 2 for u, v in zip(x, y))
planes = {'A': (a, c), 'B': (b, d), 'C': (a, d), 'D': (b, c), 'L': (add(a, c), add(b, d))}
names = list(planes)
verts = [(P, x, y) for P in names for x in (0, 1) for y in (0, 1)]
idx = {v: i for i, v in enumerate(verts)}
n = len(verts)

def coords(P, h):
    """write h in the ordered basis of plane P, or None"""
    g1, g2 = planes[P]
    for al in (0, 1):
        for be in (0, 1):
            e = (0,0,0,0)
            if al: e = add(e, g1)
            if be: e = add(e, g2)
            if e == h: return (al, be)
    return None

def char(v, h):
    P, x, y = v
    al, be = coords(P, h)
    return (-1) ** ((x * al + y * be) % 2)

common = {('A','C'): a, ('A','D'): c, ('A','L'): add(a, c),
          ('B','C'): d, ('B','D'): b, ('B','L'): add(b, d)}
inside = {'A': [(1,0)], 'B': [(1,0),(0,1)], 'C': [], 'D': [(1,0)], 'L': [(1,0),(0,1)]}
edges = set()
for (P, Q), h in common.items():
    for v in verts:
        for w in verts:
            if v[0] == P and w[0] == Q and char(v, h) == char(w, h):
                edges.add((idx[v], idx[w]))
for P in names:
    for v in verts:
        for w in verts:
            if v[0] == P and w[0] == P and idx[v] < idx[w]:
                diff = ((v[1] + w[1]) % 2, (v[2] + w[2]) % 2)
                if diff in inside[P]: edges.add((idx[v], idx[w]))
A = np.zeros((n, n), int)
for i, j in edges: A[i, j] = A[j, i] = 1
print("vertices", n, "edges", A.sum() // 2)
print("degrees by plane", {P: sorted(set(A[[idx[v] for v in verts if v[0]==P]].sum(1))) for P in names})
import networkx as nx
print("connected", nx.is_connected(nx.from_numpy_array(A)))
order, gens, orbits = aut_order(n, edges)
print("|Aut(X)|", order, " classical orbitals", orbitals_from_gens(n, gens), " 2-WL colours", wl2(A))

# Pauli model of E: a=P x 1, b=Q x 1, c=1 x P, d=1 x Q
Pm = np.array([[0,1],[1,0]]); Qm = np.array([[1,0],[0,-1]]); I2 = np.eye(2)
gen = {0: np.kron(Pm, I2), 1: np.kron(Qm, I2), 2: np.kron(I2, Pm), 3: np.kron(I2, Qm)}
def rho(P, h):
    """matrix of the plane element h = g1^al g2^be, ordered product g1^al g2^be"""
    g1, g2 = planes[P]; al, be = coords(P, h)
    M = np.eye(4)
    for g, e in ((g1, al), (g2, be)):
        if e:
            # g is a product of basic letters in order a,b,c,d (they commute inside a plane element)
            G = np.eye(4)
            for k in range(4):
                if g[k]: G = G @ gen[k]
            M = M @ G
    return M
def plane_elems(P):
    g1, g2 = planes[P]
    return [(0,0,0,0), g1, g2, add(g1, g2)]

def magic(rep):
    D = rep('A', (0,0,0,0)).shape[0]
    U = np.zeros((n, n, D, D))
    for i, v in enumerate(verts):
        for j, w in enumerate(verts):
            if v[0] != w[0]: continue
            U[i, j] = sum(char(v, h) * char(w, h) * rep(v[0], h) for h in plane_elems(v[0])) / 4
    return U
U = magic(rho)
print("Pauli model magic:", check_magic(U), " commutes with d:", commutes_with_adjacency(U, A))
print("Pauli model ranks on planes:", set(ranks(U)[A.shape[0]*0:, :][np.array([[verts[i][0]==verts[j][0] for j in range(n)] for i in range(n)])].tolist()))
z = gen[0] @ gen[1] @ gen[0] @ gen[1]
print("z = [a,b] =", np.round(z[0,0]), "x I:", np.allclose(z, z[0,0]*np.eye(4)))

# 16 characters of E (sign exponents on a,b,c,d)
def charrep(e):
    return lambda P, h: np.array([[(-1) ** (sum(e[k] * h[k] for k in range(4)) % 2)]])
chars = [charrep(e) for e in itertools.product((0,1), repeat=4)]
Uc = [magic(r) for r in chars]
print("characters are automorphisms:", all(check_magic(V) and commutes_with_adjacency(V, A) for V in Uc))
# balanced classical point of Prop 5.2: exponents (x,x,y,x+y)
pt = [(x, x, y, (x + y) % 2) for x in (0,1) for y in (0,1)]
R = sum(ranks(magic(charrep(e))) for e in pt)
same = np.array([[verts[i][0] == verts[j][0] for j in range(n)] for i in range(n)])
print("character point ranks within planes:", set(R[same].tolist()), " outside:", set(R[~same].tolist()))

# orbitals: u_ij u_kl != 0 in C*(E) = (Pauli) + (16 characters)
def prodnz(Ul, i, j, k, l):
    return any(np.abs(V[i, j] @ V[k, l]).max() > 1e-9 for V in Ul)
qorb = {(i,j,k,l) for i in range(n) for j in range(n) for k in range(n) for l in range(n)
        if same[i,j] and same[k,l] and prodnz([U] + Uc, i, j, k, l)}
corb = {t for t in qorb if prodnz(Uc, *t)}
print("pairs related quantumly but not classically:", len(qorb - corb))

# fixed space dimensions via weights: basis vector (plane P, element h) has weight rho(P,h)
W = [(P, h) for P in names for h in plane_elems(P)]
def fixdim(k):
    q = cl = 0
    for t in itertools.product(W, repeat=k):
        M = np.eye(4)
        for (P, h) in t: M = M @ rho(P, h)
        if np.allclose(M, np.eye(4)): q += 1
        if np.allclose(M, np.eye(4)) or np.allclose(M, -np.eye(4)): cl += 1
    return q, cl
for k in (1, 2, 3):
    print("degree", k, "fixed space dims (quantum, classical):", fixdim(k))
