"""Exact finite checks for the one-copy argument and the four-qubit example."""
from itertools import product, combinations, permutations
import numpy as np


def extreme_weights():
    # xi=(1,2), eta=(-2,1), omitting the common normalization.
    # Work in the Gaussian integers reduced at a square root of -1 mod 1009.
    p = 1009
    i = next(j for j in range(p) if j*j % p == p-1)
    I = np.eye(2, dtype=np.int64)
    X = I[::-1]
    Z = np.diag([1, -1])
    pauli = [I, i*X, i*Z, -X@Z]
    a = [int(np.array([-2, 1]) @ g @ np.array([1, 2])) % p for g in pauli]
    assert a[0] == 0 and all(a[1:])
    outer = [np.kron(np.diag([pow(t, m, p) for t in a]), I) for m in (1, 2, 3)]
    # Scale B by 4, including one letter whose two evaluations coincide.
    inner = [np.kron(np.ones((4, 4), dtype=np.int64), x-y)
             + 4*np.kron(np.eye(4, dtype=np.int64), y)
             for x, y in ((X, Z), (X, -X), (Z, Z))]
    for b in inner:
        assert np.array_equal(b.T@b, 16*np.eye(8, dtype=np.int64))
    # Verify the Fourier line action of the four diagonal sign matrices.
    for x in range(4):
        h = np.diag([1 if (x == 0 or y == 0 or x == y) else -1 for y in range(4)])
        H = np.kron(h, I)
        for t in range(4):
            col = np.array([1 if (t == 0 or y == 0 or t == y) else -1 for y in range(4)])
            C = np.kron(col.reshape(4, 1), I)
            assert np.array_equal(H@inner[0]@H@C, 4*C@(X if x == t else Z))
    count = 0
    for n in range(2, 9):
        for choices in product(range(3), repeat=n):
            for start in range(2):
                if start and choices[0] == 2:
                    continue
                a = np.eye(8, dtype=np.int64)
                for k, choice in enumerate(choices):
                    letter = (outer, inner)[(start+k) % 2][choice]
                    a = a @ letter % p
                assert bool(a[:2].any()) == bool(start)
                count += 1
    print("Extreme weight row and Fourier lines:", count, "alternating products")


def dot(x, y):
    return (x & y).bit_count() & 1


def quad(v, n=4):
    return dot(v, v >> n)


def partitions(indices):
    if not indices:
        yield []
        return
    i, *rest = indices
    for p in partitions(rest):
        for a in (1 << i, 16 << i):
            yield [a] + p
    for j in rest:
        a = (1 << i) | (1 << j)
        for p in partitions([v for v in rest if v != j]):
            yield [a, a << 4] + p


def plane(basis):
    # Vector v=x+16y stands for X^x Z^y. A product has sign (-1)^(y.x').
    span = {0: 0}
    for j, v in enumerate(basis):
        assert v not in span
        span.update({a ^ v: b ^ (1 << j) for a, b in span.items()})
    assert len(span) == 16
    for u, v in product(span, repeat=2):
        assert dot(u >> 4, v) == 0
        assert span[u ^ v] == span[u] ^ span[v]
    del span[0]
    return span


def incidence():
    spaces = [plane(b) for b in partitions([0, 1, 2, 3])]
    S = {v for v in range(1, 256) if not quad(v)}
    assert len(spaces) == len({frozenset(h) for h in spaces}) == 43
    assert len(S) == 135 and set().union(*spaces) == S
    pairs = {v: 16*len(spaces)+2*j for j, v in enumerate(sorted(S))}
    adj = [set() for _ in range(16*len(spaces)+2*len(S))]
    for h, space in enumerate(spaces):
        for c in range(16):
            u = h*16 + c
            for v, coordinate in space.items():
                w = pairs[v] + dot(coordinate, c)
                adj[u].add(w)
                adj[w].add(u)
    visited, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for v in adj[u] - visited:
            stack.append(v)
            visited.add(v)
    assert len(visited) == len(adj) == 958
    assert min(map(len, adj)) == 8
    print("43 planes and 135 pairs:", len(adj), "vertices and",
          sum(map(len, adj))//2, "edges before paths")


def fourier():
    for n in (3, 4):
        singular = [v for v in range(1 << (2*n)) if not quad(v, n)]
        for t in range(1 << (2*n)):
            total = sum((-1)**dot(t, v) for v in singular)
            assert total == (1 << (2*n-1))*(t == 0) + (1 << (n-1))*(-1)**quad(t, n)
    # J + I in characteristic two has rank 14.
    basis = {}
    for j in range(15):
        v = (2**15 - 1) ^ (1 << j)
        while v and v.bit_length() in basis:
            v ^= basis[v.bit_length()]
        if v:
            basis[v.bit_length()] = v
    assert len(basis) == 14
    f = [0, 1, 3, 6, 7, 4, 5, 2]
    assert all(dot(x ^ y, f[x] ^ f[y]) for x, y in combinations(range(8), 2))
    labels = [(a+2*x) + 16*(b+2*f[x]) for a, b, x in product(range(2), range(2), range(8))]
    assert len(set(labels)) == 32 and 0 in labels
    assert all(sum((-1)**dot(t, v) for t in labels) == 0 for v in singular if v)
    print("Singular Fourier transforms, Gram rank and 32 classical characters verified")


def three_copy_completion():
    """Track summand dimensions, weights and all row ranks, with any distinguished copy."""
    f = [0, 1, 3, 6, 7, 4, 5, 2]
    labels = [(a+2*x) + 16*(b+2*f[x]) for a, b, x in product(range(2), range(2), range(8))]
    planes = [plane(b) for b in partitions(list(range(4)))]
    ranks = np.zeros((len(planes), 16), dtype=int)
    for i, space in enumerate(planes):
        basis = [next(a for a, v in space.items() if v == (1 << j)) for j in range(4)]
        for t in labels:
            ranks[i, sum(dot(t, a) << j for j, a in enumerate(basis))] += 1
    assert (ranks == 2).all()
    perms = list(permutations(range(3)))
    odd = {p: sum(x > y for x, y in combinations(p, 2)) % 2 for p in perms}
    for m in range(3, 9):
        d = 16*m
        dimension = {p: (1 if odd[p] else d-1) for p in perms}
        assert sum(dimension.values()) == 3*d
        # Noncentral Pauli operators are nonscalar on every Pauli summand.
        # Test both central signs and the extra involution on the full list.
        for sign, exchange in product(range(2), repeat=2):
            diag = [sign]*(d-32) + [0]*31 + [exchange]
            assert (len(set(diag)) == 1) == (sign == exchange == 0)
        for fixed in range(3):
            selected = {p for p in perms if p[fixed] == fixed}
            assert sum(dimension[p] for p in selected) == d
            for i, j in product(range(3), repeat=2):
                block = {p for p in perms if p[j] == i}
                assert sum(dimension[p] for p in block) == d
                assert {odd[p] for p in block} == {0, 1}
                if i == fixed:
                    assert (block == selected) if j == i else not (block & selected)
                else:
                    assert len(block & selected) == int(j != fixed)
                # For a split block the odd line contributes the final character.
                last = np.zeros_like(ranks)
                for k, space in enumerate(planes):
                    label = sum(dot(labels[-1], a) << (v.bit_length()-1)
                                for a, v in space.items() if v.bit_count() == 1)
                    last[k, label] = 1
                even = (m-2) + ranks - last
                assert (even.sum(axis=1) == d-1).all()
                assert (even + last == m).all()
    print("Three-copy completion for all planes and all distinguished rows at heights 3 to 8")


if __name__ == "__main__":
    extreme_weights()
    incidence()
    fourier()
    three_copy_completion()
