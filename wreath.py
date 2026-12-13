"""Finite checks for the three-copy and four-copy arguments and the heights.
Run with Python 3.10 or later, NumPy, and assertions enabled.
"""
from collections import defaultdict
from itertools import product, permutations, combinations
import numpy as np

# K_i has polynomial algebra C[Z_s * Z_2] when L is cyclic.
# Encode q as -1 and other letters by their nonzero residues.
def append(w, a, s):
    if not w or (w[-1] < 0) != (a < 0):
        return w + (a,)
    b = 0 if a < 0 else (w[-1] + a) % s
    return w[:-1] + ((b,) if b else ())

def slices(runs, s):
    n = len(runs)
    paths = [c for c in product(range(3), repeat=n)
             if all(a != b for a, b in zip(c, c[1:]))]
    size = len(paths)
    d = size // 3
    mats = defaultdict(lambda: np.zeros((size, size), dtype=np.int64))
    for i in range(3):
        for row, x in enumerate(paths):
            for col, y in enumerate(paths):
                if any((a == i) != (b == i) for a, b in zip(x, y)):
                    continue
                # Twice each run, to avoid denominators.
                poly = {(): 1}
                for a, b, letters in zip(x, y, runs):
                    if a == i:
                        terms = [(sum(((-1, l) for l in letters), ())[1:], 2)]
                    else:
                        e = 1 if a == b else -1
                        terms = [((), 1 if len(letters) % 2 else e), ((-1,), e if len(letters) % 2 else 1)]
                    nxt = defaultdict(int)
                    for w, c in poly.items():
                        for tail, coef in terms:
                            v = w
                            for l in tail:
                                v = append(v, l, s)
                            nxt[v] += c * coef
                    poly = {w: c for w, c in nxt.items() if c}
                for w, c in poly.items():
                    # Identify w with qw, after all cancellations.
                    v = w[1:] if w[:1] == (-1,) else w
                    mats[i, v][row, col] += c
    for mat in mats.values():
        assert all(mat[j, k] == 0 for j, k in zip(*np.nonzero(mat))
                   if j // d != k // d)
    return [m for m in mats.values() if np.any(m)]

def hom_dimension_bound(mats, start, prime=1009):
    # Solve A X = X B modulo a prime. This bounds the complex nullity
    # from above. The identity supplies the expected lower bound for End.
    d = len(mats[0]) // 3
    I = np.eye(d, dtype=np.int64)
    basis = {}
    for m in mats:
        a = m[:d, :d]
        b = m[start*d:(start+1)*d, start*d:(start+1)*d]
        rows = np.kron(a, I) - np.kron(I, b.T)
        for r in rows:
            r = r % prime
            while r.any():
                j = int((r != 0).argmax())
                if j not in basis:
                    basis[j] = r * pow(int(r[j]), -1, prime) % prime
                    break
                r = (r - r[j] * basis[j]) % prime
        if len(basis) == d*d - int(start == 0):
            break
    return d*d - len(basis)

def three():
    count = 0
    for s, choices in [(2, [(1,), (1, 1), (1, 1, 1)]),
                       (3, [(1,), (2,), (1, 2)])]:
        for n in range(1, 5):
            for runs in product(choices, repeat=n):
                mats = slices(runs, s)
                assert hom_dimension_bound(mats, 0) == 1
                assert hom_dimension_bound(mats, 1) == 0
                count += 1
    print("Three colors: End = 1, Hom = 0 in", count, "run lists")

# Signed multiplication table from the actual 2 by 2 matrices, with
# Gaussian integer entries. All arithmetic in these products is exact.
I = np.eye(2, dtype=complex)
X = 1j * np.array([[0, 1], [1, 0]])
Z = 1j * np.diag([1, -1])
P = [I, X, Z, X @ Z]
def index(m):
    for j, p in enumerate(P):
        for e in (1, -1):
            if np.array_equal(m, e*p):
                return e, j
    raise ValueError(m)
def word(labels):
    e, j = 1, 0
    for l in labels:
        a, j = mul[j, l]
        e *= a
    return e, j
mul = {(a, b): index(P[a] @ P[b]) for a, b in product(range(4), repeat=2)}
out = {(a, l, b): index(P[a] @ P[l] @ P[b].conj().T)
       for a, l, b in product(range(4), repeat=3)}
def nc(n):
    if n == 0:
        yield ()
        return
    for part in nc(n-1):
        yield part + ((n-1,),)
        for j, block in enumerate(part):
            if not any(min(b) < block[-1] < max(b) for b in part):
                yield part[:j] + (block + (n-1,),) + part[j+1:]

def check_pairings(k, parts):
    # Lemma 9.3. Start in the matrix unit basis of the pairing tensor.
    # Work with unnormalized transforms, so every number is a Gaussian
    # integer. The omitted factors are 2^(-k/2) for the Pauli coefficients
    # and 2^(-k) for the character transform.
    B = np.array([p.conj().reshape(4) for p in P])
    chi = np.array([[1 if (P[x] @ P[l] == P[l] @ P[x]).all() else -1
                     for l in range(4)] for x in range(4)])
    theta = np.array([word(t)[0] for t in product(range(4), repeat=k)]).reshape((4,)*k)
    def apply_local(matrix, tensor):
        for axis in range(k):
            tensor = np.moveaxis(np.tensordot(matrix, tensor, axes=([1],[axis])), 0, axis)
        return tensor
    for part in parts:
        successor = [None]*k
        for block in part:
            for j, t in enumerate(block):
                successor[t] = block[(j+1) % len(block)]
        coeffs = np.zeros((4,)*k, dtype=np.int64)
        for t in product(range(2),repeat=k):
            coeffs[tuple(2*t[j] + t[successor[j]] for j in range(k))] += 1
        output = apply_local(chi,theta * apply_local(B,coeffs))
        expected = np.zeros_like(coeffs)
        for colors in product(range(4),repeat=len(part)):
            x = [None]*k
            for block, color in zip(part,colors):
                for i in block:
                    x[i] = color
            expected[tuple(x)] = 2**(2*k-len(part))
        assert np.array_equal(output,expected)

def four():
    colors = range(4)
    count = 0
    for k, cat in enumerate((1, 2, 5, 14, 42), 1):
        parts = list(nc(k))
        assert len(parts) == len(set(parts)) == cat
        check_pairings(k,parts)
        for labels in product(colors, repeat=k):
            e, j = word(labels)
            for part in parts:
                a = 1
                for block in part:
                    sign, color = word(labels[t] for t in block)
                    if color:
                        a = 0
                        break
                    a *= sign
                if a:
                    assert not j and e == a
            if j or k > 4:
                continue
            for chain in product(colors, repeat=k+1):
                a, v = 1, []
                for t, l in enumerate(labels):
                    sign, c = out[chain[t], l, chain[t+1]]
                    a *= sign
                    assert c == chain[t] ^ l ^ chain[t+1]
                    v.append(c)
                b, z = word(v)
                rel, last = out[chain[0], 0, chain[-1]]
                assert z == last and a*b == e*rel
                count += 1
    print("Normalized pairing tensors and Pauli signs verified through degree 5 and", count, "quaternion chains through degree 4")

def complete(r, s):
    # The first two permutation matrices encode ranks only.
    ident = tuple(range(r))
    switch = (0, 2, 1) if r == 3 else ident
    rows = [(ident, (0,)*r), (switch, (1, 0, 0) if r == 3 else (1,)*r)]
    left = {(i, j): set(range(s)) for i in range(r) for j in range(r)}
    for p, v in rows:
        for j, i in enumerate(p):
            left[i, j].remove(v[j])
    for _ in range(r*s - 2):
        p = next(p for p in permutations(range(r)) if all(left[i, j] for j, i in enumerate(p)))
        rows.append((p, tuple(min(left[i, j]) for j, i in enumerate(p))))
        for j, i in enumerate(p):
            left[i, j].remove(rows[-1][1][j])
    ranks = np.zeros((r*s, r*s), dtype=int)
    for p, v in rows:
        for j, i in enumerate(p):
            for a in range(s):
                ranks[s*i + (a+v[j]) % s, s*j + a] += 1
    assert np.all(ranks == 1)

def height():
    for r in (3, 4):
        for s in range(2, 17):
            complete(r, s)
    good = []
    for triple in combinations(permutations(range(3)), 3):
        if all(len(set(col)) == 3 for col in zip(*triple)):
            signs = {sum(a > b for a, b in combinations(p, 2)) % 2 for p in triple}
            assert len(signs) == 1
            good.append(triple)
    assert len(good) == 2
    print("Heights: cyclic completions for s = 2,...,16 and both S3 cosets")

if __name__ == '__main__':
    three()
    four()
    height()
