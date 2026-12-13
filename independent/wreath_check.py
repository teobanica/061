"""Sections 8-9: low degree checks of  Z_m wr_* S_3 = <S_3, K_1>  and  Z_m wr_* S_4^+ = <S_4^+, L^(1)>,
comparing fixed spaces of the generated quantum group with the decorated noncrossing tensors."""
import itertools, numpy as np, sys

def set_partitions(k):
    if k == 0: yield []; return
    for p in set_partitions(k - 1):
        for i in range(len(p)):
            yield p[:i] + [p[i] + [k - 1]] + p[i + 1:]
        yield p + [[k - 1]]
def noncrossing(p):
    for B1, B2 in itertools.combinations(p, 2):
        for a, c in itertools.product(B1, B1):
            for b, d in itertools.product(B2, B2):
                if a < b < c < d: return False
    return True

def null_dim(C, tol=1e-8):
    if C.shape[0] == 0: return C.shape[1]
    s = np.linalg.svd(C, compute_uv=False)
    return C.shape[1] - int((s > tol * max(1, s[0])).sum())
def rank(M, tol=1e-8):
    s = np.linalg.svd(M, compute_uv=False); return int((s > tol * max(1, s[0])).sum())

def apply_legs(T, F, k, N):
    """apply the matrix F to every one of the k legs of T (shape N^k x c)"""
    c = T.shape[1]; X = T.reshape([N] * k + [c])
    for leg in range(k):
        X = np.moveaxis(np.tensordot(F, X, axes=([1], [leg])), 0, leg)
    return X.reshape(N ** k, c)

def run(m, r, k, outer_free, exchange=True):
    N = r * m; w = np.exp(2j * np.pi / m)
    pt = lambda col, x: col * m + x
    colors = list(itertools.product(range(r), repeat=k))
    # basis of the outer fixed space (inner legs arbitrary)
    if outer_free:
        parts = [p for p in set_partitions(k) if noncrossing(p)]
    else:   # classical S_r: orbits of S_r on colour tuples = partitions with <= r blocks
        parts = [p for p in set_partitions(k) if len(p) <= r]
    cols = []
    for p in parts:
        lab = [0] * k
        for bi, B in enumerate(p):
            for x in B: lab[x] = bi
        if outer_free:
            ok = lambda c: all(c[x] == c[y] for B in p for x in B for y in B)
        else:   # exact partition: c[x]=c[y] iff same block
            ok = lambda c: all((c[x] == c[y]) == (lab[x] == lab[y]) for x in range(k) for y in range(k))
        cvec = [c for c in colors if ok(c)]
        for inner in itertools.product(range(m), repeat=k):
            v = np.zeros(N ** k)
            for c in cvec:
                v[np.ravel_multi_index([pt(c[j], inner[j]) for j in range(k)], [N] * k)] = 1
            cols.append(v)
    Bmat = np.array(cols).T
    # Fourier basis of the group dual K_1 (r=3) or L^(1) (r=4): weights as words
    F = np.zeros((N, N), complex); wt = [None] * N
    for x in range(m):                      # copy 0: characters of Z_m, weight g^x
        for y in range(m): F[pt(0, x), pt(0, y)] = w ** (x * y) / np.sqrt(m)
        wt[pt(0, x)] = ('g', x)
    if r == 3 and exchange:                 # copies 1,2: sum (weight 1) and difference (weight h)
        for y in range(m):
            F[pt(1, y), pt(1, y)] = F[pt(1, y), pt(2, y)] = 1 / np.sqrt(2); wt[pt(1, y)] = ('h', 0)
            F[pt(2, y), pt(1, y)] = 1 / np.sqrt(2); F[pt(2, y), pt(2, y)] = -1 / np.sqrt(2); wt[pt(2, y)] = ('h', 1)
    else:
        for c in range(1, r):
            for y in range(m): F[pt(c, y), pt(c, y)] = 1; wt[pt(c, y)] = ('h', 0)
    def reduces_to_one(word):
        st = []
        for (s, e) in word:
            mod = m if s == 'g' else 2
            e %= mod
            if e == 0: continue
            if st and st[-1][0] == s:
                e2 = (st[-1][1] + e) % mod; st.pop()
                if e2: st.append((s, e2))
            else: st.append((s, e))
        return not st
    bad = [i for i, idxs in enumerate(itertools.product(range(N), repeat=k)) if not reduces_to_one([wt[j] for j in idxs])]
    C = apply_legs(Bmat.astype(complex), F, k, N)[bad]
    gen_dim = null_dim(np.vstack([C.real, C.imag]))
    # decorated noncrossing tensors for the free wreath product
    dec = []
    for p in set_partitions(k):
        if not noncrossing(p): continue
        # decoration basis: on each block, orbits of the diagonal Z_m action on inner labels
        for orbs in itertools.product(*[sorted({tuple(sorted(tuple((a + s) % m for a in lab) for s in range(m)))
                                                for lab in itertools.product(range(m), repeat=len(B))}) for B in p]):
            v = np.zeros(N ** k)
            for colB in itertools.product(range(r), repeat=len(p)):
                for labs in itertools.product(*orbs):
                    idxs = [0] * k
                    for B, cB, lab in zip(p, colB, labs):
                        for x, a in zip(B, lab): idxs[x] = pt(cB, a)
                    v[np.ravel_multi_index(idxs, [N] * k)] = 1
            dec.append(v)
    Dm = np.array(dec).T
    return gen_dim, rank(Dm)

for (m, r, kmax) in [(2, 3, 5), (3, 3, 4), (2, 4, 4), (3, 4, 3)]:
    for k in range(1, kmax + 1):
        g, d = run(m, r, k, outer_free=(r == 4))
        print(f"L=Z_{m}, r={r}, degree {k}: generated group fix dim {g}, decorated NC span {d}", "OK" if g == d else "DIFFERENT")
        sys.stdout.flush()

# control: <S_3, L^(1)> without the exchange is strictly smaller than L wr_* S_3 (Section 8)
for k in range(1, 6):
    g, d = run(2, 3, k, outer_free=False, exchange=False)
    print(f"control <S_3, L^(1)>, L=Z_2, degree {k}: fix dim {g}, decorated NC span {d}")
