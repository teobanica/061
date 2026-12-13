"""Reproduce the three graphs and matrix models, with integer arithmetic."""
from itertools import product, combinations
from pathlib import Path
import numpy as np

I = lambda n: np.eye(n, dtype=np.int64)
X = np.array([[0,1],[1,0]], dtype=np.int64)
Z = np.diag([1,-1]).astype(np.int64)
kron = np.kron
bits = list(product(range(2), repeat=2))
def join(d,i,j):
    assert i != j
    d[i,j] = d[j,i] = 1

def validate(d, U, scale, translations, orbits):
    n, _, k, _ = U.shape
    assert np.array_equal(d,d.T) and not d.diagonal().any()
    visited = {0}
    for _ in range(n):
        visited |= {int(j) for i in visited for j in np.flatnonzero(d[i])}
    assert len(visited)==n
    assert np.array_equal(U.swapaxes(-1,-2), U)
    assert np.array_equal(U@U, scale*U)
    for i in (0,1):
        assert (U.sum(axis=i)==scale*I(k)).all()
    V = U.transpose(2,3,0,1)
    assert np.array_equal(V@d,d@V)
    # P counts the chosen classical summands.
    P = np.zeros_like(d)
    for p in translations:
        assert sorted(p)==list(range(n)) and np.array_equal(d[np.ix_(p,p)],d)
        P[p, np.arange(n)] += 1
    assert (np.trace(U,axis1=-2,axis2=-1)%scale==0).all()
    R = np.trace(U,axis1=-2,axis2=-1)//scale
    dim = 2*k if n==114 else k
    if n==20:
        assert np.array_equal(P,R)
    elif n==114:
        R += P
    assert sorted(len(o) for o in orbits)=={10:[2,2,2,4],20:[4]*5,114:[2]+[8]*6+[16,16,32]}[n]
    H = np.zeros_like(d)
    for o in orbits:
        H[np.ix_(o,o)]=dim//len(o)
    assert np.array_equal(R,H)
    edges=list(zip(*np.where(np.triu(d,1))))
    out=Path(__file__).with_name('X%d.edges'%n)
    out.write_text(''.join(f'{i} {j}\n' for i,j in edges))
    print(n, 'vertices,',len(edges),'edges, degrees',dict(zip(*[a.tolist() for a in np.unique(d.sum(axis=0),return_counts=True)])))
    print('   matrix size', k, 'balanced size',dim,'orbits',list(map(len,orbits)))

def small():
    d=np.zeros((20,20),dtype=np.int64)
    U=np.zeros((20,20,4,4),dtype=np.int64)
    a,b,c,e=kron(X,I(2)),kron(Z,I(2)),kron(I(2),X),kron(I(2),Z)
    pairs=[(a,c),(b,e),(a,e),(b,c),(a@c,b@e)]
    assert np.array_equal(a@e@b@c@a@c@b@e,-I(4))
    # Character indices use bit 0 for the first displayed operator.
    blocks=[list(range(4*i,4*i+4)) for i in range(5)]
    for i,(l,r) in enumerate(pairs):
        assert np.array_equal(l@r,r@l)
        for x,y in product(range(4),repeat=2):
            t=x^y
            U[4*i+x,4*i+y]=(I(4)+(-1)**(t%2)*l)@(I(4)+(-1)**(t//2)*r)
            if t in ([1],[1,2],[],[1],[1,2])[i]:
                join(d,4*i+x,4*i+y)
    parity=[0,1,1,0]
    for x,y in product(range(4),repeat=2):
        if x%2==y%2: join(d,x,8+y)
        if x//2==y//2: join(d,x,12+y)
        if parity[x]==y%2: join(d,x,16+y)
        if x//2==y//2: join(d,4+x,8+y)
        if x%2==y%2: join(d,4+x,12+y)
        if parity[x]==y//2: join(d,4+x,16+y)
    def permutation(x,y,z,t):
        shifts=(x+2*z,y+2*t,x+2*t,y+2*z,(x^z)+2*(y^t))
        return [i^shifts[i//4] for i in range(20)]
    group=[permutation(*v) for v in product(range(2),repeat=4)]
    assert all(np.array_equal(d[np.ix_(p,p)],d) for p in group)
    chosen=[permutation(x,x,y,x^y) for x,y in bits]
    def supports(magic):
        return {(i,j) for i,j in zip(*np.where(magic.any(axis=(-2,-1))))}
    # For every input pair the two-point supports agree.
    for j,l in product(range(20),repeat=2):
        assert supports(U[:,j,None]@U[None,:,l])=={(p[j],p[l]) for p in group}
    validate(d,U,4,chosen,blocks)

def shifts(k):
    # The upper left signs a,b,c,d are numbered from the low bit.
    a,b,c,d = [(k >> i) & 1 for i in range(4)]
    return [2*x+y for x,y in ((a,b),(c,d),(a^c,b^d),(a,c),(b,d),(a^b,c^d))]

def translation(k):
    p = list(range(114))
    for s, local in enumerate((k%16, k//16)):
        for h, shift in enumerate(shifts(local)):
            for j in range(4):
                p[2+24*s+4*h+j] = 2+24*s+4*h+(j^shift)
    for x,y in product(range(8),repeat=2):
        p[50+8*x+y] = 50+8*(p[2+x]-2)+(p[26+y]-26)
    return np.array(p)

def coproduct(d, exchange, W, flip):
    # Express the 114-by-114 action as sum A[i,x] tensor f_x^i.
    # Keep 16*A integral. The character table uses the same bit order
    # as the Pauli basis W of the exchange summand.
    n = len(d)
    A = np.zeros((2,256,n,n), dtype=np.int64)
    chars = np.array([(-1)**k.bit_count() for k in range(256)],dtype=np.int64)
    T = np.arange(256)
    for k in T:
        p = translation(k)
        assert np.array_equal(d[np.ix_(p,p)],d)
        A[0][:,p,np.arange(n)] += chars[k&T,None]
    # The input matrix exchange is already multiplied by 16.
    # Its Pauli coefficients are obtained by Hilbert-Schmidt pairing.
    Wflat = W.reshape(256,256)
    assert np.array_equal(Wflat @ Wflat.T,16*I(256))
    A[1] = (Wflat @ exchange.reshape(n*n,256).T).reshape(256,n,n)
    assert (A%16==0).all()
    A //= 16
    assert np.array_equal(A[0].sum(axis=0),16*I(n))
    # For every l,j,x,y test
    # A[l,x] A[j,y] = delta(x,tau^j y) A[l+j,y] (before scaling).
    # Inactive coefficients must vanish for both corners and for both
    # orders of the sheets. Multiply only on the active row/column sets.
    active = np.any(A!=0,axis=(2,3))
    assert np.array_equal(active[0],active[1])
    assert np.array_equal(active[0],active[0,flip])
    labels = np.flatnonzero(active[0])
    rows = {(i,x):np.flatnonzero(A[i,x].any(axis=1)) for i in (0,1) for x in labels}
    cols = {(i,x):np.flatnonzero(A[i,x].any(axis=0)) for i in (0,1) for x in labels}
    for l,j in bits:
        for x,y in product(labels,repeat=2):
            r,c = rows[l,x],cols[j,y]
            test = A[l,x,r,:] @ A[j,y][:,c]
            if x == (flip[y] if j else y):
                full = np.zeros((n,n),dtype=np.int64)
                full[np.ix_(r,c)] = test
                assert np.array_equal(full,16*A[l^j,y])
            else:
                assert not test.any()
    print("   full coproduct verified on 114 vertices,",len(labels),"active labels per summand")

def twist(d, lines, exchange):
    # Source Y0 and target Y. Only the incidence in position (3,3) on
    # sheet 1 changes. The ordering by the first two signs is unchanged.
    d0 = d.copy()
    row, col = slice(34, 38), slice(46, 50)
    d0[row, col] = 1 - d[row, col]
    d0[col, row] = d0[row, col].T
    assert np.triu(d0, 1).sum() == 389
    # The ordinary sheet exchange of Y0 transposes the pair labels.
    swap = [1, 0] + list(range(26, 50)) + list(range(2, 26))
    swap += [50+8*y+x for x, y in product(range(8), repeat=2)]
    assert np.array_equal(d0[np.ix_(swap, swap)], d0)
    assert not np.array_equal(d[np.ix_(swap, swap)], d)
    # Store four times the magic matrix of the quantum isomorphism.
    U = np.zeros((114, 114, 4, 4), dtype=np.int64)
    for j in range(26):
        U[j, j] = 4*I(4)
    for h, (a, b, _) in enumerate(lines):
        for x, y in product(range(4), repeat=2):
            t = x ^ y
            U[26+4*h+y, 26+4*h+x] = (I(4)+(-1)**(t//2)*a) @ (I(4)+(-1)**(t%2)*b)
    for x, y, z in product(range(8), repeat=3):
        U[50+8*x+z, 50+8*x+y] = U[26+z, 26+y]
    assert np.array_equal(U.swapaxes(-1,-2), U)
    assert np.array_equal(U@U, 4*U)
    assert all((U.sum(axis=i) == 4*I(4)).all() for i in (0,1))
    M = U.transpose(2,3,0,1)
    assert np.array_equal(d@M, M@d0)

    # All irreducible isomorphisms are obtained by permuting the input
    # columns. Those permutations preserve the magic relations.
    signatures = set()
    for k, j in product(range(16),range(2)):
        p = translation(k)
        if j:
            p = p[swap]
        assert np.array_equal(np.sort(p),np.arange(114))
        assert np.array_equal(d0[np.ix_(p,p)],d0)
        V = U[:,p]
        M = V.transpose(2,3,0,1)
        assert np.array_equal(d@M,M@d0)
        # Read off the preimage of f_0 and of the zero assignments in
        # the two classical rows. These three inputs separate the classes.
        sig = []
        for output in (0,2,6):
            preimage = np.flatnonzero(V[output].any(axis=(-2,-1)))
            assert len(preimage)==1
            assert np.array_equal(V[output,preimage[0]],4*I(4))
            sig.append(int(preimage[0]))
        signatures.add(tuple(sig))
    assert len(signatures)==32
    print("Y0 to Y: all 32 irreducible isomorphisms in M4 verified")

    # In each 4-bit label the bits from low to high are a,b,c,d.
    # The two low-order Pauli generators are the two flips.
    a,b = lines[0][:2]
    c,e = lines[1][:2]
    words = [I(4)]
    for g in (a,b,c,e):
        words += [W@g for W in words]
    W = np.array([kron(words[t%16], words[t//16]) for t in range(256)])
    T = np.arange(256)
    flip = (T%16)*16 + T//16
    def omega(x,y):
        return 1-2*((((x>>7)&(y>>4)) ^ ((x>>6)&(y>>5))) & 1)
    kappa = omega(T[:,None],T) * omega(flip[:,None],flip)
    for i in T:
        assert np.array_equal(W[i] @ W, kappa[i,:,None,None]*W[T^i])
    assert np.array_equal(W.transpose(0,2,1), kappa.diagonal()[:,None,None]*W)
    # The ordered products in the coproduct have source labels t and
    # left labels tau^eta(t). Changing sheet order only exchanges the
    # two commuting matrix factors.
    S = I(16).reshape(4,4,16).swapaxes(0,1).reshape(16,16)
    assert np.array_equal(S @ W @ S, W[flip])
    signs = [np.ones_like(kappa), kappa]
    for delta, eta in bits:
        left = flip if eta else T
        assert np.array_equal(signs[delta][np.ix_(left,left)]*signs[eta], signs[delta^eta])
    print("   Pauli twist, adjoint and coproduct signs verified")
    coproduct(d, exchange, W, flip)



def large():
    d=np.zeros((114,114),dtype=np.int64)
    U=np.zeros((114,114,16,16),dtype=np.int64)
    # Local labels are triples of signs. Indices 0,1,2 are rows, 3,4,5 columns.
    def labels(s,i):
        return [(x,y,(-1)**(s*(i==5))*x*y) for x,y in product([1,-1],repeat=2)]
    def ix(s,i,j): return 2+24*s+4*i+j
    def cell(x,y): return 50+8*x+y
    join(d,0,1)
    for s in range(2):
        for i,j in product(range(6),range(4)): join(d,s,ix(s,i,j))
        for i,j in product(range(3),repeat=2):
            for x,r in enumerate(labels(s,i)):
                for y,c in enumerate(labels(s,3+j)):
                    if r[j]==c[i]: join(d,ix(s,i,x),ix(s,3+j,y))
        for i in (1,2,4):
            for x,y in combinations(range(4),2): join(d,ix(s,i,x),ix(s,i,y))
    for i in (2,5):
        for x,y in product(range(4),repeat=2): join(d,ix(0,i,x),ix(1,i,y))
    for x,y in product(range(8),repeat=2):
        join(d,cell(x,y),2+x)
        join(d,cell(x,y),26+y)
    a,b,c,e=kron(X,I(2)),kron(I(2),X),kron(I(2),Z),kron(Z,I(2))
    square=[[a,b,a@b],[c,e,c@e],[a@c,b@e,a@c@b@e]]
    lines=square+list(zip(*square))
    for i,(l,r,t) in enumerate(lines):
        assert np.array_equal(l@r@t,(-1)**(i==5)*I(4))
        for f,g in combinations([l,r,t],2): assert np.array_equal(f@g,g@f)
    for s in range(2):
        U[1-s,s]=16*I(16)
        for i,(l,r,t) in enumerate(lines):
            for x,u in enumerate(labels(s,i)):
                for y,v in enumerate(labels(1-s,i)):
                    P=(I(4)+u[0]*v[0]*l)@(I(4)+u[1]*v[1]*r)
                    assert np.array_equal(t@P,u[2]*v[2]*P)
                    U[ix(1-s,i,y),ix(s,i,x)]=4*(kron(P,I(4)) if s==0 else kron(I(4),P))
    for x,y,t,u in product(range(8),repeat=4):
        P=U[26+u,2+x]@U[2+t,26+y]
        assert not (P%16).any()
        U[cell(t,u),cell(x,y)]=P//16
    # Compress the twice-applied coproduct at one Fourier coefficient.
    A=sum(labels(0,0)[y][0]*U[ix(0,0,y),ix(1,0,0)] for y in range(4))//16
    B=sum(labels(1,0)[y][0]*U[ix(1,0,y),ix(0,0,0)] for y in range(4))//16
    assert not np.array_equal(kron(A,B),kron(B,A))
    # First legs of the 256 products used in Theorem 6.3.
    words=[I(16)]
    for h in (a,b,c,e):
        for g in (kron(h,I(4)),kron(I(4),h)):
            words += [M@g for M in words]
    W=np.array(words).reshape(256,256)
    assert np.array_equal(W@W.T,16*I(256))
    def permutation(v,w):
        p=list(range(114))
        for s,(x,y) in enumerate((v,w)):
            shifts=[(x,y),(y,x^y),(x^y,x)]*2
            for i,(l,r) in enumerate(shifts):
                for j in range(4): p[ix(s,i,j)] = ix(s,i,j^(2*l+r))
        for x,y in product(range(8),repeat=2):
            p[cell(x,y)]=cell(p[2+x]-2,p[26+y]-26)
        return p
    chosen=[permutation(v,w) for v,w in product(bits,repeat=2)]
    orbits=[[0,1]]+[[ix(s,i,j) for s,j in product(range(2),range(4))] for i in range(6)]
    for r in range(3):
        orbits.append([cell(x,y) for x,y in product(range(8),repeat=2) if x//4+y//4==r])
    validate(d,U,16,chosen,orbits)
    twist(d, lines, U)

def ten():
    # Points 0..3 have bits (i mod 2, i//2). The three pairs follow.
    d=np.zeros((10,10),dtype=np.int64)
    for i in range(4):
        for j in (4+i%2,6+i//2,8,9): join(d,i,j)
    join(d,6,7)
    join(d,8,9)
    assert d.sum(axis=1).tolist()==[4]*4+[2,2,3,3,5,5]
    for x,y,z in product(range(2),repeat=3):
        q=[i^(x+2*y) for i in range(4)]+[4+x,5-x,6+y,7-y,8+z,9-z]
        assert np.array_equal(d[np.ix_(q,q)],d)
    # A finite-dimensional balanced (not asserted faithful) test point.
    h=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
    U=np.zeros((10,10,4,4),dtype=np.int64)
    for i,j in product(range(4),repeat=2):
        U[i,j]=4*I(4)[[i^j]].T@I(4)[[i^j]]
    for start,s in [(4,np.diag(h[1])),(6,np.diag(h[2])),(8,kron(I(2),X))]:
        for i,j in bits: U[start+i,start+j]=2*(I(4)+(-1)**(i^j)*s)
    validate(d,U,4,[],[list(range(4)),[4,5],[6,7],[8,9]])
    for r in range(2,8):
        A=np.array([[(v&w).bit_count()%2 for v in range(1,2**r)]
                    for w in range(1,2**r)],dtype=np.int64)
        assert np.array_equal(A@A.T,2**(r-2)*(I(len(A))+1))

def odd():
    # The concrete group in Section 5, with a final central coordinate.
    for p in (2,3):
        def mul(u,v):
            t=list((a+b)%p for a,b in zip(u,v))
            t[4]=(t[4]+u[0]*v[1]-u[2]*v[3])%p
            return tuple(t)
        gens=[tuple(v.tolist()) for v in I(5)[:4]]
        a,b,c,e=gens
        one=(0,)*5
        for g in gens:
            z=one
            for _ in range(p): z=mul(z,g)
            assert z==one
        for g,h in [(a,c),(b,e),(a,e),(b,c),(mul(a,c),mul(b,e))]:
            assert mul(g,h)==mul(h,g)
        found={one}
        queue=[one]
        while queue:
            u=queue.pop()
            for g in gens:
                v=mul(u,g)
                if v not in found:
                    found.add(v)
                    queue.append(v)
        assert len(found)==p**5
        assert mul(a,b)!=mul(b,a)
        print('p =',p,'group size',len(found))

if __name__=='__main__':
    odd()
    ten()
    small()
    large()
