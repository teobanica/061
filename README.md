# Fourier liberation and matrix models for graph symmetries

Run `python3 check.py` with Python 3.10 or later and NumPy, with assertions enabled.
The computation uses only integers. It regenerates the 3 undirected edge lists in the
script directory. Each line contains the 2 endpoints of one edge, numbered from 0.

| File | Vertices | Edges | Construction |
| --- | ---: | ---: | --- |
| X10.edges | 10 | 18 | A plane and 3 pairs in Section 3 |
| X20.edges | 20 | 60 | The 5 planes in Section 5 |
| X114.edges | 114 | 389 | The 2 magic squares in Section 6 |

In the first graph the plane has numbers 0 through 3 in little-endian bit order,
followed by A1, A2 and B. In the second graph the blocks are A, B, C, D and L,
with the first sign indexed by the low bit. In the third graph the 2 distinguished
vertices are 0 and 1, followed by the 24 assignments of sheet 0 and those of
sheet 1. Each sheet lists the 3 rows followed by the 3 columns. Assignments are
ordered by the first 2 signs, with +1 before −1. The last 64 vertices correspond
to ordered pairs from the first 2 rows of the 2 sheets, in lexicographic order.

The tests cover connectivity, degrees, the scaled projection identities, row and
column sums, commutation with adjacency and the balanced ranks. The 10-vertex
test uses a particular balanced point and checks the binary incidence Gram
identity for ranks 2 through 7. The 20-vertex test compares all ordered pair
supports with the classical group and evaluates the distinguishing triple.
The 114-vertex test also checks the nonsymmetric tensor and orthogonality of
the 256 first tensor legs. For Proposition 6.4 it constructs the graph with
both signs positive and checks the 32 irreducible isomorphisms in dimension 4.
For Proposition 6.5 it verifies the twisted product, adjoints, exchange and
coproduct signs on the full Pauli basis. It then expands both summands of the
114-vertex action in the coset bases and tests the coproduct on all entries.
All computations in this script use integer arithmetic.
The function `odd()` in `check.py` generates the groups of orders 32 and 243.
The proofs of universality and generation are in the paper.

Run `python3 wreath.py` for Sections 8 through 10. It requires the same setup.

* In Section 8 the test expands the restricted matrices in the group algebra
  of the free product of a cyclic group and an involution. Identifying words
  that differ by an initial involution gives the slices. Commutant equations
  modulo 1009 bound the complex dimensions from above. The identity matrix
  gives the lower bound for the endomorphisms. By symmetry it suffices to
  compare starting colors 0 and 1. For one to four runs the lists are drawn
  from (1), (1,1), (1,1,1) at order 2 and (1), (2), (1,2) at order 3.
* In Section 9 the program forms the signed multiplication table from the
  Pauli matrices. For every noncrossing partition through degree 5 it
  constructs the pairing vector in matrix units, applies the Pauli and
  character changes of basis and checks the exact normalization in Lemma 9.3.
  It also checks all sign products through degree 5 and all label lists of
  sum zero with every quaternion index chain through degree 4.
* In Section 10 it checks the two possible supports of balanced triples on
  three letters. It also completes the coordinate ranks for three and four
  copies at all cyclic orders from 2 to 16 by successive perfect matchings.

Run `python3 pauli.py` for Sections 9, 11 and 12 with the same setup.

* The first test verifies the Fourier lines and the extreme weight row for
  16,395 alternating products of lengths 2 through 8. It uses symmetric powers
  1 through 3, with matrices over the Gaussian integers reduced modulo 1009.
  One of the three inner letters has equal evaluations and is allowed in the
  tail of the product.
* The incidence test constructs the 43 planes and 135 pairs of the graph Z.
  It checks the signs on each plane, the covering of all nonzero singular
  vectors and connectivity of the 958-vertex core before the paths are added.
* The remaining tests verify the Fourier sums in dimensions 6 and 8 over
  the binary field, the rank obstruction for 16 characters, the explicit
  list of 32 characters and the row ranks in the three-copy construction
  for every distinguished row and heights 3 through 8.

## Independent calculations

The subdirectory `independent` contains Claude's separate computations for
the reports on versions 3 and 5. The Python files are supplied as received.
They need NumPy, NetworkX and pynauty. The other three scripts need only NumPy.

From the directory containing this README run

```sh
python3 independent/intermediate.py
python3 independent/klein.py
python3 independent/square.py
python3 independent/twist.py
python3 independent/pauli4.py
python3 independent/wreath_check.py
```

The script `twist.py` constructs the graph with both signs positive, checks
the quantum isomorphism in dimension 4 and tests the coproduct numerically
on all 114 × 114 entries in the four combinations of cosets. It also runs
`square.py` on import. The expected result for ordinary graph isomorphism
is False. The exact coproduct check is in `check.py`.

These programs print their results. The fixed space comparisons in
`wreath_check.py` use numerical singular values. The control at the end
omits the exchange on three copies and is expected to give 48 versus 45
and 236 versus 196 in degrees 4 and 5. The 20-vertex graph has 52 orbitals
and the dimensions in degree 3 are 698 and 704, quantum and classical.

The checks cover finite instances. The proofs in the paper do not use the code.
