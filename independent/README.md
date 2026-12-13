# Independent checks for fourier-3 and fourier-5

Independent verification code for "Fourier liberation and matrix models for graph symmetries".
Requires Python 3 with numpy, networkx and pynauty (pip install pynauty).

- common.py: shared helpers (automorphism groups via nauty, 2-dim Weisfeiler-Leman closure, magic matrix tests)
- intermediate.py: Section 3, the 10-vertex graph and the Gram matrix 2^(r-2)(I+J)
- klein.py: Section 5, the 20-vertex graph X, the Pauli model of E, orbitals and fixed spaces up to degree 3
- square.py: Sections 6-7, the 114-vertex graph Y, the 16-dim exchange summand and the height 1 model
- twist.py: Section 6, Propositions 6.4 and 6.5. Builds the graph Y_0,
  checks a quantum isomorphism in dimension 4 and tests the coproduct in
  the twisted coset basis using five pairs of random linear combinations
  with fixed seed 1. This script imports common.py and square.py, and
  runs the square.py tests in the process.
- wreath_check.py: Sections 8-9, fixed spaces of <S_3,K_1> and <S_4^+,L^(1)> against decorated noncrossing tensors
- pauli4.py: Section 12, the real Pauli group on 4 qubits, the graph Z before paths and Lemma 12.2

For the additional checks in twist.py, the expected graph Y_0 has
114 vertices, 389 edges, 512 automorphisms, 293 orbitals and 293 classes
in the coherent closure. The expected answer for ordinary isomorphism
with Y is False. The quantum isomorphism and coproduct tests give True.
