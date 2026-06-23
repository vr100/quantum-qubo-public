## Solve chess max pieces problem using Qubolite or DWave Simulator

Formulating the max pieces on a chess board problem as a Quadratic Unconstrained Binary Optimization (QUBO) problem and solving it using qubolite library or dwave simulator

**Chess max piece problem:** Placing maximum number of chess pieces on a M x N board such that no piece threatens another piece

**Note:** Since there is no color or order on the board, the pawn piece is assumed to be capable of attacking both forward and backward diagonal neighbour pieces


**script:** [solver.py](https://github.com/vr100/qubo-problems/blob/main/maxpieceschess/solver.py)

## Finding penalty weights for chess max pieces problem

Finding penalty weights for chess max pieces QUBO with either Qubolite or Dwave simulator

Note: This script also applies the penalty weights and solves the problem

**script:** [penalty_solver.py](https://github.com/vr100/qubo-problems/blob/main/maxpieceschess/penalty_solver.py)


**References:**

* A QUBO Formulation for the Generalized LinkedIn Queens and Takuzu/Tango Game ([link](https://arxiv.org/abs/2410.06429))
    * refer to section 2.6 ("Chess Piece Problems")
