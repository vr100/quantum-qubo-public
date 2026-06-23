# qubo-problems

Formulating problems as **Quadratic Unconstrained Binary Optimization (QUBO)** problems and solving them using ***qubolite*** and ***dwave simulator***

This is a superset of the [kakuro-qubo](https://github.com/vr100/kakuro_qubo) repo

## Problems covered:

* **Kakuro** -  solving a kakuro puzzle

* **Knights Tour** - a knight tries to traverse all the cells on a chess board (of size m x n), reaching each cell exactly once

* **Max Chess Pieces** - Given a chess board of size m x n, fill it with maximum number of pieces such that no piece is a threat to another

* **Nqueens** - Given a chess board of size n x n, place a queen on each row and each column such that no queen is a threat to another

## Approach:

(1) Each problem is formulated as a ***QUBO*** problem

(2) We try to find the penalty weights (using the ***penalty_solver*** script)

(3) We solve the problem using the found penalty weights (using the ***solver*** script)

## Set up environment

```shell
conda create -n quantum_qubo python=3.10 anaconda
conda activate quantum_qubo
python3 -m pip install numpy
python3 -m pip install qubolite igraph portion
python3 -m pip install dimod dwave-ocean-sdk
```

# Run the scripts

```shell
python3 -m kakuro.penalty_solver
python3 -m kakuro.solver

python3 -m knightstour.penalty_solver
python3 -m knightstour.solver

python3 -m maxpieceschess.penalty_solver
python3 -m maxpieceschess.solver

python3 -m nqueens.solver
```

## Notes:

* For each problem, there is a separate **README** file in its corresponding folder which provides references for formulating the problem as a QUBO problem and other specific details

## References:

* Evaluation of Sensitivity Analysis of Penalty Weights in QUBO ([link](https://dl.acm.org/doi/10.1145/3712255.3734285))

* Exact and Sequential Penalty Weights in Quadratic Unconstrained Binary Optimisation with a Digital Annealer ([link](https://dl.acm.org/doi/10.1145/3520304.3528925))
