# Solving chess knights tour problem using Qubolite and Dwave Simulator

**Knights tour** is a hamiltonian path problem where a knight tries to traverse all the cells on a chess board, reaching each cell exactly once

Each cell ***(p,q)*** in the board is marked as a vertex ***i***  of a graph. An edge exists between two vertices ***i1*** and ***i2*** if a knight present in ***i1*** can move to the position ***i2***. We solve the knight tour problem by finding the **hamiltonian path** in this graph

Two approaches are implemented here: **Vertices**, **Edges**

## Vertices approach:

In this approach, we model the qubo variables as ***x\_i\_j*** where ***i*** represents a vertex (i.e. cell) on the board and ***j*** represents the position assigned to the vertex ***i*** in the hamiltonian path

## Edges approach:

In this approach, we model the edges as the qubo variables ***x\_a\_b*** where ***a,b*** are the vertices (i.e. cell) on the board. The variable ***x\_a\_b*** is assigned the value **1** if it is chosen for the hamiltonian path solution else it is given a value **0**. (Note: The edge ***a,b*** denotes that there exists a valid move for knight from ***a*** to ***b***.)

The number of variables in this approach is smaller than the vertices approach. Also, since this approach incorporates only valid edges, the edge validity constraint is not required.


## **Scripts:**

* [penalty_solver.py](https://github.com/vr100/qubo-problems/blob/main/knightstour/penalty_solver.py)

* [solver.py](https://github.com/vr100/qubo-problems/blob/main/knightstour/solver.py)

## **References:**

* Solving the Hamiltonian Cycle Problem using a Quantum computer ([link](https://dl.acm.org/doi/10.1145/3290688.3290703)) - (refer to section 3.1 - QUBO formulation of HCP)

* Algorithmic QUBO Formulations for k-SAT and Hamiltonian Cycles ([link](https://arxiv.org/abs/2204.13539)) - (refer to section 5 - Algorithmic QUBO formulation for Hamiltonian Cycle)


## Note:

Solutions for all the [samples](https://github.com/vr100/qubo-problems/blob/main/knightstour/samples.py) were found using Edges approach on dwave. Solution could be found for only some samples in other configurations.

* Refer [penalty_values.py](https://github.com/vr100/qubo-problems/blob/main/knightstour/penalty_values.py)

* To run the **vertices** approach, change the **SOLVER_TYPE** to ***vertices*** in the [problem\_config.json](https://github.com/vr100/qubo-problems/blob/main/configs/knightstour/problem_config.json). Also change the **VERIFY_STEPS** to ***3000*** in the [penalty\_solver\_overrides.json](https://github.com/vr100/qubo-problems/blob/main/configs/knightstour/penalty_solver_overrides.json)
