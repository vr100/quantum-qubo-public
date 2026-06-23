from . import samples
from . import constants
import core
from core import qubo_problem as qp
from core import qubo_error as qe

import numpy as np
import copy

# References:
# Solving sudoku using Qubo
#     https://arxiv.org/abs/2403.04816

VERIFY_TOLERANCE = 0.0001

class KakuroProblem(qp.QuboProblem):

  def __init__(self, config, index, penalties):
    self.orig_puzzle, self.puzzle, self.lambdas = None, None, None
    self.cell_map, self.var_map = {}, {}
    self.G, self.Q = None, None
    self.H, self.H_const = None, None
    self.setup_problem(index, penalties)
    self.build_qubo_matrix()

  def process_clues(self):
    runs, clues = self.puzzle
    for run in runs:
      cells, clue_sum, run_clues = run["cells"], run["sum"], {}
      for clue_cell in clues:
        if clue_cell in cells:
          cells.remove(clue_cell)
          clue_value = clues[clue_cell]
          clue_sum -= clue_value
          run_clues[clue_cell] = clue_value
      run["cells"], run["sum"], run["clues"] = cells, clue_sum, \
        run_clues

  def find_possible_cell_values(self):
    cell_map, runs = {}, self.puzzle[0]
    for run in runs:
      cells, skip_k = run["cells"], set(run["clues"].values())
      for cell in cells:
        prev_k = cell_map[cell] if cell in cell_map \
          else set(range(1,10))
        cell_map[cell] = prev_k - skip_k
    for cell in cell_map:
      cell_map[cell] = sorted(cell_map[cell])
    self.cell_map = cell_map

  def make_var_name(self, i, j, k):
    return f"z_{i}_{j}_{k}"

  def setup_variables(self):
    variables, var_indices = [], {}
    for cell in self.cell_map:
      i,j = cell
      allowed_k = self.cell_map[cell]
      for k in allowed_k:
        var_name = self.make_var_name(i, j, k)
        var_indices[var_name] = (len(variables),i,j,k)
        variables.append(var_name)
    self.var_map = var_indices

  def setup_problem(self, index, penalties):
    self.orig_puzzle = samples.puzzles[index] 
    self.puzzle = copy.deepcopy(self.orig_puzzle)
    self.lambdas = penalties
    self.process_clues()
    self.find_possible_cell_values()
    self.setup_variables()

  def get_qubo_shape(self):
    n_vars = len(self.var_map)
    shape = (n_vars, n_vars)
    return shape

  def get_zero_qubo(self):
    shape = self.get_qubo_shape()
    return np.zeros(shape)

  def get_all_vars_in_a_run(self, run):
    cells, variables = run["cells"], []
    for cell in cells:
      (i,j), allowed_k = cell, self.cell_map[cell]
      for k in allowed_k:
        var_name = self.make_var_name(i,j,k)
        variables.append(var_name)
    return variables

  def get_sum_clue_objective(self):
    H = self.get_zero_qubo()
    H_constant = 0
    # lambda for sum is 1
    # since it is part of objective function
    ls, runs = 1, self.puzzle[0]
    n_cells = len(self.cell_map)
    for run in runs:
      clue_sum = run["sum"]
      run_vars = self.get_all_vars_in_a_run(run)
      H_constant += ls * (clue_sum**2)
      for var in run_vars:
        index, i, j, k = self.var_map[var]
        H[index][index] += ls * k * (k - 2 * clue_sum)
        for that_var in run_vars:
          that_index, that_i, that_j, that_k = self.var_map[that_var]
          if index < that_index:
            H[index][that_index] += ls * 2 * k * that_k
    self.H, self.H_const = H, H_constant
    return H

  def get_no_duplicate_constraint(self):
    G = self.get_zero_qubo()
    _, ld = self.lambdas
    runs = self.puzzle[0]
    for run in runs:
      run_vars = self.get_all_vars_in_a_run(run)
      for var in run_vars:
        index,i,j,k = self.var_map[var]
        for that_var in run_vars:
          that_index, that_i, that_j, that_k = self.var_map[that_var]
          if index < that_index:
            ## duplicate constraints
            if i == that_i and j == that_j and k != that_k:
              G[index][that_index] += ld
            if k == that_k and (i == that_i or j == that_j):
              G[index][that_index] += ld
    return G

  def get_one_hot_constraint(self):
    G = self.get_zero_qubo()
    lh, _ = self.lambdas
    for var_name in self.var_map:
      index = self.var_map[var_name][0]
      G[index][index] += -1 * lh
    return G

  def build_constraint_matrix(self):
    G = self.get_zero_qubo()
    G = G + self.get_one_hot_constraint()
    G = G + self.get_no_duplicate_constraint()
    self.G = G
    return self.G

  def build_objective_matrix(self):
    H = self.get_sum_clue_objective()
    return H

  def build_qubo_matrix(self):
    Q = self.get_zero_qubo()
    Q = Q + self.build_constraint_matrix()
    Q = Q + self.build_objective_matrix()
    self.Q = Q
    return Q

  def get_qubo_matrix(self):
    return self.Q

  def get_constraint_matrix(self):
    return self.G

  def get_objective_matrix(self):
    return self.H

  def find_grid_size(self):
    _, clues = self.puzzle
    cells = list(self.cell_map.keys())
    cells.extend(list(clues.keys()))
    n_rows = 1 + max(cells, key=lambda cell: cell[0])[0]
    n_cols = 1 + max(cells, key=lambda cell: cell[1])[1]
    return n_rows, n_cols

  def fill_grid_with_clues(self, grid):
    _, clues = self.puzzle
    for cell in clues:
      (i,j), value = cell, clues[cell]
      grid[i][j] = [value]
    return grid

  def map_empty_solution(self, grid):
    n_vars, _ = self.get_qubo_shape()
    zero_x = np.zeros(n_vars)
    return self.map_solution(grid, zero_x)

  def map_solution(self, grid, x):
    soln_map = {}
    for cell in self.cell_map:
      (i,j), allowed_k = cell, self.cell_map[cell]
      cell_values = []
      for k in allowed_k:
        var_name = self.make_var_name(i,j,k)
        index = self.var_map[var_name][0]
        if x[index] == 1:
          cell_values.append(k)
      grid[i][j] = cell_values
      soln_map[cell] = cell_values
    return grid, soln_map

  def build_empty_grid(self):
    rows, cols = self.find_grid_size()
    grid = {}
    for i in range(rows):
      grid[i] = [[-1]] * cols
    return grid

  def build_display_grid(self, x):
    grid = self.build_empty_grid()
    grid = self.fill_grid_with_clues(grid)
    if x is None:
      grid, soln_map = self.map_empty_solution(grid)
    else:
      grid, soln_map = self.map_solution(grid, x)
    return grid, soln_map

  def display(self, x=None):
    print()
    title = "kakuro problem" if x is None else "kakuro solution"
    print(f"{title}, {self.lambdas}")
    grid, soln_map = self.build_display_grid(x)
    if x is not None:
      print(f"soln_map: {soln_map}")
    rows, cols = self.find_grid_size()
    for i in range(rows):
      for j in range(cols):
        value = grid[i][j] if len(grid[i][j]) != 0 else "[ ]"
        value = "[x]" if value[0] == -1 else value
        print(f"{value} ", end="")
      print()
    print()

  def display_puzzle(self):
    print()
    print(f"processed runs: {self.puzzle[0]}")
    print()
    print(f"clues: {self.orig_puzzle[1]}")
    print()
    print(f"runs: {self.orig_puzzle[0]}")
    print()
    self.display()

  def quick_verify_solution(self, x, energy, tolerance=VERIFY_TOLERANCE):
    expected_energy = self.get_solution_expected_energy(x)
    success = abs(energy - expected_energy) <= tolerance
    if success:
      status, message = constants.VS_QUICK_VERIFIED, "quickly verified with energy value"
    else:
      status, message = constants.VS_QUICK_FAILED, f"quick verification failed due to energy value mismatch: {expected_energy}, {energy}"
    return (success, status, message)

  def verify_solution(self, x):
    runs, _ = self.orig_puzzle
    grid, _ = self.build_display_grid(x)
    rows, cols = self.find_grid_size()
    for i in range(rows):
      for j in range(cols):
        if len(grid[i][j]) == 0:
          return (False, constants.VS_CELL_EMPTY, "empty cell(s) found")
        if len(grid[i][j]) > 1:
          return (False, constants.VS_CELL_MULTIPLE_VALUES, "cell(s) with multiple values found")
    for run in runs:
      cells, clue_sum = run["cells"], run["sum"]
      temp_sum = 0
      values = set()
      for (i,j) in cells:
        value = grid[i][j][0]
        temp_sum += value
        if value in values:
          return (False, constants.VS_DUPLICATE_VALUE, "duplicate value found in run(s)")
        values.add(value)
      if temp_sum != clue_sum:
        return (False, constants.VS_INCORRECT_SUM, "sum in run(s) do not match")
    return (True, constants.VS_VERIFIED, "solution verified successfully")

  def update_penalty(self, penalties):
    self.lambdas = penalties
    self.build_qubo_matrix()

  def get_penalty(self):
    return self.lambdas

  def get_solution_feasiblility_condition(self):
    mn = len(self.cell_map)
    lh, _ = self.lambdas
    expected = -1 * mn * lh
    eq_operator = lambda a,b: a == b
    return (eq_operator, expected)

  def get_solution_expected_energy(self, x):
    _, g_expected = self.get_solution_feasiblility_condition()
    h_expected = -1 * self.H_const
    return h_expected + g_expected

  def is_problem_exact_energy_available(self):
    return True

  def get_constraint_count(self):
    return len(self.lambdas)
