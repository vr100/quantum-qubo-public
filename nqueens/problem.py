from . import samples
from . import constants
import core
from core import qubo_problem as qp
from core import qubo_error as qe
import numpy as np
import configs
from configs import config_loader as cl

# References:
# Solving the N-Queens Puzzle by a QUBO Model with Quadratic Size
#   https://ieeexplore.ieee.org/document/10405856
#   (refer to section III)

VERIFY_TOLERANCE = 0.0001

class NQueensProblem(qp.QuboProblem):

  def __init__(self, config, index, penalties):
    self.n, self.lambdas = None, None
    self.var_map = None
    self.Q, self.G, self.H = None, None, None
    self.G_const = None
    self.setup_problem(index, penalties)
    self.build_qubo_matrix()

  def setup_problem(self, index, penalties):
    self.n = samples.puzzles[index]
    self.lambdas = penalties
    self.setup_variables()

  def make_var_name(self, i, j):
    return f"z_{i}_{j}"

  def setup_variables(self):
    variables, var_indices = [], {}
    for i in range(self.n):
      for j in range(self.n):
        var_name = self.make_var_name(i, j)
        var_indices[var_name] = (len(variables),i,j)
        variables.append(var_name)
    self.var_map = var_indices

  def build_qubo_matrix(self):
    Q = self.get_zero_qubo()
    Q = Q + self.build_constraint_matrix()
    Q = Q + self.build_objective_matrix()
    self.Q = Q
    return Q

  def build_objective_matrix(self):
    H = self.get_zero_objective()
    self.H = H
    return H

  def get_zero_objective(self):
    return self.get_zero_qubo()

  def get_zero_qubo(self):
    shape = (self.n * self.n, self.n * self.n)
    return np.zeros(shape)

  def get_rol_col_regions(self):
    rows, cols = [], []
    # row regions
    for i in range(self.n):
      row = [self.make_var_name(i,j) for j in range(self.n)]
      rows.append(row)
    # col regions
    for j in range(self.n):
      col = [self.make_var_name(i,j) for i in range(self.n)]
      cols.append(col)
    return rows, cols

  # Note: atleast 1 queen in each row or column
  # for each row and column region, (1 - sigma(x)) ** 2 = 0
  # which expands to
  # constant term: 1
  # linear terms: - x0 - x1 ...
  # quad terms: 2x0x1 + 2x0x2 ...
  def get_row_col_constraint(self):
    rows, cols = self.get_rol_col_regions()
    lr, lc, _, _ = self.lambdas
    G, G_const = self.get_zero_qubo(), 0
    # row regions h_i
    for h_i in rows:
      G_const += lr * 1
      for var in h_i:
        index, _, _ = self.var_map[var]
        G[index][index] += lr * (-1)
        for that_var in h_i:
          that_index, _, _ = self.var_map[that_var]
          if index < that_index:
            G[index][that_index] += lr * 2
    # col regions v_i
    for v_i in cols:
      G_const += lc * 1
      for var in v_i:
        index, _, _ = self.var_map[var]
        G[index][index] += lc * (-1)
        for that_var in v_i:
          that_index, _, _ = self.var_map[that_var]
          if index < that_index:
            G[index][that_index] += lc * 2
    return G, G_const

  def get_diag_regions(self):
    n_regions = 2 * self.n - 3
    diags = [[] for _ in range(n_regions)]
    anti_diags = [[] for _ in range(n_regions)]
    for j in range(self.n):
      for k in range(self.n):
        var_name = self.make_var_name(j,k)
        ai = k - j + (self.n - 2)
        bi = j + k - 1
        if ai in range(n_regions):
          diags[ai].append(var_name)
        if bi in range(n_regions):
          anti_diags[bi].append(var_name)
    return diags, anti_diags

  # Note: 0 or 1 queen in each diagonal and anti-diagonal
  # for each diag region, (1 - sigma(x)) * (-sigma(x)) = 0
  # which expands to
  # constant term: 0
  # linear terms: 0
  # quad terms:  2x0x1 + 2x0x2 ...
  def get_diag_constraint(self):
    diags, anti_diags = self.get_diag_regions()
    _, _, la, lb = self.lambdas
    G = self.get_zero_qubo()
    # diagonal regions
    for a_i in diags:
      for var in a_i:
        index = self.var_map[var][0]
        for that_var in a_i:
          that_index = self.var_map[that_var][0]
          if index < that_index:
            G[index][that_index] += la * 2
    # anti diagonal regions
    for b_i in anti_diags:
      for var in b_i:
        index = self.var_map[var][0]
        for that_var in b_i:
          that_index = self.var_map[that_var][0]
          if index < that_index:
            G[index][that_index] += lb * 2
    return G, 0

  def build_constraint_matrix(self):
    G, G_const  = self.get_zero_qubo(), 0
    g, g_const = self.get_row_col_constraint()
    G, G_const = G + g, G_const + g_const
    g, g_const = self.get_diag_constraint()
    G, G_const = G + g, G_const + g_const
    self.G = G
    self.G_const = G_const
    return G

  def get_grid_size(self):
    return self.n, self.n

  def build_empty_grid(self):
    n_rows, n_cols = self.get_grid_size()
    grid = {}
    for i in range(n_rows):
      grid[i] = [[-1]] * n_cols
    return grid

  def build_value_grid(self, x):
    n_rows, n_cols = self.get_grid_size()
    if x is None:
      x = np.zeros(n_rows * n_cols)
    grid = self.build_empty_grid()
    for i in range(n_rows):
      for j in range(n_cols):
        var_name = self.make_var_name(i,j)
        index = self.var_map[var_name][0]
        grid[i][j] = x[index]
    return grid

  def display(self, x=None):
    n_rows, n_cols = self.get_grid_size()
    print()
    title = "n queens puzzle" if x is None else "n queens solution"
    print(f"{title}, lambdas: {self.lambdas}")
    if x is not None:
      print(f"soln x: {x}")
    print()
    grid = self.build_value_grid(x)
    for i in range(n_rows):
      for j in range(n_cols):
        value = "x" if grid[i][j] == 1 else "_"
        print(f"{value}", end=" ")
      print()
    print()

  def quick_verify_solution(self, x, energy, tolerance=VERIFY_TOLERANCE):
    expected_energy = self.get_solution_expected_energy(x)
    success = abs(energy - expected_energy) <= tolerance
    if success:
      status, message = constants.VS_QUICK_VERIFIED, "quickly verified with energy value"
    else:
      status, message = constants.VS_QUICK_FAILED, f"quick verification failed due to energy value mismatch: {expected_energy}, {energy}"
    return (success, status, message)

  def check_no_other_queen_in_row(self, grid, i, j):
    _, n_cols = self.get_grid_size()
    for that_j in range(n_cols):
      if j == that_j:
        continue
      if grid[i][that_j] == 1:
        return False
    return True

  def check_no_other_queen_in_column(self, grid, i, j):
    n_rows, _ = self.get_grid_size()
    for that_i in range(n_rows):
      if i == that_i:
        continue
      if grid[that_i][j] == 1:
        return False
    return True

  # diagonal property:
  #   both i and j increase or decrease together
  def is_in_diagonal(self, cell, that_cell):
    i, j = cell
    that_i, that_j = that_cell
    diff_i, diff_j = that_i - i, that_j - j
    return (diff_i == diff_j)

  # anti diagonal property:
  #   when i increases, j decreases and vice versa
  def is_in_anti_diagonal(self, cell, that_cell):
    i, j = cell
    that_i, that_j = that_cell
    diff_i, anti_diff_j = that_i - i, j - that_j
    return (diff_i == anti_diff_j)

  def check_no_other_queen_in_diag(self, grid, i, j):
    n_rows, n_cols = self.get_grid_size()
    for that_i in range(n_rows):
      for that_j in range(n_cols):
        if i == that_i and j == that_j:
          continue
        cell, that_cell = (i,j), (that_i, that_j)
        if self.is_in_diagonal(cell, that_cell) or \
          self.is_in_anti_diagonal(cell, that_cell):
          if grid[that_i][that_j] == 1:
            print(cell, that_cell)
            return False
    return True

  def get_grid_sum(self, grid):
    n_rows, n_cols = self.get_grid_size()
    grid_sum = 0
    for i in range(n_rows):
      for j in range(n_cols):
        grid_sum += grid[i][j]
    return grid_sum

  def verify_solution(self, x):
    n_rows, n_cols = self.get_grid_size()
    grid = self.build_value_grid(x)
    q_count = self.get_grid_sum(grid)
    if q_count < self.n:
      return (False, constants.VS_NOT_ENOUGH_QUEENS, f"not enough queens: {q_count}")
    if q_count > self.n:
      return (False, constants.VS_TOO_MANY_QUEENS, f"too many queens :{q_count}")
    for i in range(n_rows):
      for j in range(n_cols):
        if grid[i][j] == 0:
          continue
        q_count += 1
        if not self.check_no_other_queen_in_row(grid, i, j):
          return (False, constants.VS_ROW_THREAT, "more than one queen in a row")
        if not self.check_no_other_queen_in_column(grid, i, j):
          return (False, constants.VS_COL_THREAT, "more than one queen in a column")
        if not self.check_no_other_queen_in_diag(grid, i, j):
          return (False, constants.VS_DIAG_THREAT, "more than one queen in a diagonal")
    return (True, constants.VS_VERIFIED, "solution verified successfully")

  def get_qubo_matrix(self):
    return self.Q

  def get_constraint_matrix(self):
    return self.G

  def is_problem_exact_energy_available(self):
    return True

  def get_solution_expected_energy(self, x):
    _, g_expected = self.get_solution_feasiblility_condition()
    h_expected = 0
    return h_expected + g_expected

  def get_solution_feasiblility_condition(self):
    expected = self.G_const * (-1)
    eq_operator = lambda a,b: a == b
    return (eq_operator, expected)

  def display_puzzle(self):
    print()
    print(f"n: {self.n}")
    self.display()

  def update_penalty(self, penalties):
    self.lambdas = penalties
    self.build_qubo_matrix()

  def get_penalty(self):
    return self.lambdas

  def get_constraint_count(self):
    return len(self.lambdas)
