from . import samples
from . import constants
import core
from core import qubo_problem as qp
from core import qubo_error as qe
import numpy as np
import configs
from configs import config_loader as cl


# References:
# Solving the Hamiltonian Cycle Problem using a
# Quantum computer
#   https://dl.acm.org/doi/10.1145/3290688.3290703
#   (refer to section 3.1 - QUBO formulation of HCP)

# Each cell (p,q) in the board is marked as a vertex i
# of a graph. An edge exists between two vertices i1 and i2
# if there is a knight present in i1 can move to the
# position i2. We solve the knight tour problem by finding
# the hamiltonian path in this graph

VERIFY_TOLERANCE = 0.0001
NOT_ASSIGNED = -1

DEFAULT_CONFIG_PATH = "configs/knightstour/problem_config.json"

CONFIGURATIONS = [
  "BYPASS_QUICK_VERIFY"
]

def load_config():
  config = cl.load_config_with_sections(DEFAULT_CONFIG_PATH)
  config = config["problem_vertices"]
  config_loaded = cl.verify_config(config, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return config

CM = load_config()

VERIFY_TOLERANCE = 0.0001
NOT_ASSIGNED = -1

class KnightsTourProblemVertices(qp.QuboProblem):

  def __init__(self, config, index, penalties):
    self.m, self.n = None, None
    self.lambdas = None
    self.var_map = None
    self.Q, self.G, self.H = None, None, None
    self.G_const, self.H_const = None, None
    self.config = cl.override_config(CM, config, CONFIGURATIONS)
    self.setup_problem(index, penalties)
    self.build_qubo_matrix()

  def setup_problem(self, index, penalties):
    puzzle = samples.puzzles[index]
    self.m, self.n = puzzle
    self.lambdas = penalties
    self.setup_variables()

  def make_var_name(self, i, j):
    return f"x_{i}_{j}"

  def get_vertex_index(self, p, q):
    n_rows, n_cols = self.get_grid_size()
    if p < 0 or q < 0 or p >= n_rows or q >= n_cols:
      return -1
    _, n_cols = self.get_grid_size()
    return p * n_cols +  q

  def get_vertex_cell(self, i):
    _, n_cols = self.get_grid_size()
    p = i // n_cols
    q = i % n_cols
    return (p,q)

  # for each vertex i, we try to find the position j
  # of this vertex in the hamiltonian path
  def setup_variables(self):
    variables, var_indices = [], {}
    n_rows, n_cols = self.get_grid_size()
    vertices = positions = n_rows * n_cols
    for i in range(vertices):
      for j in range(positions):
        var_name = self.make_var_name(i, j)
        var_indices[var_name] = (len(variables), i, j)
        variables.append(var_name)
    self.var_map = var_indices

  def get_zero_qubo(self):
    n_rows, n_cols = self.get_grid_size()
    vertices = positions = n_rows * n_cols
    var_count = vertices * positions
    shape = (var_count , var_count)
    return np.zeros(shape)

  def build_qubo_matrix(self):
    Q = self.get_zero_qubo()
    Q = Q + self.build_constraint_matrix()
    Q = Q + self.build_objective_matrix()
    self.Q = Q
    return Q

  def build_objective_matrix(self):
    H, H_const = self.get_zero_qubo(), 0
    h, h_const = self.get_one_vertex_term()
    H, H_const = H + h, H_const + h_const
    h, h_const = self.get_one_position_term()
    H, H_const = H + h, H_const + h_const
    self.H, self.H_const = H, H_const
    return H

  def get_valid_edge_vertices(self, i):
    n_rows, n_cols = self.get_grid_size()
    vertices = n_rows * n_cols
    p,q = self.get_vertex_cell(i)
    move_positions =[
      (p-2, q-1), (p-2, q+1),
      (p-1, q-2), (p-1, q+2),
      (p+1, q-2), (p+1, q+2),
      (p+2, q-1), (p+2, q+1)
    ]
    move_vertices = [self.get_vertex_index(that_p, that_q)
      for (that_p, that_q) in move_positions]
    move_vertices = [that_i for that_i in move_vertices
      if that_i in range(vertices)]
    return move_vertices

  # penalize all vertices that are not a valid
  # move /edge from the given vertex
  # i.e, given vertex i at position j, penalize
  # all vertices that_i at position j+1 which
  # are not valid move / positions for a knight at vertex i
  def get_valid_edge_term(self):
    le = self.lambdas[0]
    Q, Q_const = self.get_zero_qubo(), 0
    n_rows, n_cols = self.get_grid_size()
    vertices = positions = n_rows * n_cols
    valid_vertices = []
    for i in range(vertices):
      valid_move_vertices_for_i = self.get_valid_edge_vertices(i)
      valid_vertices.append(valid_move_vertices_for_i)

    for j in range(positions - 1):
      next_j = j + 1
      for i in range(vertices):
        var_name = self.make_var_name(i, j)
        index = self.var_map[var_name][0]
        for that_i in range(vertices):
          # do not penalize if there is a valid edge / move
          # to vertex that_i from  i
          if that_i in valid_vertices[i] or i == that_i:
            continue
          that_var_name = self.make_var_name(that_i, next_j)
          that_index = self.var_map[that_var_name][0]
          if index < that_index:
            i_a, i_b = index, that_index
          elif index > that_index:
            i_a, i_b = that_index, index
          Q[i_a][i_b] += le
    return Q, Q_const

  # there must be exactly one vertex in each position
  # so, for each position j, sigma(1 - xij) ** 2 = 0
  # which expands to
  # constant term: 1
  # linear terms: - x0j - x1j ...
  # quad terms: 2x0jx1j + 2x0jx2j ...
  def get_one_vertex_term(self):
    lv = 1
    Q, Q_const = self.get_zero_qubo(), 0
    n_rows, n_cols = self.get_grid_size()
    vertices = positions = n_rows * n_cols
    for j in range(positions):
      Q_const += lv * 1
      for i in range(vertices):
        var_name = self.make_var_name(i, j)
        index = self.var_map[var_name][0]
        Q[index][index] = lv * (-1)
        for that_i in range(vertices):
          that_var_name = self.make_var_name(that_i, j)
          that_index = self.var_map[that_var_name][0]
          if index < that_index:
            Q[index][that_index] += lv * 2
    return Q, Q_const

  # there must be exactly one position for each vertex
  # so, for each vertex i, sigma(1 - xij) ** 2 = 0
  # which expands to
  # constant term: 1
  # linear terms: - xi0 - xi1 ...
  # quad terms: 2xi0xi1 + 2xi0xi2 ...
  def get_one_position_term(self):
    lp = 1
    Q, Q_const = self.get_zero_qubo(), 0
    n_rows, n_cols = self.get_grid_size()
    vertices = positions = n_rows * n_cols
    for i in range(vertices):
      Q_const += lp * 1
      for j in range(positions):
        var_name = self.make_var_name(i, j)
        index = self.var_map[var_name][0]
        Q[index][index] = lp * (-1)
        for that_j in range(positions):
          that_var_name = self.make_var_name(i, that_j)
          that_index = self.var_map[that_var_name][0]
          if index < that_index:
            Q[index][that_index] += lp * 2
    return Q, Q_const

  def build_constraint_matrix(self):
    G, G_const = self.get_zero_qubo(), 0
    g, g_const = self.get_valid_edge_term()
    G, G_const = G + g, G_const + g_const
    self.G, self.G_const = G, G_const
    return G

  def get_grid_size(self):
    return self.m, self.n

  def build_empty_grid(self):
    n_rows, n_cols = self.get_grid_size()
    grid = {}
    for i in range(n_rows):
      grid[i] = [NOT_ASSIGNED] * n_cols
    return grid

  # Note that we are assuming that each vertex
  # has one position and each position has one
  # vertex assigned
  def get_vertex_position_mapping(self, x):
    n_rows, n_cols = self.get_grid_size()
    vertices = positions = n_rows * n_cols
    if x is None:
      x = np.zeros(len(self.var_map))
    vertices_list = [NOT_ASSIGNED] * positions
    for p in range(n_rows):
      for q in range(n_cols):
        i = self.get_vertex_index(p,q)
        pos_values = []
        for j in range(positions):
          var_name = self.make_var_name(i, j)
          index = self.var_map[var_name][0]
          if x[index] == 1:
            pos_values.append(j)
            vertices_list[j] = i
        if len(pos_values) > 1:
          raise qe.QuboError(f"only one position is allowed for each vertex but multiple positions found: {pos_values} for cell : ({p},{q})",
            constants.VS_TOO_MANY_POSITIONS)
        if len(pos_values) == 0:
          raise qe.QuboError(f"no position assigned for cell: ({p},{q})",
            constants.VS_ALL_SQUARES_NOT_COVERED)
    if NOT_ASSIGNED in vertices_list:
      raise qe.QuboError(f"one or more positions are not assigned to a vertex",
        constants.VS_MISSED_POSITION_ASSIGNMENT)
    return vertices_list

  def build_position_grid(self, x):
    grid = self.build_empty_grid()
    if x is None:
      return grid
    vertices_list = self.get_vertex_position_mapping(x)
    for j,i in enumerate(vertices_list):
      p,q = self.get_vertex_cell(i)
      grid[p][q] = j
    return grid

  def display(self, x=None):
    n_rows, n_cols = self.get_grid_size()
    print()
    title = "knights tour puzzle" if x is None else "knights tour solution"
    print(f"{title}, lambdas: {self.lambdas}")
    if x is not None:
      print(f"soln x: {x}")
    print()
    grid = self.build_position_grid(x)
    for p in range(n_rows):
      for q in range(n_cols):
        value = str(grid[p][q]) if grid[p][q] >= 0 else "-"
        print(f"{value:^5}", end="")
      print()
    print()

  def quick_verify_solution(self, x, energy, tolerance=VERIFY_TOLERANCE):
    if self.config["BYPASS_QUICK_VERIFY"]:
      return (True, constants.VS_QUICK_BYPASS, "bypass quick verify")
    expected_energy = self.get_solution_expected_energy(x)
    success = abs(energy - expected_energy) <= tolerance
    if success:
      status, message = constants.VS_QUICK_VERIFIED, "quickly verified with energy value"
    else:
      status, message = constants.VS_QUICK_FAILED, f"quick verification failed due to energy value mismatch: {expected_energy}, {energy}"
    return (success, status, message)

  def verify_solution(self, x):
    n_rows, n_cols = self.get_grid_size()
    vertices = positions = n_rows * n_cols
    try:
      vertices_list = self.get_vertex_position_mapping(x)
    except qe.QuboError as e:
      error_code = e.get_error_code()
      error_message = str(e)
      return (False, error_code, error_message)
    for j in range(positions - 1):
      i = vertices_list[j]
      next_i = vertices_list[j+1]
      valid_move_vertices = self.get_valid_edge_vertices(i)
      if next_i not in valid_move_vertices:
        return (False, constants.VS_NOT_A_VALID_MOVE,
          f"one or more edges / moves are not valid in the hamiltonian path found")
    return (True, constants.VS_VERIFIED, "successfully verified")

  def get_qubo_matrix(self):
    return self.Q

  def get_constraint_matrix(self):
    return self.G

  def get_solution_expected_energy(self, x):
    h_expected = self.H_const * -1
    _, g_expected = self.get_solution_feasiblility_condition()
    return (h_expected + g_expected)

  def is_problem_exact_energy_available(self):
    return True

  def get_solution_feasiblility_condition(self):
    expected = self.G_const * -1
    eq_operator = lambda a,b: a == b
    return (eq_operator, expected)

  def display_puzzle(self):
    print()
    print(f"m: {self.m}, n: {self.n}")
    self.display()

  def update_penalty(self, penalties):
    self.lambdas = penalties
    self.build_qubo_matrix()

  def get_penalty(self):
    return self.lambdas

  def get_constraint_count(self):
    return len(self.lambdas)
