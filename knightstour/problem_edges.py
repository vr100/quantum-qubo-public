from . import samples
from . import constants
import core
from core import qubo_problem as qp
from core import qubo_error as qe
import numpy as np
import configs
from configs import config_loader as cl

# References:
# Algorithmic QUBO Formulations for k-SAT and
# Hamiltonian Cycles
#   https://arxiv.org/abs/2204.13539
#   (refer to section 5 - Algorithmic QUBO formulation
#    for Hamiltonian Cycle)

# An edge exists between two vertices i1 and i2
# if knight present in i1 can move to the position i2.
# We solve the knight tour problem by finding
# the hamiltonian path in this graph


# solution can be of form:
#
# (a) hamiltonian path with V vertices, E =(V-1) edges
#     (i) for any chosen edge (a,b), the reward
#     is given twice, once for the edge (c, a) and the other
#     for the edge (b, d)
#     (ii) but, in case of corner vertices (start, b) and (a, end),
#     the reward is given only once for (b,d) and (c,a) respectively
#
#     reward_sum = reward * (2 * (E - 2) + 1  + 1)
#                = reward * (2 * E - 4 + 2)
#                = reward * (2 * E - 2)
#                = reward * (2 * (E - 1))
#
#     HP_reward_sum = reward * 2 * (E - 1)
#                   = reward * 2 * (V - 2)    # since, E = V - 1
#
# (b) hamiltonian cycle with V vertices, E = V edges
#     for any chosen edge (a,b), the reward
#     is given twice, once for the edge (c, a) and the other
#     for the edge (b, d)
#
#    HC_reward_sum = reward * 2 * E
#               = reward * 2 * V    # since E = V
#
# NOTE: number of edges E is different in cases (a) and (b)
#
#
#  HC_reward_sum = reward * 2 * V
#                = reward * 2 * (V - 2) + reward * 2 * 2
#                = HP_reward_sum + reward * 4
#

VERIFY_TOLERANCE = 0.0001
NOT_ASSIGNED = -1

DEFAULT_CONFIG_PATH = "configs/knightstour/problem_config.json"

CONFIGURATIONS = [
  "BYPASS_QUICK_VERIFY"
]

def load_config():
  config = cl.load_config_with_sections(DEFAULT_CONFIG_PATH)
  config = config["problem_edges"]
  config_loaded = cl.verify_config(config, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return config

CM = load_config()

class KnightsTourProblemEdges(qp.QuboProblem):

  def __init__(self, config, index, penalties):
    self.m, self.n = None, None
    self.lambdas = None
    self.var_map = None
    self.Q, self.G, self.H = None, None, None
    self.G_const, self.H_const = None, None
    self.edges = {}
    self.config = cl.override_config(CM, config, CONFIGURATIONS)
    self.setup_problem(index, penalties)
    self.build_qubo_matrix()

  def setup_problem(self, index, penalties):
    puzzle = samples.puzzles[index]
    self.m, self.n = puzzle
    self.lambdas = penalties
    self.setup_variables()

  def make_var_name(self, a, b):
    return f"x_{a}_{b}"

  def get_vertex_index(self, p, q):
    n_rows, n_cols = self.get_grid_size()
    if p < 0 or q < 0 or p >= n_rows or q >= n_cols:
      return -1
    _, n_cols = self.get_grid_size()
    return p * n_cols +  q

  def get_vertex_cell(self, a):
    _, n_cols = self.get_grid_size()
    p = a // n_cols
    q = a % n_cols
    return (p,q)

  # for each edge ab, we create a variable
  # if edge ab is chosen for the hamiltonian path,
  # then it is assigned a value of 1
  # else it is assigned a value of 0
  #
  def setup_variables(self):
    variables, var_indices = [], {}
    n_rows, n_cols = self.get_grid_size()
    vertices = n_rows * n_cols
    edges = {}
    for a in range(vertices):
      b_s = self.get_valid_edge_vertices(a)
      for b in b_s:
        var_name = self.make_var_name(a, b)
        var_indices[var_name] = (len(variables), a, b)
        variables.append(var_name)
        edges.setdefault(a, []).append(var_name)
        edges.setdefault(b, []).append(var_name)
    self.var_map = var_indices
    self.edges = edges

  def get_valid_edge_vertices(self, a):
    n_rows, n_cols = self.get_grid_size()
    vertices = n_rows * n_cols
    p,q = self.get_vertex_cell(a)
    move_positions =[
      (p-2, q-1), (p-2, q+1),
      (p-1, q-2), (p-1, q+2),
      (p+1, q-2), (p+1, q+2),
      (p+2, q-1), (p+2, q+1)
    ]
    move_vertices = [self.get_vertex_index(that_p, that_q)
      for (that_p, that_q) in move_positions]
    move_vertices = [that_a for that_a in move_vertices
      if that_a in range(vertices)]
    return move_vertices

  def get_zero_qubo(self):
    var_count = len(self.var_map)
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
    h, h_const = self.get_vertex_degree_term()
    H, H_const = H + h, H_const + h_const
    self.H, self.H_const = H, H_const
    return H

  # reward the edges that are continuous,
  # that is, for edges xi: (a,b) and xj: (c,d)
  # if b == c ie (a, b), (b, d)
  # or a == d ie (c, a), (a, b)
  # we add the reward term: (-1 * reward) xi xj
  def get_continuous_path_term(self):
    lc = self.lambdas[0]
    reward = lc * 2
    Q, Q_const = self.get_zero_qubo(), 0
    n_rows, n_cols = self.get_grid_size()
    vertices = n_rows * n_cols

    # (the reward terms are explained in the comment
    # at the beginning of this file)
    # the hamiltonian path reward term (HP_reward_term) is used here
    Q_const +=  reward * 2 * (vertices - 2)
    for var_name in self.var_map:
      index, a, b = self.var_map[var_name]
      for that_var_name in self.var_map:
        that_index, c, d = self.var_map[that_var_name]
        if index == that_index:
          continue
        if (b == c) ^ (a == d):
          quad_term = reward * -1
        else:
          quad_term = 0
        if index < that_index:
          Q[index][that_index] += quad_term
        elif that_index < index:
          Q[that_index][index] += quad_term
    return Q, Q_const

  # we need to ensure that each vertex has atmost one
  # incoming and one outgoing edge chosen
  #   (a) for each vertex a, we penalize if multiple outgoing
  #   edges or multiple incoming edges are chosen
  #   (b) we also penalize edges ab and ba from being chosen
  #   together
  #
  # quadratic term: 2 * |V|**2
  #
  def get_vertex_degree_term(self):
    Q, Q_const = self.get_zero_qubo(), 0
    n_rows, n_cols = self.get_grid_size()
    vertices = n_rows * n_cols
    ld = vertices * 5

    for var_name in self.var_map:
      index, a, b = self.var_map[var_name]
      for that_var_name in self.var_map:
        that_index, that_a, that_b = self.var_map[that_var_name]
        if index == that_index:
          continue
        if (a == that_a) ^ (b == that_b):
          quad_term = ld * 2
        elif (a == that_b) and (b == that_a):
          quad_term = ld * 2
        else:
          quad_term = 0
        if index < that_index:
          Q[index][that_index] += quad_term
        elif that_index < index:
          Q[that_index][index] += quad_term

    return Q, Q_const

  def build_constraint_matrix(self):
    G, G_const = self.get_zero_qubo(), 0
    g, g_const = self.get_continuous_path_term()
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

    edges = {}
    for var_name in self.var_map:
      index, a, b = self.var_map[var_name]
      edges[(a,b)] = int(x[index])
    non_zero_edges = {key: value
      for (key, value) in edges.items() if value != 0}
    non_zero_edges = sorted(non_zero_edges.items(),
      key=lambda item: item[1])

    # debug helper
    #print(len(non_zero_edges))

    expected_edges = (vertices - 1)
    if len(non_zero_edges) != expected_edges and len(non_zero_edges) != (expected_edges + 1):
      raise qe.QuboError(f"only {len(non_zero_edges)} found, expected {expected_edges} edges to cover all cells",
            constants.VS_ALL_SQUARES_NOT_COVERED)

    in_vertices = []
    out_vertices = []
    in_out_edges = {}
    for (a,b),_ in non_zero_edges:
      if a in in_out_edges:
        raise qe.QuboError(f"multiple outgoing edges from a single vertex",
            constants.VS_TOO_MANY_POSITIONS)
      in_vertices.append(a)
      out_vertices.append(b)
      in_out_edges[a] = b

    start_vertices = list(set(range(vertices)) - set(out_vertices))
    end_vertices = list(set(range(vertices)) - set(in_vertices))

    # debug helper
    #print(start_vertices, end_vertices)

    if len(start_vertices) == 0 and len(end_vertices) == 0:
      for (a,b) in in_out_edges.items():
        if b == 0:
          break
      start_vertices = [0]
      end_vertices = [a]
      in_out_edges.pop(a)

    if len(start_vertices) != 1 or len(end_vertices) != 1:
      raise qe.QuboError(f"more than one start vertices or end vertices found in path, either path edge missing or cycle found",
            constants.VS_MISSING_EDGES_IN_PATH)

    start_vertex = start_vertices[0]
    end_vertex = end_vertices[0]

    if start_vertex == end_vertex and len(non_zero_edges) != (expected_edges + 1):
      raise qe.QuboError(f"one vertex: {start_vertex} missed",
        constants.VS_VERTEX_MISSED)

    vertices_list = [NOT_ASSIGNED] * positions
    current_vertex = start_vertex
    for i in range(vertices):
      vertices_list[current_vertex] = i
      ## assuming no edge of form (a,a) is present in the graph
      if current_vertex not in in_out_edges:
        break
      current_vertex = in_out_edges[current_vertex]

    if NOT_ASSIGNED in vertices_list:
      not_assigned_indices = [index for index, item in enumerate(vertices_list)
        if item == NOT_ASSIGNED]
      # debug helper
      # print(f"not assigned: {len(not_assigned_indices)}")
      raise qe.QuboError(f"one or more positions: {len(not_assigned_indices)} are not assigned to a vertex",
        constants.VS_MISSED_POSITION_ASSIGNMENT)
    return vertices_list

  def build_position_grid(self, x):
    grid = self.build_empty_grid()
    if x is None:
      return grid
    vertices_list = self.get_vertex_position_mapping(x)
    for vertex, position in enumerate(vertices_list):
      p,q = self.get_vertex_cell(vertex)
      grid[p][q] = position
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

  # This function DOES NOT verify the complete solution
  # It just checks if the constraint terms are zero
  # The resultant solution may have loops or miss vertices
  def quick_verify_solution(self, x, energy, tolerance=VERIFY_TOLERANCE):
    if self.config["BYPASS_QUICK_VERIFY"]:
      return (True, constants.VS_QUICK_BYPASS, "bypass quick verify")
    operator, expected_energy = self.get_solution_expected_energy(x)
    success = operator(energy, expected_energy)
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
    return (True, constants.VS_VERIFIED, "successfully verified")

  def get_qubo_matrix(self):
    return self.Q

  def get_constraint_matrix(self):
    return self.G

  # The problem does not have a fixed solution energy.
  # Depending on whether, it is hamiltonian path or cycle,
  # the solution energy will vary
  def get_solution_expected_energy(self, x):
    return self.get_solution_feasiblility_condition()

  def is_problem_exact_energy_available(self):
    return False

  def get_solution_feasiblility_condition(self):
    # (the reward terms are explained in the comment
    # at the beginning of this file)
    #
    # G_const is the hamiltonian path reward term (HP_reward_term)
    # The hamiltonian cycle reward term (HC_reward_term) is given by:
    # HC_reward_term = HP_reward_term + reward * 4
    #
    hp_reward = self.G_const
    reward = self.lambdas[0] * 2
    hc_reward = hp_reward + reward * 4

    # since the two expected values differ by a factor of 8 or more,
    # converting them to int for simpler comparison operator
    expected = [-1 * int(hc_reward), -1 * int(hp_reward)]
    tolerance = VERIFY_TOLERANCE
    range_operator = lambda a,b: (b[0] - tolerance) <= int(a) <= (b[1] + tolerance)
    return (range_operator, expected)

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

  def reset_and_update_config(self, config):
    self.config = cl.override_config(CM, config, CONFIGURATIONS)
