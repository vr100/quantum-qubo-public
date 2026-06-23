from . import samples
from . import constants
from . import threats as mod_threats
import core
from core import qubo_problem as qp
from core import qubo_error as qe
import numpy as np


# References:*
# A QUBO Formulation for the Generalized LinkedIn Queens
# and Takuzu/Tango Game
#   https://arxiv.org/abs/2410.06429
#   (refer to section 2.6 ("Chess Piece Problems"))

PIECE_DISPLAY_MAP = {
  constants.PIECE_PAWN: "P",
  constants.PIECE_KING: "K",
  constants.PIECE_QUEEN: "Q",
  constants.PIECE_ROOK: "R",
  constants.PIECE_BISHOP: "B",
  constants.PIECE_KNIGHT: "N"
}

# note:
# if king cannot be placed, queen can be eliminated
# if both king and pawn cannot be placed,
# rook and bishop can be eliminated
VERIFY_PIECES_ORDER = [
  constants.PIECE_KING,
  constants.PIECE_PAWN,
  constants.PIECE_KNIGHT
]

VERIFY_TOLERANCE = 0.0001

class MaxPiecesProblem(qp.QuboProblem):

  def __init__(self, config, index, penalties):
    self.m, self.n = None, None
    self.lambdas = None
    self.var_map = None
    self.Q, self.G, self.H = None, None, None
    self.setup_problem(index, penalties)
    self.build_qubo_matrix()

  def setup_problem(self, index,penalties):
    puzzle = samples.puzzles[index]
    self.m, self.n = puzzle
    self.lambdas = penalties
    self.setup_variables()

  def make_var_name(self, i, j, k):
    return f"z_{i}_{j}_{k}"

  def setup_variables(self):
    variables, var_indices = [], {}
    n_rows, n_cols = self.get_grid_size()
    for i in range(n_rows):
      for j in range(n_cols):
        for k in constants.PIECES:
          var_name = self.make_var_name(i, j, k)
          var_indices[var_name] = (len(variables), i, j, k)
          variables.append(var_name)
    self.var_map = var_indices

  def get_zero_qubo(self):
    piece_types = len(constants.PIECES)
    var_count = self.m * self.n * piece_types
    shape = (var_count , var_count)
    return np.zeros(shape)

  def build_qubo_matrix(self):
    Q = self.get_zero_qubo()
    Q = Q + self.build_constraint_matrix()
    Q = Q + self.build_objective_matrix()
    self.Q = Q
    return Q

  # we need to maximize the pieces on the board
  # in order to achieve this, we minimize the term
  # sigma (- x)
  def get_counting_term(self):
    lc = 1
    Q = self.get_zero_qubo()
    for var_name in self.var_map:
      index = self.var_map[var_name][0]
      Q[index][index] += (-1 * lc)
    return Q

  def build_objective_matrix(self):
    H = self.get_zero_qubo()
    H = H + self.get_counting_term()
    self.H = H
    return H

  # there can be atmost one piece in each cell
  # so, for each cell,  sigma (x_pi * x_pj) = 0
  def get_one_piece_term(self):
    lp, _ = self.lambdas
    Q = self.get_zero_qubo()
    n_rows, n_cols = self.get_grid_size()
    for var_name in self.var_map:
      index, i, j, k = self.var_map[var_name]
      for that_k in constants.PIECES:
        if k == that_k:
          continue
        that_var_name = self.make_var_name(i, j, that_k)
        that_index = self.var_map[that_var_name][0]
        if index < that_index:
          Q[index][that_index] += lp
        else:
          Q[that_index][index] += lp
    return Q

  # for each cell x_i and the corresponding cells x_j's
  # threatened by x_i, the threat term is
  # sigma (x_i * x_j) = 0
  def get_threat_term(self):
    _, lt = self.lambdas
    Q = self.get_zero_qubo()
    n_rows, n_cols = self.get_grid_size()
    for var_name in self.var_map:
      index, i, j, k = self.var_map[var_name]
      threat_cells = self.get_threat_cells_allowed_in_variables(i, j, k)
      for (that_i, that_j) in threat_cells:
        for that_k in constants.PIECES:
          that_var_name = self.make_var_name(that_i, that_j, that_k)
          that_index = self.var_map[that_var_name][0]
          if index < that_index:
            Q[index][that_index] += lt
          elif that_index < index:
            Q[that_index][index] += lt
    return Q

  def build_constraint_matrix(self):
    G = self.get_zero_qubo()
    G = G + self.get_one_piece_term()
    G = G + self.get_threat_term()
    self.G = G
    return G

  def get_threat_cells(self, i, j, piece):
    n_rows, n_cols = self.get_grid_size()
    threat_fn = mod_threats.get_threat_fn(piece)
    return threat_fn(i, j, n_rows, n_cols)

  def get_threat_cells_allowed_in_variables(self, i, j, piece):
    var_cells = set([(i,j) for _,i,j,_ in self.var_map.values()])
    threat_cells = set(self.get_threat_cells(i, j, piece))
    return threat_cells.intersection(var_cells)

  def get_threat_cells_allowed_in_grid(self, i, j, piece):
    n_rows, n_cols = self.get_grid_size()
    threat_cells = set(self.get_threat_cells(i, j, piece))
    allowed_cells = []
    for cell in threat_cells:
      i, j = cell
      if i in range(n_rows) and j in range(n_cols):
        allowed_cells.append(cell)
    return allowed_cells

  def get_grid_size(self):
    return self.m, self.n

  def build_empty_grid(self):
    n_rows, n_cols = self.get_grid_size()
    grid = {}
    for i in range(n_rows):
      grid[i] = [[-1]] * n_cols
    return grid

  # Note that we are assuming that each cell
  # has atmost one k value assigned
  def build_value_grid(self, x):
    n_rows, n_cols = self.get_grid_size()
    if x is None:
      x = np.zeros(len(self.var_map))
    grid = self.build_empty_grid()
    for i in range(n_rows):
      for j in range(n_cols):
        k_values = []
        for k in constants.PIECES:
          var_name = self.make_var_name(i, j, k)
          index = self.var_map[var_name][0]
          if x[index] == 1:
            k_values.append(k)
        if len(k_values) > 1:
          raise qe.QuboError(f"atmost only one piece allowed during display but pieces found: {len(k_values)}",
            constants.VS_MUTLIPLE_PIECES_IN_A_CELL)
        grid[i][j] = k_values[0] if len(k_values) == 1 else constants.NO_PIECE
    return grid

  def display(self, x=None):
    n_rows, n_cols = self.get_grid_size()
    print()
    title = "max pieces puzzle" if x is None else "max pieces solution"
    print(f"{title}, lambdas: {self.lambdas}")
    if x is not None:
      print(f"soln x: {x}")
    print()
    grid = self.build_value_grid(x)
    for i in range(n_rows):
      for j in range(n_cols):
        value = PIECE_DISPLAY_MAP.get(grid[i][j], "_")
        print(f"{value}", end=" ")
      print()
    print()

  # This function DOES NOT verify the complete solution
  # It just checks if the constraint terms are zero
  # based on the number of pieces in the solution
  def quick_verify_solution(self, x, energy, tolerance=VERIFY_TOLERANCE):
    expected_energy = self.get_solution_expected_energy(x)
    success = abs(energy - expected_energy) <= tolerance
    if success:
      status, message = constants.VS_QUICK_VERIFIED, "quickly verified with energy value"
    else:
      status, message = constants.VS_QUICK_FAILED, f"quick verification failed due to energy value mismatch: {expected_energy}, {energy}"
    return (success, status, message)

  def verify_solution(self, x):
    n_rows, n_cols = self.get_grid_size()
    try:
      grid = self.build_value_grid(x)
    except qe.QuboError as e:
      error_code = e.get_error_code()
      error_message = f"too many pieces in a one or more cells" \
        if error_code == constants.VS_MUTLIPLE_PIECES_IN_A_CELL \
        else f"unknown error"
      return (False, error_code, error_message)
    all_cells, piece_cells, threat_cells = [],[],[]
    for i in range(n_rows):
      for j in range(n_cols):
        cell = (i,j)
        all_cells.append(cell)
        if grid[i][j] != 0:
          piece_cells.append(cell)
          piece = grid[i][j]
          piece_threat_cells = self.get_threat_cells_allowed_in_grid(i, j, piece)
          threat_cells.extend(piece_threat_cells)
    all_cells, piece_cells, threat_cells = set(all_cells), \
      set(piece_cells), set(threat_cells)
    threat_cells_having_pieces = threat_cells.intersection(piece_cells)
    if len(threat_cells_having_pieces) != 0:
      return (False, constants.VS_PIECE_THREAT, f"one or more pieces are threatened by other pieces")
    free_cells = all_cells - piece_cells - threat_cells
    for cell in free_cells:
      for piece in VERIFY_PIECES_ORDER:
        (i, j) = cell
        piece_threat_cells = set(self.get_threat_cells_allowed_in_grid(i, j, piece))
        newly_threatened_free_cells = free_cells.intersection(piece_threat_cells)
        # This checks to see if the piece threatens only free cells
        # (i.e., not a cell already occupied by a piece or a cell
        # that is threatened by another piece placed on the board ).
        # If the piece threatens only free cells, then
        # the piece can placed on the board at position (i,j).
        # That is, the solution has not maximised the pieces
        # that can be placed on the board.
        if len(newly_threatened_free_cells) == len(piece_threat_cells):
          return (False, constants.VS_NOT_ENOUGH_PIECES,
            f"piece: {PIECE_DISPLAY_MAP[piece]} can be place on cell {(i,j)}, not a maximum solution")
    return (True, constants.VS_VERIFIED, "successfully verified")

  def get_qubo_matrix(self):
    return self.Q

  def get_constraint_matrix(self):
    return self.G

  def get_piece_count_in_solution(self, x):
    piece_count = 0
    for index in range(len(x)):
      if x[index] == 1:
        piece_count += 1
    return piece_count

  # The problem does not have a fixed solution energy.
  # It varies based on the number of pieces placed on
  # the board for the given sample x.
  # So, this function computes the expected energy of
  # the given sample x based on the pieces in it
  # It does not give the expected working solution's energy
  def get_solution_expected_energy(self, x):
    piece_count = self.get_piece_count_in_solution(x)
    h_expected = -1 * piece_count
    _, g_expected = self.get_solution_feasiblility_condition()
    return (h_expected + g_expected)

  def is_problem_exact_energy_available(self):
    return False

  def get_solution_feasiblility_condition(self):
    expected = 0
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
