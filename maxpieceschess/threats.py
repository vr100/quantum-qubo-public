from . import constants
from core import qubo_error as qe

class Threats:

  @classmethod
  def get_threat_row_positions(cls, i, j, n_rows, n_cols):
    threat_row_positions = [(i, that_j)
      for that_j in range(n_cols) if j != that_j]
    return threat_row_positions

  @classmethod
  def get_threat_col_positions(cls, i, j, n_rows, n_cols):
    threat_col_positions = [(that_i, j)
      for that_i in range(n_rows) if i != that_i]
    return threat_col_positions

  # in diagonal, difference of coordinates is same
  @classmethod
  def get_threat_diag_positions(cls, i, j, n_rows, n_cols):
    threat_diag_positions = [(that_i, that_j)
      for that_i in range(n_rows) for that_j in range(n_cols)
      if (that_j - that_i) == (j - i) and
      (i != that_i or j != that_j)]
    return threat_diag_positions

  # in anti diagonal, sum of coordinates is same
  @classmethod
  def get_threat_anti_diag_positions(cls, i, j, n_rows, n_cols):
    threat_anti_diag_positions = [(that_i, that_j)
      for that_i in range(n_rows) for that_j in range(n_cols)
      if (that_i + that_j) == (i + j) and
      (i != that_i or j != that_j)]
    return threat_anti_diag_positions

  @classmethod
  def get_pawn_threats(cls, i, j, n_rows, n_cols):
    threat_positions = [
      (i-1, j-1), (i-1, j+1),
      (i+1, j-1), (i+1, j+1)
    ]
    return threat_positions

  @classmethod
  def get_king_threats(cls, i, j, n_rows, n_cols):
    threat_positions = [
      (i-1, j-1), (i-1, j), (i-1, j+1),
      (i, j-1), (i, j+1),
      (i+1, j-1), (i+1, j), (i+1, j+1)
    ]
    return threat_positions

  @ classmethod
  def get_queen_threats(cls, i, j, n_rows, n_cols):
    threat_row_positions = cls.get_threat_row_positions(i, j, n_rows, n_cols)
    threat_col_positions = cls.get_threat_col_positions(i, j, n_rows, n_cols)
    threat_diag_positions = cls.get_threat_diag_positions(i, j, n_rows, n_cols)
    threat_anti_diag_positions = cls.get_threat_anti_diag_positions(i, j, n_rows, n_cols)
    threat_positions = [
      *threat_row_positions,
      *threat_col_positions,
      *threat_diag_positions,
      *threat_anti_diag_positions
    ]
    return threat_positions

  @classmethod
  def get_rook_threats(cls, i, j, n_rows, n_cols):
    threat_row_positions = cls.get_threat_row_positions(i, j, n_rows, n_cols)
    threat_col_positions = cls.get_threat_col_positions(i, j, n_rows, n_cols)
    threat_positions = [
      *threat_row_positions,
      *threat_col_positions
    ]
    return threat_positions

  @classmethod
  def get_bishop_threats(cls, i, j, n_rows, n_cols):
    threat_diag_positions = cls.get_threat_diag_positions(i, j, n_rows, n_cols)
    threat_anti_diag_positions = cls.get_threat_anti_diag_positions(i, j, n_rows, n_cols)
    threat_positions = [
      *threat_diag_positions,
      *threat_anti_diag_positions
    ]
    return threat_positions

  @classmethod
  def get_knight_threats(cls, i, j, n_rows, n_cols):
    threat_positions =[
      (i-2, j-1), (i-2, j+1),
      (i-1, j-2), (i-1, j+2),
      (i+1, j-2), (i+1, j+2),
      (i+2, j-1), (i+2, j+1)
    ]
    return threat_positions

PIECE_THREAT_FN_MAP = {
  constants.PIECE_PAWN: Threats.get_pawn_threats,
  constants.PIECE_KING: Threats.get_king_threats,
  constants.PIECE_QUEEN: Threats.get_queen_threats,
  constants.PIECE_ROOK: Threats.get_rook_threats,
  constants.PIECE_BISHOP: Threats.get_bishop_threats,
  constants.PIECE_KNIGHT: Threats.get_knight_threats
}

def get_threat_fn(piece):
  if piece not in PIECE_THREAT_FN_MAP:
    raise qe.QuboError(f"unknown piece type: {piece}")
  return PIECE_THREAT_FN_MAP[piece]
