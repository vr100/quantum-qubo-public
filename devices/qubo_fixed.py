from qubolite import qubo
import core
from core import qubo_error as qe
import numpy as np

FD_DX, FD_DX2 = "fd_dx", "fd_dx2"

# reference source code:
# (master branch reference):
# https://github.com/smuecke/qubolite/blob/master/qubolite/solving.py
# (exact commit based reference):
# https://github.com/smuecke/qubolite/blob/c0b96122767e36ebca3d5bd7ea331f190432c619/qubolite/solving.py

# breaking out of infinite loop in qubolite descent algorithms
class fixedqubo(qubo):

  def __init__(self, Q, dfix):
    super().__init__(Q)
    if dfix == 1:
      self.fix_derivative = FD_DX
    else:
      self.fix_derivative = FD_DX2

  def dx(self, x):
    if self.fix_derivative != FD_DX:
      return super().dx(x)
    dx_value = super().dx(x)
    am = np.argmin(dx_value)
    if np.isclose(dx_value[am], 0):
      dx_value[dx_value < 0] = 0
    return dx_value

  def dx2(self, x):
    if self.fix_derivative != FD_DX2:
      return super().dx2(x)
    dx2_value = super().dx2(x)
    i, j = np.unravel_index(np.argmin(dx2_value), dx2_value.shape)
    if np.isclose(dx2_value[i, j], 0):
      dx2_value[dx2_value < 0] = 0
    return dx2_value
