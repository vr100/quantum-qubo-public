from . import samples
import devices
from devices import constants
n_puzzles = samples.n_puzzles

## default
default_penalties = [(1,1)] * n_puzzles

## dwave
dwave_penalties = [
  [6.185, 1.936],
  [7.647, 11.505],
  [7.843, 11.389],
  [8.0, 13.545],
  [9.81, 14.804],
  [12.567, 4.211],
  [2.0, 0.614],
  [1.947, 3.359]
]

## qubolite
qubo_penalties = [
  [8.0, 8.0],
  [9.0, 9.0],
  [8.0, 8.0],
  [1.693, 1.0],
  [2.0, 2.0],
  [13.0, 13.0],
  [1.554, 0.881],
  [2.0, 0.614]
]

penalty_map = {
  constants.D_DEFAULT: default_penalties,
  constants.D_DWAVE: dwave_penalties,
  constants.D_QUBO: qubo_penalties
}
