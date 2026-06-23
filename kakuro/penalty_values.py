from . import samples
import devices
from devices import constants
n_puzzles = samples.n_puzzles

## default
default_penalties = [(0,0)] * n_puzzles

## dwave
dwave_penalties = [
  [1.494, 1.308],
  [1.693, 1.0],
  [1.693, 1.0],
  [1.518, 1.278],
  [7.01, 7.01],
  [1.693, 1.0],
  [1.579, 1.195],
  [1.606, 1.154]
]

## qubolite
qubo_penalties = [
  [1.693, 1.0],
  [1.502, 1.299],
  [1.693, 1.0],
  [1.435, 1.375],
  [7.76, 6.168],
  [1.693, 1.0],
  [3.386, 2.0],
  [1.072, 2.687]
]

penalty_map = {
  constants.D_DEFAULT: default_penalties,
  constants.D_DWAVE: dwave_penalties,
  constants.D_QUBO: qubo_penalties
}
