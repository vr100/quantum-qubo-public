from . import samples
import devices
from devices import constants
from . import constants as mod_constants
n_puzzles = samples.n_puzzles

## default
default_penalties = [(1,1,1)] * n_puzzles

## dwave
algo_based_dwave_penalties = {
mod_constants.ST_VERTICES: [
  [2.008],
  [2.002],
  [2.015],
  # note: bigger board sizes do not work well with vertices approach
  *[[-1]] * 9
],
mod_constants.ST_EDGES: [
  [48.415],
  [58.429],
  [68.329],
  [98.515],
  [115.507],
  [94.117],
  [172.298],
  [211.2],
  [235.708],
  [474.955],
  [662.647],
  [877.902],
]
}

dwave_penalties = [
  {mod_constants.ST_VERTICES: v1, mod_constants.ST_EDGES: v2}
  for v1, v2 in zip(algo_based_dwave_penalties[mod_constants.ST_VERTICES],
    algo_based_dwave_penalties[mod_constants.ST_EDGES])
]

## qubolite
algo_based_qubo_penalties = {
mod_constants.ST_VERTICES: [
  # note: could not find penalty values that work
  *[[-1]]*12
],
mod_constants.ST_EDGES: [
  [51.736],
  [51.02],
  [67.156],
  [111.692],
  [126.424],
  [112.395],
  # note: unable to find penalty values that work for bigger board sizes
  *[[-1]]*6
]
}

qubo_penalties = [
  {mod_constants.ST_VERTICES: v1, mod_constants.ST_EDGES: v2}
  for v1, v2 in zip(algo_based_qubo_penalties[mod_constants.ST_VERTICES],
    algo_based_qubo_penalties[mod_constants.ST_EDGES])
]

penalty_map = {
  constants.D_DEFAULT: default_penalties,
  constants.D_DWAVE: dwave_penalties,
  constants.D_QUBO: qubo_penalties
}
