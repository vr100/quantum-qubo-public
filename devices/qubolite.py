from . import base
from . import constants
from . import qubo_fixed as fqubo
import configs
from configs import config_loader as cl
import core
from core import qubo_error as qe

import numpy as np
from qubolite import qubo
from qubolite.solving import anneal
from qubolite.solving import subspace_search
from qubolite.solving import simulated_annealing
from qubolite.solving import random_search
from qubolite.solving import local_descent
from qubolite.solving import local_descent_search
from qubolite.solving import local2_descent
from qubolite.solving import local2_descent_search

# References:
# Qubolite API
#     https://smuecke.github.io/qubolite/api.html

S_ANNEAL, S_SIM_ANNEAL, S_SEARCH, S_RAND_SEARCH = \
  "anneal", "simulated_anneal", "subspace_search", "rand_search"
S_DESCENT, S_DESCENT_SEARCH, S_DESCENT_2, S_DESCENT_SEARCH_2 = \
  "local_descent", "local_descent_search", \
  "local_descent_2", "local_descent_search_2"

DEFAULT_CONFIG_PATH = "configs/defaults/qubolite_config.json"

CONFIGURATIONS = [
  "SIM_ANNEAL_TEMP",
  "SIM_ANNEAL_SCHEDULE",
  "SIM_STEPS",
  "SIM_HALF_TIME",
  "ANNEAL_SAMPLES",
  "ANNEAL_ITERS",
  "DESCENT_SEARCH_2_STEPS",
  "ALGO_LIST"
]

def load_config():
  CM = cl.load_config(DEFAULT_CONFIG_PATH, CONFIGURATIONS)
  config_loaded = cl.verify_config(CM, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return CM

CM = load_config()

DESCENT_ALGO = [S_DESCENT, S_DESCENT_SEARCH]
DESCENT_2_ALGO = [S_DESCENT_2, S_DESCENT_SEARCH_2]
SEARCH_ALGO = [S_SEARCH, S_RAND_SEARCH, S_DESCENT_SEARCH, S_DESCENT_SEARCH_2]


class QuboliteSimulator(base.Device):

  def __init__(self):
    self.config = CM

  def get_device_name(self):
    return constants.D_QUBO

  def choose_algo(self, Q, run_index):
    algos = self.config["ALGO_LIST"]
    algo_index = run_index
    algo_index = algo_index % len(algos)
    return algos[algo_index]

  def get_solver_result_index(self, solver_algo):
    if solver_algo == S_SIM_ANNEAL:
      return 0
    return -1

  def get_qubo(self, Q, solver_algo):
    if solver_algo in DESCENT_ALGO:
      return fqubo.fixedqubo(Q, 1)
    elif solver_algo in DESCENT_2_ALGO:
      return fqubo.fixedqubo(Q, 2)
    return qubo(Q)

  def get_solver_fn_args(self, Q, solver_algo):
    qubo_obj = self.get_qubo(Q, solver_algo)
    args = {"Q": qubo_obj}
    args_map = {
      S_ANNEAL: {"return_raw": True, "samples": self.config["ANNEAL_SAMPLES"],
        "iters": self.config["ANNEAL_ITERS"]},
      S_SIM_ANNEAL: {"n_parallel": 1,
        "schedule": self.config["SIM_ANNEAL_SCHEDULE"],
        "halftime": self.config["SIM_HALF_TIME"],
        "init_temp": self.config["SIM_ANNEAL_TEMP"], "steps": self.config["SIM_STEPS"]},
      S_RAND_SEARCH: {"n_parallel": 1},
      S_DESCENT_SEARCH_2: {"steps": self.config["DESCENT_SEARCH_2_STEPS"]}
    }
    if solver_algo in args_map:
      args = args | args_map[solver_algo]
    return args

  def get_solver_fn(self, solver_algo):
    fn_map = {
      S_ANNEAL: anneal,
      S_SIM_ANNEAL: simulated_annealing,
      S_SEARCH: subspace_search,
      S_RAND_SEARCH: random_search,
      S_DESCENT: local_descent,
      S_DESCENT_SEARCH: local_descent_search,
      S_DESCENT_2: local2_descent,
      S_DESCENT_SEARCH_2: local2_descent_search
    }
    if solver_algo not in fn_map:
      solver_algo = S_ANNEAL
    return fn_map[solver_algo]

  def get_solver_fn_info(self, Q, algo):
    solver_fn = self.get_solver_fn(algo)
    solver_fn_args = self.get_solver_fn_args(Q, algo)
    solver_rindex = self.get_solver_result_index(algo)
    return solver_fn, solver_fn_args, solver_rindex

  def _run_qubo(self, Q, algo):
    if algo in SEARCH_ALGO:
      np.infty = np.inf
    solver_fn, args, rindex = self.get_solver_fn_info(Q, algo)
    results = solver_fn(**args)
    if rindex != -1:
      results = results[rindex]
    sample = results[0]
    energy = self.get_energy(Q, sample)
    return [sample], [energy]

  def get_energy(self, Q, x):
    qubo_obj = qubo(Q)
    energy = qubo_obj(x)
    return energy

  def get_run_attempts(self):
    return len(self.config["ALGO_LIST"])

  def reset_and_update_config(self, config):
    self.config = cl.override_config(CM, config, CONFIGURATIONS)
