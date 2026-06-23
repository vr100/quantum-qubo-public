from . import default_solver as mod_solver
import core
from core import qubo_error as qe
from core import qubo_penalty as qp
from core import qubo_solver as qs
import devices
from devices import factory as mod_devices
import configs
from configs import config_loader as cl

from abc import abstractmethod
import numpy as np

DEFAULT_CONFIG_PATH = "configs/defaults/penalty_solver_config.json"

CONFIGURATIONS = [
  "USE_RUN_ATTEMPTS",
  "DEVICE",
  "EAGER_STOP",
  "DISPLAY",
  "CHECK_FEASIBILITY"
]

def load_config():
  CM = cl.load_config(DEFAULT_CONFIG_PATH, CONFIGURATIONS)
  config_loaded = cl.verify_config(CM, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return CM

CM = load_config()

class DefaultPenaltySolver(qp.QuboPenalty):

  def __init__(self, config):
    self.default_config = cl.override_config(CM, config, CONFIGURATIONS)
    device = self.default_config["DEVICE"]
    self.device = mod_devices.DeviceFactory.get_device(device)
    self.run_multi = self.default_config["USE_RUN_ATTEMPTS"]

  @abstractmethod
  def get_verify_solver(self):
    pass

  @abstractmethod
  def load_problem(self, index, config):
    pass

  def update_config(self, config):
    self.device.reset_and_update_config(config)
    self.reset_and_update_config(config)

  def verify_solution(self, problem, x, energy):
    solver = self.get_verify_solver()
    verify_res = solver.verify_solution(problem, x, energy)
    solver.display_message(qs.D_SUCCESS, problem, x, verify_res)
    success = verify_res[0]
    return success

  def solve(self, problem, steps):
    run_iters = self.device.get_run_attempts() if self.run_multi \
      else 1
    Q = problem.get_qubo_matrix()
    count, data = 0, []
    for index in range(run_iters):
      algo = self.device.choose_algo(Q, index)
      for step in range(steps):
        samples, energies = self.device.run_qubo(Q, algo)
        if self.default_config["CHECK_FEASIBILITY"]:
          success_count, solns = self.find_feasible_solutions(
            problem, samples, energies)
        else:
          solns = [{"x": sample, "energy": energy}
            for (sample, energy) in zip(samples, energies)]
          success_count = len(solns)
        if success_count > 0:
          count += success_count
          data.extend(solns)
        if success_count > 0 and self.default_config["EAGER_STOP"]:
          print(f"{success}, eagerly stopping...")
          return count, data
      if count > 0:
        print(f"{algo}: {count > 0}, {count}/{steps}")
        return count, data
    return count, data

  def is_solution_feasible(self, problem, x):
    G = problem.get_constraint_matrix()
    g_energy = self.device.get_energy(G, x)
    operator, expected = problem.get_solution_feasiblility_condition()
    # debug helper
    #print(g_energy, expected)
    return operator(g_energy, expected)

  def find_penalty(self, problem):
    penalty_solver = self
    verify_solver = self.get_verify_solver()
    return self.run_penalty_algo(problem, penalty_solver, verify_solver)

  def find_penalty_n_times(self, problem, n):
    success, w = False, []
    for i in range(n):
      print(f"#### attempt: {i+1}")
      try:
        success, w = self.find_penalty(problem)
        if success:
          print(f"Success on attempt: {i+1}")
          break
      except qe.QuboError as e:
        print(f"Error: {e}")
    return success, w

  def find_penalty_many(self, indices, n, config):
    prob_result = []
    for index in indices:
      problem = self.load_problem(index, config[index])
      print(f"## puzzle {index}:")
      problem.display_puzzle()
      success, w = self.find_penalty_n_times(problem, n)
      penalties = [float(wi) for wi in w]
      prob_result.append((index, success, penalties))
      print(f"## puzzle {index} result: {success}, {penalties}")
      print()
    print(f"## all results: ")
    for index, success, w in prob_result:
      print(f"puzzle {index} [{w}]: {success}")
