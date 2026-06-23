import core
from core import qubo_error as qe
from core import qubo_solver as qs
from core import qubo_problem as qp
import devices
from devices import factory as mod_devices
import configs
from configs import config_loader as cl
from . import constants

from abc import abstractmethod
import copy

DEFAULT_CONFIG_PATH = "configs/defaults/solver_config.json"

CONFIGURATIONS = [
  "USE_RUN_ATTEMPTS",
  "DEVICE",
  "DISPLAY_STATUS_CODE_MAP",
  "EAGER_STOP",
  "DISPLAY"
]

def load_config():
  CM = cl.load_config(DEFAULT_CONFIG_PATH, CONFIGURATIONS)
  config_loaded = cl.verify_config(CM, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return CM

CM = load_config()

class DefaultSolver(qs.QuboSolver):

  def __init__(self, config):
    self.solver_config = cl.override_config(CM, config, CONFIGURATIONS) 
    device = self.solver_config["DEVICE"]
    self.device = mod_devices.DeviceFactory.get_device(device)
    self.run_multi = self.solver_config["USE_RUN_ATTEMPTS"]

  @abstractmethod
  def load_problem(self, index, config):
    self.update_config(config)
    return index

  @abstractmethod
  def get_penalties(self, index):
    pass

  def update_config(self, config):
    self.device.reset_and_update_config(config)

  def should_skip_problem(self, problem):
    penalties = problem.get_penalty()
    return constants.UNKNOWN_PENALTY in penalties

  def should_display(self, display, success):
    if display == qs.D_ALWAYS or (display == qs.D_SUCCESS and success):
      return True
    return False

  def display_message(self, display, problem, sample, verify_res):
    success, status, message = verify_res
    if not self.should_display(display, success):
      return
    print(f"{success}, {status}, {message}")
    if success:
      problem.display(sample)

  def verify_solution(self, problem, x, energy):
    success, status, message = problem.quick_verify_solution(x, energy)
    if success:
      success, status, message = problem.verify_solution(x)
    return success, status, message

  def solve(self, problem, steps):
    run_iters = self.device.get_run_attempts() if self.run_multi \
      else 1
    status_codes = {}
    count, solns = 0, []
    display, eager_stop = self.solver_config["DISPLAY"], self.solver_config["EAGER_STOP"]
    Q = problem.get_qubo_matrix()

    for index in range(run_iters):
      algo = self.device.choose_algo(Q, index)
      print(f"attempt: {index + 1}, algo: {algo}")

      for step in range(steps):
        samples, energies = self.device.run_qubo(Q, algo)
        for sample, energy in zip(samples, energies):
          verify_res = self.verify_solution(problem, sample, energy)
          self.display_message(display, problem, sample, verify_res)
          success, status, _ = verify_res
          status_codes[status] = status_codes[status] + 1 \
            if status in status_codes else 1
          if success:
            count += 1
            solns.append({"x": sample, "energy": energy})
          if success and eager_stop:
            break
        if count > 0 and eager_stop:
          break

      if count > 0:
        print(f"success on attempt: {index + 1}, algo: {algo}")
        break

    if self.solver_config["DISPLAY_STATUS_CODE_MAP"]:
        print(f"status codes: {status_codes}")

    return count, solns

  def solve_many(self, indices, steps, config):
    prob_success = []
    eager_stop = self.solver_config["EAGER_STOP"]
    for index in indices:
      problem = self.load_problem(index, config[index])
      print(f"## puzzle {index}:")
      problem.display_puzzle()
      if self.should_skip_problem(problem):
        print(f"skipping problem {index} due to unknown penalties: {problem.get_penalty()}")
        continue
      count, solns = self.solve(problem, steps)
      success = count > 0
      print(f"## puzzle {index} result: {success}, {count}/{steps}")
      print(f"is eager_stop enabled: {eager_stop}")
      print()
      prob_success.append((index, success, problem.get_penalty()))
    print(f"## all results: ")
    for index, success, w in prob_success:
      print(f"puzzle {index} [{w}]: {success}")
