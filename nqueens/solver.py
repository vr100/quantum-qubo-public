import solvers
from solvers import default_solver as ds
import devices
from devices import constants
from . import samples
from . import problem as mod_problem
import configs
from configs import config_loader as cl

DEFAULT_CONFIG_PATH = "configs/nqueens/solver_config.json"
PER_PROBLEM_CONFIG_PATH = "configs/nqueens/solver_overrides.json"

CONFIGURATIONS = [
  "SOLVER_STEPS",
  "SEL_INDICES",
  "DEVICE",
  "USE_RUN_ATTEMPTS",
  "N_CONSTRAINTS"
]

def load_config():
  config = cl.load_config(DEFAULT_CONFIG_PATH, CONFIGURATIONS)
  device = config["DEVICE"]
  prob_config = cl.load_config_with_index_override(PER_PROBLEM_CONFIG_PATH,
    device, samples.n_puzzles)
  config_loaded = cl.verify_config(config, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return (config, prob_config)

CM, PROB_CM = load_config()

ALL_INDICES = list(range(samples.n_puzzles))

class NQueensSolver(ds.DefaultSolver):

  def __init__(self, config):
    super().__init__(config)
    self.config = cl.override_config(CM, config, CONFIGURATIONS)

  def load_problem(self, index, config):
    super().load_problem(index, config)
    penalties = self.get_penalties(index)
    problem = mod_problem.NQueensProblem(config, index, penalties)
    return problem

  def get_penalties(self, index):
    penalties = [1] * self.config["N_CONSTRAINTS"]
    return penalties

  def get_penalties_to_fix(self, index):
    device_name = self.device.get_device_name()
    return pv.penalty_map[device_name][index]

def execute():
  solver = NQueensSolver(CM)
  indices, steps = CM["SEL_INDICES"], CM["SOLVER_STEPS"]
  if len(indices) == 0:
    indices = ALL_INDICES
  solver.solve_many(indices, steps, PROB_CM)

def main():
  execute()

if __name__ == "__main__":
  main()
