from . import samples
from . import solver as mod_solver
import solvers
from solvers import default_penalty_solver as dps
import devices
from devices import constants
import configs
from configs import config_loader as cl

DEFAULT_CONFIG_PATH = "configs/knightstour/penalty_solver_config.json"
PER_PROBLEM_CONFIG_PATH = "configs/knightstour/penalty_solver_overrides.json"

CONFIGURATIONS = [
  "PS_STEPS",
  "SEL_INDICES",
  "DEVICE",
  "USE_RUN_ATTEMPTS",
]

def load_config():
  config = cl.load_config_with_sections(DEFAULT_CONFIG_PATH)
  ps_config = config["penalty_solver"]
  solver_config = config["solver"]
  device = ps_config["DEVICE"]
  prob_config = cl.load_config_with_index_override(PER_PROBLEM_CONFIG_PATH,
    device, samples.n_puzzles)
  config_loaded = cl.verify_config(ps_config, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return (ps_config, solver_config, prob_config)

CM, SOLVER_CM, PROB_CM = load_config()

ALL_INDICES = list(range(samples.n_puzzles))

class KnightsTourPenaltySolver(dps.DefaultPenaltySolver):

  def __init__(self, config, solver_config):
    super().__init__(config)
    self.verify_solver = mod_solver.KnightsTourSolver(solver_config)

  def get_verify_solver(self):
    return self.verify_solver

  def load_problem(self, index, config):
    self.update_config(config)
    return self.verify_solver.load_problem(index, config)

def execute():
  solver = KnightsTourPenaltySolver(CM, SOLVER_CM)
  indices, steps = CM["SEL_INDICES"], CM["PS_STEPS"]
  if len(indices) == 0:
    indices = ALL_INDICES
  solver.find_penalty_many(indices, steps, PROB_CM)

def main():
  execute()

if __name__ == "__main__":
  main()
