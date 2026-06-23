from . import problem_vertices as pv
from . import problem_edges as pe
from . import constants
import configs
from configs import config_loader as cl

DEFAULT_CONFIG_PATH = "configs/knightstour/problem_config.json"

CONFIGURATIONS = [
  "SOLVER_TYPE"
]

def load_config():
  config = cl.load_config_with_sections(DEFAULT_CONFIG_PATH)
  config = config["problem_factory"]
  config_loaded = cl.verify_config(config, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return config

CM = load_config()

class ProblemFactory:

  config = CM

  @classmethod
  def load_problem(cls, config, index, penalties):
    print(f"loading problem {index}")
    solver_type = cls.config["SOLVER_TYPE"]
    penalties = penalties[solver_type]
    if solver_type == constants.ST_VERTICES:
      problem = pv.KnightsTourProblemVertices(config, index, penalties)
    else:
      problem = pe.KnightsTourProblemEdges(config, index, penalties)
    return problem
