from . import base
from . import constants
import configs
from configs import config_loader as cl
import core
from core import qubo_error as qe

import dimod
from dwave.samplers import SimulatedAnnealingSampler
from dwave.samplers import SteepestDescentSampler
from dwave.samplers import TabuSampler
from dwave.samplers import PathIntegralAnnealingSampler
from dwave.samplers import SteepestDescentComposite

# References:
# Dwave dimod API
#     https://docs.dwavequantum.com/en/latest/ocean/api_ref_dimod/
# Dwave simulator samplers API
#     https://docs.dwavequantum.com/en/latest/ocean/api_ref_samplers/index.html

S_SIM_ANNEAL, S_STEEP_DESCENT = "simulated_anneal", "steep_descent"
S_TABU, S_SIM_QUANTUM_ANNEAL = "tabu", "simulated_quantum_anneal"
S_STEEP_DESCENT_COMPOSITE = "steep_descent_composite"

DEFAULT_CONFIG_PATH = "configs/defaults/dwave_simulator_config.json"

CONFIGURATIONS = [
  "SIM_TABU_RESTARTS",
  "SIM_TABU_TIMEOUT",
  "SIM_TABU_COEF_Z_RESTART",
  "SIM_TABU_ENERGY_THRESHOLD",
  "SIM_ANNEAL_N_SWEEPS",
  "SIM_ANNEAL_BETA_SCHEDULE",
  "SIM_ANNEAL_BETA_RANGE",
  "SIM_ANNEAL_ACCEPTANCE_CRITERIA",
  "SIM_ANNEAL_N_SWEEPS_PER_BETA",
  "SIM_ANNEAL_RANDOMIZE_ORDER",
  "ALGO_LIST"
]

def load_config():
  CM = cl.load_config(DEFAULT_CONFIG_PATH, CONFIGURATIONS)
  config_loaded = cl.verify_config(CM, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return CM

CM = load_config()

class DWaveSimulator(base.Device):

  def __init__(self):
    self.config = CM

  def get_device_name(self):
    return constants.D_DWAVE

  def choose_algo(self, Q, run_index):
    algos = self.config["ALGO_LIST"]
    algo_index = run_index
    algo_index = algo_index % len(algos)
    chosen_algo = algos[algo_index]
    return chosen_algo

  def get_bqm(self, Q):
    bqm = dimod.BinaryQuadraticModel(Q, "BINARY", offset=0.0)
    return bqm

  def get_simulated_annealing_sampler(self):
    return SimulatedAnnealingSampler(), {
        "num_sweeps": self.config["SIM_ANNEAL_N_SWEEPS"],
        "beta_schedule_type": self.config["SIM_ANNEAL_BETA_SCHEDULE"],
        "beta_range": self.config["SIM_ANNEAL_BETA_RANGE"],
        "proposal_acceptance_criteria": self.config["SIM_ANNEAL_ACCEPTANCE_CRITERIA"],
        "num_sweeps_per_beta": self.config["SIM_ANNEAL_N_SWEEPS_PER_BETA"],
        "randomize_order": self.config["SIM_ANNEAL_RANDOMIZE_ORDER"] }

  def get_sampler(self, algo):
    if algo == S_STEEP_DESCENT:
      return SteepestDescentSampler(), {}
    elif algo == S_SIM_ANNEAL:
      return self.get_simulated_annealing_sampler()
    elif algo == S_TABU:
      return TabuSampler(), {"num_restarts": self.config["SIM_TABU_RESTARTS"],
        "timeout": self.config["SIM_TABU_TIMEOUT"],
        "coefficient_z_first": self.config["SIM_TABU_COEF_Z_RESTART"],
        "energy_threshold": self.config["SIM_TABU_ENERGY_THRESHOLD"]}
    elif algo == S_SIM_QUANTUM_ANNEAL:
      return PathIntegralAnnealingSampler(), {}
    elif algo == S_STEEP_DESCENT_COMPOSITE:
      simulated_sampler, sampler_args = self.get_simulated_annealing_sampler()
      return SteepestDescentComposite(simulated_sampler), sampler_args
    return self.get_simulated_annealing_sampler()

  def _run_qubo(self, Q, algo):
    bqm = self.get_bqm(Q)
    sampler, args = self.get_sampler(algo)
    samples, energies = [],[]
    results = sampler.sample(bqm, **args)
    for data in results.data():
      samples.append(data.sample)
      energies.append(data.energy)
    return samples, energies

  def get_energy(self, Q, x):
    bqm = self.get_bqm(Q)
    energy = bqm.energy(x)
    return energy

  def get_run_attempts(self):
    return len(self.config["ALGO_LIST"])

  def reset_and_update_config(self, config):
    self.config = cl.override_config(CM, config, CONFIGURATIONS)
