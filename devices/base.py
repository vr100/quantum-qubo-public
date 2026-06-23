from abc import ABC, abstractmethod
import core
from core import qubo_error as qe

class Device(ABC):

  @abstractmethod
  def _run_qubo(self, Q, algo):
    pass

  @abstractmethod
  def get_device_name(self):
    pass

  @abstractmethod
  def get_run_attempts(self):
    pass

  @abstractmethod
  def choose_algo(self, Q, run_index):
    pass

  @abstractmethod
  def get_energy(self, Q, x):
    pass

  @abstractmethod
  def reset_and_update_config(self, config):
    pass

  def run_qubo(self, Q, algo):
    try:
      results = self._run_qubo(Q, algo)
      return results
    except qe.QuboError as e:
      print(e)
    return [],[]
