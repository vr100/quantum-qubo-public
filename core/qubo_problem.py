from abc import ABC, abstractmethod

class QuboProblem(ABC):

  @abstractmethod
  def setup_problem(self, config):
    pass

  @abstractmethod
  def build_qubo_matrix(self):
    pass

  @abstractmethod
  def build_constraint_matrix(self):
    pass

  @abstractmethod
  def display(self, x):
    pass

  @abstractmethod
  def quick_verify_solution(self, x, energy):
    pass

  @abstractmethod
  def verify_solution(self, x):
    pass

  @abstractmethod
  def get_qubo_matrix(self):
    pass

  @abstractmethod
  def get_constraint_matrix(self):
    pass

  @abstractmethod
  def get_solution_feasiblility_condition(self):
    pass

  @abstractmethod
  def display_puzzle(self):
    pass

  @abstractmethod
  def update_penalty(self, penalties):
    pass

  @abstractmethod
  def get_penalty(self):
    pass

  @abstractmethod
  def is_problem_exact_energy_available(self):
    pass

  @abstractmethod
  def get_solution_expected_energy(self):
    pass

  @abstractmethod
  def get_constraint_count(self):
    pass
