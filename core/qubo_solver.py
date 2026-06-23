from abc import ABC, abstractmethod

D_ALWAYS, D_SUCCESS, D_NEVER = "always", "success", "never"

class QuboSolver(ABC):

  @abstractmethod
  def solve(self, problem, steps, eager_stop, display):
    pass

  @abstractmethod
  def verify_solution(self, problem, x, energy):
    pass

  @abstractmethod
  def display_message(display, problem, x, verify_res):
    pass
