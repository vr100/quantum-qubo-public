from abc import ABC, abstractmethod
from . import qubo_error as qe
from . import qubo_solver as qs
import configs
from configs import config_loader as cl
import copy, math, random
import numpy as np

# References:
# Evaluation of Sensitivity Analysis of Penalty Weights in QUBO
#     https://dl.acm.org/doi/10.1145/3712255.3734285
#     https://ore.exeter.ac.uk/articles/conference_contribution/Evaluation_of_Sensitivity_Analysis_of_Penalty_Weights_in_QUBO/30732059
# Exact and Sequential Penalty Weights in Quadratic
# Unconstrained Binary Optimisation with a Digital Annealer
#     https://dl.acm.org/doi/10.1145/3520304.3528925
#     https://ore.exeter.ac.uk/articles/conference_contribution/Exact_and_sequential_penalty_weights_in_quadratic_unconstrained_binary_optimisation_with_a_digital_annealer/29786405

S_SCALED, S_BINARY, S_SEQ_RANGE = "scaled", "binary", "range"
M_ENERGY, M_PENALTY, M_UNLIKELY = "energy", "penalty", "unlikely"

MAX_VALUE = float("inf")
ROUND_FACTOR = 3
TOLERANCE_FACTOR = 10 ** -(ROUND_FACTOR)

DEFAULT_CONFIG_PATH = "configs/defaults/qubo_penalty_config.json"

CONFIGURATIONS = [
  "SEARCH_ALGO",
  "SEARCH_CHOOSE_ATTR",
  "PENALTY_STEPS",
  "VERIFY_STEPS",
  "SEARCH_ITERS",
  "RANGE_SEARCH_ITERS",
  "S_RANGE",
  "S_ITERS",
  "ENABLE_FEASIBILITY_CHECK",
  "RANGE_UNLIKELY_TOLERANCE"
]

def load_config():
  CM = cl.load_config(DEFAULT_CONFIG_PATH, CONFIGURATIONS)
  config_loaded = cl.verify_config(CM, CONFIGURATIONS)
  if not config_loaded:
    raise qe.QuboError(f"config {CM} does not have the required keys: {CONFIGURATIONS}")
  return CM

CM = load_config()

class QuboPenalty(ABC):

  def __init__(self, config):
    self.reset_and_update_config(config)

  @abstractmethod
  def is_solution_feasible(self, problem, x):
    pass

  @abstractmethod
  def verify_solution(self, problem, x, energy):
    pass

  def find_exact_solutions(self, problem, samples_with_energies):
    if not problem.is_problem_exact_energy_available():
      return []
    expected_energy = problem.get_solution_expected_energy(x=None)
    matching_solns = [item for item in samples_with_energies
      if item["energy"] == expected_energy]
    return matching_solns

  def find_exact_penalty(self, problem):

    n_constraints = problem.get_constraint_count()
    w = [1] * n_constraints
    problem.update_penalty(w)
    Q = problem.get_qubo_matrix()

    n, _ = Q.shape
    terms = []
    for i in range(n):
      pos_term = Q[i][i]
      neg_term = - Q[i][i]
      for j in range(n):
        if Q[i][j] > 0:
          pos_term = pos_term + Q[i][j]
        else:
          neg_term = neg_term - Q[i][j]
      terms.extend([pos_term, neg_term])
    w_u = np.max(terms)
    return w_u

  def find_feasible_solutions(self, problem, samples, energies):
    count, feasible_solns = 0, []
    for sample, energy in zip(samples, energies):
      if self.is_solution_feasible(problem, sample):
        count += 1
        feasible_solns.append({"x": sample, "energy": energy})
    return count, feasible_solns

  def solve_with_penalty(self, solver, problem, steps, w):
    print(f"solving with penalty: {w}")
    problem.update_penalty(w)
    count, data = solver.solve(problem, steps)
    exact_solns = self.find_exact_solutions(problem, data)
    if len(exact_solns) > 0:
      first_soln = exact_solns[0]
      x, energy = first_soln["x"], first_soln["energy"]
      success = self.verify_solution(problem, x, energy)
      exact_solns = [first_soln] if success else []
    return count, data, exact_solns

  def get_min_energy(self, data):
    min_soln = min(data, key=lambda item: item["energy"],
        default={"energy": MAX_VALUE})
    min_energy = min_soln["energy"]
    if min_energy < MAX_VALUE:
      return min_energy, min_soln["x"]
    return None, None

  def scaled_sequential_search(self, problem, w_u,
    solver, search_iters=0, a=None, b=None):
    search_iters = search_iters if search_iters > 0 else \
      self.qp_config["SEARCH_ITERS"]
    print("scaled sequential search ...")
    print(f"w_u: {w_u}, a: {a}, b: {b}, iters: {search_iters}")

    min_attr = self.qp_config["SEARCH_CHOOSE_ATTR"]
    n = problem.get_constraint_count()
    t = search_iters
    steps = self.qp_config["PENALTY_STEPS"]

    if a == None: a = 1
    if b == None: b = w_u
    factor = b / a
    w, sf = a, float(np.pow(factor, 1/t))
    while sf < TOLERANCE_FACTOR:
      print(f"change t from {t}  to {t/2} to adjust scaling factor")
      t = t/2
      sf = float(np.pow(factor, 1/t))
    solns = []
    for i in range(t):
      w_list = [w] * n
      success, data, es = self.solve_with_penalty(solver, problem, steps, w_list)
      if len(es) > 0:
        energy, x = es[0]["energy"], es[0]["x"]
        return [{
          "w": w,
          "energy": self.get_normalized_energy(energy, w),
          "x": x,
          "unlikely": 0,
          "is_exact": True
        }]
      feasibility = success / self.qp_config["PENALTY_STEPS"]
      energy, x = self.get_min_energy(data)
      soln = {
        "w": w,
        "energy": self.get_normalized_energy(energy, w),
        "x": x,
        "unlikely": 1 - feasibility,
        "is_exact": False
      }
      if success > 0:
        solns.append(soln)
        if min_attr == M_PENALTY:
          break
        if min_attr == M_UNLIKELY and feasibility == 1:
          break
      w = round(w * sf, ROUND_FACTOR)

    return solns

  def binary_search(self, problem, w_u, solver, a=None, b=None):
    print("binary search...")
    print(f"w_u: {w_u}, a: {a}, b: {b}")
    n = problem.get_constraint_count()
    steps = self.qp_config["PENALTY_STEPS"]
    solns = []
    if a == None: a = 1
    if b == None: b = w_u
    while a < b:
      w = round(math.sqrt(a * b))
      w_list = [w] * n
      success, data, es = self.solve_with_penalty(solver, problem, steps, w_list)
      if len(es) > 0:
        energy, x = es[0]["energy"], es[0]["x"]
        return [{
          "w": w,
          "energy": self.get_normalized_energy(energy, w),
          "x": x,
          "unlikely": 0,
          "is_exact": True
        }]
      feasibility = success / self.qp_config["PENALTY_STEPS"]
      energy, x = self.get_min_energy(data)
      soln = {
        "w": w,
        "energy": self.get_normalized_energy(energy, w),
        "x": x,
        "unlikely": 1 - feasibility,
        "is_exact": False
      }
      if success > 0:
        solns.append(soln)
        if b == w:
          break
        b = w
      else:
        if a == w:
          break
        a = w
    return solns

  def get_normalized_energy(self, energy, w):
    w_energy = energy / w if energy is not None else energy
    return w_energy

  def sequential_with_range_search(self, problem, w_u, solver):
    print("range search... (a) scaled search (b) scaled search within a range")

    min_attr = self.qp_config["SEARCH_CHOOSE_ATTR"]
    range_iters = self.qp_config["RANGE_SEARCH_ITERS"]

    sequential_solns = self.scaled_sequential_search(problem, w_u, solver)
    if len(sequential_solns) == 0:
      return sequential_solns

    # if min_attr = M_PENALTY, range search between the last two solns only
    if min_attr == M_PENALTY:
      if len(sequential_solns) == 1:
        return sequential_solns
      a,b = sequential_solns[-2]["w"], sequential_solns[-1]["w"]
    else:
      # if min_attr = M_UNLIKELY and last soln has feasibility of 1
      # (i.e. unlikely = 0), range search is not required
      if min_attr == M_UNLIKELY and sequential_solns[-1]["unlikely"] == 0:
        return sequential_solns
      selected_solns = [soln for soln in sequential_solns
        if soln["unlikely"] < self.qp_config["RANGE_UNLIKELY_TOLERANCE"]]
      if len(selected_solns) <= 1:
        print(f"unable to select range of solns for the given tolerance: {self.qp_config['RANGE_UNLIKELY_TOLERANCE']}")
        return sequential_solns
      a = min(selected_solns, key=lambda s: s["w"])["w"]
      b = max(selected_solns, key=lambda s: s["w"])["w"]

    range_solns = self.scaled_sequential_search(
      problem, w_u, solver, search_iters=range_iters, a=a, b=b)
    solns = [*sequential_solns, *range_solns]
    return solns

  def search_for_penalty(self, problem, w_u, solver):

    search_method = self.qp_config["SEARCH_ALGO"]
    min_attr = self.qp_config["SEARCH_CHOOSE_ATTR"]

    if search_method == S_SCALED:
      solns = self.scaled_sequential_search(problem, w_u, solver)
    elif search_method == S_SEQ_RANGE:
      solns = self.sequential_with_range_search(problem, w_u, solver)
    else:
      solns = self.binary_search(problem, w_u, solver)

    if len(solns) == 0:
      print(f"unable to find a feasible solution using {search_method} search")
      print("exiting...")
      raise qe.QuboError(f"{search_method} search solution count cannot be zero")

    if min_attr == M_ENERGY:
      min_soln = min(solns, key=lambda s: (s["energy"], s["unlikely"], s["w"]))
    elif min_attr == M_UNLIKELY:
      min_soln = min(solns, key=lambda s: (s["unlikely"], s["energy"], s["w"]))
    else:
      min_soln = min(solns, key=lambda s: s["w"])

    w_init = min_soln["w"]
    exact_solns = [min_soln] if min_soln["is_exact"] else []
    return w_init, exact_solns

  def constraint_sensitivity_analysis(self, problem, search_res, solver):

    s_range = self.qp_config["S_RANGE"]
    s_max_iters = self.qp_config["S_ITERS"]
    n = problem.get_constraint_count()
    steps = self.qp_config["PENALTY_STEPS"]

    w_init, exact_solns = search_res

    if len(exact_solns) > 0:
      return [w_init] * n, exact_solns

    if w_init == None:
      print(f"could not compute w_init: {w_init}")
      raise qe.QuboError("w_init could not be computed")

    if n == 1:
      print(f"number of constraints is just {n}")
      print(f"skipping constraing sensitivity analysis")
      return [w_init] * n, []

    w = [w_init] * n
    count, data_init, es_init = self.solve_with_penalty(solver, problem, steps, w)
    if len(es_init) > 0:
      return w, es_init

    if count == 0:
      print("e_init could not be found, so exiting...")
      raise qe.QuboError("e_init could not be computed")

    e_init, _ = self.get_min_energy(data_init)

    chosen_s, delta_e = None, []
    random_s = [round(random.uniform(*s_range), 2) for _ in range(s_max_iters)]
    random_s.extend([2, 1])

    es = []
    for s in random_s:
      energy_list = []
      for i in range(n):
        print(f"## verifying constraint {i}")
        w = [w_init] *  n
        w[i] = round(w_init * s, ROUND_FACTOR)
        success_count, data, es = self.solve_with_penalty(solver, problem, steps, w)
        if len(es) > 0:
          break
        if success_count > 0:
          print(f"constraint {i} successful")
          min_soln = min(data, key=lambda soln: soln["energy"])
          energy_list.append(min_soln["energy"])
      if len(es) > 0:
        break
      if len(energy_list) == n:
        print(f"chosen s: {s}")
        chosen_s = s
        delta_e = [energy - e_init for energy in energy_list]
        break

    if len(es) > 0:
      return w, es

    if chosen_s is None:
      print("unable to choose s during constraint sensitivity analysis")
      print("so choosing s = 1")
      return [w_init] *n, []

    w = []
    delta_e_sum = np.sum(np.abs(delta_e))
    if delta_e_sum == 0:
      return [w_init] * n, []
    for i in range(n):
      r_i = np.sign(-delta_e[i]) * np.log(1 + abs(delta_e[i])/ delta_e_sum)
      w_i = round((w_init * (1 + r_i)), ROUND_FACTOR)
      w.append(float(w_i))
    return w, []

  def verify_constraint_weighted_penalty(self, problem, constraint_res, solver):
    w, exact_solns = constraint_res
    steps = self.qp_config["VERIFY_STEPS"]
    if len(exact_solns) > 0:
      return True, len(exact_solns), exact_solns
    count, data, exact_solns = self.solve_with_penalty(solver, problem, steps, w)
    return count > 0, count, exact_solns

  def run_penalty_algo(self, problem, solver, verify_solver):
    print("---- finding exact penalty -----")
    w_u = self.find_exact_penalty(problem)
    print(f"w_u: {w_u}")
    print("---- search for penalty ----")
    search_res = self.search_for_penalty(problem, w_u, solver)
    w_init, _ = search_res
    print(f"w_init: {w_init}")
    print("---- constraint sensitivity analysis ----")
    constraint_res= self.constraint_sensitivity_analysis(problem, search_res, solver)
    w, _ = constraint_res
    print(f"penalty weights after constraint sensitivity analysis: {w}")
    print("---- verifying with constraint weighted penalty ----")
    verify_res = self.verify_constraint_weighted_penalty(problem, constraint_res, verify_solver)
    success, count, solns = verify_res
    print(f"verification success count for runs: {count}")
    return success, w

  def reset_and_update_config(self, config):
    self.qp_config = cl.override_config(CM, config, CONFIGURATIONS)
