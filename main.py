
from env import WarehouseEnv
from solvers.aco_solver import GaSolver
from solvers.ga_solver import PsoSolver
from solvers.pso_solver import AcoSolver

def main():

    grid = []

    max_iterations = 100
    solvers = [
        GaSolver(env, max_iterations),
        PsoSolver(env, max_iterations),
        AcoSolver(env, max_iterations)
    ]