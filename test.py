from symbiots import *
from evolution import evoMax, differentialEvolution
import numpy as np
import matplotlib.pyplot as plt
from functions import *
import prettytable
import time
from joblib import Parallel, delayed

def run_stat(iter, algorithm, popSize, function, *args):
    mean_values = []
    best_values = []
    popSize = popSize
    function = function
    population = initPopulation(function, popSize)
    for i in range(iter):
        population = algorithm(population, function, *args)
        fitness_vals = np.array([function(*x) for x in population])
        best_values.append(np.min(fitness_vals))
        mean_values.append(np.mean(fitness_vals))

    return best_values, mean_values

def run_exp_iter(iter, algorithm, popSize, function, *args):

    popSize = popSize
    function = function
    population = initPopulation(function, popSize)
    start = time.time()
    for i in range(iter):
        population = algorithm(population, function, *args)
    elapsed = time.time() - start
    best = population[0]
    return best, function(best), elapsed

def run_exp_mean(epsilon, algorithm, popSize, function, *args):
    popSize = popSize 
    function = function
    population = initPopulation(function, popSize)
    start = time.time()
    mean = float("inf")
    for i in range(200):
        population = algorithm(population, function, *args)
        otherMean = np.mean([function(*i) for i in population])
        if np.abs(mean - otherMean) < epsilon:
            elapsed = time.time() - start
            best = population[0]
            return best, function(best), elapsed
        mean = otherMean

    elapsed = time.time() - start
    best = population[0]
    return best, function(best), elapsed

def run_exp_dist(epsilon, algorithm, popSize, function, *args):
    popSize = popSize 
    function = function
    population = initPopulation(function, popSize)
    start = time.time()
    epsilonForRun = float("inf")
    while epsilonForRun > epsilon:
        population = algorithm(population, function, *args)
        epsilonForRun = np.linalg.norm(population[0] - population[-1])

    elapsed = time.time() - start
    best = population[0]
    return best, function(best), elapsed

def run_single_experiment(alg_name, alg_func, crit_name, crit_func, crit_param, function_class, popSize=20):
    function = function_class()
    try:
        best, best_f, elapsed = crit_func(crit_param, alg_func, popSize, function)
        return {
            "Method": alg_name,
            "Criterion": crit_name,
            "Function": function_class.__name__,
            "BestCoords": np.round(best, 6).tolist(),
            "BestF": float(np.round(best_f, 6)),
            "Time": float(np.round(elapsed, 6))
        }
    except Exception as e:
        return {
            "Method": alg_name,
            "Criterion": crit_name,
            "Function": function_class.__name__,
            "BestCoords": [],
            "BestF": float("nan"),
            "Time": 0.0,
            "Error": str(e)
        }


if __name__ == "__main__":
    iteration = 20
    bestSym, meanSym = run_stat(iteration, symbiotic, 30, Rosenbrock())
    bestEM, meanEM = run_stat(iteration, evoMax, 30, Rosenbrock())
    bestDif, meanDif = run_stat(iteration, differentialEvolution, 30, Rosenbrock())

    def normalize(values):
        arr = np.array(values)
        min_v, max_v = arr.min(), arr.max()
        if max_v == min_v:
            return np.zeros_like(arr)
        return (arr - min_v) / (max_v - min_v)

    bestSym, meanSym = normalize(bestSym), normalize(meanSym)
    bestEM, meanEM = normalize(bestEM), normalize(meanEM)
    bestDif, meanDif = normalize(bestDif), normalize(meanDif)

    iterations = np.arange(1, iteration + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(iterations, bestSym, label='Symbiotic', linewidth=2)
    plt.plot(iterations, bestEM, label='EvoMax', linewidth=2)
    plt.plot(iterations, bestDif, label='Differential Evolution', linewidth=2)

    plt.title("Best Value per Iteration (Rosenbrock)", fontsize=14)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Normalized Best", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()


    plt.figure(figsize=(10, 5))
    plt.plot(iterations, meanSym, label='Symbiotic', linewidth=2)
    plt.plot(iterations, meanEM, label='EvoMax', linewidth=2)
    plt.plot(iterations, meanDif, label='Differential Evolution', linewidth=2)

    plt.title("Mean Value per Iteration (Rosenbrock)", fontsize=14)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Normalized Mean", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()





    '''
    algorithms = {
        "EvoMax": evoMax,
        "DifferentialEvolution": differentialEvolution,
        "Symbiotic": symbiotic
    }

    criteria = {
        "Iteration": (run_exp_iter, 20),
        "Mean": (run_exp_mean, 1e-4),
        "Distance": (run_exp_dist, 1e-3)
    }

    functions = [Sphere, Rosenbrock, Easom]
    popSize = 20

    tasks = [
        (alg_name, alg_func, crit_name, crit_func, crit_param, f_cls)
        for alg_name, alg_func in algorithms.items()
        for crit_name, (crit_func, crit_param) in criteria.items()
        for f_cls in functions
    ]

    results = Parallel(n_jobs=-1, backend="loky")(
        delayed(run_single_experiment)(*t) for t in tasks
    )

    # --- Таблиця результатів ---
    table = prettytable.PrettyTable()
    table.field_names = ["Method", "Criterion", "Function", "Best Coordinates", "Best F", "Time (s)"]

    for r in results:
        if "Error" in r:
            print(f"[ERROR] {r['Method']} / {r['Criterion']} / {r['Function']}: {r['Error']}")
        else:
            table.add_row([r["Method"], r["Criterion"], r["Function"], r["BestCoords"], r["BestF"], r["Time"]])

    print(table)'''


'''def run_symbiotic_test(name, bf1, bf2, function_class, iterations=3, popSize=30):
    function = function_class()
    best, best_f, elapsed = run_exp_iter(iterations, symbiotic, popSize, function, bf1, bf2)
    return {
        "Scenario": name,
        "Function": function_class.__name__,
        "BestCoords": np.round(best, 6).tolist(),
        "BestF": float(np.round(best_f, 6)),
        "Time": float(np.round(elapsed, 4))
    }


functions = [Sphere, Rosenbrock, Easom]
bf_tests = [
    ("BF1=1,  BF2=1", [1, 2], [1, 2]),
    ("BF1=2,  BF2=1", [2, 3], [1, 2]),
    ("BF1=2, BF2=2", [2, 3], [2, 3]),
    ("BF1=Random, BF2=Random", [1, 3], [1, 3])
]

results = []
for test_name, bf1, bf2 in bf_tests:
    for f_cls in functions:
        try:
            res = run_symbiotic_test(test_name, bf1, bf2, f_cls)
            results.append(res)
        except Exception as e:
            print(f"Error in {test_name} / {f_cls.__name__}: {e}")


table = prettytable.PrettyTable()
table.field_names = ["Scenario", "Function", "Best Coordinates", "Best F", "Time (s)"]

for r in results:
    table.add_row([r["Scenario"], r["Function"], r["BestCoords"], r["BestF"], r["Time"]])

print(table)'''

    
