import numpy as np
from functions import TestFunction, Rosenbrock, Easom, Sphere

def initPopulation(function : TestFunction, popSize):
        population = np.random.uniform(
            function.getLowerBound(),
            function.getUpperBound(),
            (popSize, function.getParameterLen())
        )
        return sorted(population, key=lambda x: function(*x))
        
def symbiotic(population, function):
    rng = np.random.default_rng()

    population = np.array(population)
    popSize, paramLen = population.shape
    upper, lower = function.getUpperBound(), function.getLowerBound()

    fVal = np.array([function(x) for x in population])
    Xbest = population[np.argmin(fVal)]

    Xi = np.array(population)
    idx = np.arange(popSize)

    def getRandomCombination(idx):
        randomShuffledIdx = idx.copy()
        while True:
            rng.shuffle(randomShuffledIdx)
            if not np.any(randomShuffledIdx == idx):
                break
        return randomShuffledIdx

    #Mutualism
    BF1 = rng.integers(1, 3, size=(popSize, 1))
    BF2 = rng.integers(1, 3, size=(popSize, 1))
    j = getRandomCombination(idx)
    Xj = Xi[j]

    mutual = (Xi + Xj) / 2
    Xi_new = Xi + rng.random((popSize, 1)) * (Xbest[None, :] - mutual * BF1)
    Xj_new = Xj + rng.random((popSize, 1)) * (Xbest[None, :] - mutual * BF2)

    Xi_new = np.clip(Xi_new, lower, upper)
    Xj_new = np.clip(Xj_new, lower, upper)

    Xi_mask = np.array([function(Xi[i]) > function(Xi_new[i]) for i in range(popSize)])
    Xj_mask = np.array([function(Xj[i]) > function(Xj_new[i]) for i in range(popSize)])

    mutualism_i = np.where(Xi_mask[:, None], Xi_new, Xi)
    mutualism_j = np.where(Xj_mask[:, None], Xj_new, Xj)

    mutualism = np.concatenate((mutualism_i, mutualism_j), axis=0)

    #Commensalism
    j = getRandomCombination(idx)
    Xj = Xi[j]

    Xi_new = Xi + (2 * rng.random((popSize, 1)) - 1) * (Xbest[None, :] - Xj)
    Xi_new = np.clip(Xi_new, lower, upper)

    Xi_mask = np.array([function(Xi[i]) > function(Xi_new[i]) for i in range(popSize)])
    comensalism = np.where(Xi_mask[:, None], Xi_new, Xi)

    #Parasitism
    j = getRandomCombination(idx)
    Xj = Xi[j]

    parasite_vector_mask = rng.integers(0, 2, size=(popSize, paramLen))
    parasite_vector = rng.uniform(lower, upper, size=(popSize, paramLen))

    parasites = np.where(parasite_vector_mask == 1, parasite_vector, Xj)
    Xj_mask = np.array([function(parasites[i]) < function(Xi[i]) for i in range(popSize)])
    parasitism = np.where(Xj_mask[:, None], parasites, Xi)

    new_population = np.concatenate((mutualism, comensalism, parasitism), axis=0)
    f_new = np.array([function(x) for x in new_population])
    idx_new = np.argsort(f_new)[:popSize]

    return new_population[idx_new]
    
popSize = 30
iterations = 10
population = initPopulation(Easom(), popSize)
for i in range(iterations):
    population = symbiotic(population, Easom())
print(population[0])
