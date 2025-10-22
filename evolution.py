import numpy as np

def evoMax(population, function, sigma=1,  mutationRate=0.1):
    popSize = len(population)
    paramLen = function.getParameterLen()
    lower, upper = function.getLowerBound(), function.getUpperBound()
    population = np.array(population)

    fitnessValues = np.array([function(*x) for x in population], dtype=float)

    min_val = np.min(fitnessValues)
    if min_val <= 0:
        fitnessValues = fitnessValues - min_val + 1e-8

    invFitness = 1.0 / fitnessValues
    probabilities = invFitness / np.sum(invFitness)

    parents_idx = np.random.choice(popSize, size=popSize, p=probabilities)
    parents = population[parents_idx]
    mutation_mask = np.random.rand(popSize) < mutationRate
    random_children = np.random.uniform(lower, upper, size=(popSize, paramLen))
    normal_children = parents + np.random.normal(0, sigma, size=(popSize, paramLen))
    children = np.where(mutation_mask[:, None], random_children, normal_children)
    children = np.clip(children, lower, upper)
    combined = np.vstack((population, children))

    fitness = np.array([function(*x) for x in combined])
    idx = np.argsort(fitness)
    return combined[idx[:popSize]]

def differentialEvolution(population, function, F=0.7, CR=0.8):
    population = np.array(population)
    popSize, paramLen = population.shape

    idxs = np.arange(popSize)
    r1 = np.random.randint(0, popSize, popSize)
    r2 = np.random.randint(0, popSize, popSize)
    r3 = np.random.randint(0, popSize, popSize)

    mask = (r1 == idxs) | (r2 == idxs) | (r3 == idxs) | (r1 == r2) | (r1 == r3) | (r2 == r3)
    while np.any(mask):
        r1[mask] = np.random.randint(0, popSize, np.sum(mask))
        r2[mask] = np.random.randint(0, popSize, np.sum(mask))
        r3[mask] = np.random.randint(0, popSize, np.sum(mask))
        mask = (r1 == idxs) | (r2 == idxs) | (r3 == idxs) | (r1 == r2) | (r1 == r3) | (r2 == r3)

    a = population[r1]
    b = population[r2]
    c = population[r3]

    mutants = a + F * (b - c)
    lower, upper = function.getLowerBound(), function.getUpperBound()
    mutants = np.clip(mutants, lower, upper)
    jRand = np.random.randint(0, paramLen, size=popSize)
    crossoverMask = np.random.rand(popSize, paramLen) < CR
    for i in range(popSize):
        crossoverMask[i, jRand[i]] = True
    trials = np.where(crossoverMask, mutants, population)
    trials = np.clip(trials, lower, upper)
    fPop = np.array([function(*x) for x in population])
    fTrial = np.array([function(*x) for x in trials])
    betterMask = fTrial < fPop
    newPopulation = np.where(betterMask[:, None], trials, population)
    fitness = np.array([function(*x) for x in newPopulation])
    idx = np.argsort(fitness)
    
    return newPopulation[idx]