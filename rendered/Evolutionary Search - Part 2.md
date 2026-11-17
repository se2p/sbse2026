# Evolutionary Algorithms (Part 2)

In this chapter we take a closer look at some of the search operators and algorithmic choices that we took for granted so far. In particular, we reconsider selection, crossover, mutation, and the topology of the population itself.

Each experiment sets its own evaluation budget. The crossover, island and clustering comparisons use 30 seeded runs per configuration. The main hurdle comparison uses 10 runs with a longer budget, and the two problem-size sweeps use 30 runs per size and algorithm with a shorter budget.


```python
from sbse_support import Evaluations, seed_everything
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import random
import math
from statistics import mean
seed_everything()
```

We will start by considering the one max problem again, where a solution is a vector of length _n_, consisting of binary numbers.


```python
n = 20
```

Our representation is a simple list of bits.


```python
def get_random_solution():
    individual = [random.choice([0,1]) for _ in range(n)]
    return individual
```

The fitness function as well as variation operators are still the same:


```python
def get_fitness(solution):
    return sum(solution)
```

We start with the operators that we have used previously.


```python
def mutate(individual):
    P_mutate = 1/len(individual)
    copy = individual[:]
    for position in range(len(individual)):
        if random.random() < P_mutate:
            copy[position] = 1 - copy[position]
    return copy
```


```python
def singlepoint_crossover(parent1, parent2):
    pos = random.randint(1, len(parent1) - 1)
    offspring1 = parent1[:pos] + parent2[pos:]
    offspring2 = parent2[:pos] + parent1[pos:]
    return offspring1, offspring2
```

The first selection operator we considered was tournament selection. Note that we use a tournament size of 3 here, rather than 5 as in the previous chapter; we will look at the effect of the tournament size below:

As in Part 1, populations contain `(individual, score)` pairs. Selection compares the stored scores and returns a pair; crossover and mutation receive the individual itself. Selecting or keeping an already evaluated individual uses no additional fitness evaluations.


```python
tournament_size = 3

def tournament_selection(population, replacement=False):
    if replacement:
        candidates = random.choices(population, k=tournament_size)
    else:
        candidates = random.sample(population, min(tournament_size, len(population)))
    return max(candidates, key=lambda entry: entry[1])
```

A general problem in evolutionary search is finding the right balance between exploration and exploitation. Using the wrong operators may lead to premature convergence, or the search may never converge at all at an optimum. As a first step towards understanding what is happening inside the population of a genetic algorithm, we will consider the _average fitness_ of the population as well as the _diversity_ within the population in addition to the best fitness value we already tracked in the past. For this, we first define the difference between two individuals as the hamming distance between the vector representations:


```python
def hamming_distance(individual1, individual2):
    return sum(c1 != c2 for c1, c2 in zip(individual1, individual2))
```

We can now calculate an overall population diversity as the average Hamming distance over all pairs of distinct individuals in the population. Using the average rather than the sum makes populations of different sizes comparable.


```python
def pairwise_distance(population):
    distances, pairs = 0, 0
    for i in range(len(population) - 1):
        for j in range(i + 1, len(population)):
            distances += hamming_distance(population[i], population[j])
            pairs += 1
    return distances / pairs if pairs else 0.0
```

We use the same evaluation bookkeeping as Part 1. Each algorithm creates `evaluate = Evaluations(get_fitness, max_steps)`, calls it once for every new candidate, and returns `(best, history)` using `evaluate.result()`. Initialisation counts; each history starts at evaluation 1 and records the best fitness evaluated so far. Every evaluation counts, even if a new candidate has a genotype seen before. `get_fitness` remains a plain function, and no global fitness history needs initialising or resetting.

Population diagnostics are separate. Passing an empty list as `trace` records `(evaluations_used, diversity, mean_population_fitness)` after initialisation and population updates, including the final partial update. Their scores come from the stored pairs, so recording them uses no additional evaluations.


```python
population_size = 20
P_xover = 0.7
max_steps = 1000
selection = tournament_selection
crossover = singlepoint_crossover
```

In the lecture we discussed that there are many different variations of all the search operators involved in a genetic algorithm. We will now look at a couple of relevant search operators.

## Survivor Selection

Most evolutionary algorithms use a fixed population size, so we need a way of going from (parents + offspring) to the next generation. 
- In age-based selection one usually produces as many offspring as there are parents, and then replaces the parents with the offspring. 
- In fitness-based selection, we rank the parents and the offspring, and take the best of all.

We saw both versions last time in the context of evolution strategies, but can also create versions of a genetic algorithm. In a generational genetic algorithm the offspring replaces the parents, while in a steady state genetic algorithm we apply fitness-based survivor selection.

Elitism is a special case, where the best individuals of the population always survive, while other means are used for the rest of the population. We implement a simple version of elitism by simply ranking the population by fitness and taking the top `elite_size` elements:

The optional `count` lets us use the same rule for populations of different sizes; by default it keeps `elite_size` individuals.


```python
elite_size = int(population_size * 0.05)

def elitism(population, count=None):
    population.sort(key=lambda entry: entry[1], reverse=True)
    return population[:elite_size if count is None else count]
```

Let's revisit the standard genetic algorithm with a generational selection model, integrated with elitism:


```python
def record_population(population, evaluations_used, trace):
    individuals = [individual for individual, score in population]
    trace.append((evaluations_used, pairwise_distance(individuals),
                  mean(score for individual, score in population)))
```

### Building the next generation

Keep the elites, then select, recombine and mutate parents until the new population is full or the evaluation budget runs out.


```python
def evolve_population(population, evaluate, survivors):
    """One generation using stored scores and the caller's evaluation budget."""
    if not 0 <= survivors < len(population):
        raise ValueError("Elites must leave room for at least one offspring")
    next_population = elitism(population, survivors)
    while len(next_population) < len(population) and evaluate.remaining:
        parents = selection(population)[0], selection(population)[0]
        children = crossover(*parents) if random.random() < P_xover else parents
        for child in children:
            if len(next_population) == len(population) or not evaluate.remaining:
                break
            child = mutate(child)
            next_population.append((child, evaluate(child)))
    return next_population
```

### The generational GA

Initialise a scored population and repeat the generation step. If a trace is requested, record diversity and mean fitness at each population update.


```python
def ga(trace=None):
    evaluate = Evaluations(get_fitness, max_steps)
    population = []
    for _ in range(min(population_size, evaluate.remaining)):
        individual = get_random_solution()
        population.append((individual, evaluate(individual)))
    if trace is not None:
        record_population(population, len(evaluate.history), trace)
    while evaluate.remaining:
        population = evolve_population(population, evaluate, elite_size)
        if trace is not None:
            record_population(population, len(evaluate.history), trace)
    return evaluate.result()
```


```python
def plot_population_run(algorithm, axes, label):
    trace = []
    best, history = algorithm(trace=trace)
    evaluations, diversity, mean_fitness = zip(*trace)
    axes[0].plot(evaluations, diversity, label=label)
    axes[1].plot(evaluations, mean_fitness, label=label)
    axes[2].plot(range(1, len(history) + 1), history, label=label)
    for ax, title, ylabel in zip(axes,
            ["Population diversity", "Mean population fitness", "Best fitness so far"],
            ["Mean pairwise Hamming distance", "Mean fitness", "Best fitness"]):
        ax.set(title=title, xlabel="Fitness evaluations", ylabel=ylabel)
        ax.legend(fontsize="small")
    return best, history
```

### Steady-state GA

The steady-state GA selects two parents, creates offspring and applies fitness-based replacement as soon as each offspring is evaluated.


```python
def steadystatega(trace=None):
    evaluate = Evaluations(get_fitness, max_steps)
    population = []
    for _ in range(min(population_size, evaluate.remaining)):
        individual = get_random_solution()
        population.append((individual, evaluate(individual)))
    if trace is not None:
        record_population(population, len(evaluate.history), trace)
    offspring = 0
    while evaluate.remaining:
        parents = selection(population)[0], selection(population)[0]
        children = crossover(*parents) if random.random() < P_xover else parents
        for child in children:
            if not evaluate.remaining:
                break
            child = mutate(child)
            score = evaluate(child)
            worst = min(range(len(population)), key=lambda i: population[i][1])
            if score >= population[worst][1]:
                population[worst] = (child, score)
            offspring += 1
            if trace is not None and (offspring % population_size == 0 or not evaluate.remaining):
                record_population(population, len(evaluate.history), trace)
    return evaluate.result()
```

Note that there are further possibilities for variation here: instead of replacing the worst member of the population (if the offspring is at least as good), the offspring could replace their parents, a random member, or the oldest member. We record steady-state population diagnostics after every `population_size` offspring and at the budget, labelling each point with its actual evaluation count. Generational diagnostics are recorded after each generation, which costs fewer new evaluations when more elites survive.

To consider the effects on diversity, let's compare diversity and fitness throughout one run each. We'll increase `n` to make the problem slightly more challenging.


```python
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
n = 100
max_steps = 1000
population_size = 20
for elite_size, label in [(0, "No elitism"), (1, "E1"), (10, "E10")]:
    plot_population_run(ga, axes, label)
plot_population_run(steadystatega, axes, "SS-GA")
plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_36_0.png)
    


These are single runs, so their detailed ordering may change. Replacing the worst population member whenever an offspring is at least as good applies strong survivor selection. A large elite size also changes the cost of a generation: with 10 elites in a population of 20, only 10 new offspring are evaluated. All three panels now use fitness evaluations on the x-axis, so these different generation costs are included in the comparison.

The right panel shows the _incumbent_, the best candidate evaluated so far, returned as `best` alongside its history. The middle panel describes the _current population_. Without elitism, the best candidate can be lost from the population while the incumbent history retains its score. Population statistics are sampled at update boundaries; the incumbent history has a point for every evaluation.

## Parent Selection

A major difference between the evolution strategies we considered initially and the canonical genetic algorithm we looked at afterwards is the parent selection strategy. In classical evolution strategies parents are chosen uniformly at random, and the deterministic survivor selection is what drives the selective pressure. In genetic algorithms, instead, the parent selection applies selective pressure. 

We started off with tournament selection because it is the quickest to implement. A traditionally more common variant is fitness proportionate selection, where the probability of an individual to be selected is proportional to its fitness value. The selection first calculates the total fitness sum, then samples a number in the range between 0 and the total fitness sum, and walks through the population, adding up fitness values until the running sum exceeds the sampled number. The order of the population does not matter: each individual occupies a slice of the range proportional to its fitness, wherever that slice is. This selection operator is also known as _roulette wheel selection_. Note that it requires non-negative fitness values; if all individuals have fitness 0, our implementation falls back to a uniform choice. The implementation uses the scores stored in the population pairs, so parent selection does not re-evaluate individuals.


```python
def roulette_selection(population):
    fitness_sum = sum(score for individual, score in population)
    if fitness_sum == 0:  # no fitness information: choose uniformly
        return random.choice(population)
    pick = random.uniform(0, fitness_sum)
    current = 0
    for entry in population:
        current += entry[1]
        if current > pick:
            return entry
    return population[-1]  # guards against floating-point round-off
```

To evaluate this, let's create a simple example population for `n=5` with individuals with fitness 5, 4, 3, 2, 1, and 0: We evaluate these toy individuals once when constructing their scored population; the repeated selection draws below only read those scores.


```python
example_population = [ [1,1,1,1,1], [0,1,1,1,1], [0,0,1,1,1], [0,0,0,1,1], [0,0,0,0,1], [0,0,0,0,0]  ]
example_population = [(individual, get_fitness(individual)) for individual in example_population]
```

Applying this selection operator will more likely select the best individual(s) (but may select worse individuals as well). We can do a simple experiment by sampling repeatedly from our `example_population` and looking at the resulting histogram:


```python
counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = roulette_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_44_0.png)
    


A problem with fitness proportionate selection is that individuals that have a much better fitness value will dominate the selection. For example, let's skew our example population:


```python
example_population = [ [1,1,1,1,1], [0,1,0,0,0], [1,0,0,0,0], [0,0,1,0,0], [0,0,0,1,0],[0,0,0,0,0] ]
example_population = [(individual, get_fitness(individual)) for individual in example_population]
```

In this population, the first individual has fitness value 5, while the other individuals have fitness 1 and 0. The sum of fitness values is 9, and so the first individual has a probability of 56% of being selected:


```python
counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = roulette_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_48_0.png)
    


Tournament selection, which we implemented earlier, suffers less from this problem. In tournament selection, we can adjust the _selective pressure_ by adjusting the tournament size. With our example population of size 6, a tournament size of 2 without replacement would imply a 33% chance of the best of the six individuals being selected:


```python
tournament_size = 2

counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = tournament_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_50_0.png)
    


Let's also compare this to the population with a more equal spread:


```python
example_population = [ [1,1,1,1,1], [0,1,1,1,1], [0,0,1,1,1], [0,0,0,1,1], [0,0,0,0,1], [0,0,0,0,0]  ]
example_population = [(individual, get_fitness(individual)) for individual in example_population]

counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = tournament_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_52_0.png)
    


To see the effects of the tournament size on the selection, let's repeat this with a larger tournament size, which means higher selective pressure:


```python
tournament_size = 4
 
counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = tournament_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_54_0.png)
    


Even with small tournament size the worst individual was not chosen in any of these cases. The reason is that we are using tournament selection _without_ replacement. If we pick any two individuals out of `example_population`, the individual with fitness 0 will _always_ be worse. If we use replacement, then there is a chance that the worst individual gets selected:


```python
tournament_size = 2

counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = tournament_selection(example_population, replacement=True)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_56_0.png)
    


We can also observe the effects of the selective pressure throughout evolution.


```python
n = 100

elite_size = 1
selection = tournament_selection
tournament_sizes = [1, 2, 5, 10]
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
for tournament_size in tournament_sizes:
    plot_population_run(ga, axes, f"Tournament size {tournament_size}")

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_58_0.png)
    


In this run, too little selective pressure (tournament size 1, i.e. random parent selection) leaves the population diverse but makes very slow progress, while the larger tournaments lose diversity quickly and improve fastest. Very large tournaments might be too eager on harder problems, but premature convergence is not much of a problem on one max. These are single runs; the effect of size 1 is large enough to be visible, but finer differences (e.g., between sizes 5 and 10) would need repeated runs.

Should we use fitness proportionate selection or tournament selection?


```python
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
n = 100
selection = tournament_selection
tournament_size = 2
plot_population_run(ga, axes, f"Tournament size {tournament_size}")

selection = roulette_selection
plot_population_run(ga, axes, f"Roulette wheel selection")

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_61_0.png)
    


An alternative selection operator is _rank selection_, which is similar to fitness proportionate selection, except that the probability is calculated based on the _rank_ in the population sorted by fitness, rather than the actual fitness value.


```python
rank_bias = 2

def rank_selection(population):
    population.sort(key=lambda entry: entry[1], reverse=True)
    N = len(population)
    if N == 1:
        return population[0]
    ranked = []
    for i, entry in enumerate(population):
        weight = rank_bias - (2 * i * (rank_bias - 1)) / (N - 1)
        ranked.append((entry, weight))
    # Roulette selection on rank weights, retaining the original fitness scores.
    pick = random.uniform(0, sum(weight for entry, weight in ranked))
    current = 0
    for entry, weight in ranked:
        current += weight
        if current > pick:
            return entry
    return population[-1]
```

The rank bias, which is in the range `[1,2]` allows us to adjust the selective pressure.


```python
N = 100
for rank_bias in [1, 1.5, 2]:
    plt.plot([rank_bias - (2 * i * (rank_bias - 1)) / (N - 1) for i in range(100)], label = f"Rank bias {rank_bias}")
plt.legend()
```




    <matplotlib.legend.Legend at 0x10c3ea300>




    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_65_1.png)
    


With a bias of `2`, the worst individual has a 0% chance of being selected:


```python
rank_bias = 2

example_population = [ [1,1,1,1,1], [0,1,0,0,0], [1,0,0,0,0], [0,0,1,0,0], [0,0,0,1,0],[0,0,0,0,0] ]
example_population = [(individual, get_fitness(individual)) for individual in example_population]
counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = rank_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_67_0.png)
    


With a bias of `1`, all individuals have the same probability of being selected:


```python
rank_bias = 1

example_population = [ [1,1,1,1,1], [0,1,0,0,0], [1,0,0,0,0], [0,0,1,0,0], [0,0,0,1,0],[0,0,0,0,0] ]
example_population = [(individual, get_fitness(individual)) for individual in example_population]
counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = rank_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_69_0.png)
    


We will select a reasonable default for the selective pressure:


```python
rank_bias = 1.4

example_population = [ [1,1,1,1,1], [0,1,0,0,0], [1,0,0,0,0], [0,0,1,0,0], [0,0,0,1,0],[0,0,0,0,0] ]
example_population = [(individual, get_fitness(individual)) for individual in example_population]
counts = {x: 0 for x in range(len(example_population))}

for i in range(1000):
    selected = rank_selection(example_population)
    index = example_population.index(selected)
    counts[index] = counts[index] + 1
    
plt.bar(counts.keys(), counts.values())
plt.xticks(list(counts.keys()));
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_71_0.png)
    


We can again observe the effects of the rank bias on the evolution:


```python
selection = rank_selection
rank_biases = [1, 1.3, 1.7, 2.0]
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
for rank_bias in rank_biases:
    plot_population_run(ga, axes, f"Rank bias {rank_bias}")

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_73_0.png)
    


Some variants of genetic algorithms use selection where each individual has the same chance of being selected. Although this removes selection pressure, this is usually compensated with a strong fitness-based survivor selection mechanism.


```python
def uniform_selection(population):
    return random.choice(population)
```

We would not usually use uniform selection without some other survival selection, but to see what the effects on the search are, let's put all the options together in one experiment.


```python
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
n = 100
rank_bias = 1.4
selection = rank_selection
plot_population_run(ga, axes, f"Rank {rank_bias}")
selection = tournament_selection
tournament_size = 2
plot_population_run(ga, axes, f"Tournament size {tournament_size}")

selection = roulette_selection
plot_population_run(ga, axes, f"Roulette wheel selection")

selection = uniform_selection
plot_population_run(ga, axes, f"Uniform selection")

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_77_0.png)
    


Survivor selection and parent selection are not independent: As an example, let's consider the effects of selective pressure on the generational GA and the steady state GA. We'll run tournament selection with two different tournament sizes to represent reasonable and high selective pressure.


```python
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
n = 100
tournament_size = 6
selection = tournament_selection
plot_population_run(steadystatega, axes, f"SS-GA Tournament {tournament_size}")
selection = tournament_selection
plot_population_run(ga, axes, f"GA Tournament {tournament_size}")

tournament_size = 2
selection = tournament_selection
plot_population_run(steadystatega, axes, f"SS-GA Tournament {tournament_size}")
selection = tournament_selection
plot_population_run(ga, axes, f"GA Tournament {tournament_size}")

    

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_79_0.png)
    


All panels count fitness evaluations, including initialisation. The steady-state population is sampled after each `population_size` offspring (plus the final partial batch), while the generational population is sampled after each generation. This aligns the cost axis even when elitism changes how many offspring a generation needs.

Steady-state survivor selection continuously removes poor individuals, so it can drive rapid convergence even with weak parent selection. For the generational GA, parent selection supplies more of the pressure. These curves illustrate individual runs; repeated experiments are needed to decide whether finer differences persist. Fast convergence on One Max need not be beneficial on a deceptive or multimodal problem.

## Alternative Crossover Operators

Our crossover operator so far only considers a single point for crossing two individuals. While this is the most common variant in practice, there is one potential downside: Only locally neighbouring genetic material is preserved; if a parent has relevant genes at the beginning and the end of the chromosome, these will not be inherited to the offspring directly. One way to circumvent this is by defining more than one crossover point. For example, we can define a two-point crossover operator:


```python
def twopoint_crossover(parent1, parent2):
    pos1, pos2 = sorted(random.sample(range(1, len(parent1)), 2))   # two distinct inner cut points
    offspring1 = parent1[:pos1] + parent2[pos1:pos2] + parent1[pos2:]
    offspring2 = parent2[:pos1] + parent1[pos1:pos2] + parent2[pos2:]
    return offspring1, offspring2

```


```python
parent1 = [0,0,0,0,0,0,0,0,0,0]
parent2 = [1,1,1,1,1,1,1,1,1,1]
```

In the single point crossover, the offspring of `parent1` and `parent2` will _always_ be either a sequence of `0` followed by a sequence of `1`, or vice versa:


```python
singlepoint_crossover(parent1, parent2)
```




    ([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0])



In the two point crossover, there will be some variation:


```python
twopoint_crossover(parent1, parent2)
```




    ([0, 0, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0, 0, 0, 0, 1])



It is not common to increase the number of crossover points beyond two, but instead if more variation is required, it is simply possible to _uniformly_ select genes from either of the parents, resulting in _uniform crossover_:


```python
def uniform_crossover(parent1, parent2):
    offspring1 = []
    offspring2 = []
    for pos in range(len(parent1)):
        if random.choice([True, False]):
            offspring1.append(parent1[pos])
            offspring2.append(parent2[pos])
        else:
            offspring1.append(parent2[pos])
            offspring2.append(parent1[pos])
    return offspring1, offspring2
```

Applying this to `parent1` and `parent2` from above, we will see offspring consisting of more variation in `1`s and `0`s, but these will always be chosen from parents and not random:


```python
uniform_crossover(parent1, parent2)
```




    ([1, 1, 1, 1, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 1, 1, 1, 1])



The importance and influence of the crossover operator on the search is part of active research, and also depends on the problem we are trying to solve. To see whether there are any benefits to using crossover on our one max example, we can conduct a _headless chicken_ test: During crossover, we use a randomly generated individual as one of the parents. If the search still performs as well, then the crossover operator actually just serves as a kind of macro-mutation. If the search no longer performs as well, then it is the actual combination of parent genetic material that leads to an improvement.

- Terry Jones (1995): Crossover, Macromutation, and Population-based Search. Proceedings of the Sixth International Conference on Genetic Algorithms (ICGA).


```python
def chicken_crossover(parent1, parent2):
    offspring1 = []
    offspring2 = []
    parent2 = get_random_solution()
    for pos in range(len(parent1)):
        if random.choice([True, False]):
            offspring1.append(parent1[pos])
            offspring2.append(parent2[pos])
        else:
            offspring1.append(parent2[pos])
            offspring2.append(parent1[pos])
    return offspring1, offspring2
```

We will run the usual combination of experiments and analyses:


```python
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
n = 100
crossover = singlepoint_crossover
plot_population_run(ga, axes, f"Singlepoint")

crossover = uniform_crossover
plot_population_run(ga, axes, f"Uniform")

crossover = twopoint_crossover
plot_population_run(ga, axes, f"Twopoint")

crossover = chicken_crossover
plot_population_run(ga, axes, f"Chicken")

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_96_0.png)
    


A single run per operator cannot tell us much. We reuse `run_all` from Part 1: repetition _i_ starts each configuration with seed _i_, and the helper retains every best-so-far history. We derive final scores from the last entries for the Mann–Whitney U tests (with Holm correction) and A12 effect sizes. Each crossover operator is run 30 times with the same 1,000-evaluation budget.

We also reuse the convergence and ECDF helpers from Random and Local Search Part 2. Median curves show progress per fitness evaluation, with the 25th–75th percentile band describing variation between runs, not a confidence interval. ECDFs show how quickly and reliably a specified target is reached. Unsuccessful runs remain in the denominator; initialisation is evaluation 1.


```python
from sbse_support import compare, print_comparison
from statistics import median

RUNS = 30

def run_all(searches, repetitions, first_seed=0):
    """Run each search repeatedly; repetition i uses seed first_seed + i."""
    histories = {name: [] for name in searches}
    for i in range(repetitions):
        for name, search in searches.items():
            random.seed(first_seed + i)
            best, history = search()
            histories[name].append(history)
    return histories

def final_fitness(histories):
    return {name: [history[-1] for history in runs] for name, runs in histories.items()}
```


```python
def plot_convergence(runs, label):
    """Median history across runs, with an interquartile band around it."""
    length = min(len(h) for h in runs)
    aligned = np.array([h[:length] for h in runs])

    median = np.median(aligned, axis=0)
    lower = np.percentile(aligned, 25, axis=0)
    upper = np.percentile(aligned, 75, axis=0)

    evaluations = range(1, length + 1)
    line, = plt.plot(evaluations, median, label=label)
    plt.fill_between(evaluations, lower, upper, alpha=0.2, color=line.get_color())

def evaluations_to_target(history, target):
    """Number of evaluations before the search first reached `target`.

    Returns None if the target was never reached within the budget.
    """
    for evaluations, fitness in enumerate(history, start=1):
        if fitness >= target:
            return evaluations
    return None

def plot_ecdf(histories, target, budget):
    for name, runs in histories.items():
        lengths = sorted(e for e in (evaluations_to_target(h, target) for h in runs)
                         if e is not None)

        # Step up by 1/repetitions at each observed run length ...
        xs, ys = [1], [0.0]
        for reached, length in enumerate(lengths, start=1):
            xs.append(length)
            ys.append(reached / len(runs))

        # ... and then run flat to the budget, so censored runs stay visible
        xs.append(budget)
        ys.append(ys[-1])
        plt.step(xs, ys, where="post", label=name)

    plt.xscale("log")
    plt.xlim(1, budget)
    plt.ylim(0, 1.02)
    plt.xlabel("Fitness evaluations")
    plt.ylabel("Fraction of runs reaching target")
    plt.title(f"Target fitness {target}")
    plt.legend(loc="upper left", fontsize="small")

def plot_run_comparison(histories, title, targets, budget):
    plt.figure(figsize=(13, 4))
    plt.subplot(1, 3, 1)
    for name, runs in histories.items():
        plot_convergence(runs, name)
    plt.xscale("log")
    plt.xlabel("Fitness evaluations")
    plt.ylabel("Best fitness so far")
    plt.title("Median and IQR")
    plt.legend(fontsize="small")
    for panel, target in enumerate(targets, start=2):
        plt.subplot(1, 3, panel)
        plot_ecdf(histories, target, budget)
    plt.suptitle(title)
    plt.tight_layout()
```

### Comparing crossover over 30 runs


```python
crossover_histories = {}
for operator, label in [(singlepoint_crossover, "Singlepoint"), (uniform_crossover, "Uniform"),
                        (twopoint_crossover, "Twopoint"), (chicken_crossover, "Chicken")]:
    crossover = operator
    crossover_histories[label] = run_all({label: ga}, RUNS)[label]
crossover = singlepoint_crossover
crossover_results = final_fitness(crossover_histories)

print(f"Median final fitness over {RUNS} runs:", {name: median(values) for name, values in crossover_results.items()})
print_comparison(compare(crossover_results, higher_is_better=True,
                         pairs=[("Uniform", "Singlepoint"), ("Twopoint", "Singlepoint"),
                                ("Singlepoint", "Chicken"), ("Uniform", "Chicken")]))
```

    Median final fitness over 30 runs: {'Singlepoint': 91.0, 'Uniform': 94.5, 'Twopoint': 91.0, 'Chicken': 73.0}
    comparison                    n        p   Holm p  A12 [95% bootstrap]
    Uniform vs Singlepoint    30/30    1e-08    3e-08  0.93 [0.86, 0.98]   significant
    Twopoint vs Singlepoint   30/30   0.3981   0.3981  0.56 [0.41, 0.70]   not significant
    Singlepoint vs Chicken    30/30    3e-11    1e-10  1.00 [1.00, 1.00]   significant
    Uniform vs Chicken        30/30    3e-11    1e-10  1.00 [1.00, 1.00]   significant


Over 30 runs, uniform crossover reaches a significantly higher final fitness than single-point crossover, with a large effect size, whereas two-point crossover shows no significant difference from single-point crossover. The headless chicken variant is worse than both single-point and uniform crossover in every pair of runs (A12 = 1). Replacing one parent by a random individual destroys the benefit, so on one max it is the actual combination of parental genetic material, not just the macro-mutation effect of crossover, that helps the search.

The left panel shows median best-so-far fitness and the IQR. The two ECDFs show how quickly runs reach 80 and 90 ones within the 1,000-evaluation budget. A curve that levels off below 1 means some runs fell short. Uniform crossover reaches 90 in all 30 runs. The headless chicken variant falls short of both targets in every run.


```python
plot_run_comparison(crossover_histories, "One Max: crossover operators", [80, 90], max_steps)
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_104_0.png)
    


## Mutation Operators

The mutation operator we considered so far flips each bit in a sequence of length $n$ with a probability of $1/n$. To be able to configure our genetic algorithm with alternative mutation operators, let's redefine this operator in a differently named function.


```python
def avg_mutate(individual):
    P_mutate = 1/len(individual)
    copy = individual[:]
    for position in range(len(individual)):
        if random.random() < P_mutate:
            copy[position] = 1 - copy[position]
    return copy
```

One of the reasons we used this operator so far was that it implicitly defines a mutation probability and we had one less parameter to worry about. However, when considering alternative operators, we will require a probability for applying mutation. This probability is usually fairly small.


```python
P_mutate = 0.05
```

A basic alternative operator would be to flip a single bit, with probability `P_mutate`.


```python
def mutate1(individual):
    copy = individual[:]
    if random.random() < P_mutate:
        position = random.randint(0, len(copy) - 1)
        copy[position] = 1 - copy[position]
    return copy 
```

The scope for different operators on our bitvector representation is limited. Let's consider an alternative where we flip multiple bits at the same time.


```python
def mutate10(individual):
    copy = individual[:]
    if random.random() < P_mutate:
        for _ in range(10):
            position = random.randint(0, len(copy) - 1)
            copy[position] = 1 - copy[position]
    return copy
```

Given these three mutation operators, we can now run some comparative experiments again.


```python
crossover = singlepoint_crossover
selection = tournament_selection
tournament_size = 2

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
n = 100
max_steps = 5_000
mutate = avg_mutate
plot_population_run(ga, axes, f"Average Mutation")

mutate = mutate1
plot_population_run(ga, axes, f"1 Bit")

mutate = mutate10
plot_population_run(ga, axes, f"10 Bit")


plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_115_0.png)
    


In this run, the default operator (each bit flips with probability $1/n$) keeps more diversity and reaches the best fitness, while the 10-bit operator stagnates early. Be careful with the explanation, though: the three operators differ in _two_ ways. `mutate1` and `mutate10` only mutate with probability `P_mutate` = 0.05, so on average they flip only 0.05 and about 0.5 bits per offspring, whereas `avg_mutate` flips one bit on average and mutates most offspring. The comparison therefore confounds the mutation _rate_ with the _step size_. To study step size alone, we would compare `mutate1` and `mutate10` with `P_mutate = 1`, or scale `P_mutate` so that the expected number of flips is the same, and repeat the runs. Intuitively, large steps help early on, but towards the end of the search a 10-bit flip almost always destroys more than it fixes, so it struggles to home in on the optimum.

## Cellular Genetic Algorithms

In a cellular GA, each position selects parents from its own neighbourhood. We use a square grid with up, down, left and right neighbours, plus the current cell. The grid stops at the edges.


```python
def grid_neighbourhood(row, col, size):
    positions = [(row - 1, col), (row + 1, col), (row, col - 1), (row, col), (row, col + 1)]
    return [(r, c) for r, c in positions if 0 <= r < size and 0 <= c < size]

def grid_selection(population, row, col):
    r, c = random.choice(grid_neighbourhood(row, col, len(population)))
    return population[r][c]
```


```python
grid_size = 5
```

Each dot is one individual. For the centre cell (dark blue), the parent pool includes that cell and the four light-blue neighbours. Edge and corner cells have smaller pools.


```python
grid = nx.Graph()
grid.add_nodes_from((row, col) for row in range(grid_size) for col in range(grid_size))
grid.add_edges_from((cell, neighbour) for cell in grid.nodes
                    for neighbour in grid_neighbourhood(*cell, grid_size) if neighbour != cell)

centre = (grid_size // 2, grid_size // 2)
parent_pool = grid_neighbourhood(*centre, grid_size)
colours = dict.fromkeys(grid, "#cbd5e1")
colours.update(dict.fromkeys(parent_pool, "#60a5fa"))
colours[centre] = "#1d4ed8"

fig, ax = plt.subplots(figsize=(3.3, 3.3))
nx.draw(grid, pos={(row, col): (col, -row) for row, col in grid},
        node_color=[colours[cell] for cell in grid], node_size=160,
        edge_color="#94a3b8", edgecolors="white", ax=ax)
ax.set_aspect("equal")
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_122_0.png)
    


Each position selects two parents from the old grid and competes with their offspring. Replacement is applied to the whole grid at once.


```python
def cellular_ga(trace=None):
    evaluate = Evaluations(get_fitness, max_steps)
    population, flat = [], []
    for row in range(grid_size):
        population.append([])
        for col in range(grid_size):
            if not evaluate.remaining:
                if trace is not None:
                    record_population(flat, len(evaluate.history), trace)
                return evaluate.result()
            individual = get_random_solution()
            entry = (individual, evaluate(individual))
            population[row].append(entry)
            flat.append(entry)
    if trace is not None:
        record_population(flat, len(evaluate.history), trace)
    while evaluate.remaining:
        new_population = [row[:] for row in population]
        for row in range(grid_size):
            for col in range(grid_size):
                if not evaluate.remaining:
                    break
                parent1 = grid_selection(population, row, col)[0]
                parent2 = grid_selection(population, row, col)[0]
                children = crossover(parent1, parent2) if random.random() < P_xover else (parent1, parent2)
                offspring = mutate(random.choice(children))
                score = evaluate(offspring)
                if score >= population[row][col][1]:
                    new_population[row][col] = (offspring, score)
        population = new_population
        if trace is not None:
            record_population([entry for row in population for entry in row], len(evaluate.history), trace)
    return evaluate.result()
```

The cellular GA constructs offspring from the old grid, then applies synchronous replacement. Each evaluated offspring replaces its grid member if it is at least as fit. Scores are stored in the grid's `(individual, score)` pairs; the initial grid and every new offspring are charged through `Evaluations`. If the budget ends during an update, unvisited cells retain their previous entries and we record that final partial update. A budget too small for the initial grid simply returns the best of the individuals evaluated so far.


```python
mutate = avg_mutate
crossover = singlepoint_crossover
selection = tournament_selection
tournament_size = 3

fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))
n = 100
max_steps = 5_000
plot_population_run(ga, axes, f"GA")
plot_population_run(steadystatega, axes, f"SS-GA")
plot_population_run(cellular_ga, axes, f"Cellular GA")
    

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_126_0.png)
    


The cellular GA keeps more diversity early in this run and takes the most evaluations to reach the optimum. All three algorithms reach fitness 100 within the budget. Two effects mix here. First, the topology: in a grid it takes longer for genetic material to spread across the population, which is intended to make premature convergence less likely. Second, our `grid_selection` picks parents uniformly at random from the neighbourhood, so parent selection applies no fitness pressure at all; the only pressure comes from the replacement rule. A fair comparison of topologies would use a fitness-based selection within the neighbourhood (e.g., a tournament) and repeated runs. Also note that the cellular GA uses a population of 25 rather than 20, so it runs fewer generations with the same budget; since diversity is the _average_ pairwise distance, the population sizes do not distort the diversity panel.

## Island Models

An island-model GA evolves separate subpopulations and shares individuals by migration. Here each node is an island of ten individuals. An arrow leads to the island that receives its migrants.


```python
def ring_edges(num_islands):
    return [(source, (source + 1) % num_islands) for source in range(num_islands)]
```


```python
ISLAND_COUNT = 4
ISLAND_SIZE = 10

ring = nx.DiGraph(ring_edges(ISLAND_COUNT))
fig, ax = plt.subplots(figsize=(3.1, 3.1))
nx.draw(ring, pos=nx.circular_layout(ring), labels={i: i + 1 for i in ring},
        node_color="#1d4ed8", font_color="white", edge_color="#475569",
        node_size=550, arrowsize=16, ax=ax)
ax.set_aspect("equal")
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_130_0.png)
    


### Migration

Copy each island's best individuals into the next island, replacing its worst. Choose all migrants before inserting any, so a copy travels one hop per event. Copies reuse their stored scores.


```python
def migrate_ring(islands, migration_size=1):
    if not islands or not 0 <= migration_size <= min(map(len, islands)):
        raise ValueError("Migration size must fit every island")
    if migration_size == 0:
        return islands

    ranked = [sorted(island, key=lambda entry: entry[1], reverse=True) for island in islands]
    destinations = [None] * len(islands)
    for source, destination in ring_edges(len(islands)):
        migrants = [(individual[:], score) for individual, score in ranked[source][:migration_size]]
        destinations[destination] = ranked[destination][:-migration_size] + migrants
    return destinations
```

### Evolving the islands

Each round calls `evolve_population` for each island with a shared evaluation budget. Only a complete round can trigger migration.


```python
def island_ga(num_islands=4, migration_interval=1, migration_size=3, trace=None):
    if num_islands < 1 or population_size % num_islands or elite_size % num_islands:
        raise ValueError("Population and elite counts must split evenly across islands")
    island_size = population_size // num_islands
    if not 0 <= elite_size < population_size or not 0 <= migration_size <= island_size or migration_interval < 1:
        raise ValueError("Invalid elite count, migration size or migration interval")

    evaluate = Evaluations(get_fitness, max_steps)
    initial = []
    for _ in range(min(population_size, evaluate.remaining)):
        individual = get_random_solution()
        initial.append((individual, evaluate(individual)))
    if trace is not None:
        record_population(initial, len(evaluate.history), trace)

    islands = [initial[start:start + island_size] for start in range(0, len(initial), island_size)]
    elites_per_island = elite_size // num_islands
    round_cost = population_size - elite_size
    generation = 0
    while evaluate.remaining:
        complete_round = evaluate.remaining >= round_cost
        for i, island in enumerate(islands):
            islands[i] = evolve_population(island, evaluate, elites_per_island)
            if not evaluate.remaining:
                break
        generation += 1
        if complete_round and migration_size and generation % migration_interval == 0:
            islands = migrate_ring(islands, migration_size)
        if trace is not None:
            record_population([entry for island in islands for entry in island], len(evaluate.history), trace)
    return evaluate.result()
```

### Comparing migration on One Max

All four treatments start with the same 40 chromosomes per seed and use the same operators and four elites in total. Each run gets 1,840 evaluations (40 initial scores plus 50 rounds of 36 offspring).

| Treatment | Population | Migration |
|---|---|---|
| Single GA | 1 × 40 | None |
| Isolated islands | 4 × 10 | None |
| Sparse migration | 4 × 10 | 1 copy per island every 5 rounds |
| Frequent migration | 4 × 10 | 3 copies per island every round |


```python
from functools import partial

searches = {
    "Single GA": ga,
    "Islands, isolated": partial(island_ga, ISLAND_COUNT, migration_size=0),
    "Islands, sparse": partial(island_ga, ISLAND_COUNT, migration_interval=5, migration_size=1),
    "Islands, frequent": partial(island_ga, ISLAND_COUNT, migration_interval=1, migration_size=3),
}
saved_settings = (n, population_size, elite_size, tournament_size, P_xover,
                  max_steps, selection, crossover, mutate)
saved_random_state = random.getstate()
try:
    n, population_size, elite_size = 100, ISLAND_COUNT * ISLAND_SIZE, ISLAND_COUNT
    tournament_size, P_xover = 3, 0.7
    selection, crossover, mutate = tournament_selection, singlepoint_crossover, avg_mutate
    island_budget = population_size + 50 * (population_size - elite_size)
    max_steps = island_budget
    island_histories = run_all(searches, RUNS)
finally:
    (n, population_size, elite_size, tournament_size, P_xover,
     max_steps, selection, crossover, mutate) = saved_settings
    random.setstate(saved_random_state)
```


```python
island_results = final_fitness(island_histories)
print("Median final fitness:", {name: median(values) for name, values in island_results.items()})
print_comparison(compare(island_results, pairs=[
    ("Islands, frequent", "Single GA"), ("Islands, frequent", "Islands, sparse"),
    ("Islands, sparse", "Islands, isolated"), ("Islands, isolated", "Single GA"),
]))
plt.figure(figsize=(7, 3))
plt.boxplot(island_results.values())
plt.xticks(range(1, 5), ["Single GA", "Isolated", "Sparse", "Frequent"])
plt.ylabel("Final One Max fitness")
plt.title(f"{RUNS} runs per treatment")
plt.tight_layout()
plt.show()
```

    Median final fitness: {'Single GA': 98.0, 'Islands, isolated': 90.5, 'Islands, sparse': 95.0, 'Islands, frequent': 99.5}
    comparison                                 n        p   Holm p  A12 [95% bootstrap]
    Islands, frequent vs Single GA         30/30    7e-08    7e-08  0.89 [0.81, 0.96]   significant
    Islands, frequent vs Islands, sparse   30/30    5e-11    2e-10  0.99 [0.96, 1.00]   significant
    Islands, sparse vs Islands, isolated   30/30    1e-09    2e-09  0.95 [0.90, 0.99]   significant
    Islands, isolated vs Single GA         30/30    2e-11    8e-11  0.00 [0.00, 0.00]   significant



    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_137_1.png)
    


### Progress and time to target

Frequent migration reaches the optimum in 15 of 30 runs. The other treatments fall short in all 30. Best-to-worst copying both shares useful chromosomes and increases selection pressure. The frequent policy changes both the number of migrants and how often they move.


```python
plot_run_comparison(island_histories, "One Max: a single population and island models",
                    [90, 100], island_budget)
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_139_0.png)
    


## Memetic Algorithms

Since an improvement to a solution does not give us any guarantees that we are in fact moving towards the optimum, evolutionary algorithms allow non-local moves. However, evolution may take longer to fine-tune solutions, while local search does exactly this very efficiently. The term _Memetic Algorithms_ is commonly used to denote the combination of global and local search. The term sometimes also refers to the use of instance-specific knowledge in search operators, but we will focus on the combination of global and local search in this notebook.

As an example problem we consider a variation of the one-max problem, such that the search operators are simplistic, and we understand the search landscape well. We are still trying to optimise the bitstring to contain all `1`s, but assume we have a somewhat more complex fitness landscape. Given a bitstring encoding, let the fitness function be the following _hurdle_ function, which Prügel-Bennett used to show a problem on which a genetic algorithm outperforms hill climbing:

- Adam Prügel-Bennett (2004): When a genetic algorithm outperforms hill-climbing. Theoretical Computer Science, 320(1).

$f(x) = - \Big\lceil \frac{z(x)}{w} \Big\rceil - \frac{rem(z(x), w)}{w}$

Here $z(x)$ is the number of zeros in the bitstring $x$; $w \in \{ 2, 3, \ldots, n\}$ is the hurdle width; $rem(z(x), w)$ is the remainder of $z(x)$ divided by $w$, and $\lceil \cdot \rceil$ is the ceiling function.

It will be easiest to understand what this does by looking at the resulting fitness landscape over a limited input range.


```python
w = 20
```


```python
values = []
for z in range(0, 100):
    values.append(-math.ceil(z/w) - (z % w)/w)
plt.plot(values)
```




    [<matplotlib.lines.Line2D at 0x10f900530>]




    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_147_1.png)
    


The optimal value has the fitness value $0$ ($z(x) = 0$, i.e. all bits are $1$). The representation is our usual bitstring, and we will use a moderate length for our bitstring:


```python
n = 100
```

As usual, an individual is a random sequence of bits.


```python
def get_random_solution():
    domain = [0,1]
    return [random.choice(domain) for _ in range(n)]
```

The hurdle fitness is a plain function. As in Part 1, the algorithms call it through their own `Evaluations` instance and return `(best, history)`. We can plot the returned history directly, including when fitness values are negative.


```python
def get_fitness(solution):
    z = len(solution) - sum(solution)
    fitness = -math.ceil(z/w) - (z % w)/w

    return fitness
```


```python
get_fitness(get_random_solution())
```




    -3.6



Let's first consider how local search fares with our hurdle problem. We define a neighbourhood and recall our basic hillclimber.


```python
def get_neighbours(candidate):
    neighbours = []
    for pos in range(len(candidate)):
        copy = candidate[:]
        copy[pos] = 1 - copy[pos]
        neighbours.append(copy)
    return neighbours
```

As before, `Evaluations` counts initialisation and every subsequent objective call. Each search stops after exactly `max_steps` evaluations, including when the budget ends during a neighbourhood scan or local improvement. We allow 50,000 evaluations per run to see which algorithms can clear all the hurdles.


```python
max_steps = 50_000
```


```python
def hillclimbing_restart():
    evaluate = Evaluations(get_fitness, max_steps)
    current = get_random_solution()
    fitness = evaluate(current)
    while evaluate.remaining:
        candidate, score = None, -math.inf
        for neighbour in get_neighbours(current):
            if not evaluate.remaining:
                break
            neighbour_score = evaluate(neighbour)
            if neighbour_score > score:
                candidate, score = neighbour, neighbour_score
        if score > fitness:
            current, fitness = candidate, score
        elif evaluate.remaining:
            current = get_random_solution()
            fitness = evaluate(current)
    return evaluate.result()
```


```python
best, hc_values = hillclimbing_restart()
plt.plot(range(1, len(hc_values) + 1), hc_values)
plt.xlabel("Fitness evaluations")
plt.ylabel("Best fitness so far")
```




    Text(0, 0.5, 'Best fitness so far')




    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_160_1.png)
    


The hillclimber is quite unlikely to reach the optimal solution: The fitness landscape contains many local optima, and a random (re-)start needs to luckily jump beyond the last hurdle for the gradient to point to the global optimum.

Let's compare this to a basic evolutionary search algorithm; to keep things simple initially we will just use a (1+1)EA, so we just need to add a mutation function that implements the usual probabilistic bitflips:


```python
def mutate(solution):
    P_mutate = 1/len(solution)
    mutated = solution[:]
    for position in range(len(solution)):
        if random.random() < P_mutate:
            mutated[position] = 1 - mutated[position]
    return mutated
```


```python
def oneplusoneea():
    evaluate = Evaluations(get_fitness, max_steps)
    current = get_random_solution()
    fitness = evaluate(current)
    while evaluate.remaining:
        candidate = mutate(current)
        score = evaluate(candidate)
        if score >= fitness:
            current, fitness = candidate, score
    return evaluate.result()
```


```python
best, opo_values = oneplusoneea()
plt.plot(range(1, len(opo_values) + 1), opo_values)
plt.xlabel("Fitness evaluations")
plt.ylabel("Best fitness so far")
```




    Text(0, 0.5, 'Best fitness so far')




    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_165_1.png)
    


The hurdles are problematic also for this global search algorithm: The search not only needs to jump over all hurdles, but it also needs to jump higher than the preceding hurdles. Again the result tends to be that the algorithm does not find an optimal solution.

A memetic algorithm combines these two algorithms, and can overcome these problems: The global search can effectively jump over hurdles, and the local search can climb the next hurdle. As an initial memetic algorithm we create a simple (1+1)MA. For this we will adapt the hillclimber so that it takes a starting point of the search as a parameter. To avoid spending too much time exploring the neighbourhood, we will also make this a first-ascent hillclimber:

Local improvement receives the **same evaluator** as its caller, along with the starting candidate's already evaluated score. Thus it never creates a separate budget or scores the starting point twice. It returns the improved candidate and its score, rather than a separate run history. The optional cap counts neighbour evaluations only; the outer evaluation budget always takes precedence.


```python
def hillclimbing(starting_point, starting_fitness, evaluate, max_evaluations=None):
    current, fitness = starting_point, starting_fitness
    used = 0
    while evaluate.remaining:
        improved = False
        for neighbour in get_neighbours(current):
            if not evaluate.remaining or (max_evaluations is not None and used >= max_evaluations):
                return current, fitness
            score = evaluate(neighbour)
            used += 1
            if score > fitness:
                current, fitness, improved = neighbour, score, True
                break
        if not improved:
            break
    return current, fitness
```

The (1+1)MA now applies local search after each mutation step:


```python
def oneplusonema():
    evaluate = Evaluations(get_fitness, max_steps)
    current = get_random_solution()
    fitness = evaluate(current)
    while evaluate.remaining:
        candidate = mutate(current)
        score = evaluate(candidate)
        candidate, score = hillclimbing(candidate, score, evaluate)
        if score >= fitness:
            current, fitness = candidate, score
    return evaluate.result()
```

Now let's see how the three algorithms compare on our hurdle problem:


```python
best, hc_values = hillclimbing_restart()
best, opo_values = oneplusoneea()
best, opoma_values = oneplusonema()

for label, history in [("Hillclimbing", hc_values), ("(1+1)EA", opo_values), ("(1+1)MA", opoma_values)]:
    plt.plot(range(1, len(history) + 1), history, label=label)
plt.xlabel("Fitness evaluations")
plt.ylabel("Best fitness so far")
plt.legend()
```




    <matplotlib.legend.Legend at 0x10f8b6ba0>




    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_172_1.png)
    


The local improvement actually reflects Lamarckian evolution theory, as individuals can change their own genotype. An alternative way to implement a memetic algorithm would be to exploit the _Baldwin effect_: The genotype is not improved by the local search, but the fitness is evaluated on an improved genotype. The Baldwin effect describes how the preference of the locally improvable individuals leads to this establishing in the genotype eventually through evolution. However, when implementing algorithms we are not bound by biological realities, so we can just implement Lamarckism.

When generalising our (1+1)MA to population-based memetic algorithms we are faced with a new parameter: Applying local improvement on _all_ offspring is intuitively very computationally expensive, as we need to explore the neighbourhoods of (potentially) many individuals. The local improvement is therefore usually only done probabilistically.


```python
P_localsearch = 0.1
```


```python
local_search_budget = None  # optional cap on neighbour evaluations per local search

def ma():
    evaluate = Evaluations(get_fitness, max_steps)
    population = []
    for _ in range(min(population_size, evaluate.remaining)):
        individual = get_random_solution()
        population.append((individual, evaluate(individual)))
    while evaluate.remaining:
        next_population = elitism(population)
        while len(next_population) < population_size and evaluate.remaining:
            parents = tournament_selection(population)[0], tournament_selection(population)[0]
            children = crossover(*parents) if random.random() < P_xover else parents
            for child in children:
                if len(next_population) == population_size or not evaluate.remaining:
                    break
                child = mutate(child)
                score = evaluate(child)
                if random.random() < P_localsearch:
                    child, score = hillclimbing(child, score, evaluate, local_search_budget)
                next_population.append((child, score))
        population = next_population
    return evaluate.result()
```

As a baseline for our experiments, we will also use a random search as usual:


```python
def randomsearch():
    evaluate = Evaluations(get_fitness, max_steps)
    while evaluate.remaining:
        evaluate(get_random_solution())
    return evaluate.result()
```


```python
best, ga_values = ga()
best, ma_values = ma()
best, random_values = randomsearch()

for label, history in [("Hillclimbing", hc_values), ("(1+1)EA", opo_values), ("(1+1)MA", opoma_values),
                        ("GA", ga_values), ("MA", ma_values), ("Random", random_values)]:
    plt.plot(range(1, len(history) + 1), history, label=label)
plt.xlabel("Fitness evaluations")
plt.ylabel("Best fitness so far")
plt.legend()
```




    <matplotlib.legend.Legend at 0x10c756c60>




    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_179_1.png)
    



```python
hurdle_runs = 10
hurdle_histories = run_all({"Random": randomsearch,
                             "Hillclimbing": hillclimbing_restart,
                             "(1+1)EA": oneplusoneea,
                             "(1+1)MA": oneplusonema,
                             "GA": ga,
                             "MA": ma}, hurdle_runs)
hurdle_results = final_fitness(hurdle_histories)

print(f"{hurdle_runs} runs with {max_steps} evaluations each")
for name, values in hurdle_results.items():
    print(f"{name:13} median {median(values):6.2f}   optimum found in {sum(v == 0 for v in values)}/{len(values)} runs")
print_comparison(compare(hurdle_results, higher_is_better=True,
                         pairs=[("MA", "GA"), ("(1+1)MA", "(1+1)EA"), ("(1+1)MA", "Hillclimbing"), ("GA", "Random")]))
```

    10 runs with 50000 evaluations each
    Random        median  -2.00   optimum found in 0/10 runs
    Hillclimbing  median  -2.00   optimum found in 0/10 runs
    (1+1)EA       median  -2.00   optimum found in 0/10 runs
    (1+1)MA       median   0.00   optimum found in 10/10 runs
    GA            median  -1.00   optimum found in 0/10 runs
    MA            median   0.00   optimum found in 10/10 runs
    comparison                    n        p   Holm p  A12 [95% bootstrap]
    MA vs GA                  10/10    4e-05   0.0001  1.00 [1.00, 1.00]   significant
    (1+1)MA vs (1+1)EA        10/10    2e-05    1e-04  1.00 [1.00, 1.00]   significant
    (1+1)MA vs Hillclimbing   10/10    4e-05   0.0001  1.00 [1.00, 1.00]   significant
    GA vs Random              10/10   0.0016   0.0016  0.85 [0.70, 1.00]   significant


The table repeats each algorithm 10 times on the 100-bit hurdle problem. With 50,000 evaluations, both memetic variants find the optimum in all 10 runs. The other four algorithms leave at least one hurdle in every run. Local improvement helps a run make progress after it has jumped a hurdle.

The hurdle optimum has fitness 0. The ECDFs show when runs reach −1 (one hurdle remaining) and 0 (optimal). The evaluation axis includes the work spent on local improvement.


```python
plot_run_comparison(hurdle_histories, "Hurdles: global and memetic search", [-1, 0], max_steps)
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_183_0.png)
    


The performance of a memetic algorithm depends on the size of the neighbourhood: if we use a large `n` in a bitstring representation, then the neighbourhood becomes large, and the exploration done by the local search becomes expensive. An upper bound on the number of fitness evaluations per local search (our `local_search_budget`) can prevent the local search from wasting the search budget in those cases where it does not actually contribute to improving the solution. We can investigate the effect of the problem size by re-running the GA and the MA for 20, 40 and 60 bits. Both size sweeps use 30 runs per algorithm and size, with a 2,000-evaluation budget per run. This lets us compare progress under a tighter budget than in the 100-bit example. To extend both sweeps, change the shared `problem_sizes` and `max_steps` below.


```python
def plot_size_comparison(histories_by_size, target_for_size, title, budget):
    columns = len(histories_by_size)
    plt.figure(figsize=(4.5 * columns, 7))
    for column, (size, histories) in enumerate(histories_by_size.items(), start=1):
        plt.subplot(2, columns, column)
        for name, runs in histories.items():
            plot_convergence(runs, name)
        plt.xscale("log")
        plt.xlabel("Fitness evaluations")
        plt.ylabel("Best fitness so far")
        plt.title(f"n = {size}: median and IQR")
        plt.legend(fontsize="small")
        plt.subplot(2, columns, columns + column)
        plot_ecdf(histories, target_for_size(size), budget)
    plt.suptitle(title)
    plt.tight_layout()
```


```python
problem_sizes = [100, 300, 500]
max_steps = 2_000
hurdle_size_histories = {}
fig, axes = plt.subplots(1, len(problem_sizes), figsize=(4 * len(problem_sizes), 4))
for num_plot, n in enumerate(problem_sizes):
    hurdle_size_histories[n] = run_all({"Standard GA": ga, "MA": ma}, RUNS)
    results = final_fitness(hurdle_size_histories[n])
    axes[num_plot].boxplot(results.values())
    axes[num_plot].set_title(f"n = {n}")
    axes[num_plot].set_xticklabels(results.keys())
    axes[num_plot].set_ylabel("Final fitness")
    print(f"n = {n}: medians", {name: median(values) for name, values in results.items()})
    print_comparison(compare(results, higher_is_better=True))
plt.tight_layout()
plt.show()
```

    n = 100: medians {'Standard GA': -2.0, 'MA': -1.0}
    comparison              n        p   Holm p  A12 [95% bootstrap]
    Standard GA vs MA   30/30    3e-09    3e-09  0.12 [0.05, 0.20]   significant
    n = 300: medians {'Standard GA': -6.0, 'MA': -6.0}
    comparison              n        p   Holm p  A12 [95% bootstrap]
    Standard GA vs MA   30/30   0.9660   0.9660  0.50 [0.40, 0.59]   not significant
    n = 500: medians {'Standard GA': -11.0, 'MA': -11.0}
    comparison              n        p   Holm p  A12 [95% bootstrap]
    Standard GA vs MA   30/30   0.0054   0.0054  0.69 [0.56, 0.80]   significant



    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_186_1.png)
    


For each size, compare the complete progress curves and the time to fitness 0. A final-fitness tie can still conceal a difference in evaluations needed to solve the instance. Each panel uses the same total budget for GA and MA, including all local-search work.


```python
plot_size_comparison(hurdle_size_histories, lambda size: 0, "Hurdles by problem size", max_steps)
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_188_0.png)
    


Both algorithms find the optimum in all 30 runs at 20 bits. At 40 and 60 bits, the MA reaches the optimum in its median run while the GA finishes one hurdle short. Compare the ECDFs to see how those differences emerge within the budget.

As a point for comparison, let's also consider the standard one-max problem for the same sizes. Here there are no hurdles, so we would expect local search to offer little advantage over the GA:


```python
hurdle_fitness = get_fitness
```


```python
def get_fitness(solution):
    fitness = sum(solution)

    return fitness
```


```python
onemax_fitness = get_fitness
```


```python
onemax_size_histories = {}
fig, axes = plt.subplots(1, len(problem_sizes), figsize=(4 * len(problem_sizes), 4))
for num_plot, n in enumerate(problem_sizes):
    onemax_size_histories[n] = run_all({"Standard GA": ga, "MA": ma}, RUNS)
    results = final_fitness(onemax_size_histories[n])
    axes[num_plot].boxplot(results.values())
    axes[num_plot].set_title(f"n = {n}")
    axes[num_plot].set_xticklabels(results.keys())
    axes[num_plot].set_ylabel("Final fitness")
    print(f"n = {n}: medians", {name: median(values) for name, values in results.items()})
    print_comparison(compare(results, higher_is_better=True))
plt.tight_layout()
plt.show()
```

    n = 100: medians {'Standard GA': 100.0, 'MA': 97.0}
    comparison              n        p   Holm p  A12 [95% bootstrap]
    Standard GA vs MA   30/30    4e-08    4e-08  0.88 [0.79, 0.96]   significant
    n = 300: medians {'Standard GA': 262.0, 'MA': 201.0}
    comparison              n        p   Holm p  A12 [95% bootstrap]
    Standard GA vs MA   30/30    3e-11    3e-11  1.00 [1.00, 1.00]   significant
    n = 500: medians {'Standard GA': 387.5, 'MA': 299.5}
    comparison              n        p   Holm p  A12 [95% bootstrap]
    Standard GA vs MA   30/30    3e-11    3e-11  1.00 [1.00, 1.00]   significant



    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_193_1.png)
    


On One Max, both algorithms reach the optimum in every run within 2,000 evaluations, so all final-fitness comparisons are ties (A12 = 0.5). The convergence curves and ECDFs show how many evaluations each algorithm takes to reach the optimum.

The time-to-optimum ECDF uses target fitness `n` for each One Max instance. Even when both algorithms end at the optimum in every run, an earlier-rising curve indicates that the algorithm reaches it sooner. The IQR bands describe the spread across runs on each size; these are still the same instance family, not evidence of general performance on unrelated problems.


```python
plot_size_comparison(onemax_size_histories, lambda size: size, "One Max by problem size", max_steps)
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_196_0.png)
    



```python
# Restore 
get_fitness = hurdle_fitness
n = 100
```

## Software Module Clustering

Let's return to the software remodularisation problem from the previous chapter and use it to exercise some of this chapter's operators and algorithms. As a reminder: given the module dependency graph (MDG) of a system, we look for a partition of its modules into clusters that maximises _Modularisation Quality_ (MQ), which rewards cohesive clusters and penalises coupling between them. We reuse the MDG of Python's `email` package and the same list-of-cluster-ids representation as before; since each of our notebooks is self-contained, we redefine the necessary pieces below.


```python
def load_mdg(path):
    modules = []
    edges = []
    for line in open(path):
        line = line.strip()
        if line.startswith("# modules:"):
            modules = line.split(":", 1)[1].split()
        elif line and not line.startswith("#"):
            edges.append(tuple(line.split()))
    return modules, edges

modules, mdg_edges = load_mdg("data/smc/email.mdg")
edges = [(modules.index(a), modules.index(b)) for a, b in mdg_edges]
n = len(modules)

```


```python
def get_random_solution():
    return [random.randint(0, n-1) for _ in range(n)]

```

As before, fitness is _Modularisation Quality_ (MQ): the sum, over clusters, of intra-cluster edges divided by intra-cluster edges plus half the inter-cluster edges. As for all other problems in this chapter, `get_fitness` is a plain function; the algorithms use `Evaluations` and return the best candidate and its history.


```python
def get_fitness(clustering):
    intra, inter = {}, {}
    for a, b in edges:
        ca, cb = clustering[a], clustering[b]
        if ca == cb:
            intra[ca] = intra.get(ca, 0) + 1
        else:
            inter[ca] = inter.get(ca, 0) + 1
            inter[cb] = inter.get(cb, 0) + 1

    mq = 0
    for c in set(clustering):
        i, e = intra.get(c, 0), inter.get(c, 0)
        if i > 0:
            mq += i / (i + 0.5 * e)

    return mq
```

Crossover can be reused unchanged (`singlepoint_crossover` works on any list), but mutation again needs to respect the representation: we move a single, randomly chosen module to a different, randomly chosen cluster.


```python
def mutate(individual):
    copy = individual[:]
    pos = random.randint(0, n-1)
    copy[pos] = random.choice([c for c in range(n) if c != copy[pos]])  # always a real move
    return copy

```

### Parent selection on the clustering problem

Let's see how the parent selection operators from earlier in this chapter compare on the clustering problem, using the generational GA with elitism:


```python
population_size = 20
elite_size = int(population_size * 0.05)
tournament_size = 5
P_xover = 0.7
crossover = singlepoint_crossover
max_steps = 5_000
```


```python
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 4))

for sel, label in [(tournament_selection, "Tournament"), (roulette_selection, "Roulette"), (rank_selection, "Rank")]:
    selection = sel
    plot_population_run(ga, axes, label)

plt.tight_layout()
plt.show()
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_209_0.png)
    



```python
clustering_selection_histories = {}
for sel, label in [(tournament_selection, "Tournament"), (roulette_selection, "Roulette"), (rank_selection, "Rank")]:
    selection = sel
    clustering_selection_histories[label] = run_all({label: ga}, RUNS)[label]
selection_results = final_fitness(clustering_selection_histories)

print(f"tournament size {tournament_size}, rank bias {rank_bias}")
print(f"Median MQ over {RUNS} runs:", {name: round(median(values), 3) for name, values in selection_results.items()})
print_comparison(compare(selection_results, higher_is_better=True))
```

    tournament size 5, rank bias 1.4
    Median MQ over 30 runs: {'Tournament': 2.291, 'Roulette': 2.159, 'Rank': 2.141}
    comparison                   n        p   Holm p  A12 [95% bootstrap]
    Tournament vs Roulette   30/30    2e-07    3e-07  0.89 [0.80, 0.97]   significant
    Tournament vs Rank       30/30    8e-08    2e-07  0.90 [0.81, 0.98]   significant
    Roulette vs Rank         30/30   1.0000   1.0000  0.50 [0.35, 0.64]   not significant


In the single run plotted above, tournament selection reaches the highest MQ, and the repeated experiment confirms this: over 30 runs, tournament selection beats both roulette wheel and rank selection, with large effect sizes. Roulette and rank selection are not significantly different from each other. Since MQ values for competing clusterings span a fairly narrow range, fitness-proportionate (roulette wheel) selection struggles to tell good clusterings from mediocre ones; its selective pressure is much weaker here than on one max. Rank selection does not depend on the fitness values themselves, but with a rank bias of 1.4 its pressure is also low. Note that this comparison confounds the operator with its parameter: a tournament of size 5 exerts much more pressure than a rank bias of 1.4, so the result says more about selective pressure than about tournaments as such.

Be careful with the diversity panel: Hamming distance on cluster labels counts two encodings of the _same_ partition as different (see Part 1), so it overestimates the diversity of partitions.

For clustering, we use MQ targets 2.0 and 2.3 as fixed quality thresholds for this MDG, not as estimates of the unknown optimum. The convergence plot and ECDFs separate early progress from the probability of reaching the stronger target. They compare these specific selection configurations, including tournament size and rank bias; they do not isolate the operator from its parameter settings.


```python
plot_run_comparison(clustering_selection_histories, "Clustering: parent selection", [2.0, 2.3], max_steps)
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_213_0.png)
    


### The cost of local search in module clustering

On Hurdles, local improvement helped the GA climb after it crossed a hurdle. Here we ask whether that extra work pays off on the email module graph. A neighbour moves one module to another cluster label. We compare GA, MA and MA with a cap of 20 neighbour evaluations per local search. Each run gets the same 5,000 fitness evaluations.


```python
def get_neighbours(candidate):
    neighbours = []
    for pos in range(len(candidate)):
        for c in range(n):
            if c != candidate[pos]:
                copy = candidate[:]
                copy[pos] = c
                neighbours.append(copy)
    return neighbours

```


```python
selection = tournament_selection
local_search_budget = None
clustering_ma_histories = run_all({"GA": ga, "MA": ma}, RUNS)
local_search_budget = 20  # cap each local search at 20 neighbour evaluations
clustering_ma_histories.update(run_all({"MA (capped)": ma}, RUNS))
local_search_budget = None
clustering_ma = final_fitness(clustering_ma_histories)

print(f"Median MQ over {RUNS} runs ({max_steps} evaluations each):",
      {name: round(median(values), 3) for name, values in clustering_ma.items()})
plt.boxplot(clustering_ma.values())
plt.xticks(range(1, len(clustering_ma) + 1), clustering_ma.keys())
plt.ylabel("Final MQ")
plt.show()
print_comparison(compare(clustering_ma, higher_is_better=True,
                         pairs=[("GA", "MA"), ("GA", "MA (capped)"), ("MA (capped)", "MA")]))
```

    Median MQ over 30 runs (5000 evaluations each): {'GA': 2.291, 'MA': 2.291, 'MA (capped)': 2.256}



    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_217_1.png)
    


    comparison              n        p   Holm p  A12 [95% bootstrap]
    GA vs MA            30/30   0.4624   0.4624  0.56 [0.41, 0.70]   not significant
    GA vs MA (capped)   30/30   0.0006   0.0019  0.76 [0.63, 0.87]   significant
    MA (capped) vs MA   30/30   0.0038   0.0076  0.28 [0.16, 0.43]   significant


The uncapped MA takes longer to reach MQ 2.0, then ties the GA on median final MQ (2.291). The final scores show no significant difference. The capped MA finishes with significantly lower scores than both (median 2.256). A full neighbourhood scan can score 342 one-module moves. That uses evaluations the GA can spend trying new offspring. The cap also favours moves of the first modules because the neighbourhood is scanned in module order. This example shows why the cost of local search matters even when each accepted move improves fitness.

Note also that crossover here does not "recombine whole clusters": as Part 1 showed, cluster labels are arbitrary, so single-point crossover mixes label assignments rather than clusters.

### How quickly does each search improve MQ?

Compare time to MQ 2.0 and 2.3 as well as the final scores. Every neighbour scored counts on the evaluation axis.


```python
plot_run_comparison(clustering_ma_histories, "Clustering: the cost of local improvement", [2.0, 2.3], max_steps)
```


    
![png](assets/evolutionary-search-part-2/evolutionary-search-part-2_220_0.png)
    


As a final outlook: we have treated cohesion and coupling as a single, combined objective (MQ), but they can just as well be optimised separately. Praditwong, Harman and Yao (2011) formulate software module clustering as a genuinely multi-objective problem. They propose two formulations, the _Maximising Cluster Approach_ (MCA) and the _Equal-size Cluster Approach_ (ECA), each with five objectives: for example, the sum of intra-cluster edges, the sum of inter-cluster edges, the number of clusters and MQ itself. In ECA, a balanced cluster size is one of the objectives rather than a constraint. They search with the Two-Archive multi-objective evolutionary algorithm and obtain a set of alternative trade-offs rather than collapsing everything into a single MQ score. We will revisit these ideas when we get to multi-objective search.

- Kata Praditwong, Mark Harman, Xin Yao (2011): Software Module Clustering as a Multi-Objective Search Problem. IEEE Transactions on Software Engineering, 37(2).
