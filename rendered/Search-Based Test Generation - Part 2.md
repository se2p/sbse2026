# Search-Based Test Generation - Part 2: Archives and Model-Assisted Seeding



```python
REPETITIONS = 10
import random
import matplotlib.pyplot as plt
import numpy as np
from inspect import signature
import inspect
import ast
import astor
import sys
from sbse_support import seed_everything
seed_everything()

```

    Matplotlib is building the font cache; this may take a moment.


## Triangle instrumentation


Let's return to the triangle classifier. We'll instrument its comparisons and use the recorded distances to search for tests that cover different outcomes.



```python
def triangle(a, b, c):
    if a <= 0 or b <= 0 or c <= 0:
        return 4 # invalid
    
    if a + b <= c or a + c <= b or b + c <= a:
        return 4 # invalid
    
    if a == b and b == c:
        return 1 # equilateral
    
    if a == b or b == c or a == c:
        return 2 # isosceles
    
    return 3 # scalene
```


```python
sig = signature(triangle)
num_parameters = len(sig.parameters)
num_parameters
```




    3




```python
distances_true = {}
distances_false = {}
```


```python
condition_count = {}
```


```python
def update_maps(condition_num, d_true, d_false):
    global distances_true, distances_false, condition_count

    if condition_num in condition_count.keys():
        condition_count[condition_num] = condition_count[condition_num] + 1
    else:
        condition_count[condition_num] = 1
        
    if condition_num in distances_true.keys():
        distances_true[condition_num] = min(distances_true[condition_num], d_true)
    else:
        distances_true[condition_num] = d_true

    if condition_num in distances_false.keys():
        distances_false[condition_num] = min(distances_false[condition_num], d_false)
    else:
        distances_false[condition_num] = d_false
```


```python
import operator
import numbers

COMPARISONS = {"Eq": operator.eq, "NotEq": operator.ne,
               "Lt": operator.lt, "LtE": operator.le,
               "Gt": operator.gt, "GtE": operator.ge,
               "In": lambda item, container: item in container,
               "NotIn": lambda item, container: item not in container}

```


```python
def condition_distances(op, lhs, rhs, outcome):
    numeric = isinstance(lhs, numbers.Real) and isinstance(rhs, numbers.Real)
    if op in ("In", "NotIn") or not numeric:
        # Record the observed outcome without a numeric gradient.
        distance_true, distance_false = (0, 1) if outcome else (1, 0)
    elif op == "Eq":
        distance_true, distance_false = (0, 1) if outcome else (abs(lhs - rhs), 0)
    elif op == "NotEq":
        distance_true, distance_false = (0, abs(lhs - rhs)) if outcome else (1, 0)
    elif op == "Lt":
        distance_true, distance_false = (0, rhs - lhs) if outcome else (lhs - rhs + 1, 0)
    elif op == "LtE":
        distance_true, distance_false = (0, rhs - lhs + 1) if outcome else (lhs - rhs, 0)
    elif op == "Gt":
        distance_true, distance_false = (0, lhs - rhs) if outcome else (rhs - lhs + 1, 0)
    elif op == "GtE":
        distance_true, distance_false = (0, lhs - rhs + 1) if outcome else (rhs - lhs, 0)
    return distance_true, distance_false

```


```python
def evaluate_condition(num, op, lhs, rhs):
    outcome = COMPARISONS[op](lhs, rhs)  # the original comparison decides the branch

    # Single characters are compared by their code points (used by cgi_decode below)
    if isinstance(lhs, str) and isinstance(rhs, str) and len(lhs) == 1 and len(rhs) == 1:
        lhs, rhs = ord(lhs), ord(rhs)

    distance_true, distance_false = condition_distances(op, lhs, rhs, outcome)
    update_maps(num, normalise(distance_true), normalise(distance_false))
    return outcome
```


```python
def normalise(x):
    return x / (1.0 + x)
```


```python
import ast
```


```python
class BranchTransformer(ast.NodeTransformer):
    def __init__(self):
        self.condition_num = 0

    def visit_FunctionDef(self, node):
        node.name += "_instrumented"
        return self.generic_visit(node)

    def visit_Compare(self, node):
        if len(node.ops) != 1:
            raise NotImplementedError("Rewrite chained comparisons as separate comparisons joined by and")
        self.generic_visit(node)  # instrument comparisons nested inside the operands
        if isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            return node  # preserve semantics, but do not define a distance goal
        condition = self.condition_num
        self.condition_num += 1
        # The wrapper records the comparison and returns its original outcome.
        call = ast.Call(func=ast.Name(id="evaluate_condition", ctx=ast.Load()),
                        args=[ast.Constant(condition), ast.Constant(type(node.ops[0]).__name__),
                              node.left, node.comparators[0]], keywords=[])
        return ast.copy_location(call, node)

```


```python
source = inspect.getsource(triangle)
node = ast.parse(source)
transformer = BranchTransformer()
transformer.visit(node)

# Make sure the line numbers are ok before printing
node = ast.fix_missing_locations(node)
num_conditions = transformer.condition_num

print(astor.to_source(node))
```

    def triangle_instrumented(a, b, c):
        if evaluate_condition(0, 'LtE', a, 0) or evaluate_condition(1, 'LtE', b, 0
            ) or evaluate_condition(2, 'LtE', c, 0):
            return 4
        if evaluate_condition(3, 'LtE', a + b, c) or evaluate_condition(4,
            'LtE', a + c, b) or evaluate_condition(5, 'LtE', b + c, a):
            return 4
        if evaluate_condition(6, 'Eq', a, b) and evaluate_condition(7, 'Eq', b, c):
            return 1
        if evaluate_condition(8, 'Eq', a, b) or evaluate_condition(9, 'Eq', b, c
            ) or evaluate_condition(10, 'Eq', a, c):
            return 2
        return 3
    



```python
def create_instrumented_function(f):
    source = inspect.getsource(f)
    node = ast.parse(source)
    node = BranchTransformer().visit(node)

    # Make sure the line numbers are ok so that it compiles
    node = ast.fix_missing_locations(node)

    # Compile and add the instrumented function to the current module
    current_module = sys.modules[__name__]
    code = compile(node, filename="<ast>", mode="exec")
    exec(code, current_module.__dict__)
```


```python
create_instrumented_function(triangle)
```


```python
class ConditionCollector(ast.NodeVisitor):
    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) == 1 and not isinstance(node.ops[0], (ast.Is, ast.IsNot)):
            condition_sources.append(astor.to_source(node).strip())

def collect_conditions(function):
    global condition_sources
    condition_sources = []
    ConditionCollector().visit(ast.parse(inspect.getsource(function)))

collect_conditions(triangle)

```


```python
class Goal:
    def __init__(self, condition, value):
        self.condition = condition
        self.value = value

    def get_distance(self, test):
        return test.distances[self]

    def is_coveredby(self, test):
        return test.distances[self] == 0

    def __str__(self):
        return f"Condition {self.condition}/{self.value}: {condition_sources[self.condition]}"

class L(list):
    pass

goals = [Goal(num, value) for num in range(num_conditions) for value in (True, False)]
population_size, max_gen = 50, 500
MIN, MAX, P_xover = -10000, 10000, 0.7

```


```python
def get_random_individual():
    individual = L([random.randint(MIN, MAX) for _ in range(num_parameters)])
    return individual

```


```python
def mutate(solution):
    P_mutate = 1/len(solution)
    mutated = L(solution[:])
    for position in range(len(solution)):
        if random.random() < P_mutate:
            if random.random() < 0.9:
                mutated[position] = min(MAX, max(MIN, int(random.gauss(mutated[position], MAX*0.01))))
            else:
                mutated[position] = random.randint(MIN, MAX)

    return mutated

```


```python
def singlepoint_crossover(parent1, parent2):
    pos = random.randint(0, len(parent1))
    offspring1 = L(parent1[:pos] + parent2[pos:])
    offspring2 = L(parent2[:pos] + parent1[pos:])
    return (offspring1, offspring2)

crossover = singlepoint_crossover

```


```python
eval_count = 0

def evaluate(individual):
    global distances_true, distances_false, eval_count
    eval_count += 1
    distances_true =  {x: 1.0 for x in range(num_conditions)}
    distances_false = {x: 1.0 for x in range(num_conditions)}

    triangle_instrumented(*individual)

    individual.distances = {}
    for goal in goals:
        if goal.value:
            individual.distances[goal] = distances_true[goal.condition]
        else:
            individual.distances[goal] = distances_false[goal.condition]

```

## MOSA preference sorting and archives


When a search has many objectives, one candidate can be better on some objectives and worse on others. This makes dominance less common. For example, with 20 slots in the next NSGA-II population, a combined population with more than 20 non-dominated candidates gives them all the same rank. Crowding distance can still decide which candidates survive. Many-objective algorithms such as NSGA-III and Two_Arch2 address this problem.

- Deb, K., & Jain, H. (2014). An evolutionary many-objective optimization algorithm using reference-point-based nondominated sorting approach, part I: solving problems with box constraints. IEEE Transactions on Evolutionary Computation, 18(4), 577-601.

- Wang, H., Jiao, L., & Yao, X. (2015). Two_Arch2: An improved two-archive algorithm for many-objective optimization. IEEE Transactions on Evolutionary Computation, 19(4), 524-541.

Test generation can add hundreds of objectives, one for each coverage goal. Once a test covers a goal, MOSA saves that test in the archive and directs the search toward the goals that remain uncovered.


The Many-Objective Sorting Algorithm (MOSA) is an extension of the NSGA-II algorithm specifically tailored for test generation.

Panichella, A., Kifetew, F. M., & Tonella, P. (2015, April). Reformulating branch coverage as a many-objective optimization problem. In 2015 IEEE 8th international conference on software testing, verification and validation (ICST) (pp. 1-10). IEEE.


MOSA uses a preference criterion to protect tests that are close to individual coverage goals. For an uncovered goal, it prefers the test with the lowest branch distance. The original algorithm uses test length to break ties. All triangle tests have three parameters, so length has no effect on preference sorting here.

MOSA constructs the preferred front $F_0$ before non-dominated sorting. The code below starts with the dominance rule that MOSA uses to sort the remaining tests.


The dominance rule is the same as in NSGA-II. One test dominates another if its distances are no larger on every objective and smaller on at least one. MOSA applies that rule to the uncovered goals. The loops skip any goal that already has a witness in the archive.



```python
def dominates(solution1, solution2, archive):
    for goal in goals:
        if goal in archive:
            continue # Already covered
        if solution1.distances[goal] > solution2.distances[goal]:
            return False
    for goal in goals:
        if goal in archive:
            continue # Already covered
        if solution1.distances[goal] < solution2.distances[goal]:
            return True
    return False

```

For each test, `dominance_counts` records which tests it dominates and how many tests dominate it. These are the two collections we used in NSGA-II. The calls to `dominates` pass the archive so that covered goals do not contribute to either collection.



```python
def dominance_counts(solutions, archive):
    dominated = [[] for _ in solutions]
    incoming = [0 for _ in solutions]
    for p in range(len(solutions)):
        for q in range(len(solutions)):
            if dominates(solutions[p], solutions[q], archive):
                dominated[p].append(q)
            elif dominates(solutions[q], solutions[p], archive):
                incoming[p] += 1
    return dominated, incoming
```

The sort builds the fronts in the same way as NSGA-II. Tests with no remaining dominators form the next front. Removing that front reduces the dominance counts, which reveals the next group. The archive affects the comparisons that supply those counts. The procedure for building fronts is the same.



```python
def fast_non_dominated_sort(solutions, archive):
    dominated, incoming = dominance_counts(solutions, archive)
    first = [p for p, count in enumerate(incoming) if count == 0]
    for p in first:
        solutions[p].rank = 0
    fronts = []
    current = first
    while current:
        fronts.append(current)
        following = []
        for p in current:
            for q in dominated[p]:
                incoming[q] -= 1
                if incoming[q] == 0:
                    following.append(q)
                    solutions[q].rank = len(fronts)
        current = following
    return fronts
```

### Preference sorting and dominance


Preference sorting examines the combined population and puts the closest test for each uncovered goal into the preferred front, even if another test dominates it. A test chosen for several goals appears once in that front. MOSA uses non-dominated sorting to rank the remaining tests after the specialists.



```python
def preference_sorting(population, archive):
    f0 = []
    for goal in goals:
        if goal not in archive:
            best = min(population, key=lambda t: goal.get_distance(t))
            if best not in f0:
                f0.append(best)
    for t in f0:
        t.rank = 0

    fronts = [f0]
    remaining = [x for x in population if x not in f0]

    if remaining:
        remaining_fronts = fast_non_dominated_sort(remaining, archive)
        for i in range(len(remaining_fronts)):
            front = [remaining[index] for index in remaining_fronts[i]]
            for t in front:
                t.rank = i + 1
            fronts.append(front)

    return fronts

```

MOSA calculates crowding distance within a front using the same normalised gaps between neighbours as NSGA-II. The goal loop skips covered goals, so only uncovered goals affect how crowded a test is. A goal with the same distance for every test in the front contributes no information about crowding.



```python
def calculate_crowding_distance_and_sort(front, archive):
    if not front:
        return
    for test in front:
        test.distance = 0

    for goal in goals:
        if goal in archive:
            continue
        ordered = sorted(front, key=goal.get_distance)
        span = goal.get_distance(ordered[-1]) - goal.get_distance(ordered[0])
        if span > 0:
            ordered[0].distance = ordered[-1].distance = sys.maxsize
            for previous, current, following in zip(ordered, ordered[1:], ordered[2:]):
                gap = goal.get_distance(following) - goal.get_distance(previous)
                current.distance += gap / span
    front.sort(key=lambda test: test.distance, reverse=True)

```

Binary tournament selection uses the same rule as NSGA-II. The candidate with the lower front rank wins. When the ranks tie, the candidate with the larger crowding distance wins.



```python
def binary_rank_tournament(population):
    individual1 = random.choice(population)
    individual2 = random.choice(population)
    if individual1.rank < individual2.rank:
        return individual1
    elif individual1.rank > individual2.rank:
        return individual2
    else:
        return max([individual1, individual2], key=lambda i: i.distance)

```

### Offspring and the coverage archive


Each tournament supplies a parent. MOSA applies crossover with probability `P_xover`, then mutates and evaluates each test it adds to the offspring population.



```python
def generate_offspring(population, size):
    offspring_population = []
    while len(offspring_population) < size:
        parent1, parent2 = binary_rank_tournament(population), binary_rank_tournament(population)
        children = crossover(parent1, parent2) if random.random() < P_xover else (parent1, parent2)
        for child in children:
            if len(offspring_population) == size:
                break
            offspring = mutate(child)
            evaluate(offspring)
            offspring_population.append(offspring)
    return offspring_population

```

The archive keeps a witness for each covered goal. MOSA adds the first test that covers a goal. If it later finds a shorter test for the same goal, it replaces the stored witness.



```python
def update_archive(archive, population):
    for test in population:
        for goal in goals:
            if goal.is_coveredby(test) and (goal not in archive or len(test) < len(archive[goal])):
                saved = L(test[:])
                saved.distances = test.distances.copy()
                archive[goal] = saved

```

### Initial population and survivor selection


MOSA follows the NSGA-II loop from *Multi-Objective Optimisation Part 1*. It selects parents by rank and crowding distance, combines parents and offspring, and fills the next population front by front. Before sorting the combined population, MOSA updates the archive with the evaluated offspring. The archive holds one test per covered goal and replaces a test when it finds a shorter witness. Preference sorting puts a specialist for each uncovered goal in the first front.



```python
def get_initial_population(archive, population_size):
    population = [get_random_individual() for _ in range(population_size)]
    for test in population:
        evaluate(test)
    update_archive(archive, population)
    fronts = preference_sorting(population, archive)
    for front in fronts:
        calculate_crowding_distance_and_sort(front, archive)
    return population

```

MOSA evaluates the initial tests and updates the archive before assigning ranks and crowding distances. In later generations, it fills the next population starting with the preferred front. If a front contains more tests than there are free slots, the tests with the highest crowding distances fill those slots.



```python
def mosa_survivors(fronts, archive, population_size):
    population = []
    for front in fronts:
        calculate_crowding_distance_and_sort(front, archive)
        population.extend(front[:population_size - len(population)])
        if len(population) == population_size:
            break
    return population

```

The default execution budget includes one initial population and one full batch of offspring per generation. An explicit budget can shorten the last batch, provided there is enough budget for the initial population.



```python
def mosa_budget(max_gen, population_size, evaluation_budget):
    budget = population_size * (1 + max_gen) if evaluation_budget is None else evaluation_budget
    if budget < population_size:
        raise ValueError("Budget must cover the initial population")
    return budget

```

### The MOSA evolution loop



```python
def mosa(max_gen, population_size, seed, *, evaluation_budget=None, front_history=None):
    global eval_count
    random.seed(seed)
    eval_count = 0
    budget = mosa_budget(max_gen, population_size, evaluation_budget)
    archive = {}
    population = get_initial_population(archive, population_size)
    history = [(eval_count, len(archive))]

    for _ in range(max_gen):
        remaining = budget - eval_count
        if remaining == 0:
            break
        offspring_population = generate_offspring(population, min(population_size, remaining))
        update_archive(archive, offspring_population)
        combined = population + offspring_population
        fronts = preference_sorting(combined, archive)
        population = mosa_survivors(fronts, archive, population_size)
        history.append((eval_count, len(archive)))
        if front_history is not None:
            front_history.append((eval_count, sum(bool(front) for front in fronts)))

    return archive, history

```

Let's look at five tests and three goals. Each row represents a test, and each column gives its distance to one goal. Before E arrives, A, B and C each have the smallest distance for one goal, so all three enter the preferred front. D has more balanced distances across the goals.

Now let's add E. Its distance of zero covers goal 0, so MOSA stores E as the witness and leaves that goal out of the next ranking. B and C remain the specialists for the two uncovered goals.



```python
from sbst_visuals import plot_mosa_step
saved_goals = goals
try:
    goals = [Goal(i, True) for i in range(3)]
    demo_values = [[0.1, 0.9, 0.9], [0.9, 0.1, 0.9], [0.9, 0.9, 0.1], [0.4, 0.4, 0.4]]
    demo_population = []
    for i, values in enumerate(demo_values):
        test = L([i])
        test.distances = dict(zip(goals, values))
        demo_population.append(test)
    demo_archive = {}
    before_fronts = preference_sorting(demo_population, demo_archive)
    assert [list(t) for t in before_fronts[0]] == [[0], [1], [2]]
    new_test = L([4])
    new_test.distances = dict(zip(goals, [0, 0.5, 0.5]))
    update_archive(demo_archive, [new_test])
    after_fronts = preference_sorting(demo_population + [new_test], demo_archive)
    assert [list(t) for t in after_fronts[0]] == [[1], [2]]
    
finally:
    goals = saved_goals

```

### MOSA’s preferred front



```python
plot_mosa_step(demo_values, [0, 0.5, 0.5])

```


    
![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_57_0.png)
    


### MOSA on triangle classification



```python
print(f"Triangle coverage goals: {len(goals)}")

```

    Triangle coverage goals: 22


Let's run MOSA on the triangle classifier. We'll count how many of the 22 goals have a witness at the end of the run and record how many fronts MOSA builds at each survivor-selection step.



```python
triangle_fronts = []
triangle_archive, triangle_history = mosa(max_gen, population_size, seed=0,
                                          front_history=triangle_fronts)
print(f"Covered {len(triangle_archive)}/{len(goals)} goals in {eval_count} test executions")

```

    Covered 22/22 goals in 25050 test executions


### Coverage and fronts during MOSA


Let's follow the triangle run generation by generation. The upper panel counts the goals that still have no witness in the archive. The lower panel counts the non-empty fronts MOSA builds from the parents and offspring, including the preferred front when it has members. MOSA records these fronts after it adds the newly covered goals to the archive and before it chooses survivors.



```python
from importlib import reload
import sbst_visuals

reload(sbst_visuals)  # Pick up plotting helpers added since the kernel started.
sbst_visuals.plot_mosa_run(triangle_history, triangle_fronts, len(goals), detail_executions=3_000)

```


    
![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_64_0.png)
    


The first 50 tests cover 16 of the 22 goals. One goal remains at 1,700 executions, and the archive covers all 22 by 2,350. When only one goal remains, different distances to that goal can put tests in different fronts. Once every goal is covered, the preferred front is empty and no test dominates another. That leaves one non-dominated front for the rest of the run. The search continues to the fixed execution cap used in the MOSA and MIO comparison.


## MIO and per-goal archives


Many Independent Objective (MIO) search allocates effort to individual coverage goals. Each goal has its own archive, and MIO uses feedback from those archives to decide where to search next.

Arcuri, A. (2017, September). Many independent objective (MIO) algorithm for test suite generation. In International Symposium on Search Based Software Engineering (pp. 3-17). Springer, Cham.


MIO uses a (1+1) evolutionary search and keeps a separate list of candidates for each goal. For up to $n$ candidates per goal and $z$ goals, the archive can hold up to $n \times z$ entries.


MIO keeps a sampling counter for each goal. The archive update resets the counter when it keeps a new candidate for that goal. MIO increments the counter each time it draws a test for that goal.



```python
sample_counter = {}
```

A test that achieves distance zero is a witness. `store_mio_cover` replaces that goal's list of near misses with the first witness. After that, it replaces the stored test only when the new witness is shorter.



```python
archive_size = 10


def store_mio_cover(archive, goal, test):
    already_covered = goal in archive and goal.is_coveredby(archive[goal][0])
    if already_covered and len(test) >= len(archive[goal][0]):
        return False

    if not already_covered:
        print(f"Goal {goal} covered by {test}")
    sample_counter[goal] = 0
    archive[goal] = [test]
    return True
```

For an uncovered goal, `store_mio_near_miss` keeps candidates ordered by distance. The list grows up to the per-goal limit, and a closer candidate can replace the one at the end. Once the goal has a witness, near misses cannot displace it.



```python
def store_mio_near_miss(archive, goal, test, distance):
    candidates = archive.setdefault(goal, [])
    if len(candidates) == 1 and goal.is_coveredby(candidates[0]):
        return False
    if not candidates or (len(candidates) < archive_size and test not in candidates):
        candidates.append(test)
    elif candidates and distance < goal.get_distance(candidates[-1]):
        candidates[-1] = test
    else:
        return False

    sample_counter[goal] = 0
    candidates.sort(key=goal.get_distance)
    return True
```

One execution can supply distances for several goals. `update_mio_archive` checks each goal and stores either a witness at distance zero or an eligible near miss with distance below 1. Its return value tells the search loop whether it kept the candidate for any goal.



```python
def update_mio_archive(archive, test):
    updated = False
    for goal in goals:
        distance = goal.get_distance(test)
        if distance == 0:
            kept = store_mio_cover(archive, goal, test)
        elif distance < 1:
            kept = store_mio_near_miss(archive, goal, test, distance)
        else:
            kept = False
        updated |= kept
    return updated
```

### Feedback-directed sampling


When MIO samples from the archive, it starts with uncovered goals that have candidates. If those lists are empty, it considers goals that already have a witness. Among the eligible goals, it chooses the smallest sampling count and breaks ties at random. It then increments the count and draws a test from that goal's list.



```python
def sample_archive(archive):
    uncovered_goals = []
    for goal, tests in archive.items():
        if len(tests) == 1 and goal.is_coveredby(tests[0]):
            continue
        elif len(tests) > 0:
            uncovered_goals.append(goal)

    if not uncovered_goals:
        for goal, tests in archive.items():
            if len(tests) > 0:
                uncovered_goals.append(goal)

    # Shuffle first such that in the case of ties
    # we still have some variation
    random.shuffle(uncovered_goals)
    uncovered_goals.sort(key = lambda g: sample_counter[g])

    goal = uncovered_goals[0]
    sample_counter[goal] += 1

    # Now choose one test randomly for "goal" in archive
    return random.choice(archive[goal])
```

The final result contains the witness for each covered goal. `get_solutions` reads those entries from the archive.



```python
def get_solutions(archive):
    test_suite = {}
    for goal, tests in archive.items():
        if len(tests) == 1 and goal.is_coveredby(tests[0]):
            test_suite[goal] = tests[0]
    return test_suite
```

### MIO’s exploration and exploitation schedule


MIO explores early in the run by generating random tests more often and keeping more candidates per goal. As it approaches the focused phase, it lowers the probability of random sampling, shrinks the lists of candidates, and allows more mutations of the same test.



```python
P_sample_focused = 0
P_sample_first = 0.5

archive_size_focused = 1
archive_size_first = 10

mutations_focused = 10
mutations_first = 1

# Percentage of search budget spent when focused phase should begin
F = 0.5
```

When the per-goal limit shrinks, `trim_mio_archives` removes excess entries from the end of each sorted list. This keeps the candidates with the smallest distances.



```python
def trim_mio_archives(archive, limit):
    for goal in goals:
        if goal in archive:
            del archive[goal][limit:]
```

`update_parameters` uses the fraction of the execution budget spent to adjust the three settings. During exploration, it moves them towards their focused values and trims the archive when the limit decreases. The focused phase uses the final settings.



```python
focused = False
def update_parameters(steps, archive):
    global focused, P_sample, archive_size, num_mutations, F
    progress = steps / (max_gen * population_size)
    progress_until_focused = progress / F
    if progress > F:
        P_sample = P_sample_focused
        archive_size = archive_size_focused
        num_mutations = mutations_focused
        if not focused:
            print(f"Entering focused phase")
            focused = True
    else:
        previous_size = archive_size

        P_sample = P_sample_first + (P_sample_focused - P_sample_first) * progress_until_focused
        archive_change = archive_size_focused - archive_size_first
        archive_size = int(archive_size_first + archive_change * progress_until_focused)
        num_mutations = int(mutations_first + (mutations_focused - mutations_first) * progress_until_focused)

        if previous_size != archive_size:
            trim_mio_archives(archive, archive_size)
```

Let's check the settings at both ends of the schedule. The focused phase sets the probability of drawing a fresh random test to zero and allows up to ten mutations from a selected test.



```python
print("Random-sampling probability:", P_sample_first, "→", P_sample_focused)
print("Archive size per goal:", archive_size_first, "→", archive_size_focused)
print("Mutations per selected test:", mutations_first, "→", mutations_focused)
print("Focused phase begins after budget fraction:", F)

```

    Random-sampling probability: 0.5 → 0
    Archive size per goal: 10 → 1
    Mutations per selected test: 1 → 10
    Focused phase begins after budget fraction: 0.5


### MIO’s search loop


MIO proposes a fresh test when the archive is empty or the random draw falls below `P_sample`. Otherwise it samples an archived test and mutates it.



```python
def new_mio_test(archive):
    if random.random() < P_sample or not archive:
        return get_random_individual()
    return mutate(sample_archive(archive))
```

The search starts with the exploration settings for random sampling, archive size and repeated mutation.



```python
P_sample = P_sample_first
archive_size = archive_size_first
num_mutations = mutations_first
```

MIO spends one test execution per iteration. It either mutates the current test again or chooses a new starting point once the mutation allowance is exhausted. If the archive accepts the new test for any goal, that candidate becomes the starting point for the next mutation. The optional trace records the execution count, the number of covered goals and whether MIO has entered the focused phase.



```python
def mio(trace=None):
    global sample_counter, focused
    sample_counter, archive = {}, {}
    focused = False
    update_parameters(0, archive)
    current, current_mutations = None, 0

    for step in range((max_gen + 1) * population_size):
        if current is not None and current_mutations < num_mutations:
            offspring = mutate(current)
            current_mutations += 1
        else:
            offspring = new_mio_test(archive)
            current, current_mutations = offspring, 1

        evaluate(offspring)
        update_parameters(step, archive)
        if update_mio_archive(archive, offspring):
            current = offspring
        if trace is not None:
            trace.append((step + 1, len(get_solutions(archive)), focused))
    return get_solutions(archive)

```

### MIO on triangle classification


Let's run MIO on the same triangle classifier. The assertion checks that it uses the same number of test executions as the MOSA run.



```python
from IPython.utils import io
random.seed(0)
eval_count = 0
triangle_mio_history = []
with io.capture_output():
    mio_archive = mio(trace=triangle_mio_history)
assert eval_count == population_size * (1 + max_gen)
print(f"Covered {len(mio_archive)}/{len(goals)} goals in {eval_count} test executions")

```

    Covered 22/22 goals in 25050 test executions


### MOSA and MIO coverage over time


Let's compare how quickly MOSA and MIO cover the same 22 triangle goals using random seed 0. Both panels count test executions from the start of each run, including MOSA's initial population. The left panel shows the first 8,000 executions and the right panel shows both full runs. MOSA records coverage at the end of each generation, while MIO records it after each test. The vertical line marks when MIO enters its focused phase.



```python
from importlib import reload
import sbst_visuals

reload(sbst_visuals)
sbst_visuals.plot_mosa_mio_coverage(
    triangle_history, triangle_mio_history, len(goals), detail_executions=8_000
)

```


    
![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_103_0.png)
    


MOSA reaches all 22 goals by 2,350 test executions. MIO reaches the same coverage at 6,173 executions, while it is still exploring. Its focused phase starts after 12,502 executions, when no uncovered goals remain.


### Matched execution budgets


The comparison calls both search functions in the same way. `run_mosa` gives MOSA the current seed and returns its archive, which is the same kind of result that `mio` returns.



```python
def run_mosa():
    return mosa(max_gen, population_size, seed=run_seed)[0]

```

`run_times` pairs the runs by random seed. It records the fraction of goals covered and checks the execution budget on each run.



```python
from IPython.utils import io
from sbse_support import compare, print_comparison

def run_times(algorithm, repetitions):
    global eval_count, run_seed
    result, executions = [], set()
    for seed in range(repetitions):
        run_seed = seed
        random.seed(seed)  # common seeds: run i of every algorithm uses seed i
        eval_count = 0
        with io.capture_output():
            archive = algorithm()
        assert eval_count == population_size * (1 + max_gen)
        result.append(len(archive) / len(goals))
        executions.add(eval_count)
    print(f"{algorithm.__name__}: {repetitions} runs, test executions per run: {sorted(executions)}, "
          f"covered fraction per run: {[round(r, 3) for r in result]}")
    return result

```

We compare the algorithms by coverage. Each archive entry identifies one covered goal, and the same test can appear as the witness for several goals. The comparison reports the fraction of goals covered on each seed and gives both algorithms the same test-execution budget. MOSA counts each initial test and each offspring towards that budget. MIO counts each sampled or mutated candidate.



```python
comparison_bounds = (-100_000, 100_000)
comparison_generations = 100

```

Let's compare MOSA and MIO on ten matched random seeds. Each run uses integer inputs from −100,000 to 100,000 and a budget of 5,050 test executions. MOSA spends 50 executions on the initial population and 5,000 on offspring. The box plot shows how much the final coverage varies across seeds.



```python
saved_settings = MIN, MAX, max_gen
MIN, MAX = comparison_bounds
max_gen = comparison_generations
try:
    results = {"MIO": run_times(mio, REPETITIONS),
               "MOSA": run_times(run_mosa, REPETITIONS)}
finally:
    MIN, MAX, max_gen = saved_settings
print_comparison(compare(results, higher_is_better=True))

```

    mio: 10 runs, test executions per run: [5050], covered fraction per run: [0.727, 0.727, 0.727, 0.818, 0.773, 0.727, 0.773, 0.818, 0.955, 0.727]


    run_mosa: 10 runs, test executions per run: [5050], covered fraction per run: [0.727, 0.727, 0.909, 0.727, 0.727, 0.773, 0.773, 0.727, 0.727, 0.773]


    comparison        n        p   Holm p  A12 [95% bootstrap]
    MIO vs MOSA   10/10   0.5310   0.5310  0.58 [0.34, 0.82]   not significant


### MOSA and MIO coverage on the triangle



```python
from sbst_visuals import plot_goal_comparison
plot_goal_comparison(results)

```



![Final goal coverage for MOSA and MIO across ten triangle runs](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_115_0.png)

## CGI decoding and variable-length tests


The `cgi_decode()` function originates in the book _Pezzè, M., & Young, M. (2008). Software testing and analysis: process, principles, and techniques. John Wiley & Sons._, and this notebook uses the Python implementation from the [Fuzzingbook](https://www.fuzzingbook.org/). It takes as input a string using the CGI encoding common for HTTP-Get queries, and returns a decoded string.



```python
# Mapping of hex digits to their integer values
hex_values = {
    '0': 0, '1': 1, '2': 2, '3': 3, '4': 4,
    '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
    'a': 10, 'b': 11, 'c': 12, 'd': 13, 'e': 14, 'f': 15,
    'A': 10, 'B': 11, 'C': 12, 'D': 13, 'E': 14, 'F': 15,
}
```


```python
def cgi_decode(s):
    """Decode plus signs and percent escapes, raising ValueError for invalid input."""

    t = ""
    i = 0
    while i < len(s):
        c = s[i]
        if c == '+':
            t += ' '
        elif c == '%':
            try:
                digit_high, digit_low = s[i + 1], s[i + 2]
            except IndexError:
                raise ValueError("Incomplete percent escape") from None
            i += 2
            if digit_high in hex_values and digit_low in hex_values:
                v = hex_values[digit_high] * 16 + hex_values[digit_low]
                t += chr(v)
            else:
                raise ValueError("Invalid encoding")
        else:
            t += c
        i += 1
    return t
```

### CGI input examples


Let's try ordinary text, a plus sign, and a percent escape and see what the decoder does with each.



```python
for text in ["Hello", "Hello+World", "Hello+World%21"]:
    print(repr(text), "→", repr(cgi_decode(text)))

```

    'Hello' → 'Hello'
    'Hello+World' → 'Hello World'
    'Hello+World%21' → 'Hello World!'


### Hex-digit membership goals


Let's add the hex-digit checks to the coverage goals. Each membership comparison contributes its true and false outcomes. The evaluator records the result of Python's membership operation. The observed outcome gets raw distance 0, and the other gets 1. This gives the search a coverage signal for membership without a numeric gradient.

Python still short-circuits the two checks joined by `and`. The decoder checks the low digit only if the high digit is valid. An incomplete escape raises before either check. With the two additional comparisons, the decoder has five instrumented conditions and ten goals.



```python
source = inspect.getsource(cgi_decode)
node = ast.parse(source)
transformer = BranchTransformer()
transformer.visit(node)
node = ast.fix_missing_locations(node)
num_conditions = transformer.condition_num

```


```python
create_instrumented_function(cgi_decode)
```


```python
collect_conditions(cgi_decode)

```


```python
goals = [Goal(num, val) for num in range(num_conditions) for val in (True, False)]
assert len(goals) == 10
for goal in goals:
    print(goal)

```

    Condition 0/True: (i < len(s))
    Condition 0/False: (i < len(s))
    Condition 1/True: (c == '+')
    Condition 1/False: (c == '+')
    Condition 2/True: (c == '%')
    Condition 2/False: (c == '%')
    Condition 3/True: (digit_high in hex_values)
    Condition 3/False: (digit_high in hex_values)
    Condition 4/True: (digit_low in hex_values)
    Condition 4/False: (digit_low in hex_values)


### First valid and invalid escapes


The lower digit is checked only after the higher one passes. When the lower digit passes too, the decoder has reached a valid escape. Either digit failing identifies an invalid two-character escape. The trace records the execution number the first time each event occurs. Incomplete escapes take an earlier exception path, before either membership check.



```python
high_digit_check = condition_sources.index("(digit_high in hex_values)")
low_digit_check = condition_sources.index("(digit_low in hex_values)")
first_escapes = {}
covered_so_far = set()
cgi_progress = []


def record_cgi_progress(test):
    covered_so_far.update(goal for goal in goals if goal.is_coveredby(test))
    cgi_progress.append((eval_count, len(covered_so_far)))
    if distances_true[low_digit_check] == 0:
        first_escapes.setdefault("valid", eval_count)
    if distances_false[high_digit_check] == 0 or distances_false[low_digit_check] == 0:
        first_escapes.setdefault("invalid", eval_count)

```

The evaluator joins each candidate's characters into a string and calls `cgi_decode_instrumented`. The decoder raises `ValueError` for invalid or incomplete escapes. The evaluator catches that expected exception and keeps the branch distances recorded before it.



```python
eval_count = 0

def evaluate(individual):
    global distances_true, distances_false, eval_count
    eval_count += 1
    distances_true =  {x: 1.0 for x in range(num_conditions)}
    distances_false = {x: 1.0 for x in range(num_conditions)}

    try:
        cgi_decode_instrumented(''.join(individual))
    except ValueError:
        pass  # expected invalid CGI input; instrumentation/programming errors still surface

    individual.distances = {}
    for goal in goals:
        if goal.value:
            individual.distances[goal] = distances_true[goal.condition]
        else:
            individual.distances[goal] = distances_false[goal.condition]
    record_cgi_progress(individual)

```


```python
string_length = 10
def get_random_individual():
    s = []
    length = random.randint(1, string_length)
    for i in range(length):
        s.append(chr(random.randrange(32, 127)))
    individual = L(s)

    return individual

```

An individual is a list of characters, so crossover can still join slices from two parents. Random inputs draw from the 95 printable ASCII characters, with code points 32 through 126. Mutation shifts a character by a small Gaussian step and wraps within that range. The representation also allows strings to vary in length.


MOSA and MIO both use length when updating a covered goal in the archive. If a shorter test covers the same goal, it becomes the new witness.


### String mutation and test length



```python
def mutate(solution):
    P_mutate = 1/len(solution) if solution else 0
    result = []
    for position in range(len(solution)):
        if random.random() > P_mutate:
            result.append(solution[position])
    for position in range(len(result)):
        if random.random() < P_mutate:
            step = int(random.gauss(0, 10))
            result[position] = chr((ord(result[position]) - 32 + step) % 95 + 32)  # stay printable
    ALPHA = 0.1
    count = 1
    while random.random() < ALPHA ** count and len(result) < string_length:
        count += 1
        pos = random.randint(0, len(result))
        result.insert(pos, chr(random.randrange(32, 127)))
            
    mutated = L(result)
    return mutated

```

### MOSA and MIO on CGI decoding



```python
def start_cgi_trace():
    first_escapes.clear()
    covered_so_far.clear()
    cgi_progress.clear()


random.seed(0)
eval_count = 0
start_cgi_trace()
with io.capture_output():
    cgi_mio = mio()
mio_run = cgi_progress[:], first_escapes.copy()

start_cgi_trace()
cgi_mosa, _ = mosa(max_gen, population_size, seed=0)
mosa_run = cgi_progress[:], first_escapes.copy()

assert mio_run[0][-1][0] == mosa_run[0][-1][0]
print(f"CGI goals: MIO {len(cgi_mio)}/{len(goals)}, MOSA {len(cgi_mosa)}/{len(goals)}")

```

    CGI goals: MIO 10/10, MOSA 10/10


### MOSA and MIO coverage over time on CGI


Let's compare the searches execution by execution. The upper panel counts goals that no test has covered so far. The lower panel marks the first valid escape and the first invalid two-character escape that each search exercises. We show the first 60 tests so you can see the differences before both curves reach zero.



```python
from importlib import reload
import sbst_visuals

reload(sbst_visuals).plot_cgi_progress(mosa_run, mio_run, len(goals), detail_executions=60)

```



![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_143_0.png)



Both searches exercise a valid escape on their first test. MIO first exercises an invalid escape at execution 10 and MOSA at execution 23. MIO reaches all ten goals at execution 28 and MOSA at execution 46. Coverage stays complete for the rest of the 25,050-execution budget in both runs.


In Part 1, we used branch distance to guide search toward individual goals and then optimised whole test suites. In this part, MOSA and MIO keep archives of tests for individual goals. Tools such as EvoSuite and Pynguin use variants of these ideas, including DynaMOSA.

A search can cover most of a function and still struggle to reach a branch that tests for one exact value. Small mutations can improve branch distance without producing the exact match.



```python
import random
import re
import ast
import astor
import inspect
import sys
import statistics
import matplotlib.pyplot as plt
import numpy as np
from sbse_support import seed_everything
seed_everything()
from sbst_visuals import show_search_step

```

## Coverage plateaus in ticket validation


Let's look at `check_ticket`. It distinguishes empty input, a disabled code beginning with `#`, a code that is too long, and a single valid code. We represent inputs as variable-length character lists, just as we did for CGI decoding.



```python
def check_ticket(s):
    if len(s) == 0:
        return -1  # empty ticket
    if s[0] == '#':
        return -2  # comment / disabled ticket
    if len(s) > 8:
        return -3  # ticket code too long
    if s == "kiwi42":
        return 100  # the one valid promo code
    return 0  # unknown code
```

### Ticket instrumentation


The same transformer instruments the ticket's four comparisons. The condition collector records their source text for the goal labels. Here, `evaluate_condition` uses a character distance for string equality.


The ticket comparison needs a distance between strings. The function aligns the strings at the start, adds the absolute code-point differences for the paired characters, and adds 1 per unmatched character. The scores give MOSA a way to distinguish strings that all fail the equality check.



```python
def string_distance(a, b):
    d = abs(len(a) - len(b))
    for ca, cb in zip(a, b):
        d += abs(ord(ca) - ord(cb))
    return d
```


```python
def normalise(x):
    return x / (1.0 + x)
```


```python
def update_maps(condition_num, d_true, d_false):
    global distances_true, distances_false, condition_count

    condition_count[condition_num] = condition_count.get(condition_num, 0) + 1
    distances_true[condition_num] = min(distances_true.get(condition_num, 1.0), d_true)
    distances_false[condition_num] = min(distances_false.get(condition_num, 1.0), d_false)
```


```python
def ticket_equality_distance(lhs, rhs):
    if isinstance(lhs, str) and isinstance(rhs, str) and (len(lhs) > 1 or len(rhs) > 1):
        return string_distance(lhs, rhs)
    a = ord(lhs) if isinstance(lhs, str) else lhs
    b = ord(rhs) if isinstance(rhs, str) else rhs
    return abs(a - b)
```


```python
def evaluate_condition(num, op, lhs, rhs):
    distance_true = 0
    distance_false = 0

    if op == "Eq":
        d = ticket_equality_distance(lhs, rhs)
        if d == 0:
            distance_false = 1
        else:
            distance_true = d
    elif op == "Gt":
        if lhs > rhs:
            distance_false = lhs - rhs
        else:
            distance_true = rhs - lhs + 1
    else:
        assert False

    update_maps(num, normalise(distance_true), normalise(distance_false))
    return lhs == rhs if op == "Eq" else lhs > rhs
```


```python
source = inspect.getsource(check_ticket)
node = ast.parse(source)
transformer = BranchTransformer()
transformer.visit(node)
node = ast.fix_missing_locations(node)
num_conditions = transformer.condition_num

print(astor.to_source(node))
```

    def check_ticket_instrumented(s):
        if evaluate_condition(0, 'Eq', len(s), 0):
            return -1
        if evaluate_condition(1, 'Eq', s[0], '#'):
            return -2
        if evaluate_condition(2, 'Gt', len(s), 8):
            return -3
        if evaluate_condition(3, 'Eq', s, 'kiwi42'):
            return 100
        return 0


```python
create_instrumented_function(check_ticket)
collect_conditions(check_ticket)
```

### Character-sum distance for equality



```python
show_search_step(string_distance)

```


<style>pre { line-height: 125%; }
td.linenos .normal { color: inherit; background-color: transparent; padding-left: 5px; padding-right: 5px; }
span.linenos { color: inherit; background-color: transparent; padding-left: 5px; padding-right: 5px; }
td.linenos .special { color: #000000; background-color: #ffffc0; padding-left: 5px; padding-right: 5px; }
span.linenos.special { color: #000000; background-color: #ffffc0; padding-left: 5px; padding-right: 5px; }
.output_html .hll { background-color: #ffffcc }
.output_html { background: #f8f8f8; }
.output_html .c { color: #3D7B7B; font-style: italic } /* Comment */
.output_html .err { border: 1px solid #F00 } /* Error */
.output_html .k { color: #008000; font-weight: bold } /* Keyword */
.output_html .o { color: #666 } /* Operator */
.output_html .ch { color: #3D7B7B; font-style: italic } /* Comment.Hashbang */
.output_html .cm { color: #3D7B7B; font-style: italic } /* Comment.Multiline */
.output_html .cp { color: #9C6500 } /* Comment.Preproc */
.output_html .cpf { color: #3D7B7B; font-style: italic } /* Comment.PreprocFile */
.output_html .c1 { color: #3D7B7B; font-style: italic } /* Comment.Single */
.output_html .cs { color: #3D7B7B; font-style: italic } /* Comment.Special */
.output_html .gd { color: #A00000 } /* Generic.Deleted */
.output_html .ge { font-style: italic } /* Generic.Emph */
.output_html .ges { font-weight: bold; font-style: italic } /* Generic.EmphStrong */
.output_html .gr { color: #E40000 } /* Generic.Error */
.output_html .gh { color: #000080; font-weight: bold } /* Generic.Heading */
.output_html .gi { color: #008400 } /* Generic.Inserted */
.output_html .go { color: #717171 } /* Generic.Output */
.output_html .gp { color: #000080; font-weight: bold } /* Generic.Prompt */
.output_html .gs { font-weight: bold } /* Generic.Strong */
.output_html .gu { color: #800080; font-weight: bold } /* Generic.Subheading */
.output_html .gt { color: #04D } /* Generic.Traceback */
.output_html .kc { color: #008000; font-weight: bold } /* Keyword.Constant */
.output_html .kd { color: #008000; font-weight: bold } /* Keyword.Declaration */
.output_html .kn { color: #008000; font-weight: bold } /* Keyword.Namespace */
.output_html .kp { color: #008000 } /* Keyword.Pseudo */
.output_html .kr { color: #008000; font-weight: bold } /* Keyword.Reserved */
.output_html .kt { color: #B00040 } /* Keyword.Type */
.output_html .m { color: #666 } /* Literal.Number */
.output_html .s { color: #BA2121 } /* Literal.String */
.output_html .na { color: #687822 } /* Name.Attribute */
.output_html .nb { color: #008000 } /* Name.Builtin */
.output_html .nc { color: #00F; font-weight: bold } /* Name.Class */
.output_html .no { color: #800 } /* Name.Constant */
.output_html .nd { color: #A2F } /* Name.Decorator */
.output_html .ni { color: #717171; font-weight: bold } /* Name.Entity */
.output_html .ne { color: #CB3F38; font-weight: bold } /* Name.Exception */
.output_html .nf { color: #00F } /* Name.Function */
.output_html .nl { color: #767600 } /* Name.Label */
.output_html .nn { color: #00F; font-weight: bold } /* Name.Namespace */
.output_html .nt { color: #008000; font-weight: bold } /* Name.Tag */
.output_html .nv { color: #19177C } /* Name.Variable */
.output_html .ow { color: #A2F; font-weight: bold } /* Operator.Word */
.output_html .w { color: #BBB } /* Text.Whitespace */
.output_html .mb { color: #666 } /* Literal.Number.Bin */
.output_html .mf { color: #666 } /* Literal.Number.Float */
.output_html .mh { color: #666 } /* Literal.Number.Hex */
.output_html .mi { color: #666 } /* Literal.Number.Integer */
.output_html .mo { color: #666 } /* Literal.Number.Oct */
.output_html .sa { color: #BA2121 } /* Literal.String.Affix */
.output_html .sb { color: #BA2121 } /* Literal.String.Backtick */
.output_html .sc { color: #BA2121 } /* Literal.String.Char */
.output_html .dl { color: #BA2121 } /* Literal.String.Delimiter */
.output_html .sd { color: #BA2121; font-style: italic } /* Literal.String.Doc */
.output_html .s2 { color: #BA2121 } /* Literal.String.Double */
.output_html .se { color: #AA5D1F; font-weight: bold } /* Literal.String.Escape */
.output_html .sh { color: #BA2121 } /* Literal.String.Heredoc */
.output_html .si { color: #A45A77; font-weight: bold } /* Literal.String.Interpol */
.output_html .sx { color: #008000 } /* Literal.String.Other */
.output_html .sr { color: #A45A77 } /* Literal.String.Regex */
.output_html .s1 { color: #BA2121 } /* Literal.String.Single */
.output_html .ss { color: #19177C } /* Literal.String.Symbol */
.output_html .bp { color: #008000 } /* Name.Builtin.Pseudo */
.output_html .fm { color: #00F } /* Name.Function.Magic */
.output_html .vc { color: #19177C } /* Name.Variable.Class */
.output_html .vg { color: #19177C } /* Name.Variable.Global */
.output_html .vi { color: #19177C } /* Name.Variable.Instance */
.output_html .vm { color: #19177C } /* Name.Variable.Magic */
.output_html .il { color: #666 } /* Literal.Number.Integer.Long */</style><div class="highlight"><pre><span></span><span class="k">def</span><span class="w"> </span><span class="nf">string_distance</span><span class="p">(</span><span class="n">a</span><span class="p">,</span> <span class="n">b</span><span class="p">):</span>
    <span class="n">d</span> <span class="o">=</span> <span class="nb">abs</span><span class="p">(</span><span class="nb">len</span><span class="p">(</span><span class="n">a</span><span class="p">)</span> <span class="o">-</span> <span class="nb">len</span><span class="p">(</span><span class="n">b</span><span class="p">))</span>
    <span class="k">for</span> <span class="n">ca</span><span class="p">,</span> <span class="n">cb</span> <span class="ow">in</span> <span class="nb">zip</span><span class="p">(</span><span class="n">a</span><span class="p">,</span> <span class="n">b</span><span class="p">):</span>
        <span class="n">d</span> <span class="o">+=</span> <span class="nb">abs</span><span class="p">(</span><span class="nb">ord</span><span class="p">(</span><span class="n">ca</span><span class="p">)</span> <span class="o">-</span> <span class="nb">ord</span><span class="p">(</span><span class="n">cb</span><span class="p">))</span>
    <span class="k">return</span> <span class="n">d</span>
</pre></div>



### Equality and branch-distance landscapes

Let's change the first character of the valid code and compare the two fitness landscapes. Plain equality assigns the same score to every wrong character. The character distance changes as that character moves closer to the target, so the distance can improve even while the goal remains uncovered.



```python
magic_target = "kiwi42"
printable_range = range(32, 127)

naive_fitness_sweep = []
branch_distance_sweep = []
for code_point in printable_range:
    candidate_string = chr(code_point) + magic_target[1:]
    naive_fitness_sweep.append(0 if candidate_string == magic_target else 1)
    branch_distance_sweep.append(string_distance(candidate_string, magic_target))


```


```python
from sbst_visuals import plot_equality_landscape
plot_equality_landscape(printable_range, naive_fitness_sweep, branch_distance_sweep)

```



![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_167_0.png)



### Ticket coverage goals


Each instrumented condition gives rise to two goals, one for its true outcome and one for its false outcome.



```python
goals = [Goal(num, val) for num in range(num_conditions) for val in [True, False]]

condition_count = {x: 0 for x in range(num_conditions)}

len(goals)

```




    8




```python
for target in goals:
    print(target)

```

    Condition 0/True: (len(s) == 0)
    Condition 0/False: (len(s) == 0)
    Condition 1/True: (s[0] == '#')
    Condition 1/False: (s[0] == '#')
    Condition 2/True: (len(s) > 8)
    Condition 2/False: (len(s) > 8)
    Condition 3/True: (s == 'kiwi42')
    Condition 3/False: (s == 'kiwi42')


### Variable-length string representation


As in the CGI example, an individual is a variable-length list of characters. The `L` class lets the evaluator attach the `.distances` dictionary to each test.



```python
string_length = 12
eval_count = 0

def evaluate(individual):
    global distances_true, distances_false, eval_count
    distances_true =  {x: 1.0 for x in range(num_conditions)}
    distances_false = {x: 1.0 for x in range(num_conditions)}
    eval_count += 1

    check_ticket_instrumented(''.join(individual))

    individual.distances = {}
    for goal in goals:
        if goal.value:
            individual.distances[goal] = distances_true[goal.condition]
        else:
            individual.distances[goal] = distances_false[goal.condition]

```


```python
def get_random_individual():
    length = random.randint(0, string_length)
    individual = L(chr(random.randrange(32, 127)) for _ in range(length))
    return individual
```

### Character and length mutation



```python
def mutate(solution):
    P_mutate = 1 / len(solution) if solution else 0
    result = [c for c in solution if random.random() > P_mutate]
    for position in range(len(result)):
        if random.random() < P_mutate:
            # Shift by a small Gaussian step, wrapping around within printable ASCII (32..126)
            step = int(random.gauss(0, 10))
            result[position] = chr((ord(result[position]) - 32 + step) % 95 + 32)

    ALPHA = 0.1
    count = 1
    while random.random() < ALPHA ** count and len(result) < string_length:
        count += 1
        pos = random.randint(0, len(result))
        result.insert(pos, chr(random.randrange(32, 127)))

    mutated = L(result)
    return mutated
```


```python
def singlepoint_crossover(parent1, parent2):
    pos = random.randint(0, len(parent1))
    offspring1 = L(parent1[:pos] + parent2[pos:])
    offspring2 = L(parent2[:pos] + parent1[pos:])
    return (offspring1, offspring2)

crossover = singlepoint_crossover
P_xover = 0.7
```

## Unseeded MOSA


Let's run MOSA on the ticket validator. We use the same search loop as for triangle classification and CGI decoding. The test representation, mutation operator, and branch distances depend on the program under test.



```python
MAX_GEN = 60
POPULATION_SIZE = 25

archive, coverage_history = mosa(max_gen=MAX_GEN, population_size=POPULATION_SIZE, seed=1)

print(f"Covered {len(archive)} out of {len(goals)} goals")
for goal in goals:
    print(f"  {goal}: {'covered' if goal in archive else 'UNCOVERED'}")

```

    Covered 7 out of 8 goals
      Condition 0/True: (len(s) == 0): covered
      Condition 0/False: (len(s) == 0): covered
      Condition 1/True: (s[0] == '#'): covered
      Condition 1/False: (s[0] == '#'): covered
      Condition 2/True: (len(s) > 8): covered
      Condition 2/False: (len(s) > 8): covered
      Condition 3/True: (s == 'kiwi42'): UNCOVERED
      Condition 3/False: (s == 'kiwi42'): covered


### Baseline MOSA coverage



```python
from sbst_visuals import plot_baseline_coverage
plot_baseline_coverage(coverage_history, len(goals))

```



![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_183_0.png)



Let's follow coverage over this run of `POPULATION_SIZE * (1 + MAX_GEN)` test executions. MOSA covers seven goals early and leaves the magic-string goal uncovered. That flat part of the curve gives us an example of a coverage plateau.


## CodaMosa-style seeding


Plain MOSA covers seven ticket goals and leaves the equality with `kiwi42` uncovered. CodaMOSA uses a coverage plateau as a signal to ask a language model for a new test. It gives the model the function source and partial tests, then adds a generated call to the population. In our ticket example, the model proposes a candidate string for an uncovered condition. Seeded MOSA evaluates the string as an offspring.



```python
from sbst_visuals import plot_codamosa_workflow
plot_codamosa_workflow()

```



![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_187_0.png)



### Coverage and distance stagnation


A generation with no new witness counts toward the plateau, even if a test gets closer to an uncovered goal. After 15 consecutive generations without new coverage, seeded MOSA asks a provider for candidates for the goals that are still uncovered. It requests a candidate for each uncovered goal at most once per run.



```python
STAGNATION_N = 15

```


```python
def first_stagnation_point(coverage_history, n):
    best, best_at = coverage_history[0][1], 0
    for i, (_, covered) in enumerate(coverage_history):
        if covered > best:
            best, best_at = covered, i
        elif i - best_at >= n:
            return i
    return None

stagnation_point = first_stagnation_point(coverage_history, STAGNATION_N)
if stagnation_point is not None:
    print(f"Coverage plateau reaches {STAGNATION_N} generations at "
          f"{coverage_history[stagnation_point][0]} executions; a hook can run next")
print("Uncovered targets:", [str(g) for g in goals if g not in archive])

```

    Coverage plateau reaches 15 generations at 575 executions; a hook can run next
    Uncovered targets: ["Condition 3/True: (s == 'kiwi42')"]


A seed provider receives a list of uncovered goals and proposes candidate tests. MOSA evaluates the proposals in the next offspring batch and fills any remaining slots using its usual operators. The literal and model providers use the same insertion rule.



```python
def mosa_seed_batch(archive, asked, stagnant_for, seed_provider):
    detected = stagnant_for >= STAGNATION_N
    uncovered = [g for g in goals if g not in archive and g not in asked]
    if seed_provider is None or not detected or not uncovered:
        return [], detected, None
    trigger_at = eval_count
    seeds = [candidate for candidate in seed_provider(uncovered) if candidate is not None]
    asked.update(uncovered)
    return seeds, detected, trigger_at

```

### Recorded model replies


Let's set up the model used to propose test inputs. The notebook uses the same recorded replies for repeated runs so we can reproduce the coverage plots and run offline. Live requests take time and may incur costs.

The `llm_client` helper supports two modes. The [README](README.md) and [recording notes](data/llm/README.md) describe their settings.

- **Replay (`LLM_MODE=replay`, the default).** The client looks up the exact prompt in `data/llm/sbst-llm.json`. It raises `KeyError` when the recording is missing. This mode works offline with the recorded prompts.
- **Live (`LLM_MODE=live`, set before starting the kernel).** The client calls an OpenAI-compatible endpoint if `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` are set. Otherwise it uses the local `claude` CLI. It records new replies with the model, endpoint, temperature, prompt revision and time.

The recordings shipped with this notebook contain the replies only. The original model and settings are unknown. Holding the replies fixed lets us compare how the search varies across random seeds.



```python
from sbse_support import llm_client, extract_code

CACHE_FILE = "data/llm/sbst-llm.json"
ask_llm = llm_client(CACHE_FILE)

```

### Source and target in the model prompt


Let's build a prompt for an uncovered goal. The prompt includes the source of the function, the target condition and its desired outcome. It asks for a candidate input as a Python string literal. Each run uses the same prompt for a given goal, so replay can use the same recorded answer.



```python
def build_prompt(goal):
    target = "true" if goal.value else "false"
    condition = condition_sources[goal.condition]
    return f"""Here is a Python function:

{source}
I am generating test inputs for this function using search-based testing
(random mutation of strings), and the search has stagnated: it cannot find
an input that satisfies the following condition:

    {condition}

I need a value for the argument `s` (a string) that makes this condition
evaluate to {target}.

Reply with ONLY the Python string literal for `s`, wrapped in a single
```python code block, nothing else."""

```


```python
def parse_string_literal(code_text):
    try:
        return ast.literal_eval(code_text)
    except Exception:
        return code_text.strip().strip("\"'")

```

### Validation of model-generated seeds



```python
# The magic-string goal: the true outcome of `s == "kiwi42"`
goal = next(g for g in goals if g.value and "kiwi42" in condition_sources[g.condition])
prompt = build_prompt(goal)

```


```python
print(prompt)

```

    Here is a Python function:

    def check_ticket(s):
        if len(s) == 0:
            return -1  # empty ticket
        if s[0] == '#':
            return -2  # comment / disabled ticket
        if len(s) > 8:
            return -3  # ticket code too long
        if s == "kiwi42":
            return 100  # the one valid promo code
        return 0  # unknown code

    I am generating test inputs for this function using search-based testing
    (random mutation of strings), and the search has stagnated: it cannot find
    an input that satisfies the following condition:

        (s == 'kiwi42')

    I need a value for the argument `s` (a string) that makes this condition
    evaluate to true.

    Reply with ONLY the Python string literal for `s`, wrapped in a single
    ```python code block, nothing else.



```python
answer = ask_llm(prompt)
print("Raw answer:", answer)

suggestion = parse_string_literal(extract_code(answer))
print("Parsed suggestion:", repr(suggestion))
```

    Raw answer: ```python
    "kiwi42"
    ```

    Parsed suggestion: 'kiwi42'



```python
candidate = L(suggestion[:string_length])
evaluate(candidate)
print(f"Distance to goal: {goal.get_distance(candidate)}  (0 means covered)")
```

    Distance to goal: 0.0  (0 means covered)


### Seed insertion in the offspring population


Seeded MOSA puts the proposed seeds into the offspring population and uses the usual genetic operators to fill the remaining slots. It updates the archive with the evaluated offspring, then combines parents and offspring and applies the same survivor selection as plain MOSA.



```python
def generate_seeded_offspring(population, seeds, size):
    offspring_population = [L(seed[:]) for seed in seeds[:size]]
    for seed in offspring_population:
        evaluate(seed)
    remaining = size - len(offspring_population)
    offspring_population.extend(generate_offspring(population, remaining))
    return offspring_population

```

### Coverage and distance tracking


The trace records coverage and the best distance seen for each goal across all evaluated tests. It also records when MOSA asks for a seed. We can use these records to see when a request leads to new coverage.



```python
def record_mosa(trace, generation, archive, evaluated, detected=False,
                seeded=False, trigger_at=None):
    if trace is None:
        return
    distances = [min(goal.get_distance(test) for test in evaluated) for goal in goals]
    if generation > 0:
        previous = trace[-1]["goal_distances"]
        distances = [min(old, new) for old, new in zip(previous, distances)]
    trace.append({"generation": generation, "evaluations": eval_count,
                  "covered": [goal in archive for goal in goals],
                  "goal_distances": distances, "stagnation": detected,
                  "seeded": seeded, "trigger_at": trigger_at})

```

### MOSA with stagnation-triggered seeding


Seeded MOSA starts with the same initialisation and follows the same evolution loop as plain MOSA. A coverage plateau changes how it fills the offspring population. Seeds take the first slots in the batch, and crossover and mutation fill any remaining slots. MOSA then updates the archive, combines parents and offspring, and selects survivors.



```python
def seeded_mosa(max_gen, population_size, seed, seed_provider=None, *,
                trace=None, evaluation_budget=None):
    global eval_count
    random.seed(seed)
    eval_count = 0
    budget = mosa_budget(max_gen, population_size, evaluation_budget)
    archive = {}
    population = get_initial_population(archive, population_size)
    history = [(eval_count, len(archive))]
    asked, stagnant_for = set(), 0
    record_mosa(trace, 0, archive, population)

    for generation in range(1, max_gen + 1):
        remaining = budget - eval_count
        if remaining == 0:
            break
        seeds, detected, trigger_at = mosa_seed_batch(archive, asked, stagnant_for, seed_provider)
        offspring_population = generate_seeded_offspring(
            population, seeds, min(population_size, remaining))
        update_archive(archive, offspring_population)
        combined = population + offspring_population
        fronts = preference_sorting(combined, archive)
        population = mosa_survivors(fronts, archive, population_size)
        new_goal = len(archive) > history[-1][1]
        stagnant_for = 0 if new_goal or detected else stagnant_for + 1
        history.append((eval_count, len(archive)))
        record_mosa(trace, generation, archive, offspring_population, detected, bool(seeds), trigger_at)

    return archive, history

```

### The model seed provider


In the worked example we built a prompt, obtained a reply and checked the proposed string. The provider below packages the first two steps for MOSA. It asks for one string per supplied goal, parses the reply, and returns candidate tests for MOSA to evaluate.



```python
def llm_seed_provider(uncovered_goals):
    candidates = []
    for goal in uncovered_goals:
        answer = ask_llm(build_prompt(goal))
        value = parse_string_literal(extract_code(answer))
        if isinstance(value, str):
            candidates.append(L(value[:string_length]))
    return candidates

```

### Where the model seed changes coverage


Let's follow a single run with random seed 1. Both searches start from the same population. The chart marks when the plateau triggers a request and when the next generation records the new coverage. The distance curve includes all evaluated tests, even ones that MOSA discards. That shows whether a flat coverage count also means the search has stopped improving the distance.



```python
baseline_trace, llm_trace = [], []
_, traced_history = seeded_mosa(MAX_GEN, POPULATION_SIZE, 1, trace=baseline_trace)
assert traced_history == coverage_history
seeded_mosa(MAX_GEN, POPULATION_SIZE, 1, llm_seed_provider, trace=llm_trace);

```


```python
from sbst_visuals import plot_seed_timing
plot_seed_timing(baseline_trace, llm_trace, goals.index(goal))

```



![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_223_0.png)



Plain MOSA covers seven goals and stays there. The plateau triggers a request after 575 test executions. The model proposes `kiwi42`, and the archive contains a witness for all eight goals when MOSA records coverage at the end of the generation, after 600 executions. Let's check whether a simpler provider can propose the same input.


### String literals as seeds


Let's try a source-based baseline. For each requested goal, the provider parses the target comparison and takes its first string literal, if it has one. On the magic-string goal it copies `kiwi42` directly from the equality check. MOSA evaluates the literal as a test, just as it evaluates a model proposal. This baseline helps us see whether the model adds anything beyond finding the literal in this example.



```python
def literal_seed_provider(uncovered_goals):
    result = []
    for g in uncovered_goals:
        comparison = ast.parse(condition_sources[g.condition], mode="eval").body
        literal = next((node.value for node in ast.walk(comparison)
                        if isinstance(node, ast.Constant) and isinstance(node.value, str)), None)
        result.append(L(literal) if literal is not None else None)
    return result

```


```python
literal_seed, = literal_seed_provider([goal])
print(f"Literal seed: {''.join(literal_seed)!r}")
print(f"Model suggestion: {suggestion!r}")

```

    Literal seed: 'kiwi42'
    Model suggestion: 'kiwi42'


## Comparing seed providers on the same budget


Let's compare plain MOSA, literal seeding and LLM seeding across the same 30 random seeds. For each seed, all three configurations start from the same population. Replay keeps the model replies fixed, so the repetitions show how the search varies across seeds.


Every run uses 1,525 test executions, including initialisation and evaluations of seed inputs. Plain MOSA runs the same loop with no seed provider. Both seeded configurations use the same plateau trigger and insertion rule. They differ in how they propose a candidate for the uncovered goal.



```python
N_RUNS = 30
budget = POPULATION_SIZE * (1 + MAX_GEN)

```


```python
def run_repetitions(provider):
    coverage = []
    for seed in range(1, N_RUNS + 1):
        archive, history = seeded_mosa(MAX_GEN, POPULATION_SIZE, seed, seed_provider=provider)
        assert history[-1][0] == budget
        coverage.append(len(archive))
    return coverage

```


```python
providers = {
    "Plain MOSA": None,
    "Literal seeding": literal_seed_provider,
    "LLM seeding": llm_seed_provider,
}
configurations = {name: run_repetitions(provider) for name, provider in providers.items()}
for name, counts in configurations.items():
    print(f"{name}: {counts.count(len(goals))}/{len(counts)} runs cover all goals")

```

    Plain MOSA: 0/30 runs cover all goals
    Literal seeding: 30/30 runs cover all goals
    LLM seeding: 30/30 runs cover all goals


### Coverage success by configuration



```python
from importlib import reload
import sbst_visuals

reload(sbst_visuals).plot_seeding_success(configurations, len(goals), budget)

```


    
![png](assets/search-based-test-generation-part-2/search-based-test-generation-part-2_236_0.png)
    


Plain MOSA covers seven of the eight goals on all 30 seeds. Literal seeding and recorded LLM seeding both cover all eight goals on all 30. The two providers propose the same input, `kiwi42`. The gain in this example comes from introducing that source constant when coverage stalls.


    A coverage plateau tells MOSA when to try a different source of candidates. In this example, the model and the literal provider both find the same source constant.

CodaMosa also handles generated function calls and object or API sequences. Its integration has to translate those tests into the search representation, select the functions to target, and account for invalid replies and request latency.

Lemieux, C., Inala, J. P., Lahiri, S. K., and Sen, S. (2023),
[CodaMosa: Escaping Coverage Plateaus in Test Generation with Pre-trained Large Language Models](https://www.carolemieux.com/codamosa_icse23.pdf), ICSE.

