# Search-Based Test Generation - Part 1: From Inputs to Suites



```python
import ast
import inspect
import itertools
import numbers
import operator
import random
import sys
from contextlib import suppress
from functools import partial
from inspect import signature
from statistics import mean, median
from time import perf_counter

import astor
import matplotlib.pyplot as plt
import numpy as np
from IPython.utils import io

```

    Matplotlib is building the font cache; this may take a moment.



```python
from sbse_support import BudgetExhausted, compare, print_comparison, seed_everything
from sbst_visuals import (
    plot_approach_example,
    plot_branch_landscape,
    plot_condition_traces,
    plot_coverage_matrix,
    plot_instrumentation_pipeline,
    plot_mutation_comparison,
    plot_search_paths,
    plot_suite_baseline,
    plot_suite_comparison,
    plot_suite_fitness,
)

SUITE_REPETITIONS = 10
BLOAT_EXECUTION_CAP = 20_000
seed_everything()

```

## Test data generation

The problem we will consider in this chapter is the following: Given an entry point to a program (a function), we want to find values for the parameters of this function such that the execution of the function reaches a particular point in the program. In other words, we aim to find a test input to the program that covers a target statement. We will then generalise this problem to finding test inputs to cover _all_ statements in the program.

Assume we are aiming to test the following function under test:


```python
def test_me(x, y):
    if x == 2 * (y + 1):
        return True
    else:
        return False
```

The `test_me` function has two input parameters, `x`and `y`, and it returns `True` or `False` depending on how the parameters relate:


```python
test_me(10, 10)
```




    False




```python
test_me(22, 10)
```




    True



In order to address the test generation problem as a search problem, we need to decide on an encoding, and derive appropriate search operators. It is possible to use bitvectors like we did on previous problems; however, a simpler interpretation of the parameters of a function is a list of the actual parameters. That is, we encode a test input as a list of parameters; we will start by assuming that all parameters are numeric.

The representation for inputs of this function is lists of length two, one element for `x` and one for `y`. As numeric values in Python are unbounded, we need to decide on some finite bounds for these values, e.g.:

### Integer inputs and their neighbourhood



```python
MAX = 1000
MIN = -MAX
```

For generating inputs we can now uniformly sample in the range (MIN, MAX). The length of the vector shall be the number of parameters of the function under test. Rather than hard coding such a parameter, we can also make our approach generalise better by using inspection to determine how many parameters the function under test has:


```python
sig = signature(test_me)
num_parameters = len(sig.parameters)
num_parameters
```




    2



As usual, we will define the representation implicitly using a function that produces random instances.


```python
def get_random_test(rng=random):
    return [rng.randint(MIN, MAX) for _ in range(num_parameters)]

```


```python
get_random_test()
```




    [309, -772]



We need to define search operators matching this representation. To apply local search, we need to define the neighbourhood. For example, we could define one upper and one lower neighbour for each parameter:

- `x-1, y`
- `x+1, y`
- `x, y+1`
- `x, y-1`


```python
def get_neighbours(individual):
    neighbours = []
    for p in range(len(individual)): 
        if individual[p] > MIN:
            neighbour = individual[:]
            neighbour[p] = individual[p] - 1
            neighbours.append(neighbour)
        if individual[p] < MAX:
            neighbour = individual[:]
            neighbour[p] = individual[p] + 1
            neighbours.append(neighbour)
            
    return neighbours
```


```python
x = get_random_test()
x
```




    [-949, 518]




```python
get_neighbours(x)
```




    [[-950, 518], [-948, 518], [-949, 517], [-949, 519]]



Before we can apply search, we also need to define a fitness function.  Suppose that we are interested in covering the `True` branch of the if-condition in the `test_me()` function, i.e. `x == 2 * (y + 1)`.


```python
def test_me(x, y):
    if x == 2 * (y + 1):
        return True
    else:
        return False
```

How close is a given input tuple for this function from reaching the target (true) branch of `x == 2 * (y + 1)`?

Let's consider an arbitrary point in the search space, e.g. `(274, 153)`. The if-condition compares the following values:


```python
x = 274
y = 153
x, 2 * (y + 1)
```




    (274, 308)



In order to make the branch true, both values need to be the same. Thus, the more they differ, the further we are away from making the comparison true, and the less they differ, the closer we are from making the comparison true. Thus, we can quantify "how false" the comparison is by calculating the difference between `x` and `2 * (y + 1)`. Thus, we can calculate this distance as `abs(x - 2 * (y + 1))`:

### Branch distance for equality



```python
def calculate_distance(x, y):
    return abs(x - 2 * (y + 1))
```


```python
calculate_distance(274, 153)
```




    34



We can use this distance value as our fitness function, since we can nicely measure how close we are to an optimal solution. Note, however, that "better" doesn't mean "bigger" in this case; the smaller the distance the better. This is not a problem, since any algorithm that can maximise a value can also be made to minimise it instead.

For each value in the search space of integer tuples, this distance value defines the elevation in our search landscape. Since our example search space is two-dimensional, the search landscape is three-dimensional and we can plot it to see what it looks like:

### Branch-distance landscape



```python
plot_branch_landscape(calculate_distance)

```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_34_0.png)
    


The optimal values, i.e. those that make the if-condition true, have fitness value 0 and can be clearly seen at the bottom of the plot. The further away from the optimal values, the higher elevated the points in the search space.

This distance can serve as our fitness function if we aim to cover the true branch of the program in our example:

### Fitness for the target branch



```python
def get_branch_fitness(individual):
    return calculate_distance(*individual)

```

We can now use any local search algorithm we have defined previously, with only one modification: In the prior examples where we applied local search we were always maximising fitness values; now we are minimising, so a hillclimber, for example, should only move to neighbours with _smaller_ fitness values:


```python
max_steps = 10000
fitness_values = []
```

Let's use a steepest descent hillclimber (it moves to the neighbour with the _smallest_ distance). Every fitness evaluation, including the initial one and restarts, counts towards `max_steps`:


```python
def evaluate_neighbours(current, remaining):
    candidates = get_neighbours(current)[:remaining]
    neighbours = [(test, get_branch_fitness(test)) for test in candidates]
    best, distance = min(neighbours, key=lambda pair: pair[1])
    return best, distance, len(neighbours)
```


```python
def restart_hillclimbing(best_fitness):
    candidate = get_random_test()
    fitness = get_branch_fitness(candidate)
    fitness_values.append(min(best_fitness, fitness))
    return candidate, fitness

```


```python
def hillclimbing(start=None):
    current = get_random_test() if start is None else list(start)
    fitness = get_branch_fitness(current)
    best, best_fitness = current[:], fitness
    fitness_values.append(best_fitness)
    print(f"Starting at fitness {best_fitness}: {best}")

    step = 1
    while step < max_steps and best_fitness > 0:
        neighbour, distance, count = evaluate_neighbours(current, max_steps - step)
        step += count
        fitness_values.extend([min(best_fitness, distance)] * count)

        if distance < fitness:
            current, fitness = neighbour, distance
        elif step < max_steps:
            current, fitness = restart_hillclimbing(best_fitness)
            step += 1
        if fitness < best_fitness:
            best, best_fitness = current[:], fitness

    print(f"Solution fitness after {step} fitness evaluations: {best_fitness}: {best}")
    return best
```

### Hill climbing and input range


Run the same steepest-descent hillclimber with a cap of 10,000 fitness evaluations. In the small domain each parameter ranges from −1,000 to 1,000, and the search starts at `[800, -600]`. In the signed 32-bit domain the starting coordinates are a million times farther from zero. The initial evaluation and every neighbour evaluation use the budget.



```python
def run_branch_search(algorithm, start, bounds):
    global MIN, MAX, get_branch_fitness, fitness_values
    saved_problem = MIN, MAX, get_branch_fitness, fitness_values
    path = []
    best_distances = []

    def record_fitness(candidate):
        distance = calculate_distance(*candidate)
        if not best_distances or distance < best_distances[-1]:
            path.append(candidate[:])
        best_distances.append(min(distance, best_distances[-1]) if best_distances else distance)
        return distance

    try:
        MIN, MAX = bounds
        get_branch_fitness = record_fitness
        fitness_values = []
        with io.capture_output():
            solution = algorithm(start)
    finally:
        MIN, MAX, get_branch_fitness, fitness_values = saved_problem

    return {"solution": solution, "path": path, "fitness": best_distances}
```


```python
def print_search_result(label, run):
    fitness = run["fitness"]
    print(f"{label}: distance {fitness[0]:,} → {fitness[-1]:,} "
          f"after {len(fitness):,} evaluations")
```


```python
small_bounds = (-1_000, 1_000)
small_start = [800, -600]
wide_bounds = (-2**31, 2**31 - 1)
wide_start = [800_000_000, -600_000_000]

small_hillclimb = run_branch_search(hillclimbing, small_start, small_bounds)
wide_hillclimb = run_branch_search(hillclimbing, wide_start, wide_bounds)
print_search_result("Small domain", small_hillclimb)
print_search_result("32-bit domain", wide_hillclimb)

```

    Small domain: distance 1,998 → 0 after 3,997 evaluations
    32-bit domain: distance 1,999,999,998 → 1,999,994,999 after 10,000 evaluations



```python
def plot_hillclimbing_progress(small, wide):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    titles = ('Inputs from −1,000 to 1,000', 'Signed 32-bit inputs')
    for ax, run, title in zip(axes, (small, wide), titles):
        fitness = run['fitness']
        ax.step(np.arange(1, len(fitness) + 1), fitness, where='post', color='#dc2626')
        ax.scatter(len(fitness), fitness[-1], color='#dc2626', zorder=3, clip_on=False)
        ax.set(title=title, xlabel='Fitness evaluations', ylim=(0, fitness[0] * 1.05))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-4, 4), useOffset=False)
    axes[0].set_ylabel('Best branch distance')
    fig.tight_layout()
    plt.show()
```


```python
plot_hillclimbing_progress(small_hillclimb, wide_hillclimb)
```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_51_0.png)
    


The hillclimber covers the target in the small domain. In the 32-bit run it improves throughout the budget but barely changes its distance on the scale of the starting value. One unit move changes the distance by at most 2, and an interior step compares four neighbours. Starting far from the target therefore makes unit moves expensive even on this simple landscape.


## Alternating Variable Method

AVM changes two parts of the hillclimber. It explores one parameter at a time and, once it finds an improving direction, takes increasingly large steps along that coordinate. A step that would leave the input domain is clamped to the boundary. All evaluated probes and pattern steps count against the same budget.


### Pattern search



```python
def pattern_search(individual, parameter, direction, fitness):
    old_value = individual[parameter]
    new_value = min(MAX, max(MIN, old_value + direction))  # stay inside the input domain
    if fitness == 0 or new_value == old_value or len(fitness_values) >= max_steps:
        return fitness

    individual[parameter] = new_value
    new_fitness = get_branch_fitness(individual)
    outcome = "accepted" if new_fitness < fitness else "rejected"
    print(f"{new_value - old_value:+d} to {new_value}: distance {new_fitness} ({outcome})")
    if new_fitness < fitness:
        fitness_values.append(new_fitness)
        return pattern_search(individual, parameter, 2 * direction, new_fitness)
    else:
        # Undo a move that did not improve fitness.
        fitness_values.append(fitness)
        individual[parameter] = old_value
        return fitness
```

With `y = 10`, the target is `x = 22`. Starting at `x = 0`, steps of +1, +2, +4 and +8 reduce the distance from 22 to 7. The next step, +16, tries `x = 31` and increases the distance to 9, so the search returns to `x = 15`. AVM can then probe again with a unit step from there.



```python
pattern_input = [0, 10]
initial_distance = get_branch_fitness(pattern_input)
fitness_values = [initial_distance]
print(f"Start at {pattern_input}: distance {initial_distance}")
distance_after_pattern = pattern_search(pattern_input, 0, 1, initial_distance)
print(f"Keep {pattern_input}: distance {distance_after_pattern}")

```

    Start at [0, 10]: distance 22
    +1 to 1: distance 21 (accepted)
    +2 to 3: distance 19 (accepted)
    +4 to 7: distance 15 (accepted)
    +8 to 15: distance 7 (accepted)
    +16 to 31: distance 9 (rejected)
    Keep [15, 10]: distance 7


The AVM algorithm applies the pattern search as follows:
1. Start with the first parameter
2. Probe the neighbourhood of the parameter to find the direction of the search
3. Apply pattern search in that direction
4. Repeat probing + pattern search until no more improvement can be made
5. Move to the next parameter, and go to step 2

Like a regular hillclimber, the search may get stuck in local optima and needs to use random restarts. The algorithm is stuck if it probed all parameters in sequence and none of the parameters allowed a move that improved fitness. A restart point is compared with the best input found so far, like any other evaluated input, and the search reports how many restarts it used. The budget is checked before every evaluation, so a single sweep cannot overrun it.

### Exploratory moves



```python
def probe_and_search(individual, parameter, fitness):
    new_parameters = individual[:]
    for direction in [1, -1]:
        if len(fitness_values) >= max_steps:
            break
        # Probe a single step (clamped to the input domain)
        value = min(MAX, max(MIN, individual[parameter] + direction))
        if value == individual[parameter]:
            continue
        new_parameters[parameter] = value
        print(f"Trying {direction:+d} at fitness {fitness}: {new_parameters}")
        new_fitness = get_branch_fitness(new_parameters)
        if new_fitness < fitness:
            fitness_values.append(new_fitness)
            new_fitness = pattern_search(new_parameters, parameter, 2 * direction, new_fitness)
            return new_parameters, new_fitness
        fitness_values.append(fitness)
        new_parameters[parameter] = individual[parameter]

    return new_parameters, fitness
```


```python
def avm_sweep(current, fitness):
    changed = False
    parameter = 0
    while parameter < len(current) and len(fitness_values) < max_steps and fitness > 0:
        print(f"Current parameter: {parameter}")
        new_parameters, new_fitness = probe_and_search(current, parameter, fitness)
        if current == new_parameters:
            parameter += 1
        else:
            current, fitness = new_parameters, new_fitness
            changed = True
    return current, fitness, changed
```


```python
def avm_restart(restart_number):
    candidate = get_random_test()
    fitness = get_branch_fitness(candidate)
    fitness_values.append(fitness)
    print(f"Restart {restart_number} at fitness {fitness}: {candidate}")
    return candidate, fitness
```


```python
def avm(start=None):
    current = get_random_test() if start is None else list(start)
    fitness = get_branch_fitness(current)
    best, best_fitness = current[:], fitness
    fitness_values.append(best_fitness)
    print(f"Starting at fitness {best_fitness}: {current}")

    restarts, changed = 0, True
    while len(fitness_values) < max_steps and best_fitness > 0:
        if not changed:
            restarts += 1
            current, fitness = avm_restart(restarts)
            if fitness < best_fitness:
                best, best_fitness = current[:], fitness

        current, fitness, changed = avm_sweep(current, fitness)
        if fitness < best_fitness:
            best, best_fitness = current[:], fitness

    print(f"Solution fitness {best_fitness} after {len(fitness_values)} evaluations "
          f"and {restarts} restarts: {best}")
    return best
```

### Local search trajectories


First run AVM from the same start as the small-domain hillclimber. The contour plot marks inputs that set a new best distance when evaluated. The progress plot counts every evaluation, including rejected probes.

AVM decreases `x` until it hits the lower bound. It then searches `y`, reaching the target at `[-1000, -501]`.



```python
small_avm = run_branch_search(avm, small_start, small_bounds)
print_search_result("AVM", small_avm)
matched_search = {"Hill climbing": small_hillclimb, "AVM": small_avm}

```

    AVM: distance 1,998 → 0 after 31 evaluations



```python
plot_search_paths(matched_search, small_start)

```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_68_0.png)
    


### Local search in the 32-bit domain


Now give AVM the hillclimber's 32-bit starting input, bounds and 10,000-evaluation cap. The horizontal axis uses a log scale to show AVM's early steps and the full hillclimbing run in the same figure. The vertical scale shows both the large reductions early in the run and the last few units of distance.



```python
wide_avm = run_branch_search(avm, wide_start, wide_bounds)
print_search_result("Hill climbing", wide_hillclimb)
print_search_result("AVM", wide_avm)
print(f"AVM reaches the target at {wide_avm['solution']}.")

```

    Hill climbing: distance 1,999,999,998 → 1,999,994,999 after 10,000 evaluations
    AVM: distance 1,999,999,998 → 0 after 193 evaluations
    AVM reaches the target at [-1199999998, -600000000].



```python
def plot_wide_search_progress(hillclimb, avm_run):
    fig, ax = plt.subplots(figsize=(8, 4))
    traces = (('Hill climbing', hillclimb, '#dc2626'), ('AVM', avm_run, '#1d4ed8'))
    for name, run, color in traces:
        fitness = run['fitness']
        evaluations = np.arange(1, len(fitness) + 1)
        ax.step(evaluations, fitness, where='post', color=color, label=name)
        ax.scatter(evaluations[-1], fitness[-1], color=color, zorder=3)
    ax.set(xscale='log', xlabel='Fitness evaluations (log scale)',
           ylabel='Best branch distance', title='Search progress in the signed 32-bit domain')
    ax.set_yscale('symlog', linthresh=1)
    ax.set_ylim(-0.2, 2 * hillclimb['fitness'][0])
    ax.legend()
    fig.tight_layout()
    plt.show()
```


```python
plot_wide_search_progress(wide_hillclimb, wide_avm)
```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_73_0.png)
    


Each accepted pattern step doubles the size of the next trial. The branch distance drops in large jumps while the direction keeps improving it. When a jump stops helping, unit probes let AVM refine the solution. The two searches use the same starting point and objective, so the figure shows what changing the moves buys on this example.


## Program Instrumentation

Deriving fitness functions by hand is not quite so easy in general. For `test_me` we wrote down an equation that mirrors the condition `x == 2 * (y + 1)`, but for larger programs essentially we would need to reproduce the entire program logic again in a function, which certainly does not help generalising to other programs. For example, consider how the fitness function would look like if the comparison was not made on the input parameters, but on values derived through computation within the function under test. Ideally, what we would want is to be able to pick a point in the program and come up with a fitness function automatically that describes how close we are to reaching this point.

There are two central ideas in order to achieve this:

- First, rather than trying to guess how close a program inputs gets to a target statement, we simply _run_ the program with the input and observe how close it actually gets.

- Second, during the execution we keep track of distance estimates like the one we calculated for the `test_me` function whenever we come across conditional statements.

In order to observe what an execution does, we need to *instrument* the program: We add new code immediately before or after the branching condition to keep track of the values observed and calculate the distance using these values.

### Runtime operands and branch distance


The pipeline below links the transformation to one concrete execution. For `(274, 153)`, the operands are 274 and 308: the original equality is false, the distance towards true is 34, and that distance is the search objective. The transformation must evaluate each operand once and return the original comparison outcome.



```python
plot_instrumentation_pipeline()

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_81_0.png)



Let's first consider what is done here conceptually. We first define a global variable in which we will store the distance, so that we can access it after the execution:


```python
distance = 0
```

Now the instrumented version just has to update the global variable immediately before executing the branching condition:

### Manual branch instrumentation



```python
def test_me_instrumented(x, y):
    global distance
    distance = abs(x - 2 * (y + 1))
    if x == 2 * (y + 1):
        return True
    else:
        return False
```

Let's try this out for a couple of example values:


```python
test_me_instrumented(0, 0)
distance
```




    2




```python
test_me_instrumented(22, 10)
distance
```




    0



Using this instrumented version of `test_me()`, we can define a fitness function which simply calculates the distance for the condition being true:


```python
def get_fitness(individual):
    global distance
    test_me_instrumented(*individual)
    fitness = distance
    return fitness
```

Let's try this on some example inputs:


```python
get_fitness([0, 0])
```




    2



When we have reached the target branch, the distance will be 0:


```python
get_fitness([22, 10])
```




    0



When implementing the instrumentation, we need to consider that the branching condition may have side-effects. For example, suppose that the branching condition were `x == 2 * foo(y)`, where `foo()` is a function that takes an integer as input. Naively instrumenting would lead to the following code:

```
    distance = abs(x - 2 * foo(y))
	if x == 2 * foo(y):
	...
```

Thus, the instrumentation would lead to `foo()` being executed *twice*. Suppose `foo()` changes the state of the system (e.g., by printing something, accessing the file system, changing some state variables, etc.), then clearly invoking `foo()` a second time is a bad idea. One way to overcome this problem is to _transform_ the conditions, rather than _adding_ tracing calls. For example, one can create temporary variables that hold the values necessary for the distance calculation and then use these in the branching condition:

```
	tmp1 = x
	tmp2 = 2 * foo(y)
	distance = compute_distance(tmp1, tmp2)
	if tmp1 == tmp2:
	...
```

### Operand evaluation and side effects



```python
def evaluate_equals(op1, op2):
    global distance
    distance = abs(op1 - op2)
    if distance == 0:
        return True
    else:
        return False
```

Now the aim would be to transform the program automatically such that it looks like so:


```python
def test_me_instrumented(x, y):
    tmp1 = x
    tmp2 = 2 * (y + 1)    
    if evaluate_equals(tmp1, tmp2):
        return True
    else:
        return False
```

Replacing comparisons automatically is actually quite easy in Python, using the abstract syntax tree (AST) of the program. In the AST, a comparison will typically be a tree node with an operator attribute and two children for the left-hand and right-hand operators. To replace such comparisons with a call to `evaluate_equals()` one simply needs to replace the comparison node in the AST with a function call node, and this is what the `BranchTransformer` class does using a NodeTransformer from Python's `ast` module:

### AST transformation of comparisons



```python
class BranchTransformer(ast.NodeTransformer):

    def visit_FunctionDef(self, node):
        node.name = node.name + "_instrumented"
        return self.generic_visit(node)

    def visit_Compare(self, node):
        # This first version only handles a single equality comparison
        if len(node.ops) != 1 or not isinstance(node.ops[0], ast.Eq):
            return node

        return ast.Call(func=ast.Name("evaluate_equals", ast.Load()),
                        args=[node.left,
                              node.comparators[0]],
                        keywords=[])
```

The `BranchTransformer` parses a target Python program using the built-in parser `ast.parse()`, which returns the AST. Python provides an API to traverse and modify this AST. To replace the comparison with a function call we use an `ast.NodeTransformer`, which uses the visitor pattern where there is one `visit_*` function for each type of node in the AST. As we are interested in replacing comparisons, we override `visit_Compare`, where instead of the original comparison node we return a new node of type `ast.Call`, which is a function call node. The first parameter of this node is the name of the function `evaluate_equals`, and the arguments are the two operands that our `evaluate_equals` function expects.

You will notice that we also override `visit_FunctionDef`; this is just to change the name of the method by appending `_instrumented`, so that we can continue to use the original function together with the instrumented one.

The following code parses the source code of the `test_me()` function to an AST, then transforms it, and prints it out again (using the `to_source()` function from the `astor` library):

### Instrumented function



```python
source = inspect.getsource(test_me)
node = ast.parse(source)
BranchTransformer().visit(node)

# Make sure the line numbers are ok before printing
node = ast.fix_missing_locations(node)
print(astor.to_source(node))
```

    def test_me_instrumented(x, y):
        if evaluate_equals(x, 2 * (y + 1)):
            return True
        else:
            return False
    


To calculate a fitness value with the instrumented version, we need to compile the instrumented AST again, which is done using Python's `compile()` function. We then need to make the compiled function accessible, for which we first retrieve the current module from `sys.modules`, and then add the compiled code of the instrumented function to the list of functions of the current module using `exec`. After this, the `test_me_instrumented()` function can be accessed.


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
create_instrumented_function(test_me)
```


```python
test_me_instrumented(0, 0)
```




    False




```python
distance
```




    2




```python
test_me_instrumented(22, 10)
```




    True




```python
distance
```




    0



The estimate for any relational comparison of two values is defined in terms of the _branch distance_. Our `evaluate_equals` function indeed implements the branch distance function for an equality comparison. To generalise this we need similar estimates for other types of relational comparisons. Furthermore, we also have to consider the distance to such conditions evaluating to false, not just to true. Thus, each if-condition actually has two distance estimates, one to estimate how close it is to being true, and one how close it is to being false. If the condition is true, then the true distance is 0; if the condition is false, then the false distance is 0. That is, in a comparison `a == b`, if `a` is smaller than `b`, then the false distance is `0` by definition.

This is how we calculate the distance to making a predicate true, if it currently evaluates to false (every value below is positive in that situation):
- a == b: abs(a - b)
- a != b: 1
- a < b: a - b + 1
- a <= b: a - b
- a > b: b - a + 1
- a >= b: b - a

This is how we calculate the distance to making a predicate false, if it currently evaluates to true:

- a == b: 1
- a != b: abs(a - b)
- a < b: b - a
- a <= b: b - a + 1
- a > b: a - b
- a >= b: a - b + 1

Note that several of the calculations add a constant `1`. The reason for this is quite simple: Suppose we want to have `a < b` evaluate to true, and let `a = 27` and `b = 27`. The condition is not true, but simply taking the difference would give us a result of `0`. To avoid this, we have to add a constant value. It is not important whether this value is `1` -- any positive constant works.

We generalise our `evaluate_equals` function to an `evaluate_condition` function that takes the operator as an additional parameter, and then implements the above table. In contrast to the previous `evaluate_equals`, we will now calculate both, the true and the false distance:


```python
def evaluate_condition(op, lhs, rhs):
    distance_true = 0
    distance_false = 0
    if op == "Eq":
        if lhs == rhs:
            distance_false = 1
        else:
            distance_true = abs(lhs - rhs)

    # ... code for other types of conditions

    if distance_true == 0:
        return True
    else:
        return False
```

Let's consider a slightly larger function under test. We will use the well-known triangle example, originating in Glenford Myers's classic book _The Art of Software Testing_.

### Triangle classification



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

The function takes as input the length of the three sides of a triangle, and returns a number representing the type of triangle:


```python
triangle(4,4,4)
```




    1



Adapting our representation is easy, we just need to correctly set the number of parameters:


```python
sig = signature(triangle)
num_parameters = len(sig.parameters)
num_parameters
```




    3



For the `triangle` function, however, we have multiple if-conditions; we have to add instrumentation to each of these using `evaluate_condition`. We also need to generalise from our global `distance` variable, since we now have two distance values per branch, and potentially multiple branches. Furthermore, a condition might be executed multiple times within a single execution (e.g., if it is in a loop), so rather than storing all values, we will only keep the _minimum_ value observed for each condition:


```python
distances_true = {}
distances_false = {}
condition_count = {}

```


```python
def update_maps(condition_num, d_true, d_false):
    condition_count[condition_num] = condition_count.get(condition_num, 0) + 1
    distances_true[condition_num] = min(distances_true.get(condition_num, 1.0), d_true)
    distances_false[condition_num] = min(distances_false.get(condition_num, 1.0), d_false)

```

Now we need to finish implementing the `evaluate_condition` function. We add yet another parameter to denote the ID of the branch we are instrumenting, and implement all six relational operators from the table above.

Two design decisions keep the instrumented program faithful to the original:

- The outcome is always decided by the *original* comparison of the original operands. The distances only add guidance; they never change which branch is taken.
- Distances are defined for numbers and for pairs of single characters (compared by their code points, which Part 2 needs for strings). For any other operand types, such as multi-character strings or lists, we keep the outcome and record only a flat distance of 0 or 1, which gives no gradient.


```python
COMPARISONS = {"Eq": operator.eq, "NotEq": operator.ne,
               "Lt": operator.lt, "LtE": operator.le,
               "Gt": operator.gt, "GtE": operator.ge}
```


```python
def condition_distances(op, lhs, rhs, outcome):
    if not (isinstance(lhs, numbers.Real) and isinstance(rhs, numbers.Real)):
        # Unsupported operand types: keep the outcome, but provide no gradient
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

    # Single characters are compared by their code points
    if isinstance(lhs, str) and isinstance(rhs, str) and len(lhs) == 1 and len(rhs) == 1:
        lhs, rhs = ord(lhs), ord(rhs)

    distance_true, distance_false = condition_distances(op, lhs, rhs, outcome)
    update_maps(num, normalise(distance_true), normalise(distance_false))
    return outcome
```

We need to normalise branch distances since different comparisons will be on different scales, and this would bias the search. We use the simple normalisation $x / (1 + x)$, which maps every non-negative distance into $[0, 1)$ and preserves its order:


```python
def normalise(x):
    return x / (1.0 + x)
```

We also need to extend our instrumentation function to take care of all comparisons, and not just equality comparisons:

Teaching subset: one comparison operator per AST comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`), with distances for numbers and single characters; other operand types keep their outcome with a flat 0/1 distance. Identity (`is`) and membership (`in`) tests retain their behaviour but are not distance-instrumented. Chained comparisons such as `0 < x < 10` are rejected with a `NotImplementedError`: rewrite a chain as separate comparisons joined by `and`, which retains short-circuit evaluation. These condition-outcome goals are not a general treatment of Python branch coverage.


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
        if isinstance(node.ops[0], (ast.Is, ast.IsNot, ast.In, ast.NotIn)):
            return node  # preserve semantics, but do not define a distance goal
        condition = self.condition_num
        self.condition_num += 1
        # evaluate_condition keeps the original outcome; distances cover numbers and single characters
        call = ast.Call(func=ast.Name(id="evaluate_condition", ctx=ast.Load()),
                        args=[ast.Constant(condition), ast.Constant(type(node.ops[0]).__name__),
                              node.left, node.comparators[0]], keywords=[])
        return ast.copy_location(call, node)
```

We can now take a look at the instrumented version of `triangle`:


```python
source = inspect.getsource(triangle)
node = ast.parse(source)
transformer = BranchTransformer()
transformer.visit(node)

# Make sure the line numbers are ok before printing
node = ast.fix_missing_locations(node)
num_branches = transformer.condition_num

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
    


To define an executable version of the instrumented triangle function, we can use our `create_instrumented_function` function again:


```python
create_instrumented_function(triangle)
```


```python
triangle_instrumented(4, 4, 4)
```




    1




```python
distances_true
```




    {0: 0.8, 1: 0.8, 2: 0.8, 3: 0.8, 4: 0.8, 5: 0.8, 6: 0.0, 7: 0.0}




```python
distances_false
```




    {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.5, 7: 0.5}



### Instrumentation equivalence


Instrumentation must not change what the program does. A simple differential check runs the original and the instrumented function on the same inputs and compares their results. We check `triangle` on a small domain, and a function that exercises all six operators as well as single-character and multi-character string comparisons:



```python
def comparisons(x, y, s):
    return [x == y, x != y, x < y, x <= y, x > y, x >= y, s == "ab", s[:1] < "m", s in ["a", "b"]]

create_instrumented_function(comparisons)

small_domain = range(-3, 4)
triangle_inputs = list(itertools.product(small_domain, repeat=3))
triangle_mismatches = [t for t in triangle_inputs if triangle(*t) != triangle_instrumented(*t)]

comparison_inputs = list(itertools.product(small_domain, small_domain, ["", "a", "ab", "zz"]))
comparison_mismatches = [t for t in comparison_inputs if comparisons(*t) != comparisons_instrumented(*t)]

print(f"triangle: {len(triangle_inputs)} inputs, {len(triangle_mismatches)} mismatches")
print(f"comparisons: {len(comparison_inputs)} inputs, {len(comparison_mismatches)} mismatches")
```

    triangle: 343 inputs, 0 mismatches
    comparisons: 196 inputs, 0 mismatches


Both checks report no mismatches on these inputs. A differential check on a small domain is evidence, not a proof: it cannot exclude differences on untested inputs. The design of the instrumentation complements it: each operand is evaluated exactly once, as in the original (so side effects in operands also happen once), and `evaluate_condition` returns the outcome of the original comparison.

The branch distance functions above are defined only for atomic comparisons. However, in the `triangle` program all of the atomic comparisons are part of larger predicates, joined together by `and` and `or` connectors. 

For conjunctions the branch distance is defined such that the distance to make `A and B` true equals the sum of the branch distances for `A` and `B`, as both of the two conditions would need to be true. The distance to make `A and B` false is the minimum of their false distances, because one false operand suffices. Similarly, the branch distance to make `A or B` true would be the _minimum_ of the two branch distances of `A` and `B`, as it suffices if one of the two conditions is true to make the entire expression true (and the false distance would be the sum of false distances of the conditions). For a negation `not A`, we can simply switch from the true distance to the false distance, or vice versa. Since predicates can consist of nested conditions, one would need to recursively calculate the branch distance.


These rules describe predicate distances when the required operands are available. Our transformer preserves Python's short-circuit evaluation: it does not run skipped operands to obtain their distances. Instead, it records the atomic comparisons actually evaluated. The target-specific fitness below sums their normalised distances and uses 1 for an unreached comparison. This is a teaching approximation, rather than a recursive implementation of all compound-predicate rules.


### Short-circuit execution and target fitness


Assume we want to find an input that covers the third if-condition, i.e., it produces a triangle where all sides have equal length. Considering the instrumented version of the triangle function we printed above, in order for this if-condition to evaluate to true we require conditions 0, 1, 2, 3, 4, and 5 to evaluate to false, and 6 and 7 to evaluate to true. Thus, the fitness function for this branch would be the sum of false distances for branches 0-5, and true distances for branches 6 and 7.


```python
def get_fitness(x):
    # Reset any distance values from previous executions
    global distances_true, distances_false
    distances_true  = {x: 1.0 for x in range(num_branches)}
    distances_false = {x: 1.0 for x in range(num_branches)}

    condition_count.clear()

    # Run the function under test
    triangle_instrumented(*x)

    # Sum up branch distances for our specific target branch
    fitness = 0.0
    for branch in [6, 7]:
        fitness += distances_true[branch]

    for branch in [0, 1, 2, 3, 4, 5]:
        fitness += distances_false[branch]

    return fitness
```


```python
triangle_conditions = []
class ConditionCollector(ast.NodeVisitor):
    def visit_Compare(self, node):
        triangle_conditions.append(ast.unparse(node))
ConditionCollector().visit(ast.parse(inspect.getsource(triangle)))
trace_examples = []
for example in ([0, 4, 5], [3, 4, 5], [4, 4, 4]):
    score = get_fitness(example)
    reached = [i for i in range(num_branches) if distances_true[i] < 1 or distances_false[i] < 1]
    trace_examples.append((example, score, distances_true.copy(), distances_false.copy(), reached))
assert trace_examples[-1][1] == 0
assert 1 not in trace_examples[0][-1]  # the first true operand short-circuits the or


```


```python
plot_condition_traces(triangle_conditions, trace_examples)

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_153_0.png)



### Approach level and branch distance


Consider `if x > 0: if y == 42: return True`. For a negative x, the inner comparison is not evaluated at all. An approach-level objective first rewards crossing the outer guard, then guides y towards 42. In this small nested example, use one outstanding enclosing guard plus its normalised distance until the inner comparison is reached; then use the inner comparison's distance alone. This is a worked example, not a general control-dependence implementation.



```python
def nested_target(x, y):
    if x > 0:
        if y == 42:
            return True
    return False

def nested_guidance(x, y):
    if x <= 0:
        return 1 + normalise(1 - x)
    return normalise(abs(y - 42))

nested_inputs = [(-10, 0), (-1, 0), (1, 0), (1, 40), (1, 42)]
assert all((nested_guidance(*t) == 0) == nested_target(*t) for t in nested_inputs)


```


```python
plot_approach_example(nested_inputs, [nested_guidance(*t) for t in nested_inputs])

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_157_0.png)



The worked approach-level example above separates an unreached target from a reached comparison whose outcome is wrong. For larger programs, constructing this guidance requires control-dependence analysis; that machinery is beyond this implementation. The manually selected sum for `triangle` can contain plateaus because unreached comparisons keep their default contribution of 1.

Wegener, J., Baresel, A., & Sthamer, H. (2001). Evolutionary test environment for automatic structural testing. Information and software technology, 43(14), 841–854.


Besides the local search algorithms, we can also use evolutionary search in order to find solutions to our test generation problem. We therefore need to define the usual search operators:

### Genetic search with Gaussian mutation



```python
def fitness_key(scored):
    return scored[1]


def tournament_selection(population, size, key):
    tournament = random.sample(population, size)
    return min(tournament, key=key)[0]

```


```python
def elitism(population, key, size=2):
    return sorted(population, key=key)[:size]

```


```python
def gaussian_step(value, rng, sigma):
    return min(MAX, max(MIN, int(rng.gauss(value, sigma))))


def gaussian_mutation(test, rng=random, *, sigma=20):
    mutant = test[:]
    for position, value in enumerate(test):
        if rng.random() < 1 / len(test):
            mutant[position] = gaussian_step(value, rng, sigma)
    return mutant

```


```python
def singlepoint_crossover(parent1, parent2):
    pos = random.randint(0, len(parent1))
    offspring1 = parent1[:pos] + parent2[pos:]
    offspring2 = parent2[:pos] + parent1[pos:]
    return (offspring1, offspring2)
```


```python
P_xover = 0.7

```


```python
def evolve_population(population, evaluate, crossover, mutate, tournament_size, key):
    next_population = elitism(population, key)
    while len(next_population) < len(population):
        parents = [tournament_selection(population, tournament_size, key) for _ in range(2)]
        children = crossover(*parents) if random.random() < P_xover else parents
        for child in children[:len(population) - len(next_population)]:
            offspring = mutate(child)
            next_population.append((offspring, evaluate(offspring)))
    return next_population

```


```python
def input_ga(mutate, seed):
    random.seed(seed)
    tests = [get_random_test() for _ in range(20)]
    population = [(test, get_fitness(test)) for test in tests]
    history = [min(score for _, score in population)]
    for _ in range(100):
        population = evolve_population(population, get_fitness, singlepoint_crossover,
                                       mutate, tournament_size=3, key=fitness_key)
        history.append(min(score for _, score in population))
    return min(population, key=fitness_key)[0], history

```

Gaussian mutation changes each parameter by a step with standard deviation 20. In a wide input range it can take many steps to make all three sides equal. The trace shows one run on the equilateral-triangle target.


### Equilateral search with Gaussian steps



```python
mutation_bounds = (-100_000, 100_000)
MIN, MAX = mutation_bounds
gaussian_best, gaussian_history = input_ga(gaussian_mutation, seed=0)
print(f"Branch distance: {gaussian_history[0]:.4f} → {gaussian_history[-1]:.4f}")
print(f"Best input: {gaussian_best} → {triangle(*gaussian_best)} (1 means equilateral)")

```

    Branch distance: 1.9999 → 1.0000
    Best input: [85593, 85593, 57835] → 2 (1 means equilateral)



```python
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.step(range(len(gaussian_history)), gaussian_history, where="post")
ax.set(xlabel="Generation", ylabel="Best branch distance", ylim=(0, None))
plt.show()

```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_171_0.png)
    


### Parameter copying


A change can copy another parameter in the same input. A single copy can satisfy an equality even when the two values are far apart. Gaussian steps are still useful for moving into the region where the triangle is valid.



```python
def copy_mutation(test, rng=random):
    mutant = test[:]
    for position, value in enumerate(test):
        if rng.random() < 1 / len(test):
            if rng.random() < 0.1:
                mutant[position] = rng.choice(test)
            else:
                mutant[position] = gaussian_step(value, rng, sigma=20)
    return mutant

```

### Mutation operators across runs


Both operators use the same 30 seeds, integer bounds from −100,000 to 100,000, a population of 20, and 100 generations. Each run scores 20 initial inputs and 18 offspring per generation. The plots compare final distances and the fraction of runs that reach the target.



```python
mutation_results = {}
MIN, MAX = mutation_bounds
for name, mutation in [("Gaussian", gaussian_mutation), ("Gaussian + copying", copy_mutation)]:
    histories = [input_ga(mutation, seed)[1] for seed in range(30)]
    mutation_results[name] = {"distance": [history[-1] for history in histories]}

```


```python
for name, result in mutation_results.items():
    reached = result["distance"].count(0)
    print(f"{name}: {reached}/30 runs reach the equilateral target")
print("Both operators use 1,820 test executions per run.")

```

    Gaussian: 0/30 runs reach the equilateral target
    Gaussian + copying: 30/30 runs reach the equilateral target
    Both operators use 1,820 test executions per run.



```python
plot_mutation_comparison(mutation_results)

```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_179_0.png)



## Per-goal test generation


To cover the whole triangle program, give each uncovered condition outcome a turn. Within a turn we move toward that goal using branch distance. Every executed input can also cover other goals. Save the first witness for each covered outcome so the loop can skip its turn later.



```python
def triangle_goal_distances(test):
    global distances_true, distances_false, condition_count
    distances_true, distances_false, condition_count = {}, {}, {}
    triangle_instrumented(*test)
    return {(condition, outcome): distance
            for outcome, distances in [(True, distances_true), (False, distances_false)]
            for condition, distance in distances.items()}


coverage_goals = [(condition, outcome)
                  for condition in range(num_branches) for outcome in (True, False)]

```

### Test-execution budgets



```python
class TestBudget:
    def __init__(self, limit, seconds=None):
        if limit is None and seconds is None:
            raise ValueError("Provide an execution cap or a time limit")
        self.limit = float("inf") if limit is None else limit
        self.seconds = seconds
        self.used = 0
        self.started = perf_counter()

    def elapsed(self):
        return perf_counter() - self.started

    def has_room(self, tests=1):
        return self.used + tests <= self.limit and (
            self.seconds is None or self.elapsed() < self.seconds
        )

```

### Hill climbing for one goal



```python
def search_one_goal(goal, attempts, budget, witnesses, rng, mutation, progress):
    best, best_distance = None, float("inf")
    for step in range(attempts):
        if goal in witnesses or not budget.has_room():
            break
        restart = step % 10 == 0
        test = get_random_test(rng) if restart else mutation(best, rng)
        distances = triangle_goal_distances(test)
        budget.used += 1

        distance = distances.get(goal, 1.0)
        if restart or distance <= best_distance:
            best, best_distance = test, distance

        for outcome, value in distances.items():
            if value == 0:
                witnesses.setdefault(outcome, test)
        if len(witnesses) > progress[-1][1]:
            progress.append((budget.used, len(witnesses), budget.elapsed()))

```

### Passes over uncovered goals



```python
def search_goals(total_budget, per_goal_budget, seed=0, *,
                 repeat_passes=False, time_limit=None, mutation=copy_mutation):
    if per_goal_budget < 1:
        raise ValueError("Each visit needs a positive execution allocation")
    budget = TestBudget(total_budget, time_limit)
    rng = random.Random(seed)
    witnesses, allocations = {}, {}
    progress = [(0, 0, 0.0)]
    while budget.has_room() and len(witnesses) < len(coverage_goals):
        for goal in coverage_goals:
            if goal in witnesses:
                continue
            before = budget.used
            search_one_goal(goal, per_goal_budget, budget, witnesses, rng, mutation, progress)
            if budget.used > before:
                allocations[goal] = allocations.get(goal, 0) + budget.used - before
            if not budget.has_room():
                break
        if not repeat_passes:
            break
    return witnesses, allocations, progress

```

The first trial and every tenth trial thereafter start from a random input. Other trials mutate the current best and keep ties, which lets the search move on a plateau. A skipped comparison has no recorded distance, so it gets the maximum normalised distance of 1 in the search for that goal. The demonstration uses one pass and tries two limits on the effort available to each goal.


### Budget allocation across goals


Give both runs a total of 120 test executions. One moves on after at most 10 executions per goal. The other can spend up to 40 trying the current goal. They start with the same random seed and visit the condition outcomes in the same order.



```python
MIN, MAX = -1000, 1000
goal_budget = 120
allocation_runs = {cap: search_goals(goal_budget, cap) for cap in (10, 40)}
for cap, (witnesses, allocations, _) in allocation_runs.items():
    print(f"Cap {cap}: {sum(allocations.values())}/{goal_budget} executions, "
          f"{len(allocations)} goals targeted, {len(witnesses)}/{len(coverage_goals)} covered")

```

    Cap 10: 120/120 executions, 13 goals targeted, 13/22 covered
    Cap 40: 120/120 executions, 5 goals targeted, 7/22 covered



```python
fig, ax = plt.subplots(figsize=(11, 3.2))
positions = np.arange(len(coverage_goals))
for offset, (cap, (_, allocations, _)) in zip((-0.2, 0.2), allocation_runs.items()):
    spent = [allocations.get(goal, 0) for goal in coverage_goals]
    ax.bar(positions + offset, spent, 0.4, label=f"Up to {cap} per goal")
ax.set_xticks(positions, [f"{i}{'T' if outcome else 'F'}" for i, outcome in coverage_goals])
ax.set(xlabel="Condition ID and desired outcome", ylabel="Test executions",
       title="Test executions per coverage goal")
ax.legend()
fig.tight_layout()
plt.show()

```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_193_0.png)
    


With the same 120 executions, the 10-execution cap targets 13 goals and covers 13 outcomes. The 40-execution cap targets five and covers seven. A goal with no bar either received a witness during another goal’s turn or was still waiting when the budget expired.


## Whole-suite optimisation


The per-goal loop builds a suite by collecting the tests that cover individual goals. We can also make the suite itself the individual and search for sets of tests that work well together. A suite's fitness reflects its combined coverage.



```python
num_tests = 30
MAX = 1000
MIN = -MAX

```


```python
def get_random_individual():
    return [get_random_test() for _ in range(random.randint(1, num_tests))]

```

For the suite experiments we use Gaussian steps on individual triangle inputs with a standard deviation of 10.



```python
mutate_test = partial(gaussian_mutation, sigma=10)

```

However, modifying tests is only one of the things we can do when mutating our actual individuals, which consist of multiple tests. Besides modifying existing tests, we could also delete or add tests, for example like this.

### Suite mutation



```python
def mutate_set(suite, mutate_input=mutate_test, *, make_test=get_random_test, max_tests=None):
    probability = 1 / len(suite)
    kept = [test for test in suite if random.random() >= probability]
    if not kept:
        kept = suite[:]
    mutated = [mutate_input(test) if random.random() < probability else test for test in kept]
    count = 1
    while (max_tests is None or len(mutated) < max_tests) and random.random() < (1 / 3) ** count:
        mutated.append(make_test())
        count += 1
    return mutated

```

With a certain probability, each of the tests can be removed from a test suite; similarly, each remaining test may be mutated like we mutated tests previously. Finally, with a probability `ALPHA` we insert a new test; if we do so, we insert another one with probability `ALPHA`$^2$, and so on.

When crossing over two individuals, they might have different length, which makes choosing a crossover point difficult. For example, we might pick a crossover point that is longer than one of the parent chromosomes, and then what do we do? A simple solution would be to pick two different crossover points.

### Variable-length suite crossover



```python
def variable_crossover(parent1, parent2):
    pos1 = random.randint(1, len(parent1))
    pos2 = random.randint(1, len(parent2))
    offspring1 = parent1[:pos1] + parent2[pos2:]
    offspring2 = parent2[:pos2] + parent1[pos1:]
    return (offspring1, offspring2)
```

Tournament selection and elitism work on any individual that can be scored, so we use the same operators for suites.


To see this works, we need to define the fitness function. Since we want to cover _everything_ we simply need to make sure that every single branch is covered at least once in a test suite. A branch is covered if its minimum branch distance is 0; thus, if everything is covered, then the sum of minimal branch distances should be 0. In order to calculate the fitness value, we need to collect information about which branches were executed. For each condition we keep track of the branch distance for reaching the true branch and the false branch.

There is one special case: If an if-statement is executed only once, then optimising the true/false distance may lead to a suboptimal, oscillising evolution. We therefore also count how often each if-condition was executed. If it was only executed once, then the fitness value for that branch needs to be higher than if it was executed twice. We define a helper function `update_maps` that updates our global variables with the values observed.

Suite fitness reuses the triangle instrumentation and aggregates distances across the tests. A condition contributes 2 when no test reaches it, 1 when exactly one test reaches it, and the sum of its minimum true and false distances when it is reached more than once. The single-execution rule keeps the score at 1 even if flipping the outcome would make the remaining distance smaller.


### Whole-suite fitness



```python
def suite_condition_distances(suite):
    global distances_true, distances_false, condition_count
    distances_true = dict.fromkeys(range(num_branches), 1.0)
    distances_false = distances_true.copy()
    condition_count = dict.fromkeys(distances_true, 0)
    for test in suite:
        triangle_instrumented(*test)
    return condition_count, distances_true, distances_false

```


```python
def get_suite_fitness(suite):
    counts, true_minima, false_minima = suite_condition_distances(suite)
    return sum(1 if count == 1 else true_minima[condition] + false_minima[condition]
               for condition, count in counts.items())

```

Focus on atomic condition 6, `a == b`, in the equilateral decision. An empty suite never reaches it, contributing 2. One equilateral input reaches it once, contributing exactly 1 under the single-execution rule. Adding a scalene input reaches it again with the other outcome, reducing its contribution to 0. Other conditions can remain uncovered, so this one contribution is not the entire suite's fitness.



```python
suite_examples = [("No tests", []), ("One equilateral", [[4, 4, 4]]),
                  ("Equilateral + scalene", [[4, 4, 4], [3, 4, 5]])]
worked_fitness = []
for label, suite in suite_examples:
    total = get_suite_fitness(suite)
    contribution = 1 if condition_count[6] == 1 else distances_true[6] + distances_false[6]
    worked_fitness.append((label, condition_count[6], distances_true[6], distances_false[6],
                           contribution, total))
assert [row[4] for row in worked_fitness] == [2, 1, 0]


matrix_tests = [[0, 4, 5], [4, 4, 4], [3, 4, 5], [3, 3, 4], [4, 4, 4]]
coverage_matrix = []
for test in matrix_tests:
    get_suite_fitness([test])
    coverage_matrix.append([0 if condition_count[i] == 0 else
                            (2 if distances[i] == 0 else 1)
                            for i in range(num_branches) for distances in (distances_true, distances_false)])
assert coverage_matrix[1] == coverage_matrix[-1]

```

### Suite fitness example



```python
plot_suite_fitness(worked_fitness)

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_218_0.png)



### Test–goal coverage matrix



```python
plot_coverage_matrix(matrix_tests, coverage_matrix)

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_220_0.png)
    


The same generation step works for vectors and suites. In either case, only new individuals need to be scored. A new suite is scored by executing every entry in it, including tests inherited from its parents.


### Whole-suite genetic algorithm


```python
def measure_triangle_suite(suite):
    distance = get_suite_fitness(suite)
    covered = sum(value == 0 for distances in (distances_true, distances_false)
                  for value in distances.values())
    return distance, covered

```


```python
def suite_ga(make_suite, evaluate, crossover, mutate, size, key, record_generation):
    suites = [make_suite() for _ in range(size)]
    population = [(suite, evaluate(suite)) for suite in suites]
    while True:
        record_generation(population)
        population = evolve_population(population, evaluate, crossover, mutate,
                                       tournament_size=4, key=key)

```

### Suite evaluation under a budget



```python
def suite_evaluator(measure, budget, progress, key, stop_at_zero):
    def evaluate(suite):
        if not budget.has_room(len(suite)):
            raise BudgetExhausted()
        distance, covered = measure(suite)
        budget.used += len(suite)

        scored = suite, distance
        best = progress["best"]
        if best is None or key(scored) < key(best):
            progress["best"] = scored
            progress["fitness_progress"].append((budget.used, distance))
        if covered > progress["coverage_progress"][-1][1]:
            progress["coverage_progress"].append((budget.used, covered, budget.elapsed()))
        if stop_at_zero and distance == 0:
            raise BudgetExhausted()
        return distance
    return evaluate

```


```python
def run_suite_search(limit, seed, config, *, time_limit=None, size=50,
                     make_suite=get_random_individual, measure=measure_triangle_suite,
                     stop_at_zero=False):
    if size < 4:
        raise ValueError("The population must fit a four-suite tournament")
    random.seed(seed)
    budget = TestBudget(limit, time_limit)
    crossover, mutate, key = config
    progress = {"best": None, "fitness_progress": [], "coverage_progress": [(0, 0, 0.0)],
                "size": [], "generation_evaluations": [], "budget": limit}
    evaluate = suite_evaluator(measure, budget, progress, key, stop_at_zero)

    def record_generation(population):
        progress["generation_evaluations"].append(budget.used)
        progress["size"].append(mean(len(suite) for suite, _ in population))

    with suppress(BudgetExhausted):
        suite_ga(make_suite, evaluate, crossover, mutate, size, key, record_generation)

    suite, distance = progress.pop("best") or ([], float("inf"))
    elapsed = budget.elapsed()
    covered = progress["coverage_progress"][-1][1]
    progress["coverage_progress"].append((budget.used, covered, elapsed))
    progress["fitness_progress"].append((budget.used, distance))
    return dict(progress, best_suite=suite, best_fitness=distance, executions=budget.used,
                best_size=len(suite), elapsed=elapsed)

```

The baseline uses variable-length crossover and Gaussian mutation on individual tests. It starts with 50 suites and can spend up to 20,000 test executions, including initialisation. Before evaluating a new suite, we check there is enough budget for every test in it.


### Whole-suite GA baseline



```python
BASELINE_SUITE = (variable_crossover, mutate_set, fitness_key)

```


```python
baseline = run_suite_search(BLOAT_EXECUTION_CAP, seed=42, config=BASELINE_SUITE)
print(f"Best branch distance: {baseline['best_fitness']:.3f}")
print(f"Best suite: {baseline['best_size']} tests after {baseline['executions']:,} executions")

```

    Best branch distance: 5.380
    Best suite: 69 tests after 19,978 executions


### Suite bloat



```python
plot_suite_baseline(baseline)

```


    
![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_233_0.png)
    


The left curve records the best completed suite. The right curve records the population's mean suite length at the start of each generation.


Bloat is growth in suite size without a corresponding fitness improvement. A larger suite takes more work to mutate and more executions to score.


Relative crossover uses the same fractional cut position in each parent, preventing an offspring from exceeding the longest parent. The following definitions add three complementary controls: prefer shorter suites when distance ties in tournament selection and elitism, and stop mutation from inserting tests beyond the initial maximum. Bounding mutation alone does not constrain variable crossover. The repeated comparison below separates relative crossover alone from the combination of all controls.


### Suite length controls



```python
def relative_crossover(parent1, parent2):
    pos = random.random()
    pos1 = int(len(parent1) * pos)
    pos2 = int(len(parent2) * pos)
    offspring1 = parent1[:pos1] + parent2[pos2:]
    offspring2 = parent2[:pos2] + parent1[pos1:]
    return (offspring1, offspring2)
```


```python
def suite_length_key(scored):
    suite, fitness = scored
    return fitness, len(suite)

```


```python
mutate_bounded = partial(mutate_set, max_tests=num_tests)

```

Compare variable-length crossover, relative crossover alone, and all length controls on the same ten seeds. Every run can spend up to 20,000 test executions. Scoring a new suite executes every entry. Larger suites spend more of the budget on each fitness evaluation, so a run with longer suites may complete fewer generations.

Coverage is the largest number of condition outcomes covered by any one suite seen in a run. Timing includes initialisation, genetic operators, and fitness evaluations. We rotate the configuration order across seeds.



```python
SUITE_CONFIGS = {
    "original": BASELINE_SUITE,
    "relative crossover": (relative_crossover, mutate_set, fitness_key),
    "all combined": (relative_crossover, mutate_bounded, suite_length_key),
}

```


```python
suite_runs = {name: [] for name in SUITE_CONFIGS}
configurations = list(SUITE_CONFIGS.items())
for seed in range(SUITE_REPETITIONS):
    offset = seed % len(configurations)
    for name, config in configurations[offset:] + configurations[:offset]:
        suite_runs[name].append(run_suite_search(BLOAT_EXECUTION_CAP, seed, config))

suite_traces = {name: runs[0] for name, runs in suite_runs.items()}

```


```python
print("Medians across ten runs")
for name, runs in suite_runs.items():
    coverage = median(run["coverage_progress"][-1][1] for run in runs)
    size = median(run["best_size"] for run in runs)
    generations = median(len(run["size"]) for run in runs)
    print(f"{name:20s} {coverage:g}/{len(coverage_goals)} goals, "
          f"{size:g} tests in the best-fitness suite, {generations:g} generations")

```

    Medians across ten runs
    original             16/22 goals, 85.5 tests in the best-fitness suite, 9 generations
    relative crossover   16.5/22 goals, 21 tests in the best-fitness suite, 19 generations
    all combined         17/22 goals, 13 tests in the best-fitness suite, 22.5 generations



```python
print("Wall-clock time through the execution budget")
original_times = [run["elapsed"] for run in suite_runs["original"]]
for name, runs in suite_runs.items():
    times = [run["elapsed"] for run in runs]
    speedup = median(base / elapsed for base, elapsed in zip(original_times, times))
    print(f"{name:20s} median {median(times):.3f} s, paired speedup {speedup:.2f}×")

```

    Wall-clock time through the execution budget
    original             median 0.085 s, paired speedup 1.00×
    relative crossover   median 0.100 s, paired speedup 0.85×
    all combined         median 0.107 s, paired speedup 0.75×



```python
suite_distance = {name: [run["best_fitness"] for run in runs] for name, runs in suite_runs.items()}
suite_size = {name: [run["best_size"] for run in runs] for name, runs in suite_runs.items()}
print("Final distance (lower is better)")
print_comparison(compare(suite_distance, higher_is_better=False))
print("Size of the best-fitness suite (smaller is better)")
print_comparison(compare(suite_size, higher_is_better=False))

```

    Final distance (lower is better)


    comparison                               n        p   Holm p  A12 [95% bootstrap]
    original vs relative crossover       10/10   0.2123   0.4246  0.33 [0.10, 0.58]   not significant
    original vs all combined             10/10   0.0640   0.1921  0.25 [0.05, 0.50]   not significant
    relative crossover vs all combined   10/10   0.5708   0.5708  0.42 [0.16, 0.68]   not significant
    Size of the best-fitness suite (smaller is better)
    comparison                               n        p   Holm p  A12 [95% bootstrap]
    original vs relative crossover       10/10   0.0002   0.0005  0.00 [0.00, 0.00]   significant
    original vs all combined             10/10   0.0002   0.0005  0.00 [0.00, 0.00]   significant
    relative crossover vs all combined   10/10   0.0030   0.0030  0.10 [0.00, 0.28]   significant


### Effects of bloat control



```python
plot_suite_comparison(suite_traces)

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_248_0.png)



At 20,000 executions, the median best-fitness suite contains 85.5 tests with the original operators and 13 with all controls. The median number of generations rises from 9 to 22.5. Coverage improves by one goal at the median. With about the same number of test executions, the shorter suites leave room to score more offspring.


### Coverage and length tie-breaking


Keep relative crossover fixed and add the length tie-break and insertion cap one at a time. Use the same seeds, execution budget, and Gaussian input mutation as above.



```python
added_controls = {
    "With length tie-breaks": (relative_crossover, mutate_set, suite_length_key),
    "With insertion cap": (relative_crossover, mutate_bounded, fitness_key),
}
tie_break_trials = {"Relative crossover": suite_runs["relative crossover"]}
for name, config in added_controls.items():
    tie_break_trials[name] = [run_suite_search(BLOAT_EXECUTION_CAP, seed, config)
                              for seed in range(SUITE_REPETITIONS)]
tie_break_trials["All combined"] = suite_runs["all combined"]

```


```python
near_complete = len(coverage_goals) - 1
for name, runs in tie_break_trials.items():
    counts = [run["coverage_progress"][-1][1] for run in runs]
    near = sum(covered >= near_complete for covered in counts)
    print(f"{name:24s} median {median(counts):g}/{len(coverage_goals)} goals, "
          f"{near}/{len(counts)} runs reach {near_complete}, seed 0 covers {counts[0]}")

```

    Relative crossover       median 16.5/22 goals, 0/10 runs reach 21, seed 0 covers 16
    With length tie-breaks   median 19/22 goals, 0/10 runs reach 21, seed 0 covers 20
    With insertion cap       median 17/22 goals, 0/10 runs reach 21, seed 0 covers 16
    All combined             median 17/22 goals, 0/10 runs reach 21, seed 0 covers 17


In these runs, length tie-breaking on its own raises median coverage from 16.5 to 19 goals. Adding both controls gives a median of 17. The effect of one control depends on the other operators: a shorter suite leaves room to evaluate more offspring and can lose tests that would have served as starting points for later mutations.


### Population size and execution budget


Compare relative crossover alone and all controls combined with the same Gaussian mutation. Run each with 20 or 50 suites on seeds 0 through 9 and check coverage at 20,000 and 50,000 test executions.



```python
sensitivity_budget = 50_000
triangle_controls = ("relative crossover", "all combined")
triangle_sensitivity = {}

for population in (50, 20):
    for name in triangle_controls:
        traces = [run_suite_search(sensitivity_budget, seed, SUITE_CONFIGS[name],
                                   size=population)["coverage_progress"]
                  for seed in range(SUITE_REPETITIONS)]
        early = [max(goals for spent, goals, _ in trace if spent <= BLOAT_EXECUTION_CAP)
                 for trace in traces]
        final = [trace[-1][1] for trace in traces]
        triangle_sensitivity[population, name] = (
            sum(goals >= near_complete for goals in early),
            sum(goals >= near_complete for goals in final),
            final.count(len(coverage_goals)),
        )

```


```python
print("Counts out of ten seeds, relative crossover / all combined")
print(f"{'Population':>10} {'≥21 at 20,000':>14} {'≥21 at 50,000':>14} {'22 at 50,000':>14}")
for population in (50, 20):
    counts = [triangle_sensitivity[population, name] for name in triangle_controls]
    pairs = [f"{relative}/{combined}" for relative, combined in zip(*counts)]
    print(f"{population:10} " + " ".join(f"{count:>14}" for count in pairs))

```

    Counts out of ten seeds, relative crossover / all combined
    Population  ≥21 at 20,000  ≥21 at 50,000   22 at 50,000
            50            0/0            4/5            0/1
            20            1/1            7/5            0/0


At 20,000 executions, each operator configuration reaches 21 goals once with a population of 20 and never with 50. At 50,000, the combined controls reach that threshold as often or more often with 50 suites, while relative crossover alone does so more often with 20.


### Goal coverage with suite bloat control


All three searches use the same Gaussian mutation on individual tests, the same ten seeds, and the same 20,000-execution cap. The per-goal method spends at most 1,000 executions per visit and repeats passes while uncovered goals and budget remain. Its curve uses the suite of collected witnesses. Each GA curve uses the highest coverage of a single completed candidate suite.



```python
comparison_budget = BLOAT_EXECUTION_CAP
early_budget = 5_000
per_goal_limit = 1_000
suite_variants = {
    "Whole-suite GA": "original",
    "Whole-suite GA with bloat control": "all combined",
}

def execution_trace(progress):
    return [(spent, covered) for spent, covered, _ in progress]

coverage_runs = {"Per-goal loop": [
    execution_trace(search_goals(comparison_budget, per_goal_limit, seed,
                                 repeat_passes=True, mutation=mutate_test)[2])
    for seed in range(SUITE_REPETITIONS)
]}
for label, name in suite_variants.items():
    coverage_runs[label] = [execution_trace(run["coverage_progress"]) for run in suite_runs[name]]

```


```python
for name, histories in coverage_runs.items():
    early = median(max(goals for spent, goals in trace if spent <= early_budget) for trace in histories)
    final = median(trace[-1][1] for trace in histories)
    full_coverage = sum(trace[-1][1] == len(coverage_goals) for trace in histories)
    print(f"{name}: {early:g} goals at {early_budget:,} executions, "
          f"{final:g} at {comparison_budget:,} (medians), "
          f"full coverage in {full_coverage}/{len(histories)} runs")

```

    Per-goal loop: 16.5 goals at 5,000 executions, 20.5 at 20,000 (medians), full coverage in 0/10 runs
    Whole-suite GA: 16 goals at 5,000 executions, 16 at 20,000 (medians), full coverage in 0/10 runs
    Whole-suite GA with bloat control: 16 goals at 5,000 executions, 17 at 20,000 (medians), full coverage in 0/10 runs



```python
def summarise_coverage_curves(runs, checkpoints):
    curves = []
    for trace in runs:
        spent, covered = np.array(trace).T
        positions = np.searchsorted(spent, checkpoints, side="right") - 1
        curves.append(covered[positions])
    return np.median(curves, axis=0), np.min(curves, axis=0), np.max(curves, axis=0)
```


```python
def plot_goal_progress(coverage_by_search, checkpoints, windows, xlabel, goal_ticks=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    styles = [("#1d4ed8", "-"), ("#b45309", "--"), ("#15803d", "-")]
    for (name, runs), (color, line) in zip(coverage_by_search.items(), styles):
        median_curve, low, high = summarise_coverage_curves(runs, checkpoints)
        for ax in axes:
            ax.step(checkpoints, median_curve, where="post", label=name, color=color, linestyle=line)
            ax.fill_between(checkpoints, low, high, step="post", color=color, alpha=0.11)

    for ax, (title, limit) in zip(axes, windows):
        ax.set(title=title, xlim=(0, limit))
    if goal_ticks is None:
        goal_ticks = [0, 5, 10, 15, 20, len(coverage_goals)]
    axes[0].set(ylabel="Goals covered by one suite", ylim=(goal_ticks[0], goal_ticks[-1] + 1),
                yticks=goal_ticks)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.supxlabel(xlabel)
    fig.tight_layout()
    plt.show()
```


```python
plot_goal_progress(coverage_runs, np.arange(comparison_budget + 1),
                   [(f"Coverage through {early_budget:,} executions", early_budget),
                    (f"Coverage through {comparison_budget:,} executions", comparison_budget)],
                   "Test executions")

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_266_0.png)



The lines show medians and the bands show the range across seeds. At 20,000 executions the single-goal searches collect witnesses for a median of 20.5 outcomes. The suite GAs reach medians of 16 and 17. This compares the per-goal method’s collection of witnesses with the best coverage of any one suite in each GA run.


### Coverage over wall-clock time


Each search gets one second of wall-clock time, including initialisation, and uses the same Gaussian-only mutation as above. The per-goal loop repeats passes over uncovered goals. It spends up to 1,000 executions per visit and keeps its witnesses between passes. The GAs stop proposing new suite evaluations once their deadline passes.

A test or suite contributes coverage when its score is available. The lines show medians, and the bands show the range across seeds. Runs execute sequentially, with their order rotated across seeds.



```python
wall_checkpoints = (0.25, 1.0)
configurations = [("Per-goal loop (repeated passes)", None)]
configurations.extend((label, SUITE_CONFIGS[name]) for label, name in suite_variants.items())
time_coverage_runs = {name: [] for name, _ in configurations}

for seed in range(SUITE_REPETITIONS):
    offset = seed % len(configurations)
    for name, config in configurations[offset:] + configurations[:offset]:
        seconds = wall_checkpoints[-1]
        if config is None:
            _, _, progress = search_goals(None, per_goal_limit, seed, repeat_passes=True,
                                          time_limit=seconds, mutation=mutate_test)
        else:
            progress = run_suite_search(None, seed, config, time_limit=seconds,
                                        stop_at_zero=True)["coverage_progress"]
        time_coverage_runs[name].append([(elapsed, goals) for _, goals, elapsed in progress])

```


```python
for deadline in wall_checkpoints:
    print(f"At {deadline * 1000:g} ms")
    for name, histories in time_coverage_runs.items():
        coverage = [max(goals for elapsed, goals in trace if elapsed <= deadline)
                    for trace in histories]
        full = coverage.count(len(coverage_goals))
        print(f"  {name:36s} median {median(coverage):g}/{len(coverage_goals)} goals, "
              f"full coverage in {full}/{len(histories)} runs")
```

    At 250 ms
      Per-goal loop (repeated passes)      median 21/22 goals, full coverage in 0/10 runs
      Whole-suite GA                       median 19/22 goals, full coverage in 0/10 runs
      Whole-suite GA with bloat control    median 20/22 goals, full coverage in 1/10 runs
    At 1000 ms
      Per-goal loop (repeated passes)      median 21/22 goals, full coverage in 0/10 runs
      Whole-suite GA                       median 19/22 goals, full coverage in 0/10 runs
      Whole-suite GA with bloat control    median 21/22 goals, full coverage in 2/10 runs



```python
print("\nMedian time to full coverage, among runs that finish by one second")
for name, histories in time_coverage_runs.items():
    first = [next((elapsed for elapsed, goals in trace
                   if elapsed <= wall_checkpoints[-1] and goals == len(coverage_goals)), None)
             for trace in histories]
    completed = [point for point in first if point is not None]
    if completed:
        print(f"{name}: {1000 * median(completed):.1f} ms ({len(completed)}/{len(histories)} runs)")
```


    Median time to full coverage, among runs that finish by one second
    Whole-suite GA with bloat control: 600.0 ms (2/10 runs)



```python
zoom, horizon = wall_checkpoints
plot_goal_progress(time_coverage_runs, np.linspace(0, horizon, 1001),
                   [("First 250 ms", zoom), ("First second", horizon)],
                   "Wall-clock time (seconds)")

```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_273_0.png)



## Suite bloat in deployment testing


A staging deployment enables exactly 16 of 32 feature flags. We want to see all four combinations of enabled and disabled states for every pair of flags. The 496 pairs give 1,984 coverage goals. Each test covers one combination per pair, and suite coverage is the union across its tests.



```python
N_FEATURES = 32
N_ENABLED = N_FEATURES // 2
DEPLOYMENT_PAIRS = list(itertools.combinations(range(N_FEATURES), 2))
DEPLOYMENT_GOAL_COUNT = 4 * len(DEPLOYMENT_PAIRS)


def deployment_outcomes(configuration):
    flags = [(configuration >> i) & 1 for i in range(N_FEATURES)]
    return bytes(1 << (2 * flags[first] + flags[second]) for first, second in DEPLOYMENT_PAIRS)

```

A test is a bit mask. Mutation swaps one enabled flag with one disabled flag. Each byte of an outcome trace holds four possible outcomes for a pair. This lets us use bitwise union to combine the outcomes of multiple deployments.



```python
def random_deployment():
    return sum(1 << feature for feature in random.sample(range(N_FEATURES), N_ENABLED))


def mutate_deployment(configuration):
    enabled = [feature for feature in range(N_FEATURES) if configuration & (1 << feature)]
    disabled = [feature for feature in range(N_FEATURES) if not configuration & (1 << feature)]
    return configuration ^ (1 << random.choice(enabled)) ^ (1 << random.choice(disabled))

```

### Coverage with and without bloat control


Both GAs start from the same 20 suites of one to 16 tests for each seed. Both select parents from tournaments of four and retain two elites. The baseline uses variable-length crossover and unbounded insertion. The controlled GA uses relative crossover, a preference for shorter suites on fitness ties, and an insertion cap of 16. Both use the same feature-swap mutation and a budget of 1,500 deployment executions, charging one execution for every test entry in a new suite.



```python
def measure_deployment_suite(suite):
    outcomes = 0
    for test in suite:
        outcomes |= int.from_bytes(deployment_outcomes(test), "little")
    covered = outcomes.bit_count()
    return DEPLOYMENT_GOAL_COUNT - covered, covered

```


```python
def rollout_ga(budget, seed, *, use_bloat_control):
    def make_suite():
        return [random_deployment() for _ in range(random.randint(1, 16))]

    crossover, _, key = SUITE_CONFIGS["all combined" if use_bloat_control else "original"]
    mutation = partial(mutate_set, mutate_input=mutate_deployment, make_test=random_deployment,
                       max_tests=16 if use_bloat_control else None)
    return run_suite_search(budget, seed, (crossover, mutation, key), size=20,
                            make_suite=make_suite, measure=measure_deployment_suite)

```


```python
rollout_budget = 1_500
rollout_runs = {"Without bloat control": [], "With bloat control": []}
configurations = [("Without bloat control", False), ("With bloat control", True)]
for seed in range(SUITE_REPETITIONS):
    order = configurations if seed % 2 == 0 else configurations[::-1]
    for name, controlled in order:
        rollout_runs[name].append(rollout_ga(rollout_budget, seed, use_bloat_control=controlled))
```


```python
for name, runs in rollout_runs.items():
    finishes = [spent for run in runs
                for spent, goals, _ in run["coverage_progress"][:-1] if goals == DEPLOYMENT_GOAL_COUNT]
    final = median(run["coverage_progress"][-1][1] for run in runs)
    print(f"{name} — median {final:,.0f}/{DEPLOYMENT_GOAL_COUNT:,} goals, "
          f"full coverage in {len(finishes)}/{len(runs)} runs")
    if finishes:
        print(f"  Median executions to full coverage in successful runs: {median(finishes):g}")
    print(f"  Median tests in the best-fitness suite: {median(run['best_size'] for run in runs):g}")
    print(f"  Median peak mean tests per suite: {median(max(run['size']) for run in runs):.1f}")

```

    Without bloat control — median 1,984/1,984 goals, full coverage in 10/10 runs
      Median executions to full coverage in successful runs: 501.5
      Median tests in the best-fitness suite: 28
      Median peak mean tests per suite: 23.9
    With bloat control — median 1,980/1,984 goals, full coverage in 1/10 runs
      Median executions to full coverage in successful runs: 1057
      Median tests in the best-fitness suite: 15.5
      Median peak mean tests per suite: 14.9



```python
def plot_deployment_progress(rollout_runs, rollout_budget):
    fig, (coverage_ax, size_ax) = plt.subplots(1, 2, figsize=(11, 3.8))
    styles = [("#b45309", "--"), ("#15803d", "-")]
    for (name, runs), (color, line) in zip(rollout_runs.items(), styles):
        run = runs[0]
        spent, covered, _ = zip(*run["coverage_progress"])
        coverage_ax.step(spent, covered, where="post", label=name, color=color, linestyle=line)
        size_ax.step(run["generation_evaluations"], run["size"], where="post", color=color, linestyle=line)

    coverage_ax.set(title="Pairwise coverage", ylabel="Goals covered by one suite", ylim=(1750, 1996))
    coverage_ax.legend(loc="lower right", fontsize=8)
    size_ax.set(title="Population suite size", ylabel="Mean tests per suite")
    for ax in (coverage_ax, size_ax):
        ax.set_xlim(0, rollout_budget)
    fig.supxlabel("Deployment executions (seed 0)")
    fig.tight_layout()
    plt.show()
```


```python
plot_deployment_progress(rollout_runs, rollout_budget)
```



![png](assets/search-based-test-generation-part-1/search-based-test-generation-part-1_286_0.png)



At 1,500 executions the original GA reaches full pairwise coverage on all ten seeds. The controlled GA reaches it on one seed and finds a median of 1,980 of the 1,984 goals. The controlled best-fitness suites have a median of 15.5 tests, versus 28 for the original. Here larger suites help reach the remaining goals quickly. Once full coverage is reached, extra growth adds cost without improving coverage.


Part 2 examines how MOSA and MIO use goal archives to retain useful tests while directing search toward uncovered goals.

