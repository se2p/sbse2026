# Search-Based Software Engineering

Lecture notebooks for the course on Search-Based Software Engineering. Chapters
are added here once they have been presented in class. Every notebook is also
available as rendered Markdown in [rendered/](rendered/), which you can read
without running anything.

## Chapters

| Week | Core lecture path | Notebook |
|---|---|---|
| 1 | Random search, neighbourhoods and hill climbing; compiler flags and n-queens; restarts, tabu search and simulated annealing | [Random and Local Search – Part 1](Random%20and%20Local%20Search%20-%20Part%201.ipynb) ([rendered](rendered/Random%20and%20Local%20Search%20-%20Part%201.md)) |
| 2 | Comparing search algorithms: statistical tests, effect sizes, multiple comparisons and run-length distributions; measuring fitness landscapes; from local to global search | [Random and Local Search – Part 2](Random%20and%20Local%20Search%20-%20Part%202.ipynb) ([rendered](rendered/Random%20and%20Local%20Search%20-%20Part%202.md)) |
| 3 | (1+1) search, population GA, plus/comma survival; module clustering | [Evolutionary Search – Part 1](Evolutionary%20Search%20-%20Part%201.ipynb) ([rendered](rendered/Evolutionary%20Search%20-%20Part%201.md)) |
| 4 | Selection, crossover, mutation and representation; island models and migration; one memetic example | [Evolutionary Search – Part 2](Evolutionary%20Search%20-%20Part%202.ipynb) ([rendered](rendered/Evolutionary%20Search%20-%20Part%202.md)) |
| 6 | Pareto dominance, NSGA-II, crowding and indicators; release planning | [Multi-Objective Optimisation – Part 1](Multi-Objective%20Optimisation%20-%20Part%201.ipynb) ([rendered](rendered/Multi-Objective%20Optimisation%20-%20Part%201.md)) |
| 7 | Constraints through product lines; penalty versus repair; SMS-EMOA as a contrast | [Multi-Objective Optimisation – Part 2](Multi-Objective%20Optimisation%20-%20Part%202.ipynb) ([rendered](rendered/Multi-Objective%20Optimisation%20-%20Part%202.md)) |
| 8 | Coverage versus fault detection; branch distance, AVM and instrumentation; whole-suite fitness and bloat | [Search-Based Test Generation – Part 1](Search-Based%20Test%20Generation%20-%20Part%201.ipynb) ([rendered](rendered/Search-Based%20Test%20Generation%20-%20Part%201.md)) |
| 9 | MOSA and MIO; CGI decoding; coverage plateaus, CodaMosa-style seeds and controlled evaluation | [Search-Based Test Generation – Part 2](Search-Based%20Test%20Generation%20-%20Part%202.ipynb) ([rendered](rendered/Search-Based%20Test%20Generation%20-%20Part%202.md)) |
| 10 | NEAT: network encoding and innovation numbers, structural mutation, crossover and speciation; single and double pole balancing | [Neuroevolution](Neuroevolution.ipynb) ([rendered](rendered/Neuroevolution.md)) |

## Running the notebooks

Use Python 3.12. Some chapters draw trees and networks, which also requires
Graphviz's `dot` executable; install Graphviz with your operating system's
package manager.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name sbse2026 --display-name "SBSE 2026"
jupyter notebook
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
Select the **SBSE 2026** kernel, run from the repository root, and use
**Restart & Run All**.
