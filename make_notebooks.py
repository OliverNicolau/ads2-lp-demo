"""Builds NN-name/NN-name.ipynb and NN-name/NN-name.py from the cell lists below. Run: python dev/make_notebooks.py
The notebooks are the product. The scripts are the same cells in '# %%' format (VS Code, Spyder, PyCharm)."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BROWSER = '''# Only needed in the browser version (JupyterLite).
import sys
if sys.platform == "emscripten":
    %pip install -q numpy scipy matplotlib
'''

def md(s): return ("md", s.strip("\n"))
def code(s): return ("code", s.strip("\n"))

# ----------------------------------------------------------------------------- 1 diet
diet = [
md("""
# 1. The diet problem

Choose how much of each food to eat so that the calories are minimal and the nutrient needs are met.
This is the example from the lecture, with $d=5$ foods and $n=4$ nutrients. One unit is 100 g.

**Data**

* $c_i$: the calories in one unit of food $i$.
* $a_{ji}$: the amount of nutrient $j$ in one unit of food $i$.
* $b_j$: the daily minimum of nutrient $j$.

**Model**

* **Variables.** $x_i \\ge 0$ for $1 \\le i \\le d$, the amount of food $i$.
* **Objective.** Minimise the total calories, $\\sum_i c_i x_i$.
* **Constraints.** $\\sum_i a_{ji}\\,x_i \\ge b_j$ for $1 \\le j \\le n$, and $x_i \\le 5$ for $1 \\le i \\le d$.

The nutrient values are rounded and only roughly realistic. This is a modelling exercise, not nutrition advice.
"""),
code(BROWSER),
code("""
import numpy as np
from scipy.optimize import linprog
"""),
code("""
foods     = ["polenta", "lentils", "cheese", "spinach", "orange"]
calories  = np.array([70, 116, 380, 23, 47])            # c_i, kcal per 100 g

nutrients = ["protein (g)", "calcium (mg)", "iron (mg)", "vitamin C (mg)"]
#         polenta lentils cheese spinach orange
A = np.array([[1.6,  9.0,   28.0,  2.9,  0.9],          # protein
              [3,    19,    1000,  99,   40],           # calcium
              [0.3,  3.3,   0.2,   2.7,  0.1],          # iron
              [0,    1.5,   0,     28,   53]])          # vitamin C
b = np.array([50, 800, 10, 80])                         # daily minimum
"""),
md("`linprog` always **minimises** and wants constraints of the form `A_ub @ x <= b_ub`. Our nutrient constraints are `>=`, so we multiply both sides by $-1$."),
code("""
res = linprog(c=calories, A_ub=-A, b_ub=-b, bounds=[(0, 5)] * len(foods), method="highs")

print(res.message)
if res.status == 0: # res.x and res.fun exist only if the LP has an optimum
    for f, amount in zip(foods, res.x):
        print(f"{f:8s} {100 * amount:6.0f} g")
    print(f"calories: {res.fun:.0f} kcal")
"""),
md("Which nutrient constraints are **tight** (met with equality) and which are **loose**?"),
code("""
if res.status == 0:
    for name, got, need in zip(nutrients, A @ res.x, b):
        print(f"{name:15s} got {got:7.1f}   need {need:6.1f}   {'tight' if abs(got - need) < 1e-6 else 'loose'}")
"""),
md("""
## Tasks

Change the data cell, then rerun the cells below it.

1. Raise the iron requirement to 30 mg. What changes?
2. Raise the vitamin C requirement to 500 mg. What does `res.message` say, and why?
3. Add a food of your own: one more entry in `foods` and `calories`, and one more column in `A`.
4. Replace `calories` by invented prices (EUR per 100 g) to minimise the cost instead.
"""),
]

# ----------------------------------------------------------------------------- 2 max flow
flow = [
md("""
# 2. Maximum flow as a linear program

Send as much as possible from a source $s$ to a sink $t$ through a network, without exceeding the capacities of the edges.

**Data**

* $G=(V,E)$: a directed graph.
* $c(e)$: the capacity of edge $e$.

**Model**

* **Variables.** $f(e)$ for each edge $e \\in E$, the flow on that edge.
* **Objective.** Maximise the value $v(f) = \\sum_{e \\text{ out of } s} f(e)$.
* **Constraints.**
  * Capacity: for each $e \\in E$, $0 \\le f(e) \\le c(e)$.
  * Conservation: for each $v \\in V - \\{s,t\\}$, $\\sum_{e \\text{ in to } v} f(e) = \\sum_{e \\text{ out of } v} f(e)$.

This is a different network from the homework.
"""),
code(BROWSER),
code("""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

def draw_network(E, pos, flow=None, highlight=(), title=""):
    \"\"\"Draw the network. Edge labels are c(e), or f(e)/c(e) if a flow is given.
    The line width grows with the flow. The edges in `highlight`, a list of (tail, head) pairs, are drawn in orange.\"\"\"
    fig, ax = plt.subplots(figsize=(7, 3.6))
    top = max(cap for *_, cap in E)
    for k, (tail, head, cap) in enumerate(E):
        fe = None if flow is None else flow[k]
        (x1, y1), (x2, y2) = pos[tail], pos[head]
        if (tail, head) in highlight:   color = "tab:orange"
        elif fe is None:          color = "black"
        elif fe > 1e-9:           color = "tab:blue"
        else:                     color = "darkgray"
        width = 1.5 if fe is None else 1 + 4 * fe / top
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=width, color=color, shrinkA=14, shrinkB=14))
        label = f"{cap}" if fe is None else f"{fe:.3g}/{cap}"
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", fontsize=9,
                bbox=dict(fc="white", ec="none", pad=1))
    for v, (x, y) in pos.items():
        ax.text(x, y, v, ha="center", va="center", fontsize=12, bbox=dict(boxstyle="circle", fc="white"))
    xs, ys = zip(*pos.values())
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6); ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
    ax.axis("off"); ax.set_title(title)
    plt.show()
"""),
code("""
V = ["s", "u", "v", "w", "x", "t"]                                     # the vertices
E = [("s", "u", 10), ("s", "v", 6), ("u", "w", 5), ("u", "x", 4), ("v", "u", 3),
     ("v", "x", 7), ("w", "t", 8), ("x", "w", 2), ("x", "t", 6)]       # the edges (tail, head, c(e))
m = len(E)

# Where each vertex is drawn. Give every vertex a position.
pos = {"s": (0, 1), "u": (2, 2), "v": (2, 0), "w": (4, 2), "x": (4, 0), "t": (6, 1)}
"""),
code("""
draw_network(E, pos, title="Capacities c(e)")
"""),
md("`linprog` minimises, so we **minimise** $-v(f)$. There is one equality row for each vertex other than $s$ and $t$ (conservation)."),
code("""
objective = np.zeros(m)                     # minimise -v(f), minus the flow out of s
for k, (tail, head, cap) in enumerate(E):
    if tail == "s":
        objective[k] = -1

A_eq, b_eq = [], []                         # conservation at each vertex v other than s and t
for v in V:
    if v in ("s", "t"):
        continue
    row = np.zeros(m)
    for k, (tail, head, cap) in enumerate(E):
        if head == v: row[k] += 1           # edge e in to v
        if tail == v: row[k] -= 1           # edge e out of v
    A_eq.append(row); b_eq.append(0)

res = linprog(objective, A_eq=A_eq, b_eq=b_eq, bounds=[(0, cap) for (tail, head, cap) in E], method="highs")
f = res.x                                   # f[k] is the flow f(e) on the k-th edge of E
print("value v(f):", -res.fun)
for k, (tail, head, cap) in enumerate(E):
    print(f"{tail}->{head}: {f[k]:4.1f} / {cap}")
"""),
code("""
draw_network(E, pos, f, title=f"Flow f(e) / capacity c(e), value {-res.fun:.0f}")
"""),
md("""
## The dual shows the minimum cut

Each capacity bound has a **dual value**. The edges with a nonzero dual value are exactly the edges of a minimum cut.
We check this against brute force: try every s-t cut $(A,B)$, that is every set $A \\ni s$ with $t \\notin A$.
"""),
code("""
duals = res.upper.marginals                 # one dual value for each capacity bound
cut_edges = [(tail, head) for k, (tail, head, cap) in enumerate(E) if abs(duals[k]) > 1e-9]
print("edges with nonzero dual value:", cut_edges)
draw_network(E, pos, f, highlight=cut_edges, title="Edges of the minimum cut in orange")

inner = [v for v in V if v not in ("s", "t")]
best = None
for r in range(len(inner) + 1):
    for S in itertools.combinations(inner, r):
        A = {"s", *S}                       # the side of s, so B = V - A
        cut_cap = sum(cap for (tail, head, cap) in E if tail in A and head not in A)
        if best is None or cut_cap < best[0]:
            best = (cut_cap, A)
print("minimum cut by brute force: cap(A,B) =", best[0], "with A =", sorted(best[1]))
"""),
md("""
## Tasks

Change the data cell, then rerun all cells.

1. Change a capacity in `E`, for example `("u", "w", 5)` to `("u", "w", 7)`. Does the flow value change? Which edges are now in the cut?
2. Add an edge to `E` between two existing vertices, for example `("w", "x", 3)`. What changes?
3. Why do the flows come out as whole numbers although `linprog` works with real numbers? (Hint: the lecture on integrality.)
"""),
]

# ----------------------------------------------------------------------------- 3 electricity
elec = [
md("""
# 3. Blending electricity for a toy Ticino grid

In one spring hour Ticino needs $D = 350$ MWh. Six sources can supply it. Choose how much each produces, at minimum cost,
with an average of at most $L$ kg CO$_2$ per MWh.

**Data**

* $c_i$: the cost of one MWh from source $i$.
* $e_i$: the CO$_2$ emitted per MWh from source $i$.
* $u_i$: the MWh that source $i$ can supply in the hour.

**Model**

* **Variables.** $x_i \\ge 0$, the MWh produced by source $i$.
* **Objective.** Minimise the total cost, $\\sum_i c_i x_i$.
* **Constraints.**
  * Demand: $\\sum_i x_i = D$.
  * Availability: $x_i \\le u_i$ for each source $i$.
  * CO$_2$: the average $\\sum_i e_i x_i / \\sum_i x_i \\le L$ is not linear as written. Multiplying by the constant $D$ gives the linear constraint $\\sum_i e_i x_i \\le L\\,D$.

This is not how a real grid is run. Real operators plan all hours together, handle storage, network limits,
start-up costs (integer decisions) and markets. Here there is one hour, linear costs and one planner.
The numbers are partly sourced and partly assumed (see below).
"""),
code(BROWSER),
code("""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
"""),
code("""
sources = ["dams", "river", "solar", "CH grid", "Italy", "gas"]
cost  = np.array([ 90,  30,  10, 100,  70, 150])   # c_i: EUR per MWh   (stylised, see the note below)
co2   = np.array([ 24,  24,  41,  30, 286, 490])   # e_i: kg CO2 per MWh (lifecycle, see the sources below)
avail = np.array([150,  60,  60, 200, 250, 100])   # u_i: MWh available in the hour
renew = np.array([  1,   1,   1,   0,   0,   0])   # 1 if renewable
D = 350                                            # MWh demanded
"""),
md("""
### Where the numbers come from

* **Demand.** Ticino's final electricity consumption in 2024 was about 3 191 GWh, which is about 364 MWh in an average hour
  ([Ufficio dell'energia, energy balance](https://www.oasi.ti.ch/web/data/pdf/energy/Sintesi_bilancio.pdf)).
* **CO$_2$ intensities** (kg per MWh, the same as g per kWh, life cycle). Hydro 24, rooftop solar 41, gas combined cycle 490:
  [IPCC 2014 medians](https://en.wikipedia.org/wiki/Life-cycle_greenhouse_gas_emissions_of_energy_sources). Swiss grid 30: Swiss production mix,
  [FOEN 2018](https://www.bafu.admin.ch/dam/bafu/de/dokumente/klima/fachinfo-daten/Umweltbilanz-Strommix-Schweiz-2018-v2.01.pdf).
  Italy 286: [Electricity Maps, annual mean 2025](https://www.electricitymaps.com/grid-in-review-2025/italy).
* **Availability.** Assumed. Ticino's hydro yields about 3 600 GWh a year, that is about 410 MW on average.
* **Costs.** Stylised. In 2025 the Italian day-ahead price averaged about
  [116 EUR/MWh](https://en.ilsole24ore.com/art/italia-pays-almost-double-the-price-of-electricity-compared-to-france-and-spain-its-dependence-on-gas-is-a-burden-AIoRBuxD)
  and the Swiss one about [100](https://www.usi.ch/en/feeds/34486), so Italy was *not* the cheap option.
  We picture a spring midday with an Italian price dip, so that the CO$_2$ cap has something to do. Gas is hypothetical.
"""),
md("We wrap the LP in a function, so that the cap $L$, a renewable share and the demand are easy to change."),
code("""
def solve(L=100, min_renew=0.0, demand=D):
    \"\"\"Cheapest mix with average CO2 <= L kg/MWh and renewable share >= min_renew.\"\"\"
    A_ub = [co2]; b_ub = [L * demand] # sum e_i x_i <= L * D
    if min_renew > 0:
        A_ub.append(-renew); b_ub.append(-min_renew * demand) # renewable MWh >= share * D
    return linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=[np.ones(len(cost))], b_eq=[demand],
                   bounds=[(0, a) for a in avail], method="highs")

def show(res):
    print(res.message)
    if res.status == 0:
        for name, amount in zip(sources, res.x):
            print(f"{name:8s} {amount:6.1f} MWh")
        print(f"cost {res.fun:.0f} EUR, average CO2 {co2 @ res.x / res.x.sum():.1f} kg/MWh")

def smallest_cap():
    \"\"\"The lowest average CO2 that any feasible mix can reach.\"\"\"
    res = linprog(co2, A_eq=[np.ones(len(co2))], b_eq=[D], bounds=[(0, a) for a in avail], method="highs")
    return res.fun / D if res.status == 0 else np.nan

show(solve(L=1e9)) # no CO2 limit
show(solve(L=100))
"""),
md("## What if we tighten the cap?"),
code("""
def min_cost(L):
    res = solve(L)
    return res.fun if res.status == 0 else np.nan # nan if infeasible

caps = [250, 150, 100, 75, 50, 40, 30, 28, 27]
# caps = np.linspace(27, 250, 50) # more points, for a smoother curve
plt.plot(caps, [min_cost(L) for L in caps], "o-")
plt.axvline(smallest_cap(), color="tab:orange", linestyle="--", label="infeasible below")
plt.xlabel("Cap L (kg CO2 / MWh)"); plt.ylabel("Minimum cost (EUR)"); plt.legend(); plt.grid(True)
plt.show()
"""),
md("""
## The three outcomes

A feasible LP has an optimum, as above. The other two outcomes are infeasible and unbounded.
"""),
code("""
print("L = 0 (every source emits some CO2):")
show(solve(L=0))
print(f"The smallest feasible cap is {smallest_cap():.1f} kg/MWh.")
print()

D_bad = int(avail.sum()) + 80
print(f"Demand {D_bad} MWh (the sources supply only {avail.sum()}):")
show(solve(L=100, demand=D_bad))
print()

print("Unbounded: no availability limits, and maximise the profit from selling at 80 EUR/MWh:")
print(linprog(-(80 - cost), bounds=[(0, None)] * len(cost), method="highs").message)
"""),
md("""
## Dual values

`linprog` also returns a **dual value** (`marginals`) for each constraint: how much the minimum cost changes when its
right-hand side grows by one unit.
"""),
code("""
res = solve(L=100)
if res.status == 0:
    print(f"Demand:  {res.eqlin.marginals[0]:+.1f} EUR per extra MWh")
    print(f"CO2 cap: {res.ineqlin.marginals[0] * 1000:+.1f} EUR per extra tonne of CO2 allowed")
else:
    print(res.message)
"""),
md("""
## Tasks

Change the data cell, then rerun all cells. For the questions below, call `show(solve(...))` in a new cell.

1. Require at least 75 % renewable electricity: `show(solve(L=100, min_renew=0.75))`. What changes, and what does it cost? What is the largest share that is still feasible?
2. Make Italian imports cheaper or dirtier. When does the planner stop importing?
3. Set the availability of the Swiss grid to 100 (`avail[3] = 100`). How does the smallest feasible cap change?
4. Add a seventh source: a new entry in every array and a new name in `sources`.
"""),
]

NOTEBOOKS = {"01-diet": diet, "02-maxflow": flow, "03-electricity": elec}

# ----------------------------------------------------------------------------- live-coding versions
# Same notebooks with the objective and the constraints left out (`...`), to be written live in class.
def live(cells, title_old, marker, replacement):
    """Replace the code cell containing `marker` by the cells in `replacement`, and tag the title."""
    out, done = [], False
    for kind, text in cells:
        if kind == "code" and marker in text and not done:
            out.extend(replacement); done = True
        elif kind == "md" and text.lstrip().startswith(title_old):
            out.append((kind, text.replace(title_old, title_old + " (live coding)", 1)))
        else:
            out.append((kind, text))
    assert done, marker
    return out

diet_live = live(diet, "# 1. The diet problem", "res = linprog(c=calories", [
code("""
# Variables: x[i] is the amount of food i, in the order of `foods`. linprog creates them for us.

objective = ...      # minimise the total calories
A_ub = ...           # the nutrient constraints are ">=", so negate them to get "<="
b_ub = ...
bounds = ...         # 0 <= x_i <= 5 for each food

res = linprog(objective, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
"""),
code("""
print(res.message)
if res.status == 0: # res.x and res.fun exist only if the LP has an optimum
    for f, amount in zip(foods, res.x):
        print(f"{f:8s} {100 * amount:6.0f} g")
    print(f"calories: {res.fun:.0f} kcal")
"""),
])

flow_live = live(flow, "# 2. Maximum flow as a linear program", "objective = np.zeros(m)", [
code("""
# Variables: one f(e) for each edge, in the order of E. linprog creates them for us.

objective = ...      # minimise -v(f)
A_eq, b_eq = ..., ... # conservation: one equality row for each vertex other than s and t
bounds = ...          # capacity: 0 <= f(e) <= c(e)

res = linprog(objective, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
f = res.x             # f[k] is the flow f(e) on the k-th edge of E
"""),
code("""
print("value v(f):", -res.fun)
for k, (tail, head, cap) in enumerate(E):
    print(f"{tail}->{head}: {f[k]:4.1f} / {cap}")
"""),
])

elec_live = live(elec, "# 3. Blending electricity for a toy Ticino grid", "def solve(L=100", [
code("""
def solve(L=100, min_renew=0.0, demand=D):
    \"\"\"Cheapest mix with average CO2 <= L kg/MWh and renewable share >= min_renew.\"\"\"
    # Variables: x[i] is the MWh produced by source i, in the order of `sources`.
    objective = ...          # minimise the total cost
    A_ub, b_ub = ..., ...    # the CO2 cap (linear form) and, if min_renew > 0, the renewable share
    A_eq, b_eq = ..., ...    # the demand
    bounds = ...             # availability: 0 <= x_i <= u_i
    return linprog(objective, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

def show(res):
    print(res.message)
    if res.status == 0:
        for name, amount in zip(sources, res.x):
            print(f"{name:8s} {amount:6.1f} MWh")
        print(f"cost {res.fun:.0f} EUR, average CO2 {co2 @ res.x / res.x.sum():.1f} kg/MWh")

def smallest_cap():
    \"\"\"The lowest average CO2 that any feasible mix can reach.\"\"\"
    res = linprog(co2, A_eq=[np.ones(len(co2))], b_eq=[D], bounds=[(0, a) for a in avail], method="highs")
    return res.fun / D if res.status == 0 else np.nan

show(solve(L=1e9)) # no CO2 limit
show(solve(L=100))
"""),
])

ALL = {name: (name, cells) for name, cells in NOTEBOOKS.items()}
ALL.update({"01-diet-live": ("01-diet", diet_live), "02-maxflow-live": ("02-maxflow", flow_live),
            "03-electricity-live": ("03-electricity", elec_live)})

import sys
selected = sys.argv[1:] or list(ALL)
for name, (folder_name, cells) in ALL.items():
    if name not in selected:
        continue
    if name == "01-diet" and "01-diet" not in sys.argv[1:]:
        print("skipping 01-diet (hand-edited, approved); name it explicitly to rebuild")
        continue
    folder = ROOT / folder_name
    folder.mkdir(exist_ok=True)
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [nbf.v4.new_markdown_cell(s) if kind == "md" else nbf.v4.new_code_cell(s) for kind, s in cells]
    nbf.write(nb, folder / f"{name}.ipynb")
    out = []
    for kind, s in cells:
        if kind == "code" and s.startswith("# Only needed in the browser"):
            continue
        if kind == "md":
            out.append("# %% [markdown]\n" + "\n".join("# " + l if l else "#" for l in s.splitlines()))
        else:
            out.append("# %%\n" + s)
    (folder / f"{name}.py").write_text("\n\n".join(out) + "\n")
print("built", [n for n in ALL if n in selected])
