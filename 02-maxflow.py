# %% [markdown]
# # 2. Maximum flow as a linear program
#
# Send as much as possible from a source $s$ to a sink $t$ through a network, without exceeding the capacities of the edges.
#
# **Data**
#
# * $G=(V,E)$: a directed graph.
# * $c(e)$: the capacity of edge $e$.
#
# **Model**
#
# * **Variables.** $f(e)$ for each edge $e \in E$, the flow on that edge.
# * **Objective.** Maximise the value $v(f) = \sum_{e \text{ out of } s} f(e)$.
# * **Constraints.**
#   * Capacity: for each $e \in E$, $0 \le f(e) \le c(e)$.
#   * Conservation: for each $v \in V - \{s,t\}$, $\sum_{e \text{ in to } v} f(e) = \sum_{e \text{ out of } v} f(e)$.
#
# This is a different network from the homework.

# %%
import itertools
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

def draw_network(E, pos, flow=None, highlight=(), title=""):
    """Draw the network. Edge labels are c(e), or f(e)/c(e) if a flow is given.
    The line width grows with the flow. The edges in `highlight`, a list of (tail, head) pairs, are drawn in orange."""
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

# %%
V = ["s", "u", "v", "w", "x", "t"]                                     # the vertices
E = [("s", "u", 10), ("s", "v", 6), ("u", "w", 5), ("u", "x", 4), ("v", "u", 3),
     ("v", "x", 7), ("w", "t", 8), ("x", "w", 2), ("x", "t", 6)]       # the edges (tail, head, c(e))
m = len(E)

# Where each vertex is drawn. Give every vertex a position.
pos = {"s": (0, 1), "u": (2, 2), "v": (2, 0), "w": (4, 2), "x": (4, 0), "t": (6, 1)}

# %%
draw_network(E, pos, title="Capacities c(e)")

# %% [markdown]
# `linprog` minimises, so we **minimise** $-v(f)$. There is one equality row for each vertex other than $s$ and $t$ (conservation).

# %%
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

# %%
draw_network(E, pos, f, title=f"Flow f(e) / capacity c(e), value {-res.fun:.0f}")

# %% [markdown]
# ## The dual shows the minimum cut
#
# Each capacity bound has a **dual value**. The edges with a nonzero dual value are exactly the edges of a minimum cut.
# We check this against brute force: try every s-t cut $(A,B)$, that is every set $A \ni s$ with $t \notin A$.

# %%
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

# %% [markdown]
# ## Tasks
#
# Change the data cell, then rerun all cells.
#
# 1. Change a capacity in `E`, for example `("u", "w", 5)` to `("u", "w", 7)`. Does the flow value change? Which edges are now in the cut?
# 2. Add an edge to `E` between two existing vertices, for example `("w", "x", 3)`. What changes?
# 3. Why do the flows come out as whole numbers although `linprog` works with real numbers? (Hint: the lecture on integrality.)
