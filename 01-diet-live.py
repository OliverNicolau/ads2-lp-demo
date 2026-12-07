# %% [markdown]
# # 1. The diet problem (live coding)
#
# Choose how much of each food to eat so that the calories are minimal and the nutrient needs are met.
# This is the example from the lecture, with $d=5$ foods and $n=4$ nutrients. One unit is 100 g.
#
# **Data**
#
# * $c_i$: the calories in one unit of food $i$.
# * $a_{ji}$: the amount of nutrient $j$ in one unit of food $i$.
# * $b_j$: the daily minimum of nutrient $j$.
#
# **Model**
#
# * **Variables.** $x_i \ge 0$ for $1 \le i \le d$, the amount of food $i$.
# * **Objective.** Minimise the total calories, $\sum_i c_i x_i$.
# * **Constraints.** $\sum_i a_{ji}\,x_i \ge b_j$ for $1 \le j \le n$, and $x_i \le 5$ for $1 \le i \le d$.
#
# The nutrient values are rounded and only roughly realistic. This is a modelling exercise, not nutrition advice.

# %%
import numpy as np
from scipy.optimize import linprog

# %%
foods     = ["polenta", "lentils", "cheese", "spinach", "orange"]
calories  = np.array([70, 116, 380, 23, 47])            # c_i, kcal per 100 g

nutrients = ["protein (g)", "calcium (mg)", "iron (mg)", "vitamin C (mg)"]
#         polenta lentils cheese spinach orange
A = np.array([[1.6,  9.0,   28.0,  2.9,  0.9],          # protein
              [3,    19,    1000,  99,   40],           # calcium
              [0.3,  3.3,   0.2,   2.7,  0.1],          # iron
              [0,    1.5,   0,     28,   53]])          # vitamin C
b = np.array([50, 800, 10, 80])                         # daily minimum

# %% [markdown]
# `linprog` always **minimises** and wants constraints of the form `A_ub @ x <= b_ub`. Our nutrient constraints are `>=`, so we multiply both sides by $-1$.

# %%
# Variables: x[i] is the amount of food i, in the order of `foods`. linprog creates them for us.

objective = ...      # minimise the total calories
A_ub = ...           # the nutrient constraints are ">=", so negate them to get "<="
b_ub = ...
bounds = ...         # 0 <= x_i <= 5 for each food

res = linprog(objective, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

# %%
print(res.message)
if res.status == 0: # res.x and res.fun exist only if the LP has an optimum
    for f, amount in zip(foods, res.x):
        print(f"{f:8s} {100 * amount:6.0f} g")
    print(f"calories: {res.fun:.0f} kcal")

# %% [markdown]
# Which nutrient constraints are **tight** (met with equality) and which are **loose**?

# %%
if res.status == 0:
    for name, got, need in zip(nutrients, A @ res.x, b):
        print(f"{name:15s} got {got:7.1f}   need {need:6.1f}   {'tight' if abs(got - need) < 1e-6 else 'loose'}")

# %% [markdown]
# ## Tasks
#
# Change the data cell, then rerun the cells below it.
#
# 1. Raise the iron requirement to 30 mg. What changes?
# 2. Raise the vitamin C requirement to 500 mg. What does `res.message` say, and why?
# 3. Add a food of your own: one more entry in `foods` and `calories`, and one more column in `A`.
# 4. Replace `calories` by invented prices (EUR per 100 g) to minimise the cost instead.
