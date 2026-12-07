# %% [markdown]
# # 3. Blending electricity for a toy Ticino grid (live coding)
#
# In one spring hour Ticino needs $D = 350$ MWh. Six sources can supply it. Choose how much each produces, at minimum cost,
# with an average of at most $L$ kg CO$_2$ per MWh.
#
# **Data**
#
# * $c_i$: the cost of one MWh from source $i$.
# * $e_i$: the CO$_2$ emitted per MWh from source $i$.
# * $u_i$: the MWh that source $i$ can supply in the hour.
#
# **Model**
#
# * **Variables.** $x_i \ge 0$, the MWh produced by source $i$.
# * **Objective.** Minimise the total cost, $\sum_i c_i x_i$.
# * **Constraints.**
#   * Demand: $\sum_i x_i = D$.
#   * Availability: $x_i \le u_i$ for each source $i$.
#   * CO$_2$: the average $\sum_i e_i x_i / \sum_i x_i \le L$ is not linear as written. Multiplying by the constant $D$ gives the linear constraint $\sum_i e_i x_i \le L\,D$.
#
# This is not how a real grid is run. Real operators plan all hours together, handle storage, network limits,
# start-up costs (integer decisions) and markets. Here there is one hour, linear costs and one planner.
# The numbers are partly sourced and partly assumed (see below).

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

# %%
sources = ["dams", "river", "solar", "CH grid", "Italy", "gas"]
cost  = np.array([ 90,  30,  10, 100,  70, 150])   # c_i: EUR per MWh   (stylised, see the note below)
co2   = np.array([ 24,  24,  41,  30, 286, 490])   # e_i: kg CO2 per MWh (lifecycle, see the sources below)
avail = np.array([150,  60,  60, 200, 250, 100])   # u_i: MWh available in the hour
renew = np.array([  1,   1,   1,   0,   0,   0])   # 1 if renewable
D = 350                                            # MWh demanded

# %% [markdown]
# ### Where the numbers come from
#
# * **Demand.** Ticino's final electricity consumption in 2024 was about 3 191 GWh, which is about 364 MWh in an average hour
#   ([Ufficio dell'energia, energy balance](https://www.oasi.ti.ch/web/data/pdf/energy/Sintesi_bilancio.pdf)).
# * **CO$_2$ intensities** (kg per MWh, the same as g per kWh, life cycle). Hydro 24, rooftop solar 41, gas combined cycle 490:
#   [IPCC 2014 medians](https://en.wikipedia.org/wiki/Life-cycle_greenhouse_gas_emissions_of_energy_sources). Swiss grid 30: Swiss production mix,
#   [FOEN 2018](https://www.bafu.admin.ch/dam/bafu/de/dokumente/klima/fachinfo-daten/Umweltbilanz-Strommix-Schweiz-2018-v2.01.pdf).
#   Italy 286: [Electricity Maps, annual mean 2025](https://www.electricitymaps.com/grid-in-review-2025/italy).
# * **Availability.** Assumed. Ticino's hydro yields about 3 600 GWh a year, that is about 410 MW on average.
# * **Costs.** Stylised. In 2025 the Italian day-ahead price averaged about
#   [116 EUR/MWh](https://en.ilsole24ore.com/art/italia-pays-almost-double-the-price-of-electricity-compared-to-france-and-spain-its-dependence-on-gas-is-a-burden-AIoRBuxD)
#   and the Swiss one about [100](https://www.usi.ch/en/feeds/34486), so Italy was *not* the cheap option.
#   We picture a spring midday with an Italian price dip, so that the CO$_2$ cap has something to do. Gas is hypothetical.

# %% [markdown]
# We wrap the LP in a function, so that the cap $L$, a renewable share and the demand are easy to change.

# %%
def solve(L=100, min_renew=0.0, demand=D):
    """Cheapest mix with average CO2 <= L kg/MWh and renewable share >= min_renew."""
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
    """The lowest average CO2 that any feasible mix can reach."""
    res = linprog(co2, A_eq=[np.ones(len(co2))], b_eq=[D], bounds=[(0, a) for a in avail], method="highs")
    return res.fun / D if res.status == 0 else np.nan

show(solve(L=1e9)) # no CO2 limit
show(solve(L=100))

# %% [markdown]
# ## What if we tighten the cap?

# %%
def min_cost(L):
    res = solve(L)
    return res.fun if res.status == 0 else np.nan # nan if infeasible

caps = [250, 150, 100, 75, 50, 40, 30, 28, 27]
# caps = np.linspace(27, 250, 50) # more points, for a smoother curve
plt.plot(caps, [min_cost(L) for L in caps], "o-")
plt.axvline(smallest_cap(), color="tab:orange", linestyle="--", label="infeasible below")
plt.xlabel("Cap L (kg CO2 / MWh)"); plt.ylabel("Minimum cost (EUR)"); plt.legend(); plt.grid(True)
plt.show()

# %% [markdown]
# ## The three outcomes
#
# A feasible LP has an optimum, as above. The other two outcomes are infeasible and unbounded.

# %%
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

# %% [markdown]
# ## Dual values
#
# `linprog` also returns a **dual value** (`marginals`) for each constraint: how much the minimum cost changes when its
# right-hand side grows by one unit.

# %%
res = solve(L=100)
if res.status == 0:
    print(f"Demand:  {res.eqlin.marginals[0]:+.1f} EUR per extra MWh")
    print(f"CO2 cap: {res.ineqlin.marginals[0] * 1000:+.1f} EUR per extra tonne of CO2 allowed")
else:
    print(res.message)

# %% [markdown]
# ## Tasks
#
# Change the data cell, then rerun all cells. For the questions below, call `show(solve(...))` in a new cell.
#
# 1. Require at least 75 % renewable electricity: `show(solve(L=100, min_renew=0.75))`. What changes, and what does it cost? What is the largest share that is still feasible?
# 2. Make Italian imports cheaper or dirtier. When does the planner stop importing?
# 3. Set the availability of the Swiss grid to 100 (`avail[3] = 100`). How does the smallest feasible cap change?
# 4. Add a seventh source: a new entry in every array and a new name in `sources`.
