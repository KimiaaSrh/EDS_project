"""
Home energy management system (Task 11): 24 h MILP that schedules a home battery to minimise the electricity bill.
Based on Practices/practical_14_home_ems_pyomo.ipynb (Pyomo + HiGHS), with the project equipment.

Units: hourly data, so 1 kW for 1 h = 1 kWh. Demand, PV, grid and battery flows in kW; stored energy in kWh;
price in EUR/kWh; bill in EUR.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyomo.environ import (ConcreteModel, Var, NonNegativeReals, Binary, RangeSet, Constraint,
                           Objective, minimize, SolverFactory, value)

DT_H = 1.0  # one hour per time step


@dataclass(frozen=True)
class EMSConfig:
    """Equipment from the task + the assumptions we keep fixed for the whole task."""
    pv_max_kw: float = 5.0             # PV system (task)
    batt_capacity_kwh: float = 10.0    # battery size (task)
    batt_power_max_kw: float = 5.0     # charge and discharge limit (task)
    grid_power_max_kw: float = 5.0     # import and export limit (task)
    e_min: float = 0.5                 # assumption: SoC kept between 5 % and 95 %
    e_max: float = 9.5
    e_initial: float = 5.0             # assumption: start the day half full ...
    e_terminal: float = 5.0            # ... and end the day half full (terminal condition)
    round_trip_efficiency: float = 0.90  # assumption: 90 %, split equally over charging and discharging
    sell_fraction: float = 0.80        # assumption: selling price = 80 % of the buying price
    terminal_fixed: bool = True        # False = no terminal condition (only to show why it is needed)


CFG = EMSConfig()


def optimise_ems(demand, pv, price, cfg=CFG, battery_enabled=True):
    """Solve the 24 h MILP. Returns (schedule DataFrame, bill in EUR).
    Binary variables forbid charging and discharging in the same hour, and importing and exporting in the same hour."""
    D, PV, C = (np.asarray(x, dtype=float) for x in (demand, pv, price))
    n = len(D)
    eta = np.sqrt(cfg.round_trip_efficiency)                 # one-way efficiency
    p_batt = cfg.batt_power_max_kw if battery_enabled else 0.0
    p_grid = cfg.grid_power_max_kw

    m = ConcreteModel()
    m.T = RangeSet(0, n - 1)
    m.Tsoc = RangeSet(0, n)
    m.buy = Var(m.T, within=NonNegativeReals)
    m.sell = Var(m.T, within=NonNegativeReals)
    m.ch = Var(m.T, within=NonNegativeReals)
    m.dis = Var(m.T, within=NonNegativeReals)
    m.pv_used = Var(m.T, within=NonNegativeReals)            # PV may be curtailed
    m.E = Var(m.Tsoc, bounds=(cfg.e_min, cfg.e_max))         # stored energy at the START of hour t
    m.batt_mode = Var(m.T, within=Binary)                    # 1 = charging allowed, 0 = discharging allowed
    m.grid_mode = Var(m.T, within=Binary)                    # 1 = import allowed, 0 = export allowed

    # Objective (1): cost of buying minus revenue from selling
    m.obj = Objective(expr=sum((C[t] * m.buy[t] - cfg.sell_fraction * C[t] * m.sell[t]) * DT_H for t in m.T),
                      sense=minimize)

    # Power balance: what comes in = what goes out, every hour
    m.balance = Constraint(m.T, rule=lambda m, t: m.buy[t] - m.sell[t] + m.dis[t] - m.ch[t] + m.pv_used[t] == D[t])
    m.pv_limit = Constraint(m.T, rule=lambda m, t: m.pv_used[t] <= min(PV[t], cfg.pv_max_kw))
    # Battery energy: losses on the way in and on the way out
    m.soc_step = Constraint(m.T, rule=lambda m, t: m.E[t + 1] == m.E[t] + eta * m.ch[t] * DT_H - m.dis[t] / eta * DT_H)
    # Power limits + no simultaneous charge/discharge and import/export (big-M with the power limit)
    m.ch_limit = Constraint(m.T, rule=lambda m, t: m.ch[t] <= p_batt * m.batt_mode[t])
    m.dis_limit = Constraint(m.T, rule=lambda m, t: m.dis[t] <= p_batt * (1 - m.batt_mode[t]))
    m.buy_limit = Constraint(m.T, rule=lambda m, t: m.buy[t] <= p_grid * m.grid_mode[t])
    m.sell_limit = Constraint(m.T, rule=lambda m, t: m.sell[t] <= p_grid * (1 - m.grid_mode[t]))
    # Initial and terminal state of charge
    m.start = Constraint(expr=m.E[0] == cfg.e_initial)
    if cfg.terminal_fixed:
        m.end = Constraint(expr=m.E[n] == cfg.e_terminal)

    result = SolverFactory("appsi_highs").solve(m)
    assert str(result.solver.termination_condition) == "optimal", result.solver.termination_condition

    get = lambda var: np.array([value(var[t]) for t in m.T])
    E = np.array([value(m.E[t]) for t in m.Tsoc])
    schedule = pd.DataFrame({
        "Demand": D, "PV": PV, "Price": C,
        "PV used": get(m.pv_used), "Grid import": get(m.buy), "Grid export": get(m.sell),
        "Battery charge": get(m.ch), "Battery discharge": get(m.dis),
        "SoC start (kWh)": E[:-1], "SoC end (kWh)": E[1:],
    })
    schedule["PV curtailed"] = schedule["PV"] - schedule["PV used"]
    return schedule.round(9), float(value(m.obj))


def check_solution(out, cfg=CFG, tol=1e-6):
    """Independent check that the schedule is physically possible (from the practical)."""
    eta = np.sqrt(cfg.round_trip_efficiency)
    balance = (out["Grid import"] - out["Grid export"] + out["Battery discharge"] - out["Battery charge"]
               + out["PV used"] - out["Demand"])
    soc = (out["SoC end (kWh)"] - out["SoC start (kWh)"] - eta * out["Battery charge"] * DT_H
           + out["Battery discharge"] * DT_H / eta)
    assert balance.abs().max() < tol, "power balance violated"
    assert soc.abs().max() < tol, "battery energy dynamics violated"
    assert (out["Battery charge"] * out["Battery discharge"]).abs().max() < tol, "charging and discharging at once"
    assert (out["Grid import"] * out["Grid export"]).abs().max() < tol, "importing and exporting at once"
    assert out["PV curtailed"].min() > -tol
    assert out[["Grid import", "Grid export"]].max().max() <= cfg.grid_power_max_kw + tol
    assert out[["Battery charge", "Battery discharge"]].max().max() <= cfg.batt_power_max_kw + tol
    assert out["SoC end (kWh)"].between(cfg.e_min - tol, cfg.e_max + tol).all()
    assert abs(out["SoC start (kWh)"].iloc[0] - cfg.e_initial) < tol
    if cfg.terminal_fixed:
        assert abs(out["SoC end (kWh)"].iloc[-1] - cfg.e_terminal) < tol
    return True


def execute_plan(plan, actual_demand, cfg=CFG):
    """What really happens when the battery follows a plan that was made with a demand FORECAST.

    Simple rule-based controller (no re-optimisation):
    1. Each hour the battery charges/discharges as planned and the grid covers the forecast error.
       If that would break the grid limit (5 kW) or the SoC bounds, the battery power is changed just enough
       to stay feasible.
    2. The same terminal condition as in the plan must hold: in the last hour the battery is charged (or
       discharged) to the terminal SoC. If the grid limit does not allow it, the missing energy is charged in
       the latest earlier hours that still have spare grid capacity.
    Because the executed schedule satisfies every constraint of the perfect-information problem,
    its bill can never be lower than the perfect-information bill.
    Returns a dict with the executed bill (EUR), the executed schedule and a few diagnostics."""
    D = np.asarray(actual_demand, dtype=float)
    C = plan["Price"].to_numpy()
    PV = plan["PV"].to_numpy()
    n = len(D)
    eta = np.sqrt(cfg.round_trip_efficiency)
    g_max, b_max = cfg.grid_power_max_kw, cfg.batt_power_max_kw
    planned = (plan["Battery charge"] - plan["Battery discharge"]).to_numpy()   # + charge, - discharge
    pv_used = plan["PV used"].to_numpy().copy()

    def stored(b):            # change of stored energy for battery power b (losses both ways)
        return eta * b if b >= 0 else b / eta

    # ---- step 1: follow the plan hour by hour, stay inside the limits
    b = np.zeros(n)
    E = cfg.e_initial
    for t in range(n):
        want = planned[t]
        if t == n - 1 and cfg.terminal_fixed:          # last hour: reach the terminal SoC
            gap = cfg.e_terminal - E
            want = gap / eta if gap >= 0 else gap * eta
        grid = D[t] - pv_used[t] + want
        want -= max(grid - g_max, 0)                    # too much import -> charge less
        want += max(-g_max - grid, 0)                   # too much export -> charge more
        want = np.clip(want, -b_max, b_max)
        want = min(want, (cfg.e_max - E) / eta) if want >= 0 else max(want, (cfg.e_min - E) * eta)
        b[t] = want
        E += stored(want)

    # ---- step 2: if the battery is still below the terminal SoC, charge the rest in the latest possible hours
    missing = cfg.e_terminal - E if cfg.terminal_fixed else 0.0
    for t in range(n - 1, -1, -1):
        if missing <= 1e-9:
            break
        soc_path = cfg.e_initial + np.cumsum([stored(x) for x in b])
        gain = min(missing, cfg.e_max - soc_path[t:].max())          # energy we can still add at hour t
        # battery power increase that adds `gain` kWh (less discharging first, then charging)
        less_discharge = min(max(-b[t], 0), gain * eta)
        increase = less_discharge + (gain - less_discharge / eta) / eta
        increase = max(0.0, min(increase, g_max - (D[t] - pv_used[t] + b[t]), b_max - b[t]))
        before = stored(b[t])
        b[t] += increase
        missing -= stored(b[t]) - before

    # ---- step 3: grid exchange and bill
    grid = D - pv_used + b
    spare_pv = np.minimum(np.maximum(grid, 0), PV - pv_used)      # free PV left over: use it before buying
    pv_used, grid = pv_used + spare_pv, grid - spare_pv
    curtail = np.maximum(-g_max - grid, 0)                          # too much export: curtail PV
    pv_used, grid = pv_used - curtail, grid + curtail
    soc = cfg.e_initial + np.cumsum([stored(x) for x in b])
    out = pd.DataFrame({
        "Demand": D, "PV": PV, "Price": C, "PV used": pv_used,
        "Grid import": np.maximum(grid, 0), "Grid export": np.maximum(-grid, 0),
        "Battery charge": np.maximum(b, 0), "Battery discharge": np.maximum(-b, 0),
        "SoC start (kWh)": np.r_[cfg.e_initial, soc[:-1]], "SoC end (kWh)": soc,
    })
    out["PV curtailed"] = out["PV"] - out["PV used"]
    bill = float(np.sum((C * out["Grid import"] - cfg.sell_fraction * C * out["Grid export"]) * DT_H))
    return {"bill": bill, "schedule": out,
            "changed_hours": int((np.abs(b - planned) > 1e-6).sum()),
            "terminal_gap_kwh": float(soc[-1] - cfg.e_terminal),
            "grid_limit_ok": bool(np.abs(grid).max() <= g_max + 1e-6)}
