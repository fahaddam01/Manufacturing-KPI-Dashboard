"""
manufacturing-kpi-dashboard
statistical_process_control.py

Implements Statistical Process Control (SPC) methods for manufacturing
quality monitoring. Includes Shewhart control charts (X-bar, R-chart),
CUSUM (Cumulative Sum) for shift detection, and Western Electric
rule violation flagging.
"""

import pandas as pd
import numpy as np
from typing import Tuple


# -------------------------------------------------------------------
# CONTROL CHART LIMITS
# -------------------------------------------------------------------

def compute_control_limits(
    series: pd.Series,
    sigma: float = 3.0
) -> dict:
    """
    Compute X-bar control chart limits.
    UCL = mean + sigma * std
    LCL = mean - sigma * std
    """
    mu  = series.mean()
    std = series.std()
    return {
        'mean'  : round(mu, 4),
        'std'   : round(std, 4),
        'ucl'   : round(mu + sigma * std, 4),
        'lcl'   : round(mu - sigma * std, 4),
        'uwl'   : round(mu + 2 * std, 4),  # Warning line (+2σ)
        'lwl'   : round(mu - 2 * std, 4),  # Warning line (-2σ)
    }


def apply_control_chart(df: pd.DataFrame, metric: str, group_col: str = 'machine_id') -> pd.DataFrame:
    """
    Apply Shewhart X-bar control limits per group.
    Returns dataframe with control limits and violation flags.
    """
    results = []
    for group, grp in df.groupby(group_col):
        limits = compute_control_limits(grp[metric])
        temp = grp[['timestamp', group_col, 'product_line', metric]].copy()
        temp['mean']         = limits['mean']
        temp['ucl']          = limits['ucl']
        temp['lcl']          = limits['lcl']
        temp['uwl']          = limits['uwl']
        temp['lwl']          = limits['lwl']
        temp['out_of_control'] = (
            (temp[metric] > limits['ucl']) | (temp[metric] < limits['lcl'])
        ).astype(int)
        results.append(temp)
    return pd.concat(results).reset_index(drop=True)


# -------------------------------------------------------------------
# WESTERN ELECTRIC RULES
# -------------------------------------------------------------------

def western_electric_rules(series: pd.Series, limits: dict) -> pd.Series:
    """
    Flags violations of the 4 main Western Electric SPC rules:
      Rule 1: 1 point beyond 3σ
      Rule 2: 2 of 3 consecutive points beyond 2σ (same side)
      Rule 3: 4 of 5 consecutive points beyond 1σ (same side)
      Rule 4: 8 consecutive points on same side of center line
    Returns integer flag series (0 = in control, rule number = violation).
    """
    mu  = limits['mean']
    std = limits['std']
    s   = series.values
    flags = np.zeros(len(s), dtype=int)

    for i in range(len(s)):
        z = (s[i] - mu) / std

        # Rule 1: beyond 3σ
        if abs(z) > 3:
            flags[i] = 1
            continue

        # Rule 2: 2 of 3 beyond 2σ same side
        if i >= 2:
            window = (s[i-2:i+1] - mu) / std
            if np.sum(window > 2) >= 2 or np.sum(window < -2) >= 2:
                flags[i] = 2
                continue

        # Rule 3: 4 of 5 beyond 1σ same side
        if i >= 4:
            window = (s[i-4:i+1] - mu) / std
            if np.sum(window > 1) >= 4 or np.sum(window < -1) >= 4:
                flags[i] = 3
                continue

        # Rule 4: 8 consecutive same side of mean
        if i >= 7:
            window = s[i-7:i+1] - mu
            if np.all(window > 0) or np.all(window < 0):
                flags[i] = 4

    return pd.Series(flags, index=series.index)


def apply_we_rules(df: pd.DataFrame, metric: str, group_col: str = 'machine_id') -> pd.DataFrame:
    """Apply Western Electric rules per machine group."""
    results = []
    for group, grp in df.groupby(group_col):
        grp = grp.sort_values('timestamp').copy()
        limits = compute_control_limits(grp[metric])
        grp['we_rule_violation'] = western_electric_rules(grp[metric], limits).values
        grp['we_violation_desc'] = grp['we_rule_violation'].map({
            0: 'In Control',
            1: 'Rule 1: Beyond 3σ',
            2: 'Rule 2: 2/3 beyond 2σ',
            3: 'Rule 3: 4/5 beyond 1σ',
            4: 'Rule 4: 8 same side',
        })
        results.append(grp)
    return pd.concat(results).reset_index(drop=True)


# -------------------------------------------------------------------
# CUSUM — CUMULATIVE SUM FOR SHIFT DETECTION
# -------------------------------------------------------------------

def cusum(series: pd.Series, target: float = None, k: float = 0.5, h: float = 4.0) -> pd.DataFrame:
    """
    Two-sided CUSUM control chart for detecting sustained mean shifts.
    
    Parameters:
      target : reference value (default = series mean)
      k      : allowance / slack (typically 0.5σ)
      h      : decision interval (typically 4–5σ)
    
    Returns cumulative sums C+ and C- with alarm flags.
    """
    if target is None:
        target = series.mean()
    std = series.std()

    c_plus  = np.zeros(len(series))
    c_minus = np.zeros(len(series))
    alarm   = np.zeros(len(series), dtype=int)

    for i, val in enumerate(series):
        xi = (val - target) / std
        c_plus[i]  = max(0, (c_plus[i-1]  if i > 0 else 0) + xi - k)
        c_minus[i] = max(0, (c_minus[i-1] if i > 0 else 0) - xi - k)
        if c_plus[i] > h or c_minus[i] > h:
            alarm[i] = 1

    return pd.DataFrame({
        'index'   : series.index,
        'value'   : series.values,
        'c_plus'  : c_plus.round(4),
        'c_minus' : c_minus.round(4),
        'alarm'   : alarm,
        'ucl'     : h,
    })


def apply_cusum_by_machine(df: pd.DataFrame, metric: str = 'yield_pct') -> pd.DataFrame:
    """Run CUSUM analysis per machine, return alarm summary."""
    rows = []
    for machine, grp in df.groupby('machine_id'):
        grp = grp.sort_values('timestamp')
        result = cusum(grp[metric].reset_index(drop=True))
        alarm_pct = result['alarm'].mean() * 100
        rows.append({
            'machine_id'       : machine,
            'metric'           : metric,
            'mean'             : round(grp[metric].mean(), 2),
            'std'              : round(grp[metric].std(), 2),
            'cusum_alarms'     : int(result['alarm'].sum()),
            'alarm_rate_pct'   : round(alarm_pct, 2),
            'status'           : 'ACTION' if alarm_pct > 5 else ('MONITOR' if alarm_pct > 2 else 'OK'),
        })
    return pd.DataFrame(rows).sort_values('alarm_rate_pct', ascending=False)


# -------------------------------------------------------------------
# PROCESS CAPABILITY
# -------------------------------------------------------------------

def process_capability(series: pd.Series, lsl: float, usl: float) -> dict:
    """
    Cp and Cpk — process capability indices.
    Cp  = (USL - LSL) / 6σ                  (spread)
    Cpk = min((USL-μ)/3σ, (μ-LSL)/3σ)      (centering)
    
    Cp/Cpk >= 1.33 considered capable.
    """
    mu  = series.mean()
    std = series.std()
    cp  = (usl - lsl) / (6 * std)
    cpu = (usl - mu)  / (3 * std)
    cpl = (mu - lsl)  / (3 * std)
    cpk = min(cpu, cpl)
    return {
        'mean' : round(mu, 3),
        'std'  : round(std, 3),
        'cp'   : round(cp, 3),
        'cpk'  : round(cpk, 3),
        'capable' : cpk >= 1.33,
    }


def capability_report(df: pd.DataFrame) -> pd.DataFrame:
    """Yield Cp/Cpk per machine. LSL=75%, USL=100%."""
    rows = []
    for machine, grp in df.groupby('machine_id'):
        cap = process_capability(grp['yield_pct'], lsl=75, usl=100)
        cap['machine_id'] = machine
        rows.append(cap)
    return pd.DataFrame(rows)[['machine_id','mean','std','cp','cpk','capable']]


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

if __name__ == '__main__':
    df = pd.read_csv('../data/production_metrics.csv', parse_dates=['timestamp'])

    print("=== Control Chart Analysis ===")
    cc = apply_control_chart(df, 'yield_pct')
    oc = cc[cc['out_of_control'] == 1]
    print(f"Out-of-control points: {len(oc)} ({len(oc)/len(cc)*100:.1f}%)")

    print("\n=== Western Electric Rules ===")
    we = apply_we_rules(df.groupby('machine_id').head(200), 'yield_pct')
    print(we['we_violation_desc'].value_counts())

    print("\n=== CUSUM Alarm Summary ===")
    cusum_summary = apply_cusum_by_machine(df)
    print(cusum_summary.to_string(index=False))

    print("\n=== Process Capability Report ===")
    cap = capability_report(df)
    print(cap.to_string(index=False))

    cc.to_csv('../data/spc_control_chart.csv', index=False)
    cusum_summary.to_csv('../data/spc_cusum_summary.csv', index=False)
    cap.to_csv('../data/spc_capability.csv', index=False)
