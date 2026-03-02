"""
manufacturing-kpi-dashboard
kpi_models.py

Builds KPI models for yield, throughput, WIP, and cycle time
from raw MES production data. Outputs Power BI-ready flat tables.
"""

import pandas as pd
import numpy as np


# -------------------------------------------------------------------
# LOAD
# -------------------------------------------------------------------

def load_production(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=['timestamp'])
    df['date'] = df['timestamp'].dt.date
    df['week'] = df['timestamp'].dt.to_period('W').astype(str)
    df['month'] = df['timestamp'].dt.to_period('M').astype(str)
    print(f"[LOAD] {len(df)} production records across {df['machine_id'].nunique()} machines")
    return df


# -------------------------------------------------------------------
# KPI CALCULATIONS
# -------------------------------------------------------------------

def calc_yield_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """First-pass yield and defect rate by machine and product line."""
    return df.groupby(['month', 'machine_id', 'product_line']).agg(
        avg_yield_pct    = ('yield_pct', 'mean'),
        min_yield_pct    = ('yield_pct', 'min'),
        total_defects    = ('defects', 'sum'),
        total_rework     = ('rework_units', 'sum'),
        defect_rate_pct  = ('defects', lambda x: x.sum() / df.loc[x.index, 'throughput_units'].sum() * 100),
    ).round(2).reset_index()


def calc_throughput_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Throughput volume and shift-level productivity."""
    return df.groupby(['month', 'shift', 'product_line']).agg(
        total_units      = ('throughput_units', 'sum'),
        avg_units_per_run= ('throughput_units', 'mean'),
        run_count        = ('timestamp', 'count'),
    ).round(2).reset_index()


def calc_wip_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """WIP accumulation trends over time."""
    return df.groupby(['date', 'product_line']).agg(
        avg_wip    = ('wip_units', 'mean'),
        max_wip    = ('wip_units', 'max'),
        min_wip    = ('wip_units', 'min'),
    ).round(2).reset_index()


def calc_cycle_time_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Cycle time and uptime efficiency."""
    df = df.copy()
    df['uptime_efficiency_pct'] = (df['actual_uptime_hr'] / df['planned_uptime_hr'] * 100).clip(0, 100)
    return df.groupby(['month', 'machine_id']).agg(
        avg_cycle_time_min   = ('cycle_time_min', 'mean'),
        avg_uptime_eff_pct   = ('uptime_efficiency_pct', 'mean'),
        total_planned_hr     = ('planned_uptime_hr', 'sum'),
        total_actual_hr      = ('actual_uptime_hr', 'sum'),
    ).round(2).reset_index()


def calc_oee(df: pd.DataFrame) -> pd.DataFrame:
    """
    OEE = Availability × Performance × Quality
    Availability  = actual_uptime / planned_uptime
    Performance   = throughput / theoretical max throughput
    Quality       = yield_pct / 100
    """
    df = df.copy()
    max_throughput = df['throughput_units'].max()
    df['availability'] = (df['actual_uptime_hr'] / df['planned_uptime_hr']).clip(0, 1)
    df['performance']  = (df['throughput_units'] / max_throughput).clip(0, 1)
    df['quality']      = df['yield_pct'] / 100
    df['oee_pct']      = (df['availability'] * df['performance'] * df['quality'] * 100).round(2)

    return df.groupby(['month', 'machine_id', 'product_line']).agg(
        avg_oee_pct      = ('oee_pct', 'mean'),
        avg_availability = ('availability', lambda x: x.mean() * 100),
        avg_performance  = ('performance', lambda x: x.mean() * 100),
        avg_quality      = ('quality', lambda x: x.mean() * 100),
    ).round(2).reset_index()


# -------------------------------------------------------------------
# TREND ANALYSIS
# -------------------------------------------------------------------

def detect_degradation(df: pd.DataFrame, metric: str = 'yield_pct', window: int = 7) -> pd.DataFrame:
    """
    Rolling window trend: flags machines where metric has declined
    more than 5 percentage points over the rolling window.
    """
    daily = df.groupby(['date', 'machine_id'])[metric].mean().reset_index()
    daily = daily.sort_values(['machine_id', 'date'])
    daily['rolling_avg'] = daily.groupby('machine_id')[metric].transform(
        lambda x: x.rolling(window, min_periods=1).mean()
    )
    daily['delta'] = daily.groupby('machine_id')['rolling_avg'].diff(window)
    daily['degradation_flag'] = (daily['delta'] < -5).astype(int)
    return daily


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

if __name__ == '__main__':
    df = load_production('../data/production_metrics.csv')

    yield_kpis      = calc_yield_kpis(df)
    throughput_kpis = calc_throughput_kpis(df)
    wip_kpis        = calc_wip_kpis(df)
    cycle_kpis      = calc_cycle_time_kpis(df)
    oee             = calc_oee(df)
    degradation     = detect_degradation(df)

    yield_kpis.to_csv('../data/kpi_yield.csv', index=False)
    throughput_kpis.to_csv('../data/kpi_throughput.csv', index=False)
    wip_kpis.to_csv('../data/kpi_wip.csv', index=False)
    cycle_kpis.to_csv('../data/kpi_cycle_time.csv', index=False)
    oee.to_csv('../data/kpi_oee.csv', index=False)
    degradation.to_csv('../data/kpi_degradation_flags.csv', index=False)

    print("\n--- OEE Summary (sample) ---")
    print(oee.head(10).to_string(index=False))
