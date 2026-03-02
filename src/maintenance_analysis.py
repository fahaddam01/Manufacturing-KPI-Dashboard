"""
manufacturing-kpi-dashboard
maintenance_analysis.py

Equipment reliability and maintenance analytics:
  - MTBF (Mean Time Between Failures)
  - MTTR (Mean Time To Repair)
  - Machine Health Scoring
  - Predictive degradation flags using rolling trend analysis
  - Pareto analysis of downtime contributors
"""

import pandas as pd
import numpy as np


# -------------------------------------------------------------------
# FAILURE / DOWNTIME EVENT EXTRACTION
# -------------------------------------------------------------------

def extract_downtime_events(df: pd.DataFrame, threshold_hr: float = 0.5) -> pd.DataFrame:
    """
    Treat records with downtime_hr > threshold as failure events.
    Returns one row per event with duration and machine context.
    """
    events = df[df['downtime_hr'] > threshold_hr][
        ['timestamp', 'machine_id', 'product_line', 'shift', 'downtime_hr', 'yield_pct']
    ].copy()
    events = events.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)
    events['time_to_next_failure'] = events.groupby('machine_id')['timestamp'].diff().dt.total_seconds() / 3600
    return events


# -------------------------------------------------------------------
# MTBF & MTTR
# -------------------------------------------------------------------

def calc_mtbf_mttr(events: pd.DataFrame) -> pd.DataFrame:
    """
    MTBF = total operating time / number of failures
    MTTR = mean downtime duration per failure event
    Availability = MTBF / (MTBF + MTTR)
    """
    result = events.groupby('machine_id').agg(
        failure_count = ('downtime_hr', 'count'),
        total_downtime_hr = ('downtime_hr', 'sum'),
        avg_downtime_hr = ('downtime_hr', 'mean'),   # MTTR proxy
        max_downtime_hr = ('downtime_hr', 'max'),
    ).reset_index()

    # MTBF: total span / failure count (approximate)
    result['mtbf_hr'] = (18 * 30 * 24 / result['failure_count']).round(1)  # 18 months
    result['mttr_hr'] = result['avg_downtime_hr'].round(2)
    result['availability_pct'] = (
        result['mtbf_hr'] / (result['mtbf_hr'] + result['mttr_hr']) * 100
    ).round(2)
    result['failure_rate_per_month'] = (result['failure_count'] / 18).round(2)

    return result[['machine_id','failure_count','mtbf_hr','mttr_hr',
                   'availability_pct','failure_rate_per_month','total_downtime_hr']]


# -------------------------------------------------------------------
# MACHINE HEALTH SCORING
# -------------------------------------------------------------------

def machine_health_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite health score (0–100) per machine based on:
      - Average yield %          (weight: 35%)
      - Uptime efficiency %      (weight: 30%)
      - Defect rate (inverse)    (weight: 20%)
      - Downtime frequency       (weight: 15%)

    Score >= 80: Healthy | 60-79: Monitor | <60: Action Required
    """
    df = df.copy()
    df['uptime_eff'] = (df['actual_uptime_hr'] / df['planned_uptime_hr'] * 100).clip(0, 100)
    df['defect_rate'] = df['defects'] / df['throughput_units'].replace(0, np.nan) * 100

    machine_stats = df.groupby('machine_id').agg(
        avg_yield     = ('yield_pct', 'mean'),
        avg_uptime    = ('uptime_eff', 'mean'),
        avg_defect_rt = ('defect_rate', 'mean'),
        downtime_freq = ('downtime_hr', lambda x: (x > 0.5).mean() * 100),
    ).reset_index()

    # Normalize each component to 0-100
    def norm(s, invert=False):
        mn, mx = s.min(), s.max()
        n = (s - mn) / (mx - mn) * 100 if mx > mn else pd.Series([50.0] * len(s), index=s.index)
        return 100 - n if invert else n

    machine_stats['score_yield']    = norm(machine_stats['avg_yield'])
    machine_stats['score_uptime']   = norm(machine_stats['avg_uptime'])
    machine_stats['score_defect']   = norm(machine_stats['avg_defect_rt'], invert=True)
    machine_stats['score_downtime'] = norm(machine_stats['downtime_freq'], invert=True)

    machine_stats['health_score'] = (
        machine_stats['score_yield']    * 0.35 +
        machine_stats['score_uptime']   * 0.30 +
        machine_stats['score_defect']   * 0.20 +
        machine_stats['score_downtime'] * 0.15
    ).round(1)

    machine_stats['health_status'] = pd.cut(
        machine_stats['health_score'],
        bins=[0, 60, 80, 100],
        labels=['Action Required', 'Monitor', 'Healthy']
    )

    return machine_stats[[
        'machine_id', 'health_score', 'health_status',
        'avg_yield', 'avg_uptime', 'avg_defect_rt', 'downtime_freq'
    ]].sort_values('health_score')


# -------------------------------------------------------------------
# PREDICTIVE DEGRADATION FLAGS
# -------------------------------------------------------------------

def predictive_flags(df: pd.DataFrame, window_days: int = 14, threshold: float = -3.0) -> pd.DataFrame:
    """
    For each machine, compute rolling N-day yield trend slope.
    Negative slope below threshold flags the machine for preventive maintenance.
    Uses linear regression on rolling windows.
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['timestamp']).dt.date
    daily = df.groupby(['date', 'machine_id'])['yield_pct'].mean().reset_index()
    daily['date'] = pd.to_datetime(daily['date'])
    daily = daily.sort_values(['machine_id', 'date'])

    rows = []
    for machine, grp in daily.groupby('machine_id'):
        grp = grp.reset_index(drop=True)
        slopes = []
        for i in range(len(grp)):
            window = grp.iloc[max(0, i - window_days + 1): i + 1]
            if len(window) < 3:
                slopes.append(np.nan)
            else:
                x = np.arange(len(window))
                slope = np.polyfit(x, window['yield_pct'].values, 1)[0]
                slopes.append(round(slope, 4))
        grp['yield_slope'] = slopes
        grp['degradation_flag'] = (grp['yield_slope'] < threshold).astype(int)
        grp['machine_id'] = machine
        rows.append(grp)

    result = pd.concat(rows).reset_index(drop=True)
    summary = result.groupby('machine_id').agg(
        latest_slope         = ('yield_slope', 'last'),
        degradation_days     = ('degradation_flag', 'sum'),
        pct_degraded         = ('degradation_flag', lambda x: x.mean() * 100),
        latest_yield         = ('yield_pct', 'last'),
    ).round(2).reset_index()
    summary['maintenance_flag'] = (summary['latest_slope'] < threshold).astype(int)
    summary['recommendation'] = summary['maintenance_flag'].map({
        1: '⚠ Schedule Preventive Maintenance',
        0: '✓ Normal Operation'
    })
    return summary.sort_values('latest_slope')


# -------------------------------------------------------------------
# PARETO ANALYSIS
# -------------------------------------------------------------------

def pareto_downtime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pareto analysis of downtime by machine.
    Identifies the ~20% of machines driving ~80% of downtime.
    """
    downtime = df.groupby('machine_id')['downtime_hr'].sum().sort_values(ascending=False).reset_index()
    downtime['cumulative_pct'] = (downtime['downtime_hr'].cumsum() / downtime['downtime_hr'].sum() * 100).round(1)
    downtime['pareto_80'] = (downtime['cumulative_pct'] <= 80).astype(int)
    downtime['downtime_pct'] = (downtime['downtime_hr'] / downtime['downtime_hr'].sum() * 100).round(1)
    return downtime


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

if __name__ == '__main__':
    df = pd.read_csv('../data/production_metrics.csv', parse_dates=['timestamp'])

    events = extract_downtime_events(df)
    mtbf_mttr = calc_mtbf_mttr(events)
    health = machine_health_score(df)
    pred_flags = predictive_flags(df)
    pareto = pareto_downtime(df)

    mtbf_mttr.to_csv('../data/maintenance_mtbf_mttr.csv', index=False)
    health.to_csv('../data/machine_health_scores.csv', index=False)
    pred_flags.to_csv('../data/predictive_flags.csv', index=False)
    pareto.to_csv('../data/downtime_pareto.csv', index=False)

    print("=== Machine Health Scores ===")
    print(health[['machine_id','health_score','health_status']].to_string(index=False))

    print("\n=== MTBF / MTTR Summary ===")
    print(mtbf_mttr.to_string(index=False))

    print("\n=== Predictive Maintenance Flags ===")
    print(pred_flags[['machine_id','latest_slope','maintenance_flag','recommendation']].to_string(index=False))
