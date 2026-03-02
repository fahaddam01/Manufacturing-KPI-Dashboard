# Manufacturing KPI Dashboard

End-to-end manufacturing analytics pipeline built on 18 months of MES production data across 10 machines and 3 product lines. Covers KPI modeling, Statistical Process Control, equipment health scoring, and predictive maintenance flagging — with Power BI-ready output tables and a full Jupyter notebook walkthrough.

---

## What This Covers

| Module | Methods |
|---|---|
| **KPI Modeling** | Yield, throughput, WIP, cycle time, OEE (Availability × Performance × Quality) |
| **Statistical Process Control** | Shewhart X-bar control charts, Western Electric rules, CUSUM shift detection |
| **Process Capability** | Cp, Cpk — process spread and centering per machine |
| **Machine Health Scoring** | Composite score (yield 35%, uptime 30%, defect rate 20%, downtime 15%) |
| **Predictive Maintenance** | Rolling 21-day yield slope regression, degradation flags |
| **Reliability Analysis** | MTBF, MTTR, availability per machine |
| **Pareto Analysis** | Identifies the 20% of machines driving 80% of downtime |
| **Executive Scorecard** | Fleet-wide summary table with status flags per machine |

---

## Repo Structure

```
manufacturing-kpi-dashboard/
├── data/
│   ├── production_metrics.csv          # Raw MES data — 32,000+ records
│   ├── production_enriched.csv         # With OEE components computed
│   ├── kpi_yield.csv                   # Yield KPI output
│   ├── kpi_throughput.csv              # Throughput KPI output
│   ├── kpi_wip.csv                     # WIP trend output
│   ├── kpi_oee.csv                     # OEE by machine × month
│   ├── spc_control_chart.csv           # Control limits + violation flags
│   ├── spc_cusum_summary.csv           # CUSUM alarm summary per machine
│   ├── spc_capability.csv              # Cp/Cpk process capability report
│   ├── machine_health_scores.csv       # Composite health scores
│   ├── maintenance_mtbf_mttr.csv       # MTBF, MTTR, availability
│   ├── predictive_flags.csv            # Predictive maintenance recommendations
│   ├── downtime_pareto.csv             # Pareto downtime analysis
│   └── executive_scorecard.csv         # Full fleet scorecard
├── notebooks/
│   └── analysis.ipynb                  # 12-section walkthrough with charts
├── src/
│   ├── kpi_models.py                   # Core KPI calculations
│   ├── statistical_process_control.py  # SPC: control charts, CUSUM, Cp/Cpk
│   └── maintenance_analysis.py         # MTBF/MTTR, health scoring, predictive flags
└── README.md
```

---

## Key Metrics

### OEE Framework
```
OEE = Availability × Performance × Quality

Availability = actual_uptime_hr / planned_uptime_hr
Performance  = throughput_units / theoretical_max_throughput
Quality      = yield_pct / 100

World-class benchmark: OEE >= 85%
Internal target: OEE >= 65%
```

### Control Chart Limits (Shewhart X-bar)
```
UCL = mean + 3*sigma    Upper Control Limit
LCL = mean - 3*sigma    Lower Control Limit
UWL = mean + 2*sigma    Upper Warning Line
LWL = mean - 2*sigma    Lower Warning Line
```

### Process Capability
```
Cp  = (USL - LSL) / 6*sigma       spread capability
Cpk = min((USL-mu)/3*sigma, (mu-LSL)/3*sigma)   centering capability

Capable threshold:   Cpk >= 1.33
Minimum acceptable:  Cpk >= 1.00
```

### Machine Health Score Weights
```
Yield Quality      35%
Uptime Efficiency  30%
Defect Rate (inv)  20%
Downtime Freq (inv) 15%

>= 80  Healthy
60-79  Monitor
< 60   Action Required
```

---

## Dataset

- **32,770 production records** across 10 machines, 3 product lines, 2 shifts
- **18-month period** (Jan 2023 – Jun 2024), sampled every 4 hours
- Machine-specific baselines simulate realistic performance variance
- Seasonal degradation events embedded for targeted machines in months 3 and 9

---

## Stack

- **Python** — Pandas, NumPy, scikit-learn, Matplotlib, Seaborn
- **Methods** — Z-score anomaly detection, CUSUM, linear regression, Cp/Cpk
- **Output** — Power BI-ready CSV flat files, star schema compatible

---

## Run It

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
cd src
python kpi_models.py
python statistical_process_control.py
python maintenance_analysis.py
```

Or open `notebooks/analysis.ipynb` for the full 12-section annotated walkthrough.
