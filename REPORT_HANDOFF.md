# COGS 188 Final Project — Report & Handoff Guide

**Project Title:** Traffic-Aware Route Planning for a Simulated Robotaxi System
**Repository:** https://github.com/charisscchi/COGS188-Final-Project
**Branch Prepared On:** `charis-report-handoff` (branched from `origin/sumo-simulation`, commit `01dba80`)
**Group Members:** Charis Chi, Krasimira Magdadaro (Krasi), Ran Yao (Tony)

> **Important Status Summary:** All report sections in `FinalProject_Robotaxi_Route_Planning.ipynb` are now drafted, all SUMO test metrics have been independently recalculated from `SUMO Simulation/results/test.csv` and verified against `summary.csv`, and four reproducible PNG figures have been generated in `report_assets/`. No protected directories (`Routing Algorithms/`, `SUMO Simulation/`, `Data Cleanup/`), proposal files, or Git history were modified, and nothing has been committed or pushed.

---

## 1. Completed Work & Evidence Map

### A. Drafted Report Sections (`FinalProject_Robotaxi_Route_Planning.ipynb`)

Every section required by the COGS 188 template has been completed in past/completed scientific prose with no remaining `To be completed` or `Results to add` placeholders:

| Section | Status | Key Content Added / Updated |
|---|---|---|
| **Title & Group Members** | Preserved | Kept exact title, GitHub URL, and all three member names. |
| **Abstract** | Completed (185 words) | Under 200 words; summarizes motivation, 3 algorithms, Lower Manhattan SUMO setup, evaluation protocol, main findings, and key limitations without overclaiming. |
| **Background** | Updated | Preserved citations `[1]`–`[4]`; updated final paragraph to completed-study framing. |
| **Problem Statement** | Updated | Preserved $W_i = t_i^{\text{arrival}} - t_i^{\text{request}}$; aligned scope with controlled SUMO evaluation. |
| **Data** | Completed | Documented NYC DOT Traffic Speeds, 2024 FHV Trip Records (both local 11-row extract and Krasi's 648,221-row extract on `origin/routing-algorithms`), NYC Taxi Zones, OpenStreetMap extract (`687` passenger edges, `861` legal turns), SUMO synthetic congestion, and **explicitly disclosed** that historical NYC datasets were not used in the final SUMO runs. |
| **Proposed Solution** | Completed | Grounded directly in actual code (`road_network.py`, `routing.py`, `traffic_aware.py`, `candidate_routes.py`, `epsilon_greedy.py`, `route_planner.py`, `experiment.py`, `sumo_adapter.py`, `run_experiment.py`), covering Static A* ($h=0$ Dijkstra fallback), Traffic-aware A* (speed capping, missing-speed fallback, shared closures), ε-greedy ($k=3$ candidates, $R = -W_i$, sample-average $Q$ update, train/val/frozen-test split), and SUMO integration. |
| **Evaluation Metrics** | Completed | Clearly distinguished $W_i^{\text{pickup}}$ (includes up to 4.0 s insertion delay), `drive_s` ($T_i^{\text{route}}$), `stopped_in_traffic_s` (SUMO `waitingTime`, speed $\le 0.1\text{ m/s}$), `planning_ms`, completion/timeout rates, paired $\Delta W_i$, and 450 s censored-horizon sensitivity. |
| **Results** | Completed | Tables 1–2, embedded Figures 1–4, baseline results, method comparisons, condition/context heterogeneity, survivorship bias explanation, missing SUMO training/validation artifact disclosure, preliminary synthetic contrast, and planning latency. |
| **Discussion** | Completed | Separated evidence from hypotheses across all 5 subsections: *Interpreting the Result*, *Limitations*, *Future Work*, *Ethics & Privacy*, and *Conclusion*. |
| **Footnotes & AI Attribution** | Completed (Draft) | Preserved `[1]`–`[4]`, added factual citations `[5]`–`[8]` (NYC Open Data, OSM, SUMO), and added a draft *Acknowledgments & AI Attribution* section flagged for team review. |

### B. Independently Recalculated SUMO Test Results

All metrics below were recalculated directly from `SUMO Simulation/results/test.csv` (144 rows: 48 scenarios × 3 methods) and verified to match `SUMO Simulation/results/summary.csv` to full precision:

| Traffic Condition | Method | Completed / Total | Completion Rate | Timeouts (450 s) | Completed Mean Wait (s) | Median Wait (s) | Censored-450 Mean (s) | Mean Drive (s) | Mean Stopped (s) | Mean Plan (ms) | Paired Δ vs. Static (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | Static A* | 43 / 48 | 89.58% | 5 | 176.86 | 142.50 | 205.31 | 176.29 | 106.51 | 1.49 | 0.00 (43 pairs) |
| **All** | Traffic-aware A* | 40 / 48 | 83.33% | 8 | 180.35 | 142.50 | 225.29 | 179.74 | 113.99 | 1.57 | +21.46 (40 pairs) |
| **All** | ε-greedy (frozen) | 46 / 48 | 95.83% | 2 | 179.40 | 90.00 | 190.68 | 178.74 | 109.77 | 3.55 | −0.24 (42 pairs) |
| `light_demand` | Static A* | 24 / 24 | 100.00% | 0 | 183.54 | 142.50 | 183.54 | 183.27 | 119.92 | 1.49 | 0.00 (24 pairs) |
| `light_demand` | Traffic-aware A* | 24 / 24 | 100.00% | 0 | 183.54 | 142.50 | 183.54 | 183.27 | 119.92 | 1.53 | 0.00 (24 pairs) |
| `light_demand` | ε-greedy (frozen) | 23 / 24 | 95.83% | 1 | 143.87 | 84.50 | 156.62 | 143.59 | 80.65 | 3.68 | −28.24 (23 pairs) |
| `slow_corridor` | Static A* | 19 / 24 | 79.17% | 5 | 168.42 | 151.00 | 227.08 | 167.47 | 89.58 | 1.49 | 0.00 (19 pairs) |
| `slow_corridor` | Traffic-aware A* | 16 / 24 | 66.67% | 8 | 175.56 | 140.25 | 267.04 | 174.44 | 105.09 | 1.62 | +53.66 (16 pairs) |
| `slow_corridor` | ε-greedy (frozen) | 23 / 24 | 95.83% | 1 | 214.93 | 253.50 | 224.73 | 213.89 | 138.89 | 3.41 | +33.66 (19 pairs) |

### C. Reproducible Figures Created (`report_assets/`)

- Script: `report_assets/generate_figures.py` (reads `SUMO Simulation/results/test.csv` and `summary.csv` read-only, verifies summary assertions, and outputs 300 DPI PNGs).
- Generated figures:
  1. `report_assets/fig1_completion_reliability.png` — Overall and condition-level pickup completion rates (with exact completion and timeout counts).
  2. `report_assets/fig2_wait_time_comparison.png` — Completed-only pickup waiting-time distributions (boxplots + individual points + means/medians) and wait decomposition (`moving`, `stopped_in_traffic_s`, insertion delay).
  3. `report_assets/fig3_traffic_condition_comparison.png` — Condition-level comparison (`light_demand` vs. `slow_corridor`) alongside all 6 `(pickup_location, condition)` cells to illustrate survivorship bias and route-selection effects.
  4. `report_assets/fig4_paired_differences_by_scenario.png` — Paired waiting-time differences vs. Static A* on jointly completed scenarios plus full 48-scenario outcome concordance.

To regenerate all figures from the repository root:

```bash
.venv/bin/python report_assets/generate_figures.py
```

### D. Repository Status Distinctions & Supporting File Map

| Category | Status | Supporting Files |
|---|---|---|
| **Completed implementations** | Implemented & verified | `Routing Algorithms/{road_network,routing,traffic_aware,candidate_routes,epsilon_greedy,route_planner,experiment,traffic_data}.py`; `SUMO Simulation/{sumo_adapter,run_experiment}.py` |
| **Preliminary synthetic experiments** | Completed & archived | `Routing Algorithms/preliminary_synthetic/{config.json,episodes.csv,summary.csv,paired_test.csv,route_counts.csv,learned_routes.csv,preliminary_plots.png}` (run `synthetic-8074b600213b`, 65 s timeout, $\varepsilon = 0.20$) |
| **Actual SUMO test results** | Saved & verified | `SUMO Simulation/results/test.csv`, `SUMO Simulation/results/summary.csv`, `SUMO Simulation/scenarios.json`, `SUMO Simulation/data/lower-manhattan.{osm,net}.xml` |
| **Historical NYC datasets** | Collected/cleaned, **not** used in SUMO | `Data Cleanup/{data_cleanup.ipynb,DOT_Traffic_Speeds_20261116.csv,2024_High_Volume_FHV_Trip_Data_20261116.csv,NYC_Taxi_Zones_20261115.csv}` (plus 648,221-row `2024_High_Volume_FHV_Trip_Data_20261121.csv` on `origin/routing-algorithms`) |
| **Unverified / missing artifacts** | Not in repository | `SUMO Simulation/results/{training.csv,validation.csv,validation_summary.csv,learned_routes.csv,scenarios.jsonl,manifest.json}` (not committed on `origin/sumo-simulation`) |

---

## 2. Remaining Tasks for Tony (Ran Yao)

1. **Confirm SUMO configuration & interpretations:**
   - Review `SUMO Simulation/scenarios.json` and `SUMO Simulation/sumo_adapter.py` descriptions in `# Data`, `# Proposed Solution`, and `# Results` of `FinalProject_Robotaxi_Route_Planning.ipynb`.
   - Confirm that the explanation of insertion delay (`departure_s - request_s`, up to 4.0 s when background vehicles occupy `start_edge`), `variableSpeedSign` bottleneck scaling (`forecast_factor = 0.36` vs. `actual_range = [0.23, 0.49]`), and `waitingTime` (`stopped_in_traffic_s`) accurately describes your SUMO run.
2. **Provide or regenerate missing intermediate SUMO artifacts:**
   - Check your local machine for the remaining files produced by `SUMO Simulation/run_experiment.py` that were not uploaded in commit `01dba80`:
     - `SUMO Simulation/results/training.csv`
     - `SUMO Simulation/results/validation.csv`
     - `SUMO Simulation/results/validation_summary.csv`
     - `SUMO Simulation/results/learned_routes.csv`
     - `SUMO Simulation/results/scenarios.jsonl`
     - `SUMO Simulation/results/manifest.json`
   - If unavailable locally, rerun the experiment in your SUMO environment to verify full reproducibility and capture those files:
     ```bash
     python "SUMO Simulation/run_experiment.py"
     ```
     (Check `git diff "SUMO Simulation/results/test.csv"` afterward to verify deterministic match against the already-saved test CSV.)
3. **Confirm winning ε and evaluation procedure:**
   - Once `validation_summary.csv` / `manifest.json` is available, fill in the exact selected ε from `{0.05, 0.20, 0.50}` and, if helpful, add a concise validation table/sentence in `# Results` Section 5.
   - Verify what happened during the 10 `laguardia-wooster/slow_corridor` training episodes that caused frozen ε-greedy to pick the 414.39 m (265.50 s) detour over Static's 416.01 m (87.19 s) route.
4. **Review results & limitations:**
   - Confirm the `# Results` and `# Discussion` sections accurately state your observations and do not misinterpret any SUMO behavior.

---

## 3. Remaining Tasks for Krasi (Krasimira Magdadaro)

1. **Verify the latest FHV dataset and preprocessing (`origin/routing-algorithms`):**
   - Inspect your commit `215c409` on `origin/routing-algorithms` (`Data Cleanup/2024_High_Volume_FHV_Trip_Data_20261121.csv` with 648,221 rows and updated `Data Cleanup/data_cleanup.ipynb`).
   - Confirm whether `2024_High_Volume_FHV_Trip_Data_20261121.csv` is intended to replace `2024_High_Volume_FHV_Trip_Data_20261116.csv` in the final repository, and check row 0 of `data_cleanup.ipynb` (where `RQ_date/RQ_time = 08/01/2024 12:00:00 AM` appeared slightly after `PU_date/PU_time = 07/31/2024 11:55:56 PM`—verify whether negative/inverted `pickup - request` rows should be filtered).
2. **Confirm historical data coverage and non-integration:**
   - Review `# Data` in `FinalProject_Robotaxi_Route_Planning.ipynb`.
   - Confirm the exact date/time coverage of `DOT_Traffic_Speeds_20261116.csv` (34,727 rows on August 1, 2024) and verify whether you want to document any additional coverage statistics from the 648,221-row FHV file using `Routing Algorithms/traffic_data.py`:
     ```bash
     .venv/bin/python -B "Routing Algorithms/traffic_data.py" --trips "Data Cleanup/2024_High_Volume_FHV_Trip_Data_20261121.csv"
     ```
   - Confirm explicitly in the report that **no** historical NYC DOT or FHV rows drove the final SUMO simulation outcomes (consistent with the TA's proposal feedback allowing synthetic congestion).
3. **Verify sources & citations:**
   - Check dataset links, row/column counts, and Footnotes `[5]`–`[6]` in `FinalProject_Robotaxi_Route_Planning.ipynb`.

---

## 4. Remaining Group Tasks Before Submission

### 1. Reconcile and Merge Branches Safely
Currently, work is split across three active branches:
- `origin/routing-algorithms` (commit `215c409`): Krasi's updated `Data Cleanup/` files + Charis's `Routing Algorithms/`.
- `origin/sumo-simulation` (commit `01dba80`): Tony's `SUMO Simulation/`.
- `charis-report-handoff`: Updated `FinalProject_Robotaxi_Route_Planning.ipynb`, `report_assets/`, and `REPORT_HANDOFF.md`.

**Recommended merge order** (after reviewing changes on each branch):
```bash
# 1. Inspect differences before merging anything
git fetch origin
git log --oneline --graph --all -n 12
git diff main..origin/routing-algorithms --stat
git diff main..origin/sumo-simulation --stat

# 2. On a designated integration branch or main (after team review):
#    Merge routing-algorithms, sumo-simulation, and charis-report-handoff.
#    Verify no files in Routing Algorithms/, SUMO Simulation/, or Data Cleanup/ conflict.
```
*Note: `2024_High_Volume_FHV_Trip_Data_20261121.csv` on `origin/routing-algorithms` is 648,222 lines (~50+ MB); confirm GitHub file-size limits and whether the `.csv` is needed in the final repo or only documented in `data_cleanup.ipynb`.*

### 2. Verify Code, Figures, and Numerical Claims
Run the routing unit tests and figure generator from the repository root:
```bash
.venv/bin/python -B -m unittest discover -s "Routing Algorithms" -p "test_*.py" -v
.venv/bin/python report_assets/generate_figures.py
```
Cross-check every number in `FinalProject_Robotaxi_Route_Planning.ipynb` against `SUMO Simulation/results/summary.csv` and `test.csv`.

### 3. Review and Finalize AI Attribution
Review the `# Acknowledgments & AI Attribution (Draft for Group Review)` section at the end of `FinalProject_Robotaxi_Route_Planning.ipynb` against COGS 188 course rules and the AI Attribution Toolkit (https://aiattribution.github.io/). Remove the `Action Required for Group Review` callout banner once the group approves the final wording.

### 4. Render Final Report to PDF & Verify Submission
Render `FinalProject_Robotaxi_Route_Planning.ipynb` to PDF (for example via Jupyter `nbconvert --to webpdf` / `--to pdf`, Colab print-to-PDF, or `pandoc`) and visually check:
- All 4 PNG figures in `report_assets/` render cleanly without clipping.
- LaTeX equations and Markdown tables render properly.
- Abstract remains under 200 words.
- Group member names, GitHub link, and AI attribution are present.
- All required files (PDF, `.ipynb`, code/assets, GitHub URL) match Canvas submission instructions before the deadline.
