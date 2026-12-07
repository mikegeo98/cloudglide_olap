# Results and paper figures

Licence: CC BY 4.0 (see the top-level [LICENSE](../LICENSE)).

This folder has the raw and aggregated measurements behind the figures of
*CloudGlide: Deconstructing the Landscape of Cloud-Based Analytics*, PVLDB 18(13), 2025,
[doi:10.14778/3773731.3773739](https://doi.org/10.14778/3773731.3773739), plus the
code that plots them.

## How to regenerate the figures

```bash
pip install -r ../requirements.txt     # or use the Dockerfile in the repository root
cd results
jupyter notebook result_reproduction.ipynb   # run from inside results/; paths are relative
```

Each figure's input files and plotting code are listed below.

| Paper figure | Inputs | Plotting code | Output |
|---|---|---|---|
| Fig. 3 (latency CDFs, CAB on DWaaS vs QaaS) | `figure_3/cab_dwaas_{2,4,6}.csv`, `figure_3/cab_qaas.csv` | notebook cell 1 | `figure_3/figure_3_{bulk,tail}_cdf.pdf` |
| Fig. 4 (throughput/cost Pareto, steady vs bursty) | `figure_4/{steady,bursty}/{dwaas,ep}.csv`; workload: `figure_4/*/*.json` | notebook cell 2 | `figure_4/figure_4_pareto.pdf` |
| Fig. 6 (the five standalone workload patterns) | `figure_6/query_stream_{0..4}.json` | notebook cell 3 | `figure_6/figure_6_standalone_patterns.pdf` |
| Figs. 7 & 8 (runtime-estimator accuracy, TPC-H / TPC-DS on 2/4/8 nodes) | `figure_7_and_8/sheet_{1..6}.csv` (see below) | notebook cell 4; checks: `verify_estimators.py`, `verify_phases.py` | `figure_7_and_8/figure_7_8_panel_{1..8}.pdf` |
| Fig. 9b (execution + queue time per traffic spike, CAB on 4-node DWaaS) | `figure_9/measured_dwaas4_59.csv` (measured), `figure_9/simulated_dwaas4_59.csv` (simulator output) | notebook cell 5 | `figure_9/figure_9b_spikes.pdf` |
| Fig. 10b (CAB scale-out on Redshift Serverless, 8–128 RPUs) | `figure_10/redsless{8,16,32,64,128}f.csv` (measured; query 23 excluded) | notebook cell 6 | `figure_10/figure_10b_ep_scaleout.pdf` |


### Inputs for Figures 7 & 8

The notebook reads `figure_7_and_8/sheet_{1..6}.csv`. These are exports of the
"Models" spreadsheet, one tab per benchmark and cluster size:

| File | Benchmark | Nodes |
|---|---|---|
| `sheet_1.csv` | TPC-H | 2 |
| `sheet_2.csv` | TPC-H | 4 |
| `sheet_3.csv` | TPC-H | 8 |
| `sheet_4.csv` | TPC-DS | 2 |
| `sheet_5.csv` | TPC-DS | 4 |
| `sheet_6.csv` | TPC-DS | 8 |

All exports were cleaned the same way:

- Rows without a `query` value were removed. They held the spreadsheet's helper cells
  and summary blocks (Average/Median tables, offset constants).
- Rows whose `query` is not a benchmark query number (TPC-H 1–22, TPC-DS 1–99), or TPC-H
  rows without a scale factor, were removed. These are six stray rows in `sheet_3.csv`
  with Redshift internal query IDs (4472383, 4472386) or a query without a scale factor,
  and no estimates.
- Spreadsheet error cells (such as `#DIV/0!`) were left empty. There is one, in
  `sheet_6.csv`.

Duplicate and blank column names (`max`, `factor`, empty headers) are kept exactly as
exported. The columns follow the estimator-table schema below, except that each
estimator's q-error column is named after the estimator itself (`summed`, `cpu_only`,
`powermean`, `max_offset`, `powermean_offset`, `multiwave_offset`), and the relative
errors are `*_re`.

### Post-processing script in `figure_17/winners/cab/`

- `steady/convert_to_int.py` rounds `query_duration` and `query_duration_with_queue`
  down to integers and writes `*_int.csv`.

## File schemas

Two CSV layouts are used.

**Measured runs on real cloud systems** (e.g. `figure_4/*/*.csv`, `figure_9/measured_*.csv`,
`figure_10/redsless*f.csv`, `figure_17/winners/pattern*/*.csv`, `query1_concurrent*.csv`):

| Column | Unit | Meaning |
|---|---|---|
| `query_stream_id` / `database_id` | – | Workload stream / tenant |
| `query_id` | – | Benchmark query number |
| `start` | ms since Unix epoch (`figure_10/`: ms since run start) | Submission time |
| `relative_start` | ms | Planned arrival offset from the workload JSON |
| `query_duration` | ms | Execution time, excluding queueing |
| `query_duration_with_queue` | ms | End-to-end latency, including queueing |
| `start_delay` | ms | Delay between planned and actual submission |
| `Data Scanned`, `cpu_time` | MB, ms | Where present: scan volume and CPU work of the query |

**Simulator output** (written by `main.py`, see `write_to_csv` in
`cloudglide/visual_model.py`; e.g. `figure_17/winners/cab/steady_qaas.csv`):

| Column | Unit | Meaning |
|---|---|---|
| `job_id`, `query_id`, `database_id` | – | Identity |
| `start` | ms | Arrival time from the input trace |
| `start_timestamp`, `end_timestamp`, `*_start_timestamp`, `*_end_timestamp` | ms (simulation clock) | When the query and its I/O, CPU and shuffle phases started and ended |
| `queueing_delay`, `buffer_delay` | s | Time spent waiting for admission, and waiting between phases |
| `io`, `cpu`, `shuffle` | s | Time spent in each phase |
| `query_duration` | s | Execution time, excluding queueing |
| `query_duration_with_queue` | s | End-to-end latency |
| `mon_cost` | USD | Total monetary cost of the whole run (same value on every row) |

`figure_9/simulated_dwaas4_59.csv` was written by an earlier simulator version and names
the phase columns `Queueing Delay`, `Buffer Delay`, `I/O`, `CPU`, `Shuffle`.

**Workload JSONs** (`figure_4/*/*.json`, `figure_6/query_stream_*.json`) follow the
Cloud Analytics Benchmark (CAB) query-stream format: stream-level `database_id`,
`scale_factor`, `pattern_id`, total `cpu_time` budget and `query_count`, then a
`queries` list of `{query_id, start (ms), arguments}`.

**Estimator tables** (`figure_7_and_8/*_resource_requirements_plus_estimates.csv`, `models.csv`, `figure_7_and_8/sheet_*.csv`):
one row per TPC-H / TPC-DS query, with the measured wall-clock time (`runtime_s`,
`exec_wallclock_s`, s), CPU (`total_cpu_sec`, s), scan and shuffle volume
(`total_scan_mb`, `shuffle_mb`, MB), each estimator's prediction (`*_estimate`, s) and
its error (`*_qerror`, q-error; `*_rel_error`, relative).

## Other files

`cab.csv`, `cabby.csv`, `concurrency{1,2}.csv`, `scaled_output_stable.csv` are input
traces (same schema as `cloudglide/datasets/README.md`) kept with the results they
produced.

## Experimental set-up

- Cloud systems measured: Amazon Redshift (provisioned ra3 nodes and Serverless), Amazon
  Athena, Google BigQuery. Telemetry was collected with `../tests/telemetry_collection/`.
  AWS measurements were taken in region us-east-1 on 24 February 2025.
- Simulator: this repository; environment in `../requirements.txt` and `../Dockerfile`.
  Simulations are deterministic for a given `random_seed` (default 42).
