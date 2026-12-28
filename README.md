# VectorBatch

Simulator, experiment scripts and results for the paper

> **Vectorized BFT Consensus for Per-Item Integrity Verification Under Heterogeneous Partial Views**
> Jian Li, Yibo Chen, Qinglin Zhao, Li Feng, Xiaofen Wang, Meng Shen, Wei Wang

VectorBatch lets edge servers that each cache only part of a dataset agree on the integrity of every
item in one leaderless task with two rounds of votes. This repository contains `vbsim`, the simulator
behind the evaluation, with VectorBatch and the systems it is compared with: EdgeBatch, CooperEDI,
EdgeWatch, and consensus designs based on PBFT, HotStuff and a Narwhal/Bullshark DAG.

All results are simulations. Only the costs of the cryptographic operations are measured. This is
research code, not an implementation to deploy.

## Requirements

- Python 3.10 or later. There are no packages to install.
- The `openssl` command, only to measure the crypto costs of your own machine.
- `bash` for the scripts, and a LaTeX installation with `latexmk`, `pgfplots` and `newtx` to draw the figures.

Run all commands from the root of the repository.

## Quick start

```bash
python3 -m unittest discover -s tests -t .      # the test suite
python3 -m vbsim.validate                       # simulation against exact expectations
python3 -m analysis.eval_tables                 # Tables VII and VIII from the published results
bash figures/build.sh                           # Figs. 3 to 8 from the published results
```

A small run of every experiment with the published crypto costs:

```bash
mkdir -p results && cp paper_results/crypto.csv results/
python3 -m vbsim.experiments --all --profile quick --workers 4 --out results
python3 -m vbsim.experiments.summary --results results
```

This takes about two minutes on a laptop. The `quick` profile only shows that everything works: its grids
and its 2 runs per point are too small for conclusions, for the tables and for the figures.

## Reproducing the paper

| In the paper | Command | Published data |
|---|---|---|
| Fig. 3 | `python3 -m vbsim.reachability --out DIR` | `paper_results/reachability.csv` |
| Table IV, thresholds and floors in Section VI | `python3 -m analysis.replication` | exact, printed |
| Table V and the text around it | `python3 -m analysis.table_adaptive` | exact, printed |
| Independent and balanced placement (Section VI-B, Section S-III) | `python3 -m analysis.placement` | simulated, printed |
| Crypto costs in Section VII-A | `python3 -m vbsim.bench --out DIR` | `crypto.csv`, `host.csv` |
| Fig. 4, Section VII-B | experiment `e2` | `e2.csv`, `summary/e2_*.csv` |
| Fig. 5, Section VII-C, aware column of Table S-I | experiment `e3` | `e3.csv`, `summary/e3_*.csv` |
| Adaptive allocation and re-placement in Section VII-C | `python3 -m analysis.adaptive_simulation` | simulated, printed |
| Table VII | experiment `e1`, then `python3 -m analysis.eval_tables` | `e1.csv`, `summary/e1_*.csv` |
| Fig. 6, Section VII-D | experiment `e4` | `e4.csv`, `summary/e4_*.csv` |
| Fig. 7, Section VII-E | experiment `e5` | `e5.csv`, `summary/e5_*.csv` |
| Fig. 8, Table VIII, Section VII-F | experiment `e6`, then `python3 -m analysis.eval_tables` | `e6.csv`, `summary/e6_*.csv` |

Run one experiment with `python3 -m vbsim.experiments e2 --profile full --workers N --out results`.

**One run of every setting**, checked against the published rows:

```bash
mkdir -p check && cp paper_results/crypto.csv check/
python3 -m vbsim.experiments --all --profile full --reps 1 --workers 6 --out check
python3 -m analysis.compare --results check
```

This took about four minutes with 6 workers on a laptop, and all 836 rows agreed. The comparison covers
every column except the wall time, the code fingerprint, and EdgeBatch's latency in `e4`. That latency
contains the time of its combination selection, measured on the machine that runs the experiment.

**The full run** (5700 runs):

```bash
nohup bash run_server.sh > /dev/null 2>&1 &
tail -f results/server.log
```

It took 210 minutes with 8 workers on the machine of the paper (Intel Xeon Platinum 8374C, 8 vCPUs,
16 GB of memory, Ubuntu 24.04, Python 3.12.3, OpenSSL 3.0.13). Allow 1.2 GB of memory per worker. The
script measures the crypto costs of your machine first, so CPU times and latencies will differ from the
paper. To keep the published costs, copy `paper_results/crypto.csv` into `results/` before you start.
An interrupted run continues where it stopped. Afterwards, `python3 -m analysis.eval_tables --summary
results/summary` prints the tables and `bash figures/build.sh results` draws the figures from the new run.

## Repository layout

| Path | Content |
|---|---|
| `vbsim/` | the simulator: protocol rules, faults, encodings, exact expectations |
| `vbsim/event/` | the discrete-event level: network, CPU, VectorBatch, PBFT, HotStuff, DAG, and the event models of the other systems |
| `vbsim/edgebatch/` | the port of EdgeBatch |
| `vbsim/experiments/` | experiments E1 to E6, the runner, the summaries |
| `analysis/` | tables and numbers that do not come from E1 to E6, and the comparison script |
| `tests/` | the unit tests |
| `figures/` | pgfplots sources of Figs. 3 to 8 |
| `paper_results/` | raw rows of the 5700 published runs, their summaries, costs and calibrations |
| `DESIGN.md` | the model, the baselines, and the choices behind them |
| `LICENSE` | the MIT License |

## Notes on the results

- Every row records its seed, the master seed (20261208), and fingerprints of the code and of the crypto costs.
- The published rows carry the code fingerprint `92fb43d691e1`. The sources here have a different one: comments
  and two log messages were edited, and the handling of conflicting votes from one sender was aligned with
  the paper. The published results do not depend on it; see Section 8 of `DESIGN.md`. Because of the
  different fingerprint, the runner will not add rows to `paper_results/`; use another folder.

## Other systems

- `vbsim/edgebatch/` is a port of the public Python code of EdgeBatch, and `tests/edgebatch_reference.py`
  transcribes parts of it, both with the agreement of the EdgeBatch authors. Byzantine servers were added.
  J. Li, Y. Chen, Q. Zhao, J. Cai, S. Teng, N. Wu, "EdgeBatch: Efficient Decentralized Batch Verification for Edge Data Integrity via Reputation-Aware
  Combination Selection," *IEEE Transactions on Mobile Computing*, vol. 25, no. 3, 2026.
- CooperEDI is implemented from its paper. B. Li et al., "Cooperative Assurance of Cache Data Integrity for
  Mobile Edge Computing," *IEEE Transactions on Information Forensics and Security*, vol. 16, 2021.
- EdgeWatch is implemented from its paper. B. Li et al., "EdgeWatch: Collaborative Investigation of Data
  Integrity at the Edge Based on Blockchain," *KDD*, 2022.
- PBFT (Castro and Liskov, OSDI 1999), basic HotStuff (Yin et al., PODC 2019), Narwhal (Danezis et al.,
  EuroSys 2022) and Bullshark (Spiegelman et al., CCS 2022) are implemented from their papers.

These are models for comparison, not the authors' own implementations. `DESIGN.md` lists what each model
leaves out.

## License

The code and the results are released under the MIT License; see `LICENSE`.
