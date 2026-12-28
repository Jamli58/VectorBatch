#!/usr/bin/env bash
# Builds Figs. 3 to 8 of the paper into figures/build/ (needs latexmk, pgfplots and newtx).
#   bash figures/build.sh                            from the published results, paper_results/
#   bash figures/build.sh results                    from a new full run; the path is relative to the repository
set -euo pipefail
cd "$(dirname "$0")"

DATA=../${1:-paper_results}
[ -d "$DATA/summary" ] || { echo "no summaries in $DATA/summary: run python3 -m vbsim.experiments.summary first" >&2; exit 2; }
if [ -f "$DATA/reachability.csv" ]; then REACH=$DATA/reachability.csv; else REACH=../paper_results/reachability.csv; fi
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build \
    -usepretex="\\def\\datadir{$DATA/summary}\\def\\reachdata{$REACH}" fig_*.tex
