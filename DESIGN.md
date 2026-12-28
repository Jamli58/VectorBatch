# Design of the simulator

This file explains what `vbsim` models and where it makes a choice that the papers leave open.
The comments in the code refer to the section numbers below. "The paper" is the VectorBatch
paper; the other systems are named explicitly.

## 1. Scope

| Experiment | What is measured |
|---|---|
| E1 payload | bytes of INIT, Data Vote and Commit Vote for three encodings and four signature suites |
| E2 detection | item, replica and server verdicts against the ground truth, over the Byzantine ratio, the corrupted ratio, the corruption density and the Byzantine strategy |
| E3 placement | uniform and demand-driven (Zipf) replication, with and without a floor, against an allocation-oblivious and an allocation-aware adversary |
| E4 scale | bytes, latency and CPU time over the number of items M, the number of servers n, the Byzantine ratio and the item size |
| E5 partial synchrony | time to decide over GST, the pre-GST delay policy, the link delay, the bandwidth and the start mode |
| E6 design alternatives | designs (a) and (b) of Section III-C of the paper, with PBFT, HotStuff and a DAG, under voter and leader faults |

E7, computation, has no file of its own: its columns are part of E4.

## 2. Two levels

**Vote level** (`votelevel.py`). One task after GST, with all honest messages delivered before the
timers expire. It is exact for the detection outcomes and is used by E1 to E3.

**Event level** (`vbsim/event/`). A discrete-event simulation with link delay and jitter, uplink and
downlink bandwidth, one CPU queue per server, timers, GST and pre-GST delay policies. It is used by
E4 to E6. Both levels call the same functions for thresholds, tallies and commit decisions (`tally.py`).

- `engine.py`: a node is a state machine; an event returns the new state, its CPU cost and its
  effects. An event starts when the CPU is free, and its effects (sends, timers, notes) take place
  when its CPU time ends. A broadcast leaves the uplink one copy at a time.
- `network.py`: the propagation bound is delay + jitter after GST. Before GST, the policy `hold`,
  `random` or `partition` delays a copy, never past GST plus that bound.
- `cpu.py`: signature and hash costs come from `crypto.csv`, measured with OpenSSL. Phase 1 hashes
  the replicas in S_i and their Merkle paths. The cost of counting one vote entry (1 ns) is an
  assumption, not a measurement.
- VectorBatch (`vbcommon.py`, `honest.py`, `byzantine.py`, `vbrun.py`): Algorithm 1 of the paper
  with a clock-based or a message-based start. A validator tallies once, when tau2 has expired and
  it holds n - f Data Votes; it decides an item on q_c equal Commit Votes, its own included; tau3
  ends the task, and undecided items stay unverified. Tallies are bit-sliced (`bitslice.py`), so
  one task with n = 60 and M = 10^5 takes about one second.
- Leader-based agreement (`consensus.py`, `pbft.py`, `hotstuff.py`): one decision per instance. The
  leader proposes, once its collection window has passed, every input it holds. In PBFT the view
  timer doubles per view, and a new leader proposes the value prepared in the highest view. If
  nothing is prepared, a new leader of design (a) first collects inputs for two windows, because
  they reach it only with the view changes; in design (b) the inputs were broadcast, so it does not
  wait again. HotStuff is the basic version with three voting phases and a lock.
- Design (a) (`design_a.py`): one instance per item among its holders; the leader of view v is the
  holder at position (j + v) mod n_j. Every message is signed on its own.
- Design (b) (`design_b.py`): one instance on the signed Data Votes; the leader proposes at least
  n - f of them, and every validator tallies the agreed set. On a DAG: Section 11.
- EdgeBatch (`edgeflow.py`): the outcome of the port in `vbsim/edgebatch/`, replayed with times and
  bytes. The contract confirms a transaction 0.5 s after it arrives. Ledger replication and the
  traffic of the oracle network are not charged, to EdgeBatch's advantage.

**Equivocation.** As in the paper, the first valid Data Vote and Commit Vote of a sender count, and a
later conflicting one is rejected and logged. The experiments never trigger this rule: a Byzantine
validator sends at most one Data Vote and one Commit Vote to each receiver, and honest validators do not
relay votes. `split` sends different votes to different receivers.

## 3. Model

### 3.1 Allocation
- `uniform`: every item gets r distinct holders, uniformly at random.
- `zipf`: r_j is proportional to 1 / (j + 1)^s, rounded, kept in 1..n and fitted to the replica
  budget by bisection; a floor r_min is optional.
- Sets of holders and of items are bitmasks (Python integers).

### 3.2 Roles and replica states
- round(br n) Byzantine validators (9 by default), chosen at random (oblivious) or by the local
  search of `search.py` (aware), which looks for a set that leaves many items not regular.
- The protocols do not know this number. VectorBatch and design (b) run with the largest f that
  n allows, f = floor((n - 1) / 3). For n = 60, f is 19, so every `n - f` in this file is 41 and
  every `f + 1` is 20. In design (a), the instance of an item with n_j holders tolerates
  floor((n_j - 1) / 3) Byzantine holders.
- c = round(er n) corrupted validators among the others. They follow the protocol, but each of
  their replicas is corrupted independently with probability eta.
- Replicas of Byzantine validators have a true state too. It only serves to score their
  self-reports, which no self-check can certify.

### 3.3 Protocol rules
- q_j = ceil(2 n_j / 3), qbar_j = n_j - q_j + 1, q_c = floor(2n / 3) + 1.
- Tally (Definition 2): correct if at least q_j votes are 1, corrupted if at least qbar_j are 0,
  otherwise inconclusive. The thresholds depend on n_j, never on the number of votes received.
- Commit (Definition 3): item j gets the value b on q_c Commit Votes with that value.
- Truth (Definition 4): an item is regular if n_j >= 3 f_j + 1. It is decisive for correct if at
  least q_j honest replicas are intact, and for corrupted if at least qbar_j are corrupted.

### 3.4 Byzantine strategies
- `truthful`: votes like an honest validator. `silent`: sends nothing.
- `promote`: Data Vote 1 on every held item, Commit Votes correct.
- `demote`: Data Vote 0 on every held item, Commit Votes corrupted.
- `split`: promote towards one half of the honest validators, demote towards the other half.
- Designs (a) and (b): the coalition signs the inputs of its strategy and follows the protocol,
  except as leader, where a fault applies: `equivocate` (two proposals to two halves, then silence)
  or `select` (the coalition's inputs first, then the honest inputs that suit it best).
- EdgeBatch: a Byzantine member of a tried combination submits a random proof (`disrupt`) or the
  value that makes the sum match (`collude`). Its public code has neither behaviour, and it has no
  commit-and-reveal step.

### 3.5 Metrics
- Items: counts of (truth, outcome), conflicting decisions, and violations of the bounds of
  Theorem 2. The last two must be 0 for VectorBatch.
- Replicas: a corrupted replica is a positive. Scores cover the replicas of honest servers, and
  separately all replicas. EdgeBatch judges servers; a server judged corrupt has all its replicas flagged.
- Costs: signed messages, bytes sent, modelled CPU time, `latency` (the last decision of an honest
  validator), `end` (when the last honest validator is done with the task) and `finished` (the
  share of honest validators that decided every item they learn).
- Every value is a mean over the runs with a 95% Student-t confidence interval.

## 4. Cross-checks

`python3 -m vbsim.validate` compares Monte Carlo means with exact expectations (`exact.py`), checks
the protocol invariants for every strategy, and exits with status 1 if a check fails. Its last line about
the local search is informational; a NOTE there is not a failure. The unit tests also compare the event level with the vote level, the baselines with rule-by-rule expectations, and
the EdgeBatch port with a line-by-line transcription of the original (`tests/edgebatch_reference.py`).

## 5. Encodings and sizes

- Header: type (1 B), TaskID (did 32 B, epoch 4 B, task 4 B), payload length (4 B), sender and
  signature. The sender is a public key (RSA-2048 270 B, Ed25519 32 B) or a 2-byte validator index.
  RSA-2048 with the key gives 571 B, Ed25519 with the index 111 B.
- Data Vote: `ternary` (2 bits for each of the M items), `positional` (1 bit per held item) or
  `adaptive` (a flag byte, then the positional form or the list of 0 entries, whichever is shorter).
- Commit Vote: 2 bits per item, or `adaptive`: a flag byte, then 5 entries per byte or the list of
  the items that are not correct, whichever is shorter.
- `encoding.py` computes the sizes. `codec.py` implements the encoders and decoders, and the tests
  check that their outputs have exactly these sizes.

## 6. Conventions

Python 3.10 or later, standard library only. Data structures are immutable, functions are short, and
messages go through `logging`. The tests use `unittest`.

## 7. The full run

`run_server.sh` runs, in this order: the tests, the validation, `vbsim.bench` (OpenSSL and hashlib
timings, written to `crypto.csv` and `host.csv`), all experiments, the summaries, and an archive of
the results. It logs to `results/server.log`. A failed test or validation stops it. After an
interruption, run it again: finished runs are kept, and so is `crypto.csv`, because new costs would
make the finished runs incomparable.

## 8. Provenance

Every row records the SHA-256 fingerprint of the simulator's sources, that of `crypto.csv`, and the
master seed. The runner refuses to add rows to a file whose rows have other stamps. The published rows
in `paper_results/` carry the code fingerprint `92fb43d691e1`. The sources here have another one, for two
reasons. Comments, docstrings and two log messages of `validate.py` were edited for publication. And
`honest.py` now follows the paper's rule for equivocation (Section 2); the version of the published runs
also dropped the first Data Vote of a sender that sent a second, conflicting one before the tally. The
results do not depend on this change: with the new rule, all 3250 runs of VectorBatch in E4 to E6 were
repeated and every value agreed (E1 to E3 do not use `honest.py`). `python3 -m analysis.compare` checks new
rows against the published ones.

## 9. Experiments

- One parameter varies at a time around the defaults n = 60, M = 400, r = 40, br = 0.15, er = 0.10,
  eta = 1, 64 KB items, RSA-2048, 100 Mbit/s and link delays uniform in [60, 120] ms. When n
  varies, r = round(2n / 3), except in E3.
- The seed of a run depends on the master seed, the experiment, the parameters that define the
  world and the run index, never on the system or the strategy. All systems therefore meet the
  same worlds, and the comparisons are paired.
- Profiles: `full` (the paper, 50 runs per point) and `quick` (a smoke test, 2 runs, small grids).
- Calibrations are computed before the runs and kept in `calibration.csv`: the fault-free completion
  time of each baseline, the longest DAG round, and the time of EdgeBatch's combination selection.
  The last one is a wall-clock measurement on the machine that runs the experiment.
- Timers (`timers.py`) follow from the liveness theorem, without tuning. tau2 and tau3 cover the
  delivery of the largest vote that every validator sends to all others, plus the start skew. For
  the baselines, the collection window is tau2, the view timer is twice the fault-free completion
  time and doubles per view, and the deadline leaves room for views 0 to 4.
- E5 runs periodic tasks (`periodic.py`), each re-checking all items, until every decisive item has
  a verdict at every honest validator. VectorBatch starts a task every period P; design (b) starts
  the next task when the last one ends.
- `python3 -m vbsim.experiments.summary` writes the means and confidence intervals that the
  figures read. No plotted value is typed by hand.

## 10. CooperEDI and EdgeWatch

Both are implemented from their papers, not from published code. They are defined for one data item,
so `vbsim` runs them for all items at once on the same worlds as VectorBatch. One message per pair of
servers carries the entries of all their shared items. Neither has a trusted reference: a server
learns the truth by comparing replicas.

### 10.2 CooperEDI
- A server starts after a random delay of at most t1 = 200 ms and sends the digests of its items to
  their other holders, which answer equal or not equal. A server with ceil((n_j + 1) / 2) equal
  replicas, its own included, becomes a manager of item j and sends an unsigned Data Inspection
  Message to the holders.
- The first such message that a holder receives decides its verdict. A Byzantine holder can
  therefore decide the verdicts of an item: `promote` clears all replicas, `demote` flags them, and
  `split` does both. If no majority exists, every holder takes its replica as corrupted.
- The repair phase is not simulated.

### 10.3 EdgeWatch
- Every server investigates each of its replicas. The other holders compare theirs with it and
  broadcast signed results; a result counts if it passes Eq. 4 of the EdgeWatch paper. The owner
  concludes on ceil(2 n_j / 3) equal results.
- One block per sweep, with an honest leader, records all transactions. Leader changes and
  reputation are not modelled, to EdgeWatch's advantage.
- Sizes are those of BLS12-381 (public key 48 B, signature 96 B). A BLS operation costs as much CPU
  time as the RSA-2048 operation, which underestimates pairings, again to EdgeWatch's advantage.

### 10.4 In the experiments
E2 runs both systems under all five strategies. E4 runs them with truthful Byzantine servers, the
normal cost of the protocols. VectorBatch runs under `promote` there and EdgeBatch under `disrupt`;
the columns `strategy` and `edge_strategy` of `e4.csv` refer to these two systems only.
CooperEDI's latency is its last verdict. EdgeWatch's latency is its last conclusion, before the
block.

## 11. Design (b) on a DAG

A Narwhal DAG ordered by the partially synchronous Bullshark. The Data Votes travel in the vertices of
round 1. The agreed set is what the committed leaders deliver once it holds n - f Data Votes.

### 11.2 The DAG
- A vertex refers to at least q = n - floor((n - 1) / 3) vertices of the previous round (strong
  edges), and to older vertices that it could not reach otherwise (weak edges).
- The source sends its vertex to all, collects q signed acknowledgements and sends the certificate
  to all. A validator that holds a certificate but not the certified vertex requests it.
- A validator leaves a round once it holds q vertices of it and, until the round timer expires,
  the leader's vertex (odd rounds) or q votes for the leader (even rounds).

### 11.3 Commit
Leaders have the odd rounds; validator 0 leads round 3, the first round whose leader can deliver n - f
Data Votes. A leader is committed once f + 1 vertices of the next round refer to it. Earlier leaders
that it reaches by a strong path are ordered before it.

### 11.4 Sizes
A vertex carries the signed header, its round, 32 bytes per edge and, in round 1, the Data Vote. A
certificate carries q signer indices and signatures. Every message is signed once and checked once; a
certificate is checked with its q signatures.

### 11.5 Choices where the papers leave room
1. A validator acknowledges vertices of any round, so the vertices of slow validators stay in the DAG.
2. Edges are 32-byte digests.
3. The Data Vote travels in the vertex itself, not through separate workers.
4. Vertices of later rounds carry no transactions, and a validator creates them without waiting.
5. The DAG starts with the task.
6. Uncertified DAGs, which commit in fewer message delays, are not modelled.

### 11.6 Byzantine validators
The strategies of Section 3.4 apply to the round-1 vertex; `split` sends two versions of it. As leader
of an odd round, `equivocate` sends two versions of its vertex to two halves and then stays silent;
`select` refers to the coalition's vertices first, then to the honest vertices that suit it best.

### 11.7 Timers
The round timer is twice the longest round of a fault-free run at the same setting. The results report
it in the column `tau_view`. There is no collection window.

### 11.10 Late validators
A Data Vote is in the agreed set if its round-1 vertex is certified before the committed leader creates
its vertex. A validator that ends Phase 1 late has about one round of slack. In reruns of one run
for each E5 setting and each E6 scenario, every honest Data Vote was in the agreed set.
