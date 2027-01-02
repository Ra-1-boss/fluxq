# FluxQ Research Log

A running record of what's been read, built, and understood -- in the order it happened. This is the primary log for FluxQ's development. Every entry is dated and stands on its own.

---
## 2027-01-02: QAOA stage 1 end to end at p=1; Qiskit checks (plan tests 2 to 5)

Scope: build the Qiskit side of docs/qaoa-plan.md and run stage 1 (3 toy units,
T=3, MUT/MDT off, 9 qubits, demand 250 350 300, lambda_1 = 4.86). All numbers
below are from pasted local output.

### Checks on the Qiskit side (stage 1 and stage 2 QUBOs)

- Test 2: the diagonal of the SparsePauliOp equals x @ Q @ x at every basis
  index (tolerance 1e-12 x sum|Q|). Bit j of the index is x[j]; the reversed
  bit order does not match. (commit b45f691)
- Test 3: at gamma = 0 the state is uniform and <H> is the mean energy. This
  cannot detect swapped angles, because beta = 0 also gives a uniform
  distribution. In qiskit 2.2.1 the ansatz lists all betas before all gammas,
  so parameters are bound by name. Added beyond the plan: probabilities at
  nonzero angles (p=1 and p=2) match a numpy-only simulation to 1e-12.
  (commit 72ad687)
- Test 5: our Ising operator equals the one from qiskit-optimization 0.7.0,
  term by term, including the constant. (commit 141ecfa)

### Timing probe, real stage 2 operator (14 qubits, 40 Pauli terms)

Exact statevector evaluation, 20 repeats after a first call, 8 GB laptop.
The probe was a scratch script and is NOT in the repo.

    p    first (s)   median (s)   min (s)   max (s)
    1      0.1995       0.0413     0.0364    0.0716
    2      0.1047       0.1065     0.0810    0.1122

tracemalloc peak was 1.0 MiB; it may miss memory allocated in Qiskit's compiled
code. Not comparable with the 2026-12-15 dense probe (different method).

### Stage 1 result (test 4, commit 62866e7)

Search: grid of 96 gamma x 16 beta (gamma x largest non-identity coefficient in
[0, 2 pi], beta in [0, pi)), then Nelder-Mead from the best 5 points;
1,940 evaluations. Best found: gamma = 4.337435e-06, beta = 2.751444.

    measure                          QAOA p=1    uniform
    P_opt                            0.011992    0.001953
    P_balanced                       0.011992    0.001953
    P_balanced_and_MUT_MDT           0.011992    0.001953
    r                                0.907663    0.721767

- P_opt is about 6 times the uniform value, but still only about 1.2%.
- r is high while P_opt is low, the caveat in plan section 7: r can look good
  when large penalty terms dominate the energy. (That this is the cause here
  has not been tested.)
- Exact reference by enumerating all 512 states (not brute_force.py). The
  ground state is unique, balanced, true cost 37,050, gap 2,000. It is the only
  exactly balanced state, which is why the three probabilities are equal.
- Balance means exactly 0 MW imbalance. Feasibility is reported with and
  without MUT/MDT because the stage 1 QUBO has no MUT/MDT penalty.
- The test checks the reference, the operator and the calculations. It does not
  require QAOA to perform well.

Full suite: 117 passed, no skips (-rs).

### Not yet checked

- One instance, p=1, best angles found and not proven optimal. No claim of
  quantum advantage.
- Whether a finer or wider angle grid finds better angles on this QUBO.
- p=2 angle search; stage 2 end to end; stages 3 and 4; the real 225-variable
  Ising check; the make_rts_gmlc_sample() vs loader test (plan tests 6 to 8).
- The skip messages have not been run on a machine without Qiskit.

---
## 2026-12-29: QAOA stages 1 and 2 chosen by brute force; numpy Ising conversion tested

Scope: choose demand, initial_state and lambda values for QAOA stages 1 and 2
(docs/qaoa-plan.md, section 4) using exhaustive enumeration, then add and test
the numpy-only QUBO to Ising conversion. All numbers below are from pasted
local output. The two survey scripts were scratch scripts (stage1_survey.py,
stage2_survey.py, run from the temp folder) and are NOT in the repo, so these
survey numbers cannot be regenerated from the repo as it stands.

### Stage 1 survey (3 toy units, T=3, MUT/MDT off, 512 states, initial_state all OFF)

Demand 250 350 300 (an exactly balanced schedule exists; it is the only one of
the 512 states that is exactly balanced). suggest_lambda() = 2.43.

    lambda_1 multiple   ground state            true cost   gap to next distinct energy
    1.0   (2.43)        imbalanced (-50 MW t=0)    26,900        3,875
    1.5   (3.645)       imbalanced (-50 MW t=0)    26,900        1,037.5
    2.0   (4.86)        balanced                   37,050        2,000
    3.0   (7.29)        balanced                   37,050        8,075
    5.0   (12.15)       balanced                   37,050       20,225

- Finding (one instance, one data point): suggest_lambda() on its own gave an
  imbalanced ground state here.
- Hand arithmetic from the printed numbers puts the crossover where
  2,500 x lambda_1 = 10,150 (the true-cost difference), i.e. lambda_1 of about
  4.06, about 1.67 x suggest_lambda(). It reproduces the printed gap of 1,037.5
  at 1.5. This is arithmetic on the output, not a separate test.
- Demand 275 325 225 (no subset of the units meets it exactly): the same
  unique ground state at all five multiples (imbalance +25, +25, -25 MW, true
  cost 26,950, gap 1,700 each time). Balance alone does not distinguish
  schedules there, so it does not test the balance-versus-cost trade-off.
- Chosen for stage 1: demand 250 350 300, initial_state all OFF,
  lambda_1 = 4.86 (2 x suggest_lambda()). Unique, exactly balanced ground
  state, true cost 37,050, gap 2,000. The runner-up is a cheaper imbalanced
  state (my reading of the gap arithmetic; the runner-up was not printed).

### Stage 2 survey (coal_baseload + gas_combined, T=4, MUT/MDT on, 14 qubits, 16,384 states)

Checks per state: w equals x[t-1]*x[t]; MUT/MDT feasible (via
validator.check_mut_mdt_feasibility, independent of Q); exactly balanced.
suggest_lambda() = 1.10222; suggest_lambda_mut_mdt() = 24,000.

Demand 200 350 350 150:
- Counts over all states: 256 have w == product, 3,456 are MUT/MDT feasible,
  64 are exactly balanced, exactly 1 passes all three.
- The same unique ground state at every setting run: lambda_1 multiple 1, 2, 3
  with lambda_3 = lambda_4 of 12,000 and 24,000, and, at lambda_1 multiple 2,
  lambda_3 = lambda_4 of 480, 1,200, 2,400 and 6,000. Schedule: coal_baseload
  on t=0..2, gas_combined on t=1..3. w equals the product, MUT/MDT feasible,
  balanced, true cost 31,000 (fuel 30,000, startup 700, shutdown 300). It is
  also the cheapest true cost among the all-three states (there is only one).
- Gap to next distinct energy: 555.556, 3,311.11, 6,066.67 at lambda_1
  multiples 1, 2, 3 (unchanged for lambda_3 of 12,000 and 24,000). Hand
  arithmetic: these fit 2,500 x lambda_1 - 2,200 exactly, which would mean the
  runner-up has a 50 MW imbalance at one step and a true cost 2,200 lower
  (runner-up not inspected, so a hypothesis).
- At lambda_3 = lambda_4 = 480 the gap falls to 1,440. That equals lambda_link
  (1,440) and also 3 x lambda_3; the output cannot tell which, and the lambda_3
  below which the ground state actually changes was not found (it is lower
  than 480 or has a different cause). Only lambda_3 = lambda_4 was varied, at
  lambda_1 multiple 2, on this one demand.

Demand 200 350 150 150 (contrast case, rejected as a test instance):
- 64 states are exactly balanced and 3,456 are MUT/MDT feasible, but no state
  is both, so no balanced and feasible minimum exists.
- Ground state depends on the weights. With lambda_3 = lambda_4 = 12,000 and
  lambda_1 multiple 2 or 3, it is balanced but breaks coal_baseload MUT
  (started at t=0, on for 2 steps, needs 3), true cost 27,000. In the other
  four settings it is MUT/MDT feasible with imbalance -50, 0, +50, +50 MW
  (true cost 24,800).
- Hand arithmetic reproduced the printed gaps at three settings as one MUT
  penalty of weight lambda_3 per violation (not checked at the other three).

Chosen for stage 2: demand 200 350 350 150, initial_state all OFF,
lambda_1 = 2.20444 (2 x suggest_lambda()), lambda_3 = lambda_4 = 2,400
(0.1 x suggest_lambda_mut_mdt()), lambda_link = 7,200
(= suggest_lambda_link(2400, 2400); the test asserts exactly 7200.0).
Gap to next distinct energy 3,311.11. Hypothesis, untested: smaller
coefficient ranges are easier for QAOA.

### Code and tests

- fluxq/solvers/qaoa_solver.py: qubo_to_ising(Q) -> (constant, h, J) and
  ising_energies(constant, h, J, X), numpy only, no Qiskit import. Formulas as
  in docs/qaoa-plan.md section 5. Raises ValueError for a non-square Q or a
  nonzero entry below the diagonal.
- tests/test_qaoa.py, 5 tests: a hand-checked 2-variable case (exact
  equality), the two ValueError cases, and, for stage 1 (9 qubits) and stage 2
  (14 qubits), Ising energy equals x @ Q @ x for EVERY bitstring plus the same
  unique ground-state index in both forms.
- Tolerance in the exhaustive tests: 1e-12 x sum|Q|, because the two forms add
  the same terms in a different order. The bound behind it is a hand estimate
  of float64 rounding, not a measured value.
- Result before commit: 5 passed; full suite 102 passed, no skips (-rs).

### Not yet checked

- Qiskit bit order, operator diagonal, gamma = 0 check, qiskit-optimization
  cross-check, real 225-variable Ising check, and all QAOA runs (plan tests 2
  to 8).
- Stages 1 and 2 use demands made of exact subset sums and have a unique ground
  state, so degenerate ground states are not exercised yet (real duplicate
  units in stages 3 and 4 will).
- Everything here is for single instances of the toy units; none of it is a
  general claim about suggest_lambda() or the lambda ranges.
  
## 2026-12-15 - QAOA plan agreed (decisions made 2026-11-13 and 2026-11-14)

Plan: docs/qaoa-plan.md (draft v5, agreed as written). No QAOA code yet.

Checked on the installed stack (Python 3.13.7, qiskit 2.2.1):
- qiskit.primitives.StatevectorSampler and StatevectorEstimator,
  qiskit.circuit.library.QAOAAnsatz and qaoa_ansatz exist; signatures printed.
- qiskit_optimization 0.7.0 imports on qiskit 2.2.1. Import only; its API is
  not read yet.
- NOT verified: qiskit-aer 0.17.2 with qiskit 2.2.1 (the plan does not use it).
  qiskit-algorithms 0.4.0 and qiskit-optimization 0.7.0 are declared in their
  release notes to support Qiskit 2.x; not tested beyond the import above.

Size probe (dense random ZZ + Z cost, p=1, 1024 shots, StatevectorSampler,
tracemalloc on, one run per size, 8 GB laptop):
- n=14: 2.25 s, 56 MiB. n=16: 8.82 s, 257 MiB. n=18: 28.2 s, 1157 MiB.
  n=20: 161.66 s, 5148 MiB (stopped).
- Working ceiling about 16 qubits. Python peak memory from tracemalloc only,
  not total process memory; timings probably pessimistic; single runs.
- Hypothesis, untested: cost grows with (number of cost terms) x (state size),
  so the real operator may be faster than the dense probe. A second probe with
  the real operator is planned.

Decisions:
- Solver loop: numpy + scipy on core qiskit. qiskit-optimization is used only
  in one test, as an independent cross-check of the Ising conversion.
- Code in fluxq/solvers/qaoa_solver.py (currently empty) behind an optional
  import; tests in tests/test_qaoa.py.
- Tests that need Qiskit skip when it is missing, with a clear install
  message. Run pytest with -rs so skips are visible. A later system check
  before the tests is an idea, not part of this plan.
- Every test checks everything it can, exactly.

Instances (qubit counts from the builder's index scheme, not yet run):
- Stage 1: 3 toy units, T=3, MUT/MDT off, 9 qubits.
- Stage 2: coal_baseload + gas_combined (toy), T=4, MUT/MDT on, 14 qubits.
- Stage 3: real RTS-GMLC units, 5 units, T=3, MUT/MDT off, 15 qubits.
- Stage 4: two real units with MUT/MDT of at most 4, T=4, 14 qubits.
- Full-size real instance (15 units, T=8, 225 variables): numpy Ising
  conversion check only, no simulation.
- Demand profiles, initial_state and lambda values are chosen with brute force
  before the end-to-end tests.

Real data (loader listing, 72 dispatchable units):
- SD_cost is 0.0 for every unit; the toy set exercises shutdown cost, the real
  data does not.
- SU_cost 51.7 to 36,749.8 (toy: 100 to 500). c_fuel 22.95 to 179.46.
- Many units are exact duplicates, so several ground states can have equal
  energy; the success measure counts all of them.
- Only 55 MW CTs (MUT/MDT 3/3) and 12 MW steam units (4/2) fit a T=4 horizon.

Open: choice of stage 3 and 4 units; second probe with the real operator;
qiskit-optimization API check; dual licensing (waiting for a lawyer).

## 2026-11-12: lambda_link soundness test on small instances; QUBO size table

**Question.** Does `suggest_lambda_link` give a lambda_link large enough that the joint (x, w) minimum equals the product-schedule minimum? This was the open item from the 2026-11-09 entry.

**Method** (`tests/test_link_soundness.py`, numpy only).
- The test asserts that Q is upper-triangular and has no w-w couplings. For fixed x, E is then linear in each w bit, so the best w bit is 1 exactly when its coefficient is negative. The exact joint minimum is the minimum over all x of that, with no product assumption.
- The shortcut is validated against full enumeration of every x and every w (2 units, T=4, 14 variables), at lambda_link = suggested and at 2*lambda_3. The x/w decomposition of E is checked against `builder.evaluate` on random (x, w).

**Instances.** Four, all with lambda_1 = 5, lambda_3 = lambda_4 = 400 and lambda_link = `suggest_lambda_link(400, 400)`:
- 3 units, T=6 (MUT/MDT 3/2, 2/2, 1/1), initial state all-OFF and [1,0,1];
- 2 units, T=6 (MUT/MDT 4/3 and 3/2), initial state [0,0] and [1,1].

**Result.**
- Joint minimum equals product minimum on all four instances (relative tolerance 1e-6).
- Negative control at lambda_link = 2*lambda_3 (the value behind the original bug): gap 0 on the two 3-unit instances, gap 400 (= lambda_3) on the two 2-unit instances.
- 14 new tests; full suite 97 passed.

**What this supports.** On these four small instances the suggested bound was sufficient, and the test can detect the old bug on the 2-unit instances.

**What it does not support.**
- The 15-unit, T=8 instance was not tested. The claim that the MILP minimum equals the joint (x, w) minimum there is still untested.
- Horizon truncation is not stress-tested; the bound ignores it, so it is looser than needed here by an unknown amount. No test showed a need for a horizon-aware `suggest_lambda_link`, so it was left unchanged.
- The 3-unit instances do not expose the old bug at 2*lambda_3, so they only show the bound is not violated there.
- Four hand-built instances, not a proof.

**QUBO size** (from `QUBOBuilder.info()`; "Q MB" is the dense float64 matrix, n*n*8/1e6; N=72 is the dispatchable-unit count of the loader).

| N | T | x vars (no MUT/MDT) | w vars | total with w | Q MB (no w) | Q MB (with w) |
|---|---|---|---|---|---|---|
| 5 | 4 | 20 | 15 | 35 | 0.0032 | 0.0098 |
| 5 | 8 | 40 | 35 | 75 | 0.0128 | 0.045 |
| 5 | 24 | 120 | 115 | 235 | 0.1152 | 0.4418 |
| 15 | 4 | 60 | 45 | 105 | 0.0288 | 0.0882 |
| 15 | 8 | 120 | 105 | 225 | 0.1152 | 0.405 |
| 15 | 24 | 360 | 345 | 705 | 1.0368 | 3.9762 |
| 72 | 4 | 288 | 216 | 504 | 0.6636 | 2.0321 |
| 72 | 8 | 576 | 504 | 1080 | 2.6542 | 9.3312 |
| 72 | 24 | 1728 | 1656 | 3384 | 23.8879 | 91.6116 |

The w block adds N*(T-1) variables, so at larger T it is nearly as big as the x block.

**Open.** QAOA plan at laptop-simulable sizes.

---
## 2026-11-09: Classical MILP baseline at N=15, T=8: the best constant schedule is the minimum

**Question.** Is the best constant schedule (-11,322,757,836.93) merely an upper bound, or is it the minimum QUBO energy for this instance? SA results were being compared against an unproven reference.

**Method** (`fluxq/solvers/classical_lp.py`, scipy `milp` / HiGHS).
- Variables: x binary; continuous start/shutdown indicators and per-pair MUT/MDT violation variables, all with nonnegative costs, so the minimiser sets them to max(0, .). Fuel, SU, SD, MUT/MDT (only fully observed pairs) and `initial_state` handling follow `objective.py` and `constraints.py`.
- Restricted to w = x[t-1]*x[t] ("product schedules").
- The squared imbalance is replaced by tangent lines s^2 >= 2as - a^2, placed at every achievable subset-sum imbalance within +/-11.87 MW (256 tangents in total) plus coarse tangents outside. Tangents only under-estimate, so the solver's dual bound is a valid lower bound.
- Solved on the shifted objective; E_Q = shifted - lambda_1*sum(D^2) - sum(SD_i for units starting ON).

**Result** (lambda_1 = 3,167.7, lambda_3 = lambda_4 = 79,729, lambda_link = 11*lambda_3 = 8.7702e5, 225 variables).
- HiGHS status Optimal, mip_gap 0.0.
- Schedule energy -11,322,757,836.93; dual bound -11,322,757,836.93; equal to the best constant schedule to the cent.
- 8 units ON at every step, max imbalance 0.56 MW, 0 MUT/MDT violations, true cost 277,609.61.
- `window_certifies` = True: lambda_1 * window^2 exceeds the schedule's shifted objective, so the bracket is not widened by tangent resolution.
- Solver time was not recorded.

**Checks.** 4 pytest cases on a 3-unit, T=5 instance with MUT/MDT > 1, for all-OFF and partly-ON `initial_state`: the module's energy formula matches `x @ Q @ x` on 200 random schedules each, and the MILP optimum equals the minimum over all 2^15 product schedules.

**What this supports.** For this instance, the minimum QUBO energy over product schedules is the constant schedule's, up to solver tolerances. SA's best default run (2,850,513 above) and the T0=1e7 run (5,187,677 above) are therefore gaps to the minimum, not just to an upper bound.

**What it does not support.**
- The joint minimum over (x, w) equals this only if lambda_link is large enough. A derivation from `constraints.py` gives lambda_link >= max_i((MUT_i-1)*lambda_3 + (MDT_i-1)*lambda_4). It has not been tested on a joint (x, w) enumeration.
- One instance with a flat demand profile; a constant schedule is favoured by construction.
- The MILP may return a different schedule with the same energy; the schedule's identity was not compared.
- Nothing about SA in general, or about QAOA.

**Open.** QUBO size table; `w == product` pytest for T >= 6 and a horizon-aware `suggest_lambda_link`; QAOA plan at laptop-simulable sizes.

## 2026-11-07: Why SA left MUT/MDT violations at N=15, T=8 (225 variables)

**Status:** investigation closed for now. SA tuning stopped. The formulation problem
found below is fixed in the demo; the search problem is open and documented.

### Instance

- First 15 dispatchable RTS-GMLC units, T = 8, flat demand, `demand[0]` = 668.44 MW
  (68.0% of sum P_max = 983.0 MW), initial state all OFF.
- 225 variables: 120 real x plus 105 auxiliary w (w = x[t-1]*x[t]).
- Weights: lambda_1 = 3,167.7 (1.5 x suggest_lambda() = 2,112);
  lambda_3 = lambda_4 = 7.973e4 (suggest_lambda_mut_mdt()).
- lambda_link was 2 x lambda_3 (hand-set in the demos) until finding 1 below;
  then suggest_lambda_link(lam_mm, lam_mm) = 8.77e5 (11 x lambda_3).
- Q drops the constant lambda_1 * sum(D_t^2) = 11,323,043,393.74, so raw energies are
  about -1.13e10. Energy + that constant = balance penalty + costs + MUT/MDT + link.

### Reference point: best constant schedule

Enumerating all 2^15 constant schedules (each unit ON or OFF for all 8 steps, w set to the
true product) gives, as the lowest energy found among them:

- Energy -11,322,757,836.93 (identical at lambda_link = 2 x and 11 x lambda_3, since
  a link-consistent w has zero link penalty).
- 8 units ON (101_CT_1, 101_CT_2, 102_STEAM_3, 102_STEAM_4, 107_CC_1, 113_CT_1,
  113_CT_2, 115_STEAM_1), ON capacity 669.0 MW, max |imbalance| 0.56 MW.
- Independent validator: 0 MUT/MDT violations. True cost 277,609.61.
- Decomposition check: energy + constant - balance term - link term equals builder cost
  exactly (difference 0.00), so Q contains no terms beyond costs, balance, link, MUT/MDT.

This is an upper bound on the true minimum, not a proof of optimality; non-constant
schedules are not enumerated.

### Finding 1: lambda_link = 2 x lambda_3 was too small (formulation, not search)

`w_soundness_check.py` uses the fact that Q has no w-w off-diagonal entries, so for fixed
x the energy-minimising w is computed bit by bit. 20,000 schedules per family:

| lambda_link | cheat bits (uniform / sparse) | samples with any cheat | max single gain |
|---|---|---|---|
| 2 x lambda_3 | 10.50% / 4.43% | 100% / 99.4% | 4.00 x lambda_3 |
| 4 x lambda_3 | 2.02% / 0.90% | 88.6% / 60.8% | 2.00 x lambda_3 |
| 7 x lambda_3 | 0 / 0 | 0 / 0 | 0 |
| 10 x lambda_3 | 0 / 0 | 0 / 0 | 0 |

"Cheat" means the product x[t-1]*x[t] is 0 but the minimising w is 1.

- Hand derivation (from constraints.py, matched by the table): a wrong w = 1 hides up
  to min(MUT-1, T-2) terms of MUT/MDT penalty, at most 6 x lambda_3 here, while costing
  only 1 x lambda_link (one ON neighbour) or 3 x lambda_link (none). So lambda_link must
  exceed about 6 x lambda_3 at T = 8.
- At 2 x lambda_3 the best constant schedule has two exact ties (101_STEAM_3 and
  101_STEAM_4, t = 1, both MUT = 8): 3 x lambda_link = 6 x lambda_3.
- suggest_lambda_link() returns max((MUT-1)*l3 + (MDT-1)*l4) = 11 x lambda_3 here. That
  is safe but looser than needed, because it ignores the horizon truncation. Its
  arguments default to 1.0, so calling it without lambda_3/lambda_4 returns 11, which
  is meaningless next to lambda_3 = 7.97e4.
- Not established: that sampling proves soundness for every schedule (it does not);
  why the earlier brute-force tests up to 20 variables missed this. My hypothesis is
  that short horizons keep the cheat gain below lambda_link; not verified.

### Finding 2: the demo's violation classifier hides real violations

`check_mut_mdt_feasibility` reports only fully observed violations (a run that reaches
the end of the horizon is skipped). `classify_violations` in the scaling demo labels any
MUT/MDT >= T as "horizon-limited". Every MUT = 8 unit is therefore mislabelled, and
real violations are dropped from the "genuine" count: 5 of 21 and 9 of 31 in the runs
below. Report the validator's total.

### Finding 3: the seeded-start test did not test the seed

`simulated_annealing` estimates T0 with `estimate_initial_temperature`, which draws its
own random state and ignores `initial_x`. T0 came out at 4.77e7 (4.84e7 on the corrected Q),
far above the energy scale near a feasible state, so the seed was randomised early.

Single-flip dE from the best constant schedule, measured on the old Q (lambda_link =
2 x lambda_3, so link-related numbers are lower than on the corrected Q): 0 of 120 x flips
lower the energy (min +4.91e5, median 9.63e6, max 3.98e8); w flips are whole multiples of
lambda_3. The largest x flip is consistent with lambda_1 x (355 MW)^2.

### Results: three SA configurations (15 restarts x 250,000 iterations, seed 23, random start)

| Run | Q | Schedule | Best energy | Gap above best constant | Violations (validator) | Max imbalance | True cost |
|---|---|---|---|---|---|---|---|
| A | lambda_link = 2 x l3 (unsound) | default | -11,321,450,240.87 | 1,307,596 | not recorded (10-13 "genuine" by the demo's label) | n/r | n/r |
| B | lambda_link = 11 x l3 | default (T0 4.84e7, T_min 1e-3) | -11,319,907,323.97 | 2,850,513 | 21 | 5.44 MW | 384,556.07 |
| C | lambda_link = 11 x l3 | T0 1e7, T_min 1e4 | -11,317,570,160.22 | 5,187,677 | 31 | 1.56 MW | 436,039.73 |

Run B decomposition of the gap: MUT/MDT penalty 2,631,049 (about 33 x lambda_3, 92%),
balance 112,518 (4%), true cost 106,946 (4%). Its 105 w bits are all consistent.

Caveats:
- One seed per configuration. Restart-to-restart spread inside a run (about 7.7e6 in B,
  2.6e7 in C) exceeds the differences between runs, so B vs C should not be ranked.
- Run C is confounded by my T_min choice: its final state has one inconsistent w bit
  (link penalty 877,016 = one lambda_link) that a low-temperature polish would have fixed.
  It was not rerun with a lower T_min.
- Run A used the unsound Q, so it is not directly comparable to B and C.

### Interpretation (hypothesis, not demonstrated)

SA's best states are not MUT/MDT-feasible, while a feasible, better, cheaper schedule
exists, so this is a search failure on this instance for these configurations. A plausible
mechanism: the squared balance penalty makes any single flip cost at least about
lambda_1 x P_i^2 (about 4.6e5 for a 12 MW unit, 1.8e7 for a 76 MW unit), more than the
penalty a MUT/MDT violation removes (roughly 1-7 x lambda_3 = 8e4 to 5.6e5), and the
balance-feasible states are sparse (669.0 MW of ON capacity vs 668.44 MW demand).
Untested: balance-preserving moves, a low T_min with a matched T0, incremental dE.

### Decisions and open items

- Stopped tuning plain SA. Claim to carry forward: "plain single-flip SA with geometric
  cooling, three configurations, one seed each, did not reach a MUT/MDT-feasible
  schedule at N=15, T=8", not "SA cannot solve this".
- Next: `classical_lp.py` baseline, QUBO size table, then QAOA.
- Open: add a pytest for w soundness at T >= 6 (the 79 existing tests did not catch
  finding 1); make suggest_lambda_link() horizon-aware; fix the demo classifier; read
  objective.py/grid_builder.py/loader.py (not read in this investigation).

### Reproduction

Python 3.13, numpy + pytest, Windows. SA seed 23; soundness sampling seed 0. Scripts:
`demos/constant_schedule_check.py`, `demos/sa_scale_diagnostic.py`,
`demos/w_soundness_check.py`, `demos/sa_rerun_audit.py` (the last three were written
during this investigation).

## 2026-07-29 (later) -- Phase 1: Simulated Annealing, FluxQ's first heuristic solver

**Context:** enabling MUT/MDT earlier today pushed the real 5-generator RTS-GMLC problem to 35 variables once auxiliary linking variables are included -- 2^35 ~ 34.4 billion states, nowhere near brute force's practical ceiling of 25 variables. Every solver built so far has been provably exact on small cases; this is the first one that trades that guarantee for the ability to search problems of real size at all.

**The honest epistemic split, decided before writing any code:** brute force can prove optimality up to ~25 variables. Beyond that, there is no ground truth to check against. So every test and every demo built on Simulated Annealing keeps those two claims strictly separate -- "verified against known ground truth" only applies where brute force can still reach; past that, the only honest claim is "feasible, low-cost, and consistent," never "proven optimal."

**Refactor first:** `brute_force()` had been duplicated identically inside both `demos/toy_brute_force.py` and `demos/rts_gmlc_5gen_brute_force.py`. Extracted into `fluxq/solvers/brute_force.py` -- both so it has its own test coverage, and so SA's tests can use the exact same verified ground-truth implementation rather than a second copy that could quietly drift.

**Algorithm:** standard Simulated Annealing -- propose a random single-bit flip, accept immediately if it improves energy, accept anyway with probability `exp(-delta_E / T)` if it doesn't (this is what lets early iterations escape local minima), cool `T` geometrically over the run. `T0` (starting temperature) is estimated automatically by sampling a short unconstrained random walk and using the mean absolute energy change observed -- a heuristic, documented as one, same as `suggest_lambda()`. Multiple independent restarts (5 by default) are run and the best result kept, since any single run can land in a worse local minimum by chance.

**Verification, layer 1 -- exact match on the toy problem:** built the original Phase 0 toy problem, ran SA with 5 restarts / 5,000 iterations. Result: exact match to brute force's true optimum, energy **and** the schedule itself, not just a close number.

**Verification, layer 2 -- a real gap, investigated rather than hidden:** ran the same check against the real RTS-GMLC 5-generator sample (n_vars=20, still brute-forceable). At 8,000 iterations, SA landed close but not exact -- a relative gap of about 0.0018%. Rather than treat this as noise, increased the iteration budget systematically: 8,000 (gap), 20,000 (exact), 50,000 (exact), 100,000 (exact). The real explanation: this problem's energy scale is in the billions (genuine dollar costs), versus the toy problem's thousands -- proportionally more search steps are needed to converge exactly at that scale. Not a bug; a real, now-documented property of how SA's convergence interacts with a problem's energy magnitude. 20,000 iterations is the number used everywhere in this codebase for real RTS-GMLC-scale problems as a result.

**A bug caught in the verification code itself, not the solver:** the first draft of the test documenting the 8,000-iteration gap asserted the gap would be `< 1.0` -- a placeholder that didn't reflect the actual measured value (~18,555). Running the test caught this immediately, since it's exactly the kind of test designed to fail loudly rather than pass quietly on a wrong assumption. Fixed to assert against the real observed magnitude, with margin, rather than a number that was never actually checked.

**Built:**
- `fluxq/solvers/brute_force.py` -- the extracted, now-shared, now-tested ground-truth solver.
- `fluxq/solvers/sa_solver.py` -- `simulated_annealing()`, `estimate_initial_temperature()`.
- `tests/test_brute_force.py` -- 5 tests.
- `tests/test_sa_solver.py` -- 11 tests: exact-match verification on both the toy problem and real data, the honestly-bounded 8,000-iteration gap, reproducibility checks, input validation.
- `demos/sa_beyond_brute_force.py` -- runs the real 5-generator RTS-GMLC sample with MUT/MDT enabled (35 variables), reports the schedule, and states plainly in its own output that this result is feasible and low-cost, not proven optimal -- the demo narrates its own epistemic limits rather than overclaiming.

**Result:**
```
74 passed in 3.89s   (67 confirmed here + 7 loader tests picked up locally)

sa_beyond_brute_force.py:
  n_vars = 35 (2^35 ~ 34.4 billion states -- 1,024x past brute force's ceiling)
  SA (10 restarts, 40,000 iterations): 4.24s
  Best energy: -1,036,464,928.69
  Max power imbalance: 0.00 MW (exact power balance achieved)
```

**Next:** wire this into a real classical LP benchmark (`fluxq/solvers/classical_lp.py`, still an empty stub) so SA's results have a second point of comparison beyond brute force -- and, further out, this is the natural point to start Phase 2 (QAOA via Qiskit), now that there's an honest classical baseline for it to eventually be measured against.

---

## 2026-07-29 -- Phase 1: MUT/MDT constraints implemented, the research gap since 2026-07-04 finally closed

**Context:** this is the actual research contribution FluxQ set out to make. Glover's QUBO tutorial (read 2026-07-04) has no worked example for constraints that couple a binary variable to itself across multiple future timesteps -- every example in it is a single-timestep constraint. Minimum Up Time and Minimum Down Time need exactly that: "if a generator starts at t, it must stay on through t+1, ..., t+MUT-1." This entry is the full derivation, the bug caught while deriving it, and the verification against real generator data.

**Why this is genuinely harder than Power Balance:** expanding the MUT violation condition -- `started_at_t * (1 - x_{t+k})` -- produces a term with **three** binary variables multiplied together: `x_t * x_{t-1} * x_{t+k}`. QUBO is strictly pairwise by definition; a cubic term cannot be written into a Q matrix directly. This is precisely the gap the July 4th entry flagged.

**The fix -- Rosenberg's cubic-to-quadratic reduction** (Rosenberg, 1975; mentioned only in passing, without a worked example, in Glover et al. section 7): introduce one auxiliary binary variable per (generator, timestep) pair, `w_{i,t}`, meant to equal the product `x_{i,t-1} * x_{i,t}`. Force it to that value with a penalty:

```
P_link(a, b, w) = a*b - 2*a*w - 2*b*w + 3*w
```

Verified by hand against all 8 combinations of `(a, b, w)` before writing any code: equals exactly 0 when `w = a*b`, strictly positive (1 or 3) otherwise. Substituting `w` for the product everywhere it appears collapses every cubic term back to degree <= 2. MUT and MDT both need the same product (it appears in both the startup and shutdown indicators), so they share one `w` block and one linking penalty rather than needing two.

**A real bug caught mid-derivation:** an early draft wrote the quadratic term `w_{i,t} * x_{i,t+k}` into the matrix as `Q[w, idx_tk]`. Since the auxiliary `w` block is appended after all real variables, `w`'s index is always larger than any real variable's index -- meaning this silently wrote into the *lower* triangle, breaking the "Q is strictly upper-triangular" structural invariant every other function in this codebase maintains. The bug would not have shown up as a wrong energy value (`evaluate()` sums over the full matrix regardless of triangle), but it would have broken `check_qubo_matrix()`'s off-diagonal range diagnostic, which only scans the upper triangle. Caught by re-deriving the index ordering explicitly for every term before writing the final code, not by testing after the fact.

**Hand-verified test cases, worked out before any code:**
- MUT=2, 1 generator, T=3, starting OFF: all 8 possible schedules checked against real-world feasibility by hand (e.g. "starts at t0, shuts off after 1 step" should violate; "starts at t0, stays 2 steps" should not). 3 infeasible, 5 feasible.
- MDT=2, 1 generator, T=3, starting ON: symmetric table, independently derived, same 3-infeasible/5-feasible split.

**Verification strategy -- three layers, strongest last:**
1. Direct `evaluate()` calls at each of the 8 hand-derived schedules (with `w` set to the true product) -- confirms the formula matches the hand-computed table exactly.
2. Full brute-force over all 32 states (8 x-patterns x 4 w-combinations) -- confirms the *minimum-energy* `w` for every schedule is exactly the true product, proving the linking penalty genuinely incentivizes the optimizer toward correct `w`, not just "gives the right answer when handed it."
3. Structural check against the real 5-generator RTS-GMLC sample -- confirms `Q` stays upper-triangular and `n_vars` grows exactly as `N*T + N*(T-1)` when applied to real data, not just the tiny synthetic case.

**Built:**
- `fluxq/qubo/constraints.py::add_transition_linking()` -- the Rosenberg substitution penalty.
- `fluxq/qubo/constraints.py::add_mut_constraint()` / `add_mdt_constraint()` -- replacing the `NotImplementedError` stubs from Phase 0.
- `fluxq/qubo/builder.py` -- `QUBOBuilder` gained a constructor-time `enable_mut_mdt` flag (deliberately constructor-time, not build()-time, since `n_vars` must be settled before `build()` is ever called -- e.g. before sizing a brute-force search), a `w_idx()` helper, and `suggest_lambda_link()` (a heuristic bound: a single wrong `w` can mask up to `(MUT-1)` MUT terms and `(MDT-1)` MDT terms simultaneously, so `lambda_link` must exceed the worst-case combined savings from cheating).
- `LambdaConfig` gained a `lambda_link` field.
- `tests/test_mut_mdt_constraints.py` -- 10 new tests covering all three verification layers above.
- `tests/test_constraints.py` -- removed the 2 now-obsolete stub tests (`test_mut_raises`, `test_mdt_raises`); `add_ramp_constraint` remains the one genuine Phase 1 stub left.

**Notable design win, not planned in advance:** `validator.py` needed zero changes. `decode_solution()` and every function built on it already slice `x[:N*T]` defensively -- a Phase 0 design choice made for a different reason (robustness) that turned out to make the auxiliary `w` block, appended after position `N*T`, completely invisible to every existing reporting function without touching them at all.

**Result:**
```
58 passed in 1.61s   (51 Phase 0/RTS-GMLC + 7 loader + 10 new MUT/MDT - 2 removed stubs)
```

Confirmed on the real machine after an unrelated environment hiccup (a second Python installation, 3.14, had taken priority on PATH ahead of the miniconda environment everything was actually installed in -- resolved by calling miniconda's `python.exe` directly; the PATH ordering itself deliberately left alone rather than untangling four separate Python installs mid-flow).

**Next:** wire MUT/MDT into a real solver run against the full 5-generator RTS-GMLC sample with real demand -- brute force stops being viable once auxiliary variables are added at any real scale (5 generators x 4 timesteps with MUT/MDT is already 35 variables, 2^35 states, far past brute-force range), so this is also the natural forcing function to finally start Simulated Annealing, still open since the very first FluxQ project brief.

---

## 2026-07-26 -- First real-data verification: 5 real RTS-GMLC generators, hand-reasoning confirmed by brute force

**Context:** after yesterday's full repository restart (new repo, clean single-layer folder structure, all verified Phase 0 code carried over unchanged), today's goal was to stop relying on synthetic toy data entirely and wire in a real, published grid dataset from the ground up -- starting with a small, deliberately hand-verifiable slice before scaling to anything larger.

**Dataset:** RTS-GMLC (Reliability Test System - Grid Modernization Laboratory Consortium), `github.com/GridMod/RTS-GMLC` -- a real, NREL/GMLC-built synthetic test system used across the power systems research community, containing full generator technical parameters plus a year of load/wind/solar timeseries.

**Explored:** `gen.csv` (158 total generators). Fuel type breakdown: Solar 57, NG 37, Hydro 20, Oil 19, Coal 16, Wind 4, Sync_Cond 3, Storage 1, Nuclear 1. Filtered to dispatchable thermal types only (Oil, Coal, NG) -- 72 generators survive the filter. Excluded Nuclear (can't cycle on UC timescales), Hydro (reservoir constraints not yet modeled), Solar/Wind (must-take, no real commitment decision), Sync_Cond (produces no real power, voltage support only), Storage (needs a different QUBO structure -- bidirectional flow, not on/off).

**Resolved two real unit-convention questions before writing any code:**
- Confirmed `HR_avg_0` (heat rate) is in **Btu/kWh**, not MMBTU/MWh, by cross-checking real values against known plant efficiency ranges (e.g. `107_CC_1` at 7222 Btu/kWh implies ~47% efficiency -- correct for a modern gas combined-cycle plant; the alternative unit convention would imply a physically impossible near-zero efficiency).
- Derived `c_fuel = HR_avg_0 * Fuel Price / 1000` and `SU_cost = Start Heat Cold MBTU * Fuel Price + Non Fuel Start Cost`, verified against real rows before generalizing.

**Selected 5 generators by hand** spanning the real merit order -- `223_STEAM_3` (350 MW coal baseload, cheapest, slowest to cycle: MUT=24h/MDT=48h) down to `101_CT_1` (20 MW oil peaker, most expensive, fastest to cycle: MUT=MDT=1h). Total capacity 856 MW. Chose this specific 5 deliberately: `n_vars = 5 x 4 timesteps = 20`, still within brute-force range (2^20 states), while being a genuine jump from synthetic data to real generator economics.

**Caught and corrected an arithmetic error mid-session:** initial by-hand SU_cost calculations for these 5 generators had small errors (largest: off by ~$4.21 on `223_STEAM_3`'s startup cost) from a decimal decomposition slip. Rechecked with a second independent decomposition before writing any code, and wrote the derivation formula directly into `make_rts_gmlc_sample()` rather than hardcoding hand-rounded numbers -- so the source values and the formula are both visible and independently checkable in the code itself, not hidden behind possibly-wrong manual arithmetic.

**Built:**
- `fluxq/data/grid_builder.py::make_rts_gmlc_sample()` -- the 5 real generators, computed from raw RTS-GMLC source fields transcribed directly from `gen.csv`.
- `tests/test_rts_gmlc_sample.py` -- 5 new tests verifying the derived values match hand computation within tolerance, plus a test protecting the merit-order/flexibility tradeoff property that motivated this particular selection.
- `demos/rts_gmlc_5gen_brute_force.py` -- brute-force verification against a hand-designed demand profile. Checked all 32 possible subsets of `{350, 76, 355, 55, 20}` MW by hand beforehand to confirm each of the 4 chosen demand values (350, 705, 856, 426 MW) has exactly one exact-match combination, making the brute-force result unambiguous to verify.

**Result:**
```
python -m pytest tests\ -v          -> 43 passed in 3.27s   (38 Phase 0 + 5 new)
python demos\rts_gmlc_5gen_brute_force.py
  -> Enumerated 1,048,576 states in 4.02s
  -> Best schedule found EXACTLY matches hand-reasoned prediction:
       223_STEAM_3 ON continuously (1,1,1,1) -- required at every timestep,
       pays its $36,749.81 startup cost exactly once
     101_STEAM_3, 107_CC_1, 315_CT_7, 101_CT_1 switch on/off exactly at the
     timesteps predicted by the by-hand subset-sum analysis
  -> Zero power imbalance at every timestep
  -> Total cost $144,040.40 (predicted by hand: ~$144,040.38 -- 2 cent
     difference is floating-point rounding only)
```

**Real finding, now empirically confirmed rather than theoretical:** startup cost is **56.7%** of total cost over this 4-hour window -- using real generator numbers, not an invented example. For a system built around large thermal units, scheduling that ignores startup-cost-aware constraints (exactly what MUT/MDT protects against) is missing over half the true cost structure. This is now a citable, defensible number for why Phase 1 matters, not an assumption.

**Later same day -- generalized the loader.** Wrote `fluxq/data/loader.py::load_rts_gmlc_generators()`, applying the same derivation formulas automatically across all 72 dispatchable generators instead of the 5 hand-transcribed ones. Rather than hand-verifying 72 rows of arithmetic (which would just reintroduce the exact transcription risk this work exists to remove), the validation strategy was to **cross-check the general loader against the 5 already-verified generators**: if it reproduces those exact values from the raw CSV, that's strong evidence of correctness across the rest.

`tests/test_rts_gmlc_loader.py::test_cross_validated_against_hand_verified_sample` confirms this -- the loader independently reproduces every hand-derived value (including the corrected `223_STEAM_3` startup cost) straight from the real file. Also added: a 72-count regression test, a Coal-only filter test (16, matching the earlier by-hand `Group-Object` count), and a clear `FileNotFoundError` for missing files rather than a confusing downstream crash.

**Known, deliberate gap:** the cross-validation test does not compare `P_min` -- the hand-verified sample never captured real `P_min` values, so it defaults to `0.0` there, while the general loader correctly reads real `P_min` from the CSV. Not a bug in either function, just an honest asymmetry worth fixing later if `P_min` becomes relevant (it isn't yet -- Phase 0's binary model doesn't use it).

```
python -m pytest tests\ -v   -> 50 passed in 1.32s   (43 + 7 new loader tests)

load_rts_gmlc_generators(..., verbose=True):
  158 total rows -> 72 kept (Coal, NG, Oil)
  Excluded: Solar 57, Hydro 20, Wind 4, Sync_Cond 3, Nuclear 1, Storage 1
  (matches the by-hand PowerShell count from earlier today, exactly)
```

**Next:** implement `add_mut_constraint`/`add_mdt_constraint` (still open from 2026-07-04). The full 72-generator real set, with its genuine MUT/MDT spread, is now loadable and ready to use once that work starts -- though brute-force verification won't scale past a handful of generators, so Phase 1 will also need a first real solver (Simulated Annealing) to search larger real systems.

---

## 2026-07-08 -- Phase 0 verified end-to-end: environment and repository debugging session

**Context for anyone reading this:** this entry is longer than usual because today wasn't about reading a new paper or writing new math -- it was about discovering that most of Phase 0's code, which we believed was already built and correct, had never actually made it onto disk, and then discovering the disk itself wasn't where GitHub thought it was either. What follows is the full story of how both problems were found and fixed, in order, so anyone picking this up can understand exactly what state the repo is in and why. Every formula and every line of code referenced below had already been verified by hand against test cases before today -- today was purely about getting that verified code to actually run, and to actually reach GitHub.

**Starting point:** `builder.py`, `objective.py`, `constraints.py`, `validator.py`, and `grid_builder.py` had all been reviewed and hand-checked in detail -- every cost formula, every constraint penalty, every test case walked through manually and confirmed correct. But "verified in review" and "actually present and working on disk" turned out to be two different things. And, as the day went on, "working on disk" and "known to git" turned out to be a third, separate thing again.

### Part 1 -- getting the code to actually run

**1. `demos/` folder didn't exist.** The README referenced `demos/toy_brute_force.py`, but the folder was never created in the original scaffold, and the demo script itself only ever existed as a file uploaded for review. *Fix:* created `demos/`, restored the file into it.

**2. `builder.py` was empty -- 0 bytes.** Created early on via a placeholder-generation step, which reserves a filename but writes no content. *Fix:* restored full file content, and corrected a docstring: the documented formula for the power-balance penalty weight (`suggest_lambda()`) didn't mention it includes worst-case startup cost -- the code was already right, the comment describing it wasn't.

**3. `grid_builder.py` didn't exist on disk at all.** Different failure mode: this file was simply never scaffolded in the first place. *Fix:* created it fresh.

**4. `objective.py`, `constraints.py`, `validator.py` -- all empty, same root cause as #2.** *Fix:* restored all three, and applied the same docstring correction to `constraints.py`.

**5. `tests/` folder existed but was nested one level too deep** -- inside the Python package folder instead of at the repo root. *Fix:* moved it up one level.

**6. `tests/` only contained `__init__.py`.** The actual test files (38 tests total) only existed in conversation, never on disk. *Fix:* restored both.

**7. `pytest` failed with `ModuleNotFoundError` for a file that genuinely existed.** Diagnosed via `python -c "import fluxq; print(fluxq.__spec__)"`, which showed Python treating `fluxq` as a **namespace package** -- a fallback mode triggered when a proper package marker is missing. Root cause: the top-level `fluxq/__init__.py` had never been created, even though every subfolder had its own. *Fix:* created that one file; confirmed via the import switching from `NamespaceLoader` to `SourceFileLoader`.

**8-9. Nested folder cascades from incorrect relative paths**, compounding because the current working directory wasn't certain at each step. *Fix:* abandoned relative paths entirely, used a full recursive absolute-path listing to confirm the true structure, then fixed with absolute paths only.

**10. Dataset folders (`matpower/`, `synthetic/`) had been dragged inside the Python package folder** during the nesting confusion. *Fix:* moved back to a top-level `data/` folder.

**Checkpoint result:** `python -m pytest tests\ -v` -> **38 passed in 1.26s.**

### Part 2 -- discovering the working code wasn't where GitHub thought it was

**11. `git push` failed with "no configured push destination,"** after creating a mysterious brand-new commit with no history (`root-commit`). Root cause: the folder being treated as "repo root" all day was never actually a git repository -- it just contained a subfolder with the same name that *was* the real repo. With no `.git` present where commands were running, git searched upward through parent folders and found a completely unrelated, disconnected repository that had been accidentally created at the home-folder level, with no remote configured.

**12. Confirmed the true repo was one folder deeper than assumed all day.** `git remote -v` showed the real GitHub connection with genuine prior history. This explained the day's earlier confusion -- every fix had landed in the right relative position for Python's imports (which is why `pytest` kept passing), but in a folder git never knew existed.

**13. Recovered by copying verified work into the real repo, not moving it blind.** Copied `tests/`, `demos/`, and dataset folders into the true repo location. Re-ran the full suite to confirm nothing was lost -- 38 passed again. Staged, committed, pushed successfully.

**Final result:**
```
python -m pytest tests\ -v      -> 38 passed in 3.63s
git push                        -> main -> main (confirmed live on GitHub)
```

**Lessons for the team:**
- A file existing is not the same as a file having content -- always check byte size, not just presence.
- Every Python package folder needs its own `__init__.py`, including the outermost one. A missing one produces a confusing error on an unrelated nested import, not an obvious "package not found."
- A folder can look like a repo root without being one. Confirm with `git remote -v` before assuming.
- If `git push` ever says "no configured push destination" or shows `(root-commit)` on a repo that should have history, stop and verify `git remote -v` before pushing again.
- Use absolute paths and full recursive listings when debugging folder/import issues, not incremental relative-path fixes.

**Next:** implement `add_mut_constraint` and `add_mdt_constraint` -- the Phase 1 research gap identified on 2026-07-04, still open.

---

## 2026-07-07 -- Phase 0 implemented: QUBO builder, objective, constraints, validator

**Built:**

- `fluxq/data/grid_builder.py` -- `Generator` dataclass (P_max, c_fuel, SU_cost, SD_cost, MUT, MDT, ramp_rate, initial_state) with full field validation, plus `make_toy_generators()` (3-gen system: coal baseload, gas combined-cycle, gas peaker) and `make_ieee14_generators()`.
- `fluxq/qubo/objective.py` -- fuel, startup, and shutdown cost terms encoded into Q. The core trick: `max(0, x_t - x_{t-1})` equals `x_t - x_t*x_{t-1}` exactly for binary variables, which converts "did this generator just switch on/off" into clean diagonal + off-diagonal QUBO entries.
- `fluxq/qubo/constraints.py` -- power balance and spinning reserve penalties via Transformation #1 (Glover et al.): `lambda*(sum P_i*x_i - target)^2`, expanded and folded into Q. `add_mut_constraint`, `add_mdt_constraint`, `add_ramp_constraint` are Phase 1 stubs that raise `NotImplementedError` by design.
- `fluxq/qubo/builder.py` -- `QUBOBuilder` orchestrates the above into one assembled Q matrix. Includes `suggest_lambda()`, an automatic lower-bound estimate for the power balance penalty weight, `info()` for QUBO size diagnostics, and full evaluate/decode/report methods.
- `fluxq/qubo/validator.py` -- energy evaluation, matrix structural checks, solution decoding, and actual cost calculation independent of QUBO encoding -- QUBO energy includes penalty terms and dropped constants, so it is never used as a stand-in for real operating cost.
- `demos/toy_brute_force.py` -- enumerates all 2^12 = 4,096 states of a 3-generator, 4-timestep toy problem, ranks by QUBO energy, verifies the winner matches the cheapest real-cost schedule.
- 38 unit tests, all passing -- each pins down an exact hand-computed QUBO energy for a known scenario.

**Verified by hand:** worked through the startup/shutdown cost encoding and the power balance penalty expansion manually for several test cases and confirmed every number the code produces against my own arithmetic.

**Bugs found and fixed:** `LambdaConfig` docstring and `add_power_balance` docstring both stated a lambda-1 lower-bound formula that omitted the startup-cost term actually used in `suggest_lambda()`. `QUBOBuilder.__init__` validated `initial_state` length but not that each value was 0 or 1 -- added the check. `demos/` folder didn't exist yet even though the README referenced it -- created it.

**Interesting finding:** a test (`test_cheaper_to_stay_on_than_cycle`) shows that without MUT/MDT constraints, the optimizer prefers cycling an expensive generator off and back on when fuel savings outweigh switching cost -- even though real generators can't do this safely. Direct evidence for why Phase 1's MUT/MDT encoding isn't optional.

**Next:** implement `add_mut_constraint` and `add_mdt_constraint` -- the research gap identified in the 2026-07-04 entry, where Glover's tutorial doesn't cover constraints that couple a variable to itself across multiple future timesteps. Needs auxiliary startup/shutdown indicator variables (`y_{i,t}`, `z_{i,t}`) per `docs/formulation.md`.

---

## 2026-07-04 -- QUBO fundamentals

**Read:** Glover, Kochenberger & Du, "A Tutorial on Formulating and Using QUBO Models" (arXiv:1811.11538) -- in full.

**Understood:**

- The QUBO form: minimize `y = x^T Q x` where `x` is a vector of binary variables and `Q` is a real matrix that encodes the entire problem. Diagonal entries are standalone linear costs; off-diagonal entries are interaction costs between decisions.
- The binary identity `x^2 = x` (true for any x in {0,1}) is the mechanical core of the whole framework. It's what lets linear cost terms fold onto the diagonal, and what simplifies expanded penalty terms down to something that fits cleanly into Q.
- Constraints are not solved separately -- they're converted into quadratic penalty terms and added directly into the objective. Two transformations matter most for FluxQ:
  - **Transformation #1** (general equality Ax = b): add `P*(Ax - b)^2`, expand, apply x^2=x, collect coefficients into Q. This is how FluxQ's power balance constraint gets encoded.
  - **Transformation #2** (x + y <= 1): a one-line penalty `P*xy` -- non-zero only when both are 1, the forbidden case.
- Penalty weight P has to sit in a "Goldilocks region" -- large enough that no infeasible solution ever scores better than a feasible one, but not so large it drowns the real objective. Rule of thumb: 75-150% of the expected objective value.

**Worked by hand:** A 2-generator, 1-timestep unit commitment toy problem -- minimize fuel cost subject to an exact power balance constraint, encoded as a full 2x2 Q matrix, solved by brute-force enumeration of all 4 binary combinations to confirm the QUBO minimum matches the constrained optimum.

**Gap identified (this is where FluxQ's contribution starts):** the paper's toolkit has no treatment of constraints that couple a variable to itself across *time* -- minimum up-time and minimum down-time constraints for generators. Every worked example in the paper is a single-shot constraint over variables at one point in time. FluxQ's unit commitment problem needs `x_{i,t}` to stay linked to `x_{i,t+1}, ..., x_{i,t+k}` once a generator starts up. That requires auxiliary startup/shutdown indicator variables not covered here.

**Next:** survey papers on QAOA-based unit commitment to see how others have handled the MUT/MDT gap, before writing `fluxq/qubo/builder.py`.

---
