# QAOA plan for FluxQ

Status: AGREED, 2026-12-15 (draft v5 as written). All section 10 decisions
made. No QAOA code is written yet.

## 1. Goal

Run QAOA (Qiskit, statevector simulation on a laptop CPU) on small FluxQ
unit-commitment QUBOs and compare the result with an exact brute-force
reference. The aim is to learn how QAOA behaves on instances that fit. It is
not a claim of quantum advantage, and the instances are far smaller than the
15-unit, T=8 case (225 variables) used for the classical solvers.

## 2. Environment: what is verified and what is not

Installed (env check 2026-11-12): Python 3.13.7, numpy 2.3.3, scipy 1.16.2,
qiskit 2.2.1, qiskit-aer 0.17.2, qiskit-algorithms 0.4.0,
qiskit-optimization 0.7.0.

- Verified on the installed qiskit 2.2.1 (signatures printed 2026-11-12):
  qiskit.primitives.StatevectorSampler, StatevectorEstimator,
  qiskit.circuit.library.QAOAAnsatz and qaoa_ansatz all exist.
- Declared in release notes only (not tested on this install):
  qiskit-algorithms 0.4.0 and qiskit-optimization 0.7.0 support Qiskit 2.x and
  use V2 primitives only.
- NOT verified: qiskit-aer 0.17.2 with qiskit 2.2.1.
- The solver uses only core qiskit (V2 primitives, qaoa_ansatz, SparsePauliOp),
  numpy and scipy. It does not need qiskit-aer or qiskit-algorithms.
  qiskit-optimization is used only inside one test (section 8, item 5).
- Qiskit stays an optional extra for the package. QAOA code raises a clear
  error if qiskit is missing. Tests that need Qiskit skip when it is missing,
  and the skip message says clearly that Qiskit must be installed to run all
  tests (decided 2026-11-13, replacing an earlier fail-instead-of-skip
  decision). The QUBO and classical solvers still work without Qiskit. Nothing
  is added to the core package without agreement.
- Test policy: every test checks everything it can, exactly, with no loose
  tolerances without a stated reason. A skip is never a pass: run pytest with
  -rs so skip reasons are printed.
- Later (not part of this plan): a system check that runs before the tests and
  confirms every required package is installed.

## 3. Size limit (measured, not guessed)

Probe: dense random ZZ + Z cost operator, p=1, 1024 shots, StatevectorSampler,
tracemalloc on, one run per size, 8 GB RAM laptop. Python peak memory is from
tracemalloc only (not total process memory) and tracemalloc slows the run, so
timings are probably pessimistic. Single runs, no noise estimate.

    n    run time (s)   python peak (MiB)
    14        2.25               56
    16        8.82              257
    18       28.2              1157
    20      161.66             5148   (stopped here)

Working ceiling: about 16 qubits. n=18 is borderline, n=20 is impractical on
this laptop with this generic path.

Hypothesis (untested): memory and time scale with (number of cost terms) x
(state size). A real small instance has far fewer Ising terms than the dense
probe, so real timings may be better. A second probe with the real operator
is needed before relying on this.

## 4. Instances

Qubit count = n_vars from QUBOBuilder. With enable_mut_mdt=True the builder
allocates N*(T-1) auxiliary w variables for every unit, whether or not the
unit has MUT/MDT above 1.

Stage 1 (machinery check, no MUT/MDT):
- make_toy_generators() (3 units), T=3, enable_mut_mdt=False.
- n_vars = 3*3 = 9 qubits.
- Tests the QAOA code on a plain QUBO against brute force (512 states).
  A failure here points at the QAOA code, not the MUT/MDT formulation.

Stage 2 (with MUT/MDT):
- make_toy_generators()[:2] (coal_baseload MUT 3 / MDT 2, gas_combined
  MUT 2 / MDT 1), T=4, enable_mut_mdt=True.
- n_vars = 2*4 + 2*(4-1) = 14 qubits (8 x + 6 w).
- Exact reference: brute force over all 2^14 = 16,384 bitstrings including w.
  The MILP is a second check only if classical_lp.py accepts this instance
  (not checked; it covers product schedules only).

Stage 3 (real parameters, no MUT/MDT):
- Real RTS-GMLC units from load_rts_gmlc_generators() (the 5-unit
  make_rts_gmlc_sample() is the starting candidate), T=3, enable_mut_mdt=False.
- 5 units * 3 steps = 15 qubits.
- Purpose: real fuel and startup cost scales, which differ a lot from the toy
  set. Use several different real subsets, not one, so a result is not an
  accident of one choice of units.

Stage 4 (real parameters, with MUT/MDT):
- Two real units with MUT/MDT of about 2 to 4 steps, T=4, enable_mut_mdt=True,
  14 qubits. The units must be chosen from the loader output (not yet listed).
- Real MUT/MDT are ceil(hours); several real units (for example 24 and 48 hours)
  exceed any horizon that fits, so those are excluded from this stage.

Facts about the real data (loader listing of gen.csv, 2026-11-14; 72
dispatchable units: Coal, NG, Oil):
- P_max runs from 12 to 355 MW. c_fuel from 22.95 to 179.46. SU_cost from 51.7
  to 36,749.8 (toy set: 100 to 500). SD_cost is 0.0 for EVERY unit, so the real
  data never exercises the shutdown-cost code path; the toy set does.
- (MUT, MDT) pairs present: 1/1 (20 MW CTs), 3/3 (55 MW CTs), 4/2 (12 MW
  steam), 8/4 (76 MW steam), 8/5 (355 MW CC), 8/8 (155 MW steam), 24/48 (350 MW
  steam).
- Many units are exact duplicates (for example 113_CT_1 to 113_CT_4, and
  315_STEAM_1 to 315_STEAM_5). Duplicates create several equal-energy ground
  states, so P_opt must be the total over ALL degenerate ground states, and the
  brute-force reference must count them.
- The five units in make_rts_gmlc_sample() match the loader rows (checked by
  hand arithmetic for c_fuel and SU_cost). This becomes a test (item 8,
  section 8).

Candidates (to be chosen together):
- Stage 4 needs MUT/MDT of at most 4 steps, so only the 55 MW CTs (3/3) and the
  12 MW steam units (4/2) qualify. Option A: 315_CT_6 (55 MW, 3/3) plus
  115_STEAM_1 (12 MW, 4/2), different sizes. Option B: two 55 MW CTs with
  different c_fuel (for example 315_CT_6 at 40.202 and 207_CT_1 at 50.732).
  Avoid identical pairs.
- Stage 3: several 5-unit subsets of mixed sizes, including the five units of
  make_rts_gmlc_sample().

Full-size check (no quantum simulation):
- The real 15-unit, T=8 instance (225 variables) cannot be simulated; the probe
  ceiling is about 16 qubits. It is used only for the numpy Ising conversion
  check, and for a comparison of coefficient ranges (largest and smallest
  nonzero coefficient, term counts) between toy and real instances. Whether a
  large coefficient range makes QAOA harder is a hypothesis, not a finding.
- Energies are near 1e10, so exact floating-point equality will not hold. The
  test needs a stated relative tolerance with a reason.

Not planned: a coarser time step. The loader converts hours to steps as
ceil(hours) and has no time-step parameter, so this would need a core change.

Not yet chosen (decide together, using brute force):
- demand profile for each stage (chosen so the exact minimum is balanced and
  feasible; same approach as the earlier runs),
- initial_state (builder default is all OFF; assumed, to confirm),
- lambda values. Start from QUBOBuilder.suggest_lambda() and, for stage 2,
  suggest_lambda_link(lambda_3, lambda_4) (always pass both arguments). These
  are heuristic bounds. Confirm with brute force that the exact QUBO minimum is
  feasible and that w equals the product in it.

## 5. QUBO to Ising conversion (derived by hand, to be tested)

QUBO: E(x) = sum_i Q[i,i] x_i + sum_{i<j} Q[i,j] x_i x_j (Q upper-triangular).
Use x_i = (1 - Z_i)/2, so bit 1 is Z eigenvalue -1.

    constant   = sum_i Q[i,i]/2 + sum_{i<j} Q[i,j]/4
    coeff Z_i  = -Q[i,i]/2 - (1/4) * sum_{j != i} Q[min(i,j), max(i,j)]
    coeff Z_iZ_j (i<j) = Q[i,j]/4

Cost operator H = constant*I + sum h_i Z_i + sum J_ij Z_i Z_j as a
SparsePauliOp. Qiskit bitstrings are, I believe, little-endian (qubit 0 is the
rightmost character). Verify this with a test, do not assume.

## 6. QAOA procedure

- Ansatz: qaoa_ansatz(cost_operator=H, reps=p). p=1 first (2 parameters),
  p=2 (4 parameters) if time allows.
- Expectation value: exact. Either StatevectorEstimator (confirm that
  default_precision=0.0 gives the exact expectation) or plain numpy.
- Optimizer: a coarse grid over (gamma, beta) for p=1, then a scipy.optimize
  refinement from the best grid points. Record all seeds and starting points.
  Parameter order in the ansatz must be confirmed in the docs first.
- Final probabilities: exact, not sampled. At these sizes sampled counts
  saturate (1,023 distinct bitstrings in 1,024 shots at n=20), so sampling is a
  poor success measure. The Qiskit API for exact probabilities is NOT yet
  checked; the cost is diagonal, so numpy on the final statevector is the
  fallback.
- Run-time estimate (arithmetic from the probe, not measured for the real
  operator): 100 evaluations at n=14 is roughly 4 minutes.

## 7. Success measure

Computed against the exact enumeration of all 2^n bitstrings:
1. P_opt: total probability of the exact QUBO ground state(s). With duplicate
   units there can be several equal-energy ground states; count all of them.
2. P_feasible: total probability on bitstrings with zero MUT/MDT violations
   and power balance within tolerance (validator functions to be confirmed).
3. Normalised energy: r = (E_max - <E>) / (E_max - E_min), plus the same value
   for the uniform state, as the random baseline. Random baseline for P_opt is
   1/2^n.

Caveat: with large penalty weights, <E> is dominated by penalty terms, so r can
look good while P_feasible is poor. Report all three. Never call a result
"optimal" unless it matches the exact reference.

## 8. Checks before trusting any result (tests)

1. Ising mapping, numpy only, no Qiskit: for every bitstring of the stage 1 and
   stage 2 QUBOs, the Ising energy equals x @ Q @ x.
2. Qiskit operator check (skips with a clear install message without Qiskit): the
   diagonal of H as a matrix equals the QUBO energies with the bit order mapped
   correctly. This catches the little-endian question.
3. gamma = 0 check (skips with a clear install message without Qiskit): <H> in the QAOA
   state equals the
   mean of E over all bitstrings, since the state is the uniform superposition.
4. Stage 1 end to end: QAOA best P_opt and r compared with brute force.
5. Independent cross-check (skips with a clear install message without
   qiskit-optimization): the Ising operator built by our numpy conversion equals
   the one qiskit-optimization produces from the same QUBO, including the
   constant offset. First check that qiskit-optimization 0.7.0 imports and works
   on qiskit 2.2.1. Its API is not yet read.
6. Real-data Ising check (numpy only): on the real 225-variable QUBO, the
   Ising energy equals x @ Q @ x on many bitstrings, including the known best
   constant schedule (energy -11,322,757,836.93), within the stated relative
   tolerance.
7. Stage 3 and 4 end to end, as stage 1 and 2, on each real subset used.
8. Data consistency (skips with a clear message if gen.csv is not found): the
   five units of make_rts_gmlc_sample() equal the loader rows with the same
   names, field by field.

## 9. Risks and hypotheses (all untested)

- Penalty weights (lambda values in the thousands on the 15-unit instance) may
  make the QAOA landscape hard; scaling H by its largest coefficient may be
  needed. Stage 1 vs stage 2 shows whether the link and MUT/MDT penalties are
  the cause.
- The builder allocates w for every unit, including units with MUT = MDT = 1.
  Dropping them would cut qubits but changes the core package, so it is not
  part of this plan.
- suggest_lambda_link ignores horizon truncation and is only validated on the
  small cases in tests/test_link_soundness.py.
- Stage 2 may be inconclusive. That would be a finding to record, not a failure
  to hide.

## 10. Open decisions (Raji)

1. DECIDED (2026-11-13): numpy + scipy loop on core qiskit, with
   qiskit-optimization used only inside a test as an independent cross-check of
   the Ising conversion. Its 0.7.0 compatibility with qiskit 2.2.1 is declared in
   release notes only and must be checked on this install first.
2. AGREED (2026-11-13): choose demand profiles, initial_state and lambda values
   together, using brute force, before writing the end-to-end tests.
3. AGREED: code in fluxq/solvers/qaoa_solver.py (currently empty) behind an
   optional import, tests in a new tests/test_qaoa.py.
4. AGREED: run a second probe with the real operator before stage 2.

## 11. Not in scope

Later, separate topic: dual licensing (decision to be taken in a later chat; check
OAU's intellectual property policy first).


Hardware or D-Wave runs, noise models, ramp rate, the 15-unit instance, and
any change to the core QUBO code.