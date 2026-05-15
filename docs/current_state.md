# Current State

Snapshot of where the regression-eval effort stands. Updated 2026-05-15.

## Goal

Train `f(position) -> predicted_score` that approximates what the paranoid solver
would return if it ran from this position to terminal. Used at the leaves of a
depth-limited paranoid search inside PIMC, so the runtime AI can think from
52 cards left without exponential blowup.

Function is called the **eval**. Lives in `crates/hearts-core/src/solver/eval.rs`.

## Pipeline

1. **Data generation** — `cargo run --release --bin generate_training_data`.
   Deals a real 52-card hand, plays 24 cards forward with mixed bots (random /
   duck heuristic / rule-bot, 30/35/35), snapshots the 28-card trick-boundary
   state, runs paranoid solver to end-of-round, records (features, score).
   Parallel via rayon.

2. **Training** — `regression/train_eval.py`. Six modes:
   `linear`, `combinatorial`, `nn`, `tree`, `tree-combo`, `ensemble`.
   All consume the CSV produced in step 1.

3. **Runtime** — `pimc-dl` player type in the CLI. PIMC samples 30 worlds,
   each world calls depth-limited paranoid which calls `eval` at any 28-card
   trick boundary. Wired up; uses old 5K-trained linear weights currently.

## Training data

| File | Samples | Columns | Source |
|---|---|---|---|
| `regression/data/training_data.csv` | 5K | 36 (35 feat + score) | Local M5, Mar 30 |
| `regression/data/training_data_20k.csv` | 20K | 250 (208 raw cards + 6 scalars + 35 feat + score) | EC2 c7a.12xlarge, Mar 30, seed 123 |

The 20K CSV is the main dataset. Every row is a real 52-card Hearts deal played
24 cards forward, frozen at exactly 28 cards remaining at a clean trick boundary,
hero is whoever's on lead. Label = paranoid solver score (0-26) from that
position to end-of-round.

## Hand-crafted features (35)

Grouped by theme — full list in `crates/hearts-core/src/solver/eval.rs:8`.

- **Points already taken** (4): `ai_points_taken`, `opp_max_points`,
  `opp_total_points`, plus moon-shot flags
- **Q-spades tracking** (5): `ai_has_qs`, `ai_has_qs_exposed`,
  `ai_has_qs_protected`, `qs_already_played`, `qs_holder_other_spades`
- **Other high spades** (2): `ai_has_as`, `ai_has_ks`
- **Hearts state** (5): heart count, top hearts, low hearts, void in hearts,
  hearts remaining/in-play
- **Shape & control** (8): spade count, voids, top-card counts, longest suit,
  safe-card count
- **Lead/tempo** (3): `ai_has_lead`, `ai_can_lead_spades`, interaction
- **Hand-picked interactions** (8): pairwise products the modeler thought
  mattered (e.g. `ai_has_qs_x_opp_voids`, `ai_has_as_x_qs_in_play`)

Known issue: `ai_has_lead` is co-linear with the bias in training data because
every training row has hero on lead. The least-squares fit splits the constant
offset evenly between bias and this column. Means the eval at runtime is
**broken for non-leading positions**. Fix: drop the feature or expand training
distribution.

## Model leaderboard (test R^2 on 20K, moon-filtered)

| Rank | Model | Test R^2 | Test MAE | Notes |
|---|---|---|---|---|
| 1 | Combinatorial Ridge | 0.6246 | 3.16 | 35 + 529 pairs, alpha=100 |
| 2 | Simple-avg top-3 ensemble | 0.6163 | 3.26 | tree-combo + tree + combo-ridge |
| 3 | Stacked Ridge ensemble | 0.6143 | — | 4-model meta-Ridge |
| 4 | Simple-avg all-4 ensemble | 0.6126 | 3.30 | linear + combo + tree + tree-combo |
| 5 | Tree (XGBoost, 35 features) | 0.6091 | 3.28 | depth=6, lr=0.05 |
| 6 | Tree-Combo (XGBoost, 564 features) | 0.6018 | 3.30 | over-fits more |
| 7 | NN Small (214 raw cards) | 0.5902 | 3.35 | 214 -> 32 -> 1 |
| 8 | NN Large (214 raw cards) | 0.5807 | 3.41 | 214 -> 64 -> 32 -> 1 |
| 9 | Linear (35 features) | 0.5763 | 3.49 | baseline |

Plots in `regression/plots/`. Models saved in `regression/models/`.

## Key findings

1. **The R^2 ceiling is ~0.62** regardless of model class. Linear, trees, NN,
   and ensembles all land in a 5-point band around 0.58-0.62.

2. **Residuals are highly correlated across models** (mean off-diag 0.94 on the
   4-model ensemble). All models make similar errors on similar positions,
   so ensembling adds only +0.005-0.01 R^2.

3. **More data plateaus.** XGBoost learning curve on subsets [10%, 25%, 50%,
   75%, 100%] shows test R^2 going +0.033 -> +0.012 -> +0.012 -> +0.004 between
   chunks. Doubling data again would buy ~0.005-0.010 more.

4. **Training converges within capacity.** XGBoost val-RMSE plateaus to a tight
   range in the last 10 iterations; train R^2 caps at ~0.73 even with all data.
   So at most 73% of variance is explainable from these features in-sample.

5. **Feature importance is dominated by continuous point counts, not Q-spades
   binary flags.** Permutation/gain rankings put `ai_points_taken`,
   `opp_max_points`, `opp_total_points` at the top. Q-spades features are
   mid-tier — their info has largely diffused into the points distribution by
   trick 7. Linear weight magnitudes made Q-spades features look dominant only
   because they're binary (un-scaled by the regression).

6. **The eval is currently using stale weights** — `eval.rs` has the 5K linear
   model with R^2=0.59. We've never updated it to use any of the newer trained
   models. None of the above results are reflected in actual gameplay yet.

## What's left to decide

The honest question: does R^2=0.62 vs 0.58 actually matter in gameplay? We
haven't validated. Three directions, in increasing investment:

### Cheap: validate what we have

- Wire the combinatorial Ridge weights into `eval.rs`. Run `eval_agreement`
  (already exists) to measure move-pick agreement vs the exact solver. Old
  numbers were 25% on the 5K linear eval; we want to know if combo Ridge
  moves it materially.
- Head-to-head: `pimc-dl-combo` vs `pimc-dl-linear` vs `pimc` over many games.

If gameplay results are flat across evals, the R^2 chasing is moot and
attention should move to other parts of the pipeline (PIMC sampling, opponent
modeling, depth cutoff tuning).

### Medium: smarter feature engineering

- Lasso / Elastic Net on combo features to find which of the 529 pairs are
  actually load-bearing. Could give a much sparser model with similar R^2 (~50
  active features instead of 564), which matters for runtime cost.
- Fix the `ai_has_lead` co-linearity by expanding training-data position
  distribution to include non-leading hero positions.

### Expensive: change the regime

- Generate 50K-100K samples on a fresh EC2 run, especially with self-play
  positions instead of mixed-bot positions (matches deployment distribution).
- Larger / structured NN with card embeddings (rank-within-suit symmetry).
- Push the cutoff earlier in the round (24 cards left, 20 cards left). Need to
  generate new labels at that depth, but search becomes feasible from earlier
  game states.

## Open infrastructure issues

- `eval_position` does not handle the hero-not-on-lead case correctly (see
  `ai_has_lead` redundancy above).
- XGBoost trained models have no Rust deployment path yet. Linear/combo weights
  paste in trivially; trees would need a Rust code-gen step (dump trees as
  if-else chains).
- Combinatorial deployment needs `eval.rs` to compute the 529 pairwise products
  at runtime. Single function, not yet written.

## Files of interest

- `crates/hearts-core/src/solver/eval.rs` — feature extraction + weights
- `crates/hearts-core/src/solver/paranoid.rs` — solver + depth-limited variant
- `crates/hearts-core/src/search/pimc.rs` — PIMC over worlds
- `crates/hearts-core/src/belief/sampler.rs` — world sampling (rejection on voids)
- `crates/hearts-cli/src/bin/generate_training_data.rs` — data generation
- `crates/hearts-cli/src/bin/eval_agreement.rs` — move-agreement test
- `regression/train_eval.py` — all six training modes
- `regression/data/training_data_20k.csv` — main dataset (10 MB)
- `regression/plots/` — scatter plots, learning curves, training curves
