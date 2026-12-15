# Breadth: smoothing when one level is made of many features (paper §4.1.4, App. G–H, Figs. 2–5, Tables 1–9)

This folder was `experiments/multifeature/`. Step-by-step commands for every paper item are in
[`../REPRODUCE.md`](../REPRODUCE.md#414-and-app-gh-breadth-the-feature-toy).

| Paper | Script | Committed output in `out/` |
|---|---|---|
| Fig. 2, Table 2 | `figures_onset_window.py`, `width_analysis.py` | `slides/H10_onset_window.png`, `width_analysis.txt` |
| Fig. 3, Tables 3, 4, 7 | `figures_graded_bars.py`, `purity_fullness_chart.py` | `slides/H12_graded_bars.png`, `purity_fullness_chart.txt` |
| Fig. 4 | `figures_reframe.py` | `figR3_partners.png` |
| Fig. 5, Table 9 | `figures_slides.py F3`, `rectangle_toy.py` | `slides/F3_rectangle_toy.png`, `rectangle_toy.txt` |
| Tables 1, 5, 6 | `report_reframe.py`, `report_s1c.py` | `reframe_report.txt`, `s1c_report.txt` |
| Table 8 | `report_s1_r2a.py` | `s1_r2a_report.txt` |

**Shared code:** `simulator.py` and `r1_product.py`. Every paper item needs numpy and scipy only. The `image_*.py`
scripts (the FashionMNIST runs of the report's §4) also need torch and `../fmnist/`.

---

## Experiment A: smoothing when one level of the data is made of many features

Index of this folder, written 2026-12-10. **Read [`REPORT_experiment_A.md`](REPORT_experiment_A.md).** It is the
current account and stands alone. Everything in [`history/`](history/) is older and partly out of date.

## The result in three sentences

Smoothing averages a sample with nearby training examples. That fills in detail only if those examples are in
the same group on every feature, and with many independent features of equal size they are not. On images the
same quantity decides (weight on images of another class), and a longer list is safer at an equal amount of
blending but not at an equal onset; a count made afterwards puts most of that gain, in three of four class
pairs, in the starting noise.

## Current documents

| File | What it is |
|---|---|
| [`REPORT_experiment_A.md`](REPORT_experiment_A.md) | The report. Result, evidence, what it means for real diffusion models and for the project, limits |
| [`PROOF_whole_example.md`](PROOF_whole_example.md) | The proof behind Section 2 of the report. Not yet checked by the theory report's author. Uses older words (table below) |
| [`RESULTS_image_ten.md`](RESULTS_image_ten.md) | The ten-class image run, written by the session that ran it. Section 4.2 of the report summarises it |
| [`RESULTS_image_judge.md`](RESULTS_image_judge.md) | The check of the image judge, written by the session that ran it. Section 4.3 summarises it |

## Words

The report uses the left column. The proof, the scripts, the output files and everything in `history/` use the
right one.

| In the report | Older words for the same thing |
|---|---|
| coarse mode (an example's pattern of groups) | cell (in the proof and the test-data files) |
| an example in the same coarse mode | partner, sibling |
| level to keep; group | kept split, coarse level; source |
| level to fill in; fine value | target split, fine level |
| nearest-pair blending | PL, two-point |
| other-class weight | `chi` |
| blending | `beta` |
| cell (one list, list size and onset, in the image runs) | cell |
| in a gap or in the wrong group | validity loss, source loss |
| a list built with several examples per mode | S1c |
| a random list | S1 |
| every combination in the list | full coverage; R1 (per-feature smoother), R2a (nearest pair) |

Two sets of tolerances were used to score samples. The report uses the strict one throughout. `REFRAME_3` uses
the loose one in its story section, so some of its figures are larger ($0.11$ where the report has $0.08$).

## Not run

So that nobody looks for them:

- **A trained network on the test data.** Section 7 of the report says what it would show.
- **Features that depend on each other.** Needs no run: the answer is the share of impossible combinations in
  whatever data one builds (Section 5).
- **How accurately the feature directions must be known (tilt).** This is Davin's separate result. Section 6's
  toy measures it for two features and the reverse operation only.
  `history/PLAN.md` cites it; his script is not in this checkout. `report_r2c_r2d.py` is the report stage for a mixed-sizes run
  (R2c) and a tilt run (R2d): `out/` holds no results for either, and the `RESULTS_R2c_R2d.md` that the old
  README links to was never written. `report_r2b.py` is in the same state.
- **A full sampler run on lists whose features differ in size.** Counted, and sampled on one list per ratio as
  a check (Section 3). Clearly different sizes are different levels, which timing separates.
- **Images without smoothing, in full.** Estimated from saved files instead (Section 4), and checked on three
  cells. `image_nosmooth.py` is the full run, ready and not launched; its predictions file is not written.

## Scripts

Paths are written into the scripts, so they and `out/` stay where they are. Run them from the repo root. The
command for each output is in the Sources section of `history/REPORT_experiment_A_full.md`, except for the last
runs: see the report's own Sources section. Script headers still
name `REFRAME_3_alignment.md` and `PLAN.md` without the `history/` prefix.

| Report section | Scripts | Main outputs in `out/` |
|---|---|---|
| Shared | `simulator.py`, `engine.py` | sampler, lists and smoothers for the test data |
| §1 timing | `width_analysis.py` | `width_analysis.txt` |
| §1, §2 modes and the split | `report_reframe.py` | `reframe_report.txt`, `reframe_summary.json` |
| §2 built lists | `report_s1c.py` | `s1c_report.txt` |
| §2 proof check | `proof_check.py` | `proof_check.txt` |
| §3 sizes | `ladder_count.py`; `ladder_sampler_check.py` (more ratios, and the sampler on such lists) | `ladder_count.txt`; `ladder_sampler_check.txt` |
| §4 noise and blending | `image_noise_baseline.py`; `image_nosmooth.py` (three-cell check) | `image_noise_baseline.txt`; `image3ns_smoke_report.txt` |
| §4.1 first run and its follow-up | `image_run.py`, `image_followup.py` | `image_report.txt`, `image_predictions.txt` |
| §4.1 second run | `image_confirm.py` | `image2_report.txt`, `image2_predictions.txt` |
| §4.1 audit of the first two runs | `image_audit_cells.py`, `image_audit_lists.py`, `image_audit_margins.py` | `image_audit.txt` |
| §4.1 third run | `image_sizes.py` | `image3_report.txt`, `image3_predictions.txt` |
| §4.2 ten classes | `image_ten.py`, `image_ten_recheck.py` | `image10_report.txt`, `image10_predictions.txt` |
| §4.3 judge check | `image_judge_check.py`, `image_blend_sheet.py` | `image_judge_check.txt`, `blends_sandal_sneaker.png` |
| §5 per-feature smoothing | `report_s1_r2a.py` | `s1_r2a_report.txt` |
| §6 the reverse operation (rectangle toy) | `rectangle_toy.py` | `rectangle_toy.txt` |
| Figures | `figures_reframe.py`, `figures_image_ten.py` | `figR1` to `figR8`; the report shows `figR3`, `figR4`, `figR7`, `figR8` |
| Earlier stages, behind no table in the report (it cites `r1_product.py` for one formula) | `r1_product.py`, `r1_mixed_scale.py`, `check_all_or_nothing.py`, `fmnist_neighbours.py`, `report_r2b.py`, `report_r2c_r2d.py` | `r1_*`, `all_or_nothing_check.txt`, `fmnist_neighbours.txt` |

In `out/`, run outputs carry the run's prefix (`image_report.txt`, `image2_report.txt`, ...): `image_` first run,
`image2_` second, `image3_` third, `image10_` ten classes. Three `image_` files belong to no single run:
`image_audit.txt`, `image_judge_*` and `image_noise_baseline.txt`.

Removed from the folder on 2026-12-10, and still in git history up to commit `70a1cbf`: the short test runs
(`*smoke*`), the run logs (`*_log_all.txt`), and `out/v1_bridge095/`, the first version of the first runs, which
`history/README_first_runs.md` still mentions. The `image3ns_smoke_*` files are kept: the report cites them as a
three-cell check.

## `history/`

Kept as a record. Each file has a note at its top pointing here. Results in them stand unless the table says
otherwise; what is out of date is mostly the reading around them.

| File | What it was | What is out of date |
|---|---|---|
| `REPORT_experiment_A_full.md` | The long version of the report: every table, the image runs told one by one, the audit, the command for every number | Says "partner". Lacks the split of the image result into starting noise and blending. Still the place to look up a command or a run's details |
| `REFRAME_3_alignment.md` | The working document the report was written from: merged plan, run log, story | Loose tolerances in its story. Headline is the starting claim (the smoother must know the directions), which the report keeps as one case only. It was edited after the run whose stop rule it states |
| `REFRAME_1_frame.md`, `REFRAME_2_ideal_plan.md` | The reframing of the question and the plan made from it | Written before the runs. `REFRAME_3` changed the plan |
| `PLAN.md` | The first plan and its predictions | The starting claim, and stages (R2b, R2c mixed sizes, R2d tilt) with no results here |
| `RESULTS_S1_R2a.md` | Results of the first test-data runs | The numbers stand, and the table in Section 5 of the report comes from here. The reading around them is the old one |
| `RESULTS_fmnist_neighbours.md` | A count of how often nearest FashionMNIST images differ in class | Stands. It was the reason for the ten-class run |
| `README_first_runs.md` | This folder's first README: the first runs (R1), where the smoother is applied feature by feature | Covers only that stage. Links to a results file that was never written |
