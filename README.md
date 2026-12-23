# Blind wafers: a slot-swap audit of virtual metrology accuracy on unmeasured slots — v1.1

Code and results for the paper
*Blind Wafers: A Slot-Swap Audit of Virtual Metrology Accuracy on Unmeasured Slots*
(D. Surahman and Y.-M. Hsieh, manuscript for IEEE Transactions on Semiconductor Manufacturing).

A VM model is trained and scored on the slots a fab measures. Slots that are never measured ("blind wafers")
have no checked accuracy. The audit swaps one measured slot per lot for a blind slot, estimates the blind error,
and a sequential rule says **fail**, **supported** or **open**. The VM model is either frozen (balanced slots) or keeps updating (random slots).

**Changes in v1.1.** The rule fails a plan only if the lower bound is above the margin (0.2 of the routine error), so fail and support exclude
each other. Differences are divided by the current routine error (mean of the last 50 lots), not by an old reported error (`rule_current.py`), and the rule is
checked for an ageing and a regularly updated model (`seq_updated_check.py`). Added: simulation of retraining during the audit, all 120 three-position plans, validity check of the balanced schedule, and a
second public data set with every wafer measured (Infineon); the same lot-size weights for all estimators that sample blind wafers (`*_w` keys in `compare_onerun.json`). Results that the paper no longer prints are kept in `results/`.

## Use it in your fab

`code/blind_audit.py` needs only numbers your MES/VM database already holds (no model internals):

```python
from blind_audit import balanced_schedule, random_schedule, current_scale, audit_estimate, audit_rule
slots = balanced_schedule(blind_slots=[2, 3, 4, 5, 6, 7, 8, 9], n_lots=100)   # audit slot for each lot; random_schedule if the model keeps updating
# d[k] = |VM-metrology| of the audit wafer of lot k  minus  mean |VM-metrology| of its routine wafers
# r = mean |VM-metrology| of the routine wafers of each lot, starting 50 lots before the audit
outcome, lots_used, lo, hi = audit_rule(d, current_scale(r), method='eb')   # or method='hedged'
```

`python -I code/blind_audit.py` runs a simulated example.

## Data (all public; not redistributed here)

| Data | Source | Used for |
|---|---|---|
| BOSCH plasma etch, 88 wafers in 10 lots, every wafer measured | Sayyed et al., Zenodo, doi:10.5281/zenodo.17122442 (files `Si_Oxide_etch_89_points.csv`, `Process_data.nc`, `Dictionary_process.nc`; OES `Day_*.nc` for `oes_features.py`) | Blind error, audit, comparison with existing methods, rule on real gaps |
| WM-811K wafer maps (`LSWMD.pkl`), 21,762 lots with all 25 wafers mapped | Wu, Jang, Chen, IEEE TSM 28(1), 2015 | Slot effect on fully measured lots |
| Infineon equipment sensor data, 1319 wafers in 54 lots, every wafer tested (`EquipmentData.zip`) | Pleschberger, Zernig, Kaestner, Zenodo, doi:10.5281/zenodo.4282611 | Audit estimate against the known blind error |
| Infineon PVD AlCu, v2 (`apc_spc_AlCu_inputs_outputs.csv`) | Mević, Laber, Krivic, Zenodo, doi:10.5281/zenodo.23442538 | Where metrology falls by slot in another fab |

Production data of the industrial partners (data sets Q1–Q4, F1, F2, T1–T8, S1) are confidential and are not part of this release.
Results that use them (production slot facts, dense-lot runs of the rule, lots needed in production, replay) cannot be rerun from this package.

## Scripts and results

Run from the package folder, e.g. `python -I code/blind_bosch_all.py <bosch dir> results/blind_bosch.json`.
Scripts that start with `blind_audit_bosch.py` and `compare_methods_bosch.py` load their shared part from these two files, so keep all scripts in `code/`.

| Script | Output in `results/` | Paper |
|---|---|---|
| `blind_bosch_all.py` | `blind_bosch.json` | Blind vs reported error by plan; audit estimates |
| `lot_gaps_bosch.py` | `lot_gaps.json` | Single fixed slot at each position; per-lot gap of plan 1 vs rotating; SD of etch depth |
| `blind_bosch_more.py` | `blind_bosch_more.json` | Boosting model, position as input, every 1–3 slot plan |
| `compare_onerun_bosch.py` | `compare_onerun.json` | Estimators of the blind error on one set of 200 draws |
| `compare_methods_bosch.py` | `compare_methods.json` | Audit against existing estimators and sampling rules |
| `oes_features.py`, `compare_oes_bosch.py` | `compare_oes.json` | Same with OES features |
| `audit_balanced_bosch.py` | `audit_balanced.json` | Balanced vs random audit slot |
| `audit_slot_bosch.py`, `bosch_round1.py` | `round1_bosch.json` | Equal-cost replacement, estimands, IPW active testing |
| `eqcost_ri_bosch.py`, `ri_gsi_sens_bosch.py` | `eqcost_ri.json`, `ri_gsi_sens.json` | Equal cost; RI/GSI at 1, 5, 10% thresholds |
| `rule_real_gap_bosch.py` (uses the sequences in `rule_net3.py`) | `rule_real_gap.json` | Rule with the reported error as scale (not printed any more); bootstrap interval of the ratio |
| `rule_current.py bosch <bosch dir>` (uses `rule_net3.py`) | `rule_current_bosch.json` | Rule with the current routine error as scale, as printed in the paper |
| `seq_updated_check.py` | `seq_updated.json` | Wrong decisions at the margin: frozen, ageing and updated model |
| `bosch_all_plans.py` | `bosch_all_plans.json` | All 120 three-position plans |
| `toy_retrain.py` | `toy_retrain.json` | Simulation: audit wafers used for retraining |
| `seq_balanced_check.py` | `seq_balanced.json` | Every-lot rule with a balanced schedule, fixed scale (not printed any more) |
| `build_infineon.py`, `infineon_blind.py`, `infineon_skill.py` | `infineon_log.json`, `infineon_raw.json`, `infineon_skill.json` | Infineon data |
| `fw_options_bosch.py` | `fw_bosch.json` | Handling the first wafer in training |
| `wm811k_slot.py` | `wm811k_slot.txt` | Slot 1 or 25 vs random slot, WM-811K |
| `pvd_slots.py` | `pvd_slots.json` | Slot coverage, PVD data |

`rule_net3.py` holds the empirical-Bernstein and hedged confidence sequences; its main part runs on production data and is kept only for reference.

Every number of the paper that comes from public data is listed with its file and key in `TRACE.md`.

## Environment

Python 3.12; numpy 1.26, pandas 2.3, scipy 1.13, scikit-learn 1.7, h5py for the `.nc` files (`requirements.txt`).
Seeds are fixed in each script; `rule_real_gap_bosch.py` reproduces `results/rule_real_gap.json` exactly (about 2 minutes on a laptop).

## Licence and citation

Code: MIT (`LICENSE`). Results files: CC BY 4.0. Please cite the paper and the data sets above (`CITATION.cff`).
