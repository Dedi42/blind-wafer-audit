"""Check every public-data number of the paper against the results files and write TRACE.md.
Each row: where it is in the paper, the number as printed, and the expression that gives it from results/.
A row passes if the expression, rounded like the printed number, equals it.  usage: python -I code/check_trace.py"""
import json, os, re, math
here = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(here, '..', 'results')
J = {f[:-5]: json.load(open(os.path.join(R, f), encoding='utf8')) for f in os.listdir(R) if f.endswith('.json')}
wm = [float(x) for x in re.findall(r'\d+\.\d+', open(os.path.join(R, 'wm811k_slot.txt')).read())]
B, M, C, E, G, F, O, RG, LG, P, A, R1 = (J[k] for k in ('blind_bosch', 'blind_bosch_more', 'compare_onerun', 'eqcost_ri', 'ri_gsi_sens', 'fw_bosch', 'compare_oes', 'rule_real_gap', 'lot_gaps', 'pvd_slots', 'audit_balanced', 'round1_bosch'))
TY, RC, SU, AP, IL, IR, IS = (J[k] for k in ('toy_retrain', 'rule_current_bosch', 'seq_updated', 'bosch_all_plans', 'infineon_log', 'infineon_raw', 'infineon_skill'))
pc = lambda a, b: 100 * (a / b - 1)
ss = LG['single_slot']; rat = [v['ratio'] for v in ss.values()]; bl = [v['blind'] for v in ss.values()]
add = lambda p: [v['blind'] for v in C[p]['added_slot'].values()]
est = lambda p, k, f: C[p]['estimators'][k][f]
plans = ('1', '1,10', '1,5,10')
rows = [
 # section, paper text, printed, value
 ('V-A', 'PVD: share of measured wafers in six slots (%)', '99.9', 100 * P['top6_share']),
 ('V-A', 'PVD: measured wafers', '5208', P['wafers']),
 ('V-B', 'depth trend per position (%)', '0.27', -B['slope_pct_per_wafer'][0]),
 ('V-B', 'lots with falling trend', '10', B['slope_pct_per_wafer'][1]),
 ('V-B', 'first wafer above lot mean (%)', '1.0', B['profile']['1'][0]),
 ('V-B', 'last wafer below lot mean (%)', '1.0', -B['profile']['10'][0]),
 ('V-B', 'SD of etch depth (um)', '0.40', LG['depth_sd_um']),
 ('V-B', 'plan 1 reported error (um)', '0.26', B['plans']['1']['reported']),
 ('V-B', 'plan 1 blind error (um)', '0.63', B['plans']['1']['blind']),
 ('V-B', 'plan 1 ratio', '2.41', RG['1']['ratio']),
 ('V-B', 'plan 1 ratio, lot bootstrap low', '1.90', RG['1']['ratio_ci'][0]),
 ('V-B', 'plan 1 ratio, lot bootstrap high', '3.02', RG['1']['ratio_ci'][1]),
 ('V-B', 'WM-811K: slot 1 vs random slot (%)', '8.5', 100 * (wm[0] - 1)),
 ('V-B', 'WM-811K: slot 25 vs random slot (%)', '8.5', 100 * (wm[1] - 1)),
 ('V-B', 'WM-811K: CI low, min of slots 1, 25 (%)', '6', 100 * (min(wm[2], wm[4]) - 1)),
 ('V-B', 'WM-811K: CI high, max of slots 1, 25 (%)', '11', 100 * (max(wm[3], wm[5]) - 1)),
 ('V-B', 'rotating, plan 1 size (um)', '0.22', B['plans']['1']['rotating']),
 ('V-B', 'single fixed slot: smallest ratio', '2.2', min(rat)),
 ('V-B', 'single fixed slot: largest ratio', '3.5', max(rat)),
 ('V-B', 'single fixed slot: smallest blind error (um)', '0.35', min(bl)),
 ('V-B', 'single fixed slot: largest blind error (um)', '0.63', max(bl)),
 ('V-B', 'single fixed slot: fewest training wafers', '6', min(v['n_train_per_fold'] for v in ss.values())),
 ('V-B', 'single fixed slot: most training wafers', '9', max(v['n_train_per_fold'] for v in ss.values())),
 ('V-B', 'plan 1: lots where rotating was better', '9', LG['plan1_lot_gaps']['positive']),
 ('V-B', 'plan 1: mean per-lot gap (um)', '0.36', LG['plan1_lot_gaps']['mean']),
 ('V-B', 'plan 1: cluster-t low (um)', '0.19', LG['plan1_lot_gaps']['t_ci'][0]),
 ('V-B', 'plan 1: cluster-t high (um)', '0.53', LG['plan1_lot_gaps']['t_ci'][1]),
 ('V-B', 'plan 2, 5, 9 hidden error (%)', '29', pc(B['plans']['2,5,9']['blind'], B['plans']['2,5,9']['reported'])),
 ('V-B', 'boosting plan 1 reported (um)', '0.32', M['models']['boost 1']['reported']),
 ('V-B', 'boosting plan 1 blind (um)', '0.58', M['models']['boost 1']['blind']),
 ('V-B', 'boosting plan 1, 10 reported (um)', '0.22', M['models']['boost 1,10']['reported']),
 ('V-B', 'boosting plan 1, 10 blind (um)', '0.38', M['models']['boost 1,10']['blind']),
 ('V-B', 'boosting plan 1, 5, 10 reported (um)', '0.33', M['models']['boost 1,5,10']['reported']),
 ('V-B', 'boosting plan 1, 5, 10 blind (um)', '0.25', M['models']['boost 1,5,10']['blind']),
 ('V-B Fig. 4', 'fixed plans of one to three positions', '175', M['flag_0.9']['n']),
 ('V-B Fig. 4', 'plans with AUC >= 0.9', '4', M['flag_0.9']['n_flag']),
 ('V-B Fig. 4', 'largest ratio outside the zone', '3.9', M['flag_0.9']['max_ratio_rest']),
 ('V-B Fig. 4', 'plans with a warning, all above the 20% margin', '4', sum(r['auc'] >= .9 and r['blind'] / r['reported'] > 1.2 for r in M['all_plans'])),
 ('V-B Fig. 4', 'missed: no warning, above the margin', '101', sum(r['auc'] < .9 and r['blind'] / r['reported'] > 1.2 for r in M['all_plans'])),
 ('V-B Fig. 4', 'safe: no warning, at or below the margin', '70', sum(r['auc'] < .9 and r['blind'] / r['reported'] <= 1.2 for r in M['all_plans'])),
 ('V-B', 'missed share of the plans without a warning (%)', '59', 100 * sum(r['auc'] < .9 and r['blind'] / r['reported'] > 1.2 for r in M['all_plans']) / sum(r['auc'] < .9 for r in M['all_plans'])),
 ('V-B Fig. 4', 'Spearman AUC vs ratio', '0.21', M['spearman'][0]),
 ('V-B', 'RI flags, plan 1 (%)', '21', 100 * E['ri_gsi']['1']['flag_RI']),
 ('V-B', 'GSI flags, plan 1 (%)', '23', 100 * E['ri_gsi']['1']['flag_GSI']),
 ('V-B', 'blind wafers above E_rep, plan 1 (%)', '79', 100 * E['ri_gsi']['1']['share_blind_above_Erep']),
 ('V-B', 'position as input lowers error (%)', '10', -pc(R1['conditional']['mae_x_pos'], R1['conditional']['mae_x'])),
 ('V-B', 'lots where position helped', '7', R1['conditional']['lots_better']),
 ('V-C', 'plan 1, 10 blind error (um)', '0.280', E['equal_cost']['1,10']['fixed']),
 ('V-C', 'slot 1 + audit (um)', '0.207', E['equal_cost']['1,10']['keep 1']['blind']),
 ('V-C', 'lower in share of draws (%)', '94', 100 * E['equal_cost']['1,10']['keep 1']['lower_share']),
 ('V-C', 'slots 1, 5 + audit (um)', '0.188', E['equal_cost']['1,5,10']['keep 1,5']['blind']),
 ('V-C', 'lower in share of draws (%)', '85', 100 * E['equal_cost']['1,5,10']['keep 1,5']['lower_share']),
 ('V-C', 'audit added to plan 1 (um)', '0.21', C['1']['blind_after']['bal']),
 ('V-C', 'balanced audit vs E_lot, worst plan (%)', '1.6', max(abs(est(p, 'bal', 'bias_lot')) for p in plans)),
 ('V-C', 'balanced audit mean, plan 1 (um)', '0.591', est('1', 'bal', 'mean')),
 ('V-C', 'E_lot, plan 1 (um)', '0.590', C['1']['E_lot']),
 ('V-C', 'weighted audit vs E_blind, worst plan (%)', '1.6', max(abs(est(p, 'bal_w', 'bias_blind')) for p in plans)),
 ('V-C', 'SD balanced, plan 1 (um)', '0.065', est('1', 'bal', 'sd')),
 ('V-C', 'SD random, plan 1 (um)', '0.092', est('1', 'rand', 'sd')),
 ('V-C', 'plan 1, 5, 10 blind error (um)', '0.214', E['equal_cost']['1,5,10']['fixed']),
 ('V-C', 'balanced audit vs PPI, largest difference in abs. error (nm)', '2', max(abs(1000 * (est(p, 'bal_w', 'abs_err_blind') - est(p, 'ppi_w', 'abs_err_blind'))) for p in plans)),
 ('V-C', 'four weighted random-sampling methods, largest bias (%)', '3', max(abs(est(p, k, 'bias_blind')) for p in plans for k in ('at_w', 'ppi_w', 'rand_w', 'bal_w'))),
 ('V-C', 'weighted audit vs E_blind, worst (%)', '2', max(abs(est(p, 'bal_w', 'bias_blind')) for p in plans)),
 ('V-C', 'added slot, plan 1: smallest blind error (um)', '0.24', min(add('1'))),
 ('V-C', 'added slot, plan 1: largest blind error (um)', '0.75', max(add('1'))),
 ('V-C', 'added slot 2 or 3, plans 1,10 and 1,5,10: low (um)', '0.14', min(C[p]['added_slot'][s]['blind'] for p in plans[1:] for s in ('2', '3'))),
 ('V-C', 'added slot 2 or 3, plans 1,10 and 1,5,10: high (um)', '0.16', max(C[p]['added_slot'][s]['blind'] for p in plans[1:] for s in ('2', '3'))),
 ('V-C', 'audit, plan 1, 10 (um)', '0.18', C['1,10']['blind_after']['bal']),
 ('V-C', 'audit, plan 1, 5, 10 (um)', '0.16', C['1,5,10']['blind_after']['bal']),
]
names = {'reported': 'Reported error', 'distance': 'Distance stand-in', 'iw': 'Importance weighting', 'uncertainty': 'Uncertainty picks', 'at': 'Active testing',
         'ppi': 'Prediction-powered inference', 'rand': 'Random audit', 'bal': 'Balanced audit', 'bal_w': 'Balanced audit, weighted'}
names.update(at_w='Active testing', ppi_w='Prediction-powered inference', rand_w='Random audit', bal='Balanced audit, unweighted', bal_w='Balanced audit')
tab = {'reported': ('-59', '-7', '-12', '368', '21', '26'),
       'distance': ('-71', '-7', '-16', '447', '20', '34'),
       'iw': ('-56', '-7', '-18', '353', '19', '39'),
       'uncertainty': ('25', '49', '49', '159', '136', '105'),
       'at_w': ('-1', '0', '1', '83', '41', '38'),
       'ppi_w': ('0', '-1', '0', '59', '40', '33'),
       'rand_w': ('0', '0', '-3', '80', '52', '40'),
       'bal': ('-6', '4', '0', '59', '37', '33'),
       'bal_w': ('0', '-1', '-2', '59', '39', '35')}
for k, t in tab.items():
    for i, p in enumerate(plans):
        rows.append(('Table III', f'{names[k]}: bias, plan {p} (%)', t[i], est(p, k, 'bias_blind')))
        rows.append(('Table III', f'{names[k]}: mean abs. error, plan {p} (nm)', t[3 + i], 1000 * est(p, k, 'abs_err_blind')))
for k, key, t in (('uncertainty', 'uncertainty', ('0.26', '0.23', '0.23')), ('rand', 'rand', ('0.21', '0.18', '0.17')), ('bal', 'bal', ('0.21', '0.18', '0.16'))):
    for p, s in zip(plans, t):
        rows.append(('Table III', f'{names[k]}: blind error with wafer added, plan {p} (um)', s, C[p]['blind_after'][key]))
for p, lo, hi in zip(plans, ('0.24', '0.14', '0.14'), ('0.75', '0.28', '0.26')):
    rows += [('Table III', f'added fixed slot, plan {p}: low (um)', lo, min(add(p))), ('Table III', f'added fixed slot, plan {p}: high (um)', hi, max(add(p)))]
fwp = ('1,10', '1,5,10', '1,4,10', '1,4,7,10')
for o, lo, hi in (('B', '1', '5'), ('C', '-15', '66'), ('D', '0', '6')):
    v = [F[p][o]['change_pct'] for p in fwp]
    rows += [('Table IV', f'option {o}, public range low (%)', lo, min(v)), ('Table IV', f'option {o}, public range high (%)', hi, max(v))]
rows += [
 ('V-D', 'ten-lot runs: plan 1 failed (%)', '100', 100 * RC['1']['fail']),
 ('V-D', 'ten-lot runs: plan 1 median lots', '44', RC['1']['med_fail']),
 ('V-D', 'ten-lot runs: plan 3, 6, 8 supported (%)', '100', 100 * RC['3,6,8']['support']),
 ('V-D', 'ten-lot runs: plan 3, 6, 8 failed (%)', '0', 100 * RC['3,6,8']['fail']),
 ('V-D', 'gap of plan 1, 10 (%)', '7', 100 * RC['1,10']['gap']),
 ('V-D', 'gap of plan 1, 5, 10 (%)', '11', 100 * RC['1,5,10']['gap']),
 ('V-D', 'plan 1, 10 supported (%)', '64', 100 * RC['1,10']['support']),
 ('V-D', 'plan 1, 5, 10 supported (%)', '24', 100 * RC['1,5,10']['support']),
 ('V-D', 'plan 1, 10 failed (%)', '0', 100 * RC['1,10']['fail']),
 ('V-D', 'plan 1, 5, 10 failed (%)', '0', 100 * RC['1,5,10']['fail']),
 ('Table VI', 'equal-cost blind error change, plan 1, 5, 10 keeping 1, 5 (%)', '-12', E['equal_cost']['1,5,10']['keep 1,5']['change']),
 ('Table VI', 'equal-cost blind error change, plan 1, 10 keeping 1 (%)', '-26', E['equal_cost']['1,10']['keep 1']['change']),
 ('III', 'simulation, 66 lots: balanced schedule, model retrained, bias (%)', '22', TY['lots 66 balanced retrain']['bias_pct']),
 ('III', 'simulation, 66 lots: random slot, model retrained, bias (%)', '0.2', TY['lots 66 random retrain']['bias_pct']),
 ('III', 'simulation, 66 lots: balanced schedule, frozen model, bias (%)', '0.0', TY['lots 66 balanced frozen']['bias_pct']),
 ('III', 'balanced schedule, ageing or updated model, at the margin: most wrong decisions (%)', '1', 100 * max(v[k] for v in SU.values() for k in v)),
 ('V-B', 'three-position plans hiding more than 20% (%)', '51', 100 * AP['share_hiding20']),
 ('V-B', 'plans with an early, middle and late position: median hidden (%)', '15', 100 * (AP['classes'][0]['ratio'] - 1)),
 ('V-B', 'plans with an early, middle and late position: most hidden (%)', '75', 100 * (AP['classes'][0]['ratio_max'] - 1)),
 ('V-D', 'Infineon: wafers', '1319', IL['n']),
 ('V-D', 'Infineon: lots', '54', IL['lots']),
 ('V-D', 'Infineon: highest R2 of any model', '0.04', max(v['R2'] for v in IS.values())),
 ('V-D', 'Infineon: largest mean audit bias, rounded up (%)', '0.7', math.ceil(10 * max(abs(v['audit_bias_pct']) for d in (IL, IR) for v in d.values() if isinstance(v, dict))) / 10),
 ('V-D', 'Infineon: audit SD, low (%)', '6', min(v['audit_sd_pct'] for d in (IL, IR) for v in d.values() if isinstance(v, dict))),
 ('V-D', 'Infineon: audit SD, high (%)', '12', max(v['audit_sd_pct'] for d in (IL, IR) for v in d.values() if isinstance(v, dict))),
]

def ok(printed, v):
    d = len(printed.split('.')[1]) if '.' in printed else 0
    return math.isclose(round(v + 1e-12 * (1 if v >= 0 else -1), d), float(printed), abs_tol=1e-9) or abs(v - float(printed)) <= 0.5 * 10 ** -d + 1e-9
out = ['# Trace of public-data numbers', '', 'Generated by `code/check_trace.py` from `results/`. Production numbers (Q1-Q4, F1, F2, T1-T8, S1) come from confidential data and are not listed.', '',
       '| Paper | Quantity | Printed | From results | Check |', '|---|---|---|---|---|']
bad = 0
for sec, txt, s, v in rows:
    g = ok(s, v); bad += not g
    out.append(f'| {sec} | {txt} | {s} | {v:.4f} | {"ok" if g else "MISMATCH"} |')
open(os.path.join(here, '..', 'TRACE.md'), 'w', encoding='utf8').write('\n'.join(out) + '\n')
print(len(rows), 'numbers checked,', bad, 'mismatches')
for sec, txt, s, v in rows:
    if not ok(s, v): print('MISMATCH', sec, txt, s, round(v, 4))
