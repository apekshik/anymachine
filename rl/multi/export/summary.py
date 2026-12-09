"""Print the check numbers of every exported robot in one table.   python export/summary.py"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for r in ('twincab', 'redstar', 'gunwalker', 'snowwalker', 'pipebot'):
    p = os.path.join(ROOT, 'model', r)
    if not os.path.exists(os.path.join(p, r + '_checks.json')):
        continue
    c = json.load(open(os.path.join(p, r + '_checks.json'))); i = json.load(open(os.path.join(p, r + '_model_info.json')))
    print('== %s  commit %s' % (r, c['commit']))
    print('  mass %.0f kg (ref %.0f, %+.2f %%), com %s (ref %s), error mm %s' % (i['total_kg'], i['ref_total_kg'], i['mass_error_pct'], [round(v, 3) for v in i['com_rest']], i['ref_com'], [round(v) for v in c['mass']['com_error_mm']]))
    print('  hinges %d, actuators %d (powered %d); hull %.0f kg, one leg %.0f kg; hip height %.2f m, com height %.2f m, track %.2f m, sole %.2f x %.2f m' % (
        i['njoint_hinge'], i['nu'], c['joints']['powered'], i['bodies']['hull'], (i['total_kg'] - i['bodies']['hull']) / len(i['soles']), i['hip_z'], i['com_rest'][2] + i['ground_offset_z'], i['track_width'], *i['sole_size']))
    fk = c['fk_vs_rig']
    print('  fk vs rig, 3 poses: bodies max %.4f mm, feet max %.4f mm' % (max(p_['body_err_mm'] for p_ in fk), max(max(p_['foot_err_mm'].values()) for p_ in fk)))
    sd = [p_['solve_direct'] for p_ in fk if p_.get('solve_direct')]
    if sd:
        print('  rig solve() with foot solver off (hull moved and turned): ' + ('; '.join(s.get('error') or 'bodies %.4f mm, feet %.4f mm' % (s['body_err_mm'], max(s['foot_err_mm'].values())) for s in sd)))
    for f in c['fk_vs_blend_action']:
        up = max(v for k, v in f['body_err_mm'].items() if k not in ('foot', 'foot_roll') or not f['rig_slide_mm'])
        print('  .blend %s f%d: bodies above any slide %.3f mm, feet %s mm, rig strut slide %s mm, off-axis %.4f deg, coupling %.4f deg' % (
            f['action'], f['frame'], up, {k: round(v, 2) for k, v in f['foot_err_mm'].items()}, {k: round(v, 1) for k, v in f['rig_slide_mm'].items()}, f['off_axis_deg'], f['coupling_err_deg']))
    s = c['stand']; sr = c['support_rest']
    print('  rest: com inside the soles\' outline by %.3f m fore-aft, %.3f m sideways' % (sr['margin_x_m'], sr['margin_y_m']))
    print('  stand 20 s: fell %s, sag %.1f mm, tilt %.2f deg, drift %.1f mm, torque share %.2f (%s), joint error %.2f deg' % (s['fell_at_s'], s['sag_mm'], s['tilt_deg'], s['drift_xy_mm'], s['torque_fraction_peak'], s['worst_joint'], s['joint_err_deg_max']))
    for S, o in c.get('one_foot', {}).items():
        print('  one foot %s (sole half %.2f x %.2f): %s' % (S, *o['hull_tilt_max_5']['sole_half_size'], ', '.join('%s: %+.3f m' % (k.replace('hull_tilt_max_', 'tilt<=') + ' deg', v['margin_m']) for k, v in o.items())))
    print('  torque limits kN m:', {k: round(v / 1000, 1) for k, v in i['torque_limit'].items()}, '| standing kN m:', {k: round(v / 1000, 1) for k, v in i['static_worst'].items()})
    print('  inertia repaired:', i['inertia_repaired'], '| unknown materials:', i['unknown_materials'])
