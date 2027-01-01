#!/usr/bin/env python3
"""
Tests for automatch. Plain script, like tests_rival_*.py:

    python tests_automatch.py                     # fast checks (no matching)
    python tests_automatch.py --e2e               # + synthetic end-to-end runs
    python tests_automatch.py --rival /path/DPQED_rival.py   # + parity with RIVAL

The end-to-end runs build a G1A-like 3-band raster whose georeferencing is off
by a known (dE, dN) of kilometres, plus C1 (degree tiles, lon/lat) and L8_ref
(UTM + Meta/index.shp) references, run automatch_job with kornia SIFT, and
require the RIVAL CSV to report that offset to within half a pixel.
"""

import argparse
import ast
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FAILS = []


def check(name, got, want=True):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ('' if ok else f'  (got {got!r}, want {want!r})'))
    if not ok:
        FAILS.append(name)


# ── reference discovery ──────────────────────────────────────────────────────
def test_refs(tmp):
    import automatch_refs as R
    check('degree tile N16E78', R.parse_degree_tile('N16E78.tif')['ring'][0], (78.0, 17.0))
    check('degree tile unpadded N8E76', R.parse_degree_tile('N8E76_ortho.tif')['ring'][3], (76.0, 8.0))
    check('NISAR name is not a tile', R.parse_degree_tile('NISAR_L2_PR_GSLC.tif'), None)
    check('mode index-shp', R.detect_reference_mode(['a.tif', 'index.shp']), R.REF_MODE_INDEX)
    check('mode sidecar', R.detect_reference_mode(['a.tif', 'a_meta.txt']), R.REF_MODE_SIDECAR)
    check('mode degree-tile', R.detect_reference_mode(['N16E78.tif']), R.REF_MODE_TILE)
    check('meta stem .h5.iso.xml', R.meta_base_stem('X.h5.iso.xml'), 'X')
    check('meta stem _META.txt', R.meta_base_stem('scene_META.txt'), 'scene')
    check('label L8_ref', R.reference_label('/d/L8_ref'), 'L8ref')

    # sidecar folder: gdalinfo-style _meta.txt beside the tif
    d = os.path.join(tmp, 'side')
    os.makedirs(d)
    open(os.path.join(d, 'S1A_X.tif'), 'wb').close()
    with open(os.path.join(d, 'S1A_X_meta.txt'), 'w') as f:
        f.write('Upper Left  ( 78.0, 17.0)\nLower Left  ( 78.0, 16.0)\n'
                'Upper Right ( 79.0, 17.0)\nLower Right ( 79.0, 16.0)\n')
    cat = R.scan_reference_folder(d)
    check('sidecar footprint paired', list(os.path.basename(p) for p in cat['footprints']), ['S1A_X.tif'])

    # index shapefile via the built-in reader (projected .prj, reprojected)
    from synthetic_data import _write_index_shp
    d = os.path.join(tmp, 'idx')
    os.makedirs(os.path.join(d, 'Meta'))
    open(os.path.join(d, 'LC08_A.tif'), 'wb').close()
    _write_index_shp(os.path.join(d, 'Meta', 'index.shp'),
                     [('LC08_A.tif', [(78.0, 17.0), (79.0, 17.0), (79.0, 16.0), (78.0, 16.0)]),
                      ('NOT_HERE.tif', [(70.0, 10.0), (71.0, 10.0), (71.0, 9.0), (70.0, 9.0)])])
    names, feats, reader = R.read_index_features(os.path.join(d, 'Meta', 'index.shp'))
    check('index reader is built-in', reader, 'builtin')
    check('index attributes', names, ['FILENAME'])
    check('index ring', [tuple(round(v, 6) for v in p) for p in feats[0][1][:2]], [(78.0, 17.0), (79.0, 17.0)])
    cat = R.scan_reference_folder(d)
    check('index footprint matched (unmatched entry ignored)', len(cat['footprints']), 1)


# ── RIVAL parity ─────────────────────────────────────────────────────────────
PORTED = ['band_from_name', 'band_from_frequency', 'close_ring', 'is_data_value', 'parse_pos_list',
          'parse_meta_json', 'parse_meta_text', '_iso_text', 'parse_meta_iso_xml', 'meta_base_stem',
          'match_raster', 'parse_degree_tile', 'rank_name_fields', 'build_name_lookup',
          'resolve_index_name', 'pick_index_shapefile', 'detect_reference_mode', 'is_meta_file',
          'accuracy_stats', 'csv_record', 'ground_offset', 'ce90_empirical', 'error_summary', 'stats_rows']


def _functions(path):
    src = open(path, encoding='utf-8').read()
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef):
            out.setdefault(node.name, ast.dump(node))
    return out, src


def test_rival_parity(rival_path):
    if not rival_path or not os.path.exists(rival_path):
        print('SKIP  RIVAL parity (pass --rival /path/DPQED_rival.py)')
        return
    theirs, src = _functions(rival_path)
    ours, _ = _functions(os.path.join(HERE, 'automatch_refs.py'))
    for fn in PORTED:
        check(f'ported {fn} identical to DPQED_rival.py', ours.get(fn) == theirs.get(fn))
    import automatch_rival as AR
    if 'def save_csv(self' in src:
        i = src.index('def save_csv(self')
        header = ast.literal_eval(src[src.index('w.writerow([', i) + len('w.writerow('):
                                      src.index('])', src.index('w.writerow([', i)) + 1])
        check('RIVAL CSV header identical', AR.RIVAL_HEADER, header)
    else:
        print('SKIP  RIVAL CSV header (this DPQED_rival.py has no save_csv)')
    if 'TITLE_KEYS = {' in src:                  # the look-vector plot's title: the same fields, the same name pattern
        import automatch_report as RP
        i = src.index('TITLE_KEYS = {')
        keys = ast.literal_eval(src[src.index('{', i):src.index('}', i) + 1])
        check('report title fields identical to DPQED_rival.py (TITLE_KEYS)', RP.TITLE_KEYS, keys)
        i = src.index('PRODUCT_NAME_RE = re.compile(')
        j = src.index('r"', i)
        pat = ast.literal_eval(src[j:src.index('")', j) + 1])
        check('report product-name pattern identical to DPQED_rival.py', RP.PRODUCT_NAME_RE.pattern, pat)


# ── engine pure helpers ──────────────────────────────────────────────────────
def test_engine_helpers():
    import automatch_engine as E
    P = E.MatchStatistics._parse_filename
    r = P('sift_band1_toC1_pair001_scan0_pix2048_smnn_0.95_aff_magsac_20.0_0.99_.csv')
    check('parse sift', (r['detector'], r['nisar_pol'], r['s1_ref_tag'], r['pix'], r['match_parameter'],
                         r['ransac_threshold']), ('sift', 'band1', 'C1', 2048, 0.95, 20.0))
    r = P('disk_depth_band2_toL8ref_pair003_scan5_pix6_lgm_aff_4_2_0.99_.csv')
    check('parse disk_depth lgm', (r['disk_mode'], r['match_method'], r['match_parameter']), ('depth', 'lgm', None))
    r = P('dedode_L-C4_G-C4_HH_toS1VV_pair001_scan1_pix2_smnn_0.9_aff_4_1_0.91_.csv')
    check('parse dedode weights', (r['det_wt'], r['desc_wt'], r['s1_ref_tag']), ('L-C4', 'G-C4', 'S1VV'))
    r = P('loftr_HH_toC1_pair004_scan7_pix8_loftr_internal_aff_4_2_0.95_.csv')
    check('parse loftr', r['match_method'], 'loftr_internal')
    r = P('imw-sp-lg_band1_toC1_pair002_scan1_pix2_internal_aff_ransac_2_0.99_.csv')
    check('parse imcui', (r['detector'], r['desc_wt'], r['ransac_method']), ('imw-sp-lg', 'sp-lg', 'ransac'))
    check('raw csv not parsed', P('sift_band1_toC1_pair001_scan0_pix0_smnn_0.95_raw.csv'), None)
    check('ransac token 4 = MAGSAC', E.ransac_flag(4), E.ransac_flag('magsac'))
    try:
        E.PipelineConfig(ransac_methods=['bogus'])
        check('bad RANSAC method rejected', False)
    except ValueError:
        check('bad RANSAC method rejected', True)
    check('kornia refuses imcui disk', E.register_detector('imw-disk-lg', lambda c: None, ['disk'], 'imcui'), False)
    check('imcui superpoint allowed', E.register_detector('imw-test-sp', lambda c: None, ['superpoint'], 'imcui'), True)
    E.EXTERNAL_DETECTORS.pop('imw-test-sp', None)
    check('utm zone 78.5E 16N', E.utm_epsg_for(78.5, 16.4), 32644)


# ── end to end ───────────────────────────────────────────────────────────────
def _run_job(job, tmp, want_output=False, env=None):
    path = os.path.join(tmp, 'job.json')
    with open(path, 'w') as f:
        json.dump(job, f)
    out = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_job.py'), 'run', path],
                         capture_output=True, text=True, env=env)
    if out.returncode != 0:
        print(out.stdout[-3000:], out.stderr[-3000:])
    return (out.returncode, out.stdout) if want_output else out.returncode


def test_e2e_cloud(tmp):
    """A job with cloud masking: the mask is made (a stand-in model here,
    clouding the west third), the matched band is the masked copy, and no
    matched point lies under the cloud."""
    import contextlib
    import io
    import numpy as np
    import rasterio
    import automatch_cloud as C
    import automatch_job as J
    import synthetic_data as S
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    inp = os.path.join(data, 'G1A_SYNTH_L1.tif')
    with rasterio.open(inp) as s:
        west = s.transform.c + s.width * s.transform.a / 3.0

    def fake(arr, nodata, model_dir, device):
        cls = np.zeros(arr.shape[1:], np.uint8)
        cls[:, :arr.shape[2] // 3] = 1
        return cls
    real = C.predict
    C.predict = fake
    real_check = C.check
    C.check = lambda job: []
    out = os.path.join(tmp, 'out_cloud')
    try:
        job = J.normalize({'input_path': inp, 'reference_dir': os.path.join(data, 'C1'), 'output_dir': out,
                           'channels': ['band1'], 'detectors': ['sift'], 'window_sizes': [1024],
                           'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False,
                           'cloud_mask': 'on', 'cloud_method': 'omnicloudmask',
                           'cloud_bands': ['band1', 'band2', 'band3'],
                           'cloud_dilate_px': 0, 'cross_top_n': 0, 'cloud_refine': False})
        os.makedirs(out, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            J.run_job(job)
    finally:
        C.predict, C.check = real, real_check
    info = json.load(open(os.path.join(out, 'CLOUD_INFO.json')))
    check('cloud e2e: the job made the mask and reports its cloud %', round(info['cloud_pct']), 33)
    logp = os.path.join(out, 'automatch.log')       # the job mirrors its output there, past redirect_stdout
    check('cloud e2e: the log names the masking',
          '[Cloud]' in buf.getvalue() or (os.path.exists(logp) and '[Cloud]' in open(logp, encoding='utf-8').read()),
          True)
    best = [p for p in os.listdir(out) if p.startswith('RIVAL_BEST_') and not p.endswith('_detail.csv')]
    import automatch_rival as R
    pts = R.read_rival_csv(os.path.join(out, best[0])) if best else None
    check('cloud e2e: points found, none under the cloud (west third)',
          (pts is not None and len(pts) > 0, bool(pts is not None and (pts['ix'] < west).any())),
          (True, False))


def test_e2e_rerun(tmp):
    """Rerun in the same output folder: identical settings reuse the results;
    changed settings run again on the cached preprocessing, and the previous
    run's files do not leak into the new consensus."""
    import glob
    import synthetic_data as S
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    out = os.path.join(tmp, 'out_rerun')
    job = {'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'), 'reference_dir': os.path.join(data, 'C1'),
           'output_dir': out, 'channels': ['band1'], 'detectors': ['sift'], 'window_sizes': [1024],
           'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False}
    rc, log1 = _run_job(job, tmp, True)
    check('rerun: first run', rc, 0)
    rc, log2 = _run_job(job, tmp, True)
    check('rerun: same settings -> results reused (per detector)',
          (rc, 'reusing its finished result' in log2, 'Running sift' in log2), (0, True, False))
    rc, log3 = _run_job({**job, 'smnn_thresholds': [0.9]}, tmp, True)
    check('rerun: changed settings -> run again', (rc, 'Running sift' in log3), (0, True))
    # a run stopped inside a detector: its finished pairs are read back, not matched again
    for f in glob.glob(os.path.join(out, 'win1024_nfauto', '_units', '*.json')):
        os.remove(f)                              # the detector never finished
    rc, log5 = _run_job({**job, 'smnn_thresholds': [0.9], 'resume': True}, tmp, True)
    check('resume inside a detector: its finished pairs reused, not matched again',
          (rc, 'matches of the earlier run reused' in log5, 'Running sift' in log5), (0, True, True))
    # another output folder on the same cache (e.g. another preset): the detector's result is taken over
    rc, log4 = _run_job({**job, 'smnn_thresholds': [0.9], 'output_dir': os.path.join(tmp, 'out_rerun_b'),
                         'temp_dir': os.path.join(out, '_cache')}, tmp, True)
    check('rerun: another output folder on the same cache reuses the detector (copied in) and the pairs',
          (rc, 'reused from' in log4, 'Running sift' in log4, '[Cache] All 1 pairs loaded' in log4,
           bool(glob.glob(os.path.join(tmp, 'out_rerun_b', 'win1024_nfauto', 'band1_toC1', 'filtered_same-res_sift',
                                       '*.csv'))), os.path.exists(os.path.join(tmp, 'out_rerun_b', 'RUN_MANIFEST.csv'))),
          (0, True, False, True, True, True))
    check('rerun: preprocessing reused from the cache', '[Cache] All 1 pairs loaded' in log3)
    files = [os.path.basename(f) for f in glob.glob(
        os.path.join(out, 'win1024_nfauto', 'band1_toC1', 'filtered_same-res_sift', '*.csv'))]
    check('rerun: new run\'s files written', any('_smnn_0.9_' in f for f in files))
    check('rerun: no file left from the previous run', not any('_smnn_0.95_' in f for f in files))


def _pass_of(path):
    """The matching pass in a filtered CSV's name (..._pix<col>_<pass>_aff_...);
    windows can start at any column since they go down to 128 px."""
    m = re.search(r'_pix\d+_(.+?)_aff', os.path.basename(path))
    return m.group(1) if m else ''


def test_e2e_variants(tmp):
    """SIFT rootsift on/off + DISK LightGlue filter sweep: every variant and
    matcher pass is run and named, and RIVAL_BEST picks one of them."""
    import csv as _csv
    import glob
    import synthetic_data as S
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    out = os.path.join(tmp, 'out_variants')
    rc = _run_job({'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'),
                   'reference_dir': os.path.join(data, 'C1'), 'output_dir': out,
                   'channels': ['band1'], 'detectors': ['sift', 'disk', 'dedode'],
                   'matchers': {'disk': ['lgm'], 'dedode': ['ada', 'lgm']},
                   'detector_params': {'sift': {'rootsift': [True, False]},
                                       'disk': {'lgm.filter_threshold': [0.1, 0.2]},
                                       'dedode': {'detector_weights': ['L-C4-v2'],
                                                  'descriptor_weights': ['B-upright']}},
                   'window_sizes': [1024], 'max_expected_error_m': 10000,
                   'smnn_thresholds': [0.95], 'use_amp': False}, tmp)
    check('variants: job exit code', rc, 0)
    man = os.path.join(out, 'RUN_MANIFEST.csv')
    rows = list(_csv.DictReader(open(man, encoding='utf-8'))) if os.path.exists(man) else []
    check('variants: one manifest row per variant', sorted(r['detector'] for r in rows),
          ['dedode_L-C4-v2_B-upright', 'disk_depth', 'sift', 'sift-rs0'])
    ded = {_pass_of(p)
           for p in glob.glob(os.path.join(out, '*', 'band1_toC1', 'filtered_*dedode*', '*.csv'))}
    check('variants: DeDoDe matched with AdaLAM and LightGlue', ded >= {'ada', 'lgm'})
    sift = {_pass_of(p)
            for p in glob.glob(os.path.join(out, '*', 'band1_toC1', 'filtered_*_sift', '*.csv'))}
    check('variants: SIFT matched with SMNN and AdaLAM', {'ada', 'smnn_0.95'} <= sift)
    check('variants: all ran', {r['status'] for r in rows}, {'ok'})
    lgm = {_pass_of(p)
           for p in glob.glob(os.path.join(out, '*', 'band1_toC1', 'filtered_*disk_depth', '*.csv'))}
    check('variants: both LightGlue passes filtered', lgm >= {'lgm', 'lgm_lf0p2'})
    best = os.path.join(out, 'RIVAL_BEST_G1A_SYNTH_L1_band1.csv')
    check('variants: RIVAL_BEST chosen among them', os.path.exists(best))
    for r in rows:
        if r.get('mean_dx_m'):                    # Ref - In, as RIVAL: the input is 4013 m east, 2487 m south
            ok = abs(float(r['mean_dx_m']) + 4013.0) < 10 and abs(float(r['mean_dy_m']) - 2487.0) < 10
            print(f"      {r['detector']:<10} dE {float(r['mean_dx_m']):.1f}  dN {float(r['mean_dy_m']):.1f}  "
                  f"CE90 {float(r['ce90_m']):.1f}")
            check(f"variants: {r['detector']} recovers the offset", ok)


def test_e2e_distortion(tmp):
    """Error that varies across the scene by kilometres (6 % east-west scale,
    curvature): every exported point must carry the error of ITS location,
    chips must survive across the whole scene, and the constant rule shows
    why it is not used."""
    import csv as _csv
    import glob
    import numpy as np
    import pandas as pd
    import synthetic_data as S
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'C1')):
        S.make_all(data, 4013.0, -2487.0)
    world, wtf = S._world()
    inp, (Ec, Nc) = S.make_input_distorted(data, world, wtf)
    base = {'input_path': inp, 'reference_dir': os.path.join(data, 'C1'), 'channels': ['band1'],
            'detectors': ['sift'], 'window_sizes': [512], 'max_expected_error_m': 10000,
            'smnn_thresholds': [0.95], 'use_amp': False}
    runs = {}
    for model in ('surface', 'constant'):
        out = os.path.join(tmp, f'out_dist_{model}')
        rc = _run_job({**base, 'output_dir': out, 'consensus_model': model}, tmp)
        check(f'distortion ({model}): job exit code', rc, 0)
        man = os.path.join(out, 'RUN_MANIFEST.csv')
        runs[model] = (out, list(_csv.DictReader(open(man, encoding='utf-8')))[0] if os.path.exists(man) else {})
    out, row = runs['surface']
    field_csv = glob.glob(os.path.join(out, '*', 'band1_toC1', 'raw_matches_*', 'COARSE_FIELD_pair001.csv'))
    if field_csv:
        f = pd.read_csv(field_csv[0])
        print(f"      coarse field: {len(f)} cells, dE {f.dE_m.min():.0f}..{f.dE_m.max():.0f} m")
        check('distortion: coarse field follows the varying error', f.dE_m.max() - f.dE_m.min() > 2500)
    else:
        check('distortion: coarse field written', False)
    det = row.get('detail_csv') or ''
    if os.path.exists(det):
        d = pd.read_csv(det, encoding='utf-8-sig')
        tE, tN = S.distortion_field(d.In_X.values, d.In_Y.values, Ec, Nc)
        eE, eN = np.abs(-d.DX_Err.values - tE), np.abs(-d.DY_Err.values - tN)     # DX_Err: Ref - In
        print(f"      {len(d)} points from {d.source_file.nunique()} chips; |error - truth| median "
              f"{np.median(eE):.1f} / {np.median(eN):.1f} m, 95% {np.percentile(eE, 95):.1f} / "
              f"{np.percentile(eN, 95):.1f} m; true dE spans {tE.min():.0f}..{tE.max():.0f} m")
        check('distortion: each point carries its own location\'s error (median < 10 m)',
              np.median(eE) < 10 and np.median(eN) < 10)
        check('distortion: 95% of points within 30 m of the truth',
              np.percentile(eE, 95) < 30 and np.percentile(eN, 95) < 30)
        check('distortion: chips kept across the scene (>= 20 of 25)', d.source_file.nunique() >= 20)
        # The summary regresses the error on reference position, so compare it
        # with the same summary of the TRUE errors at the same points.
        import automatch_rival as AR
        truth = AR.distortion_summary(d.In_X, d.In_Y, d.In_X - tE, d.In_Y - tN)
        sc, sc_t = float(row.get('affine_scale_E_ppm') or 0), truth['affine_scale_E_ppm']
        rr, rr_t = float(row.get('affine_resid_rmse_m') or 0), truth['affine_resid_rmse_m']
        print(f"      affine scale E {sc:.0f} ppm (truth {sc_t:.0f}), rotation "
              f"{float(row.get('affine_rot_deg') or 0):.3f} deg (truth {truth['affine_rot_deg']:.3f}), "
              f"residual beyond affine {rr:.0f} m (truth {rr_t:.0f})")
        check('distortion: scale and residual match the truth',
              abs(sc - sc_t) < 1000 and abs(rr - rr_t) < 20)
    else:
        check('distortion: RIVAL detail written', False)
    n_const = int(float(runs['constant'][1].get('n_chips') or 0))
    n_surf = int(float(row.get('n_chips') or 0))
    print(f"      chips kept: surface {n_surf}, constant {n_const}")
    check('distortion: constant rule keeps far fewer chips', n_const < n_surf / 2)


def test_e2e_missing_weights(tmp):
    """A detector whose weights are missing is skipped at once with a clear
    message; the other detectors still run."""
    import csv as _csv
    import synthetic_data as S
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    out = os.path.join(tmp, 'out_missing')
    # imcui-free, offline-simulated: point loftr at weights this machine never had
    import automatch_engine as E
    import time as _t
    job = os.path.join(tmp, 'job_missing.py')
    with open(job, 'w') as f:
        f.write(textwrap.dedent(f"""
            import sys, json
            sys.path.insert(0, {HERE!r})
            import automatch_engine as E
            def offline(url, *a, **k):
                raise OSError('offline: ' + url)
            E._ORIG_LOAD_STATE_DICT = offline
            E._default_hub_dir = lambda: {os.path.join(tmp, 'no_weights_here')!r}
            import torch
            torch.hub.set_dir({os.path.join(tmp, 'no_weights_here')!r})
            import automatch_job as J
            sys.exit(J.main(['run', {os.path.join(tmp, 'job_missing.json')!r}]))
        """))
    with open(os.path.join(tmp, 'job_missing.json'), 'w') as f:
        json.dump({'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'),
                   'reference_dir': os.path.join(data, 'C1'), 'output_dir': out,
                   'channels': ['band1'], 'detectors': ['loftr', 'sift'], 'matchers': {'sift': ['smnn']},
                   'detector_params': {'loftr': {'pretrained': ['indoor_new']}},
                   'window_sizes': [1024], 'max_expected_error_m': 10000,
                   'smnn_thresholds': [0.95], 'use_amp': False}, f)
    t0 = _t.time()
    res = subprocess.run([sys.executable, job], capture_output=True, text=True)
    rows = list(_csv.DictReader(open(os.path.join(out, 'RUN_MANIFEST.csv'), encoding='utf-8'))) \
        if os.path.exists(os.path.join(out, 'RUN_MANIFEST.csv')) else []
    by = {r['detector']: r for r in rows}
    check('missing weights: job completes', res.returncode, 0)
    check('missing weights: detector reported as failed with the reason',
          by.get('loftr-windoornew', {}).get('status') == 'failed'
          and 'model not available' in by.get('loftr-windoornew', {}).get('error', ''))
    check('missing weights: other detectors still run', by.get('sift', {}).get('status'), 'ok')
    check('missing weights: skipped before any window was matched',
          'loftr-windoornew SKIPPED' in res.stdout and 'loftr-windoornew: Processing pair' not in res.stdout)
    print(f'      job took {_t.time() - t0:.0f} s')


def test_e2e_truth(tmp):
    """A run with truth_csv ranks every detector + matcher against the manual
    points: right truth -> metres, truth off by 400 m -> ~400 m."""
    import csv as _csv
    import numpy as np
    import pandas as pd
    import rasterio
    from pyproj import Transformer
    import synthetic_data as S
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    src = rasterio.open(os.path.join(data, 'G1A_SYNTH_L1.tif'))
    b = src.bounds
    to_ll = Transformer.from_crs(src.crs, 'EPSG:4326', always_xy=True)
    xs = np.array([0.25, 0.5, 0.75, 0.3, 0.7]) * (b.right - b.left) + b.left
    ys = np.array([0.3, 0.5, 0.7, 0.75, 0.25]) * (b.top - b.bottom) + b.bottom

    def truth_file(name, dE, dN):
        ilo, ila = to_ll.transform(xs, ys)
        rlo, rla = to_ll.transform(xs - dE, ys - dN)
        p = os.path.join(tmp, name)
        pd.DataFrame({'In_X': xs, 'In_Y': ys, 'Ref_X': xs - dE, 'Ref_Y': ys - dN, 'DX_Err': dE, 'DY_Err': dN,
                      'Row': range(1, 6), 'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo,
                      'Ref_Lat': rla}).to_csv(p, index=False, encoding='utf-8-sig')
        return p
    out = os.path.join(tmp, 'out_truth')
    job = {'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'), 'reference_dir': os.path.join(data, 'C1'),
           'output_dir': out, 'channels': ['band1'], 'detectors': ['sift'],
           'matchers': {'sift': ['smnn', 'mnn', 'ada']}, 'window_sizes': [1024],
           'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False,
           'truth_csv': truth_file('truth_ok.csv', 4013.0, -2487.0), 'truth_radius_m': 5000,
           'subcell_px': 512, 'subcell_keep': 10,
           # the accuracy measure is checked against MAGSAC's inliers: LMedS (the default since 2026-12-21)
           # keeps more wrong matches among them on this scene (78 % right at 1 px against MAGSAC's 90 %), with
           # the same final error (1.52 m both); test_e2e runs the default
           'ransac_methods': ['magsac']}
    code, stdout = _run_job(job, tmp, want_output=True)
    check('truth e2e: job completes', code, 0)
    ap = os.path.join(out, 'TRUTH_MATCH_ACCURACY.csv')
    acc = pd.read_csv(ap) if os.path.exists(ap) else pd.DataFrame(columns=['ransac', 'precision_inliers'])
    sub = acc[acc['ransac'].astype(str).str.contains('-sc512')]
    plain = acc[~acc['ransac'].astype(str).str.contains('-sc')]
    check('truth e2e: match accuracy of the plain and the 512 px sub-cell result, both nearly all right',
          (len(plain) > 0, len(sub) > 0, bool((plain['precision_inliers'] > 0.85).all()),
           bool((sub['precision_inliers'] > 0.9).all()), bool((acc['precision_all'] <= acc['precision_inliers']).all())),
          (True, True, True, True, True))
    by_path = os.path.join(out, 'TRUTH_BY_DETECTOR_MATCHER.csv')
    by = pd.read_csv(by_path) if os.path.exists(by_path) else pd.DataFrame()
    check('truth e2e: every detector + matcher ranked', sorted(by.get('matcher_family', pd.Series()).tolist()),
          ['ada', 'mnn', 'smnn'])
    if not by.empty:
        top = by.iloc[0]
        check('truth e2e: best agrees with the truth to a few metres (at least half the points: the ranking ranks '
              'those first, then by RMSE)',
              (int(top['truth_reached']) >= int(top['truth_total']) / 2.0, float(top['truth_rmse_m']) < 15.0),
              (True, True))
        print(f"      best: {top['detector']} + {top['best_matcher_setting']} RMSE {top['truth_rmse_m']:.1f} m")
    man = list(_csv.DictReader(open(os.path.join(out, 'RUN_MANIFEST.csv'), encoding='utf-8')))
    check('truth e2e: manifest carries the run\'s truth RMSE',
          bool(man) and man[0].get('truth_rmse_m') not in (None, '') and float(man[0]['truth_rmse_m']) < 15.0)
    check('truth e2e: ranking printed', '[Truth]' in stdout and 'Best detector + matcher' in stdout)
    tb = os.path.join(out, 'RIVAL_TRUTH_BEST_band1.csv')
    rb = os.path.join(out, 'RIVAL_BEST_G1A_SYNTH_L1_band1.csv')
    check('truth e2e: RIVAL_BEST is the configuration that agrees best with the truth; consensus pick kept aside',
          (os.path.exists(tb), os.path.exists(rb) and open(rb, 'rb').read() == open(tb, 'rb').read(),
           os.path.exists(os.path.join(out, 'RIVAL_CONSENSUS_BEST_G1A_SYNTH_L1_band1.csv'))), (True, True, True))
    # the same results against a truth that is 400 m off: re-scored without matching again
    res = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_job.py'), 'compare', out, '--truth',
                          truth_file('truth_off.csv', 4413.0, -2487.0)], capture_output=True, text=True)
    by2 = pd.read_csv(by_path)
    check('truth e2e: compare on existing results measures a 400 m disagreement',
          (res.returncode, round(float(by2.iloc[0]['truth_rmse_m']) / 50) * 50), (0, 400))
    # a finished run compared afterwards with a truth file: nothing matched again, the point sets scored
    res = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_job.py'), 'truthcheck', out, '--truth',
                          truth_file('truth_ok2.csv', 4013.0, -2487.0)], capture_output=True, text=True)
    tc = pd.read_csv(os.path.join(out, 'TRUTH_CHECK.csv')) if os.path.exists(os.path.join(out, 'TRUTH_CHECK.csv')) \
        else pd.DataFrame(columns=['set', 'truth_rmse_m'])
    bs = tc[tc['set'].astype(str).str.startswith('best single')]
    import automatch_truthcheck as TC
    par = os.path.join(tmp, 'tc_parent')
    for sub_ in ('auto_top3_agree2', 'auto_top5_agree3'):
        os.makedirs(os.path.join(par, sub_), exist_ok=True)
        open(os.path.join(par, sub_, 'job_used.json'), 'w').write('{}')
    check('truthcheck: a finished run scored against a truth file afterwards (no matching), every point set '
          'with its truth RMSE, the plot written; a folder of auto steps gives each step',
          (res.returncode, 'Processing pair' in res.stdout, len(bs) == 1 and float(bs['truth_rmse_m'].iloc[0]) < 15,
           len(tc) >= 2, os.path.exists(os.path.join(out, 'TRUTH_CHECK.png')),
           [os.path.basename(r) for r in TC.run_folders(par)]),
          (0, False, True, True, True, ['auto_top3_agree2', 'auto_top5_agree3']))
    # an updated truth file: re-evaluated and the final points picked again, nothing matched again
    upd = truth_file('truth_updated.csv', 4413.0, -2487.0)
    res = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_job.py'), 'truthcheck', out, '--truth', upd,
                          '--redo-final'], capture_output=True, text=True)
    ju = json.load(open(os.path.join(out, 'job_used.json')))
    rk2 = pd.read_csv(os.path.join(out, 'TRUTH_RANKING.csv'))
    check('truthcheck --redo-final: an updated truth file re-scores the run, the final points are picked again '
          '(nothing matched again), the job now names that truth file and the one before is kept',
          (res.returncode, 'Processing pair' in res.stdout, 'picked again' in res.stdout,
           os.path.basename(ju['truth_csv']), os.path.exists(os.path.join(out, 'job_used_before_truth.json')),
           round(float(rk2.sort_values('rank').iloc[0]['truth_rmse_m']) / 50) * 50),
          (0, False, True, 'truth_updated.csv', True, 400))
    # all jobs at once: each one's truth found in a truth folder by its input's file name; only changed ones redone
    tfold = os.path.join(tmp, 'truth_folder')
    os.makedirs(tfold, exist_ok=True)
    shutil.copyfile(upd, os.path.join(tfold, 'pts_G1A_SYNTH_L1_band1.csv'))
    import automatch_truthcheck as TC
    tf = TC.TruthFolder(tfold)
    by_folder = TC.TruthFolder(tfold)
    by_folder.by_key['269468481121'] = ['/t/269468481121.csv']
    cmd = [sys.executable, os.path.join(HERE, 'automatch_job.py'), 'truthcheck', out, '--truth-folder', tfold,
           '--redo-final']
    r1 = subprocess.run(cmd, capture_output=True, text=True)
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    import time as _time
    _time.sleep(1.1)
    os.utime(os.path.join(tfold, 'pts_G1A_SYNTH_L1_band1.csv'))
    r3 = subprocess.run(cmd, capture_output=True, text=True)
    check('truthcheck over folders: each job\'s truth found in the truth folder by its input\'s file name (or its '
          'folder, e.g. the request ID), the band first; unchanged truth left alone, an updated one redone',
          (os.path.basename(tf.find(job['input_path'], ['band1'])),
           by_folder.find('/x/input/dqe/g1a/269468481121/input/G1A_MV_x.tif', ['band4']),
           '1 run(s) compared' in r1.stdout, 'truth unchanged' in r2.stdout and '0 run(s) compared' in r2.stdout,
           '1 run(s) compared' in r3.stdout),
          ('pts_G1A_SYNTH_L1_band1.csv', '/t/269468481121.csv', True, True, True))
    with open(os.path.join(out, 'job_used.json'), 'w') as f:          # back to the job's own truth for what follows
        json.dump(dict(ju, truth_csv=job['truth_csv']), f, indent=2)
    # the GPU service's compare mode re-scores a finished run, nothing matched again
    st = os.path.join(tmp, 'cmp_settings.json')
    md = os.path.join(tmp, 'mode_compare.json')
    with open(st, 'w') as f:
        json.dump({'truth_csv': job['truth_csv']}, f)
    with open(md, 'w') as f:
        json.dump({'mode': 'compare', 'compare_dir': out}, f)
    o2 = os.path.join(tmp, 'o_compare')
    res = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_gpuaas.py'), 'id', o2, f'{st},{md}'],
                         capture_output=True, text=True)
    check('truth e2e: GPU-service compare mode re-scores a finished run into its output folder',
          (res.returncode, os.path.exists(os.path.join(o2, 'TRUTH_BY_DETECTOR_MATCHER.csv')),
           os.path.exists(os.path.join(o2, 'RIVAL_TRUTH_BEST_band1.csv')), 'Processing pair' in res.stdout),
          (0, True, True, False))
    check('truth e2e: compare mode also rewrites PERFORMANCE.csv and RIVAL_BEST in the new order',
          (os.path.exists(os.path.join(o2, 'PERFORMANCE.csv')),
           len(_glob_rival_best(o2)) == 1), (True, True))
    # a run whose consensus never ran (e.g. stopped by an unusable GCP file):
    # compare rebuilds it from the saved matches instead of matching again
    import glob as _glob
    for p in _glob.glob(os.path.join(out, '**', 'final_*', '*.csv'), recursive=True):
        os.remove(p)
    res = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_job.py'), 'compare', out, '--truth',
                          job['truth_csv']], capture_output=True, text=True)
    by3 = pd.read_csv(by_path)
    check('truth e2e: missing consensus rebuilt from the saved matches, same ranking',
          (res.returncode, 'rebuilding' in res.stdout, float(by3.iloc[0]['truth_rmse_m']) < 15.0),
          (0, True, True))
    bad = dict(job, output_dir=os.path.join(tmp, 'out_bad_gcp'), manual_gcp_csv=job['truth_csv'])
    code, stdout = _run_job(bad, tmp, want_output=True)
    check('truth e2e: RIVAL file as manual GCP stops the job in preflight, before matching',
          (code, 'manual_gcp_csv is a RIVAL CSV' in stdout, 'Processing pair' in stdout), (2, True, False))


def test_e2e_multigpu(tmp):
    """device 'cuda:0,1' (or 'all'): the GPUs share one queue of the detectors,
    one worker process per GPU into the same job folder (here without CUDA
    the workers fall back to CPU, which tests the mechanics), their
    manifests merged, the best picked over both, the workers' output relayed
    with a [GPU n] prefix."""
    import glob
    import pandas as pd
    import synthetic_data as S
    import automatch_rival as AR
    dE, dN = 4013.0, -2487.0
    data = S.make_all(os.path.join(tmp, 'synth_mg'), dE, dN)
    out = os.path.join(tmp, 'out_mg')
    rc, log = _run_job({'input_path': data['input'], 'reference_dir': data['C1'], 'output_dir': out,
                        'channels': ['band1'], 'detectors': ['sift', 'dog'], 'window_sizes': [1024],
                        'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False,
                        'device': 'cuda:0,1', 'cross_top_n': 0}, tmp, want_output=True,
                       env={**os.environ, 'AUTOMATCH_CPU_OK': '1'})       # no CUDA here: workers fall back to CPU
    man = pd.read_csv(os.path.join(out, 'RUN_MANIFEST.csv')) if os.path.exists(os.path.join(out, 'RUN_MANIFEST.csv')) \
        else pd.DataFrame()
    best = os.path.join(out, 'RIVAL_BEST_G1A_SYNTH_L1_band1.csv')
    pts = AR.read_rival_csv(best) if os.path.exists(best) else None
    check('multi-GPU: two workers on one queue, each detector run once, one merged manifest, the best over '
          'both, the workers\' lines relayed, the queue folder removed',
          (rc, sorted(glob.glob(os.path.join(out, 'RUN_MANIFEST_gpu*.csv'))) != [], len(man),
           sorted({str(d).split('/')[0].split('+')[0] for d in man['detector']}) if len(man) else [],
           '[GPU 1]' in log and '[GPU 0]' in log, 'on one queue for GPUs 0, 1' in log,
           'detectors run per GPU: GPU 0: ' in log,
           pts is not None and abs(float((pts.ix - pts.rx).mean()) - dE) < 10.0,
           sorted(os.listdir(os.path.join(out, 'win1024_nfauto', '_units'))), os.path.exists(os.path.join(out, '_queue'))),
          (0, True, 2, ['dog_hardnet', 'sift'], True, True, True, True,
           ['band1__dog_hardnet.json', 'band1__sift.json'], False))
    ok = sorted(str(d) for d in man.loc[man['status'] == 'ok', 'detector']) if len(man) else []
    rc, log = _run_job({'input_path': data['input'], 'reference_dir': data['C1'], 'output_dir': out,
                        'channels': ['band1'], 'detectors': ['sift', 'dog'], 'window_sizes': [1024],
                        'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False,
                        'device': 'cuda:0,1', 'cross_top_n': 0, 'resume': True}, tmp, want_output=True,
                       env={**os.environ, 'AUTOMATCH_CPU_OK': '1'})
    man = pd.read_csv(os.path.join(out, 'RUN_MANIFEST.csv'))
    rerun = [d for d in ('sift', 'dog_hardnet') if f'Running {d}' in log]
    check('multi-GPU resume: each finished detector reused once, whichever GPU made it (a failed one, e.g. '
          'no weights here, runs again)',
          (rc, 'sift' in ok, log.count('reusing its finished result'), len(man),
           sorted(set(rerun) | set(ok)), set(rerun) & set(ok)),
          (0, True, len(ok), 2, ['dog_hardnet', 'sift'], set()))


def test_finish(tmp):
    """finish: a job folder whose run skipped a detector (missing weights):
    the finished detector is reused from the summary, the skipped one runs
    again, and the end of the job (truth, cross, RIVAL files) is redone;
    the server's job file is kept."""
    import glob
    import pandas as pd
    import synthetic_data as S
    import automatch_job as J
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    out = os.path.join(tmp, 'out_finish')
    _run_job({'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'), 'reference_dir': os.path.join(data, 'C1'),
              'output_dir': out, 'channels': ['band1'], 'detectors': ['sift', 'dog'], 'window_sizes': [1024],
              'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False, 'cross_top_n': 0},
             tmp, want_output=True)
    man = pd.read_csv(os.path.join(out, 'RUN_MANIFEST.csv'))
    if not (man['status'] == 'failed').any():
        print('SKIP  finish: every detector ran here (weights cached); nothing to finish')
        return
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_job.py'), 'finish', out, '--device', 'cpu'],
                       capture_output=True, text=True, cwd=tmp, env={**os.environ, 'AUTOMATCH_CPU_OK': '1'})
    code, log = r.returncode, r.stdout + r.stderr
    del J
    man2 = pd.read_csv(os.path.join(out, 'RUN_MANIFEST.csv'))
    check('finish: the finished detector reused, the skipped one run again, the job ended again (RIVAL_BEST_FINAL), '
          'the first job file kept',
          (code, 'sift: reusing its finished result' in log, 'Running dog_hardnet' in log, len(man2),
           glob.glob(os.path.join(out, 'RIVAL_BEST_FINAL_*.csv')) != [],
           os.path.exists(os.path.join(out, 'job_used_server.json')), os.path.exists(os.path.join(out, '_queue'))),
          (0, True, True, 2, True, True, False))


def test_gpu_queue(tmp):
    """install_queue: a detector is claimed by one worker only; a finished
    ('ok') result is reused on resume by whichever worker claims it next; a
    failed one runs again; a changed setting runs again."""
    import types
    import automatch_job as J
    q, out = os.path.join(tmp, 'gq', 'queue'), os.path.join(tmp, 'gq', 'win')
    job = J.normalize({'input_path': os.path.join(tmp, 'nothing.tif'), 'output_dir': os.path.join(tmp, 'gq'),
                       'detectors': ['sift', 'dog'], 'resume': True})
    e0, e1 = types.SimpleNamespace(), types.SimpleNamespace()
    J.install_queue(e0, dict(job, _queue=q, _shard=0), out, 'win1', 1024, None)
    J.install_queue(e1, dict(job, _queue=q, _shard=1), out, 'win1', 1024, None)
    got = (e0.CLAIM_HOOK('b1', 'sift'), e1.CLAIM_HOOK('b1', 'sift'), e1.CLAIM_HOOK('b1', 'dog'),
           e0.CLAIM_HOOK('b1', 'dog'))
    check('gpu queue: each detector claimed by one worker', got, (True, False, True, False))
    e0.UNIT_DONE_HOOK('b1', 'sift', {'detector_tag': 'sift', 'status': 'ok', 'n': 3})
    e1.UNIT_DONE_HOOK('b1', 'dog', {'detector_tag': 'dog', 'status': 'failed', 'error': 'model not available'})
    q2 = os.path.join(tmp, 'gq', 'queue2')                      # the next run: a new queue
    J.install_queue(e1, dict(job, _queue=q2, _shard=1), out, 'win1', 1024, None)
    J.install_queue(e0, dict(job, _queue=q2, _shard=0), out, 'win1', 1024, None)
    r_sift, r_dog = e1.CLAIM_HOOK('b1', 'sift'), e0.CLAIM_HOOK('b1', 'dog')
    check('gpu queue resume: the ok result reused by the other GPU, the failed one runs again',
          (isinstance(r_sift, dict) and r_sift.get('n'), r_dog), (3, True))
    J.install_queue(e0, dict(job, _queue=os.path.join(tmp, 'gq', 'queue3'), _shard=0, smnn_thresholds=[0.8]),
                    out, 'win1', 1024, None)
    check('gpu queue resume: a changed setting runs it again', e0.CLAIM_HOOK('b1', 'sift'), True)


def test_e2e_cloudfilter(tmp):
    """cloudfilter on the finished truth job: matches on the masked half of
    the image are left out and the job scored again into CLOUDFREE/, its own
    files untouched."""
    import numpy as np
    import pandas as pd
    import rasterio
    import automatch_cloudfilter as CF
    import automatch_rival as R
    out = os.path.join(tmp, 'out_truth')
    if not os.path.exists(os.path.join(out, 'TRUTH_RANKING.csv')):
        print('SKIP  cloudfilter e2e: no finished truth job')
        return
    with rasterio.open(os.path.join(tmp, 'synth', 'G1A_SYNTH_L1.tif')) as src:
        prof = dict(src.profile, count=1, dtype='uint8', nodata=255)
        cls = np.zeros((src.height, src.width), np.uint8)
        cls[:, :src.width // 2] = 1                      # the west half: cloud
        b = src.bounds
    mp = os.path.join(tmp, 'half_cloud.tif')
    with rasterio.open(mp, 'w', **prof) as dst:
        dst.write(cls, 1)
    keep = CF.point_sampler(mp, [1], 0, None)
    xs = np.array([b.left + 0.25 * (b.right - b.left), b.left + 0.75 * (b.right - b.left), b.left - 5000.0])
    check('cloudfilter: points on cloud rejected, clear and outside kept',
          keep(xs, np.full(3, (b.top + b.bottom) / 2)).tolist(), [False, True, True])
    cfg = {'cloud_method': 'auto', 'cloud_method_MV': 'auto', 'cloud_method_HS': 'auto', 'cloud_bands': []}
    check('cloudfilter: MV without a chosen method gets OmniCloudMask on bands 5, 4, 6; HS keeps its tests; '
          'a chosen method stays',
          (CF.sensor_settings(cfg, 'MV').get('cloud_method_MV'), CF.sensor_settings(cfg, 'MV').get('cloud_bands'),
           CF.sensor_settings(cfg, 'HS') == cfg, CF.sensor_settings(cfg, 'MV', {'cloud_method': 'vnir'}) == cfg,
           CF.sensor_settings(dict(cfg, cloud_method_MV='csmask'), 'MV').get('cloud_method_MV')),
          ('omnicloudmask', ['band5', 'band4', 'band6'], True, True, 'csmask'))
    before = os.path.getmtime(os.path.join(out, 'TRUTH_RANKING.csv'))
    row = CF.filter_job(out, mask_path=mp, classes=[1], dilate_px=0, cross={'top_n': 0})
    free = os.path.join(out, 'CLOUDMASKED')
    rk = pd.read_csv(os.path.join(free, 'TRUTH_RANKING.csv')) if os.path.exists(
        os.path.join(free, 'TRUTH_RANKING.csv')) else pd.DataFrame()
    import automatch_bench as B
    cf_row, cf_det = B.cloudfree_of(out, 'out_truth', {})
    check('bench --cloud-free: the job\'s CLOUDFREE result read back (rejected share, detectors ranked)',
          (cf_row.get('cloudfree_rejected_pct') == row.get('rejected_pct'), len(cf_det) > 0), (True, True))
    check('cloudfilter e2e: about half the matches rejected, scored again in CLOUDFREE/, the job\'s own '
          'ranking untouched, the filter switched off afterwards',
          (20 < (row.get('rejected_pct') or 0) < 80, len(rk) > 0, os.path.exists(os.path.join(free, 'CLOUDMASKED_SUMMARY.csv')),
           os.path.getmtime(os.path.join(out, 'TRUTH_RANKING.csv')) == before, R.POINT_MASK is None,
           row.get('rmse_after_m') is not None),
          (True, True, True, True, True, True))
    allc = os.path.join(tmp, 'all_cloud.tif')
    with rasterio.open(allc, 'w', **prof) as dst:
        dst.write(np.ones_like(cls), 1)
    import contextlib as _cl
    import io as _io
    with _cl.redirect_stdout(_io.StringIO()) as _buf:
        row_all = CF.filter_job(out, mask_path=allc, classes=[1], dilate_px=0, cross={'top_n': 0},
                                out_name='CLOUDFREE_ALLCLOUD')
    check('cloudfilter: a mask hiding the whole scene is not applied (nothing rejected, said so)',
          (row_all.get('cloud_applied'), row_all.get('masked_share'), (row_all.get('rejected_pct') or 0) == 0,
           'NOT APPLIED' in _buf.getvalue()), (False, 1.0, True, True))
    with _cl.redirect_stdout(_io.StringIO()) as _buf:
        row_none = CF.filter_job(out, cross={'top_n': 0}, kinds=())
        code_none = CF.main([out, '--no-cloud', '--no-interior', '--top', '0'], kinds=('cloud', 'interior'))
    nf = os.path.join(out, 'UNFILTERED')
    check('filter with no filter (--no-cloud --no-interior): every match kept, the job scored again into '
          'UNFILTERED/ (its own files untouched), said so; the command runs',
          (row_none.get('filters'), row_none.get('rejected_pct'), os.path.exists(os.path.join(nf, 'TRUTH_RANKING.csv')),
           os.path.exists(os.path.join(nf, 'UNFILTERED_SUMMARY.csv')), 'no filter: every match kept' in _buf.getvalue(),
           code_none, os.path.getmtime(os.path.join(out, 'TRUTH_RANKING.csv')) == before),
          ('none', 0.0, True, True, True, 0, True))


def test_target(tmp):
    """Targeting (the port of DPQED_targeting): a synthetic BAND_META and
    range file whose intended track lies a known distance from the acquired
    scene give that along / across error; outputs CSV, PNG, shapefiles."""
    import contextlib
    import glob
    import io
    import automatch_presets as P
    import automatch_target as TG
    from pyproj import CRS, Transformer
    prod = os.path.join(tmp, 'tgt', '268568631')
    os.makedirs(prod, exist_ok=True)
    # a descending scene over India, 60 x 40 km, heading south; the intended track 300 m east, 200 m behind
    lon0, lat0 = 81.0, 20.0                   # a UTM zone's centre: no grid convergence to tilt the test's edges
    to_m = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_user_input(TG.local_crs(lon0, lat0)), always_xy=True)
    to_ll = Transformer.from_crs(CRS.from_user_input(TG.local_crs(lon0, lat0)), CRS.from_epsg(4326), always_xy=True)
    x0, y0 = to_m.transform(lon0, lat0)
    ul, ur, ll, lr = [to_ll.transform(x0 + dx, y0 + dy) for dx, dy in
                      ((-20000, 30000), (20000, 30000), (-20000, -30000), (20000, -30000))]
    meta = {'Sensor': 'MV', 'SatID': 'G1A', 'ImagingMode': 'DSC', 'ProductCode': 'SPLC00GTD', 'DateOfPass': '12-NOV-2026',
            'ImagingOrbitNo': '1234', 'SegmentNumber': '7', 'SceneNumber': '3', 'SourceOfOrbit': '1',
            'SourceOfAttitude': '7', 'SceneCenterRoll': '0.1', 'SceneCenterPitch': '0.2', 'SceneCenterYaw': '0.3',
            'ImageULLon': ul[0], 'ImageULLat': ul[1], 'ImageURLon': ur[0], 'ImageURLat': ur[1],
            'ImageLLLon': ll[0], 'ImageLLLat': ll[1], 'ImageLRLon': lr[0], 'ImageLRLat': lr[1],
            'StripCenterLon': lon0, 'StripCenterLat': lat0,
            'StripStartTime': '12-NOV-2026T05:10:00.000000', 'SceneCenterTime': '05:10:05:000',
            'StripEndTime': '12-NOV-2026T05:10:10.000000'}
    with open(os.path.join(prod, 'BAND_META.txt'), 'w') as f:
        f.write('\n'.join(f'{k}={v}' for k, v in meta.items()) + '\n')
    rv = os.path.join(tmp, 'tgt', 'RV')
    os.makedirs(rv, exist_ok=True)
    lines = []
    for sec in range(0, 21):                      # 05:09:50 .. 05:10:10: the intended centre line, offset
        t = 50 + sec                             # seconds after 05:09:00
        frac = (t - 60.0) / 10.0                 # 0 at scene start (top edge), 1 at its end (bottom edge)
        y = y0 + 30000 - 60000 * frac + 200.0    # 200 m "behind" (north of) the acquired for a southbound pass
        x = x0 + 300.0
        lon, lat = to_ll.transform(x, y)
        lons, lats = to_ll.transform(x - 20000, y)
        lone, late = to_ll.transform(x + 20000, y)
        hh, mm, ss = 5, 9 + (t // 60), t % 60
        lines.append(f'2026 11 12 {hh} {mm} {ss} 0.0 {lat:.8f} {lon:.8f} {lats:.8f} {lons:.8f} {late:.8f} {lone:.8f} '
                     f'{lat:.8f} {lon:.8f} 0 0')
    with open(os.path.join(rv, 'RangeVariationOf_12NOV2026_MX-VNIR_101600'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    with contextlib.redirect_stdout(io.StringIO()):
        rows = TG.run('268568631', os.path.join(tmp, 'tgt'), rv, os.path.join(tmp, 'tgt', 'out'))
    r = rows[0]
    outs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(tmp, 'tgt', 'out', 'TARGET_*')))
    check('target: along / across from the intended track (300 m east = across, 200 m behind = along), the outputs',
          (abs(float(r['AlongTrack']) - 200.0) < 5.0, abs(abs(float(r['AcrossTrack'])) - 300.0) < 5.0, r['Sensor'],
           r['Mode'], r['ID'], any(n.endswith('.png') for n in outs), any(n.endswith('_prod_line.shp') for n in outs),
           any(n.endswith('_range_point.shp') for n in outs), os.path.exists(os.path.join(tmp, 'tgt', 'out', 'TARGET_ALL.csv'))),
          (True, True, 'MV', 'DSC', '268568631', True, True, True, True))
    # the sensor from the product's metadata when the file name does not say; the reference rule
    tif = os.path.join(prod, 'scene.tif')
    with open(tif, 'wb') as f:
        f.write(b'')
    check('presets: the sensor from BAND_META beside the input; C1 references inside India, L8 outside',
          (P.sensor_of(tif), P.reference_for(tif, '/l8', '/c1')[0], P.reference_for(tif, '/l8', '')[0],
           P.reference_for('/x/G1A_HS_x.tif', '/l8', '/c1')[0], P.sensor_of('/x/C3MX660000100DP.tif')),
          ('MV', '/c1', '/l8', '/l8', 'C3'))


def deleted_truth_check(tmp):
    """Inputs and their truth files deleted on the share: a job whose own truth
    file is gone takes its own from a truth folder here (by its input's request
    ID or file name, its band first; another product's file not taken), said
    once per job; its own file first while it is there; Filter points scores
    with it (--truth-folder); the error frame of a deleted input from the CRS
    its log names (source_crs)."""
    import contextlib
    import io
    import json
    import pandas as pd
    import automatch_cloudfilter as CF
    import automatch_cross as X
    import automatch_report as RP
    import automatch_truth as T
    root = os.path.join(tmp, 'truth_folder_jobs')
    tf = os.path.join(tmp, 'truth_here')
    for req, n in (('2610056461', 6), ('2610099999', 4)):
        os.makedirs(os.path.join(tf, req), exist_ok=True)
        for band in ('band4', 'band5'):
            pd.DataFrame({'In_X': [1.0] * n, 'In_Y': [1.0] * n, 'Ref_X': [2.0] * n, 'Ref_Y': [2.0] * n}).to_csv(
                os.path.join(tf, req, f'pts_{band}.csv'), index=False)
    gone = os.path.join(tmp, 'deleted_input', 'truth.csv')            # deleted with the input
    kept = os.path.join(tmp, 'own_truth.csv')
    pd.DataFrame({'In_X': [1.0], 'In_Y': [1.0], 'Ref_X': [2.0], 'Ref_Y': [2.0]}).to_csv(kept, index=False)
    dirs = {}
    for n, truth, crs_line in ((931, gone, 'EPSG:4326'), (932, kept, 'PROJCS["WGS 84 / UTM zone 44N",GEOGCS["WGS 84",'
                               'DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
                               'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
                               'PARAMETER["central_meridian",81],PARAMETER["scale_factor",0.9996],'
                               'PARAMETER["false_easting",500000],UNIT["metre",1]]')):
        d = os.path.join(root, f'output{n}')
        os.makedirs(d, exist_ok=True)
        inp = f'/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/2610056461/input/G1A_MV_G_17DEC2026_{n}_ort.tif'
        with open(os.path.join(d, 'job_used.json'), 'w', encoding='utf-8') as f:
            json.dump({'input_path': inp, 'truth_csv': truth, 'output_dir': d, 'channels': ['band5']}, f)
        pd.DataFrame([{'channel': 'band5', 'detector': 'sift', 'working_crs': 'EPSG:32644'}]).to_csv(
            os.path.join(d, 'RUN_MANIFEST.csv'), index=False)
        pd.DataFrame([{'rank': 1, 'channel': 'band5', 'detector': 'sift', 'matcher': 'mnn', 'ransac': 'magsac2',
                       'sweep': 'w1024', 'truth_rmse_m': 50.0, 'truth_reached': 5, 'truth_total': 6}]).to_csv(
            os.path.join(d, 'TRUTH_RANKING.csv'), index=False)
        with open(os.path.join(d, 'automatch.log'), 'w', encoding='utf-8') as f:
            f.write(f'              kind: raster\n       working_crs: EPSG:32644\n        source_crs: {crs_line}\n'
                    '[Job] done\n')
        dirs[n] = d
    saved = X.TRUTH_FOLDER
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            X.TRUTH_FOLDER = ''
            none_here = X.job_truth_csv(dirs[931])
            X.TRUTH_FOLDER = tf
            got = X.job_truth_source(dirs[931])
            X.job_truth_source(dirs[931])                  # asked again: not said again
            own = X.job_truth_source(dirs[932])
    finally:
        X.TRUTH_FOLDER = saved
    said = buf.getvalue()
    check('truth folder: a job whose truth file was deleted takes its own from the folder (its request ID, its '
          'band), said once; without the folder it has none and is told about --truth-folder; a job\'s own file '
          'first while it is there',
          (none_here, '--truth-folder' in said, os.path.relpath(got[0], tf).replace('\\', '/'), got[1],
           said.count('from the truth folder'), own),
          ('', True, '2610056461/pts_band5.csv', 'folder', 1, (kept, 'job')))
    calls = []

    def fake_run(job_dir, top_n, min_agree, cell_km, **kw):
        calls.append((os.path.basename(job_dir), kw.get('truth_csv')))
        return {}
    orig = (X.run, RP.report, T.compare)
    X.run, RP.report, T.compare = fake_run, (lambda *a, **k: None), (lambda *a, **k: {})
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            CF.main([root, '--jobs', '931', '--no-cloud', '--no-interior', '--top', '5', '--no-report',
                     '--truth-folder', tf], kinds=('cloud', 'interior'))
    finally:
        X.run, RP.report, T.compare = orig
        X.TRUTH_FOLDER = saved
    with open(os.path.join(dirs[931], 'UNFILTERED', CF.FILTER_SETTINGS), encoding='utf-8') as f:
        kept_settings = json.load(f)['filter']
    check('truth folder: Filter points (--truth-folder) scores a job whose truth file was deleted with its own '
          'from the folder, and remembers which (a later truth file there: done again)',
          (calls, kept_settings['truth_csv'] == got[0],
           pd.read_csv(os.path.join(dirs[931], 'UNFILTERED', 'UNFILTERED_SUMMARY.csv'))['truth'].tolist()),
          ([('output931', got[0])], True, [True]))
    check('error frame of a deleted input: from the CRS its log names (lat/lon: ground; projected: grid)',
          (T._input_frame(dirs[931]), T._input_frame(dirs[932])), ('ground', 'grid'))


def neighbour_filter_check(tmp):
    """The neighbour filter (automatch_job neighbours) on a finished job's
    point sets, nothing matched again: a point set on an error field sloping
    40 m per km with 4 % of its points 720 m wrong; each point compared with
    a plane through its neighbours: every wrong one left out, few right
    ones; the final points picked again from what is left; before and after
    scored the same way; NEIGHBOUR_LEVELS.csv / NEIGHBOUR_ALL.csv; read back
    when done with the same settings; OpenCV's search when scipy is missing."""
    import builtins
    import contextlib
    import io
    import json
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    import automatch_cross as X
    import automatch_neighbours as NB
    import automatch_rival as R
    rng = np.random.default_rng(5)
    root = os.path.join(tmp, 'nb_jobs')
    d = os.path.join(root, 'output951')
    u = os.path.join(d, 'UNFILTERED')
    os.makedirs(u, exist_ok=True)
    crs, E0, N0 = 'EPSG:32644', 400000.0, 2500000.0
    g = np.arange(50) * 1080.0                               # a point per 24 px cell at 45 m
    E, N = np.meshgrid(E0 + g, N0 + g)
    E, N = E.ravel(), N.ravel()

    def field(e, n):
        return 12000.0 + 0.04 * (e - E0), 7000.0 - 0.02 * (n - N0)
    tE, tN = field(E, N)
    dE, dN = tE + rng.normal(0, 20, E.size), tN + rng.normal(0, 20, E.size)
    bad = np.zeros(E.size, bool)
    bad[rng.choice(E.size, 100, replace=False)] = True
    dE[bad] += 600.0
    dN[bad] -= 400.0
    pts = pd.DataFrame({'x1-map': E, 'y1-map': N, 'x2-map': E - dE, 'y2-map': N - dN, 'E': E, 'N': N, 'dE': dE,
                        'dN': dN, 'channel': 'band5', 'source_file': [f'det{i % 5}' for i in range(E.size)],
                        'n_agree': 3 + np.arange(E.size) % 3, 'agree_spread_m': 10.0})

    def put(df, name):
        R.write_rival_csv(df, crs, os.path.join(u, name), os.path.join(u, name[:-4] + '_detail.csv'), frame='grid')
    put(pts, 'RIVAL_CONSISTENT_band5_24px.csv')
    put(pts[pts['n_agree'] >= 5], 'RIVAL_CONSISTENT_band5_24px_a5.csv')
    fin0, _ = X.final_grid(pts, (E.min(), N.min(), E.max(), N.max()), 24)
    put(fin0, 'RIVAL_FINAL_band5_24px.csv')
    pd.DataFrame([{'channel': 'band5', 'top_n': 5, 'min_agree': 3, 'agree_pool': 10}]).to_csv(
        os.path.join(u, 'CROSS_SUMMARY.csv'), index=False)
    ti = rng.choice(np.flatnonzero(~bad & (E > E0 + 5000) & (E < E0 + 48000) & (N > N0 + 5000) & (N < N0 + 48000)),
                    15, replace=False)
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    xe, xn = field(E[ti], N[ti])
    ilo, ila = to_ll.transform(E[ti], N[ti])
    rlo, rla = to_ll.transform(E[ti] - xe, N[ti] - xn)
    truth = os.path.join(tmp, 'nb_truth.csv')
    pd.DataFrame({'In_X': E[ti], 'In_Y': N[ti], 'Ref_X': E[ti] - xe, 'Ref_Y': N[ti] - xn, 'DX_Err': -xe,
                  'DY_Err': -xn, 'Row': range(1, 16), 'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo,
                  'Ref_Lat': rla}).to_csv(truth, index=False)
    with open(os.path.join(d, 'job_used.json'), 'w', encoding='utf-8') as f:
        json.dump({'input_path': '/gone/G1A_MV_951_ort.tif', 'truth_csv': truth, 'output_dir': d,
                   'target_resolution': 45.0, 'final_points': 24, 'channels': ['band5']}, f)
    pd.DataFrame([{'channel': 'band5', 'detector': 'sift', 'working_crs': crs}]).to_csv(
        os.path.join(d, 'RUN_MANIFEST.csv'), index=False)
    with open(os.path.join(d, 'automatch.log'), 'w', encoding='utf-8') as f:
        f.write('[Job] done\n')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        NB.main([root, '--jobs', '951'])
        again = NB.batch(root, '951')
        redo = NB.batch(root, '951', recompute=True)
    lv = pd.read_csv(os.path.join(u, NB.LEVELS))
    left = pd.read_csv(os.path.join(u, 'RIVAL_CONSISTENT_band5_24px_nb_detail.csv'), encoding='utf-8-sig')
    key = lambda e, n: set(zip(np.round(e, 1), np.round(n, 1)))
    kept = key(left['In_X'], left['In_Y'])
    wrong_kept = len(key(E[bad], N[bad]) & kept)
    right_lost = int((~bad).sum()) - len(key(E[~bad], N[~bad]) & kept)
    fin = pd.read_csv(os.path.join(u, 'RIVAL_FINAL_band5_24px_nb_detail.csv'), encoding='utf-8-sig')
    c, fr, ag = (lv[lv['set'] == k].iloc[0] for k in ('consistent', 'final', 'agree'))
    check('neighbours: every point 720 m off its neighbours left out, under 2 % of the right ones (the error '
          'sloping 40 m per km is no reason); the final points picked again without them; RIVAL\'s columns kept',
          (wrong_kept, bool(right_lost < 0.02 * (~bad).sum()), len(fin) == len(fin0),
           len(key(E[bad], N[bad]) & key(fin['In_X'], fin['In_Y'])), list(left.columns[:11]) == R.RIVAL_HEADER),
          (0, True, True, 0, True))
    check('neighbours: NEIGHBOUR_LEVELS.csv -- each set before / after (points, left out, truth RMSE no worse), '
          'the agreeing level among its pool, the final picks; NEIGHBOUR_ALL.csv beside the jobs',
          (lv['set'].tolist(), int(c['left_out']) >= 100, int(c['points_before']), int(ag['agree_min']),
           int(ag['compared']), int(c['agree_min']), int(c['compared']),
           float(c['truth_rmse_after_m']) <= float(c['truth_rmse_before_m']) + 1.0,
           float(fr['truth_rmse_after_m']) <= float(fr['truth_rmse_before_m']) + 1.0, int(c['truth_total']),
           os.path.exists(os.path.join(root, 'NEIGHBOUR_ALL.csv'))),
          (['consistent', 'final', 'agree'], True, 2500, 5, 10, 3, 5, True, True, 15, True))
    check('neighbours: done before with the same settings, read back; --recompute does it again',
          (bool(again['reused'].all()), 'reused' in redo.columns and bool(redo['reused'].fillna(False).any()),
           'read back from UNFILTERED' in buf.getvalue()), (True, False, True))
    real_import = builtins.__import__

    def no_scipy(name, *a, **k):
        if name.startswith('scipy'):
            raise ImportError('no scipy here')
        return real_import(name, *a, **k)
    with_scipy = NB.neighbour_keep(E, N, dE, dN)
    builtins.__import__ = no_scipy
    try:
        with_cv2 = NB.neighbour_keep(E, N, dE, dN)
    finally:
        builtins.__import__ = real_import
    check('neighbours: without scipy, OpenCV\'s nearest-neighbour search: the same points left out',
          (float((with_scipy['keep'] == with_cv2['keep']).mean()) >= 0.995, int((~with_cv2['keep'] & bad).sum())),
          (True, 100))


def cross_defaults_check(tmp):
    """The cross-check's defaults since the 98 truth jobs (2027-01-01): a job
    compares the top 10 configurations with 3 agreeing; its agreement cells
    'auto', by sensor: MV 24 and 48 px, HS / HV / ML 12 and 24, other inputs 64 and 128 (from the
    input's name); a job from before keeps the cells it was run with."""
    import json
    import automatch_cross as X
    import automatch_job as J
    dj = J.normalize(dict(J.DEFAULT_JOB))
    out = []
    for name, cells in (('G1A_HS_G_27DEC2026_X_ort.tif', 'auto'), ('G1A_MV_G_27DEC2026_X.tif', 'auto'),
                        ('G1A_HS_G_27DEC2026_Y.tif', [64, 128]), ('G1A_HV_G_27DEC2026_Z.tif', None),
                        ('G1A_ML_G_27DEC2026_W.tif', 'auto'), ('NISAR_L2_GCOV_scene.h5', 'auto')):
        d = os.path.join(tmp, 'cells_' + name[:-4])
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'job_used.json'), 'w', encoding='utf-8') as f:
            json.dump({'input_path': '/maintenance/in/' + name, 'cross_cell_px': cells}, f)
        out.append(X._job_cell_px(d))
    check('cross defaults: a job compares the top 10 with 3 agreeing; its cells auto, by sensor (HS 12 and 24 px, '
          'MV 24 and 48, HV and ML 12 and 24, other inputs 64 and 128); a job from before keeps its own',
          ((dj['cross_top_n'], dj['cross_min_agree'], dj['cross_cell_px']), out, X.cell_levels('auto')),
          ((10, 3, 'auto'), [[12, 24], [24, 48], [64, 128], [12, 24], [12, 24], [64, 128]], [64, 128]))
    check('cross defaults: how many must agree when not given: 3, or more than half when fewer than 5 are '
          'compared (never all of 3)',
          [X.auto_agree(n) for n in (2, 3, 4, 5, 10, 20)], [2, 2, 3, 3, 3, 3])


def nisar_pol_refs_check(tmp):
    """NISAR with a reference collection per polarisation: the co-pol channels
    (HH, VV) against reference_dir_copol, the cross-pol ones (HV, VH) against
    reference_dir_crosspol, each named after its folder in the outputs
    (HH_to<co>, HV_to<cross>); reference_dir may stay empty with both; the
    preflight reads each folder; the paths go to the server with the job."""
    import contextlib
    import io
    import types
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_engine as E
    import automatch_job as J
    import automatch_pack as PK
    co, cross, main = (os.path.join(tmp, n) for n in ('S1_VV_mosaic', 'S1_VH_mosaic', 'refs_main'))
    for d in (co, cross, main):
        os.makedirs(d, exist_ok=True)
    gone = os.path.join(tmp, 'no_such_refs')
    probs = [J.reference_problem(j) for j in (
        {'reference_dir': '', 'reference_dir_copol': co, 'reference_dir_crosspol': cross},
        {'reference_dir': main},
        {'reference_dir': '', 'reference_dir_copol': co},
        {'reference_dir': main, 'reference_dir_crosspol': gone})]
    check('nisar refs: co- and cross-pol folders without reference_dir are enough; one of them alone needs '
          'reference_dir for the other pols; a folder named but not there is said',
          (probs[0], probs[1], 'the other pols need reference_dir' in probs[2],
           probs[3].startswith('reference_dir_crosspol not found')), ('', '', True, True))
    job = J.normalize({'input_path': '/x/NISAR_L2_GCOV.h5', 'reference_dir': main, 'reference_dir_copol': co,
                       'reference_dir_crosspol': cross, 'output_dir': os.path.join(tmp, 'nisar_out')})
    cfg = J._config_for(job, 512, None, 20.0, os.path.join(tmp, 'nisar_out'))
    me = types.SimpleNamespace(config=cfg)
    got = {ch: E.AutoMatchPipeline._reference_for(me, ch)[:2] for ch in ('HH', 'VV', 'HV', 'VH', 'RH')}
    check('nisar refs: HH / VV against the co-pol folder, HV / VH against the cross-pol one, each tagged by its '
          'folder\'s name (HH_toS1VVmosaic); compact pol (RH) against reference_dir',
          got, {'HH': (co, 'S1VVmosaic'), 'VV': (co, 'S1VVmosaic'), 'HV': (cross, 'S1VHmosaic'),
                'VH': (cross, 'S1VHmosaic'), 'RH': (main, 'refsmain')})
    old = types.SimpleNamespace(config=E.PipelineConfig(reference_dir_vv=co, reference_dir_vh=cross))
    check('nisar refs: the S1 pipeline\'s own per-pol folders keep their S1VV / S1VH tags',
          (E.AutoMatchPipeline._reference_for(old, 'HH')[1], E.AutoMatchPipeline._reference_for(old, 'HV')[1]),
          ('S1VV', 'S1VH'))
    img = os.path.join(tmp, 'nisar_like.tif')

    def raster(path, x0):
        with rasterio.open(path, 'w', driver='GTiff', width=200, height=200, count=1, dtype='uint8',
                           crs='EPSG:32643', transform=from_origin(x0, 1600000, 20.0, 20.0)) as dst:
            dst.write(np.full((1, 200, 200), 7, dtype='uint8'))
    raster(img, 500000)
    with contextlib.redirect_stdout(io.StringIO()):
        empty = J.preflight({'input_path': img, 'reference_dir': '', 'reference_dir_copol': co,
                             'reference_dir_crosspol': cross, 'output_dir': os.path.join(tmp, 'nisar_pf')},
                            check_weights=False)
    raster(os.path.join(co, 'N14E75.tif'), 500000)          # degree-tile names: their footprints
    raster(os.path.join(cross, 'N14E75.tif'), 500000)
    with contextlib.redirect_stdout(io.StringIO()):
        pf = J.preflight({'input_path': img, 'reference_dir': '', 'reference_dir_copol': co,
                          'reference_dir_crosspol': cross, 'output_dir': os.path.join(tmp, 'nisar_pf')},
                         check_weights=False)
    check('nisar refs: the preflight reads each pol\'s folder (no reference_dir needed with both): an empty one '
          'named by its setting, each read one listed',
          (any('reference_dir not found' in e for e in empty['errors'] + pf['errors']),
           any(e.startswith('reference_dir_copol:') for e in empty['errors']),
           any(e.startswith('reference_dir_crosspol:') for e in empty['errors']),
           pf['info'].get('references_copol', {}).get('n_rasters'),
           pf['info'].get('references_crosspol', {}).get('n_rasters'),
           [e for e in pf['errors'] if 'reference' in e]),
          (False, True, True, 1, 1, []))
    st = PK.server_settings(dict(J.normalize({}), reference_dir='', reference_dir_copol='/srv/x/reference/S1_VV',
                                 reference_dir_crosspol='/srv/x/reference/S1_VH'))
    check('nisar refs: both folders are paths the job takes to the server (share mapping, pack settings)',
          ('reference_dir_copol' in J.JOB_PATH_KEYS, 'reference_dir_crosspol' in PK.PATH_KEYS,
           st.get('reference_dir_copol'), st.get('reference_dir_crosspol')),
          (True, True, '/srv/x/reference/S1_VV', '/srv/x/reference/S1_VH'))


def nisar_run_fixes_check(tmp):
    """A NISAR run on the workstation (job of 2027-01-01): its product name
    (91 characters, three times in a cache path: 319, past Windows' 260)
    shortened in cache paths, G1A names left as they are; the amplitude
    raster written by two workers at once, or over a partial file a run left,
    still comes out whole; NISAR's chips agree with one error (no distortion)
    unless chosen otherwise; the runs made before keep their fingerprints; a
    manual GCP list without a header row (the NISAR team's truth.dat) read as
    ground truth."""
    import contextlib
    import io
    import subprocess
    import numpy as np
    import pandas as pd
    import rasterio
    from pyproj import Transformer
    import automatch_engine as E
    import automatch_job as J
    import automatch_report as RP
    import automatch_truth as T
    import automatch_truthcheck as TC
    import synthetic_data as S
    nisar = 'NISAR_S2_UR_GSLC_039_084_A_015_3700_DHNA_A_20261229T002024_20261229T002101_P00500_M_F_I_001'
    g1a = 'G1A_MV_G_17DEC2026_261217045239_26121706_SPLC00GTD_5_1'
    prod = J.product_folder('V:\\datatransfer\\dpqed\\' + nisar)
    path = '\\'.join(['C:\\cache', prod, E.short_name(nisar), 'SSARA',
                       E.short_name(nisar) + f'_HH_amp.tif.{99999}.partial.tif'])
    check('nisar paths: a 91-character product name shortened in cache paths (its start and a hash; the same in the '
          'job and the engine), the whole path within Windows\' 260; G1A names as they were',
          (len(E.short_name(nisar)) <= 49, E.short_name(nisar).startswith(nisar[:30]), E.short_name(nisar) ==
           J.short_name(nisar), len(path) < 200, E.short_name(g1a), J.product_folder('/in/2610056461/input/' + g1a
                                                                                         + '.tif')),
          (True, True, True, True, g1a, 'input_' + g1a))
    src_dir = os.path.join(tmp, 'dpqed')
    fresh = J.normalize({'input_path': os.path.join(src_dir, nisar), 'temp_dir': os.path.join(tmp, 'cache'),
                         'temp_per_product': True, 'output_dir': os.path.join(tmp, 'o0')})
    saved = J.normalize({'input_path': os.path.join(src_dir, nisar), 'temp_per_product': True,
                         'temp_dir': os.path.join(tmp, 'cache', 'dpqed_' + nisar), 'output_dir': os.path.join(tmp, 'o0')})
    check('nisar paths: the per-product cache folder named short; a job saved with the long one (before) gets the '
          'short one in its place, not under it',
          (fresh['temp_dir'], saved['temp_dir']),
          (os.path.join(tmp, 'cache', E.short_name('dpqed_' + nisar)),) * 2)
    world, wtf = S._world()
    h5 = S.make_nisar_h5(os.path.join(tmp, 'nisar_fix'), world, wtf)
    sc = E.InputScene(os.path.dirname(h5), E.PipelineConfig())
    out = os.path.join(tmp, 'nisar_fix_cache', 'x_HH_amp.tif')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + '.partial.tif', 'wb') as f:          # what a run that died left, under the old shared name
        f.write(b'not a tiff')
    with contextlib.redirect_stdout(io.StringIO()):
        got = E.NISARH5Reader.amplitude_geotiff(sc.info, 'HH', out)
    left = [n for n in os.listdir(os.path.dirname(out)) if 'partial' in n]
    with rasterio.open(got) as src:
        whole = bool(np.isfinite(src.read(1)).all())
    out2 = os.path.join(tmp, 'nisar_fix_cache2', 'x_HH_amp.tif')
    code = ('import sys; sys.path.insert(0, sys.argv[1]); import automatch_engine as E; '
            'sc = E.InputScene(sys.argv[2], E.PipelineConfig()); '
            'print(E.NISARH5Reader.amplitude_geotiff(sc.info, "HH", sys.argv[3]))')
    procs = [subprocess.Popen([sys.executable, '-c', code, HERE, os.path.dirname(h5), out2], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for _ in range(2)]
    res = [p_.communicate(timeout=600) + (p_.returncode,) for p_ in procs]
    with rasterio.open(out2) as src:
        whole2 = bool(np.isfinite(src.read(1)).all())
    left2 = [n for n in os.listdir(os.path.dirname(out2)) if 'partial' in n]
    check('nisar amplitude: written over a partial file a run left (no longer in the way); two workers writing it '
          'at once both end well, the raster whole, no partial file left',
          (whole, left, [r[2] for r in res], whole2, left2), (True, [], [0, 0], True, []))
    jn = J.normalize({'input_path': '/data/' + nisar, 'output_dir': os.path.join(tmp, 'o1')})
    jg = J.normalize({'input_path': '/data/' + g1a + '.tif', 'output_dir': os.path.join(tmp, 'o2')})
    js = J.normalize({'input_path': '/data/' + nisar, 'output_dir': os.path.join(tmp, 'o3'),
                      'consensus_model': 'surface'})
    blob = J._key_blob(jg, 1024, None)
    blob_pol = J._key_blob(dict(jg, reference_dir_copol='/r/vv'), 1024, None)
    check('nisar: chip consistency auto -- NISAR constant (no distortion: the most common error), G1A surface as '
          'before, a choice kept; the new reference settings not in the fingerprint of runs without them',
          (jn['consensus_model'], jg['consensus_model'], js['consensus_model'], blob['consensus_model'],
           'reference_dir_copol' in blob, 'reference_dir_copol' in blob_pol),
          ('constant', 'surface', 'surface', 'surface', False, True))
    # a manual GCP list without a header row, as the NISAR team writes it (synthetic points, UTM 43N, 5 m pixels)
    to_ll = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True)
    lines = []
    for i, (e, n, de, dn, flag) in enumerate(((427937.5, 2804842.5, 4.8, -8.5, 'Y'), (539872.5, 2836517.5, -5.0, -7.3, 'Y'),
                                              (662562.5, 2875662.5, -6.0, 8.5, 'Y'), (600972.5, 3108157.5, 900.0, 0.0, 'N'))):
        lon, lat = to_ll.transform(e, n)
        rlon, rlat = to_ll.transform(e - de, n - dn)
        lines.append('\t'.join(f'{v:.10f}' if isinstance(v, float) else str(v) for v in (
            i, 60000.0 + i, 20000.0 + i, 60000.0 + i, 20000.0 + i, n, e, lat, lon, 60000.0 + i + dn / 5, 20000.0 + i - de / 5,
            n - dn, e - de, rlat, rlon, -1024.0, 1000.0, 2000.0, 'C1ORT_25N_74E_GBin.img', flag)))
    dat = os.path.join(tmp, 'nisar_truth', 'truth.dat')
    os.makedirs(os.path.dirname(dat), exist_ok=True)
    with open(dat, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    raw = T.read_headerless_gcps(dat)
    with contextlib.redirect_stdout(io.StringIO()):
        tr = T.truth_in_crs(T.load_truth(dat), 'EPSG:32643')
        ms = RP.manual_stats(dat)
    rival = os.path.join(tmp, 'nisar_truth', 'rival.csv')
    pd.DataFrame({'In_X': [1.0], 'In_Y': [1.0], 'Ref_X': [2.0], 'Ref_Y': [2.0], 'In_Lon': [74.2], 'In_Lat': [25.3],
                  'Ref_Lon': [74.2], 'Ref_Lat': [25.3]}).to_csv(rival, index=False)
    check('truth without a header row (NISAR team\'s truth.dat): input and reference points from their columns, '
          'the row marked N left out, In - Ref as written; scored, its statistics in the report; a RIVAL CSV read '
          'as before; found in a truth folder',
          (len(raw), tr['truth_id'].tolist(), [round(v, 1) for v in tr['dE']], [round(v, 1) for v in tr['dN']],
           ms.get('n'), T.read_headerless_gcps(rival) is None,
           TC.TruthFolder(os.path.dirname(dat)).find('/data/truth.h5', []) == dat),
          (3, [0, 1, 2], [4.8, -5.0, -6.0], [-8.5, -7.3, 8.5], 3, True, True))
    mj, note = J.max_error_from_truth({'truth_csv': dat, 'max_error_from_truth': True, 'max_expected_error_m': 50000})
    check('truth without a header row: its band files (none beside it), the search range from it (the 5 km floor)',
          (J.truth_files_beside(dat), mj['max_expected_error_m'], 'from the truth file' in note), ([dat], 5000.0, True))


def our_jobs_file_check(tmp):
    """log/OUR_JOBS.txt, the list of our server jobs to filter (other teams'
    jobs share the output folder): the 96 jobs with ground truth above 1000,
    as in SERVER_TRUTH_JOBS.csv."""
    import pandas as pd
    import automatch_cross as X
    t = pd.read_csv(os.path.join(HERE, 'log', 'SERVER_TRUTH_JOBS.csv'))
    want = set(t[t['above_1000'].astype(str).str.lower() == 'true']['job'].astype(int))
    got = X.parse_jobs(os.path.join(HERE, 'log', 'OUR_JOBS.txt'))
    check('log/OUR_JOBS.txt: our 96 server jobs with ground truth above 1000, none of another team\'s',
          (len(got), got == want, min(got), max(got)), (96, True, 1061, 1733))


def filter_resume_check(tmp):
    """Filter points over many jobs (the agreeing levels of 96 server jobs): a
    job done before with the same settings is read back, so a run cut off
    goes on where it stopped; other settings, --recompute or a newer truth
    ranking do it again; with no filter the job's own truth ranking is copied,
    not scored again; each job's cross-check, one row per point set, is
    CROSS_LEVELS.csv and all of them UNFILTERED_LEVELS_ALL.csv; --no-report
    makes no REPORT/, and a later run with it makes only that."""
    import contextlib
    import io
    import json
    import time
    import pandas as pd
    import automatch_cloudfilter as CF
    import automatch_cross as X
    import automatch_report as RP
    import automatch_truth as T
    root = os.path.join(tmp, 'filter_resume')
    dirs = []
    for n in (901, 902):
        d = os.path.join(root, f'output{n}')
        os.makedirs(d, exist_ok=True)
        truth = os.path.join(d, 'truth.csv')
        pd.DataFrame({'In_X': [1.0], 'In_Y': [1.0], 'Ref_X': [2.0], 'Ref_Y': [2.0]}).to_csv(truth, index=False)
        with open(os.path.join(d, 'job_used.json'), 'w', encoding='utf-8') as f:
            json.dump({'input_path': f'/data/G1A_MV_{n}/G1A_MV_{n}_ort.tif', 'truth_csv': truth, 'output_dir': d}, f)
        pd.DataFrame([{'channel': 'band5', 'detector': 'sift', 'working_crs': 'EPSG:32644'}]).to_csv(
            os.path.join(d, 'RUN_MANIFEST.csv'), index=False)
        pd.DataFrame([{'rank': 1, 'channel': 'band5', 'detector': 'sift', 'matcher': 'mnn', 'ransac': 'magsac2',
                       'sweep': 'w1024', 'truth_rmse_m': 50.0 + n % 10, 'truth_reached': 5, 'truth_total': 6}]).to_csv(
            os.path.join(d, 'TRUTH_RANKING.csv'), index=False)
        with open(os.path.join(d, 'automatch.log'), 'w', encoding='utf-8') as f:
            f.write('[Job] done\n')
        past = time.time() - 60                      # made before the filter runs
        for fn in os.listdir(d):
            os.utime(os.path.join(d, fn), (past, past))
        dirs.append(d)
    # another team's finished job in the same output folder, its files renamed _903 (opening it would copy
    # them back, a write): not in our jobs file, it must not be touched at all
    theirs = os.path.join(root, 'output903')
    os.makedirs(theirs, exist_ok=True)
    with open(os.path.join(theirs, 'job_used_903.json'), 'w', encoding='utf-8') as f:
        json.dump({'input_path': '/data/G1A_MV_903/x.tif', 'output_dir': theirs}, f)
    pd.DataFrame([{'channel': 'band5', 'working_crs': 'EPSG:32644'}]).to_csv(
        os.path.join(theirs, 'RUN_MANIFEST.csv'), index=False)
    with open(os.path.join(theirs, 'automatch_903.log'), 'w', encoding='utf-8') as f:
        f.write('[Job] done\n')
    snap = lambda: sorted((n, os.path.getmtime(os.path.join(theirs, n))) for n in os.listdir(theirs))
    other_before = snap()
    ours = os.path.join(tmp, 'OUR_JOBS_test.txt')
    with open(ours, 'w', encoding='utf-8', newline='\r\n') as f:      # as Notepad writes it
        f.write('\ufeff# our jobs\n901  # MV band5\n\n902\n')
    calls = {'run': [], 'report': 0}

    def fake_run(job_dir, top_n, min_agree, cell_km, **kw):
        calls['run'].append(os.path.basename(job_dir))
        r = {'channel': 'band5', 'top_n': top_n, 'min_agree': 3, 'cell_km': cell_km, 'points': 900,
             'truth_rmse_m': 60.0, 'truth_reached': 5, 'truth_total': 6, 'consistent_cell_m_24px': 1080.0,
             'consistent_points_24px': 500, 'consistent_truth_rmse_m_24px': 45.0, 'consistent_truth_reached_24px': 6,
             'agree_pool': 10, 'final_points_24px': 24, 'final_truth_rmse_m_24px': 70.0,
             'final_truth_reached_24px': 5}
        for k, pts, rmse in ((3, 400, 44.0), (7, 80, 40.0)):
            r.update({f'consistent_points_24px_a{k}': pts, f'consistent_truth_rmse_m_24px_a{k}': rmse,
                      f'consistent_truth_reached_24px_a{k}': 6})
        return {'band5': r}

    def fake_report(out, quiet=False, truth_csv=''):
        calls['report'] += 1
        os.makedirs(os.path.join(out, 'REPORT'), exist_ok=True)

    def no_compare(*a, **k):
        raise AssertionError('scored again')
    cross = {'top_n': 5, 'min_agree': 3, 'cell_km': 25.0, 'cell_px': [24], 'final_points': 24,
             'rank_by': 'agreement', 'agree_levels': [3, 7], 'agree_top': 10}
    orig = (X.run, RP.report, T.compare)
    X.run, RP.report, T.compare = fake_run, fake_report, no_compare
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            d1 = CF.batch(root, ours, cross=cross, kinds=(), report=False)
            first = (list(calls['run']), calls['report'])
            rep_first = os.path.isdir(os.path.join(dirs[0], 'UNFILTERED', 'REPORT'))
            d2 = CF.batch(root, ours, cross=cross, kinds=(), report=True)
            again = (list(calls['run']), calls['report'], bool(d2['reused'].all()))
            X._remember(os.path.join(dirs[1], 'UNFILTERED'), 'filter', None, CF.FILTER_SETTINGS)   # cut off there
            CF.batch(root, ours, cross=cross, kinds=(), report=False)
            cut = list(calls['run'][len(first[0]):])
            n0 = len(calls['run'])
            CF.batch(root, ours, cross=dict(cross, agree_levels=[3, 5, 7]), kinds=(), report=False)
            other = len(calls['run']) - n0
            n0 = len(calls['run'])
            CF.batch(root, ours, cross=dict(cross, agree_levels=[3, 5, 7]), kinds=(), report=False, recompute=True)
            redo = len(calls['run']) - n0
            n0 = len(calls['run'])
            later = time.time() + 5                  # a later compare in job 901
            os.utime(os.path.join(dirs[0], 'TRUTH_RANKING.csv'), (later, later))
            CF.batch(root, ours, cross=dict(cross, agree_levels=[3, 5, 7]), kinds=(), report=False)
            newer = calls['run'][n0:]
    finally:
        X.run, RP.report, T.compare = orig
    lv_all = os.path.join(root, 'UNFILTERED_LEVELS_ALL.csv')
    lv = pd.read_csv(lv_all) if os.path.exists(lv_all) else pd.DataFrame(columns=['job', 'set'])
    lv1 = pd.read_csv(os.path.join(dirs[0], 'UNFILTERED', 'CROSS_LEVELS.csv'))
    ag = lv1[lv1['set'] == 'agree']
    check('filter, many jobs: done once (no REPORT with --no-report), the truth ranking copied and not scored '
          'again with no filter, the sensor from the input name',
          (first, d1['sensor'].tolist(), d1['rmse_after_m'].tolist(),
           pd.read_csv(os.path.join(dirs[0], 'UNFILTERED', 'TRUTH_RANKING.csv')).equals(
               pd.read_csv(os.path.join(dirs[0], 'TRUTH_RANKING.csv'))), rep_first),
          ((['output901', 'output902'], 0), ['MV', 'MV'], [51.0, 52.0], True, False))
    check('filter, many jobs: done before with the same settings, read back (the report alone made when asked '
          'for now); a job cut off done again, only it; other settings, --recompute, a newer truth ranking: again',
          (again, cut, other, redo, newer, 'read back from UNFILTERED/UNFILTERED_SUMMARY.csv' in buf.getvalue()),
          ((['output901', 'output902'], 2, True), ['output902'], 2, 2, ['output901'], True))
    check('filter, many jobs: each job\'s cross-check one row per point set (CROSS_LEVELS.csv): the cross-check, '
          'the consistent points, each agreeing level among the pool, the final picks; all jobs in '
          'UNFILTERED_LEVELS_ALL.csv',
          (lv1['set'].tolist(), ag['agree_min'].tolist(), ag['compared'].tolist(), ag['points'].tolist(),
           ag['truth_rmse_m'].tolist(), sorted(set(lv['job'])), len(lv),
           os.path.exists(os.path.join(root, 'UNFILTERED_ALL.csv'))),
          (['cross', 'consistent', 'agree', 'agree', 'final'], [3, 7], [10, 10], [400, 80], [44.0, 40.0],
           ['output901', 'output902'], 10, True))
    r0 = X.level_rows({'top_n': 5, 'min_agree': 3, 'cell_km': 25.0, 'points': 10, 'final_points': 24,
                       'final_truth_rmse_m': float('nan')})
    check('filter over our jobs file (log/OUR_JOBS.txt: a job per line, # comments, as Notepad saves it): '
          'another team\'s finished job in the same folder never opened -- nothing written or copied back in it',
          (sorted(set(calls['run'])), snap() == other_before, os.path.isdir(os.path.join(theirs, 'UNFILTERED')),
           sorted(set(lv['job']))), (['output901', 'output902'], True, False, ['output901', 'output902']))
    check('cross levels: no agreement cells -- the cross-check and the final picks; a blank score stays blank',
          ([r['set'] for r in r0], r0[1]['cell_px'], r0[1]['points'], r0[1]['truth_rmse_m'], r0[0]['cell_m']),
          (['cross', 'final'], None, 24, None, 25000.0))


def cross_batch_options_check(tmp):
    """cross --batch over many jobs takes the blind pick and the agreement
    levels too (each job's cross-check with them, and a job cross-checked
    without them is not read back as if it had them)."""
    import contextlib
    import io
    import json
    import automatch_cross as X
    parent = os.path.join(tmp, 'batch_jobs')
    for j in ('output1690', 'output1691'):
        os.makedirs(os.path.join(parent, j, 'band1_toC1', 'filtered_x'), exist_ok=True)
        with open(os.path.join(parent, j, 'job_used.json'), 'w') as f:
            json.dump({'cross_cell_px': [64]}, f)
    seen = []
    real = (X.run, X.best_finals, X.find_jobs)
    def fake_run(d, *a, **k):                     # as run(): its CROSS_SUMMARY.csv in the job folder
        seen.append((os.path.basename(d), k.get('rank_by'), k.get('agree_levels'), k.get('agree_top')))
        open(os.path.join(d, 'CROSS_SUMMARY.csv'), 'w').write('channel,points\nband1,5\n')
        return {'band1': {'points': 5}}
    X.run = fake_run
    X.best_finals = lambda *a, **k: []
    X.find_jobs = lambda parent_, jobs=None: ([os.path.join(parent, j) for j in ('output1690', 'output1691')], {})
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code = X.main([parent, '--batch', '--jobs', '1690-1691', '--rank-by', 'agreement', '--agree-levels', '3',
                           '4', '5', '6', '7', '--agree-top', '10'])
            n_first = len(seen)
            X.main([parent, '--batch', '--jobs', '1690-1691', '--rank-by', 'agreement', '--agree-levels', '3', '4',
                    '5', '6', '7', '--agree-top', '10'])            # the same settings: read back
            n_again = len(seen)
            X.main([parent, '--batch', '--jobs', '1690-1691', '--rank-by', 'agreement'])     # without levels: redone
    finally:
        X.run, X.best_finals, X.find_jobs = real
    check('cross --batch: each job cross-checked blind with agreement levels 3-7 among the top 10; the same settings '
          'read back; other settings redone; CROSS_ALL.csv written',
          (code, sorted(seen[:2]), n_first, n_again, len(seen), os.path.exists(os.path.join(parent, 'CROSS_ALL.csv'))),
          (0, [('output1690', 'agreement', [3, 4, 5, 6, 7], 10), ('output1691', 'agreement', [3, 4, 5, 6, 7], 10)],
           2, 2, 4, True))


def cross_agree_levels_check(tmp):
    """cross --agree-levels 3 5 8: the consistent points split by how many
    detectors agree, each level its own file, among a pool of at least the
    largest level (8 of 8: all agree). Where only 3 agree (the others scattered
    around them), a point is in the 3+ file alone; where 5 agree, in 3+ and 5+;
    where all 8 agree, in all three. The main outputs keep the top 5."""
    import contextlib
    import io
    import numpy as np
    import pandas as pd
    import automatch_cross as X
    rng = np.random.default_rng(21)
    cell = 20000.0                                   # 2000 px x 10 m: 20 km cells, 15 x 15 over the scene
    wrong_nw = {'d': -4000.0, 'e': -2000.0, 'f': 2000.0, 'g': 4000.0, 'h': 6000.0}    # only a, b, c right
    wrong_sw = {'f': -2000.0, 'g': 2000.0, 'h': 4000.0}                              # a .. e right

    def cfg(det):
        n = 6000
        E, N = rng.uniform(0, 300000, n), rng.uniform(0, 300000, n)
        dE, dN = 500 + rng.normal(0, 15, n), -300 + rng.normal(0, 15, n)
        west, north = E < 140000, N >= 140000
        dE = dE + np.where(west & north, wrong_nw.get(det, 0.0), 0.0) + np.where(west & ~north, wrong_sw.get(det, 0.0), 0.0)
        return {'channel': 'band3', 'sweep': 'win512_nfauto', 'detector': det, 'matcher': 'm', 'ransac': 'magsac45',
                'points': pd.DataFrame({'E': E, 'N': N, 'dE': dE, 'dN': dN, 'x1-map': E, 'y1-map': N,
                                        'x2-map': E - dE, 'y2-map': N - dN, 'source_file': det})}
    out = os.path.join(tmp, 'agree_levels_job')
    os.makedirs(out, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()) as so:
        res = X.run(out, 5, 3, 25.0, working_crs='EPSG:32644', cfgs=[cfg(d) for d in 'abcdefgh'], cell_px=[2000],
                    final_points=0, agree_levels=[3, 5, 8])['band3']

    def region(k):
        f = os.path.join(out, f'RIVAL_CONSISTENT_band3_2000px_a{k}.csv')
        if not os.path.exists(f):
            return set()
        d = pd.read_csv(f)
        return {('w' if x < 140000 else 'e') + ('n' if y >= 140000 else 's') for x, y in zip(d['In_X'], d['In_Y'])}
    check('cross agree levels: the points where 3+, 5+ and 8+ of 8 detectors agree, each its own file: 3+ '
          'everywhere, 5+ not where only 3 agree, 8+ only where all agree; nested counts; the pool 8, the main '
          'pick still the top 5',
          (res['agree_pool'], res['top_n'], sorted(region(3)), sorted(region(5)), sorted(region(8)),
           res['consistent_points_2000px_a3'] > res['consistent_points_2000px_a5'] > res['consistent_points_2000px_a8'] > 0,
           '8+ of the top 8 agreeing' in so.getvalue()),
          (8, 5, ['en', 'es', 'wn', 'ws'], ['en', 'es', 'ws'], ['en', 'es'], True, True))
    lv = X.level_rows(res)
    check('cross agree levels: a real cross-check as one row per point set (what Filter points writes as '
          'CROSS_LEVELS.csv): the cross-check, the 2000 px consistent points, the 3+, 5+, 8+ of 8 agreeing',
          ([(r['set'], r['cell_px'], r['agree_min'], r['compared']) for r in lv],
           [r['points'] for r in lv[2:]] == [res[f'consistent_points_2000px_a{k}'] for k in (3, 5, 8)]),
          ([('cross', None, 3, 5), ('consistent', 2000, 3, 5), ('agree', 2000, 3, 8), ('agree', 2000, 5, 8),
            ('agree', 2000, 8, 8)], True))
    with contextlib.redirect_stdout(io.StringIO()) as so:
        X.run(out, 5, 3, 25.0, working_crs='EPSG:32644', cfgs=[cfg(d) for d in 'abcdef'], cell_px=[2000],
              final_points=0, agree_levels=[3, 8])
    check('cross agree levels: more agreeing than detectors compared is said, not written',
          ('8+ agreeing: not possible, only 6 detectors compared' in so.getvalue(),
           os.path.exists(os.path.join(out, 'RIVAL_CONSISTENT_band3_2000px_a3.csv'))), (True, True))


def test_cross_levels(tmp):
    """cross on a finished job: an agreement level each (64 and 128 px), a
    consistent set and a final pick from each; the report plots every set."""
    import glob
    import numpy as np
    import pandas as pd
    import automatch_cross as X
    import automatch_report as RP
    rng = np.random.default_rng(9)

    def cfg(det):
        n = 3000
        E, N = rng.uniform(0, 300000, n), rng.uniform(0, 300000, n)
        dE, dN = 500 + rng.normal(0, 15, n), -300 + rng.normal(0, 15, n)
        return {'channel': 'band3', 'sweep': 'win512_nfauto', 'detector': det, 'matcher': 'm', 'ransac': 'magsac45',
                'points': pd.DataFrame({'E': E, 'N': N, 'dE': dE, 'dN': dN, 'x1-map': E, 'y1-map': N,
                                        'x2-map': E - dE, 'y2-map': N - dN, 'source_file': det})}
    out = os.path.join(tmp, 'levels_job')
    os.makedirs(out, exist_ok=True)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        res = X.run(out, 5, 3, 25.0, working_crs='EPSG:32644', cfgs=[cfg(d) for d in 'abcde'], cell_px=[64, 128],
                    final_points=24)
        rows = RP.report(out, quiet=True)
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, 'RIVAL_*.csv')) if '_detail' not in p)
    r = res['band3']
    check('cross levels: 64 and 128 px each give a consistent set, a final pick and a no-distortion (rigid) pick; '
          'the report plots each set',
          ('RIVAL_FINAL_band3_64px.csv' in names, 'RIVAL_FINAL_band3_128px.csv' in names,
           'RIVAL_CONSISTENT_band3_128px.csv' in names and 'RIVAL_FINAL_band3_64px_rigid.csv' in names,
           r['consistent_points_64px'] > 0 < r['consistent_points_128px'],
           len(rows) == len([n for n in names if not n.startswith('RIVAL_CROSS')])),
          (True, True, True, True, True))


def test_consistent_points(tmp):
    """64 px cells (in a 512 px window): a cell counts only where the top
    detectors agree; its best keypoint is kept, with how many agree and their
    spread; the final pick per tile prefers the most agreeing, tightest one."""
    import numpy as np
    import pandas as pd
    import automatch_cross as X
    rng = np.random.default_rng(3)

    def cfg(det, off_fn, n=4000):
        E = rng.uniform(0, 46080, n)                  # 1024 px at 45 m: 16 x 16 cells of 64 px (2880 m)
        N = rng.uniform(0, 46080, n)
        dE, dN = np.array([off_fn(e, nn) for e, nn in zip(E, N)]).T
        dE, dN = dE + rng.normal(0, 15, n), dN + rng.normal(0, 15, n)
        return {'detector': det, 'matcher': 'm', 'ransac': 'magsac45', 'sweep': 'win512',
                'points': pd.DataFrame({'E': E, 'N': N, 'dE': dE, 'dN': dN, 'x1-map': E, 'y1-map': N,
                                        'x2-map': E - dE, 'y2-map': N - dN, 'source_file': det})}
    good = lambda e, n: (500.0, -300.0)
    top = [cfg('a', good), cfg('b', good), cfg('c', good),
           cfg('d', lambda e, n: (500.0, -300.0) if e < 23040 else (4000.0, 2000.0)),    # wrong on the east half
           cfg('e', lambda e, n: (9000.0, 9000.0))]                                        # wrong everywhere
    pts, cells = X.consistent_points(top, 64 * 45.0, 67.5, 3)
    fin, tiles = X.final_grid(pts, (0.0, 0.0, 46080.0, 46080.0), 4, None)
    check('consistent: one best keypoint per 64 px cell where 3+ of the top 5 agree, the agreeing count and their '
          'spread carried; none of the wrong ones; the final pick takes the most agreeing, tightest',
          (180 < len(pts) <= 256, bool((np.hypot(pts['dE'] - 500, pts['dN'] + 300) < 60).all()),
           int(pts['n_agree'].min()) >= 3, bool(pts['agree_spread_m'].notna().all()),
           int(pts.groupby(['_ci', '_cj']).size().max()) if '_ci' in pts.columns else 1,
           len(fin), bool((tiles['point_detectors_agreeing'] >= 3).all())),
          (True, True, True, True, 1, 4, True))


def test_band_banding(tmp):
    """Crispest bands: a band with a strip across the swath (brighter rows,
    HS / HV detector banding) is ranked down, terrain shared by all bands is
    not banding."""
    import contextlib
    import io
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_engine as E
    rng = np.random.default_rng(5)
    h, w, nb = 600, 400, 8
    yy, xx = np.mgrid[0:h, 0:w]
    terrain = 1000 + 200 * np.sin(xx / 7.0) * np.cos(yy / 9.0) + 300 * (yy > 300)      # detail + a coast step
    cube = np.stack([terrain * (1 + 0.05 * k) + rng.normal(0, 3, (h, w)) for k in range(nb)]).astype(np.float32)
    cube[5, 200:260, :] *= 1.12                    # band 6: a 12 % brighter strip across the swath
    p = os.path.join(tmp, 'banded.tif')
    with rasterio.open(p, 'w', driver='GTiff', height=h, width=w, count=nb, dtype='float32', crs='EPSG:32644',
                       transform=from_origin(500000, 2000000, 30, 30)) as d:
        d.write(cube)
    with contextlib.redirect_stdout(io.StringIO()):
        rows = E.band_quality(p)
    by = {r['band']: r for r in rows}
    others = [by[b]['banding_pct'] for b in by if b != 6]
    check('bands: the band with a strip across the swath has the banding and is ranked down; the shared terrain '
          '(a coast step) is not banding',
          (by[6]['banding_pct'] > 5, max(others) < 1.0, by[6]['score'] < 0.5 * min(by[b]['score'] for b in by if b != 6),
           'band6' not in E.pick_bands(rows, 3)), (True, True, True, True))


def test_extract_bands(tmp):
    """A big pixel-interleaved cube: the matched band extracted once into the
    cache (one pass), used instead of the cube, reused while unchanged."""
    import contextlib
    import io
    import types
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    import automatch_job as J
    p = os.path.join(tmp, 'cube.tif')
    a = (np.arange(20 * 64 * 64).reshape(20, 64, 64) % 1000).astype(np.uint16)
    with rasterio.open(p, 'w', driver='GTiff', height=64, width=64, count=20, dtype='uint16', crs='EPSG:32644',
                       transform=from_origin(500000, 2000000, 180, 180), interleave='pixel') as d:
        d.write(a)
    scene = types.SimpleNamespace(raster_path=p, cache_dir=lambda t: os.path.join(t, 'scene'))
    job = {'channels': ['band7'], 'temp_dir': os.path.join(tmp, 'cube_cache')}
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        ext = J.extract_bands(job, scene)
    with rasterio.open(ext['band7'][0]) as s:
        same = bool((s.read(1) == a[6]).all())
    with contextlib.redirect_stdout(io.StringIO()) as buf2:
        J.extract_bands(job, scene)
    check('input: a big pixel-interleaved cube: the matched band extracted once (same values), used by the cloud '
          'step too, reused the next time',
          (same, 'extracting band7' in buf.getvalue(), C.BAND_SOURCES.get((os.path.abspath(p), 7)) == (ext['band7'][0], 1),
           'extracting' in buf2.getvalue()), (True, True, True, False))


def test_interior_and_final(tmp):
    """Featureless interiors (a lake in textured land): matches in its middle
    rejected, on its shore and on land kept. The final pick: one point per
    sub-tile over the whole scene, tiles with nothing (sea) failing. GPU
    routing: the heavy detectors to the larger GPU."""
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloudfilter as CF
    import automatch_cross as X
    import automatch_interior as IM
    import automatch_job as J
    import time as _wd_time
    rng = np.random.default_rng(7)
    n = 600
    img = (1000 + 300 * rng.random((n, n))).astype(np.float32)          # textured land
    yy, xx = np.mgrid[0:n, 0:n]
    lake = (xx - 300) ** 2 + (yy - 300) ** 2 < 120 ** 2
    img[lake] = 200 + rng.normal(0, 2, int(lake.sum()))                 # a lake: flat, sensor noise only
    path = os.path.join(tmp, 'lake.tif')
    with rasterio.open(path, 'w', driver='GTiff', height=n, width=n, count=1, dtype='float32', crs='EPSG:32644',
                       transform=from_origin(500000, 2000000, 30, 30)) as d:
        d.write(img, 1)
    info = IM.interior_mask(path, 1, os.path.join(tmp, 'lake_mask.tif'))
    keep = CF.point_sampler(info['mask'], [1], 0, 'EPSG:32644')
    E = 500000 + 30 * np.array([300.5, 300.5 + 118, 50.5, 300.5 + 100])
    N = 2000000 - 30 * np.array([300.5, 300.5, 50.5, 300.5])
    check('interior: the lake\'s middle rejected; its shore, the land kept (and 20 px inside the shore: inside)',
          keep(E, N).tolist(), [False, True, True, False])
    # final pick: matches on the left fifth only (the rest sea), a 24-tile grid over the scene
    m = 2000
    pe = rng.uniform(0, 100000, m)
    pn = rng.uniform(0, 300000, m)
    pts = pd.DataFrame({'E': pe, 'N': pn, 'dE': 500 + rng.normal(0, 20, m), 'dN': -300 + rng.normal(0, 20, m),
                        'cross_detector': rng.choice(['a', 'b', 'c'], m)})
    pts.loc[::40, 'dE'] += 2000                                        # a few wrong ones
    pts = pts.assign(**{'x1-map': pts['E'], 'y1-map': pts['N'], 'x2-map': pts['E'] - pts['dE'],
                        'y2-map': pts['N'] - pts['dN']})
    fin, tiles = X.final_grid(pts, (0.0, 0.0, 500000.0, 300000.0), 24, None)
    ok = tiles[tiles['status'] == 'ok']
    check('final: one best point per tile with matches, the sea tiles fail with the reason, no wrong point picked',
          (len(tiles) >= 24, len(fin) == len(ok), len(ok) < len(tiles) / 2,
           bool(tiles.loc[tiles['status'] != 'ok', 'status'].str.contains('no agreed matches').all()),
           float((fin['dE'] - 500).abs().max()) < 60), (True, True, True, True, True))
    # GPU routing
    dets = ['imw-xfeat-lg', 'imw-gim-dkm', 'disk', 'imw-lanet-nn', 'imw-rdd-dense', 'loftr']
    mem = {0: 16.0, 1: 20.0}
    share = J.gpu_share(dets, 1024, mem)
    o_big = J.gpu_order(dets, 1024, 1, mem)
    o_small = J.gpu_order(dets, 1024, 0, mem)
    check('gpu: ranked by memory, the least-memory half to the smaller GPU, the rest to the larger; each runs its '
          'own share first and only then takes over the other\'s, from its end',
          (sorted(share[0]), sorted(share[1]), o_small[:3], o_small[3:], o_big[:3], o_big[3:]),
          (['disk', 'imw-lanet-nn', 'imw-xfeat-lg'], ['imw-gim-dkm', 'imw-rdd-dense', 'loftr'],
           ['imw-lanet-nn', 'imw-xfeat-lg', 'disk'], ['loftr', 'imw-rdd-dense', 'imw-gim-dkm'],
           ['imw-gim-dkm', 'imw-rdd-dense', 'loftr'], ['disk', 'imw-xfeat-lg', 'imw-lanet-nn']))
    import subprocess
    gone = subprocess.Popen([sys.executable, '-c', 'pass'])
    gone.wait()
    t0 = _wd_time.time()
    w = subprocess.run([sys.executable, '-c', 'import sys, time; sys.path.insert(0, sys.argv[1]); import automatch_job as J; '
                        'J.start_parent_watchdog(int(sys.argv[2]), 0.2); time.sleep(20)', HERE, str(gone.pid)],
                       capture_output=True, text=True, timeout=60)
    check('gpu worker: ends itself when the run that started it is gone (Stop)',
          (J.process_alive(os.getpid()), J.process_alive(gone.pid), w.returncode, _wd_time.time() - t0 < 15),
          (True, False, 3, True))
    import types
    e0 = types.SimpleNamespace()
    job = J.normalize({'input_path': os.path.join(tmp, 'x.tif'), 'output_dir': os.path.join(tmp, 'gq2'),
                       'detectors': ['sift']})
    J.install_queue(e0, dict(job, _queue=os.path.join(tmp, 'gq2', 'q'), _shard=0, _gpu_mem={'0': 16.0, '1': 20.0}),
                    os.path.join(tmp, 'gq2', 'w'), 'w', 1024, None)
    check('gpu: the larger GPU takes the heaviest first, the smaller the lightest first',
          (o_big[0], o_small[0], e0.CLAIM_HOOK('b1', 'disk_depth'), J.gpu_need_gb('imw-rdd-nn-kt0p2', 2048)),
          ('imw-gim-dkm', 'imw-lanet-nn', True, 16.0))
    heavy = dict(job, detectors=['dedode', 'sift', 'imw-d2net-nn', 'imw-rdd-nn'])     # at 2048 px all above 13.6 GB
    J.install_queue(e0, dict(heavy, _queue=os.path.join(tmp, 'gq2', 'q2'), _shard=0, _gpu_mem={'0': 16.0, '1': 20.0}),
                    os.path.join(tmp, 'gq2', 'w2'), 'w2', 2048, None)
    old_file = J.GPU_PEAKS_FILE
    J.GPU_PEAKS_FILE = os.path.join(tmp, 'gpu_peaks.json')
    try:
        refused = e0.CLAIM_HOOK('b1', 'dedode_L-C4_B-C4')        # heavy by the table: the A4000 still tries it
        taken_over = e0.CLAIM_HOOK('b1', 'imw-rdd-nn-kt0p2')
        J.learn_gpu_oom('imw-minima-loftr', 2048, 16.0)           # ran out of memory on a 16 GB GPU before
        kept_big = e0.CLAIM_HOOK('b1', 'imw-minima-loftr')       # so left to the larger one
        J.learn_gpu_peak('imw-xfeat-lg', 1024, 15.2)
        one = J.gpu_need_gb('imw-xfeat-lg', 1024)
        J.learn_gpu_peak('imw-xfeat-lg', 1024, 3.0)
        J.learn_gpu_peak('imw-xfeat-lg', 1024, 3.3)               # one outlier no longer blocks for good
        learned = J.gpu_need_gb('imw-xfeat-lg', 1024)
        with open(J.GPU_PEAKS_FILE, 'w') as f:                     # the earlier file: largest of allocated and
            json.dump({'imw-minima-roma@1024': 19.8}, f)          # reserved ever seen -- not read any more
        old_ignored = J.gpu_need_gb('imw-minima-roma', 1024)
    finally:
        J.GPU_PEAKS_FILE = old_file
    check('gpu: the smaller GPU tries a detector heavy by the table (no out-of-memory yet); peaks seen '
          'here are learned (the median of the last ones); the earlier file of largest reserved peaks is not read',
          (bool(refused), one, learned, old_ignored), (True, 15.2, 3.3, 5.4))
    J.install_queue(e0, dict(heavy, _queue=os.path.join(tmp, 'gq2', 'q3'), _shard=0, _gpu_mem={'0': 16.0, '1': 20.0}),
                    os.path.join(tmp, 'gq2', 'w3'), 'w3', 1024, None)
    old_file = J.GPU_PEAKS_FILE
    J.GPU_PEAKS_FILE = os.path.join(tmp, 'gpu_peaks2.json')
    try:
        e0.CLAIM_HOOK('b1', 'imw-xfeat-lg')
        e0.UNIT_DONE_HOOK('b1', 'imw-xfeat-lg', {'status': 'failed', 'error': 'RuntimeError: CUDA out of memory.'})
        qd = os.path.join(tmp, 'gq2', 'q3', 'w3')
        back = (os.path.exists(os.path.join(qd, J._unit_name('b1', 'imw-xfeat-lg') + '.handback')),
                os.path.exists(os.path.join(qd, J._unit_name('b1', 'imw-xfeat-lg'))),
                J.oom_on('imw-xfeat-lg', 1024, 16.0), e0.CLAIM_HOOK('b1', 'imw-xfeat-lg'))
    finally:
        J.GPU_PEAKS_FILE = old_file
    check('gpu: out of memory on the smaller GPU: handed back (marked for the larger, claim freed), remembered as '
          'having failed on this GPU size, so not tried here again', back, (True, False, True, False))
    check('gpu: the smaller GPU takes over a heavy detector too; one that ran out of memory on a GPU this size '
          'is left to the larger',
          (bool(taken_over), kept_big), (True, False))


def test_report(tmp):
    """report: shapefile (readable by the reference-index reader), look-vector
    plot and RIVAL's statistics of a job's final points."""
    import csv as _csvr
    import math
    import numpy as np
    import pandas as pd
    import automatch_refs as refs
    import automatch_report as RP
    import automatch_rival as R
    out = os.path.join(tmp, 'report_job')
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(4)
    n = 40
    E = 500000 + rng.uniform(0, 50000, n)
    N = 1600000 + rng.uniform(0, 50000, n)
    dE, dN = 1000.0 + rng.normal(0, 30, n), -500.0 + rng.normal(0, 30, n)
    pts = pd.DataFrame({'x1-map': E, 'y1-map': N, 'x2-map': E - dE, 'y2-map': N - dN})
    csv = os.path.join(out, 'RIVAL_FINAL_band3.csv')
    R.write_rival_csv(pts, 'EPSG:32643', csv)
    R.write_rival_csv(pts.head(5), 'EPSG:32643', os.path.join(out, 'RIVAL_CROSS_band3.csv'))
    rows = RP.report(out, quiet=True)
    shp = os.path.join(out, 'REPORT', 'RIVAL_FINAL_band3.shp')
    import struct
    with open(shp, 'rb') as f:
        head = f.read(100)
        shape_type, xmin = struct.unpack('<i', head[32:36])[0], struct.unpack('<d', head[36:44])[0]
        feats = []
        while True:
            rec = f.read(8)
            if len(rec) < 8:
                break
            _, ln = struct.unpack('>ii', rec)
            feats.append(f.read(ln * 2))
    _, dbf = refs._read_dbf(shp[:-4] + '.dbf')
    st = pd.read_csv(os.path.join(out, 'REPORT', 'REPORT_STATS.csv'))
    rad = np.sort(np.hypot(dE, dN))
    with open(os.path.join(out, 'REPORT', 'RIVAL_FINAL_band3_stats.csv'), encoding='utf-8-sig') as f:
        srows = {r_[0]: r_[1] for r_ in _csvr.reader(f)}
    check('report: FINAL files only; the shapefile holds every point with its errors (Ref - In, as RIVAL now); the '
          'plot and stats are written: CE90 the 90th percentile of the radial errors (the formula beside it), '
          'RIVAL\'s own stats file per CSV',
          (len(rows), (shape_type, len(feats), len(dbf), abs(float(dbf[0]['DX_ERR']) + dE[0]) < 0.01),
           os.path.exists(os.path.join(out, 'REPORT', 'RIVAL_FINAL_band3_vectors.png')),
           int(st['n'].iloc[0]), abs(float(st['mean_dx_m'].iloc[0]) + 1000.0) < 20,
           abs(float(st['ce90_m'].iloc[0]) - rad[int(math.floor(0.9 * (n - 1)))]) < 0.01,
           abs(float(st['ce90_nssda_m'].iloc[0]) - 2.146 * math.sqrt((1000.0 ** 2 + 500.0 ** 2) / 2)) < 60,
           (srows.get('n_points'), abs(float(srows.get('ce90', 0)) - float(st['ce90_m'].iloc[0])) < 0.01,
            'ce90_nssda' in srows, srows.get('source'))),
          (1, (1, n, n, True), True, n, True, True, True, (str(n), True, True, 'RIVAL_FINAL_band3.csv')))
    check('report: --all takes the other RIVAL files too', len(RP.report(out, all_files=True, quiet=True)), 2)
    tcsv = os.path.join(tmp, 'manual_pts.csv')          # written In - Ref, as older RIVAL files: read as Ref - In
    pd.DataFrame({'In_X': [500990.0, 511010.0, 521000.0], 'In_Y': [1599490.0, 1609510.0, 1619500.0],
                  'Ref_X': [500000.0, 510000.0, 520000.0], 'Ref_Y': [1600000.0, 1610000.0, 1620000.0],
                  'DX_Err': [990.0, 1010.0, 1000.0], 'DY_Err': [-510.0, -490.0, -500.0]}).to_csv(tcsv, index=False)
    rows = RP.report(out, quiet=True, truth_csv=tcsv)
    # truth measured per band: each band's file scored against its own manual points
    out2 = os.path.join(tmp, 'report_bands')
    os.makedirs(out2, exist_ok=True)
    for band, (oe, on) in (('band4', (1000.0, -500.0)), ('band5', (-300.0, 700.0))):
        pb = pd.DataFrame({'x1-map': E, 'y1-map': N, 'x2-map': E - (oe + rng.normal(0, 30, n)),
                           'y2-map': N - (on + rng.normal(0, 30, n))})
        R.write_rival_csv(pb, 'EPSG:32643', os.path.join(out2, f'RIVAL_FINAL_{band}.csv'))
        pd.DataFrame({'In_X': [500000.0 + oe - 10, 510000.0 + oe + 10, 520000.0 + oe],
                      'In_Y': [1600000.0 + on - 10, 1610000.0 + on + 10, 1620000.0 + on],
                      'Ref_X': [500000.0, 510000.0, 520000.0], 'Ref_Y': [1600000.0, 1610000.0, 1620000.0],
                      'DX_Err': [oe - 10, oe + 10, oe], 'DY_Err': [on - 10, on + 10, on]}).to_csv(
            os.path.join(tmp, f'pts_{band}.csv'), index=False)
    rb = RP.report(out2, quiet=True, truth_csv=os.path.join(tmp, 'pts_band4.csv'))
    fin = {r['file']: r for r in rb if str(r['file']).startswith('RIVAL_FINAL')}
    check('report: truth measured per band (pts_band4.csv, pts_band5.csv): each band against its own manual points',
          (sorted(r['file'] for r in rb if str(r['file']).startswith('MANUAL')),
           abs(fin['RIVAL_FINAL_band4.csv']['mean_dx_vs_manual_m']) < 20,
           abs(fin['RIVAL_FINAL_band5.csv']['mean_dx_vs_manual_m']) < 20),
          (['MANUAL (pts_band4.csv)', 'MANUAL (pts_band5.csv)'], True, True))
    check('report: the manual points\' statistics as a row, each file\'s difference to them near 0 here',
          (rows[-1]['file'].startswith('MANUAL'), rows[-1]['n'], abs(rows[0]['mean_dx_vs_manual_m']) < 20,
           abs(rows[0]['ce90_vs_manual_m']) < 60), (True, 3, True, True))
    import contextlib
    import io
    other = os.path.join(out, 'test_rival.csv')
    R.write_rival_csv(pts.head(20), 'EPSG:32643', other)
    with open(os.path.join(out, 'REPORT', 'REPORT_STATS.csv'), encoding='utf-8') as f:
        before = f.read()
    with contextlib.redirect_stdout(io.StringIO()):
        code = RP.main([other, '--truth', tcsv])
    so = pd.read_csv(os.path.join(out, 'REPORT', 'REPORT_STATS_test_rival.csv'))
    with open(os.path.join(out, 'REPORT', 'REPORT_STATS.csv'), encoding='utf-8') as f:
        after = f.read()
    check('report: one CSV (another tool\'s) with --truth: its plot and a stats file of its own with the manual '
          'points\' row; the job\'s REPORT_STATS.csv untouched',
          (code, list(so['file']), os.path.exists(os.path.join(out, 'REPORT', 'test_rival_vectors.png')),
           after == before), (0, ['test_rival.csv', 'MANUAL (manual_pts.csv)'], True, True))


def test_pack(tmp):
    """pack: only the references the scene can need, with their index; paths
    rewritten for the server; the bundle runs through the GPU-service entry."""
    import contextlib
    import io
    import synthetic_data as S
    import automatch_pack as P
    import automatch_job as J
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    for ref, want_files in (('L8_ref', {'Meta/index.shp', 'Meta/index.dbf', 'Meta/index.shx'}), ('C1', set())):
        job = J.normalize({'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'),
                           'reference_dir': os.path.join(data, ref), 'output_dir': os.path.join(tmp, 'x'),
                           'channels': ['band1'], 'detectors': ['sift'], 'max_expected_error_m': 10000})
        dest = os.path.join(tmp, f'bundle_{ref}')
        res = P.pack(job, dest, dest, server_weights='/srv/weights')
        got = {os.path.relpath(os.path.join(dp, f), os.path.join(dest, 'reference', ref)).replace(os.sep, '/')
               for dp, _, fs in os.walk(os.path.join(dest, 'reference', ref)) for f in fs}
        n_all = len([f for f in os.listdir(os.path.join(data, ref)) if f.endswith('.tif')])
        check(f'pack {ref}: selected references copied with their footprint source, check OK',
              (want_files <= got, len(res['references']) >= 1, res['check'].get('lost'),
               len([g for g in got if g.endswith('.tif')]) == len(res['references']) <= n_all),
              (True, True, [], True))
        st = json.load(open(os.path.join(dest, 'automatch_settings.json')))
        check(f'pack {ref}: settings point at the server folder',
              (st['input_path'], st['reference_dir'], st['weights_cache_dir']),
              (f'{dest}/input/G1A_SYNTH_L1.tif', f'{dest}/reference/{ref}', '/srv/weights'))
        report = open(os.path.join(dest, 'PACK_REPORT.txt')).read()
        check(f'pack {ref}: only non-default settings written; the report names the code version',
              ('max_num_features' in st, st['detectors'], J.AUTOMATCH_VERSION in report,
               'channels, detectors, max_expected_error_m' in report),
              (False, ['sift'], True, True))
        again = P.pack(job, dest, dest)
        check(f'pack {ref}: a second pack copies nothing again', (again['copied'], again['skipped'] > 0), (0, True))
    sh = open(os.path.join(dest, 'submit_gpuaas.sh')).read()
    check('pack: curl script for env / weights / preflight / run', 'submit_job' in sh and 'mode_$1.json' in sh)
    # NISAR-like: a reference collection per polarisation, no reference_dir
    njob = J.normalize({'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'), 'reference_dir': '',
                        'reference_dir_copol': os.path.join(data, 'C1'),
                        'reference_dir_crosspol': os.path.join(data, 'L8_ref'), 'output_dir': os.path.join(tmp, 'x'),
                        'channels': ['band1'], 'detectors': ['sift'], 'max_expected_error_m': 10000})
    ndest = os.path.join(tmp, 'bundle_pol')
    with contextlib.redirect_stdout(io.StringIO()):
        nres = P.pack(njob, ndest, '/srv/pol')
    nst = json.load(open(os.path.join(ndest, 'automatch_settings.json')))
    ntifs = {d: len([f for _, _, fs in os.walk(os.path.join(ndest, 'reference', d)) for f in fs if f.endswith('.tif')])
             for d in ('C1', 'L8_ref')}
    check('pack: a job with co- and cross-pol reference folders (NISAR) takes both to the server, each under '
          'reference/<its name>, the settings pointing there',
          (nst.get('reference_dir_copol'), nst.get('reference_dir_crosspol'), ntifs['C1'] > 0, ntifs['L8_ref'] > 0,
           nres['check'].get('lost')),
          ('/srv/pol/reference/C1', '/srv/pol/reference/L8_ref', True, True, []))
    # cloud files named by the job go along under extra/ and are pointed at there
    wpt = os.path.join(tmp, 'current.pt')
    open(wpt, 'wb').write(b'0' * 64)
    cjob = J.normalize({'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'), 'reference_dir': os.path.join(data, 'C1'),
                        'output_dir': os.path.join(tmp, 'pack_cloud_out'), 'channels': ['band1'], 'detectors': ['sift'],
                        'max_expected_error_m': 10000, 'cloud_mask': 'on', 'cloud_mask_from': os.path.join(data, 'G1A_SYNTH_L1.tif'),
                        'cloud_vis_clear': [os.path.join(data, 'G1A_SYNTH_L1.tif')], 'cloud_spectf_weights': wpt,
                        'cloud_model_dir': os.path.join(tmp, 'ocm')})
    cdest = os.path.join(tmp, 'bundle_cloud')
    with contextlib.redirect_stdout(io.StringIO()):
        P.pack(cjob, cdest, '/srv/set9')
    cst = json.load(open(os.path.join(cdest, 'automatch_settings.json')))
    tcsv = os.path.join(tmp, 'pack_truth.csv')
    with open(tcsv, 'w') as f:
        f.write('In_X,In_Y,Ref_X,Ref_Y,Row,In_Lon,In_Lat,Ref_Lon,Ref_Lat\n0,0,0,0,1,80.1,23.0,80.0,23.0\n')
    tjob = J.normalize({'input_path': os.path.join(data, 'G1A_SYNTH_L1.tif'), 'reference_dir': os.path.join(data, 'C1'),
                        'output_dir': os.path.join(tmp, 'pack_t_out'), 'channels': ['band1'], 'detectors': ['sift'],
                        'max_expected_error_m': 2000, 'truth_csv': tcsv})
    with contextlib.redirect_stdout(io.StringIO()):
        tres = P.pack(tjob, os.path.join(tmp, 'bundle_truth'), '/srv/set8')
    check('pack: the references are chosen with the limit the truth file gives, as the server run will use',
          any('from the truth file' in n for n in tres.get('notes', [])) or
          'from the truth file' in open(os.path.join(tmp, 'bundle_truth', 'PACK_REPORT.txt')).read(), True)
    check('pack: the cloud files a job names are copied under extra/ and the settings point there; the '
          'OmniCloudMask weights are left to the server',
          (cst.get('cloud_mask_from'), cst.get('cloud_vis_clear'), cst.get('cloud_spectf_weights'),
           os.path.exists(os.path.join(cdest, 'extra', 'cloud_spectf_weights', 'current.pt')),
           os.path.exists(os.path.join(cdest, 'extra', 'cloud_mask_from', 'G1A_SYNTH_L1.tif')),
           cst.get('cloud_model_dir', '')),
          ('/srv/set9/extra/cloud_mask_from/G1A_SYNTH_L1.tif', ['/srv/set9/extra/cloud_vis_clear/G1A_SYNTH_L1.tif'],
           '/srv/set9/extra/cloud_spectf_weights/current.pt', True, True, ''))
    # the Pack dialog's window field (remembered) overriding the job's list must be visible
    jf = os.path.join(tmp, 'pack_windows_job.json')
    with open(jf, 'w') as f:
        json.dump({**{k: v for k, v in job.items() if not str(k).startswith('_')},
                   'window_sizes': [256, 384, 512]}, f)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P.main([jf, '--to', os.path.join(tmp, 'bundle_win'), '--server-dir', os.path.join(tmp, 'bundle_win'),
                '--dry-run', '--set', 'window_sizes=[2048]'])
    out = buf.getvalue()
    check('pack: the report names the window sizes the server will run, and a dialog / --set override of the '
          "job's list", ('window sizes the server will run: 2048 px' in out,
                         'window_sizes for the server: [2048] (the job file has [256, 384, 512]' in out),
          (True, True))
    inputs = again['inputs']
    check('pack: input_path holds only existing files (the service checks each item)',
          all(os.path.exists(p) for m in ('env', 'weights', 'preflight', 'run') for p in inputs[m].split(',')))
    for m in ('preflight', 'env'):
        res = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_gpuaas.py'), 'id',
                              os.path.join(tmp, f'o_{m}'), inputs[m]], capture_output=True, text=True)
        check(f'pack: mode file selects {m}', (res.returncode, os.path.exists(os.path.join(
            tmp, f'o_{m}', {'preflight': 'PREFLIGHT.json', 'env': 'ENVIRONMENT.txt'}[m]))), (0, True))
    pf = json.load(open(os.path.join(tmp, 'o_preflight', 'PREFLIGHT.json')))
    check('pack: the bundle passes preflight through the GPU-service entry', pf['errors'], [])
    # V:\X\Y <-> /maintenance/X/Y : server paths checked through the share
    lf = P.local_for('/maintenance/ICIGDev/GPUPOC/exe/a.py', '/mnt/v/ICIGDev/GPUPOC/input/g1a/set1',
                     '/maintenance/ICIGDev/GPUPOC/input/g1a/set1')
    check('pack: server path mapped to the local share', lf, '/mnt/v/ICIGDev/GPUPOC/exe/a.py')
    d = os.path.join(tmp, 'comp')
    os.makedirs(d, exist_ok=True)
    for n in ('X.tif', 'X.tif.aux.xml', 'X.tfw', 'X_meta.txt', 'X_B5.tif', 'Y.tif', 'X.TIF.ovr', 'XX.tfw'):
        open(os.path.join(d, n), 'w').close()
    check('pack: companions of a raster (aux, world file, sidecar; not other rasters)',
          sorted(os.path.basename(c) for c in P.companions(os.path.join(d, 'X.tif'))),
          ['X.TIF.ovr', 'X.tfw', 'X.tif.aux.xml', 'X_meta.txt'])


def test_e2e(tmp):
    import synthetic_data as S
    import automatch_rival as AR
    dE, dN = 4013.0, -2487.0
    data = S.make_all(os.path.join(tmp, 'synth'), dE, dN)
    for ref in ('C1', 'L8_ref'):
        out = os.path.join(tmp, f'out_{ref}')
        rc = _run_job({'input_path': data['input'], 'reference_dir': data[ref], 'output_dir': out,
                       'channels': ['band1'], 'detectors': ['sift'], 'window_sizes': [1024],
                       'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False}, tmp)
        check(f'{ref}: job exit code', rc, 0)
        best = os.path.join(out, 'RIVAL_BEST_G1A_SYNTH_L1_band1.csv')
        check(f'{ref}: RIVAL_BEST written', os.path.exists(best))
        if not os.path.exists(best):
            continue
        with open(best, encoding='utf-8-sig') as f:
            check(f'{ref}: header', next(csv.reader(f)), AR.RIVAL_HEADER)
        pts = AR.read_rival_csv(best)
        mdx, mdy = float((pts.ix - pts.rx).mean()), float((pts.iy - pts.ry).mean())
        print(f'      {ref}: {len(pts)} points, mean dE {mdx:.1f} m (true {dE}), dN {mdy:.1f} m (true {dN})')
        check(f'{ref}: dE within half a pixel', abs(mdx - dE) < 10.0)
        check(f'{ref}: dN within half a pixel', abs(mdy - dN) < 10.0)
    # as on a GPU that cannot hold 1024 px: every window matched in 512 px tiles
    out = os.path.join(tmp, 'out_C1_tiles')
    rc = _run_job({'input_path': data['input'], 'reference_dir': data['C1'], 'output_dir': out,
                   'channels': ['band1'], 'detectors': ['sift'], 'window_sizes': [1024], 'gpu_window_px': 512,
                   'max_expected_error_m': 10000, 'smnn_thresholds': [0.95], 'use_amp': False}, tmp)
    best = os.path.join(out, 'RIVAL_BEST_G1A_SYNTH_L1_band1.csv')
    got = None
    if rc == 0 and os.path.exists(best):
        import pandas as pd
        pts = AR.read_rival_csv(best)
        man = pd.read_csv(os.path.join(out, 'RUN_MANIFEST.csv'))
        got = (abs(float((pts.ix - pts.rx).mean()) - dE) < 10.0, abs(float((pts.iy - pts.ry).mean()) - dN) < 10.0,
               int(man['gpu_window_px'].iloc[0]))
    check('C1 in 512 px tiles: dE, dN within half a pixel; manifest records the GPU window', got, (True, True, 512))


def test_nisar_h5(tmp):
    """NISAR L-band GSLC: compound complex, NaN fill, boundingPolygon, no .met."""
    import numpy as np
    import rasterio
    import synthetic_data as S
    import automatch_engine as E
    world, wtf = S._world()
    h5 = S.make_nisar_h5(tmp, world, wtf)
    sc = E.InputScene(os.path.dirname(h5), E.PipelineConfig())
    check('NISAR: detected', sc.kind, 'nisar')
    check('NISAR: L-band grid found', (sc.info['band'], sc.info['product']), ('LSAR', 'GSLC'))
    check('NISAR: channels', sc.channels, ['HH'])
    check('NISAR: working CRS from projection', sc.working_crs, 'EPSG:32644')
    path, band = sc.channel_raster('HH', os.path.join(tmp, 'cache'))
    with rasterio.open(path) as src:
        a = src.read(1)
        check('NISAR: amplitude finite, fill -> 0', bool(np.isfinite(a).all() and (a == 0).any() and a.max() > 0))
        import h5py
        with h5py.File(h5, 'r') as f:
            x0 = float(f['science/LSAR/GSLC/grids/frequencyA/xCoordinates'][0])
            y0 = float(f['science/LSAR/GSLC/grids/frequencyA/yCoordinates'][0])
        check('NISAR: pixel-centre coords -> corner origin',
              (round(src.transform.c - (x0 - 10.0), 6), round(src.transform.f - (y0 + 10.0), 6)), (0.0, 0.0))
    foot, src = sc.footprint_lonlat(path, band)
    check('NISAR: footprint from boundingPolygon (no .met)', src, 'h5-boundingPolygon')


def detplots_check(tmp):
    """The methods close to the manual points, their agreed points detector by detector (no rigid field, no thinning)."""
    import numpy as _np
    import pandas as _pd
    from pyproj import Transformer
    import automatch_cross as X
    import automatch_detplots as DP
    jd = os.path.join(tmp, 'detplots_job')
    os.makedirs(jd, exist_ok=True)
    _pd.DataFrame([{'working_crs': 'EPSG:32643'}]).to_csv(os.path.join(jd, 'RUN_MANIFEST.csv'), index=False)
    rng = _np.random.default_rng(3)

    def field(E, N):                                       # distortion changing across the scene
        return 1000.0 + 0.03 * (E - 500000), -400.0 + 0.02 * (N - 1600000)
    to_ll = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True)
    tE, tN = rng.uniform(500000, 520000, 12), rng.uniform(1600000, 1620000, 12)
    dE, dN = field(tE, tN)
    ilo, ila = to_ll.transform(tE, tN)
    rlo, rla = to_ll.transform(tE - dE, tN - dN)
    tcsv = os.path.join(jd, 'manual.csv')
    _pd.DataFrame({'In_X': tE, 'In_Y': tN, 'Ref_X': tE - dE, 'Ref_Y': tN - dN, 'DX_Err': dE, 'DY_Err': dN,
                   'Row': range(1, 13), 'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo, 'Ref_Lat': rla}).to_csv(
        tcsv, index=False)
    json.dump({'target_resolution': 10.0, 'truth_csv': tcsv, 'cross_cell_px': [64]},
              open(os.path.join(jd, 'job_used.json'), 'w'))
    rk = [('disk_depth', 'lgm', 40.0, 12), ('dog_hardnet', 'ada', 50.0, 12), ('sift', 'mnn', 55.0, 11),
          ('keynet', 'lgm', 400.0, 12), ('gftt', 'smnn', 30.0, 3)]
    _pd.DataFrame([dict(rank=i + 1, channel='band3', sweep='win1024_nfauto', detector=d, matcher=m,
                        ransac='magsac20', truth_rmse_m=r, truth_reached=n, truth_total=12)
                   for i, (d, m, r, n) in enumerate(rk)]).to_csv(os.path.join(jd, 'TRUTH_RANKING.csv'), index=False)

    def pts(off_region=False):
        E, N = rng.uniform(500000, 520000, 3000), rng.uniform(1600000, 1620000, 3000)
        de, dn = field(E, N)
        de, dn = de + rng.normal(0, 4, 3000), dn + rng.normal(0, 4, 3000)
        if off_region:                                    # this method wrong in the east
            de = _np.where(E > 515000, de + 600.0, de)
        return _pd.DataFrame({'E': E, 'N': N, 'dE': de, 'dN': dn, 'x1-map': E, 'y1-map': N,
                              'x2-map': E - de, 'y2-map': N - dn})
    fake = [dict(channel='band3', sweep='win1024_nfauto', detector=d, matcher=m, ransac='magsac20',
                 points=pts(d == 'sift')) for d, m in (('disk_depth', 'lgm'), ('dog_hardnet', 'ada'), ('sift', 'mnn'))]
    orig = X._configs
    X._configs = lambda d, only=None, **k: [c for c in fake if only is None or
                                             (c['channel'], c['sweep'], c['detector'], c['matcher'], c['ransac']) in only]
    try:
        r = DP.run(jd, tcsv, quiet=True)
    finally:
        X._configs = orig
    m = {x['detector']: x for x in r['methods']}
    check('detector plots: the methods close to the manual points (within 1.5 x the best, reaching half the truth '
          'points), their agreed points kept whatever the distortion across the scene, a method\'s wrong area '
          'left out; one look-vector plot each and all together',
          (sorted(m), m['sift']['points_agreed'] < 0.8 * m['sift']['points_all'],
           m['disk_depth']['points_agreed'] > 0.9 * m['disk_depth']['points_all'],
           all(os.path.exists(x['plot']) for x in r['methods']),
           os.path.exists(os.path.join(jd, 'DETECTOR_PLOTS', 'ALL_AGREED_vectors.png')),
           float(m['disk_depth']['truth_rmse_agreed_m']) < 30),
          (['disk_depth', 'dog_hardnet', 'sift'], True, True, True, True, True))


def window_skip_check(cfg):
    """Windows mostly on water / featureless ground are not matched."""
    import numpy as _np
    import rasterio as _rio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    import automatch_engine as E
    m = E.build_detector('sift', cfg, {})
    m.config.window_size = 256
    a = _np.full((1024, 1024), 100, _np.uint16)
    with MemoryFile() as mf:
        with mf.open(driver='GTiff', height=1024, width=1024, count=1, dtype='uint16', crs='EPSG:32643',
                     transform=from_origin(500000, 1700000, 10, 10), nodata=0) as d:
            d.write(a, 1)
        with mf.open() as src:
            old = (E.WINDOW_SKIP, E.WINDOW_SKIP_SHARE)
            try:
                E.WINDOW_SKIP = lambda e, n: _np.asarray(e) >= 500000 + 0.6 * 10240   # west 60 %: water
                E.WINDOW_SKIP_SHARE = 0.9
                on = m._determine_window_strategy(src, src)['windows']
                E.WINDOW_SKIP_SHARE = 0.0
                off = m._determine_window_strategy(src, src)['windows']
            finally:
                E.WINDOW_SKIP, E.WINDOW_SKIP_SHARE = old
    cols_on = sorted({w[1] for w in on})
    check('windows: those 90 % or more on water / featureless ground are not matched (0: all matched)',
          (len(off), len(on), cols_on), (16, 8, [512, 768]))


def lightglue_weights_check():
    """gcp_train's exported LightGlue (and its conditioning) loaded into kornia's matcher."""
    import tempfile
    import torch as _th
    import kornia.feature as KF
    import automatch_engine as E
    try:
        m0 = KF.LightGlueMatcher(feature_name='sift').eval()
    except Exception as e:                       # no cached weights offline
        print(f'SKIP  LightGlue weights: {type(e).__name__}: {e}')
        return
    d = tempfile.mkdtemp()
    sd = {k: v.clone() for k, v in m0.matcher.state_dict().items()}
    k0 = next(k for k in sd if k.endswith('weight') and sd[k].dim() == 2)
    sd[k0] = sd[k0] + 0.5                                     # 'fine-tuned'
    wpath = os.path.join(d, 'g1a_mv_lightglue.pth')
    _th.save(sd, wpath)
    dim = 128
    mods = ['visible', 'nir', 'swir', 'mwir', 'lwir', 'sar']
    cond = {'modality.weight': _th.zeros(len(mods), 2 * dim), 'resolution.0.weight': _th.zeros(32, 1),
            'resolution.0.bias': _th.zeros(32), 'resolution.2.weight': _th.zeros(2 * dim, 32),
            'resolution.2.bias': _th.zeros(2 * dim)}
    cond['modality.weight'][mods.index('nir'), :dim] = 0.5    # nir view: g = 0.5 -> descriptors x 1.5
    _th.save(cond, os.path.join(d, 'g1a_mv_lightglue_condition.pth'))
    json.dump({'condition': {'modalities': mods}}, open(os.path.join(d, 'g1a_mv_lightglue.json'), 'w'))
    E.LIGHTGLUE_WEIGHTS = {'g1a_mv': {'feature': 'sift', 'weights': wpath, 'modality': ['nir', 'visible'],
                                      'px_m': 10.0}}
    m1 = KF.LightGlueMatcher(feature_name='sift').eval()
    E.load_lightglue_weights(m1, 'g1a_mv', 'sift', 'cpu')
    desc = _th.ones(4, dim)
    try:
        E.load_lightglue_weights(KF.LightGlueMatcher(feature_name='sift').eval(), 'g1a_mv', 'disk', 'cpu')
        wrong = False
    except ValueError:
        wrong = True
    E.LIGHTGLUE_WEIGHTS = {}
    check('LightGlue weights: the fine-tuned matcher replaces the official one, its conditioning is applied per '
          'view (input nir, reference visible), weights for other features refused',
          (bool(_th.allclose(m1.matcher.state_dict()[k0], sd[k0])), float(m1._gcp_condition(desc, 0)[0, 0]),
           float(m1._gcp_condition(desc, 1)[0, 0]), wrong), (True, 1.5, 1.0, True))


def test_detector_params():
    import automatch_engine as E
    cfg = E.PipelineConfig(smnn_thresholds=[0.9, 0.95])
    names = lambda d, p=None: [m.get_filename_prefix() for m in E.build_variants(d, cfg, p)]
    check('params: sift rootsift on/off -> 2 named variants', names('sift', {'rootsift': [True, False]}),
          ['sift', 'sift-rs0'])
    check('params: dedode weights in the prefix',
          names('dedode', {'detector_weights': ['L-C4-v2', 'L-C4'], 'descriptor_weights': ['B-upright']}),
          ['dedode_L-C4-v2_B-upright', 'dedode_L-C4_B-upright'])
    check('params: non-default single value is named', names('aliked', {'detection_threshold': 0.3}),
          ['aliked_aliked-n16-dt0p3'])
    check('params: legacy disk_epipolar name', names('disk_epipolar'), ['disk_epipolar'])
    check('params: AdaLAM offered for every sparse kornia detector',
          {d: 'ada' in E.KORNIA_MATCHERS[d] for d in ('sift', 'disk', 'dedode', 'aliked', 'xfeat', 'keynet')},
          {d: True for d in ('sift', 'disk', 'dedode', 'aliked', 'xfeat', 'keynet')})
    check('params: AdaLAM defaults are kornia\'s', (cfg.adalam_search_expansion, cfg.adalam_ransac_iters,
                                                   cfg.adalam_min_confidence), (4, 128, 200))
    check('params: DeDoDe LightGlue weights follow the descriptor',
          [E.build_detector('dedode', cfg, {'descriptor_weights': [w]})._lightglue_feature_name()
           for w in ('B-upright', 'G-C4')], ['dedodeb', 'dedodeg'])
    m = E.build_detector('disk', cfg, {'lgm.filter_threshold': [0.1, 0.2], 'ada.search_expansion': [4, 2]})
    runs = [(n, m._matcher_param_str(n, p)) for n, p in m.matcher_runs()]
    check('params: matcher values add passes, not variants', runs,
          [('smnn', '0.9'), ('smnn', '0.95'), ('lgm', ''), ('lgm', 'lf0p2'), ('ada', ''), ('ada', 'as2')])
    mw = E.build_detector('disk', cfg, {'lgm.weights': ['official', 'g1a_mv']})
    check('params: fine-tuned LightGlue weights run as a pass beside the official ones',
          [(n, mw._matcher_param_str(n, p)) for n, p in mw.matcher_runs() if n == 'lgm'],
          [('lgm', ''), ('lgm', 'lwtg1amv')])
    lightglue_weights_check()
    window_skip_check(cfg)
    import tempfile as _tf
    detplots_check(_tf.mkdtemp())
    check('params: run count (variants, passes in total)',
          E.count_runs('disk', {'checkpoint': ['depth', 'epipolar'], 'lgm.filter_threshold': [0.1, 0.2]},
                       ['smnn', 'lgm'], 2), (2, 8))
    check('params: a matcher a variant cannot run is not counted (lgm: DoG-HardNet only)',
          E.count_runs('dog', {'descriptor': ['hardnet', 'sosnet']}, ['smnn', 'lgm'], 1), (2, 3))
    check('params: new kornia detectors and names',
          (names('dog', {'descriptor': ['hardnet', 'sosnet'], 'affnet': [True]}),
           names('keynet', {'affnet': [False]}), names('gftt'), names('hessian')),
          (['dog_hardnet-aff1', 'dog_sosnet-aff1'], ['keynet-aff0'], ['gftt'], ['hessian']))
    check('params: LightGlue for SIFT, KeyNet and DoG-HardNet (not DoG-SOSNet)',
          [('lgm' in E.build_detector(d, cfg, p).get_available_matchers(),
            E.build_detector(d, cfg, p)._lightglue_feature_name())
           for d, p in (('sift', {}), ('keynet', {}), ('dog', {}), ('dog', {'affnet': [True]}))]
          + ['lgm' in E.build_detector('dog', cfg, {'descriptor': ['sosnet']}).get_available_matchers()],
          [(True, 'sift'), (True, 'keynet_affnet_hardnet'), (True, 'doghardnet'),
           (True, 'dog_affnet_hardnet'), False])
    check('params: default matchers unchanged by the optional ones',
          (E.build_detector('sift', cfg).selected_matchers(), E.OPTIONAL_MATCHERS['sift']),
          (['smnn', 'lgm', 'ada'], ['mnn', 'snn', 'nn', 'fginn']))
    opt = E.build_detector('sift', E.PipelineConfig(smnn_thresholds=[0.9], detector_matchers={
        'sift': ['smnn', 'snn', 'fginn', 'mnn']}), {'snn.th': [0.7, 0.8]})
    runs = [(n, opt._matcher_param_str(n, p)) for n, p in opt.matcher_runs()]
    check('params: optional matchers run when selected, with their parameter passes', runs,
          [('smnn', '0.9'), ('mnn', ''), ('snn', 'sn0p7'), ('snn', ''), ('fginn', '')])
    r = P0 = E.MatchStatistics._parse_filename('dog_sosnet-aff1_band1_toC1_pair001_scan0_pix0_snn_sn0p7'
                                               '_aff_magsac_20_0.99_.csv')
    check('params: new names parse', (r['detector'], r['disk_mode'], r['match_method']),
          ('dog', 'sosnet-aff1', 'snn_sn0p7'))
    cat = {d['name']: d for d in E.available_detectors()}
    check('params: catalogue lists defaults and optional matchers',
          (cat['sift']['default_matchers'], cat['sift']['matchers'][-4:], cat['loftr']['matchers']),
          (['smnn', 'lgm', 'ada'], ['mnn', 'snn', 'nn', 'fginn'], ['loftr_internal']))
    for bad, why in ((('sift', {'rootsift': ['maybe']}), 'bad bool'),
                     (('dedode', {'detector_weights': ['L-X']}), 'bad choice'),
                     (('sift', {'nope': [1]}), 'unknown name'),
                     (('aliked', {'nms_radius': [2.5]}), 'non-integer')):
        try:
            E.expand_variants(*bad)
            check(f'params: {why} rejected', False)
        except ValueError:
            check(f'params: {why} rejected', True)
    P = E.MatchStatistics._parse_filename
    check('params: variant name parses', P('sift-rs0_band1_toC1_pair001_scan0_pix0_smnn_0.95_aff_magsac_20_0.99_.csv')
          ['detector'], 'sift-rs0')
    r = P('disk_depth_band1_toC1_pair001_scan0_pix0_lgm_lf0p2_aff_magsac_20_0.99_.csv')
    check('params: matcher variant parses', (r['detector'], r['disk_mode'], r['match_method']),
          ('disk', 'depth', 'lgm_lf0p2'))


def test_distortion_helpers():
    """Chip consistency on an error field shaped like the manual RIVAL points
    (6.8 % east-west scale + curvature over ~280 x 540 km) and the coarse
    field interpolation."""
    import numpy as np
    import automatch_engine as E
    C = E.ChipConsensusSelector
    X, Y = np.meshgrid(np.linspace(-150e3, 130e3, 5), np.linspace(-270e3, 268e3, 5))
    X, Y = X.ravel(), Y.ravel()
    u, v = X / 140e3, Y / 270e3
    dE = 27000 + 0.068 * X + 12000 * v ** 2 * (u + 1) / 2
    dN = 6400 + 0.0024 * Y + 1200 * v ** 2
    rng = np.random.default_rng(1)
    a, c = dN + rng.normal(0, 30, 25), dE + rng.normal(0, 30, 25)
    a[7] += 6000
    c[18] -= 9000
    keep, _, _, deg, _ = C._surface_keep(X, Y, a, c, tol=150.0)
    check('surface: every good chip kept, both wrong chips rejected',
          (int(keep.sum()), bool(keep[7]), bool(keep[18])), (23, False, False))
    a2, c2 = 6400 + 0.0024 * Y + rng.normal(0, 30, 25), 27000 + 0.068 * X + rng.normal(0, 30, 25)
    a2[3] += 5000
    keep2, _, _, deg2, _ = C._surface_keep(X, Y, a2, c2, tol=150.0)
    check('surface auto: a trend across the scene (low on one side, high on the other) is a plane; higher degrees '
          'only where a plane cannot follow (the curved field above)',
          (deg2, bool(keep2[3]), int(keep2.sum()), deg != 'affine'), ('affine', False, 24, True))
    for forced in ('affine', 'bilinear', 'quadratic'):
        keep, *_ = C._surface_keep(X, Y, a, c, tol=150.0, degree=forced)
        check(f'surface ({forced}, cannot fit the curvature): wrong chips still rejected',
              (bool(keep[7]), bool(keep[18])), (False, False))
    am, cm = C._mode_center(a, 50), C._mode_center(c, 50)
    check('constant rule on a varying field keeps almost nothing',
          int(((abs(a - am) <= 150) & (abs(c - cm) <= 150)).sum()) <= 2)
    f = {'x0': 0.0, 'y1': 100.0, 'cw': 50.0, 'ch': 50.0, 'nx': 2, 'ny': 2,
         'dx': [[0.0, 100.0], [0.0, 100.0]], 'dy': [[10.0, 10.0], [30.0, 30.0]]}
    check('field: bilinear between cell centres', E.field_offset(f, 50.0, 50.0), (50.0, 20.0))
    check('field: constant beyond the outer centres', E.field_offset(f, -500.0, 500.0), (0.0, 10.0))


def test_weights_and_failfast(tmp):
    """The user's log: a torch-hub folder pointed elsewhere made kornia miss
    weights it already had and retry a download in every window. Weights must
    be found in kornia's default folder; a model that cannot be loaded must
    fail once, fast, and not be retried."""
    import torch as th
    import automatch_engine as E
    cfg = E.PipelineConfig(num_features=500, use_amp=False)
    default_ckpt = os.path.join(E._default_hub_dir(), 'checkpoints', 'depth-save.pth')
    old = th.hub.get_dir()
    empty = os.path.join(tmp, 'empty_hub')
    os.makedirs(os.path.join(empty, 'checkpoints'), exist_ok=True)
    calls = []
    orig = E._ORIG_LOAD_STATE_DICT
    default_hub = E._default_hub_dir

    def offline(url, *a, **k):  # no network: every download fails
        calls.append(url)
        raise OSError(f'offline: {url}')
    try:
        th.hub.set_dir(empty)
        E._ORIG_LOAD_STATE_DICT = offline
        if os.path.exists(default_ckpt):
            m = E.build_detector('disk', cfg)
            try:
                m.warmup()
                check('weights: kornia default folder used when the hub folder points elsewhere',
                      not calls and m.disk is not None)
            finally:
                m.unload_model()
        else:
            print('SKIP  weights: DISK depth weights not in the default folder here')
        E.FAILED_MODELS.clear()
        # from here on the default folder is not searched either, so the
        # weights count as missing whatever this machine has cached
        E._default_hub_dir = lambda: empty
        m = E.build_detector('loftr', cfg, {'pretrained': ['indoor_new']})
        n_before = len(calls)
        try:
            m.warmup()
            check('fail-fast: missing weights raise ModelLoadError', False)
        except E.ModelLoadError as e:
            check('fail-fast: missing weights raise ModelLoadError', True)
            check('fail-fast: message names the folders searched', 'Looked for its weights in' in str(e))
        n_first = len(calls)
        m2 = E.build_detector('loftr', cfg, {'pretrained': ['indoor_new']})
        try:
            m2.warmup()
        except E.ModelLoadError:
            pass
        # kornia >= 0.9 tries its mirrors in turn: one round of them, then never again
        check('fail-fast: download tried once for the whole job, not per window',
              (n_first - n_before >= 1, len(calls) - n_first), (True, 0))
    finally:
        E._ORIG_LOAD_STATE_DICT = orig
        E._default_hub_dir = default_hub
        th.hub.set_dir(old)
        E.FAILED_MODELS.clear()

    ests = {1: {'method': 'failed', 'dx': 0.0, 'dy': 0.0},
            2: {'method': 'matcher@60m', 'dx': 1000.0, 'dy': 2000.0, 'field': None},
            3: {'method': 'matcher@60m', 'dx': 9000.0, 'dy': 9000.0, 'field': None}}
    pairs = [{'pair_id': 1, 'bounds': [0, 0, 10, 10]}, {'pair_id': 2, 'bounds': [10, 0, 20, 10]},
             {'pair_id': 3, 'bounds': [500, 500, 510, 510]}]
    E.AutoMatchPipeline._borrow_failed_offsets(pairs, ests)
    check('coarse: failed pair borrows the nearest pair\'s offset',
          (ests[1]['method'], ests[1]['dx'], ests[1]['dy'], ests[1]['margin_scale']),
          ('from-pair-2', 1000.0, 2000.0, 2.0))


def test_gui_cross():
    """Benchmark & cross-check is one tool: the dialog builds one command with
    the cross-check settings; the results show a Cross-check tab."""
    try:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import DPQED_automatch as G
    except Exception as e:
        print(f'SKIP  GUI cross ({type(e).__name__}: {e})')
        return
    app = G.QtWidgets.QApplication.instance() or G.QtWidgets.QApplication([])
    w = G.AutoMatchWindow()
    fmt = G.QtCore.QSettings.IniFormat if G.QT_API == 'PyQt5' else G.QtCore.QSettings.Format.IniFormat
    w.settings = G.QtCore.QSettings(os.path.join(tempfile.mkdtemp(), 'cross.ini'), fmt)
    try:
        check('gui: one button for benchmark and cross-check, no separate cross-check button',
              (w.btn_benchmark.text().replace('&&', '&'), hasattr(w, 'btn_cross_check')), ('Benchmark & cross-check…', False))
        dlg = w.bench_dialog(run=False)
        dlg.folder.setText(tempfile.mkdtemp())
        dlg.out.setText(os.path.join(tempfile.mkdtemp(), 'bench_results'))
        dlg.top.setValue(4)
        dlg.keep.setValue(2)
        a = dlg.args()
        check('gui: the cross-check settings go into the benchmark command',
              (a[0], a[a.index('--top') + 1], a[a.index('--keep') + 1], '--no-cross' in a), ('bench', '4', '2', False))
        dlg.cross_on.setChecked(False)
        check('gui: cross-check can be switched off', ('--no-cross' in dlg.args(), dlg.top.isEnabled()), (True, False))
        check('gui: match accuracy off by default', ('--accuracy' in dlg.args(), dlg.subcell.isEnabled()), (False, False))
        dlg.accuracy.setChecked(True)
        dlg.subcell.setText('256, 512')
        a = dlg.args()
        check('gui: match accuracy with 256 and 512 px sub-cells goes into the benchmark command',
              ('--accuracy' in a, a[a.index('--subcell-px') + 1:a.index('--subcell-px') + 3],
               a[a.index('--subcell-keep') + 1]), (True, ['256', '512'], '10'))
    finally:
        w.close()


def test_presets(tmp):
    """Sensor presets: every key is a job setting, the paths and the few
    choices of the run window go in, the presets file overrides per sensor."""
    import automatch_job as J
    import automatch_presets as P
    pre = P.load('')
    bad = {s: J.unknown_keys({k: v for k, v in p.items() if k not in P.INFO_KEYS}) for s, p in pre.items()}
    check('presets: MV / HV / HS / ML (+ C3), every key a job setting', (sorted(pre), [v for v in bad.values() if v]),
          (['C3', 'HS', 'HV', 'ML', 'MV'], []))
    job, note = P.job_for('HS', '/d/G1A_HS_x.tif', '/ref', '/out', '/t/pts_band28.csv', presets=pre)
    n = J.normalize(job)
    check('presets: an HS job: its detectors and window, truth decides range and band, all GPUs, cross-check 3 of 10',
          (n['detectors'][:2], n['window_sizes'], n['max_error_from_truth'], n['channels_from_truth'], n['device'],
           n['cross_top_n'], n['cross_min_agree'], 'note' in job, bool(note), 'top_n' in job),
          (P.SENSORS['HS']['detectors'][:2], [512], True, True, 'all', 10, 3, False, True, False))
    j3, _ = P.job_for('HS', '/d/G1A_HS_x.tif', '/ref', '/out', '/t/pts_band28.csv', presets=pre, top_n=3, agree=2)
    jf, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', '/t/pts_band4.csv', presets=pre, mode='fastest')
    ja, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', '/t/pts_band4.csv', presets=pre, mode='fast')
    jm, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', '/t/pts_band4.csv', presets=pre, mode='medium')
    js, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', '/t/pts_band4.csv', presets=pre, mode='slow')
    jo, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', '/t/pts_band4.csv', presets=pre, mode='most accurate')
    check('presets: four tiers are prefixes of one ranked list (5 / 10 / 20 / 30), the same RANSAC and sub-cells; '
          'the earlier names still work',
          (len(jf['detectors']), len(ja['detectors']), len(jm['detectors']), len(js['detectors']),
           ja['detectors'][:5] == jf['detectors'], js['detectors'][:20] == jm['detectors'],
           jf['ransac_methods'] == js['ransac_methods'], jf['subcell_px'] == js['subcell_px'],
           (jf['cross_min_agree'], ja['cross_min_agree'], jm['cross_min_agree']), jo['detectors'] == jm['detectors'],
           list(P.MODES)),
          (5, 10, 20, min(30, len(P.SENSORS['MV']['detectors'])), True, True, True, True, (3, 3, 3), True,
           ['fastest', 'fast', 'medium', 'slow']))
    check('presets: the cross-check compares the top 10 of those run (fastest: its 5), 3 agreeing (3 of 10 beat '
          '3 of the top 5 over 98 truth jobs); agreement cells HS 12 and 24 px, MV 24 and 48, HV and ML 12 and 24, C3 64 and 128',
          ((jf['cross_top_n'], ja['cross_top_n'], jm['cross_top_n'], js['cross_top_n']), js['cross_min_agree'],
           job['cross_cell_px'], jf['cross_cell_px'], pre['HV']['cross_cell_px'], pre['ML']['cross_cell_px'],
           pre['C3']['cross_cell_px']),
          ((5, 10, 10, 10), 3, [12, 24], [24, 48], [12, 24], [12, 24], [64, 128]))
    import json as _json
    old_file = os.path.join(tmp, 'presets_before.json')
    with open(old_file, 'w', encoding='utf-8') as f:
        _json.dump({'_version': '2026-12-21c', 'HS': {'cross_cell_px': [64, 128], 'cross_max_points': 300}}, f)
    cur_file = os.path.join(tmp, 'presets_now.json')
    with open(cur_file, 'w', encoding='utf-8') as f:
        _json.dump({'_version': P.PRESETS_VERSION, 'HS': {'cross_cell_px': [16, 32]}}, f)
    old_pre, note_old = P.load(old_file), P.LOAD_NOTE
    cur_pre = P.load(cur_file)
    P.load('')
    check('presets file written before the new defaults: it takes HS\'s 12 and 24 px cells (said), keeps its other '
          'settings; a file written now keeps its own cells',
          (old_pre['HS']['cross_cell_px'], old_pre['HS']['cross_max_points'], 'agreement cells' in note_old,
           cur_pre['HS']['cross_cell_px']),
          ([12, 24], 300, True, [16, 32]))
    import pandas as _pd
    cs = os.path.join(tmp, 'auto_cs')
    os.makedirs(cs, exist_ok=True)
    picks = []
    for share in (0.9, 0.6, 0.2):
        _pd.DataFrame([{'rigid_share_64px': 0.1, 'rigid_share_128px': share}]).to_csv(
            os.path.join(cs, 'CROSS_SUMMARY.csv'), index=False)
        picks.append(P.auto_next(P.rigid_share(cs))[0])
    check('presets auto: by the rigid share (the coarsest level): stop / fast / medium',
          (picks, P.auto_next(None)[0]), ([None, 'fast', 'medium'], 'fast'))
    jb, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', '/t/pts_band4.csv', presets=pre, mode='fast')
    nb = J.normalize(jb)
    check('presets: each detector runs only its best method for the sensor (matcher and variant), not every matcher',
          (nb['matchers'].get('disk'), nb['detector_params'].get('disk'), set(nb['matchers']) <= set(nb['detectors'])),
          (['smnn'], {'checkpoint': ['epipolar']}, True))
    import automatch_cross as _Cx
    _cf = [dict(channel='band3', sweep='w', detector=d, matcher='m', ransac='r') for d in
           ('disk_depth', 'disk_epipolar', 'sift')]
    _rk = _pd.DataFrame([dict(c, rank=i + 1) for i, c in enumerate(_cf)])
    tops, _ = _Cx.pick_top(_cf, 2, 1.0, 1.0, _rk)
    check('cross-check: the top N are N detector families (disk_depth and disk_epipolar are one)',
          [c['detector'] for c in tops], ['disk_depth', 'sift'])
    # resume across tiers / auto steps: a detector's result is its own, whatever else the run has
    base = J.normalize({'input_path': '/d/x.tif', 'reference_dir': '/r', 'output_dir': '/o',
                        'detectors': ['disk', 'sift'], 'channels': ['band3']})
    t5 = dict(base, matchers={'disk': ['smnn']}, detector_params={'disk': {'checkpoint': ['epipolar']}})
    t10 = dict(base, matchers={'disk': ['smnn'], 'sift': ['snn']}, temp_per_product=True,
               detector_params={'disk': {'checkpoint': ['epipolar']}})
    saved = {'key': J._unit_key(t5, 512, None), 'base_key': J._unit_base_key(t5, 512, None),
             'matchers': ['smnn'], 'params': {'checkpoint': ['epipolar']}}
    k10, b10 = J._unit_key(t10, 512, None), J._unit_base_key(t10, 512, None)
    old = {'key': J._unit_key(dict(base), 512, None)}                     # saved before per-detector keys
    check('resume: a detector done in a smaller tier is reused by a larger one (its own matcher and variant); the '
          'cache-per-product flag does not change results; another variant or a matcher it did not run is not; '
          'results saved before keep matching on the full key',
          (J.unit_matches(saved, k10, b10, ['smnn'], {'checkpoint': ['epipolar']}),
           J.unit_matches(saved, k10, b10, ['smnn'], {'checkpoint': ['depth']}),
           J.unit_matches(saved, k10, b10, ['lgm'], {'checkpoint': ['epipolar']}),
           J.unit_matches(dict(saved, matchers=['smnn', 'lgm', 'ada']), k10, b10, ['lgm'],
                          {'checkpoint': ['epipolar']}),
           J.unit_matches(old, J._unit_key(dict(base, temp_per_product=True), 512, None), '', None, None),
           J._det_entry({'disk': ['ada'], 'dog': ['lgm']}, 'disk_epipolar'),
           J._unit_base_key(dict(t5, num_features=[None, 5243]), 512, None) == J._unit_base_key(t5, 512, None),
           J._unit_base_key(t5, 512, 5243) == J._unit_base_key(t5, 512, None)),
          (True, False, False, True, True, ['ada'], True, False))
    jk0, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', '', ['band3'], 20.0, presets=pre, mode='fast')
    jk, nk = J.auto_keypoint_test(J.auto_windows(dict(jk0, keypoint_test_per_mp=5000, window_sizes=['auto']))[0])
    import automatch_truthcheck as _TC
    kd = os.path.join(tmp, 'kp_test')
    os.makedirs(kd, exist_ok=True)
    _pd.DataFrame([dict(rank=i + 1, sweep=sw, detector=d, matcher='m', truth_rmse_m=r, truth_reached=9,
                        truth_total=10, sec_per_window=sp)
                   for i, (sw, d, r, sp) in enumerate([('win1024_nfauto', 'disk', 100, 0.4),
                                                       ('win1024_nf5243', 'disk', 110, 0.25),
                                                       ('win1024_nfauto', 'sift', 150, 0.3),
                                                       ('win1024_nf5243', 'sift', 180, 0.2)])]).to_csv(
        os.path.join(kd, 'TRUTH_RANKING.csv'), index=False)
    png = _TC.keypoint_plot(kd)
    check('keypoint test (the full window\'s, keypoint_test_per_mp): one window (auto: the sensor\'s) at the usual '
          'density and 5000 per megapixel, each its own sweep point; the two compared per detector '
          '(KEYPOINT_TEST.png); presets: LMedS only',
          (jk['window_sizes'], jk['num_features'], 'keypoint test' in nk, os.path.basename(png),
           J.auto_keypoint_test(jk0)[1], jk0['ransac_methods']),
          ([1024], [None, 5243], True, 'KEYPOINT_TEST.png', '', ['lmeds']))
    pf = os.path.join(tmp, 'old_presets.json')
    with open(pf, 'w') as _f:
        json.dump({'MV': {'detectors': ['imw-minima-loftr', 'imw-minima-roma', 'disk'], 'fast_detectors': ['x'],
                          'agree': 2}}, _f)
    lo = P.load(pf)
    note_old = P.LOAD_NOTE
    with open(pf, 'w') as _f:
        json.dump({'_version': P.PRESETS_VERSION, 'MV': {'detectors': ['disk', 'sift']}}, _f)
    lc = P.load(pf)
    check('presets file from an earlier ranking: its settings kept, its detector lists replaced by the current '
          'ones (and said so); a current file\'s lists are used',
          (lo['MV']['detectors'][:3] == P.SENSORS['MV']['detectors'][:3], lo['MV']['agree'], 'fast_detectors' in lo['MV'],
           'MV' in note_old, lc['MV']['detectors'], P.LOAD_NOTE),
          (True, 2, False, True, ['disk', 'sift'], ''))
    import automatch_cross as _C
    pn = os.path.join(tmp, 'pn_job')
    os.makedirs(pn, exist_ok=True)
    with open(os.path.join(pn, 'job_used.json'), 'w') as _f:
        json.dump({'input_path': '/data/req_4711/G1A_MV_scene.tif'}, _f)
    src = os.path.join(pn, 'RIVAL_FINAL_band3_64px.csv')
    open(src, 'w').write('x\n')
    named = _C.save_named(src, pn, 'band3', '_64px')
    with open(os.path.join(pn, 'job_used.json'), 'w') as _f:
        json.dump({'input_path': 'D:\\data\\G1A_HS_x\\G1A_HS_x_L1.tif'}, _f)
    check('final CSV under the product\'s name: <input folder>_<file stem>_<band><level>.csv (the folder left out '
          'when the file name starts with it)',
          (os.path.basename(named), _C.product_name(pn)), ('req_4711_G1A_MV_scene_band3_64px.csv', 'G1A_HS_x_L1'))
    passes = []
    for row in ({'reliable': True, 'final_tiles_64px': 24, 'final_tiles_ok_64px': 22, 'final_tiles_128px': 24,
                 'final_tiles_ok_128px': 10},
                {'reliable': True, 'final_tiles_64px': 24, 'final_tiles_ok_64px': 12},
                {'reliable': False, 'final_tiles_64px': 24, 'final_tiles_ok_64px': 24}):
        _pd.DataFrame([row]).to_csv(os.path.join(cs, 'CROSS_SUMMARY.csv'), index=False)
        passes.append(P.step_passes(cs)[0])
    check('presets auto ladder: top 3/2, 5/3, 10/3, 20/3 (of the top 10); a step passes when reliable and 80 % of '
          'the sub-tiles (finest level) have a final point',
          (P.AUTO_STEPS, passes, P.auto_step_name(2)),
          ([(3, 2), (5, 3), (10, 3), (20, 3)], [True, False, False], 'auto_top10_agree3'))
    check('presets auto ladder up to a limit: 8 -> top 3, 5, then 8 with the cut step\'s 3 agreeing; 4 -> 3, 4; '
          '20 (and more: no slow) the whole ladder',
          (P.auto_steps(8), P.auto_steps(4), P.auto_steps(20), P.auto_steps(40), P.auto_name(8, 3)),
          ([(3, 2), (5, 3), (8, 3)], [(3, 2), (4, 3)], P.AUTO_STEPS, P.AUTO_STEPS, 'auto_top8_agree3'))
    import pandas as _pd2
    tw = os.path.join(tmp, 'pts_band4.csv')
    _pd2.DataFrame({'In_X': [514000.0, 509000.0], 'In_Y': [1616000.0, 1603000.0], 'Ref_X': [500000.0, 500000.0],
                    'Ref_Y': [1600000.0, 1600000.0], 'DX_Err': [14000.0, 9000.0],
                    'DY_Err': [16000.0, 3000.0]}).to_csv(tw, index=False)
    jw, nw = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', tw, presets=pre)
    jh, _ = P.job_for('HS', '/d/G1A_HS_x.tif', '/ref', '/out', tw, presets=pre)
    check('presets: with a truth file the window is picked: largest error 21 km -> MV 2048 px (above 20 km), '
          'HS 512 px (92 km)', (jw['window_sizes'], jh['window_sizes'], 'above 20 km' in nw), ([2048], [512], True))
    check('presets: top X detectors run, the error from top Y agreeing',
          (len(j3['detectors']), j3['cross_top_n'], j3['cross_min_agree']), (3, 3, 2))
    job, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/ref', '/out', bands=P.parse_bands('4, band6'), max_error_km=30,
                       device='cpu', cloud=False, presets=pre)
    check('presets: bands, range, device and clouds chosen in the window win; MV clouds are OmniCloudMask on 5, 4, 6',
          (job['channels'], job['auto_bands'], job['max_expected_error_m'], job['device'], job['cloud_mask'],
           pre['MV']['cloud_method_MV'], pre['MV']['cloud_bands'], P.sensor_of('/x/G1A_ML_20260101.tif'),
           P.sensor_of('scene.tif')),
          (['band4', 'band6'], 0, 30000.0, 'cpu', 'none', 'omnicloudmask', ['band5', 'band4', 'band6'], 'ML', ''))
    def refused(**kw):
        try:
            P.job_for('HS', '/d/G1A_HS_x.tif', '/ref', '/out', presets=pre, **kw)
            return False
        except ValueError:
            return True
    crisp, _ = P.job_for('HS', '/d/G1A_HS_x.tif', '/ref', '/out', presets=pre, crispest=1)
    check('presets: the bands are the user\'s: none named is refused (also with a truth file without a band); '
          'crispest only when asked; no preset names a band',
          (refused(), refused(truth_csv='/t/pts.csv'), refused(truth_csv='/t/pts_B7.csv'), crisp['auto_bands'],
           crisp['channels'], [s for s, p in pre.items() if p.get('channels') or p.get('auto_bands')]),
          (True, True, False, 1, [], []))
    pf = os.path.join(tmp, 'presets.json')
    with open(pf, 'w') as f:
        json.dump({'HS': {'window_sizes': [1024]}, 'XX': {'detectors': ['sift']}}, f)
    pre2 = P.load(pf)
    check('presets file: overrides key by key, adds a sensor',
          (pre2['HS']['window_sizes'], pre2['HS']['detectors'] == pre['HS']['detectors'], pre2['XX']['detectors'],
           pre2['XX']['device']), ([1024], True, ['sift'], 'all'))


def test_gui_run(tmp):
    """The short window: the preset follows the file name, the job is built
    from it, a check run goes through automatch_job and reports back."""
    try:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import DPQED_automatch_run as G
    except Exception as e:
        print(f'SKIP  GUI run window ({type(e).__name__}: {e})')
        return
    import synthetic_data as S
    app = G.QtWidgets.QApplication.instance() or G.QtWidgets.QApplication([])
    st = G.QtCore.QSettings(os.path.join(tmp, 'runwin.ini'), G.QtCore.QSettings.Format.IniFormat
                            if G.QT_API != 'PyQt5' else G.QtCore.QSettings.IniFormat)
    w = G.RunWindow(st)
    w.input.edit.setText('/data/G1A_HS_20260101_L1.tif')
    shown = w.summary.text()
    hs_cells = w.cell_px.text()
    w.input.edit.setText('/data/scene.tif')
    unknown = w.summary.text()
    w.sensor.setCurrentText('MV')
    check('run window: the preset of the file\'s sensor is shown; unknown asks; choosing a sensor sets it; '
          'top X / top Y fields follow the sensor',
          ('HS preset' in shown and 'imw-minima-roma' in shown, 'choose it' in unknown, 'MV preset' in w.summary.text(),
           w.top_n.value(), w.agree.value()), (True, True, True, 10, 3))
    check('run window: the agreement cells follow the sensor (HS 12, 24 px; MV 24, 48)',
          (hs_cells, w.cell_px.text()), ('12, 24', '24, 48'))
    w.top_n.setValue(2)
    w.agree.setValue(2)
    data = os.path.join(tmp, 'synth')
    if not os.path.exists(os.path.join(data, 'G1A_SYNTH_L1.tif')):
        S.make_all(data, 4013.0, -2487.0)
    w.mode.setCurrentText('fastest')
    fast_txt = w.summary.text()
    w.mode.setCurrentText('fast')
    f0 = w.fields()
    w.input.edit.setText('/q/G1A_MV_a.tif')
    w.reference.edit.setText('/q/ref')
    w.output.edit.setText('/q/out_a')
    w.bands.setText('3')
    w.cloud_conf.setValue(0.85)
    nq = len(w._wq)
    w.queue_what.setCurrentText('Run auto')
    w.queue_add()
    w.output.edit.setText('/q/out_b')
    w.queue_what.setCurrentText('Run')
    w.queue_add()
    w.queue_list.setCurrentRow(nq + 1)
    w.queue_up()
    order = [e['fields']['output'] for e in w._wq[nq:]]
    w.set_fields(f0)
    w.queue_load(nq)
    jq = w.job('fastest', 'fastest')
    check('run window: queue runs with their own settings (added, reordered, persisted, loaded back); the cloud '
          'mask threshold goes to the job',
          (order, w.output.text(), json.loads(w.settings.value('run_queue'))[nq]['what'], jq['cloud_min_confidence']),
          (['/q/out_b', '/q/out_a'], '/q/out_b', 'Run', 0.85))
    w.cache.edit.setText('/fast/cache_a')
    jc = w.job('fastest', 'fastest')
    w.cache.edit.setText('')
    jd = w.job('fastest', 'fastest')
    import automatch_job as _J
    nc = _J.normalize(jc)
    check('run window: the cache folder chosen holds <cache>/<product name>/ (once, also when normalised again); '
          'empty: <output>/_cache',
          (nc['temp_dir'].replace('\\', '/'), _J.normalize(nc)['temp_dir'] == nc['temp_dir'],
           jd['temp_dir'] == os.path.join(w.output.text(), '_cache'), jd.get('temp_per_product', False)),
          ('/fast/cache_a/q_G1A_MV_a', True, True, False))
    # a queued run that cannot start (no band named) is skipped and logged, never a box waiting for a click
    shown = []
    orig_warn = G.QtWidgets.QMessageBox.warning
    G.QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: shown.append(a[-1]))
    try:
        fb = dict(w.fields(), bands='', crispest=False, truth='', output='/q/out_noband')
        w.set_fields(fb)
        w.queue_what.setCurrentText('Run')
        n_before = len(w._wq)
        w.queue_add()                                # refused when added
        refused = (len(w._wq) == n_before, bool(shown) and 'band' in shown[-1])
        saved_q, w._wq = w._wq, [{'what': 'Run', 'fields': fb}, {'what': 'Run auto', 'fields': fb}]
        shown.clear()
        w.queue_start()
        for _ in range(20):
            app.processEvents()
        logtxt = w.log.toPlainText()
        w._wq = saved_q
        w._queue_show()
    finally:
        G.QtWidgets.QMessageBox.warning = orig_warn
    check('run window queue: a run without a band is refused when added; one already queued is skipped and '
          'logged (no box waiting for a click) and the queue goes on to the end',
          (refused, shown, 'queue: not started' in logtxt, 'all runs done; 2 did not start' in logtxt, w._q_running),
          ((True, True), [], True, True, False))
    w.queue_edit(nq + 1)                             # edit /q/out_a in place: band 3 -> 5, auto -> Run
    w.bands.setText('5')
    w.queue_what.setCurrentText('Run all 3 tiers')
    w.queue_save()
    w.queue_list.setCurrentRow(nq)
    w.queue_down()
    edited = (w._wq[nq]['fields']['output'], w._wq[nq]['fields']['bands'], w._wq[nq]['what'],
              w._wq[nq + 1]['fields']['output'], len(w._wq) - nq, w.btn_q_save.isVisibleTo(w))
    check('run window: a queued run edited in place (its settings and what to do saved back in its place), '
          'moved down',
          edited, ('/q/out_a', '5', 'Run all 3 tiers', '/q/out_b', 2, False))
    check('run window: an earlier queue\'s \'Run all 4 tiers\' and slow preset read as all 3 tiers and medium',
          (G.queue_what('Run all 4 tiers'), G.run_mode('slow'), G.run_mode('accurate'), G.run_mode('fastest')),
          ('Run all 3 tiers', 'medium', 'fast', 'fastest'))
    tdir = os.path.join(tmp, 'rw_truth', '269468481121')
    os.makedirs(tdir, exist_ok=True)
    import pandas as _pdt
    _pdt.DataFrame({'In_X': [1.0], 'In_Y': [1.0], 'Ref_X': [0.0], 'Ref_Y': [0.0], 'DX_Err': [900.0],
                    'DY_Err': [0.0], 'Row': [1], 'In_Lon': [75.0], 'In_Lat': [15.0], 'Ref_Lon': [74.99],
                    'Ref_Lat': [15.0]}).to_csv(os.path.join(tdir, 'pts_band3.csv'), index=False)
    w.truth.edit.setText('')
    w.truth_folder.edit.setText(os.path.join(tmp, 'rw_truth'))
    w.input.edit.setText('/q/input/dqe/g1a/269468481121/input/G1A_MV_a.tif')
    w.bands.setText('3')
    jt = w.job('fastest', 'fastest')
    check('run window: no truth file chosen -> the input\'s own from the truth folder (by its request-ID folder), '
          'shown under the field',
          (os.path.relpath(jt.get('truth_csv', ''), os.path.join(tmp, 'rw_truth')), 'pts_band3.csv' in
           w.truth_found.text()), (os.path.join('269468481121', 'pts_band3.csv'), True))
    w.truth_folder.edit.setText('')
    w._wq = w._wq[:nq]
    w._queue_show()
    w.set_fields(f0)
    check('run window: the fastest tier shows its list; fast sets top 10 / 3', ('fastest' in fast_txt and 'disk'
          in fast_txt, w.top_n.value(), w.agree.value()), (True, 10, 3))
    w.top_n.setValue(2)
    w.agree.setValue(2)
    w.presets['MV'].update(detectors=['sift', 'dog', 'disk'])
    w.bands.setText('1')
    w.input.edit.setText(os.path.join(data, 'G1A_SYNTH_L1.tif'))
    w.reference.edit.setText(os.path.join(data, 'C1'))
    w.output.edit.setText(os.path.join(tmp, 'out_runwin'))
    w.device.setCurrentText('cpu')
    w.cloud.setChecked(False)
    job = w.job()
    w.start('preflight')
    ok = w.proc is not None and w.proc.waitForFinished(180000)
    app.processEvents()
    w.on_event({'event': 'job', 'gpus': [0, 1], 'detectors': ['a', 'b', 'c'], 'sweep': [[512, None]]})
    w.on_event({'event': 'window', 'gpu': 1, 'detector': 'loftr', 'done': 5, 'total': 40, 'pair_no': 3, 'pairs': 29})
    w.on_event({'event': 'detector_done', 'gpu': 0})
    check('run window: two GPUs: a bar each (pair k/n, windows), the main bar counts the detectors',
          (w.gpu_bars[0].isHidden(), w.gpu_bars[1].isHidden(), w.gpu_bars[1].format(), w.gpu_bars[1].value(),
           w.bar.format()),
          (False, False, 'GPU 1: loftr pair 3/29, window %v/%m', 5, 'detectors 1 / 3'))
    w.cell_px.setText('32, 96')
    import pandas as _pd
    sd = os.path.join(tmp, 'done_job')
    os.makedirs(sd, exist_ok=True)
    _pd.DataFrame([{'channel': 'band3', 'reliable': True, 'points': 900, 'final_points_64px': 22, 'final_tiles_64px': 24,
                    'final_tiles_ok_64px': 22, 'rigid_share_64px': 0.55}]).to_csv(os.path.join(sd, 'CROSS_SUMMARY.csv'),
                                                                                  index=False)
    txt = G.job_summary(sd, 12.5)
    box = G.show_job_done(w, sd, 12.5)
    check('run window: job complete dialog: time, final points per level, rigid share',
          ('12.5 min' in txt, '64px: 22 final points (22 of 24 tiles), 55 % fit one offset' in txt, box.isVisible()),
          (True, True, True))
    box.close()
    jf = w.job('fastest')
    started = []
    orig_start = w.start
    w.start = lambda kind, preset=None: started.append(preset)
    try:
        w.run_all('medium')
        tier_jobs = [(m, j['output_dir'], len(j['detectors'])) for m, j in started + list(w._pending)]
        started.clear()
        w._pending = []
        w.run_auto()
        auto_job = started[0]
    finally:
        w.start = orig_start
        w._pending, w._auto = [], None
    outw = os.path.join(tmp, 'out_runwin')
    check('run window: the tiers all run in the output folder (no subfolders), each adding detectors down the ranked '
          'list; one shared cache, its own top X / Y, refined points, agreement cells; auto too, in the output folder',
          (jf['output_dir'] == outw, jf['temp_dir'] == os.path.join(outw, '_cache'), jf['cross_top_n'],
           jf['final_points'], jf['cross_cell_px'], [(m, o == outw) for m, o, _ in tier_jobs],
           (auto_job[0], auto_job[1]['output_dir'] == outw, len(auto_job[1]['detectors']))),
          (True, True, 3, 24, [32, 96], [('fastest', True), ('fast', True), ('medium', True)],
           ('auto_top3_agree2', True, 3)))
    saved_mode = w.mode.currentText()
    w.mode.setCurrentText('medium')
    lab_med, tiers_med = w.btn_all.text(), w.tiers_up_to()
    w.mode.setCurrentText('fast')
    lab_fast = w.btn_all.text()
    w.mode.setCurrentText(saved_mode)
    w.auto_max.setValue(8)
    lab8, steps8 = w.btn_auto.text(), w.auto_steps()
    name8, job8 = w.auto_job(2)
    f8 = w.fields()
    w.auto_max.setValue(20)
    w.set_fields(dict(f8, auto_max=5))
    restored = (w.auto_max.value(), w.btn_auto.text())
    w.auto_max.setValue(20)
    check('run window: auto climbs only up to the limit set beside it (8: top 3, 5, then 8), queued with each run',
          (lab8, steps8, name8, job8['cross_top_n'] <= 8, job8['cross_min_agree'], f8['auto_max'], restored),
          ('Run auto (top 3 → 5 → 8)', [(3, 2), (5, 3), (8, 3)], 'auto_top8_agree3', True,
           min(3, job8['cross_top_n']), 8, (5, 'Run auto (top 3 → 5)')))
    fq = w.fields()
    saved_wq = list(w._wq)
    w._wq = [{'what': 'Run', 'fields': dict(fq, output=os.path.join(tmp, 'pq_a'))},
             {'what': 'Run auto', 'fields': dict(fq, output=os.path.join(tmp, 'pq_b'), auto_max=8)},
             {'what': 'Run all 3 tiers', 'fields': dict(fq, output=os.path.join(tmp, 'pq_c'))}]
    w.pack_settings = G.QtCore.QSettings(os.path.join(tmp, 'pack_settings.ini'), G.QtCore.QSettings.Format.IniFormat
                                         if hasattr(G.QtCore.QSettings, 'Format') else G.QtCore.QSettings.IniFormat)
    went = []
    orig_next = w._pack_next
    w._pack_next = lambda: went.append(list(w._packs))
    try:
        pdl = w.pack_queue(run=False)
        pdl.local.setText('V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a\\setR')
        pdl._accept()
    finally:
        w._pack_next = orig_next
    packs = went[0] if went else []
    check('run window: the queue packed for the server (Pack for server…): each run into its own subfolder (_2, _3 '
          'for one scene queued thrice), Run as set, auto its largest step (up to its limit), tiers the chosen '
          'preset; they leave the queue',
          ([p_['dest'].replace('\\', '/').rsplit('/', 1)[-1] for p_ in packs],
           ['auto: its largest step, top 8' in p_['label'] for p_ in packs], 'the medium preset' in packs[2]['label'],
           len(w._wq), fq == w.fields()),
          (['G1A_SYNTH_L1', 'G1A_SYNTH_L1_2', 'G1A_SYNTH_L1_3'], [False, True, False], True, 0, True))
    w._packs, w._wq = [], saved_wq
    w._queue_show()
    pdl.close()
    check('run window: no slow tier; the tiers run up to the chosen preset (medium: all three); queued as their own '
          'items',
          ([w.mode.itemText(i) for i in range(w.mode.count())], tiers_med, lab_med, lab_fast,
           [w.queue_what.itemText(i) for i in range(w.queue_what.count())]),
          (['fastest', 'fast', 'medium'], ['fastest', 'fast', 'medium'], 'Run all 3 tiers',
           'Run 2 tiers: fastest to fast', ['Run', 'Run auto', 'Run tiers up to the preset', 'Run all 3 tiers']))
    w.subcell.setText('')
    j_off = w.job('fastest', 'fastest')
    w.subcell.setText('512')
    j_512 = w.job('fastest', 'fastest')
    w.subcell.setText('')
    check('run window: sub-cells off unless set (as in every benchmark job); 512 when asked',
          (j_off['subcell_px'], j_512['subcell_px'], G.P.COMMON['subcell_px']), ([], [512], []))
    check('run window: the job carries the paths and choices (top 2, 2 agreeing); Check runs the preflight and reports',
          (job['detectors'], job['device'], job['cloud_mask'], job['max_expected_error_m'], ok, job['cross_min_agree'],
           os.path.exists(os.path.join(tmp, 'out_runwin', 'job_preset.json')), w.stage.text()),
          (['sift', 'dog'], 'cpu', 'none', 25000.0, True, 2, True, 'check passed: ready to run'))
    w.close()


def test_gui_cloud():
    """Cloud mask test from the GUI: the dialog builds the stand-alone
    command from the job's cloud settings; the result shows the table and a
    quicklook per threshold."""
    try:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import DPQED_automatch as G
    except Exception as e:
        print(f'SKIP  GUI cloud ({type(e).__name__}: {e})')
        return
    import contextlib
    import io
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    app = G.QtWidgets.QApplication.instance() or G.QtWidgets.QApplication([])
    tmp = tempfile.mkdtemp()
    img = os.path.join(tmp, 'G1A_MV_G_GUI.tif')
    with rasterio.open(img, 'w', driver='GTiff', height=80, width=100, count=6, dtype='uint16', crs='EPSG:32643',
                       transform=from_origin(500000, 1700000, 45, 45), nodata=0) as d:
        for b in range(1, 7):
            d.write((500 + 100 * np.random.default_rng(b).random((80, 100))).astype('uint16'), b)
    w = G.AutoMatchWindow()
    fmt = G.QtCore.QSettings.IniFormat if G.QT_API == 'PyQt5' else G.QtCore.QSettings.Format.IniFormat
    w.settings = G.QtCore.QSettings(os.path.join(tmp, 'cloud.ini'), fmt)
    try:
        check('gui: a Cloud mask test button', w.btn_cloud.text(), 'Cloud mask test…')
        tools = [a.text().replace('&&', '&') for a in w.menuBar().actions()[0].menu().actions()]
        check('gui: the analysis tools in their own row and in the Tools menu; the version in the title',
              (w.btn_cloud_sweep.parentWidget() is not None, tools, G.AUTOMATCH_VERSION in w.windowTitle()),
              (True, ['Benchmark & cross-check…', 'Finish a job…', 'Report…', 'Filter points…', 'Neighbour filter…',
                      'Compare with truth…', 'Targeting…', 'Train matchers…', 'Cloud mask test…',
                      'Cloud sweep…', 'Collect files for upload…'], True))
        w.in_path.setText(img)
        w.cloud_conf.setValue(0.8)
        w.cloud_bands.setText('band3, band2, band6')
        dlg = w.cloud_dialog(run=False)
        dlg.out.setText(os.path.join(tmp, 'ct'))
        dlg.device.setValue('cpu')
        a = dlg.args()
        check('gui: the cloud test command takes the image, the thresholds (with the job\'s) and the job\'s bands',
              (a[:4], a[a.index('--conf') + 1:a.index('--conf') + 4], a[a.index('--bands') + 1:a.index('--bands') + 4],
               a[a.index('--device') + 1]),
              (['cloud', img, '--out', os.path.join(tmp, 'ct')], ['0.5', '0.8', '0.85'], ['band3', 'band2', 'band6'],
               'cpu'))
        dlg.conf.setText('0.5, 1.5')
        try:
            dlg.thresholds()
            bad = False
        except ValueError:
            bad = True
        check('gui: a threshold outside 0-1 is refused', bad, True)

        def fake(arr, nodata, model_dir, device):
            p = np.zeros((4,) + arr.shape[1:], np.float32)
            p[0] = 1.0
            p[:, 10:40, 10:50] = np.array([0.1, 0.85, 0.05, 0.0])[:, None, None]
            return p
        with contextlib.redirect_stdout(io.StringIO()):
            C.standalone(img, os.path.join(tmp, 'ct'), '', None, 'spec', [0.5, 0.8], predictor=fake,
                         method='omnicloudmask')
            C.standalone(img, os.path.join(tmp, 'ct'), '', ['band1', 'band2', 'band4'], 'spec', [0.8], predictor=fake,
                         method='omnicloudmask')
        res = G.CloudResultDialog(os.path.join(tmp, 'ct'), w)
        tabs = res.findChild(G.QtWidgets.QTabWidget)
        check('gui: nvidia-smi\'s list read (index, name, GB)',
              G.parse_nvidia_smi('0, NVIDIA RTX A4500, 20470\n1, NVIDIA RTX A4000, 16376\n'),
              [(0, 'NVIDIA RTX A4500', 20.0), (1, 'NVIDIA RTX A4000', 16.0)])
        saved_gpus = G._GPUS
        G._GPUS = [(0, 'NVIDIA RTX A4500', 20.0), (1, 'NVIDIA RTX A4000', 16.0)]
        try:
            dc = G.DeviceCombo()
            items = [dc.itemData(i) for i in range(dc.count())]
            w.device.setValue('cuda:1')
            cd = w.cloud_dialog(run=False)
            cd.image.setText(img)
            sw = w.cloud_sweep_dialog(run=False)
            sw.images.setPlainText(img)
            bd = w.bench_dialog(run=False)
            bd.folder.setText(tmp)
            bd.cloud.setCurrentIndex(1)
            ba = bd.args()
            check('gui: every tool offers each GPU by name; the cloud test, sweep and benchmark start on the window\'s '
                  'GPU', (items, dc.itemText(2), cd.args()[cd.args().index('--device') + 1],
                          sw.args()[sw.args().index('--device') + 1], ba[ba.index('--device') + 1],
                          w.device.value()),
                  (['auto', 'cuda:0', 'cuda:1', 'all', 'cpu'], 'GPU 1: NVIDIA RTX A4000 (16 GB)', 'cuda:1', 'cuda:1', 'cuda:1',
                   'cuda:1'))
            w.device.setValue('auto')
            w2 = G.AutoMatchWindow()
            try:
                check('gui: a second window gets its own number and its own queue (one window per GPU)',
                      (w2._slot != w._slot, w2._queue_key == f'run_queue_{w2._slot}', f'window {w2._slot}' in
                       w2.windowTitle()), (True, True, True))
            finally:
                w2.close()
        finally:
            G._GPUS = saved_gpus
        sd = w.cloud_sweep_dialog(run=False)
        sd.images.setPlainText(img)
        sd.conf.setText('0.6-0.9:0.1')
        sd.bright.setText('60-90:15')
        sd.crisp.setValue(6)
        sa = sd.args()
        check('gui: the cloud sweep dialog counts the combinations and builds the command',
              (w.btn_cloud.text(), w.btn_cloud_sweep.text(), sa[:2], sa[sa.index('--conf') + 1],
               sa[sa.index('--bright') + 1], sa[sa.index('--blob-km2') + 1:sa.index('--blob-km2') + 4],
               '21 band set' in sd.lbl_n.text(), sa[sa.index('--images') + 1], '--sheets' in sa),
              ('Cloud mask test…', 'Cloud sweep…', ['cloudsweep', img], '0.6-0.9:0.1', '60-90:15', ['0', '0.25', '1'],
               True, 'grid', False))
        import automatch_cloudsweep as CS
        with contextlib.redirect_stdout(io.StringIO()):
            sres = CS.run([img], os.path.join(tmp, 'sw'), [], '', '0.7, 0.9', '90', [1], [10], 0, True, [1], '',
                          None, 2048, 0, predictor=fake, method='omnicloudmask')
        swd = G.CloudSweepResultDialog(sres['folder'], w)
        stabs = swd.findChild(G.QtWidgets.QTabWidget)
        check('gui: the sweep result shows the summary and an image browser (one quicklook per combination)',
              (stabs.count(), stabs.tabText(0), stabs.tabText(1), swd.png_list.count(),
               swd.png_view.pixmap() is not None and not swd.png_view.pixmap().isNull()),
              (2, 'Summary', 'Images (4)', 4, True))
        check('gui: the cloud result shows each threshold\'s quicklook and the table',
              (tabs.count(), 'bands_1-2-4 @ 0.8' in tabs.tabText(0),
               'bands_3-2-6 @ 0.8' in tabs.tabText(2),
               res.findChild(G.QtWidgets.QTableWidget).rowCount()), (3, True, True, 3))
        # ML / HS: the method (auto by sensor) and the infrared / SWIR test settings
        mc = G.CloudMethodCombo()
        mc.setValue('ocm')
        v1 = mc.value()
        mc.setValue('swir')
        check('gui: the cloud method choice (auto, VNIR, OmniCloudMask, infrared, SWIR; the sweep also compare)',
              ([mc.itemData(i) for i in range(mc.count())], v1, mc.value(),
               G.CloudMethodCombo(compare=True).itemData(9)),
              (['auto', 'vnir', 'omnicloudmask', 'ir', 'swir', 'tirauxcloud', 'csmask', 'spectf'], 'omnicloudmask',
               'swir', 'compare'))
        w.cloud_method.setValue('ir')
        w.cloud_tiraux.setText('/x/model_hash_78713d1f6de22d2.pth')
        cd = w.cloud_dialog(run=False)
        cd.image.setText(img)
        cd.ir_dt.setValue(6)
        cd.ir_clear.setText(f'{img}; {img}')
        ca = cd.args()
        check('gui: the cloud test takes the window\'s method and the infrared settings',
              (ca[ca.index('--method') + 1], ca[ca.index('--ir-dt') + 1], ca[ca.index('--radiance-scale') + 1],
               ca[ca.index('--clear') + 1:], ca[ca.index('--swir-bright') + 1]),
              ('ir', '6', '0.001', [img, img], '3'))
        check('gui: the TIRAuxCloud checkpoint reaches the cloud test command (SegFormer, OLS input)',
              (ca[ca.index('--tiraux-checkpoint') + 1], ca[ca.index('--tiraux-arch') + 1],
               ca[ca.index('--tiraux-mode') + 1]), ('/x/model_hash_78713d1f6de22d2.pth', 'SegFormer', 'ols'))
        w.cloud_tiraux.setText('')
        w.cloud_spectf.setText('/x/current.pt')
        cd2 = w.cloud_dialog(run=False)
        cd2.image.setText(img)
        cd2.sun_zen.setValue(30)
        a2 = cd2.args()
        sw2 = w.cloud_sweep_dialog(run=False)
        sw2.images.setPlainText(img)
        sw2.csmask.setChecked(True)
        sw2.spectf_hv.setPlainText('/x/G1A_HV.tif')
        s2 = sw2.args()
        check('gui: the SpecTf weights and the sun zenith reach the cloud test; ukis-csmask and SpecTf (with its HV '
              'image) reach the sweep',
              (a2[a2.index('--spectf-weights') + 1], a2[a2.index('--sun-zenith') + 1], '--csmask' in s2,
               s2[s2.index('--spectf-vnir') + 1]), ('/x/current.pt', '30', True, '/x/G1A_HV.tif'))
        w.cloud_spectf.setText('')
        w.cloud_method.setValue('auto')
        w.cloud_sensor['MV'].setValue('csmask')
        w.cloud_sensor['HS'].setValue('spectf')
        cd3 = w.cloud_dialog(run=False)
        cd3.image.setText(img)
        a3 = cd3.args()
        check('gui: a cloud method per sensor (physical tests by default; models only where chosen) reaches the '
              'job, the cloud test and the method choice',
              ([w.cloud_sensor['MV'].itemData(i) for i in range(w.cloud_sensor['MV'].count())],
               w.cloud_sensor['ML'].itemText(0), a3[a3.index('--sensor-methods') + 1],
               C.method_for(w.sensor_methods(), 'MV'), C.method_for(w.sensor_methods(), 'HV'),
               C.method_for(w.sensor_methods(), 'HS'), C.method_for(w.sensor_methods(), 'ML')),
              (['auto', 'omnicloudmask', 'csmask'], 'infrared tests (no model)', 'MV=csmask,HS=spectf',
               'csmask', 'vnir', 'spectf', 'ir'))
        for cb in w.cloud_sensor.values():
            cb.setValue('auto')
        w.cloud_method.setValue('ir')
        sw = w.cloud_sweep_dialog(run=False)
        sw.images.setPlainText(img)
        sw.ir_dt.setText('4-12:4')
        sa2 = sw.args()
        check('gui: the cloud sweep takes the method and the infrared / SWIR ranges, and counts their rows',
              (sa2[sa2.index('--method') + 1], sa2[sa2.index('--ir-dt') + 1], sa2[sa2.index('--swir-k') + 1],
               'ML: 27' in sw.lbl_n.text()), ('ir', '4-12:4', '2-6:1', True))
        w.cloud_method.setValue('auto')
        import automatch_cloudphys as P
        ml = os.path.join(tmp, 'G1A_ML_G_GUI.tif')
        bt = 300.0 + np.zeros((40, 40))
        bt[10:25, 10:25] = 225.0
        with rasterio.open(ml, 'w', driver='GTiff', height=40, width=40, count=6, dtype='float32', crs='EPSG:32644',
                           transform=from_origin(500000, 2500000, 1200, 1200), nodata=0) as d:
            for i, u in enumerate(P.ML_UM, 1):
                L = P.C1 / (u ** 5 * (np.exp(P.C2 / (u * (bt - (30.0 if u in (7.35, 13.25) else 0.0)))) - 1))
                d.write((L / 0.001).astype(np.float32), i)
        with contextlib.redirect_stdout(io.StringIO()):
            C.standalone(ml, os.path.join(tmp, 'ct_ml'), '', None, 'spec', [0.7])
        mres = G.CloudResultDialog(os.path.join(tmp, 'ct_ml'), w)
        mtabs = mres.findChild(G.QtWidgets.QTabWidget)
        check('gui: an ML cloud test (infrared tests, one mask, no threshold) shows its quicklook',
              (mtabs.count(), ' ir' in mtabs.tabText(0) and '@' not in mtabs.tabText(0)), (1, True))
        w._on_event({'event': 'job', 'sweep': [[512, None]], 'gpus': [0, 1], 'detectors': ['a', 'b']})
        w._on_event({'event': 'coarse', 'channel': 'band28', 'detector': 'imw-minima-roma', 'done': 3, 'total': 35,
                     'gpu': 1})
        w._on_event({'event': 'window', 'detector': 'loftr', 'matcher': 'internal', 'done': 7, 'total': 96, 'gpu': 0,
                     'pair': 31, 'pair_no': 17, 'pairs': 30})
        f1, v1 = w.bar_step2.format(), w.bar_step2.value()
        check('gui: two GPUs: a bar each under the sweep bar, each showing its own GPU\'s progress',
              (w.bar_step2.isHidden(), w.bar_step.value(), w.bar_step.format()),
              (False, 7, 'GPU 0: loftr internal  pair 17/30, window  %v/%m'))
        w._on_event({'event': 'stage', 'stage': 'coarse', 'channel': 'band28', 'detector': 'loftr', 'pair': 4,
                     'gpu': 0})
        check('gui: the coarse stage moves the progress bar, and the GPU of each update is shown',
              (f1, v1, w.lbl_status.text()),
              ('GPU 1: coarse offsets: imw-minima-roma  %v/%m', 3, 'GPU 0: band28: coarse loftr 4'))
    finally:
        w.close()


def test_gpu_pinning(tmp):
    """cuda:N pins a whole process to GPU N (numbered as nvidia-smi lists
    them) before torch loads; with torch already loaded the name is left as
    it is; other names pass through."""
    import automatch_job as J
    r = subprocess.run([sys.executable, '-c', 'import os, sys; sys.path.insert(0, %r); import automatch_job as J; '
                        'd = J.use_gpu("cuda:1"); again = J.use_gpu("cuda:1"); '
                        'print(d, again, os.environ["CUDA_VISIBLE_DEVICES"], os.environ["CUDA_DEVICE_ORDER"], '
                        '"torch" in sys.modules)' % HERE], capture_output=True, text=True)
    check('gpu: cuda:1 hides the other GPUs before torch loads (nvidia-smi numbering); asking again is harmless',
          r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:], 'cuda cuda 1 PCI_BUS_ID False')
    import torch  # noqa: F401  (loaded: too late to hide GPUs)
    saved = {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'AUTOMATCH_GPU')}
    try:
        os.environ.pop('AUTOMATCH_GPU', None)
        check('gpu: with torch loaded, cuda:N is used as it is; auto / cuda / cpu pass through',
              [J.use_gpu('cuda:1'), J.use_gpu('auto'), J.use_gpu('cuda'), J.use_gpu('cpu'), J.use_gpu('')],
              ['cuda:1', 'auto', 'cuda', 'cpu', ''])
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check('gpu: all / cuda:0,1 name the GPUs a run spreads over; one-GPU tools take the first of them',
          (J.gpus_of('cuda:0,1'), J.gpus_of('cuda:1'), J.shard_detectors(['a', 'b', 'c'], 2),
           J.use_gpu('cuda:1,cuda:0') in ('cuda', 'cuda:0'), J.use_gpu('all') in ('auto', 'cuda', 'cuda:0')),
          ([0, 1], [], [['a', 'c'], ['b']], True, True))
    check('gpu: the device is not a result setting, so resume works on either GPU',
          J._sweep_key(J.normalize({'device': 'cuda:0'}), 512, None) == J._sweep_key(J.normalize({'device': 'cuda:1'}),
                                                                                    512, None), True)


def test_gui_queue():
    """Queued runs on one workstation GPU: a run queued while another runs
    waits, starts when that one finishes, keeps its own copy of the settings,
    honours a start time, never shares an output folder, pauses on Stop and
    comes back paused after a restart."""
    try:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import DPQED_automatch as G
    except Exception as e:
        print(f'SKIP  GUI queue ({type(e).__name__}: {e})')
        return
    import automatch_engine as E
    app = G.QtWidgets.QApplication.instance() or G.QtWidgets.QApplication([])
    ini = os.path.join(tempfile.mkdtemp(), 'queue_test.ini')
    fmt = G.QtCore.QSettings.IniFormat if G.QT_API == 'PyQt5' else G.QtCore.QSettings.Format.IniFormat
    w = G.AutoMatchWindow()
    started, warned = [], []

    class FakeProc:
        def state(self):
            return 'running'

        def terminate(self):
            pass

        def kill(self):
            pass

    def fake_start(args, kind):
        if kind != 'run':              # the detector list refreshed at start-up
            return True
        started.append((kind, args[-1]))
        w.proc, w.proc_kind, w._events, w.proc_buffer = FakeProc(), kind, [], ''
        return True
    warn = G.QtWidgets.QMessageBox.warning
    G.QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: warned.append(a[-1]))
    try:
        w.settings = G.QtCore.QSettings(ini, fmt)
        w._run_queue = []
        w._start = fake_start
        w._fill_detector_table(E.available_detectors())
        base = tempfile.mkdtemp()
        out = {k: os.path.join(base, k) for k in 'abc'}
        w.out_path.setText(out['a'])
        w.run_job()
        check('gui queue: Run starts at once', started, [('run', os.path.join(out['a'], 'job_gui.json'))])
        w.out_path.setText(out['b'])
        w.win_auto.setChecked(False)
        w.windows.setText('512')
        e = w.queue_run()
        check('gui queue: a run queued while one runs waits', (len(started), len(w._run_queue)), (1, 1))
        w.win_auto.setChecked(False)
        w.windows.setText('1024')
        with open(e['path'], encoding='utf-8') as f:
            check('gui queue: the queued run keeps its own copy of the settings', json.load(f)['window_sizes'], [512])
        w.queue_run()
        check('gui queue: a second run into the same folder is refused', (len(w._run_queue), len(warned)), (1, 1))
        w.out_path.setText(out['a'])
        w.queue_run()
        check('gui queue: nor into the running run\'s folder', (len(w._run_queue), len(warned)), (1, 2))
        w.out_path.setText(out['c'])
        w.use_not_before.setChecked(True)
        w.not_before.setDateTime(G.QtCore.QDateTime.currentDateTime().addSecs(3 * 3600))
        w.queue_run()
        w.use_not_before.setChecked(False)
        check('gui queue: listed in order, with the start time', (w.queue_list.count(),
              'not before' in w.queue_list.item(1).text()), (2, True))
        w._finished(0)
        app.processEvents()
        check('gui queue: the next run starts when the running one finishes',
              (started[-1], len(w._run_queue)), (('run', e['path']), 1))
        w._finished(0)
        app.processEvents()
        check('gui queue: a run with a later start time waits, even with the GPU free',
              (len(started), len(w._run_queue), w.proc is None), (2, 1, True))
        w.queue_list.setCurrentRow(0)
        w._queue_edit()
        in_form = (w.out_path.text(), len(w._run_queue), w.use_not_before.isChecked())
        w.win_auto.setChecked(False)
        w.windows.setText('768')
        e2 = w.queue_run()                       # still not before +3 h: waits
        with open(e2['path'], encoding='utf-8') as f:
            win = json.load(f)['window_sizes']
        check('gui queue: Edit loads a queued run into the window (its folder, start time) and Queue run puts the '
              'changed run back in its place',
              (in_form, win, len(w._run_queue), len(started)), ((out['c'], 0, True), [768], 1, 2))
        w._run_queue[0]['not_before'] = '2000-01-01 00:00'
        w._maybe_start_queued()
        check('gui queue: it starts once due', (len(started), w._run_queue), (3, []))
        w.out_path.setText(out['b'])
        w.queue_run()
        w.stop()
        check('gui queue: Stop pauses the queue', w.queue_on.isChecked(), False)
        w._finished(0)
        app.processEvents()
        check('gui queue: nothing starts while paused', (len(started), len(w._run_queue)), (3, 1))
        w2 = G.AutoMatchWindow.__new__(G.AutoMatchWindow)
        G.QtWidgets.QMainWindow.__init__(w2)
        w2.settings = G.QtCore.QSettings(ini, fmt)
        w2.queue_list = G.QtWidgets.QListWidget()
        w2.queue_on = G.QtWidgets.QCheckBox()
        w2.queue_on.setChecked(True)
        w2.lbl_status = G.QtWidgets.QLabel()
        w2._restore_queue()
        check('gui queue: queued runs come back after a restart, paused',
              (len(w2._run_queue), w2.queue_on.isChecked()), (1, False))
        w.queue_list.setCurrentRow(0)
        w._queue_remove()
        check('gui queue: Remove empties the queue (and what is saved)',
              (w._run_queue, json.loads(G.QtCore.QSettings(ini, fmt).value('run_queue'))), ([], []))
    finally:
        G.QtWidgets.QMessageBox.warning = warn
        w.proc = None
        w.close()


def test_gui_dialog():
    """Configure… dialog, headless: values stored, summary, job round trip."""
    try:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import DPQED_automatch as G
    except Exception as e:
        print(f'SKIP  GUI dialog ({type(e).__name__}: {e})')
        return
    import automatch_engine as E
    app = G.QtWidgets.QApplication.instance() or G.QtWidgets.QApplication([])
    w = G.AutoMatchWindow()
    try:
        w._fill_detector_table(E.available_detectors())
        dlg = w.open_param_dialog('sift', run=False)
        box = dlg.widgets['rootsift']
        for cb, opt in box._items:
            cb.setChecked(True)                       # rootsift: on AND off
        dlg._accept()
        check('gui: dialog stores the ticked values', w.detector_params.get('sift'), {'rootsift': [True, False]})
        r = w._row_of('sift')
        text = w.det_table.cellWidget(r, 3).findChild(G.QtWidgets.QLabel, 'summary').text()
        check('gui: summary shows the variants', '2 variants' in text)
        w.det_table.item(r, 0).setCheckState(G.CHECKED)
        job = w.get_job()
        check('gui: job carries detector_params', job['detector_params'].get('sift'), {'rootsift': [True, False]})
        dlg = w.open_param_dialog('aliked', run=False)
        dlg.widgets['nms_radius'].setText('2, x')
        try:
            dlg.values()
            check('gui: bad number rejected', False)
        except ValueError:
            check('gui: bad number rejected', True)
        dlg = w.open_param_dialog('disk', run=False)
        dlg.reset_defaults()
        dlg._accept()
        check('gui: all defaults -> nothing stored', 'disk' in w.detector_params, False)
        w.set_job({**G.DEFAULT_JOB, 'detectors': ['disk_depth', 'disk_epipolar']})
        check('gui: legacy disk names -> disk with both checkpoints',
              (w.detector_params.get('disk'), w.det_table.item(w._row_of('disk'), 0).checkState() == G.CHECKED),
              ({'checkpoint': ['depth', 'epipolar']}, True))
        # the whole catalogue: rows not offered are shown greyed and never selected
        w._fill_detector_table(E.available_detectors(), [
            {'tag': 'disk-lg', 'kind': 'kornia', 'use': "'disk' with lgm",
             'reason': "disk is provided by kornia: use 'disk' with lgm"}])
        r = w._row_of('imw-disk-lg')
        check('gui: not-offered row shown, greyed, with the kornia replacement',
              (r is not None, w._selectable(r), w.det_table.cellWidget(r, 2).text()),
              (True, False, "use kornia 'disk' with lgm"))
        w.set_job({**G.DEFAULT_JOB, 'detectors': ['sift', 'imw-disk-lg']})
        job = w.get_job()
        check('gui: default matchers ticked, optional ones not; nothing stored when unchanged',
              (job['detectors'], job['matchers']), (['sift'], {}))
        r = w._row_of('sift')
        for cb in w.det_table.cellWidget(r, 2).findChildren(G.QtWidgets.QCheckBox):
            if cb.text() == 'mnn':
                cb.setChecked(True)
        check('gui: ticking an optional matcher stores the selection',
              w.get_job()['matchers'].get('sift'), ['smnn', 'lgm', 'ada', 'mnn'])
        ev = {'event': 'weights', 'mode': 'check', 'torch_folders': ['/a/checkpoints'], 'hf_caches': [],
              'put_in': '/a/checkpoints', 'summary': {'files': 2, 'found': 1, 'missing': 1, 'detectors': 1},
              'missing': [{'file': 'x.pth', 'source': 'http://h/x.pth', 'kind': 'torch-hub', 'detectors': ['sift']}],
              'detectors': [{'detector': 'sift', 'status': 'missing', 'error': '', 'variants': [
                  {'variant': 'sift', 'status': 'missing', 'error': ''}], 'files': [
                  {'file': 'x.pth', 'status': 'MISSING', 'model': 'LightGlue (sift)', 'source': 'http://h/x.pth',
                   'folder': '', 'needed_by': ['sift'], 'all_variants': True},
                  {'file': 'y.pth', 'status': 'ok', 'model': 'SIFT', 'source': 'http://h/y.pth',
                   'folder': '/a/checkpoints', 'needed_by': ['sift'], 'all_variants': True}]}]}
        w._show_weights(ev)
        dlg = w._last_weights_dialog
        check('gui: weights dialog lists the files and the detector column says what is missing',
              (dlg.table.rowCount(), w.det_table.item(w._row_of('sift'), 4).text(),
               'x.pth\thttp://h/x.pth' in dlg.missing_text()), (2, '1 missing', True))
        dlg.close()
        w.win_auto.setChecked(False)
        w.windows.setText('1024, 3072')
        w.max_feat.setValue(32000)
        check('gui: keypoints per window shown, capped sizes flagged',
              ('1024 px: 9,437' in w.lbl_kp.text(), '3072 px: 32,000 (capped; 84,934' in w.lbl_kp.text()), (True, True))
        w.max_feat.setValue(90000)
        check('gui: max keypoints reaches the job', w.get_job()['max_num_features'], 90000)
        w.gpu_win.setValue(1024)
        check('gui: GPU window reaches the job (0 = automatic)',
              (w.get_job()['gpu_window_px'], w.gpu_win.minimum()), (1024, 0))
        w.gpu_win.setValue(0)
        w.auto_bands.setValue(2)
        check('gui: auto bands reaches the job (0 = off)', (w.get_job()['auto_bands'], w.auto_bands.minimum()), (2, 0))
        cp = w.channels
        cp.set_names([f'band{i}' for i in range(1, 181)])
        cp.edit.setText('47, 50 - 52; band60 HH')
        try:
            cp.checked()
            bad = False
        except ValueError:
            bad = True
        check('gui channels: a channel the input lacks is refused', bad, True)
        cp.edit.setText('47, 50 - 52; band60 47')
        check('gui channels: numbers, ranges and names, no repeats', cp.checked(),
              ['band47', 'band50', 'band51', 'band52', 'band60'])
        check('gui channels: shown with runs as ranges', (cp.set_checked(cp.checked()), cp.edit.text())[1],
              'band47, band50-52, band60')
        check('gui channels: typed channels tick their boxes', cp.combo.checked_items(),
              ['band47', 'band50', 'band51', 'band52', 'band60'])
        cp.edit.clear()
        check('gui channels: clearing the field unticks every box', cp.combo.checked_items(), [])
        cp.combo._pressed(cp.combo.model().index(47, 0))
        check('gui channels: ticking band47 in the drop-down fills the field and keeps the list open',
              (cp.checked(), cp.combo._keep_open, cp.combo.itemText(0)), (['band47'], True, '1 of 180 ticked'))
        cp.combo._pressed(cp.combo.model().index(47, 0))
        check('gui channels: unticking it empties the field', (cp.checked(), cp.combo.itemText(0)), ([], 'all channels'))
        cp.combo._pressed(cp.combo.model().index(0, 0))
        check('gui channels: the summary row is not a channel', cp.checked(), [])
        cp.combo._keep_open = False
        cp.combo._pressed(cp.combo.model().index(47, 0))
        check('gui channels: reach the job; empty = all', (w.get_job()['channels'], (cp.edit.clear(), w.get_job()['channels'])[1]),
              (['band47'], []))
        cp.set_names([])
        cp.edit.setText('HH, hv')
        check('gui channels: before Inspect, typed names are kept as typed', cp.checked(), ['HH', 'hv'])
        cp.set_names(['HH', 'HV'])
        check('gui channels: after Inspect, names match the input and are ticked', (cp.checked(), cp.combo.checked_items()),
              (['HH', 'HV'], ['HH', 'HV']))
        cp.edit.clear()
        cp.set_names([])
        w.stretch_hi.setValue(90)
        check('gui: the contrast stretch reaches the job', w.get_job()['stretch_percentiles'], [1.0, 90.0])
        w.stretch_hi.setValue(99)
        w.stretch_mode.setCurrentIndex(1)
        check('gui: CLAHE choice reaches the job', w.get_job()['stretch_mode'], 'clahe')
        w.stretch_mode.setCurrentIndex(0)
        w.subcell.setText('256, 512')
        w.subcell_keep.setValue(7)
        check('gui: sub-cell sizes reach the job', (w.get_job()['subcell_px'], w.get_job()['subcell_keep']),
              ([256, 512], 7))
        w.subcell.setText('')
        w.cloud_mask.setChecked(True)
        w.cloud_choice.setCurrentIndex(1)
        check('gui: cloud band choice reaches the job', w.get_job()['cloud_band_choice'], 'quality')
        w.cloud_conf.setValue(0.85)
        w.cloud_what.setCurrentIndex(1)
        w.cloud_refine.setChecked(False)
        check('gui: cloud confidence, what is masked and the bright-blob check reach the job',
              (w.get_job()['cloud_min_confidence'], w.get_job()['cloud_mask_classes'], w.get_job()['cloud_refine']),
              (0.85, [1, 3], False))
        w.cloud_what.setCurrentIndex(0)
        w.cloud_refine.setChecked(True)
        w.cloud_choice.setCurrentIndex(0)
        w.cloud_bands.setText('band3, band2, band6')
        w.cloud_from.setText('/x/G1A_HV.tif')
        jj = w.get_job()
        check('gui: cloud masking options reach the job',
              (jj['cloud_mask'], jj['cloud_bands'], jj['cloud_mask_from'], jj['cloud_method']),
              ('on', ['band3', 'band2', 'band6'], '/x/G1A_HV.tif', 'auto'))
        w.cloud_mask.setChecked(False)
        w.cloud_bands.setText('')
        w.cloud_from.setText('')
        w.coarse_shared.setChecked(False)
        w.coarse_dets.setText('imw-topicfm, loftr')
        w.interior_edge.setValue(7.0)
        w.final_points.setValue(30)
        gj = w.get_job()
        w.set_job(dict(gj, interior_filter=False, interior_edge_px=5.5, final_points=12))
        check('gui: final points, the featureless filter and its edge distance reach the job and come back',
              (gj['interior_filter'], gj['interior_edge_px'], gj['final_points'], w.interior_on.isChecked(),
               w.interior_edge.value(), w.interior_edge.isEnabled(), w.final_points.value()),
              (True, 7.0, 30, False, 5.5, False, 12))
        w.ref_copol.setText('/refs/S1_VV')
        w.ref_crosspol.setText('/refs/S1_VH')
        pj = w.get_job()
        w.set_job(dict(pj, reference_dir_copol='', reference_dir_crosspol='/refs/other_VH'))
        check('gui: NISAR\'s co- and cross-pol reference folders reach the job and come back',
              (pj['reference_dir_copol'], pj['reference_dir_crosspol'], w.ref_copol.text(), w.ref_crosspol.text()),
              ('/refs/S1_VV', '/refs/S1_VH', '', '/refs/other_VH'))
        before = [w.det_table.item(r, 0).checkState() for r in range(w.det_table.rowCount())]
        w.select_detector_group('fast')
        fast = [d for d in w._selected_detectors()[0]]
        w.group_add.setChecked(True)
        w.select_detector_group('slow')
        both = w._selected_detectors()[0]
        w.group_add.setChecked(False)
        w.select_detector_group('none')
        none = w._selected_detectors()[0] if any(w._selectable(r) for r in range(w.det_table.rowCount())) else []
        combo = G.detector_set(['fast', 'slow'], False)
        check('gui: speed groups by the measured seconds per window combine (fast + slow; ranked-well filter); '
              'disk, sift, dog, RoMa fast (up to 2 s); fast + medium that ranked well has disk; slow only over 5 s',
              (set(G.DETECTOR_GROUPS['fast']) <= set(combo), set(G.DETECTOR_GROUPS['slow']) <= set(combo),
               'imw-minima-roma' in combo, 'sift' in G.detector_set(['slow'], True),
               all(d in G.DETECTOR_GROUPS['fast'] for d in ('disk', 'sift', 'dog')),
               'disk' in G.detector_set(['fast', 'medium'], True),
               sorted(G.DETECTOR_GROUPS['slow']), 'imw-minima-roma' in G.DETECTOR_GROUPS['fast']),
              (True, True, True, False, True, True, ['imw-omniglue', 'imw-rdd-dense'], True))
        check('gui: detector groups tick at once (fast; slow added; none clears)',
              (bool(fast) == bool(set(fast) & set(G.DETECTOR_GROUPS['fast'])) and set(fast) <= set(G.DETECTOR_GROUPS['fast']),
               set(fast) <= set(both), none), (True, True, []))
        for r, st in enumerate(before):
            w.det_table.item(r, 0).setCheckState(st)
        pk = w.pack_dialog(run=False)
        pk.use_window.setChecked(True)
        pw = pk.args()[0]
        check('gui pack: by default the detectors ticked in the main window (no detector override sent)',
              (pk.server_set.isChecked(), pk.all_det.isChecked(), any(x.startswith('detectors=') for x in pw)),
              (False, False, False))
        pk.all_det.setChecked(False)
        pk.server_set.setChecked(True)
        for k, on in (('fast', True), ('medium', True), ('slow', False)):
            pk.pack_speeds[k].setChecked(on)
        pk.pack_good.setChecked(True)
        pa = pk.args()[0]
        sv = json.loads(pa[pa.index('--set') + 1].split('=', 1)[1]) if '--set' in pa else []
        check('gui pack: the server set: fast and medium detectors that ranked well, no slow ones',
              (bool(sv), not (set(sv) & set(G.DETECTOR_GROUPS['slow'])), 'disk' in sv, 'imw-omniglue' in sv),
              (True, True, True, False))
        check('gui: shared coarse fields reach the job', (w.get_job()['coarse_shared'], w.get_job()['coarse_detectors']),
              (False, ['imw-topicfm', 'loftr']))
        w.coarse_shared.setChecked(True)
        w.coarse_dets.setText('')
        w.auto_range.setText('1-70')
        check('gui: auto bands range reaches the job', w.get_job()['auto_bands_range'], [1, 70])
        w.auto_range.setText('70-1')
        try:
            w.get_job()
            bad = False
        except ValueError:
            bad = True
        check('gui: a reversed auto bands range is refused', bad, True)
        w.auto_range.setText('')
        w.auto_bands.setValue(0)
        w.settings = G.QtCore.QSettings(os.path.join(tempfile.mkdtemp(), 'gui_test.ini'), G.QtCore.QSettings.IniFormat
                                        if G.QT_API == 'PyQt5' else G.QtCore.QSettings.Format.IniFormat)
        # the real button: its clicked signal passes checked=False, which once
        # silently stopped the dialog from opening
        opened = []
        cls = G.PackDialog
        name = 'exec' if hasattr(cls, 'exec') else 'exec_'
        orig = getattr(cls, name)
        setattr(cls, name, lambda self_: opened.append(self_) or 0)
        try:
            w.btn_pack.click()
        finally:
            setattr(cls, name, orig)
        check('gui pack: the button opens the dialog', len(opened), 1)
        for d_ in opened:
            d_.close()
        pd_ = w.pack_dialog(run=False)
        pd_.local.setText('V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a\\set9')
        pd_.all_det.setChecked(True)
        a, job = pd_.args()
        check('gui pack: server folder from the share mapping, remembered defaults; window sizes only from the '
              'main window', (pd_.server.text(), a[a.index('--server-weights') + 1], a[a.index('--gpu-mb') + 1],
                              any(x.startswith('window_sizes=') for x in a), 'detectors=all' in a,
                              '1024, 3072 px' in pd_.windows_info.text()),
              ('/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/set9',
               '/maintenance/ICIGDev/GPUPOC/input/dqe/imw_runtime/imw_cache', '40000', False, True, True))
        pd_.close()
        w.settings.setValue('pack/base', 'V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a')
        pn_ = G.PackDialog(w.settings, dict(w.get_job(), input_path='V:/req/269468481121/input/G1A_MV_a.tif'), w)
        named = (pn_.local.text(), pn_.server.text())
        pn_._accept()
        base_after = w.settings.value('pack/base')
        pn_.close()
        pq_ = G.PackDialog(w.settings, dict(w.get_job(), input_path='D:/data/G1A_MV_G_17DEC2026_A/BAND4.tif'), w)
        prod_named = pq_.local.text()
        pq_.for_queue(2)
        queue_base = pq_.local.text()
        pq_.close()
        check('gui pack: the pack folder named after the input -- its request ID, else its product (the folder of a '
              'generic BAND4.tif) -- under the folder packs go under (remembered), the server path alike; packing '
              'the queue starts from that folder, each run its own subfolder',
              (named, base_after, prod_named.replace('\\', '/'), queue_base.replace('\\', '/'),
               [G.pack_folder_name(x) for x in ('/maintenance/x/g1a/268697011/input/G1A_HS_y.tif',
                                                'D:/work2026/G1A_MV_scene_B_long.tif', '/s/g1a/1707/input/G1A_MV_c.tif')]),
              ((os.path.join('V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a', '269468481121'),
                '/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/269468481121'),
               'V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a', 'V:/ICIGDev/GPUPOC/input/dqe/g1a/G1A_MV_G_17DEC2026_A',
               'V:/ICIGDev/GPUPOC/input/dqe/g1a', ['268697011', 'G1A_MV_scene_B_long', 'G1A_MV_c']))
        w._pack_queue = []
        w._pack_queue_changed()
        for set_ in ('set10', 'set11'):
            pq = w.pack_dialog(run=False)
            pq.local.setText('V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a\\' + set_)
            pq._queue_accept()
        started = []
        orig_item = w._start_pack_item
        w._start_pack_item = lambda args, job, dest, dry: started.append(dest) or True
        try:
            w._pack_queue_start()                 # the first one
            w._pack_next()                        # as _finished does after it
            w._pack_next()                        # queue empty: done
        finally:
            w._start_pack_item = orig_item
        tfd = os.path.join(tempfile.mkdtemp(), 'truth', 'G1A_MV_prod7')
        os.makedirs(tfd)
        open(os.path.join(tfd, 'pts_band4.csv'), 'w').close()
        old_in, old_truth = w.in_path.text(), w.truth_path.text()
        w.truth_path.setText('')
        w.truth_folder.setText(os.path.dirname(tfd))
        w.in_path.setText('/x/G1A_MV_prod7.tif')
        found = (w.truth_file(), w.truth_found.text())
        w.truth_folder.setText('')
        w.in_path.setText(old_in)
        w.truth_path.setText(old_truth)
        check('gui: no ground truth CSV chosen -> the input\'s own from the truth folder (by its file name), shown',
              (os.path.basename(found[0]), 'pts_band4.csv' in found[1]), ('pts_band4.csv', True))
        tdlg = w.truthcheck_dialog(run=False)
        tdlg.folders.clear()
        tdlg._add('V:/ICIGDev/GPUPOC/output')
        tdlg._add('D:/g1a/automatch')
        tdlg.truth_folder.setText('D:/g1a/truth')
        targs = tdlg.args()
        check('gui: Compare with truth over server and workstation jobs, truth from a truth folder, final points redone',
              (targs[:3], targs[targs.index('--truth-folder') + 1], '--redo-final' in targs, '--all' in targs,
               '--share-local' in targs), (['truthcheck', 'V:/ICIGDev/GPUPOC/output', 'D:/g1a/automatch'],
                                            'D:/g1a/truth', True, False, True))
        tdlg.close()
        import tempfile as _tf
        tdir = _tf.mkdtemp(prefix='tcfiles_')
        fa, fb = os.path.join(tdir, 'theirs_1707.csv'), os.path.join(tdir, 'RIVAL_FINAL_band4_96px.csv')
        for q in (fa, fb):
            with open(q, 'w') as fh:
                fh.write('In_Lon,In_Lat,Ref_Lon,Ref_Lat\n')
        tdlg = w.truthcheck_dialog(run=False)
        tdlg.folders.clear()
        tdlg._add_files([fa, fb])
        tdlg.truth_folder.setText('D:/g1a/truth')
        tdlg.truth_file.setText('')
        refused = []
        orig_w = G.QtWidgets.QMessageBox.warning
        G.QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: refused.append(a[-1]))
        try:
            tdlg._ok()
        finally:
            G.QtWidgets.QMessageBox.warning = orig_w
        tdlg.truth_file.setText(os.path.join(tdir, 'pts_1707.csv'))
        fargs = tdlg.args()
        check('gui: Compare with truth takes point files (another tool\'s and the job\'s RIVAL CSV), each scored '
              'against the one truth file it then needs',
              (fargs[1:3], fargs[fargs.index('--truth') + 1].endswith('pts_1707.csv'),
               bool(refused) and 'one truth' in refused[0]), ([fa, fb], True, True))
        check('gui: with point files alone, the two job ticks are greyed out and not passed (no final points redone '
              'with the truth)', (tdlg.redo.isEnabled(), '--redo-final' in fargs, '--all' in fargs),
              (False, False, False))
        tdlg.close()
        cdlg = w.collect_dialog(run=False)
        cdlg.folder.setText('V:/ICIGDev/GPUPOC/output')
        cdlg.jobs.setText('1690-1710')
        cdlg.to.setText('D:/upload')
        cdlg.split.setValue(1.8)
        cdlg.take['CLOUDMASKED'].setChecked(True)
        cdlg.extras.setChecked(False)
        cdlg.take['FILTERED'].setChecked(False)
        check('gui: Tools -> Collect files for upload: the job folders, the jobs, where to, the log split size',
              (cdlg.args(), any(a.text() == 'Collect files for upload…' for a in w.menuBar().actions()[0].menu().actions())),
              (['collect', 'V:/ICIGDev/GPUPOC/output', '--to', 'D:/upload', '--jobs', '1690-1710', '--split-mb', '1.8',
                '--filtered', 'CLOUDMASKED'],
               True))
        cdlg.close()
        fdlg = w.filter_dialog(run=False)
        fdlg.folder.setText('V:/ICIGDev/GPUPOC/output')
        fa0 = fdlg.args()
        fdlg.classes.setCurrentIndex(1)
        fa1 = fdlg.args()
        check('gui: Filter points masks the job\'s own cloud classes, or thick cloud only when chosen',
              ('--classes' in fa0, fa1[fa1.index('--classes') + 1:fa1.index('--classes') + 2]), (False, ['1']))
        fdlg.blind.setChecked(False)
        fb0 = fdlg.args()
        fdlg.blind.setChecked(True)
        fb1 = fdlg.args()
        check('gui: Filter points picks its top methods without the truth when asked (blind, to compare with another '
              'tool)', ('--rank-by' in fb0, fb1[fb1.index('--rank-by') + 1] if '--rank-by' in fb1 else ''),
              (False, 'agreement'))
        fdlg.close()
        fn = G.FilterDialog(w.settings, w)           # not through filter_dialog: accepting must not start a run here
        fn.folder.setText(tempfile.gettempdir())
        fn.cloud.setChecked(False)
        fn.interior.setChecked(False)
        fn.agree_levels.setText('3, 5, 8')
        warned = []
        orig_w = G.QtWidgets.QMessageBox.warning
        G.QtWidgets.QMessageBox.warning = staticmethod(lambda *a_, **k_: warned.append(a_[-1]))
        try:
            fn._ok()
            no_filter = (fn.result() == int(G.QtWidgets.QDialog.DialogCode.Accepted
                                             if hasattr(G.QtWidgets.QDialog, 'DialogCode') else G.QtWidgets.QDialog.Accepted),
                         list(warned))
            fna = fn.args()
            fn.agree_levels.setText('3, five')
            fn.setResult(0)
            fn._ok()
            bad = (fn.result(), len(warned))
        finally:
            G.QtWidgets.QMessageBox.warning = orig_w
        check('gui: Filter points runs with neither filter ticked (every match kept, the cross-check redone into '
              'UNFILTERED/); agreeing levels go to it; levels that are not numbers are refused',
              (no_filter, '--no-cloud' in fna and '--no-interior' in fna, fn.out_folder(),
               fna[fna.index('--agree-levels') + 1:fna.index('--agree-levels') + 4], bad),
              ((True, []), True, 'UNFILTERED', ['3', '5', '8'], (0, 1)))
        fn.agree_levels.setText('3, 5, 8')
        fn.agree_top.setValue(10)
        fn.report.setChecked(False)
        fn.redo.setChecked(True)
        fnb = fn.args()
        check('gui: Filter points over many jobs: how many detectors the agreeing levels compare, no report, jobs '
              'filtered before done again only when asked (by default read back: a run cut off goes on)',
              (('--agree-top' in fna, '--no-report' in fna, '--recompute' in fna),
               fnb[fnb.index('--agree-top') + 1] if '--agree-top' in fnb else '', '--no-report' in fnb,
               '--recompute' in fnb),
              ((False, False, False), '10', True, True))
        warned = []
        G.QtWidgets.QMessageBox.warning = staticmethod(lambda *a_, **k_: warned.append(a_[-1]))
        try:
            fn.jobs.setText(os.path.join(tempfile.gettempdir(), 'OUR_JOBS_not_there.txt'))
            fn.setResult(0)
            fn._ok()
            missing_jobs = (fn.result(), any('no such file' in str(m) for m in warned))
        finally:
            G.QtWidgets.QMessageBox.warning = orig_w
        btns = [b.text() for b in fn.jobs.parentWidget().findChildren(G.QtWidgets.QPushButton)]
        check('gui: Filter points takes a file of job numbers (File… beside Jobs, e.g. log/OUR_JOBS.txt); a file '
              'that is not there is refused before anything runs',
              ('File…' in btns, missing_jobs), (True, (0, True)))
        fn.truth_folder.setText(tempfile.gettempdir())
        fnt = fn.args()
        check('gui: Filter points takes a truth folder here, for jobs whose truth file was deleted with its input',
              fnt[fnt.index('--truth-folder') + 1] if '--truth-folder' in fnt else '', tempfile.gettempdir())
        fn.close()
        nd = w.neighbour_dialog(run=False)
        nd.folder.setText(tempfile.gettempdir())
        nd.jobs.setText(os.path.join(HERE, 'log', 'OUR_JOBS.txt'))
        nd.src.setCurrentIndex(nd.src.findData('UNFILTERED'))
        nd.neighbours.setValue(32)
        nd.k.setValue(3.0)
        nd.final_points.setValue(-1)
        nd.truth_folder.setText(tempfile.gettempdir())
        nd.redo.setChecked(True)
        na = nd.args()
        nd.final_points.setValue(0)
        nd.all_sets.setChecked(True)
        nb2 = nd.args()
        opt = lambda a_, k_: a_[a_.index(k_) + 1] if k_ in a_ else None
        warned = []
        G.QtWidgets.QMessageBox.warning = staticmethod(lambda *a_, **k_: warned.append(a_[-1]))
        try:
            nd.jobs.setText(os.path.join(tempfile.gettempdir(), 'OUR_JOBS_not_there.txt'))
            nd.setResult(0)
            nd._ok()
            bad_jobs = (nd.result(), any('no such file' in str(m) for m in warned))
        finally:
            G.QtWidgets.QMessageBox.warning = orig_w
        nb_btn = [b for b in w.findChildren(G.QtWidgets.QPushButton) if b.text() == 'Neighbour filter…']
        check('gui: Neighbour filter… beside Filter points: its settings go to automatch_job neighbours (the sets of '
              "UNFILTERED/, 32 neighbours, k 3, the job's final points unless given, 0: none; the truth folder; do "
              'again); a jobs file that is not there is refused',
              (na[0], opt(na, '--from'), opt(na, '--neighbours'), opt(na, '--k'), '--final-points' in na,
               opt(na, '--truth-folder'), '--recompute' in na, str(opt(na, '--jobs')).endswith('OUR_JOBS.txt'),
               opt(nb2, '--final-points'), '--all-sets' in nb2, bad_jobs, len(nb_btn)),
              ('neighbours', 'UNFILTERED', '32', '3', False, tempfile.gettempdir(), True, True, '0', True, (0, True), 1))
        nd.close()
        tcmd = w.train_tool(start=False)
        check('gui: Train matchers opens gcp_train\'s window as its own program (found beside g1a_automatch)',
              (bool(tcmd) and tcmd[-1].replace('\\', '/').endswith('gcp_train/gcp_train_gui.py'),
               any(b.text() == 'Train matchers…' for b in w.findChildren(G.QtWidgets.QPushButton))), (True, True))
        w._pack_queue = []
        w._pack_queue_changed()
        w.win_auto.setChecked(True)
        pq = w.pack_dialog(run=False)
        pq.local.setText('V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a\\set20')
        pq.gpu_mb.setValue(24000)
        pq._queue_accept()
        w.pack_queue_list.setCurrentRow(-1)
        ed0 = w._pack_queue_edit(run=False)          # Edit opens the Pack dialog itself (nothing selected: the first)
        ed0_shown = (ed0 is not None and ed0.local.text().endswith('set20'), ed0.gpu_mb.value(),
                     ed0.win_auto.isChecked(), ed0.btn_ok_text() if hasattr(ed0, 'btn_ok_text') else None,
                     ed0.btn_in_window is not None)
        ed0.win_auto.setChecked(False)
        ed0.win_edit.setText('512, 1024')
        ed0.accept()
        check('gui pack queue: Edit opens the Pack dialog with the pack\'s settings (the first when none is selected); '
              'its window sizes changed there (auto -> 512, 1024) and saved in its place',
              (ed0_shown, w._pack_queue[0]['job']['window_sizes'], len(w._pack_queue)),
              ((True, 24000, True, None, True), [512, 1024], 1))
        w._pack_queue_in_window(w._pack_queue[0])     # 'Other job settings…': the job back in this window
        w.win_auto.setChecked(False)
        w.windows.setText('2048')
        ed = w._pack_queue_save(run=False)
        edited_args = (ed.local.text().endswith('set20'), ed.gpu_mb.value(), ed.btn_queue.isVisible())
        ed.accept()
        saved = w._pack_queue[0]
        check('gui pack queue: a queued pack edited (its job back in the window: window size 2048) and saved in its '
              'place with its pack settings; the window size auto or given',
              (edited_args, saved['job']['window_sizes'], len(w._pack_queue), saved['args'][saved['args'].index('--gpu-mb') + 1],
               w.btn_pack_save.isVisible()),
              ((True, 24000, False), [2048], 1, '24000', False))
        import automatch_presets as _Pk
        keep_sel = w.get_job()
        w.kt_test.setChecked(True)
        kj = w.get_job()
        kp = {d: v.get('api.detect_threshold') for d, v in kj['detector_params'].items() if d in _Pk.KT_TEST_METHODS}
        others = [d for d in kj['detectors'] if d not in _Pk.KT_TEST_METHODS and
                  'api.detect_threshold' in (kj['detector_params'].get(d) or {})]
        w.kt_test.setChecked(False)
        w.set_job(kj)
        check('gui: the threshold test gives the ticked imcui keypoint methods every test threshold (no other '
              'detector); a saved test job ticks the box again, its thresholds not kept as settings',
              (all(v == _Pk.KT_TEST_VALUES for v in kp.values()), others, w.kt_test.isChecked(),
               any('api.detect_threshold' in (v or {}) for v in w.detector_params.values())),
              (True, [], bool(kp), False))
        w.kt_test.setChecked(False)
        w.set_job(keep_sel)
        w.kp_test.setChecked(True)
        kpj = w.get_job()
        w.kp_test.setChecked(False)
        w.set_job(kpj)
        check('gui: the keypoint test is in the full window (5000 per MP, one window, resolved when run or packed); '
              'a saved test job ticks it again', (kpj['keypoint_test_per_mp'], w.kp_test.isChecked()), (5000, True))
        w.kp_test.setChecked(False)
        w.set_job(keep_sel)
        w.win_auto.setChecked(True)
        check('gui: window sizes auto by default; ticked -> the job says auto',
              w.get_job()['window_sizes'], ['auto'])
        w._pack_queue = []
        w._pack_queue_changed()
        check('gui pack queue: packs queued with their settings, run one after another, the queue kept',
              ([d.replace('\\', '/').rsplit('/', 1)[-1] for d in started], w._pack_queue, w._pack_queue_on,
               json.loads(w.settings.value('pack_queue'))),
              (['set10', 'set11'], [], False, []))
        qdir = tempfile.mkdtemp()
        saved_rq = list(w._run_queue)
        w._run_queue = []
        for k_, (inp_, truth_) in enumerate((('/d/G1A_MV_G_17DEC2026_A/BAND4.tif', ''),
                                             ('/d/G1A_MV_scene_B_long.tif', '/t/pts_band4.csv'))):
            jq_ = dict(w.get_job(), input_path=inp_, truth_csv=truth_, output_dir=f'/o/run{k_}')
            pth = os.path.join(qdir, f'job{k_}.json')
            json.dump(jq_, open(pth, 'w'))
            w._run_queue.append({'path': pth, 'output': f'/o/run{k_}', 'name': os.path.basename(inp_), 'not_before': ''})
        started = []
        orig_item = w._start_pack_item
        w._start_pack_item = lambda args, job, dest, dry: started.append((dest, args)) or True
        try:
            pr = w.pack_run_queue(run=False)
            pr.local.setText('V:\\ICIGDev\\GPUPOC\\input\\dqe\\g1a\\setQ')
            pr.truth_folder.setText('/t/truths')
            pr._accept()
            w._pack_next()                        # as _finished does after the first
            w._pack_next()
        finally:
            w._start_pack_item = orig_item
            w._run_queue = saved_rq
            w._queue_changed()
        names_ = [d.replace('\\', '/').rsplit('/', 1)[-1] for d, _ in started]
        a0, a1 = started[0][1], started[1][1]
        check('gui: the queued runs packed for the server (Pack these for the server…): the Pack dialog once, each '
              'run into its own subfolder named after its scene, the server path alike, the truth folder only for '
              'the run without a truth file; they leave the run queue',
              (names_, a0[a0.index('--server-dir') + 1], '--truth-folder' in a0, '--truth-folder' in a1,
               pr.windowTitle(), w._pack_queue),
              (['G1A_MV_G_17DEC2026_A', 'G1A_MV_scene_B_long'],
               '/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/setQ/G1A_MV_G_17DEC2026_A', True, False,
               'Pack the 2 queued run(s) for the GPU server', []))
        pr.close()
        fd_ = G.FilterDialog(w.settings, w)
        fd_.folder.setText(tempfile.gettempdir())
        fd_.cell_px.setText('64')
        fd_.final_points.setValue(30)
        fa = fd_.args()
        fd_.cell_px.setText('auto')
        fa_auto = fd_.args()
        check('gui filter: the consistent-points settings go to the filter (levels, refined points, top 10 by '
              'default / agree); cells auto: each job\'s own (no --cell-px)',
              (fa[fa.index('--cell-px') + 1], fa[fa.index('--final-points') + 1], fa[fa.index('--top') + 1],
               '--cell-px' in fa_auto),
              ('64', '30', '10', False))
        fd_.close()
        pd_.close()
        w._show_truth({'event': 'truth', 'n_truth': 3, 'files': {}, 'top': [
            {'rank': 1, 'channel': 'band1', 'detector': 'sift', 'matcher_family': 'lgm',
             'best_matcher_setting': 'lgm', 'ransac': 'magsac2', 'truth_rmse_m': 12.5,
             'truth_reached': 3, 'truth_total': 3}]})
        check('gui: truth ranking shown and summarised',
              (w._last_truth_dialog.table.rowCount(), 'sift + lgm' in w.lbl_status.text()), (1, True))
        w._last_truth_dialog.close()
    finally:
        if w.proc is not None:
            w.proc.kill()
            w.proc.waitForFinished(5000)
        w.close()


def test_imcui_mock():
    """imcui bridge against a mock imcui (real registry shapes) and the full
    catalogue: kornia-covered rows refused with the kornia replacement named,
    rows the installed imcui lacks reported, the rest registered and runnable."""
    import types
    import numpy as np
    sp = {'output': 'f-sp', 'model': {'name': 'superpoint', 'max_keypoints': 4096, 'nms_radius': 4},
          'preprocessing': {'grayscale': True}}
    feat = {'superpoint_max': sp, 'aliked-n16': {'output': 'f-a', 'model': {'name': 'aliked'}, 'preprocessing': {}},
            'disk': {'output': 'f-d', 'model': {'name': 'disk'}, 'preprocessing': {}},
            'sift': {'output': 'f-s', 'model': {'name': 'sift', 'rootsift': True}, 'preprocessing': {}},
            'dedode': {'output': 'f-dd', 'model': {'name': 'dedode'}, 'preprocessing': {}},
            'rootsift': {'output': 'f-r', 'model': {'name': 'dog', 'descriptor': 'rootsift'}, 'preprocessing': {}},
            'hardnet': {'output': 'f-h', 'model': {'name': 'dog', 'descriptor': 'hardnet'}, 'preprocessing': {}},
            'r2d2': {'output': 'f-r2', 'model': {'name': 'r2d2'}, 'preprocessing': {}}}

    def lg(f):
        return {'output': 'm', 'model': {'name': 'lightglue', 'features': f}, 'preprocessing': {}}
    match = {'superpoint-lightglue': lg('superpoint'), 'aliked-lightglue': lg('aliked'),
             'disk-lightglue': lg('disk'), 'sift-lightglue': lg('sift'),
             'superglue': {'output': 'm', 'model': {'name': 'superglue'}, 'preprocessing': {}},
             'NN-mutual': {'output': 'm', 'model': {'name': 'nearest_neighbor', 'do_mutual_check': True},
                           'preprocessing': {}},
             'adalam': {'output': 'm', 'model': {'name': 'adalam'}, 'preprocessing': {}}}
    dense = {n: {'output': 'm', 'model': {'name': n}, 'preprocessing': {}}
             for n in ('loftr', 'eloftr', 'aspanformer', 'roma', 'dkm', 'xfeat_dense', 'xfeat_lightglue')}
    dense['minima_loftr'] = {'output': 'm', 'model': {'name': 'loftr', 'model_name': 'minima_loftr.ckpt'},
                             'preprocessing': {}}

    class API:
        def __init__(self, conf, device, detect_threshold, max_keypoints, match_threshold):
            self.max_keypoints = max_keypoints

        def __call__(self, a, b):
            ys, xs = np.mgrid[20:a.shape[0] - 20:25, 20:a.shape[1] - 20:25]
            k0 = np.stack([xs.ravel(), ys.ravel()], 1).astype(float)
            return {'mkeypoints0_orig': k0, 'mkeypoints1_orig': k0 + [7.0, -4.0]}

    mods = {'imcui': types.ModuleType('imcui'), 'imcui.api': types.ModuleType('imcui.api'),
            'imcui.hloc': types.ModuleType('imcui.hloc')}
    mods['imcui.api'].ImageMatchingAPI = API
    for sub, confs in (('extract_features', feat), ('match_features', match), ('match_dense', dense)):
        m = types.ModuleType('imcui.hloc.' + sub)
        m.confs = confs
        mods['imcui.hloc.' + sub] = m
        setattr(mods['imcui.hloc'], sub, m)
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        import automatch_engine as E
        import automatch_imcui as IM
        IM._API = None
        res = IM.register_imcui_detectors()
        check('imcui: registered only what kornia lacks (MINIMA-LoFTR exempt: other weights)',
              sorted(res['registered']),
              ['imw-aspanformer', 'imw-dkm', 'imw-eloftr', 'imw-minima-loftr', 'imw-r2d2-nn', 'imw-roma',
               'imw-sp-lg', 'imw-sp-nn', 'imw-sp-sg', 'imw-xfeat-lg'])
        by_kind = {}
        for row in res['not_offered']:
            by_kind.setdefault(row['kind'], {})[row['tag']] = row
        check('imcui: kornia-covered rows refused', sorted(by_kind.get('kornia', {})),
              ['aliked-lg', 'dedode-nn', 'disk-adalam', 'disk-lg', 'hardnet-nn', 'loftr',
               'rootsift-nn', 'sift-lg', 'xfeat-dense'])
        use = {t: r['use'] for t, r in by_kind.get('kornia', {}).items()}
        check('imcui: refusals name the kornia replacement',
              (use['hardnet-nn'], use['rootsift-nn'], use['disk-lg'], use['sift-lg'], use['disk-adalam'],
               use['xfeat-dense']),
              ("'dog' (descriptor hardnet) with mnn", "'sift' (RootSIFT on) with mnn", "'disk' with lgm",
               "'sift' with lgm", "'disk' with ada", "'xfeatstar'"))
        unavailable = by_kind.get('unavailable', {})
        check('imcui: rows the installed imcui lacks are reported',
              ('rord-nn' in unavailable and 'omniglue' in unavailable
               and 'not in the installed imcui' in unavailable['rord-nn']['reason']), True)
        check('imcui: every catalogue row is either offered or explained',
              len(res['registered']) + len(res['not_offered']), len(__import__('imw_configs').catalog_rows()))
        m = E.build_detector('imw-sp-lg', E.PipelineConfig(num_features=100))
        rng = np.random.default_rng(0)
        img = rng.random((300, 300)).astype('float32') * 100 + 1
        meta = {'x01': 1000.0, 'y01': 5000.0, 'xres1': 10.0, 'yres1': -10.0, 'x02': 0.0, 'y02': 5000.0,
                'xres2': 10.0, 'yres2': -10.0, 'nisar_crop_row_offset': 0, 'nisar_crop_col_offset': 0,
                'pair_id': 1, 'nisar_pol': 'band1', 's1_ref_tag': 'C1'}
        rec = m._process_single_window(img, img, 0, 0, 0, 0, meta, 'internal', None, 0.0, 0.0)
        check('imcui: window record built', rec is not None and len(rec['X1']) > 10)
        if rec:
            dx = float(np.median(np.array(rec['X1']) - np.array(rec['X2'])))
            dy = float(np.median(np.array(rec['Y1']) - np.array(rec['Y2'])))
            check('imcui: map offset from pixel shift', (round(dx, 3), round(dy, 3)), (930.0, -40.0))
            check('imcui: file id parses', E.MatchStatistics._parse_filename(
                rec['file_id'] + '_aff_magsac_2_0.99_.csv')['detector'], 'imw-sp-lg')

        class OOMOnLarge:     # a model that runs out of GPU memory above 400 px
            def __init__(self, inner):
                self.inner, self.sizes = inner, []

            def __call__(self, a, b):
                self.sizes.append(a.shape[0])
                if a.shape[0] > 400:
                    raise E.th.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate 12.88 GiB')
                return self.inner(a, b)
        import rasterio
        tmpd = tempfile.mkdtemp(prefix='imcui_tiles_')
        try:
            timg, _ = _texture(600, seed=7)
            pin, pref = os.path.join(tmpd, 'in.tif'), os.path.join(tmpd, 'ref.tif')
            _write_tif(pin, timg, 500000.0, 1600000.0)
            _write_tif(pref, timg, 500000.0, 1600000.0)
            m2 = E.build_detector('imw-sp-lg', E.PipelineConfig(window_size=600, num_features=2000))
            m2._ensure_api()
            m2.api = first = OOMOnLarge(m2.api)
            with rasterio.open(pin) as a, rasterio.open(pref) as b:
                recs = m2._process_windows_from_disk(a, b, _pair_meta(a, b), {'windows': [(0, 0, 600, 600)]},
                                                     'internal', None)
            pooled = recs[0] if len(recs) == 1 else None
            check('imcui: out of memory at 600 px -> 300 px tiles, the model rebuilt with a quarter of '
                  'the keypoints, matches pooled into the window',
                  (first.sizes[:1], m2.gpu_window, getattr(m2.api, 'max_keypoints', None),
                   pooled is not None and min(pooled['x1']) < 300 < max(pooled['x1'])
                   and min(pooled['y1']) < 300 < max(pooled['y1'])),
                  ([608], 300, 1000, True))
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)
            E.GPU_WINDOWS.clear()
        # per-model parameters come from the registry conf; overridden keys hidden
        names = [p.name for p in E.detector_param_specs('imw-sp-lg')]
        check('imcui params: thresholds + registry keys, API-owned keys hidden',
              (names[:2], 'feature.nms_radius' in names, 'feature.max_keypoints' in names),
              (['api.detect_threshold', 'api.match_threshold'], True, False))
        vs = E.build_variants('imw-sp-lg', E.PipelineConfig(num_features=100),
                              {'feature.nms_radius': [3, 4], 'api.match_threshold': [0.3]})
        check('imcui variants: one per combination, distinct names',
              len({v.get_filename_prefix() for v in vs}), 2)
        v0 = vs[0]
        check('imcui override reaches the conf',
              (v0.imw_conf['feature']['model']['nms_radius'], v0.match_threshold,
               v0.imw_conf['matcher']['model']['match_threshold']), (3, 0.3, 0.3))
        check("imcui conf carries both 'dense' and 'standalone'",
              (v0.imw_conf['dense'], v0.imw_conf['standalone']), (False, False))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        try:
            import automatch_engine as E
            for k in [k for k in E.EXTERNAL_DETECTORS if k.startswith('imw-')]:
                E.EXTERNAL_DETECTORS.pop(k)
        except Exception:
            pass


def _texture(size=320, seed=3):
    import numpy as np
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    for scale, amp in ((64, 1.0), (16, 0.6), (4, 0.35)):
        small = rng.random((size // scale + 2, size // scale + 2)).astype(np.float32)
        img += amp * cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    for _ in range(size * size // 600):
        cv2.circle(img, (int(rng.random() * size * 16), int(rng.random() * size * 16)),
                   int(rng.integers(2, 9)) * 16, float(rng.random() * 2), -1, lineType=cv2.LINE_AA, shift=4)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = 50 + 1000 * (img - img.min()) / (img.max() - img.min())
    shifted = cv2.warpAffine(img, np.float32([[1, 0, 7], [0, 1, -4]]), (size, size), borderValue=0)
    return img, shifted


_META = {'x01': 0.0, 'y01': 0.0, 'xres1': 1.0, 'yres1': -1.0, 'x02': 0.0, 'y02': 0.0, 'xres2': 1.0,
         'yres2': -1.0, 'nisar_crop_row_offset': 0, 'nisar_crop_col_offset': 0, 'pair_id': 1,
         'nisar_pol': 'band1', 's1_ref_tag': 'C1'}


def _shift_of(rec):
    import numpy as np
    if rec is None:
        return None
    d = np.array(rec['X1']) - np.array(rec['X2'])
    e = np.array(rec['Y1']) - np.array(rec['Y2'])
    return len(d), round(float(np.median(d))), round(float(np.median(e)))


def test_truth_per_band(tmp):
    """Ground truth measured per band: a truth file named with a band suffix
    scores that band, and each other band takes its own sibling file
    (<stem>_band5.csv ...) when there is one, else the job's file."""
    import automatch_truth as T
    d = os.path.join(tmp, 'truth_bands')
    os.makedirs(d)
    for n in ('pts_band4.csv', 'pts_band5.csv', 'pts_B2.csv', 'plain.csv', 'plain_band6.csv'):
        open(os.path.join(d, n), 'w').close()
    b4, plain = os.path.join(d, 'pts_band4.csv'), os.path.join(d, 'plain.csv')
    truth_folder_check(tmp)
    pack_truth_check(tmp)
    auto_windows_check(tmp)
    auto_resolution_check(tmp)
    band_from_truth_name_check(tmp)
    input_folder_check(tmp)
    tif_meta_check(tmp)
    speed_groups_check(tmp)
    threshold_test_check(tmp)
    renamed_log_check(tmp)
    check('truth per band: the suffixes of a channel; the file of each band',
          (T.band_suffixes('band4')[:4],
           os.path.basename(T.truth_for_channel(b4, 'band4')), os.path.basename(T.truth_for_channel(b4, 'band5')),
           os.path.basename(T.truth_for_channel(b4, 'band2')), os.path.basename(T.truth_for_channel(b4, 'band3')),
           os.path.basename(T.truth_for_channel(plain, 'band6')), os.path.basename(T.truth_for_channel(plain, 'band1')),
           T.channel_of_run(os.path.join('out', 'win1024_nfauto', 'band5_toL8', 'filtered_x_y')),
           T.channel_of_run(os.path.join('out', 'HH_toS1', 'filtered_x'))),
          (['band4', 'BAND4', 'band_4', 'b4'], 'pts_band4.csv', 'pts_band5.csv', 'pts_B2.csv', 'pts_band4.csv',
           'plain_band6.csv', 'plain.csv', 'band5', 'HH'))


def truth_folder_check(tmp):
    """A truth folder with many files: product folders with a file per band, flat files, a generic folder."""
    import automatch_truth as T
    import automatch_truthcheck as TC
    root = os.path.join(tmp, 'truth_many')
    for prod in ('G1A_MV_A', 'G1A_MV_B', '269468481121'):
        os.makedirs(os.path.join(root, prod), exist_ok=True)
        for b in (4, 5, 6):
            open(os.path.join(root, prod, f'pts_band{b}.csv'), 'w').close()
    for k in range(47):
        open(os.path.join(root, f'G1A_HS_{k:03d}_B28.csv'), 'w').close()
    os.makedirs(os.path.join(root, 'MV'), exist_ok=True)           # a generic folder: must not match an MV input
    open(os.path.join(root, 'MV', 'notes.csv'), 'w').close()
    open(os.path.join(root, 'MV', 'other.csv'), 'w').close()
    tf = TC.TruthFolder(root)
    a = tf.find('X:/DPS/G1A/MV/G1A_MV_B.tif', ['band5'])
    r = tf.find('/m/input/dqe/g1a/269468481121/input/G1A_MV_x.tif', ['band4'])
    flat = tf.find('/h/G1A_HS_007.tif', ['band28'])
    none = tf.find('X:/DPS/G1A/MV/G1A_MV_unknown.tif', ['band4'])
    sib = T.truth_for_channel(a, 'band6')
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'gcp_train'))
    import consistent as CP
    gi = CP.TruthIndex(root).find('X:/DPS/G1A/MV/G1A_MV_A.tif', 'band4')
    check('truth folder: product folders with a file per band, flat files and a generic folder: each input finds '
          'its own (by file or folder name, its band first, the other bands beside it); a name in several folders '
          'is not used',
          (os.path.relpath(a, root), os.path.relpath(r, root), os.path.basename(flat), none,
           os.path.relpath(sib, root), os.path.relpath(gi, root)),
          (os.path.join('G1A_MV_B', 'pts_band5.csv'), os.path.join('269468481121', 'pts_band4.csv'),
           'G1A_HS_007_B28.csv', '', os.path.join('G1A_MV_B', 'pts_band6.csv'),
           os.path.join('G1A_MV_A', 'pts_band4.csv')))


def pack_truth_check(tmp):
    """Pack: a job without a truth file takes its own from a truth folder (a file per band in a product folder)."""
    import automatch_pack as PK
    root = os.path.join(tmp, 'truth_pack')
    os.makedirs(os.path.join(root, '269468481121'), exist_ok=True)
    for b in (4, 5):
        open(os.path.join(root, '269468481121', f'pts_band{b}.csv'), 'w').close()
    job = {'input_path': '/m/input/dqe/g1a/269468481121/input/G1A_MV_x.tif', 'channels': ['band5'], 'truth_csv': ''}
    j2, note = PK.truth_from_folder(job, root)
    j3, _ = PK.truth_from_folder(dict(job, truth_csv='/own.csv'), root)
    import automatch_job as J
    check('pack: a job naming no truth file takes its own from the truth folder (its band first; the other bands '
          'go with it); a job naming one keeps it',
          (os.path.relpath(j2['truth_csv'], root), [os.path.basename(p) for p in J.truth_files_beside(j2['truth_csv'])],
           j3['truth_csv'], 'truth folder' in note),
          (os.path.join('269468481121', 'pts_band5.csv'), ['pts_band5.csv', 'pts_band4.csv'], '/own.csv', True))
    # the names in use: <request ID>_rival_band<n>.csv, <product>_rival_band<n>.csv
    rv = os.path.join(tmp, 'truth_rival')
    os.makedirs(rv, exist_ok=True)
    for n in ('265270485411_rival_band2.csv', '265270485411_rival_band4.csv',
              'G1A_MV_G_12NOV2026_261112085149_26111206_SPLC00GTD_01_1_rival_band4.csv'):
        open(os.path.join(rv, n), 'w').close()
    jr, _ = PK.truth_from_folder({'input_path': 'X:/DPS/G1A/Incremental_TnE/SAC/265270485411/'
                                                'G1A_ML_G_24NOV2026_261124080540_26112403_SPLC00GTD_02_1.tif',
                                  'channels': ['band4'], 'truth_csv': ''}, rv, 'V:/x/g1a/265270485411')
    jp, _ = PK.truth_from_folder({'input_path': 'X:/a/G1A_MV_G_12NOV2026_261112085149_26111206_SPLC00GTD_01_1.tif',
                                  'channels': [], 'truth_csv': ''}, rv)
    check('truth folder: <request ID>_rival_band<n>.csv and <product>_rival_band<n>.csv found (rival, pts, gt, gcp '
          '... and the band taken off the name), the job\'s band first, the other bands beside it',
          (os.path.basename(jr['truth_csv']), J.truth_bands(jr['truth_csv']), os.path.basename(jp['truth_csv'])),
          ('265270485411_rival_band4.csv', ['band2', 'band4'],
           'G1A_MV_G_12NOV2026_261112085149_26111206_SPLC00GTD_01_1_rival_band4.csv'))
    # the request ID only in the pack's destination folder; a truth file named after the scene ID; hints when none
    flat = os.path.join(tmp, 'truth_flat')
    os.makedirs(flat, exist_ok=True)
    for n in ('265270485411.csv', '261124080540_GCP.csv', 'other_999999999.csv'):
        open(os.path.join(flat, n), 'w').close()
    ml = {'input_path': 'X:/DPS/G1A/ML/G1A_ML_G_24NOV2026_261124080540_26112403_SPLC00GTD_02_1.tif',
          'channels': [], 'truth_csv': ''}
    by_dest, _ = PK.truth_from_folder(ml, flat, 'V:/ICIGDev/GPUPOC/input/dqe/g1a/265270485411')
    os.remove(os.path.join(flat, '265270485411.csv'))
    by_scene, _ = PK.truth_from_folder(ml, flat, 'V:/ICIGDev/GPUPOC/input/dqe/g1a/set9')
    os.remove(os.path.join(flat, '261124080540_GCP.csv'))
    _, why = PK.truth_from_folder(ml, flat, 'V:/ICIGDev/GPUPOC/input/dqe/g1a/set9')
    check('pack: the truth file by the pack\'s destination folder (the request ID); never by a part of the file '
          'name (the scene ID); when none, the closest names are listed',
          (os.path.basename(by_dest['truth_csv']), by_scene.get('truth_csv', ''), 'closest names' in why),
          ('265270485411.csv', '', True))


def auto_windows_check(tmp):
    """Window sizes 'auto': the sensor's, the larger above its truth error level; given sizes kept."""
    import pandas as _pd
    import automatch_job as J
    big = os.path.join(tmp, 'pts_big.csv')
    _pd.DataFrame({'In_X': [525000.0, 501000.0], 'In_Y': [1600000.0, 1610000.0], 'Ref_X': [500000.0, 500000.0],
                   'Ref_Y': [1600000.0, 1610000.0], 'DX_Err': [25000.0, 1000.0],
                   'DY_Err': [0.0, 0.0], 'Row': [1, 2], 'In_Lon': [75.0, 75.1], 'In_Lat': [15.0, 15.1],
                   'Ref_Lon': [74.77, 75.09], 'Ref_Lat': [15.0, 15.1]}).to_csv(big, index=False)
    mv, n1 = J.auto_windows({'input_path': '/d/G1A_MV_x.tif', 'window_sizes': ['auto']})
    hs, _ = J.auto_windows({'input_path': '/d/G1AHS026111205EX000002.tif', 'window_sizes': ['auto']})
    mvb, n2 = J.auto_windows({'input_path': '/d/G1A_MV_x.tif', 'window_sizes': ['auto'], 'truth_csv': big})
    man, n3 = J.auto_windows({'input_path': '/d/G1A_MV_x.tif', 'window_sizes': [512, 1024]})
    unk, _ = J.auto_windows({'input_path': '/d/other.tif', 'window_sizes': ['auto']})
    check('window sizes auto: the sensor\'s (MV 1024, HS 512), the larger above its truth error level (MV 2048 '
          'above 20 km), 1024 for an unknown sensor; sizes given are kept',
          (mv['window_sizes'], hs['window_sizes'], mvb['window_sizes'], man['window_sizes'], unk['window_sizes'],
           'auto' in n1, n3), ([1024], [512], [2048], [512, 1024], [1024], True, ''))


def renamed_log_check(tmp):
    """A job folder whose automatch.log was renamed to be copied
    (automatch_1706.log, or split into automatch_1706aa.log, ab ...): the
    tools still find its pixel size, working CRS, version and whether it
    finished; a new manifest records the pixel size itself."""
    import re
    import automatch_bench as B
    import automatch_cross as X
    import automatch_truth as T
    import pandas as _pd
    head = ('kornia version: 0.8.2\n[Job] automatch 2026.12.14, code 1a2b3c4d (/srv/g1a_automatch)\n'
            '       working_crs: EPSG:32644\n[Job] scene: 2 sweep point(s), working resolution 45.0 m, RANSAC\n')
    tail = '... matching ...\n[Job] done in 12.3 min; manifest RUN_MANIFEST.csv\n'

    def job(name, logs, manifest_res=None):
        d = os.path.join(tmp, 'renamed_logs', name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'job_used.json'), 'w') as f:
            json.dump({'input_path': '/maintenance/unreachable/G1A_MV_G_X.tif', 'output_dir': '/maintenance/out'}, f)
        row = {'sweep': 'win1024_nfauto', 'working_crs': 'EPSG:32644'}
        if manifest_res:
            row['resolution_m'] = manifest_res
        _pd.DataFrame([row]).to_csv(os.path.join(d, 'RUN_MANIFEST.csv'), index=False)
        for fname, text in logs.items():
            with open(os.path.join(d, fname), 'w') as f:
                f.write(text)
        return d
    one = job('1706', {'automatch_1706.log': head + tail})
    split = job('1707', {'automatch_1707aa.log': head + 'x' * 1000, 'automatch_1707ab.log': tail})
    nolog = job('1708', {}, manifest_res=180.0)
    orig = job('1709', {'automatch.log': head + tail})
    got = [(T.job_resolution(d), T.crs_from_log(d), X.job_state(d), B._log_resolution(d)) for d in (one, split, orig)]
    # every uploaded file renamed in place (job_used_1710.json, TRUTH_RANKING_1710.csv, CLOUD_PARAMS_<t>_1710.txt,
    # the log in parts): the tools find the job and read the usual names again (copied back); an upload folder
    # with several jobs' files is left alone
    import automatch_truthcheck as TC
    import automatch_collect as CO
    par = os.path.join(tmp, 'renamed_all')
    rj = os.path.join(par, 'output1710')
    os.makedirs(rj, exist_ok=True)
    with open(os.path.join(rj, 'job_used_1710.json'), 'w') as f:
        json.dump({'input_path': '/maintenance/x/G1A_MV_G_X.tif', 'target_resolution': 45.0}, f)
    _pd.DataFrame([{'sweep': 'win1024_nfauto', 'working_crs': 'EPSG:32644'}]).to_csv(
        os.path.join(rj, 'RUN_MANIFEST.csv'), index=False)
    _pd.DataFrame([{'rank': 1, 'detector': 'disk', 'truth_rmse_m': 50.0}]).to_csv(
        os.path.join(rj, 'TRUTH_RANKING_1710.csv'), index=False)
    open(os.path.join(rj, 'CLOUD_PARAMS_20261219_073035_1710.txt'), 'w').write('thick_pct: 12\n')
    open(os.path.join(rj, 'automatch_1710aa.log'), 'w').write(head)
    open(os.path.join(rj, 'automatch_1710ab.log'), 'w').write(tail)
    up = os.path.join(tmp, 'renamed_upload')
    os.makedirs(up, exist_ok=True)
    for j in ('1690', '1691'):
        open(os.path.join(up, f'job_used_{j}.json'), 'w').write('{}')
        open(os.path.join(up, f'automatch_{j}.log'), 'w').write(head)
    import contextlib as _cl
    import io as _io
    with _cl.redirect_stdout(_io.StringIO()) as _buf:
        runs = TC.run_folders(par)
        state = X.job_state(rj)
        T.restore_names(up)
    restored = sorted(n for n in os.listdir(rj) if not re.search(r'_1710', n))
    log_ok = open(os.path.join(rj, 'automatch.log')).read() == head + tail
    # collect: the upload files of a normal job folder, named by its job, the job folder unchanged
    nj = job('output1720', {'automatch.log': head + tail})
    _pd.DataFrame([{'rank': 1}]).to_csv(os.path.join(nj, 'TRUTH_RANKING.csv'), index=False)
    _pd.DataFrame([{'detector': 'disk'}]).to_csv(os.path.join(nj, 'PERFORMANCE.csv'), index=False)
    open(os.path.join(nj, 'CLOUD_PARAMS_20261220_010101.txt'), 'w').write('x\n')
    os.makedirs(os.path.join(nj, 'CLOUDFREE'), exist_ok=True)               # an earlier version's name
    _pd.DataFrame([{'rank': 1}]).to_csv(os.path.join(nj, 'CLOUDFREE', 'TRUTH_RANKING.csv'), index=False)
    _pd.DataFrame([{'job': 'x'}]).to_csv(os.path.join(nj, 'CLOUDFREE', 'CLOUDFREE_SUMMARY.csv'), index=False)
    before = sorted(os.listdir(nj))
    dest = os.path.join(tmp, 'collected')
    with _cl.redirect_stdout(_io.StringIO()):
        rows = CO.collect(nj, dest)                 # the four needed: log, job_used, TRUTH_RANKING, PERFORMANCE
        CO.collect(nj, os.path.join(tmp, 'collected_split'), split_mb=0.0001)
        CO.collect(nj, os.path.join(tmp, 'collected_all'), extras=True, filtered=['CLOUDMASKED'])   # ~100 bytes: parts
    check('files renamed in a job folder to be copied (job_used_1710.json, TRUTH_RANKING_1710.csv, the log in '
          'parts ...): the job is found and the usual names copied back (the renamed stay); an upload folder of '
          'several jobs is left alone; collect copies a job\'s upload files named by its job, the job folder '
          'unchanged, the log split into parts when asked; extras and the cloud-masked results (earlier name '
          'CLOUDFREE/ too) only when asked',
          ([os.path.basename(r) for r in runs], state, restored, log_ok, sorted(os.listdir(up)),
           sorted(os.listdir(dest)), sorted(os.listdir(nj)) == before,
           sorted(n for n in os.listdir(os.path.join(tmp, 'collected_split')) if n.startswith('automatch_'))[:2],
           rows[0]['job'], sorted(os.listdir(os.path.join(tmp, 'collected_all')))[:3]),
          (['output1710'], 'finished', ['CLOUD_PARAMS_20261219_073035.txt', 'RUN_MANIFEST.csv', 'TRUTH_RANKING.csv',
                                        'automatch.log', 'job_used.json'], True,
           ['automatch_1690.log', 'automatch_1691.log', 'job_used_1690.json', 'job_used_1691.json'],
           ['PERFORMANCE_1720.csv', 'TRUTH_RANKING_1720.csv', 'automatch_1720.log', 'job_used_1720.json'], True, ['automatch_1720aa.log', 'automatch_1720ab.log'],
           '1720', ['CLOUDFREE_SUMMARY_1720.csv', 'CLOUDFREE_TRUTH_RANKING_1720.csv',
                    'CLOUD_PARAMS_20261220_010101_1720.txt']))
    parts = os.path.join(tmp, 'renamed_logs', 'parts_only')
    os.makedirs(parts, exist_ok=True)
    open(os.path.join(parts, 'automatch_1711aa.log'), 'w').write(head + 'x' * 1000)
    open(os.path.join(parts, 'automatch_1711ab.log'), 'w').write(tail)
    check('a job whose automatch.log was renamed (automatch_1706.log, or split aa / ab): pixel size, working CRS '
          'and "finished" still found (the parts joined back into automatch.log; read as they are, the head from '
          'the first part, the end from the last); a manifest with the pixel size needs no log at all',
          (got, T.job_resolution(nolog), [os.path.basename(p) for p in T.job_logs(split)],
           'working resolution 45.0 m' in T.log_head(parts), b'[Job] done' in T.log_tail(parts)),
          ([(45.0, 'EPSG:32644', 'finished', 45.0)] * 3, 180.0, ['automatch.log'], True, True))


def threshold_test_check(tmp):
    """The threshold test's plot: imcui keypoint methods at several keypoint
    thresholds (-kt<value>, none = imcui's 0.015) in one job, the best per
    method from the truth; the presets give each method one setup at 0.2."""
    import numpy as _np
    import pandas as _pd
    import automatch_presets as P
    import automatch_truthcheck as TC
    d = os.path.join(tmp, 'kt_test')
    os.makedirs(d, exist_ok=True)
    rows = []
    for m, best in (('imw-sfd2-nn', 0.1), ('imw-aliked-lg', 0.2)):
        for kt in P.KT_TEST_VALUES:
            name = m if kt == 0.015 else f'{m}-kt{str(kt).replace(".", "p")}'
            rows.append({'rank': 0, 'channel': 'band4', 'sweep': 'win1024_nfauto', 'detector': name,
                         'matcher': 'internal', 'ransac': 'lmeds45', 'truth_rmse_m': 100 + 400 * abs(kt - best),
                         'truth_reached': 15, 'truth_total': 16, 'sec_per_window': 0.8 - kt})
    for kt in P.KT_TEST_VALUES:              # a method the threshold does not change
        rows.append({'rank': 0, 'channel': 'band4', 'sweep': 'win1024_nfauto',
                     'detector': 'imw-ripe-nn' if kt == 0.015 else f'imw-ripe-nn-kt{str(kt).replace(".", "p")}',
                     'matcher': 'internal', 'ransac': 'lmeds45', 'truth_rmse_m': 300.0, 'truth_reached': 15,
                     'truth_total': 16, 'sec_per_window': 0.5})
    rows.append({'rank': 0, 'channel': 'band4', 'sweep': 'win1024_nfauto', 'detector': 'imw-roma',
                 'matcher': 'internal', 'ransac': 'lmeds45', 'truth_rmse_m': 90, 'truth_reached': 16,
                 'truth_total': 16, 'sec_per_window': 1.0})
    _pd.DataFrame(rows).to_csv(os.path.join(d, 'TRUTH_RANKING.csv'), index=False)
    png = TC.threshold_plot(d)
    out = _pd.read_csv(os.path.join(d, 'THRESHOLD_TEST.csv'))
    bk, flat = TC.best_thresholds(out)
    best = {k: v for k, v in bk.to_dict().items() if k not in flat}
    import automatch_deviation as D
    os.makedirs(os.path.join(tmp, 'kt_logs'), exist_ok=True)
    import shutil as _sh
    _sh.copyfile(os.path.join(d, 'TRUTH_RANKING.csv'), os.path.join(tmp, 'kt_logs', 'TRUTH_RANKING_9001.csv'))
    pooled = D.plot_threshold_tests(os.path.join(tmp, 'kt_logs'), os.path.join(tmp, 'kt_logs', 'THRESHOLD_TESTS.png'))
    # a threshold test run without truth, compared with truth afterwards (truthcheck): its plot drawn then
    import automatch_truth as _Tt
    calls = []
    saved = (_Tt.compare, _Tt.working_crs_of, TC.threshold_plot)
    _Tt.working_crs_of = lambda run: 'EPSG:32644'
    _Tt.compare = lambda *a_, **k_: {}
    TC.threshold_plot = lambda run: calls.append(os.path.basename(run)) or ''
    try:
        import contextlib as _cl2
        import io as _io2
        with _cl2.redirect_stdout(_io2.StringIO()):
            TC.check_run(d, os.path.join(d, 'TRUTH_RANKING.csv'))
    finally:
        _Tt.compare, _Tt.working_crs_of, TC.threshold_plot = saved
    job, _ = P.job_for('MV', '/d/G1A_MV_x.tif', '/r', '/o', '/t/pts_band4.csv', mode='slow')
    kts = {d_: v.get('api.detect_threshold') for d_, v in job['detector_params'].items() if d_ in P.IMCUI_KEYPOINT}
    check('threshold test: THRESHOLD_TEST.png, the best keypoint threshold per imcui method from the truth (dense '
          'ones left out; one the threshold does not change: no effect, not a best); pooled THRESHOLD_TESTS.png; '
          'drawn too when a run is compared with truth afterwards (truthcheck); a preset job runs each at the one measured threshold 0.2, SMNN at 0.9 only',
          (os.path.exists(png), best, flat, bk['imw-ripe-nn'], TC._kt_of('imw-alike-nn-kt0p05-fsp1'),
           set(map(tuple, kts.values())), job['smnn_thresholds'], os.path.basename(pooled), calls),
          (True, {'imw-aliked-lg': 0.2, 'imw-sfd2-nn': 0.1}, ['imw-ripe-nn'], 0.2, ('imw-alike-nn-fsp1', 0.05),
           {(0.2,), (0.015,)}, [0.9], 'THRESHOLD_TESTS.png', ['kt_test']))


def speed_groups_check(tmp):
    """Speed groups from the uploaded logs: each detector's median seconds per
    window per job, then over the jobs (at least 3); re-read when a log is
    added; the built-in table without logs."""
    import pandas as _pd
    import automatch_presets as P
    d = os.path.join(tmp, 'speedlogs')
    os.makedirs(d, exist_ok=True)
    for j, (a, b) in enumerate([(0.3, 6.0), (0.4, 6.2), (0.5, 5.8)]):
        _pd.DataFrame({'detector': ['disk', 'disk_epipolar', 'imw-roma'], 'sec_per_window': [a, a + 0.1, b],
                       'rank': [1, 2, 3]}).to_csv(os.path.join(d, f'TRUTH_RANKING_{900 + j}.csv'), index=False)
    s1, src1 = P.detector_seconds(d)
    _pd.DataFrame({'detector': ['disk', 'imw-roma'], 'sec_per_window': [3.0, 0.2]}).to_csv(
        os.path.join(d, 'TRUTH_RANKING_903.csv'), index=False)
    _pd.DataFrame({'detector': ['disk', 'imw-roma'], 'sec_per_window': [3.0, 0.2]}).to_csv(
        os.path.join(d, 'TRUTH_RANKING_904.csv'), index=False)
    s2, _ = P.detector_seconds(d)
    s3, src3 = P.detector_seconds(os.path.join(tmp, 'no_logs_here'))
    ex = {'imw-rdd-dense': 8.0, 'imw-omniglue': 22.0}
    exc = (P.speed_group('imw-rdd-dense', ex, {'imw-rdd-dense': 3}), P.speed_group('imw-rdd-dense', ex, {'imw-rdd-dense': 37}),
           P.speed_group('imw-omniglue', ex, {'imw-omniglue': 1}))
    rk = P.accuracy_ranks('')
    check('speed groups from the uploaded logs: disk 0.45 s fast, roma 6 s slow (over 5 s), 3 s medium; re-read '
          'after new logs; the built-in table without logs',
          (s1, '3 uploaded job' in src1, P.speed_group('disk', s1), P.speed_group('imw-roma', s1),
           P.speed_group('imw-roma', {'imw-roma': 3.0}), s2['disk'], 'built-in' in src3, P.speed_group('disk', s3)),
          ({'disk': 0.45, 'imw-roma': 6.0}, True, 'fast', 'slow', 'medium', 0.55, True, 'fast'))
    check('speed groups: a 5-10 s detector in the top 20 on accuracy counts as medium (RDD-dense ranked 3rd), not '
          'when it ranks low (37th), nor over 10 s (OmniGlue); ranks read from the logs',
          (exc, bool(rk) == os.path.isdir(P.LOG_DIR), all(isinstance(v, int) for v in rk.values())),
          (('medium', 'slow', 'slow'), True, True))


def tif_meta_check(tmp):
    """A tif chosen itself: its metadata from the tif's own folder only (named
    after the product), not from folders above or beside; a folder of several
    images does not lend one product's BAND_META.txt to another."""
    import numpy as _np
    import rasterio as _rio
    from rasterio.transform import from_origin as _fo
    import automatch_job as J
    import automatch_pack as K
    import automatch_presets as P

    def tif(folder, name):
        os.makedirs(folder, exist_ok=True)
        p = os.path.join(folder, name)
        with _rio.open(p, 'w', driver='GTiff', width=32, height=32, count=1, dtype='uint16', crs='EPSG:4326',
                       transform=_fo(78.0, 20.0, 0.0018, 0.0018)) as d:
            d.write(_np.ones((1, 32, 32), 'uint16'))
        return p
    prod = os.path.join(tmp, 'tifmeta', 'G1AHV026111204EX000004_prod')
    a = tif(os.path.join(prod, 'IMAGE'), 'G1AHV026111204EX000004_S064024_ort.tif')
    with open(os.path.join(prod, 'IMAGE', 'G1AHV026111204EX000004_meta.xml'), 'w') as f:
        f.write('<P><OUTPUT_RESOLUTION>321</OUTPUT_RESOLUTION></P>')
    with open(os.path.join(prod, 'IMAGE', 'G1AHV026111204EX000004.txt'), 'w') as f:
        f.write('Sensor=HV\nOutputResolutionAcross=320.5\n')
    with open(os.path.join(prod, 'BAND_META.txt'), 'w') as f:          # above: not read
        f.write('OutputResolutionAcross=999\n')
    os.makedirs(os.path.join(prod, 'META'), exist_ok=True)
    c = tif(os.path.join(prod, 'IMAGE2'), 'G1AHV026111204EX000009_ort.tif')
    with open(os.path.join(prod, 'META', 'G1AHV026111204EX000009_meta.xml'), 'w') as f:   # beside: not read
        f.write('<P><OUTPUT_RESOLUTION>777</OUTPUT_RESOLUTION></P>')
    shared = os.path.join(tmp, 'tifmeta', 'many')
    b = tif(shared, 'G1AHS026111205EX000001_ort.tif')
    tif(shared, 'G1AHS026111205EX000002_ort.tif')
    with open(os.path.join(shared, 'BAND_META.txt'), 'w') as f:
        f.write('OutputResolutionAcross=191\n')
    ra, wa = P.meta_resolution(a)
    files_a = sorted(os.path.basename(x) for x in K.product_metadata(a))
    jb, nb = J.auto_resolution({'input_path': b})
    check('a tif chosen: its metadata from its own folder only (.txt first: 320.5 m; not the folder above or a '
          'sibling META/), Pack copies both; in a folder of several images another\'s BAND_META.txt is not used',
          (ra, 'OutputResolutionAcross' in wa, files_a, P.product_meta(a).get('Sensor'), P.meta_resolution(c)[0],
           'from the tif' in nb),
          (320.5, True, ['G1AHV026111204EX000004.txt', 'G1AHV026111204EX000004_meta.xml'], 'HV', None, True))


def input_folder_check(tmp):
    """A G1A product folder (or the request folder above it) as the input: its
    GeoTIFF (not a mask / quicklook), read with its .txt / .xml metadata; the
    sensor from the tif's name; Pack copies the metadata too; a NISAR folder
    stays a NISAR folder."""
    import numpy as _np
    import rasterio as _rio
    from rasterio.transform import from_origin as _fo
    import automatch_engine as E
    import automatch_job as J
    import automatch_pack as K
    import automatch_presets as P
    req = os.path.join(tmp, 'X_DPS', '269715041')
    prod = os.path.join(req, 'G1AHS026111205EX000006_S081557_ort')
    os.makedirs(prod, exist_ok=True)

    def tif(name, n):
        p = os.path.join(prod, name)
        with _rio.open(p, 'w', driver='GTiff', width=n, height=n, count=2, dtype='uint16', crs='EPSG:4326',
                       transform=_fo(78.0, 20.0, 0.0018, 0.0018)) as d:
            d.write(_np.ones((2, n, n), 'uint16'))
        return p
    img = tif('G1AHS026111205EX000006_S081557_ort.tif', 64)
    tif('G1AHS026111205EX000006_cloud_mask.tif', 128)            # bigger, but a mask
    with open(os.path.join(prod, 'BAND_META.txt'), 'w') as f:
        f.write('SatID=G1A\nOutputResolutionAcross = 191.5\n')
    with open(os.path.join(prod, 'G1AHS026111205EX000006_meta.xml'), 'w') as f:
        f.write('<P><OUTPUT_RESOLUTION>191.5</OUTPUT_RESOLUTION></P>')
    got_p, note = P.input_raster(prod)
    got_r, _ = P.input_raster(req)
    sc = E.InputScene(req, E.PipelineConfig())
    jr, nr = J.auto_resolution({'input_path': req})
    norm = J.normalize({'input_path': prod})
    meta = sorted(os.path.basename(m) for m in K.product_metadata(img))
    nis = os.path.join(tmp, 'nisar_scene')
    os.makedirs(nis, exist_ok=True)
    open(os.path.join(nis, 'nisar_scene.h5'), 'w').close()
    empty = os.path.join(tmp, 'empty_input')
    os.makedirs(empty, exist_ok=True)
    try:
        P.input_raster(empty)
        err = ''
    except FileNotFoundError as e:
        err = str(e)
    check('input folder: a G1A product folder (or its request folder) -> its GeoTIFF, not the mask; read as a raster '
          'with its metadata (191.5 m), sensor HS from the tif; Pack copies the .txt / .xml; NISAR folder kept; '
          'an empty folder says so',
          (got_p == img, got_r == img, 'input folder' in note, sc.kind, sc.channels, P.sensor_of(req),
           jr['target_resolution'], 'OutputResolutionAcross' in nr, norm['input_path'] == img, meta,
           P.input_raster(nis)[0] == nis, 'No .h5 and no .tif' in err),
          (True, True, True, 'raster', ['band1', 'band2'], 'HS', 191.5, True, True,
           ['BAND_META.txt', 'G1AHS026111205EX000006_meta.xml'], True, True))


def band_from_truth_name_check(tmp):
    """The band the truth file's name ends in (.._band50, ..band50, .._B50), with
    or without a band chosen; full window / Pack / automatch_run alike."""
    import automatch_job as J
    import automatch_presets as P
    d = os.path.join(tmp, 'bandname')
    os.makedirs(d, exist_ok=True)
    paths = {}
    for n in ('265270485411_rival_band50', 'ptsband50', 'pts_B50'):
        paths[n] = os.path.join(d, n + '.csv')
        open(paths[n], 'w').write('In_X,In_Y\n')
    got = [J.channels_from_truth({'truth_csv': p, 'channels': []})[0]['channels'] for p in paths.values()]
    over, note = J.channels_from_truth({'truth_csv': paths['pts_B50'], 'channels': ['band28']})
    names = [P.truth_band(p) for p in paths.values()]
    run, _ = P.job_for('HS', os.path.join(d, 'G1AHS026111205EX000006_ort.tif'), d, d, paths['ptsband50'],
                       ['band28'])
    check('band from the truth file name (.._band50, ..band50, .._B50), also over a band chosen (full window, '
          'Pack, automatch_run)',
          (got, names, over['channels'], 'selected: band28' in note, J.channels_from_truth(run)[0]['channels']),
          ([['band50']] * 3, ['band50'] * 3, ['band50'], True, ['band50']))


def auto_resolution_check(tmp):
    """A lon/lat input: the pixel size from its .txt metadata
    (OutputResolutionAcross), else its .xml (OUTPUT_RESOLUTION), else the
    tif's tags, else the tif's grid in metres; a projected input or a given
    target_resolution unchanged (not the 10 m the run used to take)."""
    import numpy as _np
    import rasterio as _rio
    from rasterio.transform import from_origin as _fo
    import automatch_job as J

    def tif(folder, name, crs='EPSG:4326', px=0.0018, tags=None):
        os.makedirs(folder, exist_ok=True)
        p = os.path.join(folder, name)
        with _rio.open(p, 'w', driver='GTiff', width=40, height=40, count=1, dtype='uint16', crs=crs,
                       transform=_fo(78.0 if crs == 'EPSG:4326' else 500000.0,
                                     20.0 if crs == 'EPSG:4326' else 2200000.0, px, px)) as d:
            d.write(_np.ones((1, 40, 40), 'uint16'))
            if tags:
                d.update_tags(**tags)
        return p
    hv = tif(os.path.join(tmp, 'res_txt'), 'G1AHV026111204EX000004_ort.tif')
    with open(os.path.join(tmp, 'res_txt', 'BAND_META.txt'), 'w') as f:
        f.write('SatID=G1A\nSensor=HV\nOutputResolutionAlong = 330\nOutputResolutionAcross = 318.5\n')
    hs = tif(os.path.join(tmp, 'res_xml'), 'G1AHS026111205EX000006_ort.tif')
    with open(os.path.join(tmp, 'res_xml', 'G1AHS026111205EX000006_meta.xml'), 'w') as f:
        f.write('<?xml version="1.0"?><PRODUCT><SENSOR>HS</SENSOR><OUTPUT_RESOLUTION>191.2</OUTPUT_RESOLUTION></PRODUCT>')
    tg = tif(os.path.join(tmp, 'res_tag'), 'G1AML026111204E_ort.tif', tags={'OUTPUT_RESOLUTION': '1180'})
    grid = tif(os.path.join(tmp, 'res_grid'), 'G1AHS026111205EX000009_ort.tif')
    utm = tif(os.path.join(tmp, 'res_utm'), 'G1AHS_utm.tif', crs='EPSG:32644', px=191.0)
    j1, n1 = J.auto_resolution({'input_path': hv})
    j2, n2 = J.auto_resolution({'input_path': hs})
    j3, n3 = J.auto_resolution({'input_path': tg})
    j4, n4 = J.auto_resolution({'input_path': grid})
    j5, n5 = J.auto_resolution({'input_path': utm})
    j6, n6 = J.auto_resolution({'input_path': hs, 'target_resolution': 100})
    check('working resolution of a lon/lat input: .txt OutputResolutionAcross 318.5, .xml OUTPUT_RESOLUTION '
          '191.2, the tif tag 1180, else the tif grid (~190 m, not 10 m); projected or given unchanged',
          (j1['target_resolution'], 'OutputResolutionAcross' in n1, j2['target_resolution'], 'OUTPUT_RESOLUTION' in n2,
           j3['target_resolution'], 'tif tag' in n3, 150 < j4['target_resolution'] < 230, 'from the tif' in n4,
           j5.get('target_resolution'), n5, j6['target_resolution'], n6),
          (318.5, True, 191.2, True, 1180.0, True, True, True, None, '', 100, ''))


def test_max_error_from_truth(tmp):
    """With a truth file the worst-case error is taken from it: the largest
    total error of its points plus a third, rounded up to the km, at least
    5 km; off, or without a truth file, the stated value stays."""
    import automatch_job as J
    p = os.path.join(tmp, 'truth_maxerr.csv')
    # one point 12 km east and 9 km north at ~23 N: total 15 km
    import math as _m
    lat = 23.0
    dlon = 12.0 / (111.32 * _m.cos(_m.radians(lat)))
    dlat = 9.0 / 110.57
    with open(p, 'w') as f:
        f.write('In_X,In_Y,Ref_X,Ref_Y,Row,In_Lon,In_Lat,Ref_Lon,Ref_Lat\n')
        f.write(f'0,0,0,0,1,{80 + dlon},{lat + dlat},80,{lat}\n')
        f.write(f'0,0,0,0,2,{81 + dlon / 3},{lat},81,{lat}\n')
    j1, n1 = J.max_error_from_truth({'truth_csv': p, 'max_expected_error_m': 100000})
    j2, n2 = J.max_error_from_truth({'truth_csv': p, 'max_expected_error_m': 100000, 'max_error_from_truth': False})
    j3, n3 = J.max_error_from_truth({'truth_csv': '', 'max_expected_error_m': 100000})
    check('max error from truth: 12 x 9 km (15 km total) gives 20 km; off or without truth the stated value',
          (j1['max_expected_error_m'], '15.0 km' in n1, j2['max_expected_error_m'], n2, j3['max_expected_error_m']),
          (20000.0, True, 100000, '', 100000))


def test_channels_from_truth(tmp):
    """A truth file named with a band matches that band (and each band with a
    sibling file of the same stem); without a band in its name the selected
    channels stay."""
    import automatch_job as J
    d = os.path.join(tmp, 'truth_ch')
    os.makedirs(d)
    for n in ('pts_band28.csv', 'pts_band50.csv', 'pts_B7.csv', 'other_band9.csv', 'plain.csv'):
        open(os.path.join(d, n), 'w').close()
    j1, n1 = J.channels_from_truth({'truth_csv': os.path.join(d, 'pts_band28.csv'), 'channels': ['band3']})
    j2, _ = J.channels_from_truth({'truth_csv': os.path.join(d, 'plain.csv'), 'channels': ['band3']})
    j3, _ = J.channels_from_truth({'truth_csv': os.path.join(d, 'pts_band28.csv'), 'channels': ['band3'],
                                   'channels_from_truth': False})
    check('channels from truth: the bands the truth file and its siblings name; else the selected ones',
          (j1['channels'], 'band3' in n1, j2['channels'], j3['channels'],
           [os.path.basename(p) for p in J.truth_files_beside(os.path.join(d, 'pts_band28.csv'))]),
          (['band7', 'band28', 'band50'], True, ['band3'], ['band3'], ['pts_band28.csv', 'pts_B7.csv', 'pts_band50.csv']))


def test_truth_helpers(tmp):
    """Ground-truth scoring of one configuration: local median near a truth
    point, error surface elsewhere, extrapolation flagged and not scored."""
    import numpy as np
    import pandas as pd
    import math
    import automatch_truth as T
    rng = np.random.default_rng(1)
    E0, N0 = 500000.0, 3000000.0
    field = lambda e, n: (4000.0 + 0.002 * (e - E0), -2500.0 + 0.001 * (n - N0))  # 2 / 1 m per km
    rows = []
    for ci, (ce, cn) in enumerate([(E0 + x, N0 + y) for x in range(0, 60001, 15000) for y in range(0, 60001, 15000)]):
        e = ce + rng.uniform(-3000, 3000, 40)
        n = cn + rng.uniform(-3000, 3000, 40)
        de, dn = field(e, n)
        rows.append(pd.DataFrame({'E': e, 'N': n, 'dE': de + rng.normal(0, 3, 40),
                                  'dN': dn + rng.normal(0, 3, 40), 'chip': ci}))
    pts = pd.concat(rows, ignore_index=True)
    te = np.array([E0 + 15000, E0 + 37500, E0 + 250000])
    tn = np.array([N0 + 30000, N0 + 22500, N0 + 30000])
    de, dn = field(te, tn)
    truth = pd.DataFrame({'truth_id': [1, 2, 3], 'E': te, 'N': tn, 'dE': de, 'dN': dn})
    summ, per = T.score_config({'points': pts}, truth, 5000.0)
    check('truth: local, surface, extrapolated', [r['method'] for r in per], ['local', 'surface', 'extrapolated'])
    check('truth: agreeing configuration scores a few metres',
          (summ['truth_reached'], summ['truth_rmse_m'] < 5.0), (2, True))
    truth2 = truth.assign(dE=truth['dE'] + 300.0)
    summ2, _ = T.score_config({'points': pts}, truth2, 5000.0)
    check('truth: a 300 m disagreement is measured', round(summ2['truth_rmse_m'] / 10) * 10, 300)
    # a steep east-west gradient (60 m/km, as on G1A scenes) and a truth point at
    # the edge of the matches: the median of the neighbours is pulled by the
    # gradient, a plane through them is not
    ge, gn = rng.uniform(0, 5000, 400), rng.uniform(-2500, 2500, 400)
    steep = pd.DataFrame({'E': ge, 'N': gn, 'dE': 4000 + 0.06 * ge + rng.normal(0, 3, 400),
                          'dN': -2500 + 0.01 * gn + rng.normal(0, 3, 400), 'chip': 0})
    med = T.estimate(steep, None, 0.0, 0.0, 5000.0, local='median')
    pla = T.estimate(steep, None, 0.0, 0.0, 5000.0, local='plane')
    check('truth: with a steep gradient the plane removes the median\'s bias',
          (abs(med[0] - 4000) > 100, abs(pla[0] - 4000) < 5, abs(pla[1] + 2500) < 5), (True, True, True))
    line = steep.assign(N=0.0)
    check('truth: neighbours on a line -> slope along it only', abs(T.estimate(line, None, 0.0, 0.0, 5000.0)[0] - 4000) < 5)
    ranked = T.rank(pd.DataFrame([{**summ, 'detector': 'a'}, {**summ2, 'detector': 'b'},
                                  {**summ, 'truth_reached': 0, 'truth_rmse_m': None, 'detector': 'c'}]))
    check('truth: ranking by coverage then RMSE', ranked['detector'].tolist(), ['a', 'b', 'c'])
    job315 = pd.DataFrame([
        {'detector': 'gftt+nn', 'truth_total': 8, 'truth_reached': 8, 'truth_rmse_m': 63522.7},
        {'detector': 'dkm', 'truth_total': 8, 'truth_reached': 6, 'truth_rmse_m': 237.6},
        {'detector': 'few', 'truth_total': 8, 'truth_reached': 3, 'truth_rmse_m': 50.0},
        {'detector': 'dkm-all', 'truth_total': 8, 'truth_reached': 8, 'truth_rmse_m': 237.6}])
    check('truth: within the configurations reaching half the points, RMSE ranks before points reached '
          '(job 315 picked a 63 km configuration that reached 8 of 8)',
          T.rank(job315)['detector'].tolist(), ['dkm-all', 'dkm', 'gftt+nn', 'few'])
    # a RIVAL truth file: errors recomputed in the working CRS from lon/lat
    from pyproj import Transformer
    to_ll = Transformer.from_crs('EPSG:32640', 'EPSG:4326', always_xy=True)
    ilo, ila = to_ll.transform(te, tn)
    rlo, rla = to_ll.transform(te - de, tn - dn)
    path = os.path.join(tmp, 'truth.csv')
    pd.DataFrame({'In_X': te, 'In_Y': tn, 'Ref_X': te - de, 'Ref_Y': tn - dn, 'DX_Err': de, 'DY_Err': dn,
                  'Row': [1, 2, 3], 'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo, 'Ref_Lat': rla}).to_csv(
        path, index=False, encoding='utf-8-sig')
    back = T.truth_in_crs(T.load_truth(path), 'EPSG:32640')
    check('truth: RIVAL file read back in the working CRS',
          (np.allclose(back['dE'], de, atol=0.01), np.allclose(back['N'], tn, atol=0.01)), (True, True))
    import automatch_job as J
    errs = J._check_gcp_file(path)
    check('truth: a RIVAL file given as manual GCP CSV is refused with the fix named',
          len(errs) == 1 and 'Ground truth CSV' in errs[0])
    # RIVAL rows with a point unset: Ref_Lon/Ref_Lat blank, 0 or text, In_Lon/In_Lat 0
    import contextlib
    import io
    rng = np.random.default_rng(3)
    ex, ny = 500000 + rng.uniform(-80e3, 80e3, 8), 1600000 + rng.uniform(-80e3, 80e3, 8)
    ddx, ddy = rng.uniform(-6e3, 6e3, 8), rng.uniform(5e3, 9e3, 8)
    to43 = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True)
    a_lo, a_la = to43.transform(ex, ny)
    b_lo, b_la = to43.transform(ex - ddx, ny - ddy)
    full = pd.DataFrame({'In_X': ex, 'In_Y': ny, 'Ref_X': ex - ddx, 'Ref_Y': ny - ddy, 'Row': range(1, 9),
                         'In_Lon': a_lo, 'In_Lat': a_la, 'Ref_Lon': b_lo, 'Ref_Lat': b_la}).astype(object)
    broken = full.copy()
    broken.loc[1, ['Ref_Lon', 'Ref_Lat']] = ''            # blank
    broken.loc[2, ['Ref_Lon', 'Ref_Lat']] = 0             # zero
    broken.loc[3, ['Ref_Lon']] = '-'                      # text, and no X/Y to recover it
    broken.loc[3, ['Ref_X']] = ''
    broken.loc[4, ['In_Lon', 'In_Lat']] = 0               # the case reported: In 0, Ref blank, no X/Y
    broken.loc[4, ['Ref_Lon', 'Ref_Lat', 'In_X', 'In_Y', 'Ref_X', 'Ref_Y']] = ''
    bp = os.path.join(tmp, 'truth_broken.csv')
    broken.to_csv(bp, index=False)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        got = T.load_truth(bp)
    check('truth: rows without a usable point are left out, never scored (In 0 / Ref blank)',
          sorted(got['truth_id']), [1, 2, 3, 6, 7, 8])
    ref = full.set_index('Row')
    gi = got.set_index('truth_id')
    err = max(math.hypot((gi.ref_lon[i] - ref.Ref_Lon[i]) * 111320 * math.cos(math.radians(ref.Ref_Lat[i])),
                         (gi.ref_lat[i] - ref.Ref_Lat[i]) * 110570) for i in (2, 3))
    check('truth: a blank or 0 Ref_Lon/Ref_Lat is recovered from Ref_X/Ref_Y within 5 m', err < 5, True)
    check('truth: each recovered or dropped point is named',
          ('point 2 had no Ref_Lon' in buf.getvalue(), 'point 4 left out' in buf.getvalue(),
           'point 5 left out' in buf.getvalue()), (True, True, True))
    far = full.copy()
    far.loc[0, ['Ref_Lon', 'Ref_Lat']] = [10.0, 10.0]
    fp = os.path.join(tmp, 'truth_far.csv')
    far.to_csv(fp, index=False)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        got = T.load_truth(fp)
    check('truth: a point thousands of km off is a broken row, left out',
          (1 in got['truth_id'].tolist(), 'km apart' in buf.getvalue()), (False, True))
    try:
        pd.DataFrame({'a': [1]}).to_csv(os.path.join(tmp, 'bad.csv'), index=False)
        T.load_truth(os.path.join(tmp, 'bad.csv'))
        check('truth: file without lon/lat refused', False)
    except ValueError as e:
        check('truth: file without lon/lat refused', 'In_Lon' in str(e))


def test_server(tmp):
    """HTTP front end: health, token, job state, file download confined to the
    output folder (no subprocess: a finished job is faked)."""
    import threading
    import urllib.request
    import urllib.error
    from http.server import ThreadingHTTPServer
    import automatch_server as SV
    srv = SV.Server(os.path.join(tmp, 'srv_jobs'))
    out = os.path.join(tmp, 'srv_out')
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'TRUTH_BY_DETECTOR_MATCHER.csv'), 'w').write('rank,detector\n1,sift\n')
    open(os.path.join(tmp, 'secret.txt'), 'w').write('x')
    j = SV.Job('j1', {'output_dir': out, 'detectors': ['sift']}, os.path.join(tmp, 'srv_jobs'))
    j.state = 'done'
    srv.jobs['j1'] = j
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), SV.make_handler(srv, 'tok'))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{httpd.server_address[1]}'

    def get(path, token='tok'):
        req = urllib.request.Request(base + path, headers={'Authorization': f'Bearer {token}'} if token else {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()
    try:
        check('server: health without token', get('/health', None)[0], 200)
        check('server: token required', get('/jobs', 'bad')[0], 401)
        code, body = get('/jobs/j1')
        check('server: job state', (code, json.loads(body)['state']), (200, 'done'))
        check('server: output file download', get('/jobs/j1/files/TRUTH_BY_DETECTOR_MATCHER.csv'),
              (200, 'rank,detector\n1,sift\n'))
        check('server: no file outside the output folder', get('/jobs/j1/files/..%2Fsecret.txt')[0], 404)
        check('server: unknown job', get('/jobs/nope')[0], 404)
        try:
            srv.submit({'detectors': ['sift']})
            check('server: job without output_dir refused', False)
        except ValueError:
            check('server: job without output_dir refused', True)
    finally:
        httpd.shutdown()


def test_gpuaas_args(tmp):
    """GPU-service entry: sys.argv[2] = output folder, sys.argv[3] = the
    comma-separated input_path (as the NISAR scripts take it)."""
    import automatch_gpuaas as G
    settings = os.path.join(tmp, 'settings.json')
    with open(settings, 'w') as f:
        json.dump({'detectors': ['sift', 'dog'], 'window_sizes': [3072], 'mode': 'run'}, f)
    ref = os.path.join(tmp, 'refdir')
    os.makedirs(ref, exist_ok=True)
    mode, job = G.build_job(['s.py', 'id', '/out/x', f'/in/scene.tif,{ref},/in/truth.csv,{settings}'])
    check('gpuaas: positional paths, settings file, output folder from the service',
          (mode, job['input_path'], job['reference_dir'], job['truth_csv'], job['detectors'],
           job['window_sizes'], job['output_dir'], job['temp_dir']),
          ('run', '/in/scene.tif', ref, '/in/truth.csv', ['sift', 'dog'], [3072], '/out/x',
           os.path.join('/out/x', '_cache')))
    mode, job = G.build_job(['s.py', 'id', '/out/y', 'weights,/in/scene.tif,window_sizes=2048|3072,coarse_local=false'])
    check('gpuaas: mode token and key=value overrides (| for lists)',
          (mode, job['window_sizes'], job['coarse_local'], job['input_path']),
          ('weights', [2048, 3072], False, '/in/scene.tif'))
    try:
        G.build_job(['s.py', 'id', '/o', '/a,/b,/c'])
        check('gpuaas: three folders refused', False)
    except ValueError:
        check('gpuaas: three folders refused', True)
    envfile = os.path.join(tmp, 'envmode.json')
    with open(envfile, 'w') as f:
        json.dump({'mode': 'env', 'env': {'AUTOMATCH_TEST_VAR': '42'}}, f)
    old = os.environ.pop('AUTOMATCH_TEST_VAR', None)
    try:
        mode, job = G.build_job(['s.py', 'id', '/o', envfile])
        check('gpuaas: env mode, and "env" settings applied before imports',
              (mode, os.environ.get('AUTOMATCH_TEST_VAR'), 'env' in job), ('env', '42', False))
    finally:
        os.environ.pop('AUTOMATCH_TEST_VAR', None)
        if old is not None:
            os.environ['AUTOMATCH_TEST_VAR'] = old
    text = G.environment_report({'weights_cache_dir': ''})
    check('gpuaas: environment report has packages, GPU, catalogue and weight folders',
          all(k in text for k in ('== Packages', 'kornia', '== GPU', '== Detector catalogue', 'dog ',
                                  '== Weight folders searched')))
    import automatch_job as J
    ex = J.expand_selection(J.normalize({'detectors': ['all-kornia'], 'matchers': 'all'}))
    import automatch_engine as E
    check('selection: "all-kornia" and matchers "all" expand to this machine\'s catalogue',
          (ex['detectors'] == list(E.KORNIA_DETECTORS), ex['matchers'].get('dog'),
           ex['matchers'].get('loftr')),
          (True, ['smnn', 'lgm', 'ada', 'mnn', 'snn', 'nn', 'fginn'], ['loftr_internal']))
    ex = J.expand_selection(J.normalize({'detectors': ['sift', 'dog'], 'matchers': {'sift': 'all', 'dog': ['lgm']}}))
    check('selection: per-detector "all" next to an explicit list',
          (ex['detectors'], ex['matchers']['sift'][-1], ex['matchers']['dog']), (['sift', 'dog'], 'fginn', ['lgm']))
    plain = J.normalize({'detectors': ['sift']})
    check('selection: a job without "all" is left as it is', J.expand_selection(plain) is plain)


def test_version_skew_and_coarse(tmp):
    """From the uploaded runs: settings files that work across code versions
    (jobs 304-307), the coarse stage on a 315 m image (run 300), preflight
    warnings for scale, and the once-only GeoTIFF-keys CRS notice."""
    import contextlib
    import io
    import logging
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_engine as E
    import automatch_gpuaas as G
    import automatch_job as J
    import automatch_native as N
    import automatch_pack as P

    # settings from another version
    J._WARNED_KEYS.discard('future_setting')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        j1 = J.normalize({'detectors': ['sift'], 'future_setting': 3, '_note': 'x'})
        J.normalize({'future_setting': 4})
    check('settings: an unknown setting is ignored with one warning; "_" keys are dropped',
          ('future_setting' in j1, '_note' in j1, j1['detectors'], buf.getvalue().count("'future_setting'")),
          (False, False, ['sift'], 1))
    check('settings: a near miss names the setting it resembles',
          "did you mean 'window_sizes'" in J.unknown_key_note('window_size'))
    jp = os.path.join(tmp, 'skew_job.json')
    with open(jp, 'w') as f:
        json.dump({'detectors': ['sift'], 'future_setting': 1}, f)
    with contextlib.redirect_stdout(io.StringIO()):
        loaded = J.load_job(jp)
    try:
        J.load_job(jp, ['window_size=[1024]'])
        strict = False
    except ValueError:
        strict = True
    check('settings: a job file with a newer setting loads; a mistyped --set is refused',
          (loaded['detectors'], strict), (['sift'], True))
    vl = J.version_line()
    check('settings: version line names the version and an 8-hex code fingerprint',
          (J.AUTOMATCH_VERSION in vl, len(J.code_fingerprint()), J.code_fingerprint() == J.code_fingerprint()),
          (True, 8, True))
    job = J.normalize({'input_path': '/a.tif', 'reference_dir': '/r', 'output_dir': '/o', 'window_sizes': [2048]})
    st = P.server_settings(job)
    old_keys = set(J.DEFAULT_JOB) - {'max_num_features'}       # the server's code behind jobs 304-307
    check('pack: settings file holds the paths and only the settings that differ from the defaults',
          (sorted(st), set(st) <= old_keys),
          (['input_path', 'output_dir', 'reference_dir', 'temp_dir', 'window_sizes'], True))
    sj = os.path.join(tmp, 'skew_settings.json')
    with open(sj, 'w') as f:
        json.dump({'detectors': ['sift'], 'future_setting': 1}, f)
    with contextlib.redirect_stdout(io.StringIO()):
        mode, gj = G.build_job(['s.py', 'id', '/out/z', f'/in/scene.tif,{sj}'])
    check('gpuaas: a settings file with a newer setting runs, the setting noted for preflight',
          (mode, gj['detectors'], gj.get('_ignored_keys')), ('run', ['sift'], ['future_setting']))

    # coarse stage
    al = E.CoarseAligner(E.PipelineConfig())
    check('coarse: resolution no coarser than the pixels (315 m image: 315 m, not 630 m; 10 m: 60 m)',
          (al._resolution({'xres1': 315.0, 'xres2': 315.0, 'bounds': [0, 0, 160000, 120000]}),
           al._resolution({'xres1': 10.0, 'xres2': 10.0, 'bounds': [0, 0, 20000, 20000]})), (315.0, 60.0))
    cfg = E.PipelineConfig()
    km = 1000.0
    pairs = [{'pair_id': i, 'bounds': [i * 20 * km, 0, i * 20 * km + 10 * km, 10 * km]} for i in range(1, 8)]
    ests = {1: {'method': 'matcher@315m', 'dx': -1500.0, 'dy': 7100.0, 'field': None},
            2: {'method': 'matcher@315m', 'dx': -1200.0, 'dy': 6900.0, 'field': None},
            3: {'method': 'phasecorr@315m', 'dx': -1000.0, 'dy': 7500.0, 'field': None, 'peak': 0.2},
            4: {'method': 'phasecorr@315m', 'dx': -27300.0, 'dy': -6600.0, 'field': None, 'peak': 0.1},
            5: {'method': 'phasecorr@315m', 'dx': 3000.0, 'dy': -2500.0, 'field': None, 'peak': 0.1},
            6: {'method': 'phasecorr@315m', 'dx': -76800.0, 'dy': -11600.0, 'field': None, 'peak': 0.1},
            7: {'method': 'failed', 'dx': 0.0, 'dy': 0.0}}
    before = E.AutoMatchPipeline._coarse_spread(ests)
    with contextlib.redirect_stdout(io.StringIO()):
        rep = E.AutoMatchPipeline._check_phasecorr_offsets(pairs, ests, cfg)
    E.AutoMatchPipeline._borrow_failed_offsets(pairs, ests)
    check('coarse: phase-correlation offsets far from every matcher offset are replaced (run 300)',
          (rep, ests[3]['method'], ests[4]['method'], (ests[4]['dx'], ests[4]['dy']),
           ests[7]['method'], before > 25 * km, E.AutoMatchPipeline._coarse_spread(ests) < km),
          ([4, 5, 6], 'phasecorr@315m', 'from-pair-2 (phasecorr disagreed)', (-1200.0, 6900.0),
           'from-pair-6', True, True))
    grad = {i + 1: {'method': 'matcher@60m', 'dx': v * km, 'dy': 5 * km, 'field': None}
            for i, v in enumerate((3.9, 1.1, -4.5, -6.0, -10.2))}
    grad[6] = {'method': 'phasecorr@60m', 'dx': -7.2 * km, 'dy': 5.2 * km, 'field': None}
    grad[7] = {'method': 'phasecorr@60m', 'dx': -12.5 * km, 'dy': 5.5 * km, 'field': None}
    with contextlib.redirect_stdout(io.StringIO()):
        rep = E.AutoMatchPipeline._check_phasecorr_offsets(pairs, grad, cfg)
    check('coarse: offsets that vary across a distorted scene (run 297) are kept', rep, [])

    # preflight: scale
    p315 = os.path.join(tmp, 'coarse315.tif')
    p45 = os.path.join(tmp, 'fine45.tif')
    for path, res in ((p315, 315.0), (p45, 45.0)):
        with rasterio.open(path, 'w', driver='GTiff', width=500, height=400, count=1, dtype='uint8',
                           crs='EPSG:32643', transform=from_origin(500000, 1600000, res, res)) as dst:
            dst.write(np.ones((1, 400, 500), dtype='uint8'))
    w315 = J._scale_warnings(J.normalize({'window_sizes': [256, 2048]}), E.InputScene(p315, cfg), 315.0, E)
    w45 = J._scale_warnings(J.normalize({'window_sizes': [256]}), E.InputScene(p45, cfg), 45.0, E)
    check('preflight: windows larger than the image are flagged (run 300)',
          (len(w315), w315[0].startswith('2048 px windows are 645 km'), 'here 256 px' in w315[0], w45),
          (1, True, True, []))
    p180 = os.path.join(tmp, 'hs180.tif')               # a G1A HS scene: 180 m pixels, natively
    with rasterio.open(p180, 'w', driver='GTiff', width=3000, height=3000, count=1, dtype='uint8',
                       crs='EPSG:32643', transform=from_origin(500000, 1600000, 180.0, 180.0)) as dst:
        dst.write(np.ones((1, 3000, 3000), dtype='uint8'))
    w180 = J._scale_warnings(J.normalize({'window_sizes': [512, 2048]}), E.InputScene(p180, cfg), 180.0, E)
    check('preflight: 2048 px windows at 180 m (369 km) -> about 92 km, 512 px, suggested; 512 px passes',
          (len(w180), w180[0].startswith('2048 px windows are 369 km'), 'here 512 px' in w180[0]), (1, True, True))
    refd = os.path.join(tmp, 'skew_refs')
    os.makedirs(refd, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        pf = J.preflight({'input_path': p315, 'reference_dir': refd, 'output_dir': os.path.join(tmp, 'skew_out'),
                          'window_sizes': [2048], 'future_setting': 1}, check_weights=False)
    check('preflight: lists ignored settings and the scale warnings',
          (any("'future_setting'" in w for w in pf['warnings']), any('645 km' in w for w in pf['warnings'])),
          (True, True))

    # log: the GeoTIFF-keys CRS notice
    N._OnceGeoKeysNotice.seen = False
    flt = N._OnceGeoKeysNotice()

    def rec(msg):
        return logging.LogRecord('rasterio._env', logging.WARNING, '', 0, msg, None, None)
    notice = ('CPLE_AppDefined in The definition of geographic CRS EPSG:4326 got from GeoTIFF keys is not '
              'the same as the one from the EPSG registry')
    check('log: the GeoTIFF-keys CRS notice is shown once, other warnings always',
          (flt.filter(rec(notice)), flt.filter(rec(notice)), flt.filter(rec('something else')),
           any(isinstance(f, N._OnceGeoKeysNotice) for f in logging.getLogger('rasterio._env').filters)),
          (True, False, True, True))



def _write_tif(path, arr, x0, y0, res=10.0):
    import rasterio
    from rasterio.transform import from_origin
    with rasterio.open(path, 'w', driver='GTiff', width=arr.shape[1], height=arr.shape[0], count=1,
                       dtype='float32', crs='EPSG:32643', transform=from_origin(x0, y0, res, res)) as d:
        d.write(arr.astype('float32'), 1)


def _pair_meta(a, b):
    return {'x01': a.transform.c, 'y01': a.transform.f, 'xres1': a.transform.a, 'yres1': a.transform.e,
            'x02': b.transform.c, 'y02': b.transform.f, 'xres2': b.transform.a, 'yres2': b.transform.e,
            'nisar_crop_row_offset': 0, 'nisar_crop_col_offset': 0, 'pair_id': 1, 'nisar_pol': 'band1',
            's1_ref_tag': 'T', 'coarse_dx': 0.0, 'coarse_dy': 0.0, 'search_margin_m': 200.0}


def test_gpu_windows(tmp):
    """GPU windows (runs 297 / 299 lost 217 / 190 windows to out-of-memory): a
    window too big for the GPU is matched in tiles, each detector stepping
    down until its tiles fit; the tiles share the window's keypoints and
    their matches are pooled into the window."""
    import numpy as np
    import rasterio
    import automatch_engine as E
    check('gpu windows: tile sides tried for 2048 / 3072 / 600 px windows',
          (E.gpu_window_steps(2048), E.gpu_window_steps(3072), E.gpu_window_steps(600)),
          ([2048, 1024, 683, 512, 342, 256], [3072, 1536, 1024, 768, 512, 384], [600, 300]))
    cfg = E.PipelineConfig(window_size=2048, num_features=32000)
    m = E.build_detector('sift', cfg)
    other = E.build_detector('disk', cfg)
    m.gpu_window = 683
    check('gpu windows: an edge window cut into an even grid',
          m._tiles(0, 0, 600, 2048), [(0, 0, 600, 683), (0, 683, 600, 682), (0, 1365, 600, 683)])
    m.gpu_window = None
    check('gpu windows: a window that fits stays whole', m._tiles(10, 20, 2048, 2048), [(10, 20, 2048, 2048)])
    m._use_gpu_window(1024)
    n1024 = m.config.num_features
    m._use_gpu_window(256)
    check("gpu windows: tiles share the window's keypoints by area (at least min_num_features); "
          "the other detectors keep theirs",
          (n1024, m.config.num_features, other.config.num_features, cfg.num_features), (8000, 1000, 32000, 32000))

    img, _ = _texture(1024, seed=5)
    pin, pref = os.path.join(tmp, 'gw_in.tif'), os.path.join(tmp, 'gw_ref.tif')
    _write_tif(pin, img, 500000.0, 1600000.0)
    _write_tif(pref, img, 500000.0 - 70.0, 1600000.0 + 40.0)     # same pixels: dE 70 m, dN -40 m
    s = E.build_detector('sift', E.PipelineConfig(window_size=1024, num_features=4000, min_num_features=500,
                                                  use_amp=False))
    real, sizes = s.detect_and_describe, []

    def limited(t1, t2):           # a GPU that holds 600 px but not 1024 px
        sizes.append(int(t1.shape[-1]))
        if t1.shape[-1] > 600:
            raise E.th.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate 12.88 GiB')
        return real(t1, t2)
    s.detect_and_describe = limited
    with rasterio.open(pin) as a, rasterio.open(pref) as b:
        recs = s._process_windows_from_disk(a, b, _pair_meta(a, b), {'windows': [(0, 0, 1024, 1024)]},
                                            'smnn', 0.95)
    rec = recs[0] if len(recs) == 1 else None
    got = None
    if rec:
        got = (round(float(np.median(np.array(rec['X1']) - np.array(rec['X2'])))),
               round(float(np.median(np.array(rec['Y1']) - np.array(rec['Y2'])))),
               min(rec['x1']) < 512 < max(rec['x1']), min(rec['y1']) < 512 < max(rec['y1']),
               '_scan0_pix0_' in rec['file_id'])
    check('gpu windows: out of memory at 1024 px -> four 512 px tiles with a quarter of the keypoints '
          'each, pooled into one record for the window, offset unchanged',
          (sizes, s.gpu_window, s.config.num_features, got),
          ([1024, 512, 512, 512, 512], 512, 1000, (70, -40, True, True, True)))

    def never(t1, t2):
        raise E.th.cuda.OutOfMemoryError('CUDA out of memory.')
    s2 = E.build_detector('sift', E.PipelineConfig(window_size=600))
    s2.detect_and_describe = never
    with rasterio.open(pin) as a, rasterio.open(pref) as b:
        recs2 = s2._process_windows_from_disk(a, b, _pair_meta(a, b), {'windows': [(0, 0, 600, 600)]},
                                              'smnn', 0.95)
    check('gpu windows: out of memory even in the smallest tiles drops the window, not the run',
          (recs2, s2.gpu_window), ([], 300))
    s3 = E.build_detector('sift', E.PipelineConfig(window_size=1024, num_features=4000, min_num_features=500))
    with rasterio.open(pin) as a, rasterio.open(pref) as b:
        s3._process_windows_from_disk(a, b, _pair_meta(a, b), {'windows': [(0, 0, 1024, 1024)]}, 'smnn', 0.95)
    check('gpu windows: the next channel / sweep point of the job starts at the size found',
          (E.GPU_WINDOWS.get(('sift', 1024)), s3.gpu_window), (512, 512))
    E.GPU_WINDOWS.clear()

    import contextlib
    import io

    class Props:
        name, total_memory = 'Quadro RTX 5000', 16 * 1024 ** 3
    cuda = E.th.cuda
    saved = (cuda.is_available, cuda.get_device_properties, cuda.current_device, cuda.memory_reserved)
    reserved = [10 * 1024 ** 3]
    cuda.is_available, cuda.get_device_properties = (lambda: True), (lambda i=0: Props)
    cuda.current_device, cuda.memory_reserved = (lambda: 0), (lambda *a: reserved[0])
    try:
        sp = E.build_detector('sift', E.PipelineConfig(window_size=2048, num_features=32000))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sp._check_spill()                       # 10 GB on a 16 GB card: nothing to do
            fits = sp.gpu_window
            reserved[0] = int(27.1 * 1024 ** 3)     # as DeDoDe on the RTX 5000 (Windows)
            sp._check_spill()
    finally:
        cuda.is_available, cuda.get_device_properties, cuda.current_device, cuda.memory_reserved = saved
        E.GPU_WINDOWS.clear()
    check('gpu windows: memory spilled into system RAM (Windows sysmem fallback) counts as running out, '
          'with the NVIDIA setting named',
          (fits, sp.gpu_window, 'Sysmem Fallback' in buf.getvalue(), 'spilled into system RAM' in buf.getvalue()),
          (None, 1024, True, True))



def _glob_rival_best(folder):
    import glob as _glob
    return [p for p in _glob.glob(os.path.join(folder, 'RIVAL_BEST_*_band1.csv')) if '_FINAL_' not in p]


def test_jobs_312_317(tmp):
    """From jobs 312-317: an empty CSV no longer loses PERFORMANCE.csv, a
    narrow image still gets windows, DeDoDe's keypoints fit small windows, and
    the warm-up uses a small keypoint budget."""
    import numpy as np
    import pandas as pd
    import rasterio
    import torch as th
    import automatch_engine as E
    import automatch_job as J
    out = os.path.join(tmp, 'perf312')
    fd = os.path.join(out, 'final_x')
    os.makedirs(fd, exist_ok=True)
    open(os.path.join(fd, 'PASS_TIMING.csv'), 'w').close()                 # empty, as in job 313
    open(os.path.join(fd, 'CONSENSUS_SCORES_x.csv'), 'w').close()
    open(os.path.join(out, 'TRUTH_RANKING.csv'), 'w').close()
    try:
        J._performance_table(out, [{'final_dir': fd, 'channel': 'band1', 'sweep': 's', 'detector': 'sift'}])
        survived = True
    except Exception as e:
        survived = f'{type(e).__name__}: {e}'
    check('performance table: empty CSV files are skipped (job 313 lost the whole table)', survived, True)

    narrow = os.path.join(tmp, 'narrow.tif')
    img, _ = _texture(1000, seed=11)
    _write_tif(narrow, img[:300, :1000], 500000.0, 1600000.0, res=180.0)   # 54 x 180 km at 180 m
    m = E.build_detector('sift', E.PipelineConfig(window_size=3072))
    with rasterio.open(narrow) as src:
        wins = m._determine_window_strategy(src, src)['windows']
    check('window grid: a 300 px wide image (54 km at 180 m) gets a window (job 313 got none)',
          wins, [(0, 0, 300, 1000)])

    d = E.build_detector('dedode', E.PipelineConfig(num_features=32000))
    check("dedode: keypoints capped at one per 16 pixels of the window (job 315: 'selected index k out "
          "of range')", (d._keypoints_for(th.zeros(1, 1, 150, 150)), d._keypoints_for(th.zeros(1, 1, 2048, 2048))),
          (1406, 32000))

    class Probe(E.SIFTMatcher):
        seen = []

        def matcher_runs(self):
            return [('smnn', 0.95)]

        def _process_single_window(self, *a, **k):
            Probe.seen.append(self.config.num_features)
    cfg = E.PipelineConfig(num_features=32000)
    p = Probe(cfg)
    p._warmup_pass()
    check('warm-up: a small keypoint budget for the 256 px pair, the window budget restored after '
          '(job 316: DeDoDe + LightGlue asked for 3.6 GB)', (Probe.seen, cfg.num_features), ([2048], 32000))

    # a run made by an older version, ranked again: PERFORMANCE.csv and RIVAL_BEST follow
    old = os.path.join(tmp, 'old_run')
    fd2 = os.path.join(old, 'final_same-res_sift')
    os.makedirs(fd2, exist_ok=True)
    pd.DataFrame([{'matcher': 'smnn0.95', 'seconds': 10.0, 'windows': 5, 'sec_per_window': 2.0}]).to_csv(
        os.path.join(fd2, 'PASS_TIMING.csv'), index=False)
    pd.DataFrame([{'final_dir': fd2, 'channel': 'band1', 'sweep': 'win512_nfauto', 'detector': 'sift',
                   'detector_seconds': 10.0, 'gpu_peak_gb': 1.0}]).to_csv(os.path.join(old, 'RUN_MANIFEST.csv'),
                                                                         index=False)
    pd.DataFrame([{'rank': 1, 'channel': 'band1', 'sweep': 'win512_nfauto', 'detector': 'sift',
                   'matcher': 'smnn0.95', 'ransac': 'lmeds360', 'truth_rmse_m': 120.0, 'truth_reached': 6,
                   'truth_total': 8}]).to_csv(os.path.join(old, 'TRUTH_RANKING.csv'), index=False)
    with open(os.path.join(old, 'RIVAL_BEST_scene_band1.csv'), 'w') as f:
        f.write('old pick')
    new_best = os.path.join(old, 'RIVAL_TRUTH_BEST_band1.csv')
    with open(new_best, 'w') as f:
        f.write('new pick')
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        written = J.refresh_after_compare(old, {'best': {'band1': {
            'csv': new_best, 'detector': 'sift', 'matcher': 'smnn0.95', 'ransac': 'lmeds360',
            'truth_rmse_m': 120.0}}})
    perf = pd.read_csv(os.path.join(old, 'PERFORMANCE.csv'))
    check('compare: a re-ranked older run gets PERFORMANCE.csv and RIVAL_BEST in the new order',
          (sorted(os.path.basename(w) for w in written), perf.iloc[0]['truth_rank'], perf.iloc[0]['truth_reached'],
           open(os.path.join(old, 'RIVAL_BEST_scene_band1.csv')).read()),
          (['PERFORMANCE.csv', 'RIVAL_BEST_scene_band1.csv'], 1, 6, 'new pick'))



def test_jobs_318_323(tmp):
    """From jobs 318-323: kornia LightGlue survives imcui's XFeat + LighterGlue
    replacing its defaults; a 39 km wide HS strip (216 px at 180 m) gets
    windows; preflight measures 'larger than the image' on the long side."""
    import contextlib
    import io
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from kornia.feature.lightglue import LightGlue
    import automatch_engine as E
    import automatch_job as J
    xfeat = {'name': 'lighterglue', 'input_dim': 64, 'descriptor_dim': 96, 'add_scale_ori': False,
             'add_laf': False, 'scale_coef': 1.0, 'n_layers': 6, 'num_heads': 1, 'flash': True, 'mp': False,
             'depth_confidence': 0.95, 'width_confidence': 0.95, 'filter_threshold': 0.1, 'weights': None}
    kept = LightGlue.default_conf
    LightGlue.default_conf = dict(xfeat)        # what XFeat's LighterGlue does
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            back = E.restore_lightglue_defaults()
        check("lightglue: kornia's defaults put back after XFeat + LighterGlue replaced them",
              (back, LightGlue.default_conf['descriptor_dim'], LightGlue.default_conf['num_heads']), (True, 256, 4))
        LightGlue.default_conf = dict(xfeat)
        m = E.build_detector('sift', E.PipelineConfig())
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                m._lightglue('sift', None)
            built = True
        except E.ModelLoadError as e:
            built = 'no weights here' if 'offline' in str(e) or 'URLError' in str(e) else str(e)[:200]
        if built == 'no weights here':
            print('SKIP  lightglue: SIFT LightGlue weights not on this machine')
        else:
            check('lightglue: SIFT LightGlue builds after XFeat + LighterGlue (job 318 second sweep: size '
                  'mismatch for SIFT, DISK, KeyNet, DoG, DeDoDe)', built, True)
    finally:
        LightGlue.default_conf = kept

    strip = os.path.join(tmp, 'hs_strip.tif')            # 39 x 225 km at 180 m
    img, _ = _texture(1250, seed=13)
    _write_tif(strip, img[:, :216], 500000.0, 1600000.0, res=180.0)
    m = E.build_detector('sift', E.PipelineConfig(window_size=512))
    with rasterio.open(strip) as src:
        wins = m._determine_window_strategy(src, src)['windows']
    check('window grid: a 216 px wide HS strip (39 km at 180 m) gets windows along it (job 320 got none)',
          (len(wins), all(w[3] == 216 for w in wins)), (3, True))
    cfg = E.PipelineConfig()
    w = J._scale_warnings(J.normalize({'window_sizes': [512, 2048]}), E.InputScene(strip, cfg), 180.0, E)
    check('preflight: on a strip, windows longer than the strip are flagged with a third of its length; '
          '512 px windows are not', (len(w), w[0].startswith('2048 px windows are 369 km'), 'here 384 px' in w[0]),
          (1, True, True))



def test_auto_bands(tmp):
    """Hyperspectral cubes (G1A HV, 180 bands): the band whose good bands
    change from image to image is picked by signal-to-noise. A 40-band cube
    whose scene contrast peaks at band 20, with a striped band, a dead band,
    noise-only bands and a fill strip."""
    import contextlib
    import io
    import cv2
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_engine as E
    import automatch_job as J
    rng = np.random.default_rng(0)
    H, W, N = 500, 640, 40

    def tex(s):
        a = cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), s)
        return (a - a.mean()) / a.std()
    base = tex(3) * 60 + tex(15) * 120
    cube = np.zeros((N, H, W), np.float32)
    for b in range(N):
        cube[b] = 500 + np.exp(-0.5 * ((b - 19) / 6.0) ** 2) * base + rng.normal(scale=8, size=(H, W))
    cube[29] += rng.normal(scale=60, size=W)[None, :]
    cube[34] = 0
    cube[0] = 0            # a corrupt band 1: no valid pixel (the HV cube pack crashed on it)
    # band 3: the G1A HV case -- soft and hazy (broad shading, no fine
    # detail) but almost noise-free, so signal-to-noise alone ranked it first
    soft = cv2.GaussianBlur(base.astype(np.float32), (0, 0), 5)
    cube[2] = 300 + soft / soft.std() * 150 + rng.normal(scale=0.3, size=(H, W))
    cube[:, :, :100] = 0
    path = os.path.join(tmp, 'hs_cube.tif')
    with rasterio.open(path, 'w', driver='GTiff', height=H, width=W, count=N, dtype='uint16', crs='EPSG:32644',
                       transform=from_origin(500000, 2000000, 180, 180)) as d:
        d.write(np.clip(cube, 0, 65535).astype('uint16'))
    rows = E.band_quality(path)
    sc = {r['band']: r['score'] for r in rows}
    db = {r['band']: r['snr_db'] for r in rows}
    best = max(sc, key=sc.get)
    check('bands: the best band is at the crisp peak (19-21)', 19 <= best <= 21, True)
    check('bands: signal-to-noise alone would pick the soft band 3', max(db, key=db.get), 3)
    check('bands: the soft band 3 scores below the crisp bands 17-23 by 3x',
          sc[3] * 3 < min(sc[b] for b in range(17, 24)), True)
    check('bands: noise-only bands score 0 or are never picked',
          all(sc[b] == 0 or next(r for r in rows if r['band'] == b)['detail_db'] <= 0 for b in (1, 2, 40)), True)
    r30 = next(r for r in rows if r['band'] == 30)
    check('bands: the striped band scores below its neighbours, its detail under its noise',
          (sc[30] < min(sc[29], sc[31]), r30['detail_db'] <= 0), (True, True))
    check('bands: the striped band is never picked', 'band30' in E.pick_bands(rows, 40, spacing=1), False)
    check('bands: the dead band is unusable', (db[35], sc[35]), (E.UNUSABLE_DB, 0.0))
    check('bands: picks are the top 3 near the peak', all(17 <= int(c[4:]) <= 23 for c in E.pick_bands(rows, 3)), True)
    sp = E.pick_bands(rows, 3, spacing=5)
    check('bands: spacing keeps picks apart', min(abs(int(a[4:]) - int(b[4:])) for a in sp for b in sp if a != b) >= 5,
          True)
    check('bands: no pick from noise only', E.pick_bands([dict(r, detail_db=-3.0) for r in rows], 2), [])

    out = os.path.join(tmp, 'bands_out')
    os.makedirs(out, exist_ok=True)
    scene = E.InputScene(path, E.PipelineConfig())
    job = J.normalize({'input_path': path, 'auto_bands': 1})
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        picked, note = J.resolve_auto_bands(job, scene, E, out)
    check('bands: job picks one band and writes BAND_QUALITY.csv',
          (len(picked), note, os.path.exists(os.path.join(out, 'BAND_QUALITY.csv'))), (1, '', True))
    check('bands: the log shows the table', 'picked: ' + picked[0] in buf.getvalue(), True)
    with contextlib.redirect_stdout(io.StringIO()):
        picked, note = J.resolve_auto_bands(dict(job, auto_bands=1, auto_bands_range=[25, 40]), scene, E)
    check('bands: auto_bands_range limits the search (best within 25-40 is 25-27)',
          (len(picked) == 1 and 25 <= int(picked[0][4:]) <= 27, note), (True, ''))
    picked, note = J.resolve_auto_bands(dict(job, auto_bands_range=[50, 60]), scene, E)
    check('bands: a range beyond the bands is reported', (picked, 'beyond' in note), ([], True))
    picked, note = J.resolve_auto_bands(dict(job, auto_bands_range=[9]), scene, E)
    check('bands: a malformed range is reported', (picked, 'not [first, last]' in note), ([], True))
    picked, note = J.resolve_auto_bands(dict(job, channels=['band5']), scene, E)
    check('bands: explicit channels win over auto_bands', (picked, 'ignored' in note), ([], True))
    picked, note = J.resolve_auto_bands(dict(job, auto_bands=0), scene, E)
    check('bands: 40 bands, no channels, auto_bands 0 -> a note', (picked, 'auto_bands' in note), ([], True))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = J.main(['bands', path, '--top', '2'])
    check('bands: CLI prints the ranking', (rc, 'picked:' in buf.getvalue()), (0, True))

    # pack: the picked band is baked into the server settings, and the
    # footprint passes over the corrupt band 1
    import automatch_pack as P
    with contextlib.redirect_stdout(io.StringIO()):
        foot, src, ch = J.scene_footprint(job, scene, E)
    check('bands: the footprint passes over a band with no valid pixel', (ch != 'band1', foot.area > 0), (True, True))
    with contextlib.redirect_stdout(io.StringIO()):
        foot, src, ch = J.scene_footprint(job, scene, E, ['band20'])
    check('bands: the footprint comes from the picked band', ch, 'band20')
    pdest = os.path.join(tmp, 'bands_pack')
    with contextlib.redirect_stdout(io.StringIO()):
        baked, note = P.bake_auto_bands(job, pdest, dry_run=False)
    ss = P.server_settings(baked)
    check('bands pack: the server gets the picked band as channels, auto_bands off',
          (len(ss.get('channels') or []) == 1 and 19 <= int(ss['channels'][0][4:]) <= 21, 'auto_bands' in ss),
          (True, False))
    check('bands pack: the note names the band; BAND_QUALITY.csv is in the pack',
          (ss['channels'][0] in (note or ''), os.path.exists(os.path.join(pdest, 'BAND_QUALITY.csv'))), (True, True))
    same, note = P.bake_auto_bands(dict(job, channels=['band7']), pdest, dry_run=True)
    check('bands pack: ticked channels are packed as they are', (same['channels'], note), (['band7'], None))


def test_shared_coarse(tmp):
    import glob
    import time as _time
    """Job 342 (G1A HS): 18 detectors whose coarse matcher found nothing put
    34 of 55 pairs on a phase-correlation guess 60-110 km off. One coarse
    offset per channel, measured by a panel and given to every detector."""
    import contextlib
    import io
    import math
    import automatch_engine as E
    km = 1000.0
    P = E.AutoMatchPipeline
    pairs = [{'pair_id': i, 'bounds': [i * 20 * km, 0, i * 20 * km + 30 * km, 30 * km],
              'reference_path': f'ref{i}.tif', 'nisar_path': f'in{i}.tif'} for i in range(1, 25)]
    truth = (81500.0, 3800.0)

    def mat(dx, dy, sup):
        return {'dx': dx, 'dy': dy, 'support': sup, 'n': sup * 2, 'peak': None, 'field': None,
                'method': 'matcher@180m'}

    def pc(dx, dy, peak):
        return {'dx': dx, 'dy': dy, 'support': None, 'n': None, 'peak': peak, 'field': None,
                'method': 'phasecorr@180m'}
    fail = {'dx': 0.0, 'dy': 0.0, 'support': None, 'n': None, 'peak': None, 'method': 'failed'}

    def phase_only():
        return {i: (pc(-21500, 59600, 0.07) if i <= 9 else pc(82000, 4000, 0.08) if i >= 20 else dict(fail))
                for i in range(1, 25)}
    strong = phase_only()
    strong.update({i: mat(truth[0] + 50 * (i % 3), truth[1] - 40 * (i % 2), 30) for i in range(10, 20)})
    weak = phase_only()
    weak.update({i: mat(truth[0], truth[1], 12) for i in (10, 12, 14, 16)})
    cfg = E.PipelineConfig()

    def off(ests):
        return sum(1 for e in ests.values() if math.hypot(e['dx'] - truth[0], e['dy'] - truth[1]) > 5 * km)
    alone = phase_only()
    with contextlib.redirect_stdout(io.StringIO()):
        P._settle_coarse(pairs, alone, cfg, 'sift')
    check('coarse shared: a detector without matcher offsets puts pairs on the wrong guess (job 342)',
          off(alone) > 5, True)
    pooled = P._pool_coarse({'topicfm': strong, 'sift': phase_only(), 'xoftr': weak}, [p['pair_id'] for p in pairs])
    check('coarse shared: each pair keeps the best-supported estimate',
          (pooled[11]['panel_detector'], pooled[10]['support']), ('topicfm', 30))
    with contextlib.redirect_stdout(io.StringIO()):
        P._settle_coarse(pairs, pooled, cfg, 'shared')
    check('coarse shared: pooled and checked, every pair within 5 km of the scene offset', off(pooled), 0)

    # coarse_panel
    dets = ['sift', 'disk_depth', 'imw-topicfm', 'loftr', 'imw-xoftr']
    check('coarse panel: the best coarse detectors of the job, in order', E.coarse_panel(dets, cfg),
          ['imw-topicfm', 'loftr', 'disk_depth'])
    check('coarse panel: topped up from the job', E.coarse_panel(['gftt', 'keynet'], cfg), ['gftt', 'keynet'])
    check('coarse panel: coarse_detectors wins', E.coarse_panel(dets, E.PipelineConfig(coarse_detectors=['imw-xoftr'])),
          ['imw-xoftr'])

    # _shared_coarse: panel built, cache reused, a missing model skipped
    calls = []

    class FakeMatcher:
        def __init__(self, name):
            self.name = name

        def get_filename_prefix(self):
            return self.name

        def selected_matchers(self):
            return ['smnn']

        def warmup(self):
            if self.name == 'loftr':
                raise E.ModelLoadError('no weights here')

        def unload_model(self):
            pass

    table = {'imw-topicfm': strong, 'disk_depth': weak}

    class FakeAligner:
        def estimate(self, pair, m):
            calls.append(m.name)
            return dict(table.get(m.name, phase_only())[pair['pair_id']])
    iv = E.iter_variants
    E.iter_variants = lambda d, c, params=None: iter([FakeMatcher(d)])
    try:
        pipe = P.__new__(P)
        pipe.config = E.PipelineConfig(window_size=256)
        cache = os.path.join(tmp, 'coarse', 'COARSE_SHARED.json')
        csvp = os.path.join(tmp, 'coarse_out', 'COARSE_SHARED.csv')
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            got = pipe._shared_coarse('band3', pairs, dets, FakeAligner(), cache, csvp)
        check('coarse shared: the panel measures each pair once; a detector without weights is skipped',
              (sorted(set(calls)), len(calls)), (['disk_depth', 'imw-topicfm'], 2 * len(pairs)))
        check('coarse shared: the result is right on every pair, and written out',
              (off(got), os.path.exists(cache), os.path.exists(csvp)), (0, True, True))
        check('coarse shared: the log names the panel', 'measured by' in buf.getvalue() and 'not available' in buf.getvalue(),
              True)
        calls.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            again = pipe._shared_coarse('band3', pairs, dets, FakeAligner(), cache)
        check('coarse shared: read back from the cache, nothing measured again',
              (calls, {k: (v['dx'], v['dy']) for k, v in again.items()} == {k: (v['dx'], v['dy']) for k, v in got.items()}),
              ([], True))
        pipe.config = E.PipelineConfig(window_size=256, max_expected_error_m=100000.0)
        with contextlib.redirect_stdout(io.StringIO()):
            pipe._shared_coarse('band3', pairs, dets, FakeAligner(), cache)
        check('coarse shared: other coarse settings measure again', len(calls), 2 * len(pairs))
        # two GPU workers: the panel is shared between them, each measures what it claimed
        import threading
        calls.clear()
        os.remove(cache)
        for f in glob.glob(os.path.join(tmp, 'coarse', 'COARSE_PANEL_*.json')) + glob.glob(
                os.path.join(tmp, 'coarse', '.coarse_*.claim')):
            os.remove(f)
        pipe2 = P.__new__(P)
        pipe2.config = pipe.config
        res = {}

        def worker(name, pp):                    # no stdout redirect in a thread: it is process-wide
            res[name] = pp._shared_coarse('band3', pairs, dets, FakeAligner(), cache)
        with contextlib.redirect_stdout(io.StringIO()):
            t1 = threading.Thread(target=worker, args=('a', pipe))
            t1.start()
            _time.sleep(0.05)
            t2 = threading.Thread(target=worker, args=('b', pipe2))
            t2.start()
            t1.join()
            t2.join()
        check('coarse shared, two workers: each panel detector measured once in all, both get the same result',
              (len(calls), off(res['a']), off(res['b'])), (2 * len(pairs), 0, 0))
        E.iter_variants = lambda d, c, params=None: iter([FakeMatcher('loftr')])
        with contextlib.redirect_stdout(io.StringIO()):
            none = pipe._shared_coarse('band3', pairs, ['loftr'], FakeAligner(), os.path.join(tmp, 'c2.json'))
        check('coarse shared: no panel detector -> None (each detector measures its own)', none, None)
    finally:
        E.iter_variants = iv

    # an offset longer than the search buffer is a match outside the search (job 356)
    al2 = E.CoarseAligner(E.PipelineConfig(coarse_local=False, max_expected_error_m=150000.0))
    al2._resolution = lambda pair: 180.0
    al2._by_matcher = lambda pair, m, res: {'dx': -139058.0, 'dy': -92086.0, 'support': 130, 'n': 200, 'peak': None}
    al2._by_phase_correlation = lambda pair, res: {'dx': -62305.0, 'dy': -93304.0, 'support': None, 'n': None,
                                                   'peak': 0.08}
    with contextlib.redirect_stdout(io.StringIO()):
        est = al2.estimate({'pair_id': 1}, FakeMatcher('minima'))
    check('coarse: a 167 km matcher offset with a 150 km buffer is refused; phase correlation is used',
          (est['method'], round(est['dx'])), ('phasecorr@180m', -62305))
    al2._by_phase_correlation = lambda pair, res: {'dx': 151000.0, 'dy': 0.0, 'support': None, 'n': None, 'peak': 0.2}
    with contextlib.redirect_stdout(io.StringIO()):
        est = al2.estimate({'pair_id': 1}, FakeMatcher('minima'))
    check('coarse: nothing within the buffer -> failed (the pair borrows)', est['method'], 'failed')
    # thin evidence is reported
    thin = {i: dict(fail) for i in range(1, 25)}
    thin[1] = mat(-20000, -90000, 130)
    E.iter_variants = lambda d, c, params=None: iter([FakeMatcher(d)])
    table.clear()
    table['imw-topicfm'] = thin
    try:
        pipe.config = E.PipelineConfig(window_size=256)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            pipe._shared_coarse('band11', pairs, ['imw-topicfm'], FakeAligner(), os.path.join(tmp, 'c3.json'))
        check('coarse shared: an offset resting on one measured pair is flagged', 'rests on 1 measured pair' in buf.getvalue(),
              True)
    finally:
        E.iter_variants = iv

    # out of GPU memory in the coarse matcher: retried at twice the pixel
    al = E.CoarseAligner(E.PipelineConfig(coarse_local=False))
    tries = []

    def by_matcher(pair, m, res):
        tries.append(res)
        if len(tries) == 1:
            raise E.GpuOutOfMemory('CUDA out of memory')
        return {'dx': 100.0, 'dy': -50.0, 'support': 40, 'n': 60, 'peak': None}
    al._by_matcher = by_matcher
    al._resolution = lambda pair: 180.0
    with contextlib.redirect_stdout(io.StringIO()):
        est = al.estimate({'pair_id': 1}, FakeMatcher('rdd'))
    check('coarse: out of GPU memory, retried at twice the pixel (job 346)', (tries, est['method']),
          ([180.0, 360.0], 'matcher@360m'))


def test_coarse_trend():
    """Job 347/359 (G1A HV, ~800 km): the error grows from +49 km in the west to
    +77 km in the east, and the coarse panel measured only western pairs.
    Eastern pairs that copied their nearest measured neighbour were up to 27 km
    wrong; they now follow the plane through the measured offsets."""
    import contextlib
    import io
    import math
    import automatch_engine as E
    P = E.AutoMatchPipeline
    km = 1000.0
    cfg = E.PipelineConfig()
    xs = [(-400 + 10 * i) * km for i in range(81)]                       # pair centres, west -> east
    pairs = [{'pair_id': i + 1, 'bounds': [x - 15 * km, -15 * km, x + 15 * km, 15 * km]} for i, x in enumerate(xs)]

    def truth(x):
        return 63000.0 + 0.037 * x, -6000.0 - 0.006 * x

    def fresh():
        ests = {}
        for p, x in zip(pairs, xs):
            dx, dy = truth(x)
            if x <= -250 * km:                                          # the measured west
                ests[p['pair_id']] = {'dx': dx, 'dy': dy, 'support': 500, 'n': 600, 'peak': None,
                                      'field': None, 'method': 'matcher@315m'}
            elif p['pair_id'] % 7 == 0:                                  # some phase correlation, right or garbage
                good = p['pair_id'] % 14 == 0
                ests[p['pair_id']] = {'dx': dx + (500 if good else 90000), 'dy': dy, 'support': None, 'n': None,
                                      'peak': 0.06, 'field': None, 'method': 'phasecorr@315m'}
            else:
                ests[p['pair_id']] = {'dx': 0.0, 'dy': 0.0, 'support': None, 'n': None, 'peak': None,
                                      'method': 'failed'}
        return ests

    def worst(ests):
        return max(math.hypot(ests[p['pair_id']]['dx'] - truth(x)[0], ests[p['pair_id']]['dy'] - truth(x)[1])
                   for p, x in zip(pairs, xs))
    ests = fresh()
    with contextlib.redirect_stdout(io.StringIO()):
        P._settle_coarse(pairs, ests, cfg, 'shared')
    check('coarse trend: every pair within 5 km of an error growing 28 km across the scene', worst(ests) < 5 * km, True)
    east = ests[pairs[-1]['pair_id']]
    check('coarse trend: the far east follows the plane, with a wider search',
          (east['method'].startswith('trend'), east['margin_scale'] > 4.0), (True, True))
    good_pc = ests[14 * 4]
    check('coarse trend: a phase-correlation offset that agrees with the trend is kept',
          good_pc['method'], 'phasecorr@315m')
    # without enough measured pairs, the nearest pair is copied as before
    few = {pid: e for pid, e in fresh().items()}
    for pid in list(few)[3:16]:
        if str(few[pid]['method']).startswith('matcher'):
            few[pid] = {'dx': 0.0, 'dy': 0.0, 'support': None, 'n': None, 'peak': None, 'method': 'failed'}
    check('coarse trend: fewer than 6 measured pairs -> no trend',
          P._coarse_trend(pairs, few, cfg), None)
    flat = {p['pair_id']: {'dx': 1000.0 * (p['pair_id'] % 2) * 20, 'dy': 0.0, 'support': 50, 'n': 60, 'peak': None,
                           'field': None, 'method': 'matcher@60m'} for p in pairs[:10]}
    check('coarse trend: measured offsets that no plane fits -> no trend', P._coarse_trend(pairs[:10], flat, cfg), None)


def test_cross_check(tmp):
    """Matches kept only where most of the top configurations agree. Four
    detectors measure the true offset; one is consistently 20 km off with the
    most matches (it would win a single-configuration pick); one is wrong in
    half the scene."""
    import contextlib
    import io
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    import automatch_cross as X
    rng = np.random.default_rng(5)
    true = (1000.0, -500.0)

    def cfg(det, offsets, n=40, sweep='win512_nfauto', matcher='smnn0.9'):
        rows = []
        for ci in range(6):                       # six 25 km cells along E
            off = offsets(ci)
            if off is None:
                continue
            e = 500000 + ci * 25000 + rng.uniform(1000, 24000, n)
            nn = 1600000 + rng.uniform(1000, 24000, n)
            de, dn = off[0] + rng.normal(0, 60, n), off[1] + rng.normal(0, 60, n)
            rows.append(pd.DataFrame({'x1-map': e, 'y1-map': nn, 'x2-map': e - de, 'y2-map': nn - dn,
                                      'source_file': [f'{det}_c{ci}.csv'] * n}))
        pts = pd.concat(rows, ignore_index=True)
        pts = pts.assign(E=pts['x1-map'], N=pts['y1-map'], dE=pts['x1-map'] - pts['x2-map'],
                         dN=pts['y1-map'] - pts['y2-map'])
        return {'channel': 'band49', 'sweep': sweep, 'detector': det, 'matcher': matcher, 'ransac': 'magsac630',
                'points': pts}
    good = [cfg(d, lambda c: true) for d in ('imw-xoftr', 'imw-minima-roma', 'disk_epipolar', 'hessian')]
    wrong = cfg('gftt', lambda c: (21000.0, -500.0), n=300)
    half = cfg('sift', lambda c: true if c < 3 else (9000.0, 4000.0))
    twin = cfg('imw-xoftr', lambda c: true, sweep='win1024_nfauto')      # same detector, other sweep
    cfgs = good + [wrong, half, twin]
    rt = np.random.default_rng(2)
    dense = pd.DataFrame({'E': np.r_[rt.uniform(0, 10000, 14000), rt.uniform(0, 100000, 1000)],
                          'N': np.r_[rt.uniform(0, 10000, 14000), rt.uniform(0, 100000, 1000)],
                          'dE': 1000.0 + rt.normal(0, 30, 15000), 'dN': -500.0 + rt.normal(0, 30, 15000)})
    dense.loc[::50, 'dE'] += 900.0                               # some wrong ones
    few = X.thin(dense, 500)
    gx = (np.floor(few['E'] / 20000).astype(int) * 10 + np.floor(few['N'] / 20000).astype(int)).nunique()
    g0 = (np.floor(dense['E'] / 20000).astype(int) * 10 + np.floor(dense['N'] / 20000).astype(int)).nunique()
    check('cross thin: 15000 points -> at most 500, the whole coverage kept, the dense corner thinned, the '
          'wrong ones mostly gone',
          (350 < len(few) <= 500, gx == g0, int(((few['E'] < 10000) & (few['N'] < 10000)).sum()) < 60,
           float((few['dE'] > 1500).mean()) < 0.01, len(X.thin(dense.head(100), 500))),
          (True, True, True, True, 100))
    import automatch_rival as R
    bp = os.path.join(tmp, 'thin', 'RIVAL_BEST_SCENE_band1.csv')
    R.write_rival_csv(dense.assign(**{'x1-map': 500000 + dense['E'], 'y1-map': 1600000 + dense['N'],
                                      'x2-map': 500000 + dense['E'] - dense['dE'],
                                      'y2-map': 1600000 + dense['N'] - dense['dN']}), 'EPSG:32643', bp)
    fo = X.final_of(bp, 'EPSG:32643', 500)
    check('cross thin: RIVAL_BEST gets its RIVAL_BEST_FINAL file the same way (and a FINAL file is not thinned again)',
          (os.path.basename(fo), 350 < len(R.read_rival_csv(fo)) <= 500, X.final_of(fo, 'EPSG:32643', 500)),
          ('RIVAL_BEST_FINAL_SCENE_band1.csv', True, ''))
    import automatch_truth as T
    jd = os.path.join(tmp, 'crashed_job')
    os.makedirs(jd, exist_ok=True)
    wkt = ('PROJCS["WGS 84 / Lambert Conformal Conic",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,'
           '298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Lambert_Conformal_'
           'Conic_2SP"],PARAMETER["latitude_of_origin",27],PARAMETER["central_meridian",62],PARAMETER["standard_'
           'parallel_1",27.3],PARAMETER["standard_parallel_2",26.6],PARAMETER["false_easting",0],PARAMETER["false_'
           'northing",0],UNIT["metre",1]]')
    with open(os.path.join(jd, 'automatch.log'), 'w') as f:
        f.write(f'[Job] x\n       working_crs: {wkt}[GPU 0] AUTOMATCH PIPELINE\n')
    with open(os.path.join(jd, 'job_used.json'), 'w') as f:
        json.dump({'input_path': '/maintenance/none/G1A_HS_x.tif', 'output_dir': '/maintenance/out/crashed_job'}, f)
    check('working CRS: a job that ended before its manifest, input on the server: read from its log',
          T.working_crs_of(jd), wkt)
    os.remove(os.path.join(jd, 'automatch.log'))
    try:
        T.working_crs_of(jd)
        said = ''
    except ValueError as e:
        said = str(e)
    check('working CRS: nowhere to read it: says to give the share mapping', '--share-local' in said, True)
    with open(os.path.join(jd, 'automatch.log'), 'w') as f:
        f.write('[Job] matching ...\n')
    st_run = X.job_state(jd)
    with open(os.path.join(jd, 'TRUTH_RANKING.csv'), 'w') as f:
        f.write('rank\n1\n')
    with open(os.path.join(jd, 'automatch.log'), 'a') as f:
        f.write('Traceback (most recent call last):\nTypeError: stat: path should be string\n')
    check('job state: still writing its log = running; ended in an error after its ranking = usable (job 1066)',
          (st_run, X.job_state(jd)), ('running', 'finished'))
    top, how = X.pick_top(cfgs, 5, 25000.0, 1000.0)
    names = [c['detector'] for c in top]
    check('cross: without truth, the consistently wrong detector is not among the top by agreement',
          ('gftt' in names, how.startswith('agreement')), (False, True))
    check('cross: one configuration per detector', len(names) == len(set(names)), True)
    ranking = pd.DataFrame([{'rank': i + 1, 'channel': 'band49', 'sweep': c['sweep'], 'detector': c['detector'],
                             'matcher': c['matcher'], 'ransac': c['ransac']}
                            for i, c in enumerate([wrong] + good + [half])])
    top, how = X.pick_top(cfgs, 5, 25000.0, 1000.0, ranking)
    check('cross: with ground truth, the top follows its ranking', ([c['detector'] for c in top][0], how),
          ('gftt', 'ground-truth ranking'))
    rk_csv = os.path.join(tmp, 'rank_for_blind.csv')
    ranking.to_csv(rk_csv, index=False)
    runs = {}
    for mode in ('auto', 'agreement'):
        with contextlib.redirect_stdout(io.StringIO()):
            r = X.run(jd, 5, 3, 25.0, 1000.0, working_crs=wkt, cfgs=cfgs, quiet=True,
                      out_dir=os.path.join(tmp, f'cross_{mode}'), ranking_csv=rk_csv, final_points=0, cell_px=[0],
                      rank_by=mode)
        runs[mode] = r.get('band49', {}).get('chosen_by')
    check('cross: --rank-by agreement picks the top methods without the truth ranking the folder holds (blind); '
          'auto by it', (runs['auto'], runs['agreement']),
          ('ground-truth ranking', 'agreement with the other configurations'))
    xo = os.path.join(tmp, 'cross_counts')
    with contextlib.redirect_stdout(io.StringIO()):
        rx = X.run(jd, 5, 3, 25.0, 1000.0, working_crs=wkt, cfgs=cfgs, quiet=True, out_dir=xo, final_points=2,
                   cell_px=[0], rank_by='agreement', extra_final_points=[6]).get('band49', {})
    check('cross: several sub-tile counts in one run (--final-points 2 6): the first under the usual name, the other '
          'as _n6, each with its own tiles',
          (os.path.exists(os.path.join(xo, 'RIVAL_FINAL_band49.csv')),
           os.path.exists(os.path.join(xo, 'RIVAL_FINAL_band49_n6.csv')),
           rx.get('final_tiles_n6', 0) >= 6, rx.get('final_points_n6', 0) >= rx.get('final_points', 0)),
          (True, True, True, True))
    pts, cells = X.cross_check(top, 25000.0, 1000.0, 3)
    err = np.hypot(pts['dE'] - true[0], pts['dN'] - true[1])
    check('cross: every kept point agrees with the true offset (the wrong one is outvoted in each cell)',
          (len(pts) > 0, float(err.max()) < 1000.0, 'gftt' in set(pts['cross_detector'])), (True, True, False))
    check('cross: all six cells kept, by the agreeing detectors', int(cells['kept'].sum()), 6)
    # of the agreeing configurations in a cell, the three least distorted give the points
    def noisy(det, sigma):
        c = cfg(det, lambda ci: true)
        p = c['points']
        n = len(p)
        de, dn = true[0] + rng.normal(0, sigma, n), true[1] + rng.normal(0, sigma, n)
        p['x2-map'], p['y2-map'] = p['x1-map'] - de, p['y1-map'] - dn
        p['dE'], p['dN'] = de, dn
        return c
    mixed = [noisy('imw-xoftr', 40), noisy('hessian', 50), noisy('disk_epipolar', 60),
             noisy('sift', 350), noisy('gftt', 380)]
    pts, cells = X.cross_check(mixed, 25000.0, 1000.0, 3, keep=3)
    kept_dets = set(pts['cross_detector'])
    check('cross: per cell the 3 least distorted agreeing configurations give the points',
          kept_dets, {'imw-xoftr', 'hessian', 'disk_epipolar'})
    check('cross: the cells report the kept spreads and how far apart the kept medians are',
          (cells['kept_detectors'].str.count(',').max(), float(cells['kept_max_gap_m'].max()) < 200), (2, True))
    # stray points are dropped by each cell's own scatter, not by one fixed rule
    stray = [noisy('imw-xoftr', 40), noisy('hessian', 50), noisy('disk_epipolar', 60)]
    for c in stray:
        p = c['points']
        idx = p.index[::10]                       # 10 % of points 600 m off: inside the 1 km tolerance
        p.loc[idx, 'dE'] += 600.0
        p.loc[idx, 'x2-map'] -= 600.0
    pts, cells = X.cross_check(stray, 25000.0, 1000.0, 3, keep=3)
    check('cross: points straying from the cell centre by more than 3x the cell scatter are dropped',
          (float(np.abs(pts['dE'] - true[0]).max()) < 400, int(cells['outliers_dropped'].sum()) > 0), (True, True))
    lonely = [cfg('a', lambda c: true if c == 0 else None), cfg('b', lambda c: true if c == 5 else None)]
    _, cells = X.cross_check(lonely, 25000.0, 1000.0, 2)
    check('cross: a cell only one configuration reaches is not kept', int(cells['kept'].sum()), 0)
    # run(): files and the truth score
    to_ll = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True)
    te = np.array([512000.0, 562000.0, 612000.0])
    tn = np.full(3, 1612000.0)
    ilo, ila = to_ll.transform(te, tn)
    rlo, rla = to_ll.transform(te - true[0], tn - true[1])
    tp = os.path.join(tmp, 'cross_truth.csv')
    pd.DataFrame({'Row': [1, 2, 3], 'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo, 'Ref_Lat': rla}).to_csv(tp, index=False)
    out = os.path.join(tmp, 'cross_out')
    os.makedirs(out, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        res = X.run(out, 5, 0, 25.0, 1000.0, truth_csv=tp, working_crs='EPSG:32643', cfgs=cfgs)
    r = res.get('band49', {})
    check('cross: RIVAL_CROSS, its detail file, the cells and the summary are written',
          all(os.path.exists(os.path.join(out, n)) for n in ('RIVAL_CROSS_band49.csv', 'RIVAL_CROSS_band49_detail.csv',
                                                             'CROSS_CELLS_band49.csv', 'CROSS_SUMMARY.csv')), True)
    check('cross: the cross-checked points meet the truth within 100 m at all 3 points',
          (r.get('truth_reached'), (r.get('truth_rmse_m') or 1e9) < 100), (3, True))
    check('cross: the log names the configurations used', 'imw-xoftr' in buf.getvalue(), True)
    check('cross: a job where the top detectors agree is flagged reliable', (r.get('reliable'), r.get('kept_share') >= 0.15),
          (True, True))
    scattered = [cfg(d, (lambda o: (lambda c: (o + 5000.0 * c, 0.0)))(3000.0 * i)) for i, d in enumerate('abcde')]
    with contextlib.redirect_stdout(io.StringIO()) as buf2:
        bad = X.run(out, 5, 0, 25.0, 1000.0, working_crs='EPSG:32643', cfgs=scattered).get('band49', {})
    check('cross: a job where they disagree everywhere is flagged NOT reliable',
          (bad.get('reliable'), 'NOT reliable' in buf2.getvalue()), (False, True))
    check('cross: off below 2 configurations', X.run(out, 1, cfgs=cfgs, working_crs='EPSG:32643'), {})
    # replay on a finished job's TRUTH_POINTS.csv + TRUTH_RANKING.csv (the uploaded jobs)
    rows, rk = [], []
    for i, det in enumerate(['imw-xoftr', 'disk_epipolar', 'hessian', 'imw-ripe', 'gftt']):
        rk.append({'rank': i + 1, 'channel': 'band49', 'sweep': 'win512_nfauto', 'detector': det, 'matcher': 'nn',
                   'ransac': 'magsac360', 'truth_rmse_m': 150.0 + 10 * i, 'truth_reached': 3})
        for tid in (1, 2, 3):
            off = 5000.0 if (det == 'gftt' and tid == 2) else 0.0
            rows.append({'channel': 'band49', 'sweep': 'win512_nfauto', 'detector': det, 'matcher': 'nn',
                         'ransac': 'magsac360', 'truth_id': tid, 'truth_dE_m': 70000.0, 'truth_dN_m': -9000.0,
                         'tool_dE_m': 70000.0 + off + rng.normal(0, 80), 'tool_dN_m': -9000.0 + rng.normal(0, 80),
                         'method': 'local'})
    pd.DataFrame(rows).to_csv(os.path.join(out, 'TRUTH_POINTS.csv'), index=False)
    pd.DataFrame(rk).to_csv(os.path.join(out, 'TRUTH_RANKING.csv'), index=False)
    t = X.from_truth_points(os.path.join(out, 'TRUTH_POINTS.csv'), os.path.join(out, 'TRUTH_RANKING.csv'), 5)
    r = t.iloc[0]
    check('cross replay: TRUTH_POINTS.csv alone gives the cross-checked RMSE, the off detector outvoted',
          (int(r['cross_reached']), r['cross_rmse_m'] < 120, r['tolerance_m']), (3, True, 540.0))
    parent = os.path.join(tmp, 'cross_jobs')
    os.makedirs(os.path.join(parent, 'output359'), exist_ok=True)
    for n in ('TRUTH_POINTS.csv', 'TRUTH_RANKING.csv'):
        shutil.copyfile(os.path.join(out, n), os.path.join(parent, 'output359', n))
    with contextlib.redirect_stdout(io.StringIO()):
        rc = X.main([parent, '--batch'])
    allc = pd.read_csv(os.path.join(parent, 'CROSS_ALL.csv'))
    check('cross batch: every job folder found, one row per job and channel in CROSS_ALL.csv',
          (rc, allc['job'].tolist(), allc['mode'].tolist()), (0, ['output359'], ['truth points']))
    calls = []
    orig = X.from_truth_points
    X.from_truth_points = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            X.main([parent, '--batch'])
        again = pd.read_csv(os.path.join(parent, 'CROSS_ALL.csv'))
        check('cross batch: a folder already cross-checked with the same settings is read back, not recomputed',
              (len(calls), bool(again['reused'].iloc[0])), (0, True))
        with contextlib.redirect_stdout(io.StringIO()):
            X.main([parent, '--batch', '--top', '4'])
        check('cross batch: other settings compute again', len(calls), 1)
        with contextlib.redirect_stdout(io.StringIO()):
            X.main([parent, '--batch', '--top', '4', '--recompute'])
        check('cross batch: --recompute computes again', len(calls), 2)
        import time as _t
        _t.sleep(0.05)
        os.utime(os.path.join(parent, 'output359', 'TRUTH_RANKING.csv'))     # a later compare
        with contextlib.redirect_stdout(io.StringIO()):
            X.main([parent, '--batch', '--top', '4'])
        check('cross batch: a newer TRUTH_RANKING.csv (a later compare) computes again', len(calls), 3)
    finally:
        X.from_truth_points = orig
    # a shared output folder: finished, running, other users' and filtered jobs
    def mk(name, files):
        d = os.path.join(parent, name)
        os.makedirs(d, exist_ok=True)
        for n, text in files.items():
            with open(os.path.join(d, n), 'w') as f:
                f.write(text)
    mk('output360', {'job_used.json': '{}', 'RUN_MANIFEST.csv': 'a\n', 'automatch.log': 'x\n[Job] done in 3 min\n'})
    mk('output361', {'job_used.json': '{}', 'automatch.log': '[Job] >>> win512_nfauto\n'})        # still running
    mk('output362', {'job_used.json': '{}', 'RUN_MANIFEST.csv': 'a\n', 'automatch.log': 'still going\n'})
    mk('output900', {'result.tif': 'x', 'logs.csv': 'timestamp,message\n'})                        # another user's
    found, skipped = X.find_jobs(parent)
    names = sorted(os.path.basename(d) for d in found)
    check('cross batch: finished automatch jobs only; running ones skipped, other folders ignored',
          (names, sorted(skipped)), (['output359', 'output360'], ['output361', 'output362']))
    found, _ = X.find_jobs(parent, X.parse_jobs('300-359, 999'))
    check('cross batch: the job filter keeps only those numbers', [os.path.basename(d) for d in found], ['output359'])
    try:
        X.parse_jobs('35a')
        bad = False
    except ValueError:
        bad = True
    check('cross batch: a malformed job filter is refused', bad, True)
    jf = os.path.join(tmp, 'jobs_list.txt')
    with open(jf, 'w', encoding='utf-8') as f:
        f.write('# our jobs\n1061  # HV\n1067-1069\n\n1733 # ML\n')
    empty = os.path.join(tmp, 'jobs_none.txt')
    with open(empty, 'w', encoding='utf-8') as f:
        f.write('# none of ours yet\n\n')

    def refused(v):
        try:
            X.parse_jobs(v)
            return ''
        except ValueError as e:
            return str(e)
    check('jobs from a text file (a job or range per line, # comments; quoted too); a file listing none and a '
          'file name that is not there are refused, never taken as every job',
          (sorted(X.parse_jobs(jf)), sorted(X.parse_jobs(f'"{jf}"')), 'lists no job numbers' in refused(empty),
           'no such file' in refused(os.path.join(tmp, 'OUR_JOBS_missing.txt')),
           'no such file' in refused('log\\OUR_JOBS.tx'), sorted(X.parse_jobs('1061, 1067-1068'))),
          ([1061, 1067, 1068, 1069, 1733], [1061, 1067, 1068, 1069, 1733], True, True, True, [1061, 1067, 1068]))
    # each job's own ground truth, from its job_used.json, through the share's mount here
    share = os.path.join(tmp, 'share')
    jd = os.path.join(share, 'ICIGDev', 'GPUPOC', 'output', 'output359')
    gt = os.path.join(share, 'ICIGDev', 'GPUPOC', 'input', 'dqe', 'g1a', '267577321', 'gt_347.csv')
    os.makedirs(jd, exist_ok=True)
    os.makedirs(os.path.dirname(gt), exist_ok=True)
    with open(gt, 'w') as f:
        f.write('In_Lon,In_Lat,Ref_Lon,Ref_Lat\n')
    with open(os.path.join(jd, 'job_used.json'), 'w') as f:
        json.dump({'output_dir': '/maintenance/ICIGDev/GPUPOC/output/output359',
                   'truth_csv': '/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/267577321/gt_347.csv'}, f)
    check('cross: the job\'s own truth CSV is found through the share mount', X.job_truth_csv(jd), gt)
    with open(os.path.join(jd, 'job_used.json'), 'w') as f:
        json.dump({'output_dir': '/maintenance/ICIGDev/GPUPOC/output/output359', 'truth_csv': ''}, f)
    check('cross: a job without truth gives none', X.job_truth_csv(jd), '')
    # a job folder copied elsewhere: the share mapping (as Pack uses) finds the truth
    moved = os.path.join(tmp, 'copied', 'output359')
    os.makedirs(moved, exist_ok=True)
    with open(os.path.join(moved, 'job_used.json'), 'w') as f:
        json.dump({'output_dir': '/maintenance/ICIGDev/GPUPOC/output/output359',
                   'truth_csv': '/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/267577321/gt_347.csv'}, f)
    with contextlib.redirect_stdout(io.StringIO()):
        unreach = X.job_truth_csv(moved)
    check('cross: unreachable without a mapping', unreach, '')
    X.SHARE = (share, '/maintenance/')
    try:
        check('cross: found through the share mapping', X.job_truth_csv(moved), gt)
    finally:
        X.SHARE = ('', '')


def test_bench(tmp):
    """Benchmark over finished jobs: scene measures (cloud estimate checked on
    synthetic clouds over textured land), the job's error from its truth,
    detectors per job and the summary per detector and class."""
    import contextlib
    import io
    import cv2
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    from pyproj import Transformer
    import glob
    import automatch_bench as B
    rng = np.random.default_rng(11)
    H, W = 600, 800

    def land():
        a = cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), 2)
        return 800 + 120 * a / a.std() + rng.normal(0, 10, (H, W))

    def write(path, a):
        with rasterio.open(path, 'w', driver='GTiff', height=H, width=W, count=1, dtype='uint16', crs='EPSG:32643',
                           transform=from_origin(500000, 1700000, 315, 315)) as d:
            d.write(np.clip(a, 1, 65535).astype('uint16'), 1)
    clear = land()
    cloudy = land()
    yy, xx = np.mgrid[0:H, 0:W]
    blob = np.zeros((H, W), bool)
    for cy, cx, r in ((150, 200, 110), (420, 560, 140), (480, 150, 70)):
        blob |= (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
    cloudy[blob] = 2600 + rng.normal(0, 15, blob.sum())
    pc, pk = os.path.join(tmp, 'clear.tif'), os.path.join(tmp, 'G1A_HV_G_TEST_cloudy.tif')
    write(pc, clear)
    write(pk, cloudy)
    ic = B.scene_info(pc, 1)
    ik = B.scene_info(pk, 1, png=os.path.join(tmp, 'q.png'))
    truth_pct = 100.0 * blob.mean()
    check('bench: no cloud on a clear textured scene', ic['cloud_pct'] < 3, True)
    check(f'bench: synthetic clouds ({truth_pct:.0f} %) estimated within 8 points',
          abs(ik['cloud_pct'] - truth_pct) < 8, True)
    check('bench: the quicklook is written', os.path.exists(os.path.join(tmp, 'q.png')), True)
    # one finished job folder, as on the share
    parent = os.path.join(tmp, 'bench_out')
    jd = os.path.join(parent, 'output366')
    os.makedirs(jd, exist_ok=True)
    to_ll = Transformer.from_crs('EPSG:32643', 'EPSG:4326', always_xy=True)
    e, n = np.array([520000.0, 560000.0, 600000.0]), np.array([1650000.0, 1620000.0, 1600000.0])
    ilo, ila = to_ll.transform(e, n)
    rlo, rla = to_ll.transform(e - 64000.0, n + 6000.0)
    tp = os.path.join(tmp, 'gt.csv')
    pd.DataFrame({'Row': [1, 2, 3], 'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo, 'Ref_Lat': rla}).to_csv(tp, index=False)
    with open(os.path.join(jd, 'job_used.json'), 'w') as f:
        json.dump({'input_path': pk, 'truth_csv': tp, 'output_dir': jd, 'max_expected_error_m': 150000}, f)
    pd.DataFrame({'channel': ['band1'], 'detector': ['sift']}).to_csv(os.path.join(jd, 'RUN_MANIFEST.csv'), index=False)
    with open(os.path.join(jd, 'automatch.log'), 'w') as f:
        f.write('[Job] done in 9 min\n')
    pd.DataFrame([{'rank': i + 1, 'channel': 'band1', 'sweep': 'win512_nfauto', 'detector': d, 'matcher': m,
                   'ransac': 'magsac630', 'truth_rmse_m': r, 'truth_reached': rc, 'truth_total': 3}
                  for i, (d, m, r, rc) in enumerate([('dog_hynet', 'mnn', 170.0, 3), ('dog_hynet', 'snn', 199.0, 3),
                                                      ('hessian', 'snn', 195.0, 2), ('gftt', 'nn', 33000.0, 3)])]
                 ).to_csv(os.path.join(jd, 'TRUTH_RANKING.csv'), index=False)
    pd.DataFrame([{'channel': 'band1', 'sweep': 'win512_nfauto', 'detector': d, 'matcher': m, 'ransac': 'magsac630',
                   'truth_id': t, 'truth_dE_m': 64000.0, 'truth_dN_m': -6000.0, 'tool_dE_m': 64000.0 + off,
                   'tool_dN_m': -6000.0, 'method': 'local'}
                  for d, m, off in (('dog_hynet', 'mnn', 100.0), ('hessian', 'snn', 150.0), ('gftt', 'nn', 33000.0))
                  for t in (1, 2, 3)]).to_csv(os.path.join(jd, 'TRUTH_POINTS.csv'), index=False)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rc = B.main([parent, '--top', '3'])
    check('bench: the cross-check runs with the benchmark (CROSS_ALL.csv, its RMSE in the job row)',
          (os.path.exists(os.path.join(parent, 'CROSS_ALL.csv')),
           abs(float(pd.read_csv(os.path.join(parent, 'BENCH_JOBS.csv'))['cross_points_rmse_m'].iloc[0]) - 125) < 30),
          (True, True))
    jobs = pd.read_csv(os.path.join(parent, 'BENCH_JOBS.csv'))
    dets = pd.read_csv(os.path.join(parent, 'BENCH_DETECTORS.csv'))
    summ = pd.read_csv(os.path.join(parent, 'BENCH_SUMMARY.csv'))
    one = (jobs.copy(), dets.copy(), summ.copy())
    r = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_bench.py'), parent, '--top', '3',
                        '--device', 'cuda:0,1'], capture_output=True, text=True)
    jobs2 = pd.read_csv(os.path.join(parent, 'BENCH_JOBS.csv'))
    summ2 = pd.read_csv(os.path.join(parent, 'BENCH_SUMMARY.csv'))
    check('bench: over two GPUs the jobs are dealt round two workers and the merged tables equal the one-GPU run',
          (r.returncode, '[GPU 0]' in r.stdout and '[GPU 1]' in r.stdout,
           sorted(glob.glob(os.path.join(parent, 'BENCH_JOBS_gpu*.csv'))) != [],
           sorted(jobs2['job'].astype(str)) == sorted(one[0]['job'].astype(str)),
           len(summ2) == len(one[2]) and set(summ2['detector']) == set(one[2]['detector'])),
          (0, True, True, True, True))
    j = jobs.iloc[0]
    check('bench: the job row: sensor, band, error from its truth, clouds, best detector',
          (rc, j['sensor'], j['band'], abs(j['error_km'] - 64.3) < 1.5, j['cloud_pct'] > 15, j['best_detector']),
          (0, 'HV', 'band1', True, True, 'dog_hynet + mnn'))
    check('bench: one row per detector (its best configuration), errors in pixels too',
          (sorted(dets['detector']), round(float(dets.loc[dets.detector == 'dog_hynet', 'rmse_px'].iloc[0]), 2)),
          (['dog_hynet', 'gftt', 'hessian'], round(170 / 315, 2)))
    allg = summ[(summ['group_by'] == 'sensor') & (summ['group'] == 'HV')].set_index('detector')
    check('bench: success needs half the truth points within 3 px (gftt 33 km fails)',
          (allg.loc['dog_hynet', 'success_rate'], allg.loc['hessian', 'success_rate'], allg.loc['gftt', 'success_rate']),
          (1.0, 1.0, 0.0))
    check('bench: ranked per sensor only, cloud and error classes within each sensor, never across sensors',
          (sorted(summ['group_by'].unique()), 'all' in set(summ['group']),
           all(str(g).startswith('HV') for g in summ['group'])),
          (['sensor', 'sensor + cloud', 'sensor + error'], False, True))
    # an older job on the same scene is superseded by the newer one
    old = os.path.join(parent, 'output343')
    os.makedirs(old, exist_ok=True)
    for n in ('job_used.json', 'RUN_MANIFEST.csv', 'TRUTH_RANKING.csv'):
        shutil.copyfile(os.path.join(jd, n), os.path.join(old, n))
    with open(os.path.join(old, 'automatch.log'), 'w') as f:
        f.write('[Job] automatch 2026.10.05, code b17d90f9 (x)\n[Job] done in 3 min\n')
    with open(os.path.join(jd, 'automatch.log'), 'w') as f:
        f.write('[Job] automatch 2026.10.15, code da860f29 (x)\n[Job] done in 9 min\n')
    with contextlib.redirect_stdout(io.StringIO()):
        B.main([parent])
    jobs = pd.read_csv(os.path.join(parent, 'BENCH_JOBS.csv')).set_index('job')
    dets = pd.read_csv(os.path.join(parent, 'BENCH_DETECTORS.csv'))
    check('bench: of two jobs on one scene the newer version counts, the older is listed as superseded',
          (bool(jobs.loc['output366', 'used']), bool(jobs.loc['output343', 'used']), jobs.loc['output343', 'superseded_by'],
           sorted(dets['job'].unique())), (True, False, 'output366', ['output366']))
    check('bench: newest by version first, then finish time, then number',
          B.newest_per_scene([{'job': 'a', 'scene': 's', 'version': '2026.10.15', 'finished': 1.0, 'number': 1},
                              {'job': 'b', 'scene': 's', 'version': '2026.10.05', 'finished': 9.0, 'number': 9}]),
          {'a': None, 'b': 'a'})
    with contextlib.redirect_stdout(io.StringIO()):
        B.main([parent, '--all-jobs'])
    check('bench: --all-jobs counts both', sorted(pd.read_csv(os.path.join(parent, 'BENCH_DETECTORS.csv'))['job'].unique()),
          ['output343', 'output366'])
    # jobs 297-334 all read 'cog.tif': the packed set folder tells the scenes apart
    check('bench: scenes named by the G1A product, else by the packed set folder',
          (B.scene_id('/maintenance/x/g1a/267403461/input/cog.tif'), B.scene_id('/m/g1a/267419411/input/cog.tif'),
           B.scene_id('/m/g1a/267522911/input/G1A_HS_G_06OCT2026_261006064217_26100603_SPLC00GTD_3_1.tif')),
          ('267403461/cog', '267419411/cog', 'G1A_HS_G_06OCT2026_261006064217_26100603_SPLC00GTD_3_1'))
    check('bench: the sensor from the name, else from the pixel size',
          (B.sensor_of('267403461/cog', 315.0), B.sensor_of('x/cog', 180.0), B.sensor_of('x/cog', 45.0),
           B.sensor_of('G1A_MV_G_X', 315.0)), ('HV', 'HS', 'MV', 'MV'))
    # your own cloud estimates replace the automatic ones
    check('bench: a form for your own cloud estimates is written', os.path.exists(os.path.join(parent, 'SCENE_NOTES_TEMPLATE.csv')),
          True)
    pd.DataFrame([{'job': 'output366', 'cloud_pct': 55, 'notes': 'thick cumulus in the north'}]).to_csv(
        os.path.join(parent, 'SCENE_NOTES.csv'), index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        B.main([parent, '--no-cross'])
    jrow = pd.read_csv(os.path.join(parent, 'BENCH_JOBS.csv')).set_index('job').loc['output366']
    drow = pd.read_csv(os.path.join(parent, 'BENCH_DETECTORS.csv'))
    check('bench: SCENE_NOTES.csv replaces the cloud estimate (job row and detector classes)',
          (jrow['cloud_pct'], jrow['cloud_source'], drow['cloud_class'].iloc[0]), (55.0, 'manual', 'cloudy (>30 %)'))
    os.remove(os.path.join(parent, 'SCENE_NOTES.csv'))
    # jobs in two places (workstation and server): one benchmark over both
    import shutil as _sh
    parent2, both = os.path.join(tmp, 'bench_ws'), os.path.join(tmp, 'bench_both')
    if not os.path.exists(parent2):
        _sh.copytree(jd, os.path.join(parent2, 'job901'))
    with contextlib.redirect_stdout(io.StringIO()):
        B.main([parent, parent2, '--out', both, '--no-cross', '--all-jobs'])
    jb = pd.read_csv(os.path.join(both, 'BENCH_JOBS.csv')) if os.path.exists(os.path.join(both, 'BENCH_JOBS.csv')) \
        else pd.DataFrame(columns=['job', 'folder'])
    check('bench: several folders give one benchmark (the jobs of both, where each is, written to --out)',
          ({'output366', 'job901'} <= set(jb['job'].astype(str)),
           sorted({os.path.basename(str(f)) for f in jb.loc[jb['job'].astype(str).isin(['output366', 'job901']),
                                                             'folder']}) == sorted(
               [os.path.basename(parent), 'bench_ws']),
           os.path.exists(os.path.join(both, 'BENCH_SUMMARY.csv'))), (True, True, True))
    # a job that ran with cloud masking reports the model's cloud %
    with open(os.path.join(jd, 'CLOUD_INFO.json'), 'w') as f:
        json.dump({'cloud_pct': 37.5, 'shadow_pct': 4.0, 'band_choice': 'red, green, nir by wavelength'}, f)
    with contextlib.redirect_stdout(io.StringIO()):
        B.main([parent, '--no-cross'])
    jrow = pd.read_csv(os.path.join(parent, 'BENCH_JOBS.csv')).set_index('job').loc['output366']
    check('bench: a run with cloud masking gives the model\'s cloud % (OmniCloudMask)',
          (jrow['cloud_pct'], jrow['cloud_source'], bool(jrow['cloud_masked_in_run'])), (37.5, 'omnicloudmask', True))
    os.remove(os.path.join(jd, 'CLOUD_INFO.json'))
    calls = []
    orig = B.scene_info
    B.scene_info = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            B.main([parent])
        check('bench: scene measures read back from SCENE_INFO.json, not measured again', len(calls), 0)
    finally:
        B.scene_info = orig
    try:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        import DPQED_automatch as G
    except Exception as e:
        print(f'SKIP  bench GUI ({type(e).__name__}: {e})')
        return
    app = G.QtWidgets.QApplication.instance() or G.QtWidgets.QApplication([])
    w = G.AutoMatchWindow()
    fmt = G.QtCore.QSettings.IniFormat if G.QT_API == 'PyQt5' else G.QtCore.QSettings.Format.IniFormat
    w.settings = G.QtCore.QSettings(os.path.join(tmp, 'bench.ini'), fmt)
    try:
        dlg = w.bench_dialog(run=False)
        dlg.folder.setText(parent)
        dlg.out.setText(os.path.join(tmp, 'bench_results'))
        dlg.jobs.setText('360-370')
        a = dlg.args()
        check('bench gui: the dialog builds the command (the tables into the results folder, not a job folder)',
              (a[:2], a[a.index('--jobs') + 1], a[a.index('--out') + 1]),
              (['bench', parent], '360-370', os.path.join(tmp, 'bench_results')))
        res = G.BenchResultDialog(parent, w)
        res.group.setCurrentText('sensor: HV')
        check('bench gui: jobs (superseded ones listed too) and the per-group detector table are shown',
              (res.jobs_table.rowCount(), res.sum_table.rowCount() >= 3), (2, True))
        w._bench_dir = parent
        w.proc_kind, w._events, w.proc_buffer, w.proc = 'bench', [], '', None
        w._finished(0)
        check('bench gui: the results open when the benchmark ends', hasattr(w, '_last_bench_dialog'), True)
    finally:
        w.close()


def test_cloud_mask(tmp):
    """OmniCloudMask cloud masking: bands per G1A sensor by wavelength, HS
    refused (SWIR-only) unless the VNIR product of the same pass lends its
    mask, masked copies of the matched bands, the cache, the engine reading
    the masked copy, and the benchmark taking the model's cloud %."""
    import contextlib
    import glob
    import io
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    import automatch_engine as E
    rng = np.random.default_rng(2)

    def raster(path, n, H=300, W=400, px=45.0, x0=500000.0, desc=None):
        with rasterio.open(path, 'w', driver='GTiff', height=H, width=W, count=n, dtype='uint16', crs='EPSG:32643',
                           transform=from_origin(x0, 1700000, px, px), nodata=0) as d:
            for b in range(1, n + 1):
                d.write((500 + 100 * rng.random((H, W))).astype('uint16'), b)
                if desc:
                    d.set_band_description(b, desc[b - 1])
        return path
    mv = raster(os.path.join(tmp, 'G1A_MV_G_TEST.tif'), 6)
    hv = raster(os.path.join(tmp, 'G1A_HV_G_TEST.tif'), 158, px=315.0, H=60, W=80)
    hs = raster(os.path.join(tmp, 'G1A_HS_G_TEST.tif'), 256, px=180.0, H=100, W=140)
    check('cloud: MV red / green / nir are B3, B2, B6 (650, 555, 860 nm)', C.choose_bands(mv, 'MV')[0], [3, 2, 6])
    b, how, wl = C.choose_bands(hv, 'HV')
    check('cloud: HV bands nearest 650 / 560 / 860 nm over 375-1000 nm',
          (all(abs(w - t) < 5 for w, t in zip(wl, (650, 560, 860))), how.startswith('red')), (True, True))
    try:
        C.choose_bands(hs, 'HS')
        refused = ''
    except ValueError as e:
        refused = str(e)
    check('cloud: HS (SWIR only) is refused, pointing to cloud_mask_from', 'cloud_mask_from' in refused, True)
    import cv2

    def textured(path, n, px):
        H, W = 160, 200
        base = cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), 2)
        base /= base.std()
        with rasterio.open(path, 'w', driver='GTiff', height=H, width=W, count=n, dtype='uint16', crs='EPSG:32643',
                           transform=from_origin(500000, 1700000, px, px), nodata=0) as d:
            for b in range(1, n + 1):
                gain = 200.0 * np.exp(-0.5 * ((b - n * 0.6) / (n * 0.15)) ** 2)
                d.write(np.clip(800 + gain * base + rng.normal(0, 8, (H, W)), 1, 65535).astype('uint16'), b)
        return path
    hvq = textured(os.path.join(tmp, 'G1A_HV_G_Q.tif'), 40, 315.0)
    hsq = textured(os.path.join(tmp, 'G1A_HS_G_Q.tif'), 40, 180.0)
    q, how, _ = C.choose_bands(hvq, 'HV', choice='quality')
    check('cloud: quality choice takes the 3 crispest bands, short to long wavelength',
          (len(q), q == sorted(q), how.startswith('the three crispest')), (3, True, True))
    q, how, _ = C.choose_bands(hsq, 'HS', choice='quality')
    check('cloud: on HS the quality choice runs but says the model was not trained on such bands',
          (len(q), 'not trained' in how), (3, True))
    named = raster(os.path.join(tmp, 'named.tif'), 3, desc=['560 nm', '660 nm', '870 nm'])
    check('cloud: band centres from the band descriptions', C.choose_bands(named, 'other')[0], [2, 1, 3])

    def fake(arr, nodata, model_dir, device):           # thick cloud in a square, shadow beside it
        cls = np.zeros(arr.shape[1:], np.uint8)
        h, w = cls.shape
        cls[h // 4:h // 2, w // 4:w // 2] = 1
        cls[h // 2:h // 2 + 10, w // 4:w // 2] = 3
        return cls

    class Sc:
        raster_path = mv
    MECH = {'cloud_dilate_px': 1, 'cloud_refine': False, 'cloud_mask_classes': [1, 2, 3],   # the model alone
            'cloud_method': 'omnicloudmask'}
    cache, out = os.path.join(tmp, 'cache_cloud'), os.path.join(tmp, 'out_cloud')
    with contextlib.redirect_stdout(io.StringIO()):
        rasters, info = C.prepare(MECH, Sc(), ['band3', 'band5'], cache, out, 'MV', fake)
    with rasterio.open(rasters['band5'][0]) as m, rasterio.open(mv) as o:
        a, orig = m.read(1), o.read(5)
    H, W = a.shape
    check('cloud: the matched bands are copied with cloud and shadow (grown 1 px) set to no data',
          (int(a[H // 3, W // 3]), int(a[H // 2 + 5, W // 3]), int(a[H // 4 - 1, W // 3]), int(a[5, 5]) == int(orig[5, 5])),
          (0, 0, 0, True))
    jp = glob.glob(os.path.join(out, 'CLOUD_PARAMS_*.txt'))
    jtxt = open(jp[0], encoding='utf-8').read() if len(jp) == 1 else ''
    check('cloud: CLOUD_PARAMS.txt in the job folder names what was masked and how',
          ('masked_classes: thick cloud, thin cloud, shadow' in jtxt, 'grown_px: 1' in jtxt,
           "check: none: the model's result as it is" in jtxt), (True, True, True))
    check('cloud: statistics and CLOUD_INFO.json in the job folder',
          (round(info['thick_pct']), os.path.exists(os.path.join(out, 'CLOUD_INFO.json'))), (6, True))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        C.prepare(MECH, Sc(), ['band3'], cache, out, 'MV', lambda *a: 1 / 0)
    check('cloud: the mask is reused from the cache, not predicted again', 'reused' in buf.getvalue(), True)
    # confidence threshold: an unsure 'thin cloud' stays clear
    probs = np.zeros((4, 2, 2), np.float32)
    probs[:, 0, 0] = (0.1, 0.8, 0.1, 0.0)     # sure thick cloud
    probs[:, 0, 1] = (0.45, 0.05, 0.5, 0.0)   # most likely thin cloud, but only 55 % cloud
    probs[:, 1, 0] = (0.1, 0.0, 0.0, 0.9)     # sure shadow
    probs[:, 1, 1] = (0.9, 0.05, 0.05, 0.0)   # clear
    check('cloud: cloud only when the model is sure (P(thick)+P(thin) >= 0.7), else clear',
          C.classify(probs, 0.7).tolist(), [[1, 0], [3, 0]])
    check('cloud: at 0.5 the unsure pixel is thin cloud', C.classify(probs, 0.5).tolist(), [[1, 2], [3, 0]])

    def dark_fake(arr, nodata, model_dir, device):       # 'cloud' on the darkest pixels: ground taken for cloud
        return (arr[0] < np.percentile(arr[0], 30)).astype(np.uint8)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        _, dinfo = C.prepare({'cloud_refine': False, 'cloud_method': 'omnicloudmask'}, Sc(), [],
                             os.path.join(tmp, 'cache_dark'),
                              os.path.join(tmp, 'out_dark'), 'MV', dark_fake)
    check('cloud: dark "clouds" are flagged (brightness check), with a quicklook to look at',
          (dinfo['dark_cloud_pct'] > 90, 'CHECK' in buf.getvalue(),
           os.path.exists(os.path.join(tmp, 'out_dark', 'CLOUD_QUICKLOOK.png'))), (True, True, True))
    # HS takes the mask of the HV product of the same pass, laid on by map coordinates
    hv2 = raster(os.path.join(tmp, 'G1A_HV_G_PASS.tif'), 158, px=315.0, H=60, W=80, x0=500000.0)
    hs2 = raster(os.path.join(tmp, 'G1A_HS_G_PASS.tif'), 256, px=180.0, H=100, W=140, x0=500000.0)

    class Hs:
        raster_path = hs2
    with contextlib.redirect_stdout(io.StringIO()):
        rasters, info = C.prepare({'cloud_mask_from': hv2, 'cloud_from_margin_px': 0, 'cloud_dilate_px': 0,
                                   'cloud_refine': False, 'cloud_from_method': 'omnicloudmask'}, Hs(),
                                  ['band40'], os.path.join(tmp, 'cache_hs'), '', 'HS', fake)
    with rasterio.open(info['mask']) as m:
        cls = m.read(1)
    # HV square: rows 15-30, cols 20-40 at 315 m -> HS rows ~26-52, cols ~35-70 at 180 m
    check('cloud: HS gets the HV mask at the same ground (map coordinates)',
          (int(cls[40, 50]), int(cls[5, 5]), 'from G1A_HV_G_PASS' in info['band_choice']), (1, 0, True))
    # the engine reads the masked copy, and the pair cache follows it
    sc = E.InputScene(mv, E.PipelineConfig())
    sc.channel_override = {'band3': ['/x/band3_cloudmasked.tif', 1]}
    check('cloud: the engine reads the masked copy of a channel', sc.channel_raster('band3', ''),
          ('/x/band3_cloudmasked.tif', 1))
    k1 = E.pair_cache_key(sc, 'band3', tmp, E.PipelineConfig())
    k2 = E.pair_cache_key(sc, 'band3', tmp, E.PipelineConfig(channel_rasters={'band3': ['/x/m.tif', 1]}))
    check('cloud: masked and unmasked runs keep separate pair caches', k1 != k2, True)
    # the real model, when installed with its weights (AUTOMATCH_OCM_WEIGHTS)
    wdir = os.environ.get('AUTOMATCH_OCM_WEIGHTS', '')
    try:
        import omnicloudmask  # noqa: F401
        have = bool(wdir) and all(os.path.exists(os.path.join(wdir, n)) for n in C.weight_files())
    except Exception:
        have = False
    if have:
        with contextlib.redirect_stdout(io.StringIO()):
            probs = C.predict(np.stack([rng.random((256, 256)) * 1000 + 100 for _ in range(3)]), 0.0, wdir, 'cpu')
        cls = C.classify(probs, 0.7)
        check('cloud: OmniCloudMask gives class probabilities, turned into classes 0-3',
              (probs.shape, bool(np.allclose(probs.sum(0), 1, atol=0.01)), cls.shape, set(np.unique(cls)) <= {0, 1, 2, 3}),
              ((4, 256, 256), True, (256, 256), True))
        check('cloud: preflight finds the weights', C.check({'cloud_model_dir': wdir}), [])
    else:
        print('SKIP  cloud: OmniCloudMask or its weights not here (set AUTOMATCH_OCM_WEIGHTS)')
    check('cloud: preflight names missing weights',
          any('weights missing' in p or 'not installed' in p for p in C.check({'cloud_model_dir': tmp})), True)
    # bright blobs only: what the model took for cloud on G1A MV (water, vegetation, specks) goes
    H, W = 400, 600
    land = 500 + rng.normal(0, 40, (3, H, W)).astype(np.float32)
    model = np.zeros((H, W), np.uint8)
    land[:, 50:90, 50:90] = 2000                         # a thick cloud: bright in every band, 1600 px (3.2 km2)
    model[50:90, 50:90] = 1
    land[0:2, 200:260, 50:110] = 300                     # vegetation: dark red / green, bright NIR
    land[2, 200:260, 50:110] = 1500
    model[200:260, 50:110] = 2                           # ... taken for thin cloud
    land[:, 300:310, 300:310] = 2000                     # a bright speck taken for cloud (100 px, 0.2 km2)
    model[300:310, 300:310] = 1
    land[:, 100:140, 500:580] = 120                      # water far from any cloud, taken for shadow
    model[100:140, 500:580] = 3
    model[90:100, 50:90] = 3                             # the cloud's own shadow beside it
    valid = np.ones((H, W), bool)
    ref, gone = C.refine(model, land, valid, 45.0, [650.0, 555.0, 860.0], 90.0, 1.0, 10.0)
    check('cloud refine: the bright cloud blob and its shadow stay; vegetation, a speck and far water go',
          (int(ref[70, 70]), int(ref[95, 70]), int(ref[230, 80]), int(ref[305, 305]), int(ref[120, 540]),
           gone['blobs'], gone['removed_dark_cloud_pct'] > 0, gone['removed_small_blob_pct'] > 0,
           gone['removed_far_shadow_pct'] > 0), (1, 3, 0, 0, 0, 1, True, True, True))
    check('cloud: by default only thick cloud is masked, after the bright-blob check',
          (J_default_classes(), C.refine_options({}), C.refine_options({'cloud_refine': False})),
          ([1], C.REFINE_DEFAULTS, None))
    # the mask alone, without a run: the model once, a mask and quicklook per threshold
    calls = []

    def prob_fake(arr, nodata, model_dir, device):     # a sure cloud square, an unsure ring around it
        calls.append(1)
        h, w = arr.shape[1:]
        p = np.zeros((4, h, w), np.float32)
        p[0] = 1.0
        p[:, h // 4 - 10:h // 2 + 10, w // 4 - 10:w // 2 + 10] = np.array([0.4, 0.0, 0.6, 0.0])[:, None, None]
        p[:, h // 4:h // 2, w // 4:w // 2] = np.array([0.05, 0.9, 0.05, 0.0])[:, None, None]
        return p
    tdir = os.path.join(tmp, 'cloud_test')
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rows = C.standalone(mv, tdir, '', None, 'spec', [0.5, 0.7, 0.85], predictor=prob_fake, refine_opts=None,
                            method='omnicloudmask')
    pct = [r['cloud_pct'] for r in rows]
    check('cloud test: the model runs once; each threshold has its mask, quicklook and row in CLOUD_TEST.csv',
          (len(calls), [r['confidence'] for r in rows], all(os.path.exists(r['mask']) and os.path.exists(r['quicklook'])
                                                             for r in rows),
           len(pd.read_csv(os.path.join(tdir, rows[0]['folder'], 'CLOUD_TEST.csv'))), rows[0]['sensor'],
           rows[0]['bands']),
          (1, [0.5, 0.7, 0.85], True, 3, 'MV', '3 2 6'))
    check('cloud test: a stricter threshold drops the unsure ring', (pct[0] > pct[1], pct[1] == pct[2]), (True, True))
    pp = os.path.join(tdir, rows[0]['folder'], 'conf_0.7', f"CLOUD_PARAMS_{rows[0]['run']}.txt")
    params = dict(l.rstrip('\n').split(': ', 1) for l in open(pp, encoding='utf-8')) if os.path.exists(pp) else {}
    check('cloud test: CLOUD_PARAMS.txt beside each mask says how it was made and what it found',
          (params.get('bands'), params.get('confidence'), params.get('check', '').startswith('none'),
           params.get('variant'), 'automatch' in params, params.get('cloud_pct') == str(rows[1]['cloud_pct'])),
          ('band3, band2, band6', '0.7', True, 'bands_3-2-6_model_only', True, True))
    with contextlib.redirect_stdout(io.StringIO()):
        rows2 = C.standalone(mv, tdir, '', None, 'spec', [0.7], predictor=prob_fake, refine_opts=None,
                             method='omnicloudmask')
    check('cloud test: a second run with the same bands gets its own folder; CLOUD_TEST_ALL.csv keeps both',
          (rows2[0]['folder'] != rows[0]['folder'], rows2[0]['folder'].endswith('bands_3-2-6_model_only')
           or rows2[0]['folder'].endswith('bands_3-2-6_model_only_2'),
           len(pd.read_csv(os.path.join(tdir, 'CLOUD_TEST_ALL.csv')))), (True, True, 4))
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        hrows = C.standalone(hs2, os.path.join(tmp, 'cloud_test_hs'), '', None, 'spec', [0.7], mask_from=hv2,
                             margin_px=0, predictor=prob_fake, refine_opts=None, from_method='omnicloudmask')
    with rasterio.open(hrows[0]['mask']) as m:
        hcls = m.read(1)
    with rasterio.open(hrows[-1]['mask']) as m:
        ucls = m.read(1)
    check('cloud test: HS gets its own SWIR-test mask, plus the mask of its VNIR pass on its own grid',
          (len(calls), len(hrows), hrows[0]['method'], hcls.shape, ucls.shape, hrows[-1]['cloud_pct'] > 0,
           'G1A_HV_G_PASS' in hrows[-1]['band_choice']),
          (1, 2, 'swir', (100, 140), (100, 140), True, True))
    calls.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        orows = C.standalone(hs2, os.path.join(tmp, 'cloud_test_hs'), '', None, 'spec', [0.7], mask_from=hv2,
                             margin_px=0, predictor=prob_fake, refine_opts=None, method='omnicloudmask')
    check('cloud test: method omnicloudmask on HS: the VNIR pass\'s mask alone, as before',
          (len(calls), len(orows), orows[0]['cloud_pct'] > 0, 'from G1A_HV_G_PASS' in orows[0]['band_choice']),
          (1, 1, True, True))
    import automatch_job as J
    import automatch_gpuaas as G
    real = C.predict
    C.predict = prob_fake
    try:
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = J.main(['cloud', mv, '--out', os.path.join(tmp, 'cloud_cli'), '--conf', '0.7', '--model-dir', '',
                         '--method', 'omnicloudmask'])
        cli_ok = bool(glob.glob(os.path.join(tmp, 'cloud_cli', '*_bands_3-2-6', 'conf_0.7', 'CLOUD_MASK.tif')))
        mf = os.path.join(tmp, 'mode_cloud.json')
        with open(mf, 'w') as f:
            json.dump({'mode': 'cloud', 'cloud_test_confidences': [0.6, 0.9], 'cloud_method': 'omnicloudmask'}, f)
        with contextlib.redirect_stdout(io.StringIO()) as buf2:
            rc2 = G.main(['gpuaas', '.', os.path.join(tmp, 'svc_cloud'), f'{mv},{tmp},{mf}'])
    finally:
        C.predict = real
    have_ocm = not C.check({})
    if have_ocm:
        check('cloud test: command line (automatch_job.py cloud) and service mode "cloud"',
              (rc, cli_ok, rc2, sorted(re.sub(r'^\d{8}_\d{6}_', '<time>_', n)
                                       for n in os.listdir(os.path.join(tmp, 'svc_cloud', 'cloud_test')))),
              (0, True, 0, ['<time>_bands_3-2-6', 'CLOUD_TEST_ALL.csv']))
    else:
        check('cloud test: without omnicloudmask the command line and service mode say so (exit 2)', (rc, rc2), (2, 2))


def test_cloud_sweep(tmp):
    """Cloud benchmark: every combination of thresholds, band sets (spec + every
    3 of the crispest) and bright-blob settings from one model run per band
    set; against a reference mask (raster or polygons) the bright-blob check
    beats the model alone where the model took vegetation for thick cloud."""
    import contextlib
    import glob
    import io
    import cv2
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    from pyproj import Transformer
    import automatch_cloudsweep as S
    check('sweep: ranges lo-hi:step keep the end; lists as given',
          (S.parse_range('0.6-0.99:0.1'), S.parse_range('60-90:5'), S.parse_range('0.25, 1, 4'), S.parse_range([10, 5])),
          ([0.6, 0.7, 0.8, 0.9, 0.99], [60, 65, 70, 75, 80, 85, 90], [0.25, 1.0, 4.0], [5.0, 10.0]))
    rng = np.random.default_rng(31)
    H, W, crs = 400, 500, 'EPSG:32643'
    tr = from_origin(500000, 1700000, 45, 45)
    img = os.path.join(tmp, 'G1A_MV_G_SWEEP.tif')
    with rasterio.open(img, 'w', driver='GTiff', height=H, width=W, count=6, dtype='uint16', crs=crs, transform=tr,
                       nodata=0) as d:
        for b in range(1, 7):
            t = cv2.GaussianBlur(rng.normal(size=(H, W)).astype(np.float32), (0, 0), 2)
            a = 600 + 120 * t / t.std() + rng.normal(0, 6, (H, W))
            a[50:110, 60:140] = 2400                           # a thick cloud, bright in every band
            a[250:320, 300:400] = 250 if b <= 3 else 1800      # vegetation: dark visible, bright NIR
            d.write(np.clip(a, 1, 65000).astype('uint16'), b)
    ref = os.path.join(tmp, 'sweep_ref.tif')
    with rasterio.open(ref, 'w', driver='GTiff', height=H, width=W, count=1, dtype='uint8', crs=crs, transform=tr) as d:
        m = np.zeros((H, W), np.uint8)
        m[50:110, 60:140] = 1
        d.write(m, 1)
    calls = []

    def fake(arr, nodata, model_dir, device):                   # the model takes the vegetation for thick cloud too
        calls.append(1)
        p = np.zeros((4,) + arr.shape[1:], np.float32)
        p[0] = 1.0
        p[:, 50:110, 60:140] = np.array([0.02, 0.95, 0.03, 0.0])[:, None, None]
        p[:, 250:320, 300:400] = np.array([0.04, 0.93, 0.03, 0.0])[:, None, None]
        return p
    out = os.path.join(tmp, 'sweep_out')
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        res = S.run([img], out, [ref], '', '0.6-0.9:0.1', '60-90:15', [0.25, 1], [10], 6, True, [1], '', None,
                    2048, 1, predictor=fake, method='omnicloudmask')
    df = res['rows']
    sets = df['band_set'].unique().tolist()
    check('sweep: one model run per band set (spec + every 3 of the 6 crispest; + 1 for the best at full size), '
          'every combination from it',
          (len(calls), len(sets), 'spec' in sets, len(df), len(df) == len(sets) * 4 * (1 + 3 * 2 * 1)),
          (len(sets) + 1, 21, True, len(sets) * 28, True))
    best = df.sort_values('ref_f1', ascending=False).iloc[0]
    model = df[(df['band_set'] == 'spec') & (df['check'] == 'none') & (df['confidence'] == 0.7)].iloc[0]
    check('sweep: against the reference the bright-blob check is right (F1 ~1), the model alone is not',
          (best['check'], best['ref_f1'] > 0.95, model['ref_f1'] < 0.8, model['ref_precision'] < 0.6),
          ('bright blobs', True, True, True))
    f = res['folder']
    pngs = glob.glob(os.path.join(f, 'G1A_MV_G_SWEEP', '*', '*.png'))
    check('sweep: summary, one PNG per threshold x (model alone, each brightness) and band set, named in the CSV; '
          'no stacked sheets unless asked; the best combination at full size; its settings',
          (os.path.exists(os.path.join(f, 'CLOUD_SWEEP_SUMMARY.csv')), len(pngs), int(df['png'].notna().sum()),
           os.path.exists(os.path.join(f, 'G1A_MV_G_SWEEP', 'spec', 'conf0.7_bright75_blob1_shadow10.png')),
           len(glob.glob(os.path.join(f, 'SHEET_*.png'))), bool(glob.glob(os.path.join(f, 'top_1_*', 'CLOUD_MASK.tif'))),
           len(glob.glob(os.path.join(f, 'CLOUD_SWEEP_PARAMS_*.txt'))), 'against the reference' in buf.getvalue()),
          (True, 21 * 4 * 4, 21 * 4 * 4, True, 0, True, 1, True))
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    xs, ys = [500000 + 60 * 45, 500000 + 140 * 45], [1700000 - 50 * 45, 1700000 - 110 * 45]
    ring = [to_ll.transform(x, y) for x, y in ((xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1]),
                                                (xs[0], ys[0]))]
    gj = os.path.join(tmp, 'sweep_ref.geojson')
    with open(gj, 'w') as fh:
        json.dump({'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {},
                                                              'geometry': {'type': 'Polygon', 'coordinates': [ring]}}]},
                  fh)
    import automatch_cloud as Cm
    import automatch_gpuaas as G
    mf = os.path.join(tmp, 'mode_cloudsweep.json')
    with open(mf, 'w') as fh:
        json.dump({'mode': 'cloudsweep', 'cloud_sweep_conf': '0.7', 'cloud_sweep_bright': '90',
                   'cloud_sweep_blob_km2': [1], 'cloud_sweep_shadow_km': [10], 'cloud_sweep_crisp': 0,
                   'cloud_sweep_reference': [ref]}, fh)
    real, real_check = Cm.predict, Cm.check
    Cm.predict, Cm.check = fake, (lambda job: [])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc = G.main(['gpuaas', '.', os.path.join(tmp, 'svc_sweep'), f'{img},{tmp},{mf}'])
    finally:
        Cm.predict, Cm.check = real, real_check
    made = glob.glob(os.path.join(tmp, 'svc_sweep', 'cloud_sweep', '*_sweep', 'CLOUD_SWEEP.csv'))
    check('sweep: the GPU service mode "cloudsweep" runs it from the job file (with its reference)',
          (rc, len(made), 'ref_f1' in pd.read_csv(made[0]).columns if made else None), (0, 1, True))
    a_r, _ = S.load_reference(ref, img)
    a_g, kg = S.load_reference(gj, img)
    iou = (a_r & a_g).sum() / max((a_r | a_g).sum(), 1)
    check('sweep: cloud outlines drawn as polygons (GeoJSON) give the same reference as the raster',
          (iou > 0.95, bool(kg.all())), (True, True))


def J_default_classes():
    import automatch_job as J
    return J.normalize({})['cloud_mask_classes']


def test_ml_cloud_robust(tmp):
    """ML infrared tests that cannot put a whole scene under cloud: a
    calibration offset between bands (split / ice) and cold clear ground
    (under 240 K) stay clear; a mask hiding nearly all the scene is not
    applied; the fingerprint changes for ML cloud runs, not for others."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    import automatch_cloudphys as P
    import automatch_job as J
    H, W, px = 120, 120, 1200.0
    yy, xx = np.mgrid[0:H, 0:W]
    valid = np.ones((H, W), bool)
    thick = (yy - 35) ** 2 + (xx - 35) ** 2 < 14 ** 2
    cirrus = (yy > 75) & (yy < 105) & (xx > 70) & (xx < 110)
    rest = ~thick & ~cirrus

    def bts(ground, off, cloud_k=228.0):
        bt = {u: ground + off[u] for u in P.ML_UM}
        for u in P.ML_UM:
            bt[u] = np.where(thick, cloud_k + 0.3 * (u - 10.8), bt[u])
        bt[10.8] = np.where(cirrus, ground - 2.0, bt[10.8])
        bt[12.0] = np.where(cirrus, ground + off[12.0] - 5.0, bt[12.0])
        return bt
    ground = 300.0 + 3 * np.sin(xx / 15.0)
    # the 12 um band reads 3 K cold and the 8.5 um band 3 K warm, everywhere (calibration)
    biased = {7.35: -40.0, 8.5: 1.5, 9.6: -25.0, 10.8: 0.0, 12.0: -4.0, 13.25: -30.0}
    cls, info = P.ir_mask(bts(ground, biased), valid, px)
    # cold clear ground (a winter night in the mountains): 230 K, a colder cloud on it
    good = {7.35: -40.0, 8.5: -1.5, 9.6: -25.0, 10.8: 0.0, 12.0: -1.0, 13.25: -30.0}
    cold_ground = 230.0 + 2 * np.sin(xx / 15.0)
    ccls, cinfo = P.ir_mask(bts(cold_ground, good, cloud_k=200.0), valid, px)
    check('phys ML: a calibration offset between bands (12 um 3 K cold, 8.5 um 3 K warm) does not make the scene '
          'cloud: clear ground clear, cirrus and thick cloud still found; cold clear ground (230 K) is not cloud',
          ((cls[rest] == 0).mean() > 0.99, (cls[cirrus] == 2).mean() > 0.97, (cls[thick] == 1).mean() > 0.97,
           round(info['split_clear_k'], 1), round(info['ice_clear_k'], 1),
           (ccls[rest] == 0).mean() > 0.97, (ccls[thick] == 1).mean() > 0.97),
          (True, True, True, 4.0, 1.5, True, True))
    # snow: a cold patch (20 K below the ground) whose absorbing bands keep their clear-air deficit and whose
    # surface is smooth -- snow, not cloud; the thick cloud and the cirrus are still found
    snowp = (yy - 90) ** 2 + (xx - 25) ** 2 < 12 ** 2
    sb = bts(ground, good)
    for u in P.ML_UM:
        sb[u] = np.where(snowp, ground - 20.0 + good[u], sb[u])
    scls, sinfo = P.ir_mask(sb, valid, px)
    ncls, _ = P.ir_mask(sb, valid, px, snow=False)
    check('phys ML: snow (cold, clear-sky air above it, smooth) stays clear; without the snow test it is cloud; '
          'thick cloud and cirrus still found',
          ((scls[snowp] == 0).mean() > 0.95, sinfo['test_snow_pct'] > 2, (ncls[snowp] > 0).mean() > 0.9,
           (scls[thick] == 1).mean() > 0.97, (scls[cirrus] == 2).mean() > 0.97), (True, True, True, True, True))
    # G1A ML products store brightness temperature in hundredths of a kelvin (job 1701: ~30000 = 300 K);
    # read as scaled radiance (the default) every test fired. Recognised now; nonsense values stop the mask.
    d0 = os.path.join(tmp, 'ml_bt')
    os.makedirs(d0, exist_ok=True)
    bt_img = os.path.join(d0, 'G1A_ML_G_07DEC2026_BT.tif')
    stored = bts(ground, good)
    with rasterio.open(bt_img, 'w', driver='GTiff', width=W, height=H, count=6, dtype='uint16', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, px, px), nodata=0) as f:
        f.write(np.stack([np.round(stored[u] * 100.0) for u in P.ML_UM]).astype(np.uint16))
    import contextlib as _cl
    import io as _io
    with _cl.redirect_stdout(_io.StringIO()) as out_bt:
        dbt = C.load_phys(bt_img, 'ir', 'ML', 0.001, (), 'W/cm2/sr/um')
        ibt = C.compute_phys(bt_img, 'ir', os.path.join(d0, 'mask'), C.phys_options({}, 'ir'), 'ML', data=dbt)
    with rasterio.open(ibt['mask']) as m:
        cbt = m.read(1)
    rb_k = P.read_bt({u: stored[u] for u in P.ML_UM}, valid, 1.0, 'K')
    junk = {u: np.full((H, W), 5000.0) for u in P.ML_UM}     # flat in radiance: no real scene
    junk2 = {u: np.full((H, W), v) for u, v in zip(P.ML_UM, (120.0, 9000.0, 40.0, 5000.0, 700.0, 30.0))}
    junk_err = ''
    for jk in (junk, junk2):
        try:
            P.read_bt(jk, valid, 0.001, 'W/cm2/sr/um')
            junk_err += 'read;'
        except ValueError as e:
            junk_err += 'Set radiance_unit;' if 'Set radiance_unit' in str(e) else str(e)
    check('phys ML: brightness temperature stored in hundredths of a kelvin is recognised (not taken for radiance): '
          'ground ~300 K, clear ground clear, cloud found, the log says so; radiance_unit K reads it as given; '
          'values that read as no Earth temperatures with agreeing bands stop the mask',
          (dbt['unit'], dbt['value_factor'], abs(dbt['bt108_median_k'] - 300) < 3, 'brightness temperatures' in
           (dbt.get('unit_note') or ''), (cbt[rest] == 0).mean() > 0.99, (cbt[thick] == 1).mean() > 0.97,
           rb_k['unit'], rb_k['note'], junk_err),
          ('K', 0.01, True, True, True, True, 'K', '', 'Set radiance_unit;Set radiance_unit;'))
    # a mask hiding the whole scene is not applied (cloud_max_share), unless asked
    d = os.path.join(tmp, 'ml_skip')
    os.makedirs(d, exist_ok=True)
    img = os.path.join(d, 'G1A_ML_G_SKIP.tif')
    with rasterio.open(img, 'w', driver='GTiff', width=40, height=40, count=1, dtype='float32', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, 1200, 1200), nodata=0) as f:
        f.write(np.full((1, 40, 40), 900.0, np.float32))
    mask = os.path.join(d, 'CLOUD_MASK.tif')
    with rasterio.open(mask, 'w', driver='GTiff', width=40, height=40, count=1, dtype='uint8', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, 1200, 1200), nodata=255) as f:
        f.write(np.ones((1, 40, 40), np.uint8))
    info0 = {'key': 'k', 'mask': mask, 'cloud_pct': 100.0, 'thick_pct': 100.0, 'thin_pct': 0.0, 'shadow_pct': 0.0,
             'test_very_cold_pct': 100.0, 'bt108_median_k': 231.0, 'radiance_unit': 'W/cm2/sr/um'}
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out1, run1 = C._finish({'cloud_mask_classes': [1]}, img, dict(info0), ['band1'], d, '')
        out2, run2 = C._finish({'cloud_mask_classes': [1], 'cloud_max_share': 1.0}, img, dict(info0), ['band1'], d, '')
    job = J.normalize({'input_path': img, 'detectors': ['disk'], 'cloud_mask': 'on'})
    k_def = J._sweep_key(job, 512, None)
    k_same = J._sweep_key(dict(job, cloud_max_share=0.9), 512, None)
    k_chg = J._sweep_key(dict(job, cloud_max_share=0.95), 512, None)
    blob_ml = J._key_blob(job, 512, None)
    blob_off = J._key_blob(dict(job, cloud_mask='none'), 512, None)
    blob_mv = J._key_blob(dict(job, input_path=os.path.join(d, 'G1A_MV_G_X.tif')), 512, None)
    check('cloud mask hiding the whole scene: not applied (said so, with the tests that fired), applied with '
          'cloud_max_share 1; cloud_max_share at its default leaves the fingerprint as before; ML cloud runs carry '
          'the infrared tests\' version',
          (out1, run1['mask_applied'], 'NOT APPLIED' in buf.getvalue(), 'very cold 100 %' in buf.getvalue(),
           list(out2), run2['mask_applied'], k_def == k_same, k_def != k_chg, 'cloud_max_share' in blob_ml,
           blob_ml.get('_ir_tests'), '_ir_tests' in blob_off, '_ir_tests' in blob_mv),
          ({}, False, True, True, ['band1'], True, True, True, False, C.IR_TESTS_VERSION, False, False))


def test_cloud_phys(tmp):
    """Cloud masks from physics for ML (infrared tests) and HS (SWIR tests):
    Planck round trip, the radiance unit found from the values, thick cloud
    and thin cirrus (split window) found and clear ground left clear, cold
    terrain spared when earlier scenes give the clear sky, the 1.38 um cirrus
    test, night, the method chosen by sensor, the VNIR mask added only where
    it covers, the job's masked copies and cache, the cloud test tool and the
    sweep over the test settings."""
    import contextlib
    import glob
    import io
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    import automatch_cloudphys as P
    import automatch_cloudsweep as CS
    T = np.array([220.0, 250.0, 285.0, 310.0])
    planck = (lambda T, u: P.C1 / (u ** 5 * (np.exp(P.C2 / (u * T)) - 1)))
    check('phys: inverse Planck gives back the temperature', np.round(P.planck_bt(planck(T, 10.8), 10.8), 3).tolist(),
          T.tolist())
    H, W, px = 120, 120, 1200.0
    yy, xx = np.mgrid[0:H, 0:W]
    um = P.ML_UM
    off = {7.35: -40.0, 8.5: -1.5, 9.6: -25.0, 10.8: 0.0, 12.0: -1.0, 13.25: -30.0}

    def scene(t108, thick=None, cirrus=None):
        bt = {u: t108 + off[u] for u in um}
        if thick is not None:
            for u in um:
                bt[u] = np.where(thick, 228.0 + 0.3 * (u - 10.8), bt[u])
        if cirrus is not None:
            bt[10.8] = np.where(cirrus, t108 - 2.0, bt[10.8])
            bt[12.0] = np.where(cirrus, t108 - 6.0, bt[12.0])
        return bt

    def ml(path, bt, unit='cm-1', x0=500000.0):
        conv = {'cm-1': lambda L, u: L * u ** 2 / 10.0, 'um': lambda L, u: L}[unit]   # to the stored unit
        v = np.stack([np.round(conv(planck(bt[u], u), u) / 0.001) for u in um]).astype(np.float32)
        v[:, :3, :] = 0                                        # a no-data strip
        with rasterio.open(path, 'w', driver='GTiff', width=W, height=H, count=6, dtype='float32', crs='EPSG:32644',
                           transform=from_origin(x0, 2500000, px, px), nodata=0) as d:
            d.write(v)
        return path
    ground = 300.0 + 3 * np.sin(xx / 15.0)
    thick = (yy - 35) ** 2 + (xx - 35) ** 2 < 14 ** 2
    cirrus = (yy > 75) & (yy < 105) & (xx > 70) & (xx < 110)
    img = ml(os.path.join(tmp, 'G1A_ML_G_PHYS.tif'), scene(ground, thick, cirrus))
    with contextlib.redirect_stdout(io.StringIO()):
        d = C.load_phys(img, 'ir', 'ML', 0.001)
        info = C.compute_phys(img, 'ir', os.path.join(tmp, 'phys_ir'), C.phys_options({}, 'ir'), 'ML', data=d)
    with rasterio.open(info['mask']) as m:
        cls = m.read(1)
    rest = ~thick & ~cirrus & (yy >= 3)
    check('phys: the radiance unit is found from the values (mW/m2/sr/cm-1, x 0.001): ground ~300 K',
          (info['radiance_unit'], abs(info['bt108_median_k'] - 300) < 2), ('mW/m2/sr/cm-1', True))
    check('phys: ML thick cloud found, thin cirrus by the split window, clear ground clear, no data kept',
          ((cls[thick] == 1).mean() > 0.97, (cls[cirrus] == 2).mean() > 0.97, (cls[rest] == 0).mean() > 0.99,
           bool((cls[:3] == 255).all()), info['test_split_pct'] > 5),
          (True, True, True, True, True))
    img_um = ml(os.path.join(tmp, 'G1A_ML_G_UM.tif'), scene(ground))
    bt_um, unit, med = P.to_bt({10.8: C.load_phys(img_um, 'ir', 'ML')['bt'][10.8] * 0 + planck(290.0, 10.8)},
                               np.ones((H, W), bool))
    check('phys: radiance in W/m2/sr/um is read as such', (unit, round(med, 1)), ('W/m2/sr/um', 290.0))
    # cold terrain (a mountain 15 K colder) is no cloud when earlier clear scenes give the clear sky
    mountain = (yy - 60) ** 2 + (xx - 60) ** 2 < 15 ** 2
    terrain = np.where(mountain, ground - 15.0, ground)
    cold = ml(os.path.join(tmp, 'G1A_ML_G_MOUNT.tif'), scene(terrain))
    e1 = ml(os.path.join(tmp, 'G1A_ML_G_EARLY1.tif'), scene(terrain, thick=(yy - 60) ** 2 + (xx - 90) ** 2 < 100))
    e2 = ml(os.path.join(tmp, 'G1A_ML_G_EARLY2.tif'), scene(terrain - 1.0))
    opts = C.phys_options({'cloud_ir_snow': False}, 'ir')        # the clear-sky scenes alone, no snow test
    with contextlib.redirect_stdout(io.StringIO()):
        alone = C.compute_phys(cold, 'ir', os.path.join(tmp, 'phys_m1'), opts, 'ML')
        withc = C.compute_phys(cold, 'ir', os.path.join(tmp, 'phys_m2'), opts, 'ML', clear_paths=[e1, e2])
    with rasterio.open(alone['mask']) as a, rasterio.open(withc['mask']) as b:
        ca, cb = a.read(1), b.read(1)
    check('phys: from the scene alone a cold mountain looks like cloud; with earlier clear scenes (each pixel\'s '
          'warmest) it does not', ((ca[mountain] > 0).mean() > 0.5, (cb[mountain] > 0).mean() < 0.02,
                                   'earlier scene' in withc['clear_sky']), (True, True, True))
    # SWIR: 1.38 um cirrus, bright thick cloud, ground; night
    n = 81
    wl = list(np.linspace(900, 2500, n))
    hsH, hsW = 150, 150
    hy, hx = np.mgrid[0:hsH, 0:hsW]
    rng = np.random.default_rng(5)
    tex = rng.normal(0, 1, (hsH, hsW))
    sthick = (hy - 40) ** 2 + (hx - 40) ** 2 < 15 ** 2
    scir = (hy > 90) & (hy < 130) & (hx > 80) & (hx < 140)
    level = {1250: 50.0, 1380: 2.0, 1650: 40.0, 2200: 20.0}

    def hs_img(path, night=False):
        with rasterio.open(path, 'w', driver='GTiff', width=hsW, height=hsH, count=n, dtype='float32',
                           crs='EPSG:32644', transform=from_origin(500000, 2500000, 180, 180), nodata=0) as dd:
            for b, w in enumerate(wl, 1):
                key = min(level, key=lambda k: abs(k - w))
                a = level[key] * (1 + 0.05 * tex)
                if key == 1380:
                    a = np.where(scir, 14.0, a)
                a = np.where(sthick, {1250: 200.0, 1380: 60.0, 1650: 150.0, 2200: 80.0}[key], a)
                a = a * (1e-4 if night else 1.0) + (0.001 if night else 0)
                dd.write((a / 0.001).astype(np.float32), b)
        return path
    hs = hs_img(os.path.join(tmp, 'G1A_HS_G_PHYS.tif'))
    with contextlib.redirect_stdout(io.StringIO()):
        sinfo = C.compute_phys(hs, 'swir', os.path.join(tmp, 'phys_sw'), C.phys_options({}, 'swir'), 'HS')
    with rasterio.open(sinfo['mask']) as m:
        sc = m.read(1)
    check('phys: HS thick cloud (bright at 1.25 / 1.65 / 2.2 um) and cirrus (1.38 um ratio) found, ground clear',
          ((sc[sthick] == 1).mean() > 0.95, (sc[scir] == 2).mean() > 0.95, (sc[~sthick & ~scir] == 0).mean() > 0.99),
          (True, True, True))
    hsn = hs_img(os.path.join(tmp, 'G1A_HS_G_NIGHT.tif'), night=True)
    L = {w: np.full((10, 10), 1e-3) + 1e-4 * np.random.default_rng(1).random((10, 10)) for w in (1250, 1380, 1650,
                                                                                                    2200)}
    ncls, ninfo = P.swir_mask(L, np.ones((10, 10), bool), 180.0)
    check('phys: no sunlight in the SWIR (night): no SWIR mask', (ninfo.get('night'), int(ncls.max())), (True, 0))
    del hsn
    mv = os.path.join(tmp, 'G1A_MV_G_PHYS.tif')
    with rasterio.open(mv, 'w', driver='GTiff', width=60, height=60, count=6, dtype='uint16', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000 - 72000, 1200, 1200), nodata=0) as dd:
        for b in range(1, 7):
            dd.write((500 + 100 * rng.random((60, 60))).astype('uint16'), b)
    check('phys: the method by sensor (ML infrared, HS SWIR, MV VNIR tests), or as the job says',
          (C.method_for({}, 'ML', img), C.method_for({}, 'HS', hs), C.method_for({}, 'MV', mv),
           C.method_for({'cloud_method': 'omnicloudmask'}, 'ML', img), C.method_for({'cloud_method': 'swir'}, 'MV'),
           C.sensor_for(os.path.join(tmp, 'G1A_ML_G_PHYS.tif'))), ('ir', 'swir', 'vnir', 'ocm', 'swir', 'ML'))

    def fake(arr, nodata, model_dir, device):              # the VNIR model: thick cloud over its left half
        cl = np.zeros(arr.shape[1:], np.uint8)
        cl[5:25, 2:30] = 1
        return cl
    # the MV image covers the lower-left quarter of the ML image (rows and columns 60-120 / 0-60): its mask is
    # added there only

    class Sc:
        raster_path = img
    job = {'cloud_mask_from': mv, 'cloud_from_margin_px': 0, 'cloud_dilate_px': 0, 'cloud_refine': False,
           'cloud_mask_classes': [1, 2], 'cloud_from_method': 'omnicloudmask'}
    cache, out = os.path.join(tmp, 'phys_cache'), os.path.join(tmp, 'phys_out')
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        rasters, pinfo = C.prepare(job, Sc(), ['band4'], cache, out, 'ML', fake)
    with rasterio.open(pinfo['mask']) as m:
        cu = m.read(1)
    laid = np.zeros((H, W), bool)
    laid[65:85, 2:30] = True                               # MV rows 5-25 -> ML rows 65-85
    check('phys: an ML image keeps its own mask and gets the VNIR mask added where that covers it',
          ((cu[thick] == 1).mean() > 0.97, (cu[laid & ~cirrus] == 1).mean() > 0.95,
           (cu[cirrus] >= 1).mean() > 0.97, abs(pinfo['covered_by_laid_pct'] - 25) < 2,
           'the mask from G1A_MV_G_PHYS' in pinfo['band_choice'], 'values read as radiance in mW/m2/sr/cm-1' in buf.getvalue()),
          (True, True, True, True, True, True))
    with rasterio.open(rasters['band4'][0]) as m:
        mb = m.read(1)
    check('phys: the matched band copied with thick and thin cloud set to no data; CLOUD_PARAMS in the job folder',
          (bool((mb[thick] == 0).all()), bool((mb[cirrus] == 0).all()), bool((mb[rest & ~laid] != 0).all()),
           len(glob.glob(os.path.join(out, 'CLOUD_PARAMS_*.txt'))) == 1), (True, True, True, True))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        C.prepare(job, Sc(), ['band4'], cache, out, 'ML', lambda *a: 1 / 0)
    check('phys: the mask is reused from the cache', 'reused' in buf.getvalue(), True)
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        C.prepare(dict(job, cloud_ir_dt_k=12.0), Sc(), ['band4'], cache, out, 'ML', fake)
    check('phys: a changed test setting makes the mask again', 'infrared tests on' in buf.getvalue(), True)
    # the cloud test tool: one mask by the tests, and with the VNIR image one per its threshold
    ct = os.path.join(tmp, 'phys_ct')
    with contextlib.redirect_stdout(io.StringIO()):
        rows = C.standalone(img, ct, '', None, 'spec', [0.5, 0.8], predictor=fake, refine_opts=None)
        rows2 = C.standalone(img, ct, '', None, 'spec', [0.5, 0.8], mask_from=mv, margin_px=0, predictor=fake,
                             from_method='omnicloudmask',
                             refine_opts=None)
    allr = pd.read_csv(os.path.join(ct, 'CLOUD_TEST_ALL.csv'))
    check('phys: the cloud test makes the infrared-test mask (own), and with --from one more per VNIR threshold',
          (len(rows), rows[0]['method'], rows[0]['confidence'], len(rows2), [r['confidence'] for r in rows2[1:]],
           os.path.exists(rows[0]['quicklook']), os.path.exists(rows2[2]['quicklook']), len(allr),
           rows2[1]['cloud_pct'] > rows2[0]['cloud_pct']),
          (1, 'ir', None, 3, [0.5, 0.8], True, True, 6, True))
    # the sweep over the infrared-test settings, against a reference
    ref = os.path.join(tmp, 'phys_ref.tif')
    with rasterio.open(ref, 'w', driver='GTiff', width=W, height=H, count=1, dtype='uint8', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, px, px)) as dd:
        dd.write(thick.astype(np.uint8), 1)
    with contextlib.redirect_stdout(io.StringIO()):
        res = CS.run([img], os.path.join(tmp, 'phys_sweep'), [ref], '', ir_dt='4-12:4', ir_split=[1, 2],
                     blob_km2=[1], classes=[1], write_top=1)
    df = res['rows']
    best = df.sort_values('ref_f1', ascending=False).iloc[0]
    check('phys: the sweep runs the infrared tests over dt x split x blob, with F1 against the reference, PNGs '
          'and the best mask at full size',
          (len(df), set(df['method']), sorted(df['ir_dt_k'].unique().tolist()), best['ref_f1'] > 0.95,
           len(glob.glob(os.path.join(res['folder'], 'G1A_ML_G_PHYS', 'ir', '*.png'))),
           len(glob.glob(os.path.join(res['folder'], 'top_1_*', 'CLOUD_MASK.tif'))),
           'ir_dt_k' in res['summary'].columns),
          (6, {'ir'}, [4.0, 8.0, 12.0], True, 6, 1, True))
    text = CS.format_summary(res['summary'])
    check('phys: the sweep summary names the test settings', 'dt 4' in text or 'dt 8' in text, True)
    r = subprocess.run([sys.executable, os.path.join(HERE, 'automatch_cloudsweep.py'), img, cold, '--out',
                        os.path.join(tmp, 'phys_sweep2'), '--reference', ref, ref, '--ir-dt', '4, 8', '--ir-split', '1',
                        '--blob-km2', '0', '--write-top', '0', '--images', 'none', '--device', 'cuda:0,1'],
                       capture_output=True, text=True)
    folders = glob.glob(os.path.join(tmp, 'phys_sweep2', '*_sweep*'))
    d2 = pd.read_csv(os.path.join(folders[0], 'CLOUD_SWEEP.csv')) if folders else pd.DataFrame()
    check('phys: the sweep over two GPUs deals the images round two workers into one sweep folder; merged CSV and '
          'summary', (r.returncode, len(folders), '[GPU 1]' in r.stdout, len(d2),
                      sorted(os.path.basename(i) for i in d2['image'].unique()) if len(d2) else [],
                      os.path.exists(os.path.join(folders[0], 'CLOUD_SWEEP_SUMMARY.csv')) if folders else False,
                      len(glob.glob(os.path.join(folders[0], 'CLOUD_SWEEP_gpu*.csv'))) if folders else 0),
          (0, 1, True, 4, ['G1A_ML_G_MOUNT.tif', 'G1A_ML_G_PHYS.tif'], True, 2))
    with contextlib.redirect_stdout(io.StringIO()):
        res2 = CS.run([hs], os.path.join(tmp, 'phys_sweep_hs'), [], '', swir_k='3, 5', swir_bright='2-4:2',
                      blob_km2=[1], write_top=0)
    d2 = res2['rows']
    check('phys: an HS image sweeps the SWIR tests (cirrus sd x thick spreads)',
          (len(d2), set(d2['method']), sorted(d2['swir_bright_sd'].unique().tolist()),
           bool((d2['thick_pct'] > 2).all())), (4, {'swir'}, [2.0, 4.0], True))
    # the stated radiance unit (G1A: W/cm2/sr/um) is used when it gives Earth temperatures, else overruled
    rad = {10.8: planck(np.full((20, 20), 295.0), 10.8) / 1e4}           # W/m2/sr/um -> W/cm2/sr/um
    ok = np.ones((20, 20), bool)
    u1 = P.pick_unit(rad, ok, 'W/cm2/sr/um')
    u2 = P.pick_unit({10.8: planck(np.full((20, 20), 295.0), 10.8)}, ok, 'W/cm2/sr/um')
    check('phys: the stated unit W/cm2/sr/um is taken when it fits; when it does not, the fitting one, with a warning',
          (u1[0], round(u1[1]), u1[2], u2[0], 'WARNING' in u2[2]), ('W/cm2/sr/um', 295, '', 'W/m2/sr/um', True))
    # MV / HV: VNIR tests -- bright, white and as bright in blue as in red; earlier scenes for snow
    VH = VW = 200
    vy, vx = np.mgrid[0:VH, 0:VW]
    nm = [485, 555, 650, 725, 815, 860]
    cover = {'veg': [0.04, 0.08, 0.05, 0.2, 0.35, 0.38], 'soil': [0.10, 0.14, 0.20, 0.24, 0.27, 0.28],
             'water': [0.06, 0.05, 0.03, 0.02, 0.01, 0.01], 'desert': [0.25, 0.32, 0.40, 0.43, 0.45, 0.46],
             'cloud': [0.70, 0.69, 0.68, 0.67, 0.66, 0.66], 'snow': [0.85, 0.85, 0.83, 0.80, 0.75, 0.74]}
    land = np.where(vx < 115, 'veg', 'soil').astype(object)
    land[(vy > 150) & (vx < 40)] = 'water'
    vdes = (vy - 40) ** 2 + (vx - 160) ** 2 < 24 ** 2
    vsnow = (vy - 160) ** 2 + (vx - 160) ** 2 < 14 ** 2
    vcl = (vy - 55) ** 2 + (vx - 55) ** 2 < 19 ** 2
    vcu = ((vy % 12 < 3) & (vx % 12 < 3) & (vy > 100) & (vy < 140) & (vx > 60) & (vx < 110))   # tiny cumulus
    vsh = (vy > 76) & (vy < 86) & (vx > 35) & (vx < 75) & ~vcl
    land[vdes] = 'desert'
    vrng = np.random.default_rng(3)

    def mv_scene(path, cloud=True, snow=True, extra=None):
        R = np.zeros((6, VH, VW))
        for k, refl in cover.items():
            for i in range(6):
                R[i][land == k] = refl[i]
        for i in range(6):
            if snow:
                R[i][vsnow] = cover['snow'][i]
            if cloud:
                R[i][vsh] *= 0.3
                R[i][vcl | vcu] = cover['cloud'][i]
            if extra is not None:
                R[i][extra] = cover['cloud'][i]
        R *= 1 + 0.04 * vrng.normal(size=(VH, VW))
        E0 = np.array([P.solar_e0(n) for n in nm])[:, None, None]
        with rasterio.open(path, 'w', driver='GTiff', width=VW, height=VH, count=6, dtype='uint16', crs='EPSG:32644',
                           transform=from_origin(500000, 2500000, 45, 45), nodata=0) as dd:
            dd.write(np.clip(R * E0 * 15, 1, 65000).astype('uint16'))
        return path
    mvi = mv_scene(os.path.join(tmp, 'G1A_MV_G_VNIR.tif'))
    with contextlib.redirect_stdout(io.StringIO()):
        vi = C.compute_phys(mvi, 'vnir', os.path.join(tmp, 'phys_vn'), C.phys_options({}, 'vnir'), 'MV')
    with rasterio.open(vi['mask']) as m:
        vc = m.read(1)
    vrest = ~vcl & ~vcu & ~vsh & ~vdes & ~vsnow
    check('phys: MV VNIR tests: thick cloud and tiny cumulus (no blob limit) found, its shadow, bright desert, '
          'vegetation, soil and water clear',
          ((vc[vcl] == 1).mean() > 0.97, (vc[vcu] >= 1).mean() > 0.9, (vc[vsh] == 3).mean() > 0.9,
           (vc[vdes] == 0).mean() > 0.99, (vc[vrest] == 0).mean() > 0.99, 'B6 (860 nm)' in vi['vnir_bands']),
          (True, True, True, True, True, True))
    early = [mv_scene(os.path.join(tmp, f'G1A_MV_G_EARLY{i}.tif'), cloud=False,
                      extra=((vy - 170) ** 2 + (vx - 40 - 50 * i) ** 2 < 100) if i == 1 else None) for i in range(3)]
    with contextlib.redirect_stdout(io.StringIO()):
        vj = C.compute_phys(mvi, 'vnir', os.path.join(tmp, 'phys_vn2'), C.phys_options({}, 'vnir'), 'MV',
                            clear_paths=early)
    with rasterio.open(vj['mask']) as m:
        vc2 = m.read(1)
    check('phys: from one scene snow is taken for cloud; with earlier scenes (each pixel\'s darkest) it is not, '
          'and the cloud still is', ((vc[vsnow] >= 1).mean() > 0.9, (vc2[vsnow] == 0).mean() > 0.95,
                                     (vc2[vcl] == 1).mean() > 0.97, 'earlier scene' in vj['clear_sky']),
          (True, True, True, True))
    big = vy < 140
    cloudy = mv_scene(os.path.join(tmp, 'G1A_MV_G_CLOUDY.tif'), cloud=False, snow=False, extra=big)
    with contextlib.redirect_stdout(io.StringIO()):
        vk = C.compute_phys(cloudy, 'vnir', os.path.join(tmp, 'phys_vn3'), C.phys_options({}, 'vnir'), 'MV')
    with rasterio.open(vk['mask']) as m:
        vc3 = m.read(1)
    check('phys: a scene 70 % under cloud: the cloud is still found (the ground is what is not cloud-coloured)',
          ((vc3[big] == 1).mean() > 0.97, (vc3[~big & ~vdes] == 0).mean() > 0.99), (True, True))

    class Mv:
        raster_path = mvi
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        mr, minfo = C.prepare({'cloud_mask_classes': [1], 'cloud_dilate_px': 0}, Mv(), ['band2'],
                              os.path.join(tmp, 'phys_mv_cache'), os.path.join(tmp, 'phys_mv_out'), 'MV',
                              lambda *a: 1 / 0)
        mrows = C.standalone(mvi, os.path.join(tmp, 'phys_mv_ct'), '', None, 'spec', [0.7], predictor=lambda *a: 1 / 0)
    with rasterio.open(mr['band2'][0]) as m:
        mb2 = m.read(1)
    check('phys: an MV job and the MV cloud test use the VNIR tests by default (the model is not called)',
          (minfo.get('method'), 'VNIR tests' in minfo.get('band_choice', ''), bool((mb2[vcl] == 0).all()),
           bool((mb2[vrest] != 0).all()), len(mrows), mrows[0]['method']),
          ('vnir', True, True, True, 1, 'vnir'))

    def vfake(arr, nodata, model_dir, device):
        cl = np.zeros(arr.shape[1:], np.uint8)
        cl[:50, :] = 1
        return cl
    with contextlib.redirect_stdout(io.StringIO()):
        cres = CS.run([mvi], os.path.join(tmp, 'phys_sweep_mv'), [], '', '0.7', '90', [0, 1], [10], 0, True, [1],
                      '', None, 2048, 0, predictor=vfake, method='compare', vis_bright='2, 3', vis_white='0.25')
    cdf = cres['rows']
    check('phys: the sweep compares the VNIR tests with OmniCloudMask on MV (method compare), blob size 0 kept',
          (sorted(cdf['method'].fillna('ocm').unique().tolist()), int((cdf['method'] == 'vnir').sum()),
           0.0 in cdf['min_blob_km2'].dropna().tolist()), (['ocm', 'vnir'], 4, True))
    with contextlib.redirect_stdout(io.StringIO()) as mbuf:
        ms = CS.band_sets(mvi, 'MV', spec=False, crisp=0,
                          manual=CS.parse_manual_sets('3 2 6; 650nm 555nm 860nm; 1 2 9'))
    check('phys: manual band sets for the sweep: numbers or wavelengths (nearest band), duplicates once, a band '
          'the image lacks skipped with a note',
          ([m[1] for m in ms], [m[0] for m in ms], 'skipped' in mbuf.getvalue()),
          ([[3, 2, 6]], ['m3-2-6'], True))
    try:
        CS.parse_manual_sets('3 2')
        bad = False
    except ValueError:
        bad = True
    check('phys: a manual set of other than three bands is refused', bad, True)
    import contextlib as _cl
    with _cl.redirect_stdout(io.StringIO()) as buf:
        sk = CS.image_methods([mvi, hs, img], 'swir')
        al = CS.image_methods([mvi, hs, img], 'all', tiraux=True)
    check('phys: sweep method all runs every method that fits each sensor; a forced method that does not fit is '
          'skipped with a note, not a crash',
          (sk, al, 'does not apply to MV' in buf.getvalue()),
          ([[], ['swir'], []], [['vnir', 'ocm'], ['swir'], ['ir', 'tiraux']], True))
    import automatch_job as J
    check('phys: cloud masking is on for any cloud_mask but none / off (old jobs: omnicloudmask)',
          [J.cloud_on({'cloud_mask': v}) for v in ('none', 'off', '', 'on', 'omnicloudmask')],
          [False, False, False, True, True])


def test_tiraux(tmp):
    """TIRAuxCloud (experimental, ML): its settings, what is missing, the OLS
    input scaling, the tiles mapped back onto the ML grid (a toy model that
    calls cold pixels cloud), a checkpoint of its real architecture loaded
    and run through the job path, and the sweep comparing it with the
    infrared tests."""
    import contextlib
    import io
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    try:
        import torch
        import segmentation_models_pytorch  # noqa: F401
    except Exception as e:
        print(f'SKIP  TIRAuxCloud (torch / segmentation-models-pytorch: {type(e).__name__})')
        return
    import automatch_cloud as C
    import automatch_cloudphys as P
    import automatch_cloudsweep as CS
    import automatch_tirauxcloud as T
    o = T.options({})
    check('tiraux: defaults (OLS SegFormer, 2 classes, 200 m) and what is missing is named',
          (o['arch'], o['mode'], o['classes'], o['px_m'], any('cloud_tiraux_checkpoint' in p for p in T.check(o)),
           T.options({'cloud_tiraux_mode': 'landsat'})['px_m'], C.method_for({'cloud_method': 'tirauxcloud'}, 'ML')),
          ('SegFormer', 'ols', 2, 200.0, True, 100.0, 'tiraux'))
    H = W = 120
    yy, xx = np.mgrid[0:H, 0:W]
    cold = (yy - 50) ** 2 + (xx - 70) ** 2 < 25 ** 2
    bt = np.where(cold, 225.0, 300.0)
    img = os.path.join(tmp, 'G1A_ML_G_TIRAUX.tif')
    with rasterio.open(img, 'w', driver='GTiff', width=W, height=H, count=6, dtype='float32', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, 1200, 1200), nodata=0) as d:
        for i, u in enumerate(P.ML_UM, 1):
            L = P.C1 / (u ** 5 * (np.exp(P.C2 / (u * bt)) - 1)) / 1e4          # W/cm2/sr/um, as G1A
            a = (L / 0.001).astype(np.float32)
            a[:2] = 0
            d.write(a, i)
    with contextlib.redirect_stdout(io.StringIO()):
        dat = C.load_phys(img, 'tiraux', 'ML', 0.001, (), 'W/cm2/sr/um')
    x = T.model_input(dat['bt'], dat['rad_si'], dat['valid'], o)
    check('tiraux: OLS input (BT - 190) / 118.1 from the mean of BT10.8 and BT12.0, in the stated unit',
          (round(float(np.nanmedian(x[~cold])), 2), round(float(np.nanmedian(x[cold])), 2), dat['unit']),
          (round((300 - 190) / 118.1, 2), round((225 - 190) / 118.1, 2), 'W/cm2/sr/um'))

    class Toy(torch.nn.Module):                        # cloud where the input is below 0.6 (cold)
        def forward(self, t):
            z = 20.0 * (t - 0.6)
            return torch.cat([z, -z], dim=1)
    prob = T.probabilities(x, dat['valid'], dat['px'], o, 'cpu', Toy())
    cls, info = T.mask(dat['bt'], dat['rad_si'], dat['valid'], dat['px'], o, prob=prob)
    edge = cold ^ (np.roll(cold, 1, 0) | np.roll(cold, -1, 0) | np.roll(cold, 1, 1) | np.roll(cold, -1, 1))
    check('tiraux: tiles (43 ML pixels = 256 at 200 m) predicted and mapped back onto the ML grid; no data kept',
          ((cls[cold & ~edge] == 1).mean() > 0.97, (cls[~cold & ~edge & (yy >= 2)] == 0).mean() > 0.99,
           bool((cls[:2] == 255).all()), prob.shape), (True, True, True, (2, H, W)))
    torch.manual_seed(0)
    ck = os.path.join(tmp, 'model_hash_test.pth')
    torch.save(T.build('Unet', 2).state_dict(), ck)
    job = {'cloud_method': 'tirauxcloud', 'cloud_tiraux_checkpoint': ck, 'cloud_tiraux_arch': 'Unet',
           'cloud_dilate_px': 0, 'cloud_device': 'cpu'}

    class Sc:
        raster_path = img
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        r, inf = C.prepare(job, Sc(), ['band4'], os.path.join(tmp, 'tx_cache'), os.path.join(tmp, 'tx_out'), 'ML')
    with rasterio.open(inf['mask']) as m:
        cm = m.read(1)
    check('tiraux: a checkpoint of its Unet loads and runs through the job path (mask, masked band, params)',
          (inf['method'], set(np.unique(cm)) <= {0, 1, 255}, bool((cm[:2] == 255).all()), os.path.exists(r['band4'][0]),
           'TIRAuxCloud Unet' in inf['band_choice']), ('tiraux', True, True, True, True))
    with contextlib.redirect_stdout(io.StringIO()):
        res = CS.run([img], os.path.join(tmp, 'tx_sweep'), [], '', ir_dt='8', ir_split=[1], blob_km2=[0],
                     write_top=0, method='compare', tiraux_opts=T.options(job), tiraux_thresholds='0.3, 0.7',
                     device='cpu')
    df = res['rows']
    check('tiraux: the sweep (compare) ranks the infrared tests and TIRAuxCloud side by side on ML',
          (sorted(df['method'].unique().tolist()), int((df['method'] == 'tiraux').sum()),
           sorted(df.loc[df['method'] == 'tiraux', 'tiraux_threshold'].tolist())),
          (['ir', 'tiraux'], 2, [0.3, 0.7]))


def test_reflect_models(tmp):
    """TOA reflectance (sun angle / time from the metadata beside an image,
    per-pixel zenith, Earth-Sun distance, solar irradiance) and the learned
    masks on it: ukis-csmask (MV; a stand-in package here) and SpecTf (its
    architecture with test weights; HS + HV of the same pass, refused on HS
    alone)."""
    import contextlib
    import datetime as dt
    import io
    import sys
    import types
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    import automatch_reflect as R
    check('reflect: solar irradiance at the Sentinel-2 band centres, Earth-Sun distance in January / July',
          (R.e0(560), R.e0(1610), round(R.earth_sun_au(dt.datetime(2026, 1, 4)), 3),
           round(R.earth_sun_au(dt.datetime(2026, 7, 4)), 3)), (1823.0, 246.0, 0.983, 1.017))
    z1 = float(R.sun_zenith(np.array(23.5), np.array(78.0), dt.datetime(2026, 6, 21, 6, 46)))
    z2 = float(R.sun_zenith(np.array(23.5), np.array(78.0), dt.datetime(2026, 6, 21, 12, 46)))
    check('reflect: the sun near the zenith at local noon on the tropic in June, ~81 deg six hours later',
          (z1 < 2.0, 79 < z2 < 83), (True, True))
    folder = os.path.join(tmp, 'refl')
    os.makedirs(folder)
    H = W = 300
    yy, xx = np.mgrid[0:H, 0:W]
    cloud = (yy - 100) ** 2 + (xx - 120) ** 2 < 40 ** 2
    nm = [485, 555, 650, 725, 815, 860]
    rho = {n: np.where(cloud, 0.6, {485: 0.06, 555: 0.09, 650: 0.07, 725: 0.2, 815: 0.3, 860: 0.32}[n]) for n in nm}
    t = dt.datetime(2026, 3, 1, 5, 30)
    d = R.earth_sun_au(t)
    cz = np.cos(np.radians(30.0))
    mv = os.path.join(folder, 'G1A_MV_G_REFL.tif')
    with rasterio.open(mv, 'w', driver='GTiff', width=W, height=H, count=6, dtype='float32', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, 45, 45), nodata=0) as dd:
        for i, n in enumerate(nm, 1):
            L = rho[n] * R.e0(n) * cz / (np.pi * d ** 2)                 # W/m2/sr/um
            dd.write((L / 1e4 / 0.001).astype(np.float32), i)             # W/cm2/sr/um, x 0.001
    with open(os.path.join(folder, 'G1A_MV_G_REFL.xml'), 'w') as f:
        f.write('<meta><ProcessingTime>2026-03-02T10:00:00Z</ProcessingTime><SunElevation>60.0</SunElevation>'
                '<SceneCenterTime>2026-03-01T05:30:00Z</SceneCenterTime></meta>')
    si = R.sun_info(mv)
    check('reflect: sun elevation and acquisition time read from the metadata beside the image (not the '
          'processing time)', (si['zenith_deg'], si['time'], 'SceneCenterTime' in si['time_from']),
          (30.0, t, True))
    txt = os.path.join(folder, 'other.tif')
    with rasterio.open(txt, 'w', driver='GTiff', width=4, height=4, count=1, dtype='uint8', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, 45, 45)) as dd:
        dd.update_tags(SUN_ZENITH_ANGLE='41.5')
    with open(os.path.join(folder, 'other_META.txt'), 'w') as f:
        f.write('DateOfPass = 01-MAR-2026\nSceneCenterTime = 05:30:00\n')
    s2 = R.sun_info(txt)
    check('reflect: zenith from the raster tags; date and time from separate metadata lines',
          (s2['zenith_deg'], s2['time'], R.sun_info(txt, {'cloud_sun_zenith_deg': 20})['zenith_deg']),
          (41.5, t, 20.0))
    refl, valid, rinfo = R.read_reflectance(mv, [(1, 485.0), (6, 860.0)], 0.001, 'W/cm2/sr/um',
                                            {'cloud_sun_zenith_deg': 30})
    check('reflect: TOA reflectance back from W/cm2/sr/um x 0.001 (sun 30 deg, Earth-Sun distance on the day)',
          (round(float(np.median(refl[0][cloud])), 3), round(float(np.median(refl[1][~cloud])), 3), rinfo['d_au']),
          (0.6, 0.32, round(d, 4)))
    # ukis-csmask, through a stand-in for its package: cloud where blue reflectance > 0.4
    seen = {}

    class FakeCS:
        def __init__(self, img, band_order, product_level='l1c', nodata_value=None, invalid_buffer=4, providers=None,
                     **kw):
            seen.update(order=band_order, level=product_level, vmax=float(img.max()), shape=img.shape)
            self.csm = np.where(img[..., 0] > 0.4, 1, 0).astype(np.uint8)[..., None]
    pkg, mod = types.ModuleType('ukis_csmask'), types.ModuleType('ukis_csmask.mask')
    mod.CSmask = FakeCS
    pkg.mask = mod
    saved = {k: sys.modules.get(k) for k in ('ukis_csmask', 'ukis_csmask.mask')}
    sys.modules.update({'ukis_csmask': pkg, 'ukis_csmask.mask': mod})
    try:
        class Sc:
            raster_path = mv
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            r, info = C.prepare({'cloud_method': 'csmask', 'cloud_dilate_px': 0}, Sc(), ['band3'],
                                os.path.join(tmp, 'cs_cache'), os.path.join(tmp, 'cs_out'), 'MV')
        with rasterio.open(info['mask']) as m:
            cm = m.read(1)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    check('csmask: ukis-csmask gets blue, green, red, NIR TOA reflectance (0-1) and its cloud is the mask',
          (seen.get('order'), seen.get('vmax', 9) < 1.0, (cm[cloud] == 1).mean() > 0.99, (cm[~cloud] == 0).mean() > 0.99,
           'B6 (860 nm)' in info['bands_used'], 'SceneCenterTime' in buf.getvalue()),
          (['blue', 'green', 'red', 'nir'], True, True, True, True, True))
    # SpecTf: HS + the HV image of the same pass; its architecture with test weights
    try:
        import torch
    except Exception:
        print('SKIP  SpecTf (torch missing)')
        return
    import automatch_cloudmodels as M

    def cube(path, n, lo, hi, px, h, w):
        wl = np.linspace(lo, hi, n)
        with rasterio.open(path, 'w', driver='GTiff', width=w, height=h, count=n, dtype='float32', crs='EPSG:32644',
                           transform=from_origin(500000, 2500000, px, px), nodata=0) as dd:
            for i, x in enumerate(wl, 1):
                base = 0.25 if x < 1300 else 0.15
                rr = np.where(((np.mgrid[0:h, 0:w][0] * px) < 3000), 0.7, base)     # cloud: the top 3 km
                L = rr * R.e0(x) * cz / (np.pi * d ** 2)
                dd.write((L / 1e4 / 0.001).astype(np.float32), i)
            dd.update_tags(SUN_ZENITH='30')
        return path
    hs = cube(os.path.join(tmp, 'G1A_HS_G_SPEC.tif'), 60, 900, 2500, 180.0, 50, 50)
    hv = cube(os.path.join(tmp, 'G1A_HV_G_SPEC.tif'), 40, 375, 1000, 315.0, 30, 30)
    torch.manual_seed(0)
    wpath = os.path.join(tmp, 'spectf_test.pt')
    torch.save(M.spectf_model([500.0, 1000.0]).state_dict(), wpath)
    sd = torch.load(wpath, weights_only=True)
    check('spectf: its weights do not depend on the band set (one model, any wavelengths)',
          sorted(M.spectf_model([400.0, 800.0, 1600.0], sd).state_dict()) == sorted(sd), True)

    class Hs:
        raster_path = hs
    job = {'cloud_method': 'spectf', 'cloud_spectf_weights': wpath, 'cloud_dilate_px': 0, 'cloud_device': 'cpu'}
    try:
        C.prepare(job, Hs(), [], os.path.join(tmp, 'sp0'), '', 'HS')
        refused = ''
    except ValueError as e:
        refused = str(e)
    with contextlib.redirect_stdout(io.StringIO()):
        r2, i2 = C.prepare(dict(job, cloud_mask_from=hv), Hs(), ['band30'], os.path.join(tmp, 'sp_cache'),
                           os.path.join(tmp, 'sp_out'), 'HS')
    with rasterio.open(i2['mask']) as m:
        sm = m.read(1)
    check('spectf: refused on HS alone (it needs the visible too); with the HV image of the same pass the fused '
          'spectrum runs through the job path',
          ('HV image of the same pass' in refused, i2['method'], set(np.unique(sm)) <= {0, 1, 255},
           'G1A_HV_G_SPEC' in i2['bands_used'], int((sm != 255).sum()) > 0), (True, 'spectf', True, True, True))
    bright = M.spectf_probability(np.array([[[0.7]], [[0.7]]], np.float32), [500.0, 1600.0], np.ones((1, 1), bool),
                                  {'batch': 16}, 'cpu', model=lambda x: torch.cat([-x.mean(1) * 10, x.mean(1) * 10], 1))
    check('spectf: the probability of the cloud class per pixel', round(float(bright[0, 0]), 3), 1.0)


def test_destripe(tmp):
    """Banding (full-width bright lines, from the detector / line
    calibration) is not cloud: removed before the SWIR and VNIR tests, while
    a real cloud stays."""
    import contextlib
    import io
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    import automatch_cloudphys as P
    H, W, n = 200, 160, 60
    yy, xx = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(4)
    bands = np.zeros((H, W), bool)
    bands[[40, 41, 120, 150, 151, 152], :] = True
    cloud = (yy - 80) ** 2 + (xx - 90) ** 2 < 25 ** 2
    hs = os.path.join(tmp, 'G1A_HS_G_BAND.tif')
    with rasterio.open(hs, 'w', driver='GTiff', width=W, height=H, count=n, dtype='float32', crs='EPSG:32644',
                       transform=from_origin(500000, 2500000, 180, 180), nodata=0) as d:
        for i, w in enumerate(np.linspace(900, 2500, n), 1):
            a = (40.0 if w < 1300 else 20.0) * (1 + 0.05 * rng.normal(size=(H, W)))
            a = np.where(cloud, 150.0 if abs(w - 1380) > 30 else 60.0, a)
            a = np.where(bands, a * 3.0, a)
            d.write(a.astype(np.float32), i)
    out = {}
    for mode in ('off', 'rows'):
        with contextlib.redirect_stdout(io.StringIO()):
            C.set_destripe({'cloud_destripe': mode})
            out[mode] = C.compute_phys(hs, 'swir', os.path.join(tmp, f'band_{mode}'), C.phys_options({}, 'swir'), 'HS')
        with rasterio.open(out[mode]['mask']) as m:
            out[mode] = m.read(1)
    C.set_destripe({})
    lines = bands & ~cloud
    check('destripe: full-width bright lines are cloud without it, clear with it (rows, the default); the real '
          'cloud stays', ((out['off'][lines] > 0).mean() > 0.5, (out['rows'][lines] > 0).mean() < 0.02,
                          (out['rows'][cloud & ~bands] == 1).mean() > 0.95, P.DESTRIPE['mode']),
          (True, True, True, 'rows'))


def test_ref_hull_cache(tmp):
    """A reference's valid-data hull is scanned once and then read from the
    hull cache: a second fetcher (another channel, window size, GPU worker or
    job) does not open the file again; a changed file is scanned again."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_engine as E
    os.environ['AUTOMATCH_REF_CACHE'] = os.path.join(tmp, 'hulls.json')
    E._HULLS = None
    try:
        ref = os.path.join(tmp, 'ref_hull.tif')
        with rasterio.open(ref, 'w', driver='GTiff', width=200, height=200, count=1, dtype='uint8',
                           crs='EPSG:32644', transform=from_origin(500000, 2500000, 30, 30), nodata=0) as d:
            a = np.zeros((200, 200), np.uint8)
            a[20:180, 30:170] = 100
            d.write(a, 1)
        calls = []
        real = E.ReferenceFetcher._scan_valid_footprint
        E.ReferenceFetcher._scan_valid_footprint = lambda self, p: (calls.append(p), real(self, p))[1]
        try:
            h1 = E.ReferenceFetcher(tmp)._valid_footprint(ref)
            E._HULLS = None                                   # as a new process: from the file
            h2 = E.ReferenceFetcher(tmp)._valid_footprint(ref)
            os.utime(ref, (os.path.getmtime(ref) + 10, os.path.getmtime(ref) + 10))
            E.ReferenceFetcher(tmp)._valid_footprint(ref)
        finally:
            E.ReferenceFetcher._scan_valid_footprint = real
        check('refs: the hull is scanned once, read back from the cache by a new process, scanned again when '
              'the file changes', (len(calls), h1 is not None and h2 is not None and abs(h1.area - h2.area) < 1e-12,
                                   os.path.exists(os.path.join(tmp, 'hulls.json'))), (2, True, True))
    finally:
        os.environ.pop('AUTOMATCH_REF_CACHE', None)
        E._HULLS = None


def test_refsubset(tmp):
    """A local copy of the references inside a region: only those meeting it
    are copied, each with a .met footprint, and the copy is read back by the
    reference scanner (sidecar mode) with the same footprints; the newest N
    dates per Landsat tile; a second run copies nothing."""
    import contextlib
    import io
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_refs as refs
    import automatch_refsubset as RS
    src = os.path.join(tmp, 'refs_global')
    os.makedirs(src)
    for name in ('N16E73.tif', 'N20E80.tif', 'N50E10.tif', 'S30E150.tif'):
        lat = int(name[1:3]) * (1 if name[0] == 'N' else -1)
        lon = int(re.search(r'E(\d+)', name).group(1))
        with rasterio.open(os.path.join(src, name), 'w', driver='GTiff', width=10, height=10, count=1, dtype='uint8',
                           crs='EPSG:4326', transform=from_origin(lon, lat + 1, 0.1, 0.1)) as d:
            d.write(np.full((10, 10), 9, np.uint8), 1)
    dst = os.path.join(tmp, 'refs_local')
    with contextlib.redirect_stdout(io.StringIO()):
        r1 = RS.subset(src, dst, RS.G1A_REGION)
        r2 = RS.subset(src, dst, RS.G1A_REGION)
        local = refs.scan_reference_folder(dst)
    names = sorted(os.path.basename(p) for p in local['footprints'])
    ring = local['footprints'][os.path.join(dst, 'N16E73.tif')]['ring']
    lons, lats = sorted({round(p[0], 3) for p in ring}), sorted({round(p[1], 3) for p in ring})
    check('refsubset: the G1A region keeps India\'s tiles only, copies each with a .met footprint the scanner reads; '
          'a second run copies nothing',
          (r1['n'], r1['copied'], r2['copied'], local['mode'], names, lons, lats),
          (2, 2, 0, 'sidecar', ['N16E73.tif', 'N20E80.tif'], [73.0, 74.0], [16.0, 17.0]))
    fp = {f'/x/LC8150040{d}LGN00_B8.tif': {'ring': [(73, 16), (74, 16), (74, 17), (73, 17)]}
          for d in ('2015103', '2016282', '2016314')}
    check('refsubset: per tile, the newest dates of a Landsat path/row',
          [os.path.basename(p) for p in RS.pick(fp, RS.G1A_REGION, 1)], ['LC81500402016314LGN00_B8.tif'])


def rival_read_retry_check(tmp):
    """A match file whose read fails part-way (a network share) is read again;
    one that keeps failing is left out with a note, not the whole cross-check."""
    import contextlib
    import io
    import pandas as pd
    import automatch_rival as R
    d = os.path.join(tmp, 'retry_matches')
    os.makedirs(d, exist_ok=True)
    for n in ('a.csv', 'b.csv'):
        pd.DataFrame({'x1-map': [1.0], 'y1-map': [2.0], 'x2-map': [0.5], 'y2-map': [1.5],
                      'inliers': [True]}).to_csv(os.path.join(d, n), index=False)
    real, calls = pd.read_csv, {'a.csv': 0, 'b.csv': 0}

    def flaky(path, *a, **k):
        n = os.path.basename(str(path))
        if n in calls:
            calls[n] += 1
            if n == 'a.csv' and calls[n] == 1 or n == 'b.csv':
                raise pd.errors.ParserError('Error tokenizing data. C error: Calling read(nbytes) on source failed.')
        return real(path, *a, **k)
    R.pd.read_csv = flaky
    try:
        import time as _t
        sl = _t.sleep
        _t.sleep = lambda s: None
        try:
            with contextlib.redirect_stdout(io.StringIO()) as so:
                pts = R.collect_points(d, ['a.csv', 'b.csv'])
        finally:
            _t.sleep = sl
    finally:
        R.pd.read_csv = real
    check('rival: a match file whose read fails once is read again; one failing every time is left out, with a note',
          (len(pts), calls['a.csv'], calls['b.csv'], 'b.csv: not readable' in so.getvalue()), (1, 2, 3, True))


def cloudfilter_share_check(tmp):
    """A server job filtered from a workstation through the share: the cloud
    model's weights folder the job names (/maintenance/.../imw_cache) is
    looked for on the mount its folder is opened from (V:\\...), not at the
    server path."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    import automatch_cloud as C
    import automatch_cloudfilter as CF
    share = os.path.join(tmp, 'Vshare')
    jd = os.path.join(share, 'ICIGDev', 'GPUPOC', 'output', 'output1707')
    wd = os.path.join(share, 'ICIGDev', 'GPUPOC', 'input', 'dqe', 'imw_runtime', 'imw_cache')
    idir = os.path.join(share, 'ICIGDev', 'GPUPOC', 'input', 'dqe', 'g1a', '1707', 'input')
    for d in (jd, os.path.join(wd, 'omnicloudmask'), idir):
        os.makedirs(d, exist_ok=True)
    name = 'G1A_MV_G_17DEC2026_261217045239_26121706_SPLC00GTD_5_1.tif'
    with rasterio.open(os.path.join(idir, name), 'w', driver='GTiff', width=8, height=8, count=6, dtype='uint16',
                       crs='EPSG:32644', transform=from_origin(500000, 2600000, 45, 45)) as dst:
        dst.write(np.ones((6, 8, 8), np.uint16))
    job = {'input_path': f'/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/1707/input/{name}',
           'output_dir': '/maintenance/ICIGDev/GPUPOC/output/output1707',
           'weights_cache_dir': '/maintenance/ICIGDev/GPUPOC/input/dqe/imw_runtime/imw_cache', 'cloud_mask': 'none'}
    seen = {}
    real = (C.needs_model, C.check, C.prepare)
    C.needs_model = lambda cfg, sensor, path: True
    C.check = lambda cfg: (seen.setdefault('weights', cfg.get('weights_cache_dir')), [])[1]
    C.prepare = lambda cfg, scene, ch, cache, out, sensor, predictor=None: ({}, {'mask': 'm.tif', 'cloud_pct': 1.0})
    try:
        info = CF.cloud_mask_for(jd, job, None, os.path.join(jd, 'CLOUDMASKED'))
    finally:
        C.needs_model, C.check, C.prepare = real
    check('cloud filter from a workstation: a server job\'s weights folder is found through the mount its folder is '
          'opened from (V:\\...\\imw_cache for /maintenance/.../imw_cache)',
          (os.path.normpath(seen.get('weights') or ''), info.get('sensor')), (os.path.normpath(wd), 'MV'))


def loftr_variant_aliases_check(tmp):
    """LoFTR's indoor weights by the names its results carry (loftr-windoor,
    loftr-windoornew: the rankings, the speed table the Pack dialog's speed
    groups come from, the presets) are selectable: run as LoFTR with those
    weights, tagged the same; a job naming them passes preflight (job 1748
    stopped there: 'detector loftr-windoor: not available'). Every non-imcui
    name in the presets and the speed table resolves to a detector."""
    import automatch_engine as E
    import automatch_job as J
    import automatch_presets as P
    built = []
    for n in ('loftr-windoor', 'loftr-windoornew'):
        m = next(E.iter_variants(n, E.PipelineConfig()))
        built.append((E.resolve_detector_name(n)[0], m.get_filename_prefix(), m.pretrained))
    job = J.normalize({'detectors': ['loftr-windoor', 'loftr-windoornew', 'sift'], 'input_path': os.path.join(tmp, 'x.tif'),
                       'reference_dir': tmp, 'output_dir': os.path.join(tmp, 'o'), 'device': 'cpu'})
    errs = J.preflight(job, check_weights=False).get('errors') or []
    names = set(P.detector_seconds()[0])
    for v in P.SENSORS.values():
        names |= set(v.get('detectors') or [])
    odd = sorted(d for d in names if not d.startswith('imw-') and E.resolve_detector_name(d)[0] not in E.KORNIA_DETECTORS)
    check('LoFTR indoor weights selectable by their result names (loftr-windoor / -windoornew): run as LoFTR with '
          'those weights, the same tags; preflight takes them; every preset and speed-table name resolves',
          (built, [e for e in errs if 'detector' in e], odd),
          ([('loftr', 'loftr-windoor', 'indoor'), ('loftr', 'loftr-windoornew', 'indoor_new')], [], []))


def report_rival_style_check(tmp):
    """The report's look-vector plots as RIVAL draws them: its title (Satellite:
    Sensor Direction: .. DOP: .. Session: .. Strip: ..) from the metadata beside
    the image, else from the product's name; the RMSE line in metres to one
    decimal when every error is under a kilometre; latitude on whole degrees;
    the sample standard deviation; the manual points magenta; a long title kept
    inside a narrow figure."""
    import numpy as np
    import pandas as pd
    from PIL import Image
    import automatch_report as RP
    d = os.path.join(tmp, 'rival_style', 'G1A_MV_G_17DEC2026_261217045239_26121706_SPLC00GTD_5_1')
    os.makedirs(d, exist_ok=True)
    tif = os.path.join(d, 'BAND4.tif')
    open(tif, 'wb').close()
    with open(os.path.join(d, 'BAND_META.txt'), 'w', encoding='utf-8') as f:
        f.write('SatID = G1A\nSensor = MV\nImgDirection = Ascending\nDateOfPass = 17-DEC-2026\n'
                'SessionNumber = 261217045239\nStripNumber = 000005\n')
    x = os.path.join(tmp, 'rival_style', 'special')
    os.makedirs(x, exist_ok=True)
    xtif = os.path.join(x, 'SPECIAL.tif')
    open(xtif, 'wb').close()
    with open(os.path.join(x, 'SPECIAL_META.xml'), 'w', encoding='utf-8') as f:
        f.write('<META><SATID>G1A</SATID><SENSORNAME>HS</SENSORNAME><DATEOFPASS>2026-11-11</DATEOFPASS>'
                '<SESSION_NUMBER>026111104</SESSION_NUMBER><STRIPID>-9999</STRIPID></META>')
    check('report plots: the title as RIVAL writes it, from BAND_META.txt; from a special product\'s XML (a -9999 '
          'left out); from the product\'s name; from a G1A_<sensor>_ folder name',
          (RP.scene_title(RP.title_values(tif)), RP.scene_title(RP.title_values(xtif)),
           RP.scene_title(RP.title_values('/x/G1AHS026111104EX000006_S062321_E063509_11112026DIP_DQ_ort.tif')),
           RP.scene_title(RP.title_values('/nowhere/G1A_MV_G_17DEC2026_261217045239/BAND4.tif'))),
          ('G1A: MV Direction: Ascending DOP: 17-Dec-2026 Session: 261217045239 Strip: 5',
           'G1A: HS DOP: 11-Nov-2026 Session: 026111104', 'G1A: HS DOP: 11-Nov-2026 Session: 026111104 Strip: 6',
           'G1A: MV'))
    small = [{'DX_Err': v, 'DY_Err': w} for v, w in ((10.0, -20.0), (14.0, -22.0), (12.0, -27.0))]
    st = RP.stats(small)
    check('report plots: metres to one decimal when every error is under a kilometre (km to three once one is '
          'over); the sample standard deviation, as RIVAL',
          (RP.error_unit([30.0, 999.0]), RP.error_unit([30.0, 1001.0]),
           RP.vectors_title('T', st, 'm'), round(st['std_dx_m'], 3), RP.degree_ticks(24.3, 26.6),
           RP.degree_ticks(25.1, 25.9)),
          ('m', 'km', 'T\nRMSE 23.2 m N / 12.1 m E', 2.0, [25.0, 26.0], [25.2, 25.4, 25.6, 25.8]))
    rng = np.random.default_rng(2)

    def plot(png, wide, truth, title):
        n = 200
        E = rng.uniform(300000, 700000 if wide else 340000, n)
        N = rng.uniform(2800000, 2860000 if wide else 3000000, n)
        p = [{'In_X': a, 'In_Y': b, 'DX_Err': -9000 + (a - 5e5) * 0.01, 'DY_Err': -12000.0} for a, b in zip(E, N)]
        tr = pd.DataFrame({'E': E[:12], 'N': N[:12], 'dE': [q['DX_Err'] + 50 for q in p[:12]],
                           'dN': [-11950.0] * 12}) if truth else None
        ctx = {'title': title, 'crs': 'EPSG:32644', 'truth': tr, 'extent': None, 'background': None,
               'manual': RP.stats([{'DX_Err': a, 'DY_Err': b} for a, b in zip(tr['dE'], tr['dN'])]) if truth else None}
        RP.plot_vectors(p, png, 'x', RP.stats(p), ctx)
        a = np.asarray(Image.open(png).convert('RGB')).astype(int)
        magenta = int(((a[..., 0] > 225) & (a[..., 1] < 40) & (a[..., 2] > 225)).sum())
        return a, magenta
    long_title = 'G1A: MV Direction: Ascending DOP: 17-Dec-2026 Session: 261217045239 Strip: 5'
    _, with_truth = plot(os.path.join(tmp, 'rival_style', 'w_vectors.png'), True, True, long_title)
    _, without = plot(os.path.join(tmp, 'rival_style', 'n_vectors.png'), True, False, long_title)
    a, _ = plot(os.path.join(tmp, 'rival_style', 't_vectors.png'), False, True, long_title)
    top = a[: a.shape[0] // 20]                     # the title's band: dark text, none on the page's edges
    dark = (top.sum(axis=2) < 200)
    check('report plots: the manual points magenta (and nothing else is); a long title over a narrow scene kept '
          'inside the figure',
          (with_truth > 200, without, bool(dark.any()), bool(dark[:, :3].any() or dark[:, -3:].any())),
          (True, 0, True, False))


def rival_stats_check(tmp):
    """Errors and statistics as RIVAL computes them now (the mission team's
    conventions): Ref - In; a lat/lon input measured on the ground (true east /
    north, RIVAL's ground_offset), a projected one on its own grid; CE90 the
    90th percentile of the radial errors, the formula kept as ce90_nssda; a
    file written the other way round (In - Ref, as the mission team's own and
    older ones) read as Ref - In."""
    import contextlib
    import io
    import json
    import math
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    import automatch_refs as refs
    import automatch_report as RP
    import automatch_rival as R
    import automatch_truth as T
    rng = np.random.default_rng(31)
    jd = os.path.join(tmp, 'rival_stats_job')
    os.makedirs(jd, exist_ok=True)
    with open(os.path.join(jd, 'job_used.json'), 'w', encoding='utf-8') as f:
        json.dump({'input_path': '/nowhere/G1A_MV_scene.tif'}, f)
    pd.DataFrame([{'working_crs': 'EPSG:32644', 'error_frame': 'ground'}]).to_csv(
        os.path.join(jd, 'RUN_MANIFEST.csv'), index=False)
    n = 40                                            # 400 km west of zone 44's meridian: grid and ground differ
    E, N = rng.uniform(90000, 130000, n), rng.uniform(2750000, 2800000, n)
    dE, dN = -9000.0 + rng.normal(0, 40, n), -12500.0 + rng.normal(0, 40, n)     # In - Ref on the grid
    pts = pd.DataFrame({'x1-map': E, 'y1-map': N, 'x2-map': E - dE, 'y2-map': N - dN})
    path = os.path.join(jd, 'RIVAL_FINAL_band4.csv')
    R.write_rival_csv(pts, 'EPSG:32644', path)
    d = pd.read_csv(path)
    to_ll = Transformer.from_crs('EPSG:32644', 'EPSG:4326', always_xy=True)
    il, ia = to_ll.transform(E, N)
    rl, ra = to_ll.transform(E - dE, N - dN)
    want = [tuple(-v for v in refs.ground_offset((a, b), (c, e))) for a, b, c, e in zip(il, ia, rl, ra)]
    gx = np.array([w[0] for w in want])
    gy = np.array([w[1] for w in want])
    check('RIVAL errors: a lat/lon input (error_frame ground) has DX_Err / DY_Err on the ground, Ref - In -- RIVAL\'s '
          'ground_offset to the millimetre -- not the UTM grid difference (hundreds of metres away here)',
          (T.error_frame_of(path), float(np.abs(d['DX_Err'] - gx).max()) < 0.001,
           float(np.abs(d['DY_Err'] - gy).max()) < 0.001, float(np.abs(d['DX_Err'] + dE).max()) > 100),
          ('ground', True, True, True))
    with contextlib.redirect_stdout(io.StringIO()):
        rows = RP.report(jd, quiet=True)
    r0 = rows[0]
    rad = np.sort(np.hypot(gx, gy))
    sig = math.sqrt((np.mean(gx ** 2) + np.mean(gy ** 2)) / 2.0)
    check('RIVAL statistics: mean and RMSE of those errors, CE90 the 90th percentile of the radial errors (sorted, '
          'index floor(0.9 (n - 1))), the formula as ce90_nssda; RIVAL\'s stats file beside the plot',
          (abs(r0['mean_dx_m'] - float(gx.mean())) < 0.01, abs(r0['rmse_y_m'] - math.sqrt(float(np.mean(gy ** 2)))) < 0.01,
           abs(r0['ce90_m'] - float(rad[int(math.floor(0.9 * (n - 1)))])) < 0.01,
           abs(r0['ce90_nssda_m'] - 2.146 * sig) < 0.01,
           os.path.exists(os.path.join(jd, 'REPORT', 'RIVAL_FINAL_band4_stats.csv'))),
          (True, True, True, True, True))
    mission = os.path.join(jd, 'theirs.csv')           # In - Ref written, as the mission team's own CSV
    d.assign(DX_Err=-d['DX_Err'], DY_Err=-d['DY_Err']).to_csv(mission, index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        RP.report(mission, quiet=True)
    st = pd.read_csv(os.path.join(jd, 'REPORT', 'REPORT_STATS_theirs.csv')).iloc[0]
    with open(os.path.join(jd, 'REPORT', 'theirs_stats.csv'), encoding='utf-8-sig') as f:
        keys = [line.split(',')[0] for line in f.read().splitlines()]
    check('RIVAL statistics: a file written In - Ref (the mission team\'s, older ones) read as Ref - In, its columns '
          'as written; its stats file in RIVAL\'s rows',
          (abs(st['mean_dx_m'] - float(gx.mean())) < 0.01, st['error_frame'],
           keys[:3], [k for k in keys if k in ('ce90', 'ce90_nssda', 'axis_ratio', 'error_frame', 'source')]),
          (True, 'as written', ['Statistic', 'n_points', 'mean_dx'],
           ['ce90', 'ce90_nssda', 'axis_ratio', 'error_frame', 'source']))
    pd.DataFrame([{'working_crs': 'EPSG:32644', 'error_frame': 'grid'}]).to_csv(
        os.path.join(jd, 'RUN_MANIFEST.csv'), index=False)
    T._FRAME_CACHE.clear()
    R.write_rival_csv(pts, 'EPSG:32644', path)
    g = pd.read_csv(path)
    check('RIVAL errors: a projected input (error_frame grid) on its own grid, Ref - In',
          float(np.abs(g['DX_Err'] + dE).max()) < 0.01, True)
    T._FRAME_CACHE.clear()


def truthcheck_files_check(tmp):
    """Point files from any tool (RIVAL CSV) against one truth file, scored
    alike: a file that follows the scene's changing error beats one with a
    single offset; the error at each truth point, the bias, the plot; a file
    without lon/lat needs the CRS of its X/Y."""
    import contextlib
    import io
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    import automatch_truthcheck as TC
    rng = np.random.default_rng(11)
    crs = 'EPSG:32644'
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)

    def field(E, N):
        return -9000 + (E - 500000) * 0.01, -12300 + (N - 2600000) * 0.006

    def rival(E, N, dE, dN, path, lonlat=True):
        rE, rN = E - dE, N - dN
        d = {'In_X': E, 'In_Y': N, 'Ref_X': rE, 'Ref_Y': rN, 'DX_Err': dE, 'DY_Err': dN, 'Row': np.arange(1, len(E) + 1)}
        if lonlat:
            il, ia = to_ll.transform(E, N)
            rl, ra = to_ll.transform(rE, rN)
            d.update({'In_Lon': il, 'In_Lat': ia, 'Ref_Lon': rl, 'Ref_Lat': ra})
        pd.DataFrame(d).to_csv(path, index=False)
        return path

    d = os.path.join(tmp, 'tcfiles')
    os.makedirs(d, exist_ok=True)
    tE, tN = rng.uniform(380000, 640000, 13), rng.uniform(1700000, 3500000, 13)
    a, b = field(tE, tN)
    truth = rival(tE, tN, a + rng.normal(0, 40, 13), b + rng.normal(0, 40, 13), os.path.join(d, 'pts_1707.csv'))
    E, N = rng.uniform(380000, 640000, 52), rng.uniform(1700000, 3500000, 52)
    a, b = field(E, N)
    ours = rival(E, N, a + rng.normal(0, 60, 52), b + rng.normal(0, 60, 52), os.path.join(d, 'RIVAL_FINAL_band4_96px.csv'))
    E, N = rng.uniform(380000, 640000, 40), rng.uniform(1700000, 3500000, 40)
    theirs = rival(E, N, np.full(40, -9600.0) + rng.normal(0, 150, 40), np.full(40, -12000.0) + rng.normal(0, 150, 40),
                   os.path.join(d, 'theirs_1707.csv'))
    xy_only = rival(E, N, np.full(40, -9600.0), np.full(40, -12000.0), os.path.join(d, 'xy_only.csv'), lonlat=False)
    out = os.path.join(d, 'out')
    with contextlib.redirect_stdout(io.StringIO()) as so:
        code = TC.main([theirs, ours, xy_only, '--truth', truth, '--out', out])
    df = pd.read_csv(os.path.join(out, 'TRUTH_CHECK_FILES.csv')).set_index('file')
    pts = pd.read_csv(os.path.join(out, 'TRUTH_CHECK_POINTS.csv'))
    check('truthcheck files: a file that follows the changing error scores far better at the truth points than one '
          'offset for the scene; small bias; the error at each truth point; TRUTH_CHECK_FILES.png',
          (code, df.loc['RIVAL_FINAL_band4_96px.csv', 'truth_rmse_m'] < 200,
           df.loc['theirs_1707.csv', 'truth_rmse_m'] > 1000, df.loc['RIVAL_FINAL_band4_96px.csv', 'bias_m'] < 100,
           int(df.loc['RIVAL_FINAL_band4_96px.csv', 'truth_reached']) >= 10, sorted(pts['file'].unique()),
           os.path.exists(os.path.join(out, 'TRUTH_CHECK_FILES.png'))),
          (0, True, True, True, True, ['RIVAL_FINAL_band4_96px.csv', 'theirs_1707.csv'], True))
    check('truthcheck files: every point of a file judged against the truth\'s own error field too (where the manual '
          'points span): the file that follows the error lies close to it, the one-offset file far',
          (df.loc['RIVAL_FINAL_band4_96px.csv', 'field_median_m'] < 200,
           df.loc['theirs_1707.csv', 'field_median_m'] > 1000, df.loc['RIVAL_FINAL_band4_96px.csv', 'field_points'] > 0),
          (True, True, True))
    check('truthcheck files: a file with only In_X/In_Y/Ref_X/Ref_Y is not scored without --crs (and says so)',
          ('xy_only.csv' in df.index, 'give --crs' in so.getvalue()), (False, True))
    with contextlib.redirect_stdout(io.StringIO()):
        dx = TC.check_files([xy_only], truth, 5000.0, out, crs)
    check('truthcheck files: ... and scored with it (the CRS of its X/Y)',
          (len(dx), float(dx['truth_rmse_m'].iloc[0]) > 1000), (1, True))


def test_pair_cache_fast(tmp):
    """The pair cache, fast way: only the reference window read, a block
    average before the warp when the reference is much finer than the input
    (k x k), the identity resample of the input skipped, pairs built several at
    a time. Against the original way: the input crop identical; at k = 1 the
    reference crop identical; at k > 1 the same grid and nearly the same values;
    a reference in another CRS too; a pair whose fast path fails is rebuilt the
    original way; fewer pairs at a time when memory is short."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from shapely.geometry import box
    import automatch_engine as E
    rng = np.random.default_rng(5)
    crs = 'EPSG:32643'
    E0, N0 = 500000.0, 2700000.0

    def texture(h, w):
        from scipy.ndimage import zoom
        t = np.zeros((h, w), np.float32)
        for sc in (8, 32, 128):
            sm = rng.standard_normal((h // sc + 2, w // sc + 2)).astype(np.float32)
            t += zoom(sm, sc, order=1)[:h, :w] * sc ** 0.5
        return (t - t.min()) / (t.max() - t.min())

    def write(path, a, tfm, c, nodata=None):
        with rasterio.open(path, 'w', driver='GTiff', width=a.shape[1], height=a.shape[0], count=1,
                           dtype=a.dtype, crs=c, transform=tfm, nodata=nodata) as d:
            d.write(a, 1)
        return path

    H = W = 3000                                           # 45 km at 15 m
    t = texture(H, W)
    yy, xx = np.mgrid[0:H, 0:W]
    valid = (np.abs((xx - W / 2) * 0.97 + (yy - H / 2) * 0.24) < W * 0.42) & \
        (np.abs(-(xx - W / 2) * 0.24 + (yy - H / 2) * 0.97) < H * 0.42)
    a = np.where(valid, t * 20000 + 5000, 0).astype(np.uint16)
    a[1400:1460, 1400:1460] = 3                            # a block of RIVAL's other fill value
    ref = write(os.path.join(tmp, 'pc_ref_B8.tif'), a, from_origin(E0, N0, 15.0, 15.0), crs)
    # the same ground in lon/lat (another CRS than the input's)
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    tf, w2, h2 = calculate_default_transform(crs, 'EPSG:4326', W, H, E0, N0 - H * 15, E0 + W * 15, N0)
    a2 = np.zeros((h2, w2), np.uint16)
    reproject(a, a2, src_transform=from_origin(E0, N0, 15.0, 15.0), src_crs=crs, dst_transform=tf,
              dst_crs='EPSG:4326', resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    ref_ll = write(os.path.join(tmp, 'pc_ref_ll_B8.tif'), a2, tf, 'EPSG:4326')
    hull = E.valid_hull_from_raster(ref, probe_px=1024, extra_nodata=(0, 3))

    def make_input(res):
        n = int(60000 / res)
        b = (texture(n, n) * 900 + 50).astype(np.uint16)
        return write(os.path.join(tmp, f'pc_in_{int(res)}.tif'), b, from_origin(E0 - 7500, N0 + 7500, res, res),
                     crs, nodata=0)

    def pair(inp, res, fast, r=ref, sub='', target=None):
        with rasterio.open(inp) as s:
            foot = box(*s.bounds)
        s1 = {'tif_path': r, 'utm_crs': crs, 'intersection_utm': foot.intersection(hull.buffer(5000.0)),
              'ref_clip_utm': hull.intersection(foot.buffer(5000.0)), 'area_km2': 1.0, 'footprint_source': 't'}
        d = os.path.join(tmp, f'pc_{int(res)}_{int(fast)}{sub}')
        pre = E.DiskBasedPreprocessor(d, target or res, 1, (0, 3), fast_reference=fast)
        with rasterio.open(inp) as src:
            m = pre._clip_single_pair(src, 0.0, s1, 1, 'band1', 'L8', 1)
        with rasterio.open(m['nisar_path']) as x, rasterio.open(m['s1_path']) as y:
            return m, x.read(1), x.transform, y.read(1), y.transform

    out = {}
    for res in (45.0, 180.0, 1170.0):
        inp = make_input(res)
        mo, io, ito, ro, rto = pair(inp, res, False)
        mn, inn, itn, rn, rtn = pair(inp, res, True)
        same_in = io.shape == inn.shape and ito == itn and np.array_equal(io, inn)
        same_grid = ro.shape == rn.shape and rto == rtn
        both = ~np.isnan(ro) & ~np.isnan(rn)
        nan_diff = float((np.isnan(ro) != np.isnan(rn)).mean()) if same_grid else 1.0
        rel = float(np.abs(ro[both] - rn[both]).mean() / (np.nanmax(ro) - np.nanmin(ro))) if same_grid else 1.0
        exact = same_grid and np.array_equal(np.isnan(ro), np.isnan(rn)) and np.allclose(ro[both], rn[both])
        out[res] = (mn['reference_prereduce'], same_in, same_grid, exact, nan_diff, rel)
    check('pair cache: the input crop is identical to the original way at every resolution (its identity resample '
          'skipped), the reference crop on the same grid',
          all(v[1] and v[2] for v in out.values()), True)
    check('pair cache: no block average at 3x the reference pixel (45 m on 15 m): the reference crop identical',
          (out[45.0][0], out[45.0][3]), (1, True))
    check('pair cache: 12x and 78x: averaged over 3x3 and 19x19 reference pixels before the warp; values within '
          '0.5 % of the range, the no-data edge within 3 % of the pixels',
          (out[180.0][0], out[1170.0][0], all(out[r][5] < 0.005 and out[r][4] < 0.03 for r in (180.0, 1170.0))),
          (3, 19, True))
    _, _, _, r45, rt45 = pair(make_input(45.0), 45.0, True)
    c, r_ = ~rt45 * (E0 + 1430 * 15 + 7.5, N0 - 1430 * 15 - 7.5)
    check('pair cache: pixels of a fill value (3) are no data in the reference crop',
          bool(np.isnan(r45[int(r_), int(c)])), True)
    # a reference in lon/lat: the fast way still matches the original way
    inp = make_input(180.0)
    _, _, _, ro, rto = pair(inp, 180.0, False, ref_ll, '_ll')
    mn, _, _, rn, rtn = pair(inp, 180.0, True, ref_ll, '_ll')
    both = ~np.isnan(ro) & ~np.isnan(rn)
    check('pair cache: a reference in another CRS (lon/lat): the same grid, values within 0.5 % of the range',
          (ro.shape == rn.shape and rto == rtn,
           ro.shape == rn.shape and float(np.abs(ro[both] - rn[both]).mean() / (np.nanmax(ro) - np.nanmin(ro))) < 0.005),
          (True, True))
    # another working resolution than the input's: still resampled
    m90 = pair(make_input(45.0), 45.0, True, sub='_90', target=90.0)[0]
    check('pair cache: a working resolution other than the input\'s still resamples the input crop (45 m -> 90 m)',
          abs(m90['xres1'] - 90.0) < 1e-9, True)

    # several at a time; a pair whose fast path fails is rebuilt the original way
    inp = make_input(180.0)
    cfg = E.PipelineConfig(target_resolution=180)
    scene = E.InputScene(inp, cfg)
    with rasterio.open(inp) as s:
        foot = box(*s.bounds)
    refs3 = []
    for i in range(3):
        p = os.path.join(tmp, f'pc_ref{i}_B8.tif')
        if not os.path.exists(p):
            os.symlink(ref, p) if hasattr(os, 'symlink') else __import__('shutil').copy(ref, p)
        refs3.append({'tif_path': p, 'utm_crs': crs, 'intersection_utm': foot.intersection(hull.buffer(5000.0)),
                      'ref_clip_utm': hull.intersection(foot.buffer(5000.0)), 'area_km2': 1.0,
                      'footprint_source': 't'})
    real = E.reference_on_grid

    def flaky(path, *a, **k):
        if path.endswith('pc_ref1_B8.tif'):
            raise RuntimeError('simulated')
        return real(path, *a, **k)
    E.reference_on_grid = flaky
    try:
        d = os.path.join(tmp, 'pc_multi')
        pre = E.DiskBasedPreprocessor(d, 180, 1, (0, 3), workers=3)
        pairs = pre.create_all_pairs(scene, refs3, 'band1', 'L8', inp, 1, 'k')
    finally:
        E.reference_on_grid = real
    check('pair cache: 3 references 3 at a time give 3 pairs in order; the one whose fast path failed rebuilt the '
          'original way',
          ([p['pair_id'] for p in pairs], [p['reference_prereduce'] for p in pairs]), ([1, 2, 3], [3, None, 3]))
    loaded = E.DiskBasedPreprocessor(d, 180, 1, (0, 3)).load_existing_pairs('k')
    check('pair cache: the pairs built several at a time are read back by a resumed run',
          loaded is not None and len(loaded) == 3, True)
    # memory short: fewer at a time
    real_mem = E.available_memory
    E.available_memory = lambda: 4 * 2 ** 30
    try:
        n, why = E.DiskBasedPreprocessor(d, 180, 1, (0, 3), workers=4)._n_workers(50, 2 * 2 ** 30)
    finally:
        E.available_memory = real_mem
    check('pair cache: with 4 GB free and 2 GB a pair, one pair at a time (and it says why)',
          (n, 'GB free' in why), (1, True))
    # the reference hulls: scanned several at a time, then read from the cache
    os.environ['AUTOMATCH_REF_CACHE'] = os.path.join(tmp, 'pc_hulls.json')
    E._HULLS = None
    calls = []
    real_scan = E.ReferenceFetcher._scan_valid_footprint
    E.ReferenceFetcher._scan_valid_footprint = lambda self, q: (calls.append(q), real_scan(self, q))[1]
    try:
        f = E.ReferenceFetcher(tmp)
        scanned = f.prefetch_hulls([r['tif_path'] for r in refs3])
        again = [f._valid_footprint(r['tif_path']) for r in refs3]
    finally:
        E.ReferenceFetcher._scan_valid_footprint = real_scan
        os.environ.pop('AUTOMATCH_REF_CACHE', None)
        E._HULLS = None
    check('refs: the valid-data hulls of the candidates are scanned several at a time, once each, then read from '
          'the hull cache', (scanned, len(calls), all(h is not None for h in again)), (3, 3, True))


def test_worker_cache_safety(tmp):
    """Two GPU workers on one job: the pair folder is built by one at a time
    (the other waits, then reads the cache), and a resume that reruns says
    which settings changed."""
    import threading
    import time as _t
    import automatch_engine as E
    import automatch_job as J
    d = os.path.join(tmp, 'pairs_lock')
    os.makedirs(d)
    order = []

    def worker(name, hold):
        with E._dir_lock(d, poll_s=0.05):
            order.append(f'{name}+')
            _t.sleep(hold)
            order.append(f'{name}-')
    a = threading.Thread(target=worker, args=('a', 0.4))
    a.start()
    _t.sleep(0.1)
    b = threading.Thread(target=worker, args=('b', 0.0))
    b.start()
    a.join()
    b.join()
    check('workers: the second waits until the first has built the pairs; the lock is gone after',
          (order, os.path.exists(os.path.join(d, '.automatch.lock'))), (['a+', 'a-', 'b+', 'b-'], False))
    with open(os.path.join(d, '.automatch.lock'), 'w') as f:
        f.write('999999')                      # a run that was stopped: its process is gone
    t0 = _t.time()
    with E._dir_lock(d, poll_s=0.05):
        took = _t.time() - t0
    check('workers: a lock left by a stopped run (its process gone) is taken over at once, not after 3 h',
          took < 2.0, True)
    job = J.normalize({'input_path': '', 'max_expected_error_m': 25000})
    kp = os.path.join(tmp, 'SWEEP_KEY.json')
    with open(kp, 'w') as f:
        json.dump(J._key_blob(job, 512, None), f)
    why = J._key_diff(kp, J._key_blob(dict(job, max_expected_error_m=15000), 512, None))
    check('resume: a rerun names the setting that changed', 'max_expected_error_m: 25000 -> 15000' in why, True)


def test_stretch():
    """The contrast stretch before matching follows stretch_percentiles: at 90
    the brightest tenth saturates and the rest spreads over more grey levels."""
    import numpy as np
    import automatch_engine as E
    import automatch_job as J
    rng = np.random.default_rng(4)
    img = (rng.gamma(2.0, 200.0, (200, 200)) + 50).astype(np.float32)
    a99 = E.BaseMatcher._norm_img(img, nodata=0, plo=1, phi=99)
    a90 = E.BaseMatcher._norm_img(img, nodata=0, plo=1, phi=90)
    check('stretch: at 90 about a tenth saturates, at 99 about a hundredth',
          (abs(float((a90 >= 0.999).mean()) - 0.10) < 0.02, abs(float((a99 >= 0.999).mean()) - 0.01) < 0.01), (True, True))
    check('stretch: the darker ground gets more grey levels at 90', float(np.median(a90)) > float(np.median(a99)), True)
    # thermal vs optical: the same edges with the opposite sign (land warm by day, water cool) give the same
    # gradient-magnitude picture; the input alone is inverted with window_prep 'invert'
    yy, xx = np.mgrid[0:200, 0:200]
    land = ((xx - 100) ** 2 + (yy - 90) ** 2 < 60 ** 2) | (yy > 170)
    optical = np.where(land, 800.0, 200.0) + rng.normal(0, 10, (200, 200))
    thermal = np.where(land, 200.0, 800.0) + rng.normal(0, 10, (200, 200))       # night: water warmer than land
    g1 = E.BaseMatcher._norm_img(optical.astype(np.float32), nodata=0, prep='gradient')
    g2 = E.BaseMatcher._norm_img(thermal.astype(np.float32), nodata=0, prep='gradient')
    raw1 = E.BaseMatcher._norm_img(optical.astype(np.float32), nodata=0)
    raw2 = E.BaseMatcher._norm_img(thermal.astype(np.float32), nodata=0)
    inv2 = E.BaseMatcher._norm_img(thermal.astype(np.float32), nodata=0, prep='invert')
    ref2 = E.BaseMatcher._norm_img(thermal.astype(np.float32), nodata=0, prep='invert', invert_this=False)
    corr = (lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    check('prep: opposite-polarity images agree as gradient magnitude (corr > 0.9) where raw they anti-correlate; '
          'invert flips the input only',
          (corr(g1, g2) > 0.9, corr(raw1, raw2) < -0.9, corr(raw1, inv2) > 0.9, corr(raw2, ref2) > 0.99,
           0.0 <= float(g1.min()) and float(g1.max()) <= 1.0), (True, True, True, True, True))

    class _Sc:
        name, native_res = 'G1A_ML_G_X', 1200.0

    class _Mv:
        name, native_res = 'G1A_MV_G_X', 45.0
    check('prep: auto turns the gradient on for ML only; the absorption bands of ML are warned about',
          (J.window_prep_for({'window_prep': 'auto'}, _Sc()), J.window_prep_for({'window_prep': 'auto'}, _Mv()),
           J.window_prep_for({'window_prep': 'invert'}, _Mv()), len(J.ml_band_notes({'channels': ['band1', 'band4']}, _Sc())),
           J.ml_band_notes({'channels': ['band1']}, _Mv())), ('gradient', 'none', 'invert', 1, []))
    cfg = J._config_for(J.normalize({'stretch_percentiles': [1, 85]}), 512, None, 45.0, '/tmp/x')

    class M(E.BaseMatcher):
        def __init__(self, config):
            self.config = config
        def detect_and_describe(self, *a):
            pass
        def match(self, *a):
            pass
    try:
        kw = M(cfg)._stretch_kw()
    except TypeError:                     # other abstract methods: read it the way the matchers do
        kw = E.BaseMatcher._stretch_kw(type('X', (), {'config': cfg})())
    check('stretch: the job setting reaches the matchers', kw, {'plo': 1.0, 'phi': 85.0})
    # job 369: bright cloud took the grey levels; the ground went black
    import cv2
    tex = cv2.GaussianBlur(rng.normal(size=(256, 256)).astype(np.float32), (0, 0), 2)
    win = 300 + 40 * tex / tex.std()
    win[:, :128] = 4000 + rng.normal(0, 30, (256, 128))          # cloud on the west half
    land = (slice(None), slice(140, 256))
    flat = E.BaseMatcher._norm_img(win, nodata=0, plo=1, phi=99)
    local = E.BaseMatcher._norm_img(win, nodata=0, plo=1, phi=99, clahe=True)
    masked = win.copy()
    masked[:, :128] = 0                                          # what cloud masking hands the stretch
    clear = E.BaseMatcher._norm_img(masked, nodata=0, plo=1, phi=99)
    check('stretch: beside cloud the ground is nearly black with one stretch per window',
          float(flat[land].std()) < 0.05, True)
    check('stretch: CLAHE brings the ground\'s texture up (x3 or more)',
          float(local[land].std()) > 3 * float(flat[land].std()), True)
    check('stretch: with the cloud masked the ground gets the whole grey range',
          float(clear[land].std()) > 0.15, True)
    cfg2 = J._config_for(J.normalize({'stretch_mode': 'clahe'}), 512, None, 45.0, '/tmp/x')
    check('stretch: stretch_mode clahe reaches the matchers',
          E.BaseMatcher._stretch_kw(type('X', (), {'config': cfg2})()).get('clahe'), True)


def test_parallel_share(tmp):
    """Parallel match lines (a common displacement) mean good matches: the
    share of a window's matches within the RANSAC threshold of its median
    displacement, per matcher pass."""
    import numpy as np
    import pandas as pd
    import automatch_rival as R
    rng = np.random.default_rng(9)
    d = os.path.join(tmp, 'filtered_par')
    os.makedirs(d, exist_ok=True)

    def write(name, de, dn):
        n = len(de)
        x1, y1 = rng.uniform(0, 20000, n), rng.uniform(0, 20000, n)
        pd.DataFrame({'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0, 'x1-map': x1, 'y1-map': y1, 'x2-map': x1 - de,
                      'y2-map': y1 - dn, 'Distance': 0, 'along': 0, 'across': 0, 'model-type': 'magsac',
                      'threshold': 40.0, 'confidence': 0.99, 'inliers': True}).to_csv(os.path.join(d, name), index=False)
    for pix in (0, 1024):
        write(f'sift_band1_toC1_pair001_scan0_pix{pix}_ada_aff_magsac_40.0_0.99_.csv',
              4013 + rng.normal(0, 8, 200), -2487 + rng.normal(0, 8, 200))          # good: parallel
        write(f'sift_band1_toC1_pair001_scan0_pix{pix}_ada_aff_magsac_20.0_0.99_.csv',
              4013 + rng.normal(0, 8, 200), -2487 + rng.normal(0, 8, 200))          # same window, other RANSAC
        write(f'sift_band1_toC1_pair001_scan0_pix{pix}_smnn_0.95_aff_magsac_40.0_0.99_.csv',
              rng.uniform(-20000, 20000, 200), rng.uniform(-20000, 20000, 200))     # bad: any direction
    got = R.parallel_share(d)
    check('parallel: good matches are parallel, bad ones are not',
          (got['ada']['parallel_share'] > 0.95, got['smnn0.95']['parallel_share'] < 0.05,
           got['ada']['windows_parallel'], got['smnn0.95']['windows_parallel']), (True, True, 1.0, 0.0))
    check('parallel: each window counted once whatever the RANSAC variants', got['ada']['matches'], 400)


def test_match_accuracy(tmp):
    """Match by match against the truth: the truth points give the error
    field (a mis-marked point dropped); each window's matches are good or
    not by it, before and after RANSAC, at every keypoint count of the sweep
    -- also where nothing survives the consensus."""
    import contextlib
    import io
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    import automatch_truth as T
    rng = np.random.default_rng(11)
    E0, N0, crs = 500000.0, 1700000.0, 'EPSG:32643'

    def field(e, n):
        return 4000 + 0.01 * (e - E0), -2500 - 0.005 * (n - N0)
    te = E0 + np.r_[0, 40000, 0, 40000, rng.uniform(0, 40000, 8)]        # the corners and inside
    tn = N0 + np.r_[0, 0, 40000, 40000, rng.uniform(0, 40000, 8)]
    de, dn = field(te, tn)
    de[5] += 3000.0                                       # a mis-marked truth point
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    ilo, ila = to_ll.transform(te, tn)
    rlo, rla = to_ll.transform(te - de, tn - dn)
    tcsv = os.path.join(tmp, 'acc_truth.csv')
    pd.DataFrame({'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo, 'Ref_Lat': rla}).to_csv(tcsv, index=False)
    out = os.path.join(tmp, 'acc_out')

    def write(base, fid, n_good, n_bad, inl_good, inl_bad, outside=0):
        """A window as a run leaves it: every match in raw_matches_x, only
        RANSAC's inliers in filtered_x (no file when it kept none)."""
        n = n_good + n_bad + outside
        x1, y1 = E0 + rng.uniform(2000, 38000, n), N0 + rng.uniform(2000, 38000, n)
        x1[n_good + n_bad:] += 200000.0                   # beyond the truth points: not judged
        fe, fn = field(x1, y1)
        fe, fn = fe + rng.normal(0, 5, n), fn + rng.normal(0, 5, n)
        bad = slice(n_good, n_good + n_bad)
        fe[bad] += rng.choice([-1, 1], n_bad) * rng.uniform(500, 5000, n_bad)
        inl = np.zeros(n, bool)
        inl[:inl_good] = True
        inl[n_good:n_good + inl_bad] = True
        os.makedirs(os.path.join(base, 'raw_matches_x'), exist_ok=True)
        os.makedirs(os.path.join(base, 'filtered_x'), exist_ok=True)
        pd.DataFrame({'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0, 'x1_map': x1, 'y1_map': y1, 'x2_map': x1 - fe,
                      'y2_map': y1 - fn, 'distance': 0, 'along': 0, 'across': 0}).to_csv(
            os.path.join(base, 'raw_matches_x', f'{fid}_raw.csv'), index=False)
        if inl.any():
            pd.DataFrame({'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0, 'x1-map': x1[inl], 'y1-map': y1[inl],
                          'x2-map': (x1 - fe)[inl], 'y2-map': (y1 - fn)[inl], 'Distance': 0, 'along': 0, 'across': 0,
                          'model-type': 'magsac', 'threshold': 40.0, 'confidence': 0.99, 'inliers': True}).to_csv(
                os.path.join(base, 'filtered_x', f'{fid}_aff_magsac_40.0_0.99_.csv'), index=False)
    runs = []
    for nf, plan in (('10', {'sift': (9, 1, 9, 0), 'disk': (4, 6, 4, 6)}),
                     ('1000', {'sift': (900, 100, 880, 20), 'disk': (700, 300, 650, 50)})):
        base = os.path.join(out, f'win512_nf{nf}', 'band1_toC1')
        os.makedirs(os.path.join(base, 'final_x'), exist_ok=True)
        for det, (g, b, ig, ib) in plan.items():
            for pix in (0, 1024):
                write(base, f'{det}_band1_toC1_pair001_scan0_pix{pix}_smnn_0.95', g, b, ig, ib, outside=3)
        if nf == '10':                                    # a window where RANSAC kept nothing
            write(base, 'disk_band1_toC1_pair001_scan0_pix2048_smnn_0.95', 4, 6, 0, 0)
        runs.append({'filtered_dir': os.path.join(base, 'filtered_x'), 'final_dir': os.path.join(base, 'final_x'),
                     'sweep': f'win512_nf{nf}'})
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        res = T.compare(out, tcsv, 5000.0, 'consensus', crs, runs=runs)
    f = res['field']
    check('accuracy: the truth points give the error field; the mis-marked one is dropped',
          (f['degree'], len(f['dropped']), f['loo_rmse_m'] < 5.0), (1, 1, True))
    acc = res['accuracy'].set_index(['detector', 'num_features'])
    check('accuracy: before RANSAC 9 of 10 good; after it all 9 inliers good (and every window >= 90 %)',
          (acc.loc[('sift', '10'), 'precision_all'], acc.loc[('sift', '10'), 'precision_inliers'],
           acc.loc[('sift', '10'), 'windows_90pct_good'], acc.loc[('sift', '10'), 'good_inliers_per_window']),
          (0.9, 1.0, 1.0, 9.0))
    check('accuracy: RANSAC fooled at 10 keypoints (4 of 10 inliers good): windows mostly wrong; '
          'the window it kept nothing of counts (from the raw matches)',
          (acc.loc[('disk', '10'), 'precision_inliers'], acc.loc[('disk', '10'), 'windows_mostly_wrong'],
           acc.loc[('disk', '10'), 'windows'], round(acc.loc[('disk', '10'), 'windows_no_inliers'], 3),
           acc.loc[('disk', '10'), 'precision_all']), (0.4, 1.0, 3, 0.333, 0.4))
    check('accuracy: at 1000 keypoints 880 of 900 inliers good; matches beyond the truth points not judged',
          (round(acc.loc[('sift', '1000'), 'precision_inliers'], 3), acc.loc[('sift', '1000'), 'matches_per_window']),
          (0.978, 1003.0))
    check('accuracy: written even where no window survived a consensus, with the table by keypoint count',
          (os.path.exists(os.path.join(out, 'TRUTH_MATCH_ACCURACY.csv')), 'by keypoints per window' in buf.getvalue(),
           '100% (9)' in buf.getvalue(), ' 40% (4)' in buf.getvalue()), (True, True, True, True))


def test_subcells(tmp):
    """A 2048 px window matched whole, judged in 512 px cells: each cell keeps
    its least distorted matches (at most subcell_keep), following its own
    distortion; the plain RANSAC result is kept beside it as <method>-sc512."""
    import numpy as np
    import pandas as pd
    import cv2
    import automatch_engine as E
    import automatch_truth as T
    rng = np.random.default_rng(13)
    res, win = 45.0, 2048
    L = win * res
    n = 1200
    p1 = rng.uniform(0, L, (n, 2)) + np.array([500000.0, 1700000.0])
    x = (p1[:, 0] - 500000.0)

    def true_d(e):                                      # error growing across the window, curving (job 347)
        return np.column_stack([4000 + 0.03 * e + 6e-8 * e * e, -2500 - 0.01 * e])
    d = true_d(x) + rng.normal(0, 4, (n, 2))
    bad = rng.random(n) < 0.15
    d[bad] += rng.uniform(-3000, 3000, (bad.sum(), 2))
    p2 = p1 - d
    thr = 2 * res
    _, inl = cv2.estimateAffine2D(p1, p2, method=E.ransac_flag('magsac'), ransacReprojThreshold=thr, confidence=0.99)
    inl = inl.ravel() > 0
    sc = E.subcell_select(p1, p2, inl, 512 * res, thr, 5)
    good = np.hypot(*(d - true_d(x)).T) <= thr
    cells = np.floor((p1 - p1.min(0)) / (512 * res)).astype(int)
    per = pd.Series(1, index=pd.MultiIndex.from_arrays([cells[sc, 0], cells[sc, 1]])).groupby(level=[0, 1]).sum()
    check('subcells: at most 5 per 512 px cell, from (nearly) every cell of the 2048 px window',
          (int(per.max()), len(per) >= 15), (5, True))
    check('subcells: the picks are right at least as often as the window RANSAC inliers',
          (float(good[sc].mean()) >= float(good[inl].mean()), float(good[sc].mean()) > 0.97), (True, True))
    # in the RANSAC filter: both results written, the sub-cell one as magsac-sc512
    cfg = E.PipelineConfig(ransac_methods=['magsac'], ransac_thresholds=[thr], ransac_confidences=[0.99],
                           subcell_sizes=[(256, 256 * res), (512, 512 * res)], subcell_keep=5)
    md = {'X1': list(p1[:, 0]), 'Y1': list(p1[:, 1]), 'X2': list(p2[:, 0]), 'Y2': list(p2[:, 1]),
          'x1': [0] * n, 'y1': [0] * n, 'x2': [0] * n, 'y2': [0] * n, 'distance': [0] * n, 'along': [0] * n,
          'across': [0] * n, 'file_id': 'sift_band1_toC1_pair001_scan0_pix0_smnn_0.95'}
    out = os.path.join(tmp, 'filtered_subcells')
    files = sorted(os.path.basename(f) for f in E.RANSACFilter(cfg).filter_matches_in_memory([md], out))
    sub = [f for f in files if '-sc512' in f]
    p = E.MatchStatistics._parse_filename(sub[0]) if sub else {}
    check('subcells: the RANSAC filter writes the plain result and one per sub-cell size, ranked apart',
          (len(files), sum('-sc256_' in f for f in files), p.get('ransac_method'),
           T.ransac_label(p.get('ransac_method'), p.get('ransac_threshold')),
           len(pd.read_csv(os.path.join(out, sub[0]))) <= 16 * 5 if sub else None),
          (3, 1, 'magsac-sc512', 'magsac90-sc512', True))
    import automatch_job as J
    check('subcells: a job takes one size or a list',
          (J.normalize({'subcell_px': 512})['subcell_px'], J.normalize({'subcell_px': [512, 256, 0]})['subcell_px'],
           J.normalize({})['subcell_px'],
           [p_ for p_, _ in J._config_for(J.normalize({'subcell_px': [256, 512, 2048]}), 2048, None, 45.0,
                                          tmp).subcell_sizes]),
          ([512], [256, 512], [], [256, 512]))
    check('subcells: off by default (no sub-cell file)',
          len(E.RANSACFilter(E.PipelineConfig(ransac_methods=['magsac'], ransac_thresholds=[thr],
                                              ransac_confidences=[0.99])).filter_matches_in_memory(
              [md], os.path.join(tmp, 'filtered_plain'))), 1)


def test_accuracy_finished_job(tmp):
    """Finished jobs scored again, nothing matched: per window size, and the
    512 px sub-cell variant made afterwards from the saved matches into
    SUBCELLS_512/ (the job's own folders and ranking untouched)."""
    import contextlib
    import glob
    import io
    import numpy as np
    import pandas as pd
    import cv2
    from pyproj import Transformer
    import automatch_accuracy as A
    import automatch_engine as E
    import automatch_truth as T
    rng = np.random.default_rng(21)
    crs, res, E0, N0 = 'EPSG:32643', 45.0, 500000.0, 1700000.0
    jd = os.path.join(tmp, 'output999')
    os.makedirs(jd, exist_ok=True)
    with open(os.path.join(jd, 'job_used.json'), 'w') as f:
        json.dump({'input_path': '/srv/in/G1A_MV_G_TEST.tif', 'output_dir': '/srv/out/output999',
                   'target_resolution': res, 'min_inliers_per_chip': 4}, f)
    pd.DataFrame([{'working_crs': crs}]).to_csv(os.path.join(jd, 'RUN_MANIFEST.csv'), index=False)

    def true_d(e):
        return np.column_stack([4000 + 0.03 * e + 6e-8 * e * e, -2500 - 0.01 * e])
    for win in (1024, 2048):
        base = os.path.join(jd, f'win{win}_nfauto', 'band1_toC1')
        for k in ('raw_matches_sift', 'filtered_sift', 'final_sift'):
            os.makedirs(os.path.join(base, k), exist_ok=True)
        for pix in (0, 1):
            n = 900
            p1 = rng.uniform(0, 2048 * res, (n, 2)) + np.array([E0, N0])
            d = true_d(p1[:, 0] - E0) + rng.normal(0, 4, (n, 2))
            bad = rng.random(n) < 0.15
            d[bad] += rng.uniform(-3000, 3000, (bad.sum(), 2))
            p2 = p1 - d
            fid = f'sift_band1_toC1_pair001_scan0_pix{pix}_smnn_0.95'
            raw = pd.DataFrame({'x1': 0, 'y1': 0, 'x2': 0, 'y2': 0, 'x1_map': p1[:, 0], 'y1_map': p1[:, 1],
                                'x2_map': p2[:, 0], 'y2_map': p2[:, 1], 'distance': 0.1, 'along': d[:, 0],
                                'across': d[:, 1]})
            raw.to_csv(os.path.join(base, 'raw_matches_sift', f'{fid}_raw.csv'), index=False)
            _, inl = cv2.estimateAffine2D(p1, p2, method=E.ransac_flag('magsac'), ransacReprojThreshold=90.0,
                                          confidence=0.99)
            inl = inl.ravel() > 0
            r = raw[inl]
            pd.DataFrame({'x1': r.x1, 'y1': r.y1, 'x2': r.x2, 'y2': r.y2, 'x1-map': r.x1_map, 'y1-map': r.y1_map,
                          'x2-map': r.x2_map, 'y2-map': r.y2_map, 'Distance': r.distance, 'along': r.along,
                          'across': r.across, 'model-type': 'magsac', 'threshold': 90.0, 'confidence': 0.99,
                          'inliers': True}).to_csv(os.path.join(base, 'filtered_sift',
                                                                f'{fid}_aff_magsac_90.0_0.99_.csv'), index=False)
    te = E0 + np.r_[0, 92160, 0, 92160, rng.uniform(0, 92160, 8)]
    tn = N0 + np.r_[0, 0, 92160, 92160, rng.uniform(0, 92160, 8)]
    td = true_d(te - E0)
    to_ll = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    ilo, ila = to_ll.transform(te, tn)
    rlo, rla = to_ll.transform(te - td[:, 0], tn - td[:, 1])
    tcsv = os.path.join(tmp, 'acc_job_truth.csv')
    pd.DataFrame({'In_Lon': ilo, 'In_Lat': ila, 'Ref_Lon': rlo, 'Ref_Lat': rla}).to_csv(tcsv, index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        acc = A.job_accuracy(jd, tcsv, subcell_px=512, keep=5)
    kinds = sorted(set(zip(acc['window_size'], acc['ransac'])))
    check('accuracy (finished job): every window size, plain and 512 px sub-cells made from the saved matches',
          kinds, [(1024, 'magsac90'), (1024, 'magsac90-sc512'), (2048, 'magsac90'), (2048, 'magsac90-sc512')])
    own = glob.glob(os.path.join(jd, 'win*', '*', 'filtered_sift', '*-sc*')) + \
        glob.glob(os.path.join(jd, 'win*', '*', 'final_sift', '*'))     # nothing rebuilt in the job's folders
    check('accuracy (finished job): sub-cells in SUBCELLS_512/, the job\'s folders and TRUTH_RANKING untouched',
          (bool(glob.glob(os.path.join(jd, 'SUBCELLS_512', 'win2048_nfauto', 'band1_toC1', 'filtered_sift', '*'))),
           own, os.path.exists(os.path.join(jd, 'TRUTH_RANKING.csv')),
           os.path.exists(os.path.join(jd, 'TRUTH_RANKING_SUBCELLS.csv'))), (True, [], False, True))
    a = acc.set_index(['window_size', 'ransac'])
    check('accuracy (finished job): the sub-cell picks are right at least as often, at most 5 per cell',
          (bool(a.loc[(2048, 'magsac90-sc512'), 'precision_inliers'] >= a.loc[(2048, 'magsac90'),
                                                                               'precision_inliers'] - 0.01),
           float(a.loc[(2048, 'magsac90-sc512'), 'inliers_per_window']) <= 16 * 5), (True, True))
    real = T.compare
    T.compare = lambda *a_, **k: 1 / 0
    try:
        again = A.job_accuracy(jd, tcsv, subcell_px=512, keep=5)
        reused = len(again) == len(acc)
    except ZeroDivisionError:
        reused = False
    finally:
        T.compare = real
    check('accuracy (finished job): read back when made with the same settings', reused, True)
    with contextlib.redirect_stdout(io.StringIO()):
        acc2 = A.job_accuracy(jd, tcsv, subcell_px=[256], keep=5)
    check('accuracy (finished job): asking for 256 after 512 keeps both in the one file (subcell_px column)',
          (sorted(set(acc2['subcell_px'])), sorted(set(acc2[acc2['subcell_px'] == 256]['ransac']))),
          ([0, 256, 512], ['magsac90-sc256']))
    import automatch_bench as B
    empty = os.path.join(tmp, 'output313')
    os.makedirs(empty, exist_ok=True)
    open(os.path.join(empty, 'TRUTH_RANKING.csv'), 'w').close()           # job 313: an empty file
    with contextlib.redirect_stdout(io.StringIO()):
        det313 = B.detectors_of(empty)
        T.compare(empty, tcsv, 5000.0, 'consensus', crs, runs=[], quiet=True)
    check('accuracy (finished job): an empty TRUTH_RANKING.csv is skipped, and an empty ranking is written with '
          'its header', (det313.empty, list(pd.read_csv(os.path.join(empty, 'TRUTH_RANKING.csv')).columns[:3])),
          (True, ['rank', 'channel', 'sweep']))
    s = A.summarize(acc.assign(job='output999', sensor='MV'))
    txt = A.format_summary(s)
    check('accuracy (finished job): summary per sensor x window size, plain and sub-cells',
          (len(s[s['level'] == 'sensor']), 'sub-cells' in txt, '2048 px' in txt), (4, True, True))


def test_partial_cover():
    """Jobs 336 and 343: a warning when the first-ranked configuration is km
    off while one reaching fewer points is close (343, matches on part of the
    scene only); none when rank 1 is close (336)."""
    import pandas as pd
    import automatch_truth as T

    def table(rows):
        cols = ['channel', 'detector', 'matcher_family', 'truth_rmse_m', 'truth_reached', 'truth_total']
        return T.rank(pd.DataFrame([dict(zip(cols, r)) for r in rows]))
    t343 = table([('band3', 'imw-minima-loftr', 'internal', 1112.0, 5, 9),
                  ('band3', 'disk_epipolar', 'nn', 4864.0, 9, 9),
                  ('band3', 'imw-topicfm', 'internal', 179.0, 2, 9),
                  ('band3', 'dog_sosnet', 'mnn', 174.0, 1, 9)])
    w = T.coverage_warnings(t343)
    check('truth: job 343 shape warns once', len(w), 1)
    check('truth: the warning names the close configuration reaching 2+ points',
          'imw-topicfm' in w[0] and '179 m at 2/9' in w[0])
    check('truth: the warning is in the printed ranking',
          'WARNING band3' in T.format_ranking(t343.assign(best_matcher_setting='x', ransac='r',
                                                          truth_mean_dE_m=0.0, truth_mean_dN_m=0.0,
                                                          truth_max_m=0.0), 9, 5000.0, 'consensus'))
    t336 = table([('band1', 'imw-xoftr', 'internal', 385.0, 6, 6),
                  ('band1', 'imw-d2net', 'internal', 166.0, 2, 6)])
    check('truth: job 336 shape (rank 1 within 1 km) does not warn', T.coverage_warnings(t336), [])
    check('truth: one close point alone does not warn',
          T.coverage_warnings(table([('b', 'a', 'x', 3000.0, 5, 9), ('b', 'c', 'y', 100.0, 1, 9)])), [])


def test_coarse_outliers():
    """Wrong coarse offsets from a matcher on a handful of matches (job 325,
    XoFTR) are replaced; offsets that vary across a distorted scene (run
    297) and two groups of similar weight are left alone."""
    import contextlib
    import io
    import automatch_engine as E
    cfg = E.PipelineConfig()
    km = 1000.0

    def pair(pid, e_km, n_km):
        return {'pair_id': pid, 'bounds': [e_km * km - 5 * km, n_km * km - 5 * km, e_km * km + 5 * km, n_km * km + 5 * km]}

    def m(dx, dy, sup):
        return {'method': 'matcher@180m', 'dx': dx * km, 'dy': dy * km, 'support': sup, 'field': None}

    def pc(dx, dy):
        return {'method': 'phasecorr@180m', 'dx': dx * km, 'dy': dy * km, 'support': None, 'field': None}
    # job 325, XoFTR: WRS-2 tiles along a 55 x 225 km HS strip (rows 44/45/46 north to south, paths 149/150)
    where = {1: (0, 80), 2: (0, 80), 3: (0, 80), 4: (0, 0), 5: (0, 0), 6: (0, 0), 7: (0, -90), 8: (0, -90),
             9: (-5, 80), 10: (-5, 80), 11: (-5, 80), 12: (-5, 0), 13: (-5, 0), 14: (-5, 0), 15: (-5, -90)}
    ests = {1: m(-34.8, -27.0, 13), 2: m(-35.0, -28.9, 10), 3: {'method': 'failed', 'dx': 0.0, 'dy': 0.0},
            4: m(-9.3, 4.9, 57), 5: m(-22.6, 18.6, 9), 6: m(-33.7, 18.6, 8), 7: m(-10.0, 4.8, 33),
            8: pc(-9.95, 4.78), 9: m(-9.1, 4.87, 115), 10: m(-9.1, 4.87, 78), 11: m(-9.1, 4.88, 59),
            12: m(30.6, 29.5, 9), 13: pc(-9.23, 4.83), 14: pc(-9.31, 4.82), 15: m(-10.0, 4.85, 20)}
    pairs = [pair(i, *where[i]) for i in range(1, 16)]
    with contextlib.redirect_stdout(io.StringIO()):
        out = E.AutoMatchPipeline._drop_matcher_outliers(pairs, ests, cfg)
    check('coarse: matcher offsets 19-51 km off on 8-13 matches are replaced (job 325, XoFTR)',
          (out, round(ests[1]['dx'] / km, 1), ests[1]['method'], ests[8]['method']),
          ([1, 2, 5, 6, 12], -9.1, 'from-pair-9 (matcher outlier)', 'phasecorr@180m'))
    # run 297: dE grows 46 m per km eastwards; pairs on both sides of a 100 km gap
    grad = {}
    xs = [-135, -120, -100, -80, -60, 60, 80, 100, 120, 135]
    for i, x in enumerate(xs):
        for j, y in enumerate((-100, 100)):
            grad[2 * i + j + 1] = (x, y)
    ests = {pid: m(-2.0 + 0.046 * x, 5.0 + 0.3 * (pid % 3), 30 + 5 * pid) for pid, (x, y) in grad.items()}
    pairs = [pair(pid, *grad[pid]) for pid in grad]
    with contextlib.redirect_stdout(io.StringIO()):
        out = E.AutoMatchPipeline._drop_matcher_outliers(pairs, ests, cfg)
    check('coarse: offsets that grow across a distorted scene, with a 120 km gap between pairs, are kept '
          '(run 297)', out, [])
    # two groups of similar weight: nothing to decide on
    ests = {1: m(0, 0, 50), 2: m(0.2, 0.1, 50), 3: m(30, 30, 45), 4: m(30.1, 29.9, 45)}
    pairs = [pair(1, 0, 0), pair(2, 0, 10), pair(3, 0, 20), pair(4, 0, 30)]
    with contextlib.redirect_stdout(io.StringIO()):
        out = E.AutoMatchPipeline._drop_matcher_outliers(pairs, ests, cfg)
    check('coarse: two groups of similar weight are left alone', out, [])
    # consistent phase-correlation offsets alone never overrule a matcher
    ests = {1: m(-1.5, 7.1, 12), 2: pc(24.5, -25.4), 3: pc(25.0, -25.7), 4: pc(24.8, -25.5), 5: pc(25.2, -25.6)}
    pairs = [pair(i, 0, 10 * i) for i in range(1, 6)]
    with contextlib.redirect_stdout(io.StringIO()):
        out = E.AutoMatchPipeline._drop_matcher_outliers(pairs, ests, cfg)
    check('coarse: a group of phase-correlation offsets does not overrule the matcher', out, [])



def test_kornia_versions(tmp):
    """A kornia without ALIKED / XFeat (the GPU node has 0.8.1): those detectors
    are not offered, imcui's ALIKED / XFeat are; native libraries load in the
    order that keeps conda GDAL working next to pip wheels."""
    import automatch_engine as E
    import kornia.feature as KF
    saved = {n: getattr(KF, n) for n in ('ALIKED', 'XFeat')}
    try:
        for n in saved:
            delattr(KF, n)
        names = [d['name'] for d in E.available_detectors()]
        check('kornia 0.8.1: aliked / xfeat / xfeatstar not offered, the rest are',
              (sorted(E.kornia_unavailable()), 'aliked' in names, 'xfeat' in names, 'dog' in names),
              (['aliked', 'xfeat', 'xfeatstar'], False, False, True))
        check('kornia 0.8.1: imcui may provide ALIKED / XFeat, not DISK',
              ('aliked' in E.kornia_families(), 'xfeat_dense' in E.kornia_families(), 'disk' in E.kornia_families()),
              (False, False, True))
        try:
            E.build_detector('aliked', E.PipelineConfig())
            check('kornia 0.8.1: selecting aliked explains why it cannot run', False)
        except ValueError as e:
            check('kornia 0.8.1: selecting aliked explains why it cannot run', 'has no ALIKED' in str(e))
    finally:
        for n, v in saved.items():
            setattr(KF, n, v)
    check('kornia: restored', sorted(E.kornia_unavailable()), [])
    # a model that reads its checkpoint itself (imcui's r2d2): files found -> partial, not error
    import torch as th
    import automatch_weights as W
    hub = os.path.join(tmp, 'kv_hub')
    os.makedirs(os.path.join(hub, 'checkpoints'), exist_ok=True)
    th.save({'net': 'Net()'}, os.path.join(hub, 'checkpoints', 'reads_ckpt.pth'))

    class Reads(E.DiskBasedMatcher):
        def __init__(self, c):
            super().__init__(c)
            self.m = None

        def _build_models(self):
            self.m = self._load_model('Reads', lambda: 'net = ' + th.hub.load_state_dict_from_url(
                'http://example.invalid/reads_ckpt.pth')['net'])

        def detect_and_describe(self, a, b):
            return None

        def get_detector_name(self):
            return 'ext-reads'

        def get_available_matchers(self):
            return ['internal']
    old_dir, default_hub = th.hub.get_dir(), E._default_hub_dir
    try:
        th.hub.set_dir(hub)
        E._default_hub_dir = lambda: hub
        E.register_detector('ext-reads', lambda c, kw: Reads(c), families=('reads',), source='test')
        rep = W.check(detectors=['ext-reads'], imcui=False, quiet=True)
        v = rep['detectors'][0]['variants'][0]
        check('weights: files found but the model reads them itself -> partial, not error',
              (v['status'], 'files are found' in v['error'], rep['detectors'][0]['files'][0]['status']),
              ('partial', True, 'ok'))
    finally:
        th.hub.set_dir(old_dir)
        E._default_hub_dir = default_hub
        E.EXTERNAL_DETECTORS.pop('ext-reads', None)
    order = {}
    for mod in ('automatch_truth', 'automatch_engine', 'automatch_gpuaas', 'automatch_imcui'):
        out = subprocess.run([sys.executable, '-c', textwrap.dedent(f"""
            import sys; sys.path.insert(0, {HERE!r})
            import importlib, ctypes
            loaded = []
            import builtins
            real = builtins.__import__
            def spy(name, *a, **k):
                top = name.split('.')[0]
                if top in ('rasterio', 'pandas', 'torch', 'cv2', 'h5py') and top not in loaded:
                    loaded.append(top)
                return real(name, *a, **k)
            builtins.__import__ = spy
            import {mod}
            print(','.join(loaded))
        """)], capture_output=True, text=True)
        order[mod] = (out.stdout.strip().splitlines() or [''])[-1].split(',')[0]
    check('native: rasterio is the first compiled package each entry module imports',
          order, {m: 'rasterio' for m in order})


def test_warmup_and_padding():
    """A model failing on the synthetic warm-up pair no longer stops its
    detector (imcui SuperPoint found no keypoints in noise and was lost);
    missing weights still do. imcui windows are padded to multiples of 32."""
    import numpy as np
    import automatch_engine as E
    import automatch_imcui as IM
    import imw_configs

    class NoiseHater(E.DenseWindowMatcher):
        def match_images(self, a, b):
            raise IndexError('max(): Expected reduction dim 1 to have non-zero size.')

        def get_detector_name(self):
            return 'noisehater'

    class NoWeights(NoiseHater):
        def _build_models(self):
            self._load_model('nowhere', lambda: (_ for _ in ()).throw(OSError('offline')))
    cfg = E.PipelineConfig(num_features=100, use_amp=False)
    try:
        NoiseHater(cfg).warmup()
        check('warmup: a failure on the synthetic pair is reported, not fatal', True)
    except Exception as e:
        check('warmup: a failure on the synthetic pair is reported, not fatal', f'{type(e).__name__}: {e}')
    E.FAILED_MODELS.pop('nowhere', None)
    try:
        NoWeights(cfg).warmup()
        check('warmup: missing weights still stop the detector', False)
    except E.ModelLoadError:
        check('warmup: missing weights still stop the detector', True)
    finally:
        E.FAILED_MODELS.pop('nowhere', None)
    a = np.zeros((100, 70), np.uint8)
    old = imw_configs.RESIZE_MAX
    try:
        shp = IM._pad_for_model(a).shape
        imw_configs.RESIZE_MAX = 64
        shp_big = IM._pad_for_model(a).shape
    finally:
        imw_configs.RESIZE_MAX = old
    check('imcui padding: multiples of 32; a square when imcui will shrink it', (shp, shp_big), ((128, 96), (128, 128)))


def test_sliced_matching():
    """Matching in slices (for keypoint counts whose full distance table
    would not fit in memory) gives kornia's matches; the keypoint cap is a
    setting."""
    import numpy as np
    import torch as th
    import kornia.feature as KF
    import automatch_engine as E
    import automatch_job as J
    th.manual_seed(0)
    n = 2000
    d1 = th.nn.functional.normalize(th.randn(n, 128), dim=1)
    perm = th.randperm(n)
    d2 = th.nn.functional.normalize(d1[perm][:1700] + 0.08 * th.randn(1700, 128), dim=1)
    old = E.MATCH_SLICE_ELEMS
    E.MATCH_SLICE_ELEMS = 1700 * 97          # ~20 slices
    try:
        same = {}
        for name, ref in (('nn', KF.match_nn(d1, d2)), ('mnn', KF.match_mnn(d1, d2)),
                          ('snn', KF.match_snn(d1, d2, 0.8)), ('smnn', KF.match_smnn(d1, d2, 0.95))):
            got = E.match_sliced(name, d1, d2, 0.8 if name == 'snn' else 0.95)
            same[name] = ({tuple(r) for r in ref[1].tolist()} == {tuple(r) for r in got[1].tolist()}
                          and len(ref[1]) > 0)
        check('slices: nn / mnn / snn / smnn give kornia\'s matches', same, {k: True for k in same})
        img, img2 = _texture(384)
        n1, n2 = E.BaseMatcher._norm_img(img, 0.0), E.BaseMatcher._norm_img(img2, 0.0)
        t1, t2 = th.from_numpy(n1)[None, None].float(), th.from_numpy(n2)[None, None].float()
        m = E.build_detector('sift', E.PipelineConfig(num_features=1500, use_amp=False))
        with th.inference_mode():
            l1, f1, l2, f2 = m.detect_and_describe(t1, t2)
        pad = th.zeros(1, 3, 2, 3)
        pad[0, 0] = th.tensor([[2.0, 0.0, 5.0], [0.0, 2.0, 6.0]])
        lp, _ = E.BaseMatcher._filter_lafs_by_mask(pad, th.ones(3, 4), np.ones((16, 16), bool), check_window=False)
        check('kornia >= 0.9: empty (padding) LAF slots are dropped', lp.shape[1], 1)
        full = np.ones(n1.shape, bool)              # as a window does: kornia >= 0.9's padding slots go
        l1, f1 = E.BaseMatcher._filter_lafs_by_mask(l1, f1, full, check_window=False)
        l2, f2 = E.BaseMatcher._filter_lafs_by_mask(l2, f2, full, check_window=False)
        f1, f2, hw = f1.squeeze(0), f2.squeeze(0), th.tensor(t1.shape[2:])
        th.manual_seed(3)
        ref = KF.match_adalam(f1, f2, l1, l2, config=dict(m.adalam_config), hw1=hw, hw2=hw)
        E.MATCH_SLICE_ELEMS = f2.shape[0] * 61
        th.manual_seed(3)
        got = E.match_adalam_sliced(f1, f2, l1, l2, dict(m.adalam_config), hw, hw)
        check('slices: AdaLAM gives kornia\'s matches', ({tuple(r) for r in ref[1].tolist()}
                                                        == {tuple(r) for r in got[1].tolist()}, len(ref[1]) > 50),
              (True, True))
        fg = E.match_fginn_sliced(f1, f2, l2, 0.8, 10.0, False)
        c1, c2 = KF.get_laf_center(l1)[0], KF.get_laf_center(l2)[0]
        d = (c1[fg[1][:, 0]] - c2[fg[1][:, 1]]).numpy()
        check('slices: FGINN (row by row) finds the shift',
              (len(d) > 50, float(np.mean((np.abs(d[:, 0] + 7) < 1.5) & (np.abs(d[:, 1] - 4) < 1.5))) > 0.85),
              (True, True))
    finally:
        E.MATCH_SLICE_ELEMS = old
    big = E.PipelineConfig(num_features=40000, use_amp=False)
    m = E.build_detector('sift', big)
    a = th.zeros(1, 40000, 128)
    check('slices: used above the table limit only', (E._needs_slices(a[0], a[0]),
                                                      E._needs_slices(a[0, :3000], a[0, :3000])), (True, False))
    cfg = J._config_for(J.normalize({'max_num_features': 90000}), 3072, None, 45.0, '/tmp/x')
    cfg2 = J._config_for(J.normalize({}), 3072, None, 45.0, '/tmp/x')
    check('keypoints: the cap is a job setting (density kept at 3072 px when raised)',
          (cfg.num_features, cfg2.num_features), (int(9000 * 3072 * 3072 / 1e6), 32000))


def test_kornia_catalogue():
    """The matchers on a synthetic pair shifted by (7, -4) px: every kornia
    matcher recovers it, and LightGlue gets matches for SIFT / DoG-HardNet
    (their (1, N, D) descriptors once made it return nothing)."""
    import automatch_engine as E
    img, img2 = _texture()
    cfg = E.PipelineConfig(num_features=600, use_amp=False, smnn_thresholds=[0.95])
    m = E.build_detector('sift', cfg)
    got = {mn: _shift_of(m._process_single_window(img, img2, 0, 0, 0, 0, dict(_META), mn,
                                                  0.95 if mn == 'smnn' else None, 0.0, 0.0))
           for mn in ['smnn', 'ada'] + E.GENERIC_MATCHERS}
    check('matchers: smnn / ada / mnn / snn / nn / fginn recover the shift',
          {k: (v[1:] if v else None) for k, v in got.items()}, {k: (-7, -4) for k in got})
    for det, params in (('sift', {}), ('dog', {})):
        m = E.build_detector(det, cfg, params)
        fname = os.path.join(E._default_hub_dir(), 'checkpoints', {
            'sift': 'sift_lightglue_v0-1_arxiv-pth', 'dog': 'doghardnet_v0-1_arxiv-pth'}[det])
        if det == 'dog' and not os.path.exists(os.path.join(E._default_hub_dir(), 'checkpoints',
                                                            'checkpoint_liberty_with_aug.pth')):
            print('SKIP  DoG-HardNet: HardNet weights not cached here')
            continue
        if not os.path.exists(fname):
            print(f'SKIP  {det} LightGlue: weights not cached here')
            continue
        rec = m._process_single_window(img, img2, 0, 0, 0, 0, dict(_META), 'lgm', None, 0.0, 0.0)
        res = _shift_of(rec)
        check(f'LightGlue: {det} gets matches and the shift', (res[0] > 50, res[1:]) if res else None,
              (True, (-7, -4)))
        m.unload_model()


def test_weights_check(tmp):
    """automatch_weights against a private weights folder: found / missing /
    truncated reported with folder and URL, nothing downloaded, nothing read
    in quick mode; --load reads; the HuggingFace lookup finds imcui files in
    other caches."""
    import types
    import torch as th
    import automatch_engine as E
    import automatch_imcui as IM
    import automatch_weights as W
    hub = os.path.join(tmp, 'wt_hub')
    ck = os.path.join(hub, 'checkpoints')
    os.makedirs(ck, exist_ok=True)
    th.save({'not': th.zeros(1)}, os.path.join(ck, 'depth-save.pth'))       # wrong content on purpose
    th.save({'x': th.zeros(1000)}, os.path.join(tmp, 'full.pth'))
    with open(os.path.join(tmp, 'full.pth'), 'rb') as f:
        head = f.read(200)
    with open(os.path.join(ck, 'disk_lightglue_v0-1_arxiv-pth'), 'wb') as f:
        f.write(head)                                                    # an interrupted download
    old_dir, default_hub, orig = th.hub.get_dir(), E._default_hub_dir, E._ORIG_LOAD_STATE_DICT
    calls = []

    def offline(url, *a, **k):
        calls.append(url)
        raise OSError('offline')
    try:
        th.hub.set_dir(hub)
        E._default_hub_dir = lambda: hub
        E._ORIG_LOAD_STATE_DICT = offline
        rep = W.check(detectors=['disk'], imcui=False, quiet=True)
        files = {f['file']: f for f in rep['detectors'][0]['files']}
        check('weights: found / missing / truncated',
              (files['depth-save.pth']['status'], files['epipolar-save.pth']['status'],
               files['disk_lightglue_v0-1_arxiv-pth']['status']), ('ok', 'MISSING', 'TRUNCATED'))
        check('weights: folder and URL reported',
              (files['depth-save.pth']['folder'] == ck, files['epipolar-save.pth']['source'].endswith(
                  'epipolar-save.pth'), files['epipolar-save.pth']['needed_by']), (True, True, ['disk_epipolar']))
        check('weights: quick check downloads nothing and reads nothing (the bad file passed)',
              (calls, [v['status'] for v in rep['detectors'][0]['variants']]), ([], ['missing', 'missing']))
        text = W.format_report(rep)
        check('weights: report says where to put the missing files',
              'epipolar-save.pth' in text and 'UNDER THE NAME SHOWN' in text and ck in text)
        rep = W.check(detectors=['keynet'], imcui=False, quiet=True)
        ori = {f['file']: f for f in rep['detectors'][0]['files']}.get('OriNet.pth', {})
        check('weights: OriNet needed only by the non-upright KeyNet variants',
              sorted(ori.get('needed_by', [])), ['keynet-aff0-up0', 'keynet-up0'])
        rep = W.check(job={'detectors': ['disk'], 'detector_params': {'disk': {'checkpoint': ['epipolar']}},
                           'matchers': {'disk': ['smnn']}}, imcui=False, quiet=True)
        check('weights: a job checks only what it runs (no LightGlue without lgm)',
              [f['file'] for f in rep['detectors'][0]['files']], ['epipolar-save.pth'])
        rep = W.check(detectors=['disk'], imcui=False, quiet=True, load=True)
        st = {v['variant']: v for v in rep['detectors'][0]['variants']}
        check('weights: --load reads the files (the wrong content is caught)',
              (st['disk_depth']['status'], 'extractor' in st['disk_depth']['error'],
               st['disk_epipolar']['status'], calls), ('error', True, 'missing', []))
        check('weights: tracing leaves nothing behind',
              (E.WEIGHTS_TRACE_HOOK, dict(E.FAILED_MODELS), E.MODEL_LABELS,
               th.nn.Module.load_state_dict.__name__), (None, {}, [], 'load_state_dict'))
    finally:
        th.hub.set_dir(old_dir)
        E._default_hub_dir = default_hub
        E._ORIG_LOAD_STATE_DICT = orig

    # HuggingFace: a file cached in the default HF cache is used although
    # HF_HOME points at the (empty) weights folder -- as for kornia's weights
    fake = types.ModuleType('huggingface_hub')
    fd = types.ModuleType('huggingface_hub.file_download')
    consts = types.ModuleType('huggingface_hub.constants')
    consts.HF_HUB_CACHE = os.path.join(tmp, 'wf', 'huggingface', 'hub')
    hf_calls = []

    def try_to_load_from_cache(repo_id, filename, cache_dir=None, revision=None, repo_type=None):
        p = os.path.join(cache_dir or '', repo_id.replace('/', '--'), filename)
        return p if os.path.isfile(p) else None

    def hf_hub_download(repo_id, filename, **kw):
        hf_calls.append(filename)
        raise OSError('offline')
    fake.try_to_load_from_cache, fake.hf_hub_download, fake.constants = try_to_load_from_cache, hf_hub_download, consts
    fd.hf_hub_download = hf_hub_download
    saved = {k: sys.modules.get(k) for k in ('huggingface_hub', 'huggingface_hub.file_download',
                                             'huggingface_hub.constants')}
    old_xdg, old_orig = os.environ.get('XDG_CACHE_HOME'), IM._ORIG_HF
    try:
        sys.modules.update({'huggingface_hub': fake, 'huggingface_hub.file_download': fd,
                            'huggingface_hub.constants': consts})
        os.environ['XDG_CACHE_HOME'] = os.path.join(tmp, 'xdg')
        target = os.path.join(tmp, 'xdg', 'huggingface', 'hub', 'Realcat--imcui_checkpoints', 'roma')
        os.makedirs(target, exist_ok=True)
        open(os.path.join(target, 'roma_outdoor.pth'), 'wb').write(b'x' * 10)
        IM._ORIG_HF = None
        check('weights: HF lookup installed', IM.install_hf_lookup(), True)
        got = fake.hf_hub_download('Realcat/imcui_checkpoints', 'roma/roma_outdoor.pth')
        check('weights: imcui file found in the default HuggingFace cache, no download',
              (got == os.path.join(target, 'roma_outdoor.pth'), hf_calls), (True, []))
        tr = W.Tracer()
        with tr.active():
            miss = fake.hf_hub_download('Realcat/imcui_checkpoints', 'dkm/dkm_outdoor.pth')
        check('weights: traced HF request, missing file answered with a stand-in',
              (tr.requests[-1]['kind'], tr.requests[-1]['status'], tr.requests[-1]['repo_file'],
               miss.startswith(W.STUB_PREFIX), hf_calls), ('hf', 'MISSING', 'dkm/dkm_outdoor.pth', True, []))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        if old_xdg is None:
            os.environ.pop('XDG_CACHE_HOME', None)
        else:
            os.environ['XDG_CACHE_HOME'] = old_xdg
        IM._ORIG_HF = old_orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e2e', action='store_true')
    ap.add_argument('--gui', action='store_true', help='also test the Configure… dialog (needs Qt)')
    ap.add_argument('--rival', default='')
    ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix='automatch_test_')
    try:
        test_refs(tmp)
        test_ref_hull_cache(tmp)
        test_refsubset(tmp)
        test_worker_cache_safety(tmp)
        test_pair_cache_fast(tmp)
        truthcheck_files_check(tmp)
        report_rival_style_check(tmp)
        loftr_variant_aliases_check(tmp)
        rival_stats_check(tmp)
        cloudfilter_share_check(tmp)
        rival_read_retry_check(tmp)
        test_rival_parity(a.rival)
        test_engine_helpers()
        test_nisar_h5(tmp)
        test_detector_params()
        test_distortion_helpers()
        test_weights_and_failfast(tmp)
        test_imcui_mock()
        test_weights_check(tmp)
        test_truth_helpers(tmp)
        test_channels_from_truth(tmp)
        test_max_error_from_truth(tmp)
        test_truth_per_band(tmp)
        test_server(tmp)
        test_gpuaas_args(tmp)
        test_version_skew_and_coarse(tmp)
        test_gpu_windows(tmp)
        test_gpu_queue(tmp)
        test_finish(tmp)
        test_report(tmp)
        test_interior_and_final(tmp)
        test_extract_bands(tmp)
        test_band_banding(tmp)
        test_consistent_points(tmp)
        test_cross_levels(tmp)
        cross_agree_levels_check(tmp)
        cross_batch_options_check(tmp)
        filter_resume_check(tmp)
        our_jobs_file_check(tmp)
        deleted_truth_check(tmp)
        neighbour_filter_check(tmp)
        cross_defaults_check(tmp)
        nisar_pol_refs_check(tmp)
        nisar_run_fixes_check(tmp)
        test_target(tmp)
        test_presets(tmp)
        test_jobs_312_317(tmp)
        test_jobs_318_323(tmp)
        test_coarse_outliers()
        test_partial_cover()
        test_shared_coarse(tmp)
        test_coarse_trend()
        test_cross_check(tmp)
        test_bench(tmp)
        test_cloud_mask(tmp)
        test_cloud_sweep(tmp)
        test_cloud_phys(tmp)
        test_ml_cloud_robust(tmp)
        test_tiraux(tmp)
        test_reflect_models(tmp)
        test_destripe(tmp)
        test_gpu_pinning(tmp)
        test_stretch()
        test_parallel_share(tmp)
        test_match_accuracy(tmp)
        test_subcells(tmp)
        test_accuracy_finished_job(tmp)
        test_auto_bands(tmp)
        test_kornia_versions(tmp)
        test_warmup_and_padding()
        test_sliced_matching()
        test_kornia_catalogue()
        if a.gui:
            test_gui_dialog()
            test_gui_queue()
            test_gui_cross()
            test_gui_cloud()
            test_gui_run(tmp)
        if a.e2e:
            test_e2e(tmp)
            test_e2e_variants(tmp)
            test_e2e_rerun(tmp)
            test_e2e_distortion(tmp)
            test_e2e_missing_weights(tmp)
            test_e2e_truth(tmp)
            test_e2e_cloudfilter(tmp)
            test_e2e_cloud(tmp)
            test_e2e_multigpu(tmp)
            test_pack(tmp)
    finally:
        if not a.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f'\n{len(FAILS)} failure(s)' + (': ' + ', '.join(FAILS) if FAILS else ''))
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
