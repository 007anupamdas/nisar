#!/usr/bin/env python3
"""
automatch_rival -- write automatch results as CSV files DPQED_rival.py loads.

The file is byte-for-byte the layout of RIVAL's own 'Export CSV':

    In_X, In_Y, Ref_X, Ref_Y, DX_Err, DY_Err, Row, In_Lon, In_Lat, Ref_Lon, Ref_Lat

In_* is the image being assessed (G1A / NISAR), Ref_* the reference, both in
the working CRS (the input's projected CRS, or the UTM zone of its centre when
it is in lon/lat -- the same rule RIVAL applies). DX/DY = Ref - In in metres,
as RIVAL writes them now (the mission team's sign: how far and which way the
reference lies from where the input put the feature), in RIVAL's error frame:
on the input's own grid when it is projected, on the ground (true east /
north on WGS84, automatch_refs.ground_offset) when it is in lon/lat
(automatch_truth.error_frame_of). RIVAL's 'Load CSV' reads In_X/In_Y/Ref_X/
Ref_Y by name and recomputes the errors, RMSE and CE90 itself; its
consolidator takes DX/DY as written. Rows are written with RIVAL's csv_record
and the summary uses RIVAL's accuracy_stats (CE90: the 90th percentile of the
radial errors), both ported verbatim in automatch_refs.

A second '<name>_detail.csv' carries the same eleven columns followed by
provenance (detector, matcher, RANSAC setting, pair, chip) for analysis.
"""

import csv
import math
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import automatch_refs as refs

RIVAL_HEADER = ["In_X", "In_Y", "Ref_X", "Ref_Y", "DX_Err", "DY_Err",
                "Row", "In_Lon", "In_Lat", "Ref_Lon", "Ref_Lat"]
DETAIL_EXTRA = ["channel", "reference", "detector", "matcher", "match_parameter",
                "ransac_method", "ransac_threshold", "ransac_confidence",
                "pair_id", "scan", "pix", "source_file", "n_agree", "agree_spread_m", "off_agreed_m"]


def _parse(name: str) -> Optional[Dict]:
    import automatch_engine as E
    return E.MatchStatistics._parse_filename(name)


# A post-hoc point filter (automatch_cloudfilter): f(E, N) -> bool array of the
# matches to keep, by their input-image position; None keeps every match.
POINT_MASK = None


def apply_point_mask(df: pd.DataFrame, xcol: str = 'x1-map', ycol: str = 'y1-map') -> pd.DataFrame:
    """df without the matches POINT_MASK rejects (all of df when unset)."""
    if POINT_MASK is None or df.empty or xcol not in df.columns:
        return df
    keep = POINT_MASK(df[xcol].to_numpy(float), df[ycol].to_numpy(float))
    return df[keep]


def read_csv_retry(path: str, tries: int = 3, wait_s: float = 1.0, **kw) -> pd.DataFrame:
    """pd.read_csv, read again after a short wait when the read fails part-way
    (a file on a network share: 'Calling read(nbytes) on source failed')."""
    import time
    last: Optional[Exception] = None
    for k in range(max(1, tries)):
        try:
            return pd.read_csv(path, **kw)
        except pd.errors.EmptyDataError:
            raise
        except (OSError, pd.errors.ParserError) as e:
            last = e
            time.sleep(wait_s * (k + 1))
    raise last


UNREADABLE: List[str] = []      # match files left out because they could not be read (this process)


def collect_points(filtered_dir: str, filenames: List[str]) -> pd.DataFrame:
    """Inlier correspondences of the given filtered CSVs, with provenance."""
    # read the files, then filter, mask and label all their rows at once (a
    # job of 300+ configurations x 300+ chips reads 100 000 files: the per-file
    # work was what took the time)
    frames, names = [], []
    for name in filenames:
        try:
            df = read_csv_retry(os.path.join(filtered_dir, name))
        except pd.errors.EmptyDataError:
            continue
        except (OSError, pd.errors.ParserError) as e:
            UNREADABLE.append(os.path.join(filtered_dir, name))
            print(f'[Rival] {name}: not readable after 3 tries, left out ({type(e).__name__}: {e})', flush=True)
            continue
        if df.empty:
            continue
        frames.append(df)
        names.append(name)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out['source_file'] = np.repeat(np.asarray(names, dtype=object), [len(f) for f in frames])
    if 'inliers' in out.columns:
        inl = out['inliers']
        keep = inl.astype(bool) if inl.dtype == bool else inl.astype(str).str.lower().str.contains('true')
        out = out[keep.to_numpy()]
    out = apply_point_mask(out)
    if out.empty:
        return pd.DataFrame()
    meta = []
    for name in set(out['source_file']):
        p = _parse(name) or {}
        meta.append({'source_file': name, 'detector': p.get('detector'), 'matcher': p.get('match_method'),
                     'match_parameter': p.get('match_parameter'), 'ransac_method': p.get('ransac_method'),
                     'ransac_threshold': p.get('ransac_threshold'), 'ransac_confidence': p.get('ransac_confidence'),
                     'pair_id': p.get('pair_id'), 'scan': p.get('scan'), 'pix': p.get('pix'),
                     'channel': p.get('nisar_pol'), 'reference': p.get('s1_ref_tag')})
    out = out.drop(columns=[c for c in meta[0] if c != 'source_file' and c in out.columns]).merge(
        pd.DataFrame(meta), on='source_file', how='left')
    # The same correspondence can survive in several windows' RANSAC sets.
    return out.drop_duplicates(subset=['x1-map', 'y1-map', 'x2-map', 'y2-map'])


def parallel_share(filtered_dir: str) -> Dict[str, Dict]:
    """How parallel the match lines are, per matcher pass of one detector run:
    in each window, the share of its matches whose displacement lies within
    the RANSAC threshold of the window's median displacement. Good matches
    all move the same way (parallel lines in a match image); bad ones point
    anywhere. {matcher label: {'parallel_share': share over all matches,
    'windows_parallel': share of windows where most are parallel,
    'matches': n}}. Each window is counted once, whatever the RANSAC
    variants."""
    import glob as _glob
    import automatch_engine as E
    import numpy as np
    out: Dict[str, Dict] = {}
    seen = set()
    acc: Dict[str, list] = {}
    for path in sorted(_glob.glob(os.path.join(filtered_dir, '*.csv'))):
        p = E.MatchStatistics._parse_filename(os.path.basename(path)) or {}
        if not p:
            continue
        m, prm = str(p.get('match_method')), p.get('match_parameter')
        lab = f'smnn{float(prm):g}' if m == 'smnn' and prm not in (None, '') and str(prm) != 'nan' else m
        win = (lab, p.get('pair_id'), p.get('scan'), p.get('pix'))
        if win in seen:
            continue
        seen.add(win)
        try:
            df = pd.read_csv(path, usecols=['x1-map', 'y1-map', 'x2-map', 'y2-map', 'threshold'])
        except Exception:
            continue
        if len(df) < 3:
            continue
        de = (df['x1-map'] - df['x2-map']).to_numpy()
        dn = (df['y1-map'] - df['y2-map']).to_numpy()
        tol = float(df['threshold'].max()) if df['threshold'].notna().any() else 0.0
        if tol <= 0:
            continue
        ok = np.hypot(de - np.median(de), dn - np.median(dn)) <= tol
        acc.setdefault(lab, []).append((int(ok.sum()), len(ok)))
    for lab, v in acc.items():
        good, tot = sum(a for a, _ in v), sum(b for _, b in v)
        out[lab] = {'parallel_share': round(good / max(tot, 1), 3),
                    'windows_parallel': round(sum(1 for a, b in v if a >= 0.5 * b) / len(v), 3), 'matches': tot}
    return out


def thin_per_chip(df: pd.DataFrame, max_per_chip: int, seed: int = 0) -> pd.DataFrame:
    """At most max_per_chip points per chip, spread over the chip: points are
    binned on a grid and taken one per cell in turn. 0 keeps everything."""
    if max_per_chip <= 0 or df.empty:
        return df
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby('source_file', sort=False):
        if len(g) <= max_per_chip:
            keep.append(g)
            continue
        k = max(1, int(math.ceil(math.sqrt(max_per_chip))))
        x, y = g['x1-map'].to_numpy(), g['y1-map'].to_numpy()
        cx = np.minimum(((x - x.min()) / max(np.ptp(x), 1e-9) * k).astype(int), k - 1)
        cy = np.minimum(((y - y.min()) / max(np.ptp(y), 1e-9) * k).astype(int), k - 1)
        cell = cy * k + cx
        order = rng.permutation(len(g))
        rank = np.empty(len(g), int)
        seen: Dict[int, int] = {}
        for i in order:
            rank[i] = seen.get(cell[i], 0)
            seen[cell[i]] = rank[i] + 1
        pick = np.lexsort((order, rank))[:max_per_chip]
        keep.append(g.iloc[np.sort(pick)])
    return pd.concat(keep, ignore_index=True)


def ground_errors(in_lon, in_lat, ref_lon, ref_lat):
    """Ref - In as (east, north) metres on the ground for arrays: RIVAL's error
    in its 'ground' frame (automatch_refs.ground_offset, turned to Ref - In),
    the geodesic on WGS84 with its azimuth at the reference. pyproj's geodesic
    agrees with RIVAL's Vincenty to well under a millimetre."""
    from pyproj import Geod
    az, _, dist = Geod(ellps='WGS84').inv(np.asarray(ref_lon, float), np.asarray(ref_lat, float),
                                           np.asarray(in_lon, float), np.asarray(in_lat, float))
    a = np.radians(az)
    return -np.asarray(dist) * np.sin(a), -np.asarray(dist) * np.cos(a)


def errors_ref_minus_in(ix, iy, rx, ry, in_ll=None, ref_ll=None, frame: str = 'grid'):
    """(dx, dy) arrays, Ref - In, in RIVAL's frame: 'ground' from the lon/lat
    (in_ll / ref_ll: (lon array, lat array)), where every point has them;
    otherwise 'grid', Ref - In on the working CRS."""
    ix, iy, rx, ry = (np.asarray(v, float) for v in (ix, iy, rx, ry))
    if frame == 'ground' and in_ll is not None and ref_ll is not None:
        lo, la = (np.asarray(v, float) for v in in_ll)
        rlo, rla = (np.asarray(v, float) for v in ref_ll)
        if len(lo) and np.isfinite(lo).all() and np.isfinite(la).all() and np.isfinite(rlo).all() \
                and np.isfinite(rla).all():
            return ground_errors(lo, la, rlo, rla)
    return rx - ix, ry - iy


def _lonlat_arrays(working_crs: str, x, y):
    """(lon, lat) arrays of working-CRS x / y, or None when they cannot be had."""
    try:
        from pyproj import CRS, Transformer
        crs = CRS.from_user_input(working_crs)
        if crs.is_geographic:
            return np.asarray(x, float), np.asarray(y, float)
        tr = Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
        lo, la = tr.transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(lo, float), np.asarray(la, float)
    except Exception as e:
        print(f'[RIVAL] lon/lat columns left blank: {e}')
        return None


def write_rival_csv(points: pd.DataFrame, working_crs: str, path: str,
                    detail_path: Optional[str] = None, frame: Optional[str] = None) -> Dict:
    """Write RIVAL's CSV (and optionally the detail CSV). Returns the stats.
    frame: 'grid' / 'ground' for DX/DY (default: the job's, from the folder
    the file goes to, automatch_truth.error_frame_of)."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    if frame is None:
        try:
            import automatch_truth as _T
            frame = _T.error_frame_of(path)
        except Exception:
            frame = 'grid'
    rows, detail_rows = [], []
    cols = {c: points[c].to_numpy(float) for c in ('x1-map', 'y1-map', 'x2-map', 'y2-map')}
    ill = _lonlat_arrays(working_crs, cols['x1-map'], cols['y1-map']) if len(points) else None
    rll = _lonlat_arrays(working_crs, cols['x2-map'], cols['y2-map']) if len(points) else None
    ex, ey = errors_ref_minus_in(cols['x1-map'], cols['y1-map'], cols['x2-map'], cols['y2-map'], ill, rll, frame)
    dx, dy = [float(v) for v in ex], [float(v) for v in ey]
    for i in range(len(points)):
        ix, iy = float(cols['x1-map'][i]), float(cols['y1-map'][i])
        rx, ry = float(cols['x2-map'][i]), float(cols['y2-map'][i])
        cells = [f'{ix:.3f}', f'{iy:.3f}', f'{rx:.3f}', f'{ry:.3f}',
                 f'{dx[i]:.3f}', f'{dy[i]:.3f}']
        rec = refs.csv_record(i + 1, cells, (float(ill[0][i]), float(ill[1][i])) if ill is not None else None,
                              (float(rll[0][i]), float(rll[1][i])) if rll is not None else None)
        rows.append(rec)
        if detail_path:
            src = points.iloc[i]
            detail_rows.append(rec + [src.get(c, '') for c in DETAIL_EXTRA])

    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(RIVAL_HEADER)
        w.writerows(rows)
    if detail_path:
        with open(detail_path, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(RIVAL_HEADER + DETAIL_EXTRA)
            w.writerows(detail_rows)
    return summarize(dx, dy)


def summarize(dx: List[float], dy: List[float]) -> Dict:
    """RIVAL's statistics of errors (Ref - In): RMSE about zero, CE90 the 90th
    percentile of the radial errors (ce90_nssda the circular-normal formula),
    mean, median, sample std."""
    st = refs.accuracy_stats(list(dx), list(dy))
    out = {'n': st['n'], 'rmse_x': st['rmse_x'], 'rmse_y': st['rmse_y'],
           'ce90': st['ce90'], 'ce90_nssda': st.get('ce90_nssda'), 'ce90_circular': st['circular']}
    if dx:
        a, b = np.asarray(dx), np.asarray(dy)
        dof = 1 if len(a) > 1 else 0
        out.update({'mean_dx': float(a.mean()), 'mean_dy': float(b.mean()),
                    'median_dx': float(np.median(a)), 'median_dy': float(np.median(b)),
                    'std_dx': float(a.std(ddof=dof)), 'std_dy': float(b.std(ddof=dof))})
    return out


def distortion_summary(ix, iy, rx, ry) -> Dict:
    """How the error varies across the scene, from In/Ref point pairs.

    The error (In - Ref) is fitted as an affine function of position:
    translation at the points' centroid, rotation, scale per axis and shear
    (all small), plus the RMS left over -- the distortion that no affine
    correction removes. Range of the raw errors is reported too."""
    ix, iy, rx, ry = (np.asarray(v, float) for v in (ix, iy, rx, ry))
    n = len(ix)
    if n < 6:
        return {}
    dx, dy = ix - rx, iy - ry
    mx, my = rx.mean(), ry.mean()
    A = np.column_stack([np.ones(n), rx - mx, ry - my])
    a, *_ = np.linalg.lstsq(A, dx, rcond=None)
    b, *_ = np.linalg.lstsq(A, dy, rcond=None)
    rxs, rys = dx - A @ a, dy - A @ b
    return {
        'dE_min_m': float(dx.min()), 'dE_max_m': float(dx.max()),
        'dN_min_m': float(dy.min()), 'dN_max_m': float(dy.max()),
        'affine_dE_m': float(a[0]), 'affine_dN_m': float(b[0]),
        'affine_rot_deg': float(np.degrees((b[1] - a[2]) / 2.0)),
        'affine_scale_E_ppm': float(a[1] * 1e6), 'affine_scale_N_ppm': float(b[2] * 1e6),
        'affine_shear_ppm': float((a[2] + b[1]) / 2.0 * 1e6),
        'affine_resid_rmse_m': float(np.sqrt(np.mean(rxs ** 2 + rys ** 2))),
    }


def _fallback_files(filtered_dir: str, stats_dir: str) -> List[str]:
    """No consensus: the configuration with the most inliers, all its chips."""
    summ = os.path.join(stats_dir, 'SUMMARY_ALL.csv')
    if not os.path.exists(summ):
        return []
    df = pd.read_csv(summ)
    if df.empty:
        return []
    keys = ['detector', 'disk_mode', 'det_wt', 'desc_wt', 'match_method', 'match_parameter',
            'ransac_method', 'ransac_threshold', 'ransac_confidence']
    keys = [k for k in keys if k in df.columns]
    df['_key'] = df[keys].astype(str).agg('|'.join, axis=1)
    best = df.groupby('_key')['num_inliers'].sum().idxmax()
    return df.loc[df['_key'] == best, 'filename'].tolist()


def export_run(record: Dict, working_crs: str, out_dir: str, scene_name: str,
               max_per_chip: int = 200, seed: int = 0) -> Optional[Dict]:
    """RIVAL CSV for one (channel, detector) run record from the engine.

    Uses the chips of the consensus-best configuration; when consensus found
    none, falls back to the configuration with the most inliers and marks the
    result 'unvalidated'."""
    if record.get('status') not in ('ok', 'no-consensus'):
        return None
    filtered = record.get('filtered_dir')
    if not filtered or not os.path.isdir(filtered):
        return None
    validated = True
    files: List[str] = []
    manifest = record.get('best_chip_manifest_csv')
    if manifest and os.path.exists(manifest):
        files = pd.read_csv(manifest)['filename'].tolist()
    if not files:
        files = _fallback_files(filtered, record.get('statistics_dir', ''))
        validated = False
    if not files:
        return None

    pts = collect_points(filtered, files)
    if pts.empty:
        return None
    n_all = len(pts)
    stats_all = summarize((pts['x2-map'] - pts['x1-map']).tolist(),      # Ref - In, on the working grid
                          (pts['y2-map'] - pts['y1-map']).tolist())
    distortion = distortion_summary(pts['x1-map'], pts['y1-map'], pts['x2-map'], pts['y2-map'])
    pts = thin_per_chip(pts, max_per_chip, seed)

    first = pts.iloc[0]
    cfg = f"{first['matcher']}" + (f"{first['match_parameter']}" if pd.notna(first['match_parameter']) else '')
    base = (f"RIVAL_{scene_name}_{record['nisar_pol']}_to{record['s1_ref_tag']}_"
            f"{record['detector_tag']}_{cfg}_r{first['ransac_threshold']:g}")
    path = os.path.join(out_dir, base + '.csv')
    detail = os.path.join(out_dir, base + '_detail.csv')
    stats = write_rival_csv(pts, working_crs, path, detail)
    return {'rival_csv': path, 'detail_csv': detail, 'validated': validated,
            'n_inliers_all': n_all, 'stats_all': stats_all, 'distortion': distortion,
            'n_chips': int(pts['source_file'].nunique()), **stats,
            'detector': record['detector_tag'], 'channel': record['nisar_pol'],
            'reference': record['s1_ref_tag'], 'matcher_config': cfg,
            'ransac_threshold': float(first['ransac_threshold'])}


def read_rival_csv(path: str) -> pd.DataFrame:
    """Read the file the way DPQED_rival.load_csv_smart does (by name)."""
    mapping = {'ix': ['In X', 'In_X', 'x1-map'], 'iy': ['In Y', 'In_Y', 'y1-map'],
               'rx': ['Ref X', 'Ref_X', 'x2-map'], 'ry': ['Ref Y', 'Ref_Y', 'y2-map']}
    out = []
    with open(path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            out.append({k: float(next((row[c] for c in mapping[k] if c in row), '0.000'))
                        for k in mapping})
    return pd.DataFrame(out)
