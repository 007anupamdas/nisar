"""
Neighbour consistency: leave out the points of a finished job's point sets
whose offset disagrees with their neighbours'.

    python automatch_job.py neighbours <job folder | folder of jobs> [--jobs log\\OUR_JOBS.txt]
        [--from auto] [--neighbours 24] [--radius-km 10] [--k 3.5] [--floor-px 1.5]
        [--final-points 24] [--all-sets] [--truth-folder <folder here>] [--recompute]
        [--share-local V:\\ --share-server /maintenance/]

The cross-check keeps a point where several detectors agree within a cell;
a wrong match that several detectors share (a repeated pattern, a cloud
edge) passes that. Its neighbours tell it apart: the scene's error changes
smoothly (G1A: up to about 40 m per km), so each point is compared with a
robust plane through its nearest neighbours (--neighbours, within
--radius-km; the point itself left out) and left out when it lies more than
--k times their scatter from it, never for less than --floor-px pixels (the
cross-check's own tolerance, 1.5 px). Too few neighbours within the radius:
the point is kept (not judged). On a simulated scene (a point per 1.08 km,
40 m per km, 33 m noise, 3 % wrong) the defaults left out every point 250 m
or more off and 93 % of those 120-300 m off, and 0.6 % of the right ones.

Nothing is matched or read again: the point sets already in the job's
folder (--from auto: <job>/UNFILTERED when there, else the job folder; or
UNFILTERED, FILTERED, CLOUDMASKED, '.') are filtered into files beside them,

    RIVAL_CONSISTENT_<band>_<L>px_nb.csv (and _a<K>_nb, each with _detail)
    RIVAL_FINAL_<band>_<L>px_nb.csv      the final points picked again from
                                          the filtered consistent points
    NEIGHBOUR_LEVELS.csv                 per set: points before / after, left
                                          out, not judged, truth RMSE and
                                          points reached before / after
    <folder of jobs>/NEIGHBOUR_ALL.csv   every job's (rewritten after each job)

each set scored against the truth before and after the same way the
cross-check scores it (--truth-folder: a job whose own truth file is gone
takes its own from there). --all-sets: also RIVAL_CROSS, RIVAL_DENSE. A
folder done with the same settings is read back (NEIGHBOUR_SETTINGS.json),
unless --recompute.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
import warnings
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import automatch_native  # noqa: F401,E402  (rasterio's C++ runtime before pandas')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SETTINGS = 'NEIGHBOUR_SETTINGS.json'
LEVELS = 'NEIGHBOUR_LEVELS.csv'
SUFFIX = '_nb'
V = 1                                  # raise when what it writes changes: folders done before are redone
RAYLEIGH_MEDIAN = 1.1774               # median of |r| for a 2-D normal error of sigma 1 per axis
COLUMNS = ['job', 'sensor', 'from', 'channel', 'set', 'cell_px', 'agree_min', 'compared', 'points_before',
           'points_after', 'left_out', 'not_judged', 'truth_rmse_before_m', 'truth_rmse_after_m', 'truth_reached_before',
           'truth_reached_after', 'truth_total', 'file']


def _knn(xy: np.ndarray, k: int):
    """(distances, indices) of the k nearest points of each point (itself
    among them): scipy's KD-tree, else OpenCV's FLANN."""
    k = int(min(k, len(xy)))
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(xy).query(xy, k=k)
        return np.asarray(d).reshape(len(xy), k), np.asarray(i).reshape(len(xy), k)
    except ImportError:
        import cv2
        pts = (xy - xy.mean(0)).astype(np.float32)
        index = cv2.flann_Index(pts, dict(algorithm=1, trees=4))
        i, d2 = index.knnSearch(pts, k, params=dict(checks=256))
        return np.sqrt(np.maximum(d2.astype(float), 0.0)), i.astype(int)


def _planes(e, n, y, w):
    """Weighted least-squares planes y = a + b e + c n, one per row (rows of
    neighbours, weights w 0/1): (a, b, c); a is the plane at the point
    itself (e = n = 0). Collinear neighbours: the least-norm solution."""
    one = np.ones_like(e)
    A = np.stack([one, e, n], axis=2) * w[:, :, None]          # (m, k, 3)
    ata = np.einsum('mki,mkj->mij', A, A)
    aty = np.einsum('mki,mk->mi', A, y * w)
    return np.einsum('mij,mj->mi', np.linalg.pinv(ata), aty)


def neighbour_keep(E, N, dE, dN, neighbours: int = 24, radius_m: float = 10000.0, k: float = 3.5,
                   floor_m: float = 67.5, min_n: int = 6, chunk: int = 50000) -> Dict[str, np.ndarray]:
    """Per point: keep (bool), judged (bool: at least min_n neighbours within
    radius_m), residual_m (from the robust plane through its neighbours),
    limit_m (max(k x their scatter, floor_m)). The plane is fitted twice more
    without the neighbours that lie beyond the limit themselves."""
    E, N = np.asarray(E, float), np.asarray(N, float)
    dE, dN = np.asarray(dE, float), np.asarray(dN, float)
    m = len(E)
    out = {'keep': np.ones(m, bool), 'judged': np.zeros(m, bool), 'residual_m': np.full(m, np.nan),
           'limit_m': np.full(m, np.nan)}
    if m < min_n + 1:
        return out
    dist, idx = _knn(np.column_stack([E, N]), neighbours + 1)
    for a in range(0, m, chunk):                 # memory: a chunk of rows at a time
        b = min(m, a + chunk)
        d, ix = dist[a:b], idx[a:b]
        ok = (ix != np.arange(a, b)[:, None]) & np.isfinite(d) & (d <= radius_m) & (ix < m) & (ix >= 0)
        ixc = np.clip(ix, 0, m - 1)
        e = (E[ixc] - E[a:b, None]) / radius_m          # scaled: well conditioned
        n = (N[ixc] - N[a:b, None]) / radius_m
        yE, yN = dE[ixc], dN[ixc]
        w = ok.astype(float)
        lim = np.full(b - a, np.inf)
        for _ in range(3):
            cE, cN = _planes(e, n, yE, w), _planes(e, n, yN, w)
            r = np.hypot(yE - (cE[:, :1] + cE[:, 1:2] * e + cE[:, 2:3] * n),
                         yN - (cN[:, :1] + cN[:, 1:2] * e + cN[:, 2:3] * n))
            # the scatter from every neighbour (the median: a few wrong ones hardly move it), not only from
            # those kept, which would shrink it; and as a plane through them leaves them closer than they are
            rr = np.where(ok, r, np.nan)
            n_fit = np.maximum(w.sum(1), 4.0)
            with warnings.catch_warnings():          # a row without neighbours: no scatter (all kept)
                warnings.simplefilter('ignore', RuntimeWarning)
                sigma = np.nanmedian(rr, axis=1) / RAYLEIGH_MEDIAN * np.sqrt(n_fit / (n_fit - 3.0))
            lim = np.maximum(k * np.nan_to_num(sigma, nan=np.inf), floor_m)
            new = (ok & (r <= lim[:, None])).astype(float)
            enough = new.sum(1) >= min_n
            new[~enough] = w[~enough]                    # too few left: as they were
            if np.array_equal(new, w):
                break
            w = new
        res = np.hypot(dE[a:b] - cE[:, 0], dN[a:b] - cN[:, 0])
        judged = ok.sum(1) >= min_n
        out['judged'][a:b] = judged
        out['residual_m'][a:b] = np.where(judged, res, np.nan)
        out['limit_m'][a:b] = np.where(judged, lim, np.nan)
        out['keep'][a:b] = ~judged | (res <= lim)
    return out


def read_points(rival_csv: str) -> pd.DataFrame:
    """A RIVAL point set (its _detail.csv when there: the detector of each
    point, how many agree) as the cross-check's points: E, N, dE, dN (In -
    Ref in the working CRS), x1-map ... y2-map and the detail columns."""
    det = rival_csv[:-4] + '_detail.csv'
    df = pd.read_csv(det if os.path.exists(det) else rival_csv, encoding='utf-8-sig')
    df = df.rename(columns={'In_X': 'x1-map', 'In_Y': 'y1-map', 'Ref_X': 'x2-map', 'Ref_Y': 'y2-map'})
    df['E'], df['N'] = df['x1-map'].astype(float), df['y1-map'].astype(float)
    df['dE'], df['dN'] = df['E'] - df['x2-map'].astype(float), df['N'] - df['y2-map'].astype(float)
    return df


def _score(pts: pd.DataFrame, truth, per_point: bool) -> Dict:
    """The truth score of a set, as the cross-check scores it: by source file
    (consistent and final points), point by point (the agreeing levels)."""
    import automatch_truth as T
    if truth is None or not len(pts):
        return {}
    chip = [str(i) for i in range(len(pts))] if per_point or 'source_file' not in pts.columns \
        else pts['source_file'].astype(str)
    s, _ = T.score_config({'points': pts.assign(chip=chip)[['E', 'N', 'dE', 'dN', 'chip']]}, truth, 5000.0)
    return s


def _kind(name: str):
    """(set, channel, cell_px, agree_min) of a RIVAL file name; None for a file not filtered."""
    m = re.match(r'^RIVAL_CONSISTENT_(?P<ch>.+?)_(?P<L>\d+)px(?:_a(?P<K>\d+))?\.csv$', name)
    if m:
        return ('agree' if m.group('K') else 'consistent', m.group('ch'), int(m.group('L')),
                int(m.group('K')) if m.group('K') else None)
    m = re.match(r'^RIVAL_(?P<what>CROSS|DENSE)_(?P<ch>.+?)\.csv$', name)
    if m and not m.group('ch').endswith(('_detail', SUFFIX)):
        return (m.group('what').lower(), m.group('ch'), None, None)
    return None


def source_folder(job_dir: str, given: str = 'auto') -> str:
    """Where a job's point sets are: --from (auto: UNFILTERED when there, else the job folder)."""
    if given in ('', '.'):
        return job_dir
    if given == 'auto':
        u = os.path.join(job_dir, 'UNFILTERED')
        return u if os.path.isdir(u) else job_dir
    return os.path.join(job_dir, given)


def neighbours_job(job_dir: str, src: str = 'auto', neighbours: int = 24, radius_km: float = 10.0, k: float = 3.5,
                   floor_px: float = 1.5, final_points: Optional[int] = None, all_sets: bool = False,
                   recompute: bool = False) -> List[Dict]:
    """The neighbour filter on one finished job's point sets (module
    docstring); its NEIGHBOUR_LEVELS.csv rows."""
    import automatch_bench as B
    import automatch_cross as X
    import automatch_rival as R
    import automatch_truth as T
    name = os.path.basename(os.path.normpath(job_dir))
    T.restore_names(job_dir)
    folder = source_folder(job_dir, src)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f'{folder}: no such folder (--from)')
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(folder, 'RIVAL_*.csv')))
    files = [f for f in files if _kind(f) and (all_sets or _kind(f)[0] in ('consistent', 'agree'))]
    if not files:
        raise FileNotFoundError(f'{folder}: no consistent point sets (RIVAL_CONSISTENT_*.csv) to filter')
    res_m = float(T.job_resolution(job_dir) or 10.0)
    n_final = X._job_final_points(job_dir) if final_points is None else int(final_points)
    truth_csv = X.job_truth_csv(job_dir)
    want = {'v': V, 'neighbours': int(neighbours), 'radius_km': float(radius_km), 'k': float(k),
            'floor_px': float(floor_px), 'final_points': n_final, 'all_sets': bool(all_sets),
            'truth_csv': truth_csv or '', 'files': files}
    inputs = [os.path.join(folder, f) for f in files] + ([truth_csv] if truth_csv else [])
    if not recompute and X._reusable(folder, 'neighbours', want, LEVELS, inputs, SETTINGS):
        print(f'[Neighbours] {name}: read back from {os.path.relpath(os.path.join(folder, LEVELS), job_dir)} '
              f'(done before with the same settings; --recompute to do it again)', flush=True)
        return [dict(r, reused=True) for r in pd.read_csv(os.path.join(folder, LEVELS)).to_dict('records')]
    X._remember(folder, 'neighbours', None, SETTINGS)       # until it is done: a run cut off is done again
    crs = T.working_crs_of(job_dir)
    truth = T.truth_in_crs(T.load_truth(truth_csv), crs) if truth_csv else None
    try:
        with open(os.path.join(job_dir, 'job_used.json'), encoding='utf-8') as fh:
            job = json.load(fh)
    except (OSError, ValueError):
        job = {}
    where = os.path.relpath(folder, job_dir).replace('\\', '/')
    sensor = B.sensor_of(str(job.get('input_path') or ''), res_m)
    summary = {}
    sp = os.path.join(folder, 'CROSS_SUMMARY.csv')
    if os.path.exists(sp):
        try:
            summary = {str(r['channel']): r for r in pd.read_csv(sp).to_dict('records')}
        except Exception:
            summary = {}
    rows = []
    floor_m = float(floor_px) * res_m
    for f in files:
        kind, ch, L, K = _kind(f)
        pts = read_points(os.path.join(folder, f))
        nb = neighbour_keep(pts['E'], pts['N'], pts['dE'], pts['dN'], neighbours, 1000.0 * radius_km, k, floor_m)
        kept = pts[nb['keep']].copy()
        out = os.path.join(folder, f[:-4] + SUFFIX + '.csv')
        R.write_rival_csv(kept, crs, out, out[:-4] + '_detail.csv')
        per_point = kind == 'agree'
        b, a = _score(pts, truth, per_point), _score(kept, truth, per_point)
        cs = summary.get(ch, {})
        rows.append({'job': name, 'sensor': sensor, 'from': where, 'channel': ch, 'set': kind, 'cell_px': L,
                     'agree_min': K if kind == 'agree' else cs.get('min_agree'),
                     'compared': cs.get('agree_pool') if kind == 'agree' else cs.get('top_n'),
                     'points_before': len(pts), 'points_after': len(kept), 'left_out': int((~nb['keep']).sum()),
                     'not_judged': int((~nb['judged']).sum()), 'truth_rmse_before_m': b.get('truth_rmse_m'),
                     'truth_rmse_after_m': a.get('truth_rmse_m'), 'truth_reached_before': b.get('truth_reached'),
                     'truth_reached_after': a.get('truth_reached'), 'truth_total': b.get('truth_total'),
                     'file': os.path.basename(out)})
        r = rows[-1]
        if kind == 'consistent' and n_final > 0 and len(kept):  # the final points again, from what is left
            extent, covered, _ = X.scene_extent(job_dir, crs, kept)
            fin, tiles = X.final_grid(kept, extent, n_final, covered)
            fp = os.path.join(folder, f'RIVAL_FINAL_{ch}_{L}px{SUFFIX}.csv')
            R.write_rival_csv(fin, crs, fp, fp[:-4] + '_detail.csv')
            tiles.to_csv(os.path.join(folder, f'FINAL_TILES_{ch}_{L}px{SUFFIX}.csv'), index=False)
            old = os.path.join(folder, f'RIVAL_FINAL_{ch}_{L}px.csv')
            before = read_points(old) if os.path.exists(old) else pts.iloc[0:0]
            b, a = _score(before, truth, False), _score(fin, truth, False)
            rows.append({'job': name, 'sensor': sensor, 'from': where, 'channel': ch, 'set': 'final', 'cell_px': L,
                         'agree_min': cs.get('min_agree'), 'compared': cs.get('top_n'),
                         'points_before': len(before), 'points_after': len(fin), 'left_out': None,
                         'not_judged': None, 'truth_rmse_before_m': b.get('truth_rmse_m'),
                         'truth_rmse_after_m': a.get('truth_rmse_m'), 'truth_reached_before': b.get('truth_reached'),
                         'truth_reached_after': a.get('truth_reached'), 'truth_total': a.get('truth_total'),
                         'file': os.path.basename(fp)})
        print(f"[Neighbours] {name} {f}: {r['left_out']} of {r['points_before']} left out"
              f" ({r['not_judged']} not judged: too few neighbours)"
              + (f"; truth RMSE {r['truth_rmse_before_m']:.0f} -> {r['truth_rmse_after_m']:.0f} m"
                 if r['truth_rmse_before_m'] is not None and r['truth_rmse_after_m'] is not None else ''),
              flush=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(os.path.join(folder, LEVELS), index=False)
    X._remember(folder, 'neighbours', want, SETTINGS)
    return rows


def batch(folder: str, jobs: str = '', src: str = 'auto', **kw) -> pd.DataFrame:
    """neighbours_job for one job folder, or each finished job under folder
    (only the jobs listed: --jobs, e.g. log/OUR_JOBS.txt); every job's rows
    in NEIGHBOUR_ALL.csv there, rewritten after each job."""
    import automatch_cross as X
    if os.path.exists(os.path.join(folder, 'job_used.json')):
        return pd.DataFrame(neighbours_job(folder, src, **kw))
    found, skipped = X.find_jobs(folder, X.parse_jobs(jobs))
    for n, why in sorted(skipped.items()):
        print(f'[Neighbours] {n}: not done ({why})', flush=True)
    all_path = os.path.join(folder, 'NEIGHBOUR_ALL.csv')
    rows: List[Dict] = []
    t0 = time.time()
    for i, d in enumerate(found, 1):
        name = os.path.basename(os.path.normpath(d))
        print(f'[Neighbours] ===== {i}/{len(found)} {name}', flush=True)
        try:
            rows += neighbours_job(d, src, **kw)
        except Exception as e:
            print(f'[Neighbours] {name}: skipped ({type(e).__name__}: {e})', flush=True)
            rows.append({'job': name, 'file': f'error: {type(e).__name__}: {e}'})
        pd.DataFrame(rows).reindex(columns=COLUMNS + ['reused']).to_csv(all_path, index=False)
    print(f'[Neighbours] {len(found)} job(s) in {time.time() - t0:.0f} s; {os.path.basename(all_path)} in {folder}',
          flush=True)
    return pd.DataFrame(rows)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Leave out the points of finished jobs\' point sets whose offset '
                                             'disagrees with their neighbours\' (nothing matched again)')
    ap.add_argument('folder', help='a job output folder, or a folder of them')
    ap.add_argument('--jobs', default='', help="only these job numbers, e.g. '335-366, 370', or a text file of "
                                               "them (log\\OUR_JOBS.txt): the others in the folder are not opened")
    ap.add_argument('--from', dest='src', default='auto',
                    help="the job's subfolder with the point sets: auto (UNFILTERED when there, else the job "
                         "folder), UNFILTERED, FILTERED, CLOUDMASKED, or . (the job folder)")
    ap.add_argument('--neighbours', type=int, default=24, help='nearest points each point is compared with')
    ap.add_argument('--radius-km', type=float, default=10.0, help='only neighbours this close count')
    ap.add_argument('--k', type=float, default=3.5, help='left out beyond k x the neighbours\' scatter')
    ap.add_argument('--floor-px', type=float, default=1.5, help='never left out for less than this (pixels)')
    ap.add_argument('--final-points', type=int, default=None,
                    help="final points picked again from each filtered consistent set (default the job's, else 24; "
                         "0: none)")
    ap.add_argument('--all-sets', action='store_true', help='also RIVAL_CROSS and RIVAL_DENSE')
    ap.add_argument('--truth-folder', default='', help="a folder of truth files here: a job whose own truth file is "
                                                       "gone (or that names none) takes its own from it")
    ap.add_argument('--recompute', action='store_true', help='do every job again (default: read back when done '
                                                             'before with the same settings)')
    ap.add_argument('--share-local', default='', help="where the server's share is mounted here, e.g. V:\\")
    ap.add_argument('--share-server', default='', help='the same share on the server, e.g. /maintenance/')
    a = ap.parse_args(argv)
    import automatch_cross as X
    X.SHARE = (a.share_local, a.share_server)
    X.TRUTH_FOLDER = a.truth_folder
    batch(a.folder, a.jobs, a.src, neighbours=a.neighbours, radius_km=a.radius_km, k=a.k, floor_px=a.floor_px,
          final_points=a.final_points, all_sets=a.all_sets, recompute=a.recompute)
    return 0


if __name__ == '__main__':
    sys.exit(main())
