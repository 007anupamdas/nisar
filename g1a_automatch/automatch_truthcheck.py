"""
Compare finished runs with a truth file, without running them again.

A run made without a truth file (e.g. the run window's auto mode) is scored
afterwards: rerunning it with the truth file would process it again, because
the truth file also sets the job (window size from its largest error, the
search range, the band), so the results would not be the same ones.

For each run folder (a folder with job_used.json; given a parent, e.g. the
run window's output with auto_top3_agree2/, auto_top5_agree3/, ... or
fastest/, fast/, ..., every run folder in it):
  - TRUTH_RANKING.csv etc.: every detector + matcher against the truth
  - KEYPOINT_TEST.png / THRESHOLD_TEST.png (and .csv): a keypoint or threshold
    test run, drawn now that there is truth
    (automatch_truth.compare; the run's own matches, nothing matched again);
  - each final point set the run made (RIVAL_FINAL_*, its rigid variant,
    RIVAL_BEST_FINAL_*, RIVAL_CONSISTENT_*) scored at the truth points: truth
    RMSE and how many truth points it reaches;
  - REPORT/ with the manual points' row (automatch_report).
TRUTH_CHECK.csv in the folder given: one row per run and point set, and
TRUTH_CHECK.png: the point sets' truth RMSE per run.

    python automatch_job.py truthcheck <run folder | folder of runs> --truth pts.csv [--redo-final]

Point files from any tool (RIVAL's CSV layout: In_Lon/In_Lat/Ref_Lon/Ref_Lat,
or In_X/In_Y/Ref_X/Ref_Y with --crs), e.g. another team's result beside ours,
scored alike against one truth file:

    python automatch_job.py truthcheck theirs.csv RIVAL_FINAL_band4_96px.csv --truth pts.csv [--out folder]

  -> TRUTH_CHECK_FILES.png: per file its error at the truth points (truth
     RMSE, how many it reaches, its bias), the error at each truth point, and
     its estimate there beside the truth's; TRUTH_CHECK_FILES.csv /
     TRUTH_CHECK_POINTS.csv the numbers. Every file is scored the same way
     (each point its own measurement), so the files compare with each other;
     a job's own logs score its points per detector and can differ a little.

--redo-final (an updated truth file): the final points are picked again from
the saved matches with the new ranking (redo_final), before everything is
scored; nothing is matched again.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Dict, List, Optional, Tuple


def run_folders(folder: str) -> List[str]:
    """folder itself when it is a run, else the runs in it (one level, then
    two); a run whose files were renamed to be copied (job_used_1706.json ...)
    gets the usual names back first (automatch_truth.restore_names)."""
    import automatch_truth as T

    def runs(pat):
        dirs = sorted({os.path.dirname(p) for n in ('job_used.json', 'job_used_*.json')
                       for p in glob.glob(os.path.join(folder, pat, n))})
        for d in dirs:
            T.restore_names(d)
        return [d for d in dirs if os.path.exists(os.path.join(d, 'job_used.json'))]
    here = runs('')
    if here:
        return [os.path.normpath(folder)] if os.path.normpath(here[0]) == os.path.normpath(folder) else here
    for pat in ('*', os.path.join('*', '*')):
        found = runs(pat)
        if found:
            return found
    return []


def point_sets(run: str) -> List[str]:
    """The final point sets a run wrote (not the _detail files)."""
    pats = ('RIVAL_FINAL_*.csv', 'RIVAL_BEST_FINAL_*.csv', 'RIVAL_CONSISTENT_*.csv')
    out = []
    for p in pats:
        out += [f for f in sorted(glob.glob(os.path.join(run, p))) if not f.endswith('_detail.csv')]
    return out


def score_file(path: str, truth, radius_m: float) -> Dict:
    import automatch_rival as R
    import automatch_truth as T
    p = R.read_rival_csv(path)
    if p.empty:
        return {'points': 0}
    pts = p.assign(E=p['ix'], N=p['iy'], dE=p['ix'] - p['rx'], dN=p['iy'] - p['ry'], chip=os.path.basename(path))
    s, _ = T.score_config({'points': pts[['E', 'N', 'dE', 'dN', 'chip']]}, truth, radius_m)
    return {'points': len(p), 'truth_rmse_m': s.get('truth_rmse_m'), 'truth_reached': s.get('truth_reached'),
            'truth_total': s.get('truth_total')}


def redo_final(run: str, truth_csv: str, res: Dict, crs: str) -> List[str]:
    """The final points again with this truth, from the saved matches (nothing
    matched again): RIVAL_BEST follows the new ranking, the cross-check picks its
    top methods by it and writes the consistent points, the final and rigid
    picks again, then RIVAL_BEST_FINAL. The job's settings (top N, agreeing,
    levels, refined points) are kept; job_used.json then names this truth file
    (the one before is kept as job_used_before_truth.json)."""
    import json
    import shutil
    import automatch_cross as X
    import automatch_job as J
    jp = os.path.join(run, 'job_used.json')
    with open(jp, encoding='utf-8') as f:
        job = json.load(f)
    if os.path.abspath(str(job.get('truth_csv') or '')) != os.path.abspath(truth_csv):
        keep = os.path.join(run, 'job_used_before_truth.json')
        if not os.path.exists(keep):
            shutil.copyfile(jp, keep)
        job['truth_csv'] = truth_csv
        with open(jp, 'w', encoding='utf-8') as f:
            json.dump(job, f, indent=2)
    done = J.refresh_after_compare(run, res)
    top = int(job.get('cross_top_n') or 10)
    if top >= 2:
        X.run(run, top, int(job.get('cross_min_agree') or 0), float(job.get('cross_cell_km') or 25.0),
              truth_csv=truth_csv, working_crs=crs, keep=int(job.get('cross_keep_per_cell') or 3),
              max_points=int(500 if job.get('cross_max_points') is None else job['cross_max_points']),
              final_points=int(job.get('final_points') or 0), quiet=True)
        done += X.best_finals(run, crs, int(job.get('final_points') or 0))
    print(f'[TruthCheck] {os.path.basename(os.path.normpath(run))}: final points picked again with '
          f'{os.path.basename(truth_csv)} (top {top} by it; nothing matched again)', flush=True)
    return done


def check_run(run: str, truth_csv: str, radius_m: float = 5000.0, refinal: bool = False) -> List[Dict]:
    import automatch_truth as T
    T.restore_names(run)
    name = os.path.basename(os.path.normpath(run))
    crs = T.working_crs_of(run)
    if not crs:
        raise ValueError(f'{name}: working CRS unknown (no job_used.json / matches)')
    res = T.compare(run, truth_csv, radius_m, 'consensus', crs, write=True, quiet=True, rebuild=False)
    try:                                         # which truth file this run was last compared with
        with open(os.path.join(run, 'TRUTH_SOURCE.txt'), 'w', encoding='utf-8') as f:
            f.write(os.path.abspath(truth_csv) + '\n')
    except OSError:
        pass
    if refinal:
        redo_final(run, truth_csv, res, crs)
    rows = []
    rk = res.get('ranking')
    if rk is not None and len(rk):
        b = rk.sort_values('rank').iloc[0]
        rows.append({'run': name, 'set': f"best single: {b['detector']} + {b['matcher']}",
                     'truth_rmse_m': float(b['truth_rmse_m']), 'truth_reached': int(b['truth_reached']),
                     'truth_total': int(b['truth_total'])})
    import re
    truths: Dict[str, object] = {}
    for f in point_sets(run):
        try:
            m = re.search(r'_(band\d+)(?:_|\.|$)', os.path.basename(f))
            tc = T.truth_for_channel(truth_csv, m.group(1)) if m else truth_csv   # per band: its own file
            if tc not in truths:
                truths[tc] = T.truth_in_crs(T.load_truth(tc), crs)
            rows.append({'run': name, 'set': os.path.basename(f)[:-4], 'truth_file': os.path.basename(tc),
                         **score_file(f, truths[tc], radius_m)})
        except Exception as e:
            print(f'[TruthCheck] {name}: {os.path.basename(f)} not scored ({type(e).__name__}: {e})')
    try:                                         # the methods close to the manual points, detector by detector
        import automatch_detplots as DP
        DP.run(run, truth_csv, quiet=True)
    except Exception as e:
        print(f'[TruthCheck] {name}: detector plots not drawn ({type(e).__name__}: {e})')
    try:
        keypoint_plot(run)
    except Exception as e:
        print(f'[TruthCheck] {name}: keypoint test plot not drawn ({type(e).__name__}: {e})')
    try:                                         # a threshold test run without truth: its plot now
        threshold_plot(run)
    except Exception as e:
        print(f'[TruthCheck] {name}: threshold test plot not drawn ({type(e).__name__}: {e})')
    try:
        import automatch_report as RP
        RP.report(run, quiet=True, truth_csv=truth_csv)
    except Exception as e:
        print(f'[TruthCheck] {name}: REPORT not written ({type(e).__name__}: {e})')
    for r in rows:
        rm = r.get('truth_rmse_m')
        print(f"[TruthCheck] {name}: {r['set']}: "
              + (f"truth RMSE {rm:.0f} m at {r.get('truth_reached')}/{r.get('truth_total')}"
                 if rm == rm and rm is not None else 'no truth point reached'), flush=True)
    return rows


def keypoint_plot(run: str) -> str:
    """A keypoint test (one run with two keypoint counts, win<W>_nfauto and
    win<W>_nf<N>): per detector, its best configuration's truth RMSE, truth
    points reached and seconds per window at each count; KEYPOINT_TEST.png."""
    import re
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rk = os.path.join(run, 'TRUTH_RANKING.csv')
    if not os.path.exists(rk):
        return ''
    t = pd.read_csv(rk)
    sweeps = sorted(t['sweep'].astype(str).unique(), key=lambda v: (0 if v.endswith('nfauto') else 1, v))
    if len(sweeps) < 2:
        return ''
    t = t.sort_values('rank').groupby(['sweep', 'detector']).first().reset_index()
    perf = os.path.join(run, 'PERFORMANCE.csv')
    if os.path.exists(perf):
        p = pd.read_csv(perf).groupby(['sweep', 'detector'])['sec_per_window'].median().rename('spw_perf')
        t = t.merge(p.reset_index(), on=['sweep', 'detector'], how='left')
        t['sec_per_window'] = t['spw_perf'].fillna(t.get('sec_per_window'))
    a, b = sweeps[0], sweeps[1]
    w = t.pivot_table(index='detector', columns='sweep', values=['truth_rmse_m', 'truth_reached', 'sec_per_window'])
    w = w.dropna(subset=[('truth_rmse_m', a), ('truth_rmse_m', b)])
    if w.empty:
        return ''
    w = w.sort_values(('truth_rmse_m', a))
    nb = re.search(r'nf(\d+)', b)
    lab_a, lab_b = 'usual density', (f'{nb.group(1)} keypoints per window' if nb else b)
    ca, cb = '#2a78d6', '#eb6834'
    fig, axes = plt.subplots(1, 3, figsize=(13, 1.6 + 0.36 * len(w)), sharey=True,
                             gridspec_kw={'width_ratios': [1.4, 1, 1]})
    y = range(len(w))
    for ax, col, title, log in ((axes[0], 'truth_rmse_m', 'truth RMSE (m, log)', True),
                                (axes[1], 'truth_reached', 'truth points reached', False),
                                (axes[2], 'sec_per_window', 'seconds per window', False)):
        va, vb = w[(col, a)].to_numpy(float), w[(col, b)].to_numpy(float)
        for i in y:
            ax.plot([va[i], vb[i]], [i, i], color='#cfcdc6', lw=2, zorder=1)
        ax.scatter(va, list(y), s=46, color=ca, zorder=3, label=lab_a, edgecolors='white', linewidths=0.8)
        ax.scatter(vb, list(y), s=46, color=cb, zorder=3, label=lab_b, edgecolors='white', linewidths=0.8)
        if log:
            ax.set_xscale('log')
            for i in y:
                r = vb[i] / va[i] if va[i] else float('nan')
                ax.text(max(va[i], vb[i]) * 1.12, i, f'{r:.2f}x', va='center', fontsize=8, color='#6b6b66')
        ax.set_title(title, fontsize=10, loc='left', color='#1f1f1d')
        ax.grid(axis='x', color='#e7e6e2', lw=0.8, zorder=0)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(list(y))
    axes[0].set_yticklabels(w.index, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].legend(loc='lower right', fontsize=8.5, frameon=False)
    med = (w[('truth_rmse_m', b)] / w[('truth_rmse_m', a)]).median()
    spd = (w[('sec_per_window', b)] / w[('sec_per_window', a)]).median()
    fig.suptitle(f'Keypoint test: {lab_b} against the usual density -- median error x{med:.2f}, time per window '
                 f'x{spd:.2f}', x=0.01, ha='left', fontsize=12, fontweight='bold')
    fig.tight_layout()
    png = os.path.join(run, 'KEYPOINT_TEST.png')
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f'[KeypointTest] {len(w)} detector(s): truth error x{med:.2f}, time per window x{spd:.2f} -> {png}',
          flush=True)
    return png


def _kt_of(name: str) -> Tuple[str, float]:
    """(the method without its keypoint threshold token, the threshold): imcui's
    own 0.015 when the name carries no 'kt' token."""
    import re
    m = re.search(r'-kt(m?\d+(?:p\d+)?)', name)
    if not m:
        return name, 0.015
    v = float(m.group(1).replace('m', '-').replace('p', '.'))
    return name[:m.start()] + name[m.end():], v


FLAT_SHARE = 0.02      # a method whose truth score moves less than this across the thresholds: no effect


def best_thresholds(b):
    """(best threshold per method, the methods the threshold does not change)
    of a table method / kt / score: the lowest score; a method whose scores all
    lie within FLAT_SHARE of its best is 'no effect' (its best is then the
    value the presets use, IMCUI_KT), so a tie is not read as a preference."""
    import automatch_presets as P
    best = b.loc[b.groupby('method')['score'].idxmin()].set_index('method')['kt']
    flat = []
    for m, g in b.groupby('method'):
        if g['score'].max() <= g['score'].min() * (1.0 + FLAT_SHARE):
            flat.append(m)
            if (g['kt'] == P.IMCUI_KT).any():
                best[m] = P.IMCUI_KT
    return best, flat


def threshold_plot(run: str) -> str:
    """A threshold test (imcui keypoint methods at several keypoint thresholds,
    -kt<value> in their names): per method, its best configuration's truth
    RMSE, truth points reached and seconds per window at each threshold;
    THRESHOLD_TEST.png (and THRESHOLD_TEST.csv, the numbers)."""
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rk = os.path.join(run, 'TRUTH_RANKING.csv')
    if not os.path.exists(rk):
        return ''
    t = pd.read_csv(rk)
    t = t[t['detector'].astype(str).str.startswith('imw-')].copy()
    if t.empty:
        return ''
    t[['method', 'kt']] = pd.DataFrame([_kt_of(str(d)) for d in t['detector']], index=t.index)
    t = t[t['truth_reached'] > 0]
    tot = float(t['truth_total'].max()) if len(t) else 0.0
    t['score'] = t['truth_rmse_m'] * (tot / t['truth_reached']) ** 2
    b = t.sort_values('score').groupby(['method', 'kt']).first().reset_index()
    b = b[b.groupby('method')['kt'].transform('nunique') > 1]
    if b.empty:
        return ''
    b[['method', 'kt', 'truth_rmse_m', 'truth_reached', 'truth_total', 'sec_per_window', 'score']].to_csv(
        os.path.join(run, 'THRESHOLD_TEST.csv'), index=False)
    best_kt, flat = best_thresholds(b)
    order = b.groupby('method')['score'].min().sort_values().index.tolist()
    kts = sorted(b['kt'].unique())
    ramp = ['#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#0f4a96', '#0e3d7e']
    col = {k: ramp[min(len(ramp) - 1, i + max(0, len(ramp) - len(kts)))] for i, k in enumerate(kts)}
    fig, axes = plt.subplots(1, 3, figsize=(14, 1.8 + 0.42 * len(order)), sharey=True,
                             gridspec_kw={'width_ratios': [1.4, 1, 1]})
    y = {m: i for i, m in enumerate(order)}
    for ax, c, title, log in ((axes[0], 'truth_rmse_m', 'truth RMSE (m, log)', True),
                              (axes[1], 'truth_reached', f'truth points reached (of {int(tot)})', False),
                              (axes[2], 'sec_per_window', 'seconds per window', False)):
        for m, g in b.groupby('method'):
            g = g.sort_values('kt')
            ax.plot(g[c], [y[m]] * len(g), color='#d6d4cd', lw=1.6, zorder=1)
            for _, r in g.iterrows():
                big = r['kt'] == best_kt[m] and m not in flat
                ax.scatter([r[c]], [y[m]], s=70 if big else 40, color=col[r['kt']], zorder=3,
                           edgecolors='#1f1f1d' if big else 'white', linewidths=1.2 if big else 0.8)
        if log:
            ax.set_xscale('log')
        ax.set_title(title, fontsize=10, loc='left', color='#1f1f1d')
        ax.grid(axis='x', color='#e7e6e2', lw=0.8, zorder=0)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([f'{m}  (' + ('no effect' if m in flat else f'best {best_kt[m]:g}') + ')' for m in order],
                            fontsize=9)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker='o', ls='', color=col[k], ms=7, label=f'threshold {k:g}')
                            for k in kts], loc='lower right', fontsize=8, frameon=False)
    wins = best_kt[[m for m in best_kt.index if m not in flat]].value_counts()
    fig.suptitle('Threshold test: imcui keypoint methods at each keypoint threshold (ringed: the best per method) -- '
                 + ', '.join([f'{k:g} best for {int(n)}' for k, n in wins.sort_index().items()]
                             + ([f'no effect for {len(flat)}'] if flat else [])),
                 x=0.01, ha='left', fontsize=12, fontweight='bold')
    fig.tight_layout()
    png = os.path.join(run, 'THRESHOLD_TEST.png')
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f'[ThresholdTest] {len(order)} method(s); best threshold: '
          + ', '.join(f'{m} ' + ('no effect' if m in flat else f'{best_kt[m]:g}') for m in order) + f' -> {png}',
          flush=True)
    return png


def plot(df, png: str) -> str:
    """Per run, its point sets' truth RMSE (horizontal bars, log)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = df.dropna(subset=['truth_rmse_m'])
    if d.empty:
        return ''
    runs = list(dict.fromkeys(d['run']))
    fig, axes = plt.subplots(len(runs), 1, figsize=(10, 1.0 + 0.32 * len(d) + 0.7 * len(runs)), squeeze=False,
                             gridspec_kw={'height_ratios': [max(2, (d['run'] == r).sum()) for r in runs]})
    for ax, r in zip(axes[:, 0], runs):
        u = d[d['run'] == r].sort_values('truth_rmse_m')
        cols = ['#eb6834' if s.startswith('best single') else '#2a78d6' for s in u['set']]
        ax.barh(range(len(u)), u['truth_rmse_m'], color=cols, height=0.62)
        for i, (_, x) in enumerate(u.iterrows()):
            ax.text(x['truth_rmse_m'] * 1.05, i, f"{x['truth_rmse_m']:.0f} m  ({int(x['truth_reached'])}/"
                                                f"{int(x['truth_total'])})", va='center', fontsize=8, color='#6b6b66')
        ax.set_yticks(range(len(u)))
        ax.set_yticklabels(u['set'], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xscale('log')
        ax.set_xlim(right=float(u['truth_rmse_m'].max()) * 4)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_title(r, loc='left', fontsize=11, fontweight='bold')
    axes[-1, 0].set_xlabel('truth RMSE (m, log); orange: the best single detector + matcher')
    fig.suptitle('Finished runs against the truth file', x=0.01, ha='left', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def _truth_key(name: str) -> str:
    """A truth file's name as the product it is for: 'pts_267403451_band4.csv',
    '265270485411_rival_band2.csv', '<product>_rival_band4.csv' -> the ID / product
    (the words pts, gt, truth, gcp(s), manual, rival, (tie)points and the band
    taken off either end, in any order)."""
    import re
    k = os.path.splitext(os.path.basename(name))[0].lower()
    words = r'(?:pts|gt|truth|gcps?|manual|rival|tiepoints|points)'
    while True:
        k2 = re.sub(rf'^{words}[_\-. ]+', '', k)
        k2 = re.sub(rf'[_\-. ]+{words}$', '', k2)
        k2 = re.sub(r'[_\-. ]+b(?:and)?_?\d+$', '', k2)
        k2 = re.sub(r'(?<=[a-z0-9])band_?\d+$', '', k2)        # ..band50 with nothing before 'band'
        if k2 == k or not k2:
            return k2 or k
        k = k2


class TruthFolder:
    """The truth files of one folder (and below), found for a job by its input's
    file name or one of its folders (e.g. the request ID); the job's band first."""

    def __init__(self, folder: str):
        self.by_key: Dict[str, List[str]] = {}
        root = os.path.normpath(folder or '')
        self.root = root
        for d, _, files in os.walk(folder or ''):
            # a file also counts under the names of its folders below the truth folder
            # (truth/<product or request ID>/pts_band4.csv)
            subs = [x for x in os.path.relpath(d, root).replace('\\', '/').split('/') if x not in ('', '.')]
            for f in files:
                if f.lower().endswith(('.csv', '.txt', '.dat')):
                    p = os.path.join(d, f)
                    for k in dict.fromkeys([_truth_key(f)] + [_truth_key(x) for x in subs] + [x.lower() for x in subs]):
                        self.by_key.setdefault(k, []).append(p)

    def find(self, input_path: str, bands: List[str]) -> str:
        """The truth file of an input: by its file name, else one of its folders
        (e.g. the request ID); a name that matches files in more than one folder
        (pts_band4.csv in every product folder, a folder 'MV') is ambiguous and
        not used. The input's band first (band4, B4, band_4)."""
        import re
        p = str(input_path or '').replace('\\', '/')
        keys = [os.path.splitext(os.path.basename(p))[0].lower()]
        # the input's folders only when specific (a request ID, a product: digits, 6+ characters), not 'MV', 'ADRIN'
        keys += [x.lower() for x in p.split('/')[-4:-1]
                 if len(x) >= 6 and re.search(r'\d', x) and x.lower() not in ('input', 'inputs', 'data')][::-1]
        nums = [m.group(1) for b in (bands) for m in [re.search(r'(\d+)', str(b))] if m]
        for k in keys:
            got = self.by_key.get(_truth_key(k)) or self.by_key.get(k)
            if not got or len({os.path.dirname(g) for g in got}) > 1:
                continue
            same = [g for g in got for n in nums
                    if re.search(rf'(?:band_?|(?<=[_\-. ])b)0*{n}(?:\D|$)', os.path.splitext(os.path.basename(g))[0].lower())]
            return sorted(same or got)[0]
        return ''

    def find_any(self, input_path: str, bands: List[str], also=()) -> str:
        """find() for the input, else by the names of other folders that go with
        it: the pack's destination (…/g1a/265270485411), the run's output."""
        got = self.find(input_path, bands)
        for extra in also or ():
            if got:
                break
            e = str(extra or '').replace('\\', '/').rstrip('/')
            if e:
                got = self.find(e + '/_', bands)          # its folder names, not a file name
        return got

    def near(self, input_path: str, n: int = 3) -> List[str]:
        """The truth names closest to an input's name (to say why none matched)."""
        import difflib
        stem = os.path.splitext(os.path.basename(str(input_path or '').replace('\\', '/')))[0].lower()
        names = sorted({os.path.relpath(g, self.root) for v in self.by_key.values() for g in v})
        return difflib.get_close_matches(stem, names, n, 0.3) or names[:n]


_FOLDERS: Dict[str, tuple] = {}


def find_truth(folder: str, input_path: str, bands: Optional[List[str]] = None, also: tuple = ()) -> str:
    """The truth file of an input in a truth folder ('' when none): the folder
    is read once and again after 30 s (the windows call this as you type)."""
    import time
    if not folder or not input_path or not os.path.isdir(folder):
        return ''
    got = _FOLDERS.get(folder)
    if got is None or time.time() - got[0] > 30:
        got = (time.time(), TruthFolder(folder))
        _FOLDERS[folder] = got
    return got[1].find_any(input_path, [str(b).lower() for b in (bands or [])], also)


def near_truth(folder: str, input_path: str, n: int = 3) -> List[str]:
    """The truth names in a folder closest to an input's name (why none matched)."""
    if not folder or not os.path.isdir(folder):
        return []
    import time
    if folder not in _FOLDERS:                           # read once (cached, as find_truth)
        _FOLDERS[folder] = (time.time(), TruthFolder(folder))
    return _FOLDERS[folder][1].near(input_path, n)


def truth_for(run: str, truth: str = '', folder: Optional[TruthFolder] = None) -> str:
    """The truth file of a run: the one given, else its own in the truth folder
    (by its input's name), else the one its job names (if it is here)."""
    import json
    if truth:
        return truth
    try:
        with open(os.path.join(run, 'job_used.json'), encoding='utf-8') as f:
            j = json.load(f)
    except (OSError, ValueError):
        return ''
    if folder is not None:
        got = folder.find(j.get('input_path') or '', [str(c).lower() for c in (j.get('channels') or [])])
        if got:
            return got
    own = str(j.get('truth_csv') or '')
    return own if own and os.path.exists(own) else ''


def changed(run: str, truth_csv: str) -> bool:
    """The run has not been compared with this truth file as it is now: no
    ranking, another truth file named, or the file is newer than the ranking."""
    import json
    rk = os.path.join(run, 'TRUTH_RANKING.csv')
    if not os.path.exists(rk):
        return True
    named = ''
    try:
        with open(os.path.join(run, 'TRUTH_SOURCE.txt'), encoding='utf-8') as f:
            named = f.read().strip()
    except OSError:
        try:
            with open(os.path.join(run, 'job_used.json'), encoding='utf-8') as f:
                named = str(json.load(f).get('truth_csv') or '')
        except (OSError, ValueError):
            pass
    if os.path.basename(named).lower() != os.path.basename(truth_csv).lower():
        return True
    return os.path.getmtime(truth_csv) > os.path.getmtime(rk)


# ── point files from any tool, against the truth ────────────────────────────
FILE_COLORS = ('#2a78d6', '#eb6834', '#00b894')      # a file's colour in every panel (three in the point panels)
INK, MUTED, GRID = '#1f1f1d', '#6b6b66', '#e7e7e7'


def _col(df, *names):
    """The first of these columns the table has (case, spaces, '_' and '-' ignored)."""
    import re
    norm = {re.sub(r'[\s_\-]', '', str(c)).lower(): c for c in df.columns}
    for n in names:
        c = norm.get(re.sub(r'[\s_\-]', '', n).lower())
        if c is not None:
            return c
    return None


def utm_crs_for(lon: float, lat: float) -> str:
    """The UTM zone of a lon/lat point, as 'EPSG:326xx' / 'EPSG:327xx'."""
    zone = int((float(lon) + 180.0) // 6.0) % 60 + 1
    return f'EPSG:{(32600 if lat >= 0 else 32700) + zone}'


def read_point_file(path: str, crs: str, xy_crs: str = ''):
    """A point file in RIVAL's layout as E, N (the point in the input image)
    and dE, dN (input minus reference) in metres of crs: from In_Lon/In_Lat
    and Ref_Lon/Ref_Lat (rows without them, or at 0/0, left out); a file with
    no lon/lat from In_X/In_Y/Ref_X/Ref_Y, given in xy_crs."""
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    name = os.path.basename(path)
    df = pd.read_csv(path, encoding='utf-8-sig')
    ll = [_col(df, 'In_Lon', 'Input_Lon', 'lon1'), _col(df, 'In_Lat', 'Input_Lat', 'lat1'),
          _col(df, 'Ref_Lon', 'Reference_Lon', 'lon2'), _col(df, 'Ref_Lat', 'Reference_Lat', 'lat2')]
    xy = [_col(df, 'In_X', 'x1-map'), _col(df, 'In_Y', 'y1-map'), _col(df, 'Ref_X', 'x2-map'),
          _col(df, 'Ref_Y', 'y2-map')]
    if all(ll):
        v = df[ll].apply(pd.to_numeric, errors='coerce')
        ok = (v.notna().all(axis=1) & (v[ll[0]] != 0) & (v[ll[1]] != 0) & (v[ll[2]] != 0)
              & (v[ll[3]] != 0)).to_numpy()
        src = 'EPSG:4326'
    elif all(xy):
        if not xy_crs:
            raise ValueError(f'{name}: no In_Lon/In_Lat/Ref_Lon/Ref_Lat columns; give --crs, the CRS of its '
                             f'In_X/In_Y/Ref_X/Ref_Y (e.g. EPSG:32643)')
        v = df[xy].apply(pd.to_numeric, errors='coerce')
        ok = v.notna().all(axis=1).to_numpy()
        ll, src = xy, xy_crs
    else:
        raise ValueError(f'{name}: neither In_Lon/In_Lat/Ref_Lon/Ref_Lat nor In_X/In_Y/Ref_X/Ref_Y columns '
                         f'(RIVAL\'s CSV layout)')
    if (~ok).any():
        print(f'[TruthCheck] {name}: {int((~ok).sum())} row(s) without coordinates left out')
    tr = Transformer.from_crs(src, crs, always_xy=True)
    a = v.to_numpy(float)[ok]
    ei, ni = tr.transform(a[:, 0], a[:, 1])
    er, nr = tr.transform(a[:, 2], a[:, 3])
    ei, ni, er, nr = (np.asarray(x, float) for x in (ei, ni, er, nr))
    return pd.DataFrame({'E': ei, 'N': ni, 'dE': ei - er, 'dN': ni - nr})


def score_point_file(points, truth, radius_m: float):
    """(summary, per-truth-point rows) of a point file at the truth points:
    each truth point's error estimated from the file's points within radius_m
    (a local plane, or their median), else from a robust surface over all its
    points (each point its own measurement), and compared with the truth
    (automatch_truth.score_config). bias_m: the mean of those differences
    (file minus truth, at the truth points). mean_vs_manual_m: the file's mean
    offset over all its points minus the manual points' mean, as RIVAL's
    statistics compare them (where the error changes across the scene, the
    two sets sample it in different places, so this one is not a fair score)."""
    import numpy as np
    import automatch_truth as T
    if len(points) == 0:
        return {'points': 0, 'truth_rmse_m': None, 'truth_reached': 0, 'truth_total': len(truth)}, []
    pts = points.assign(chip=[str(i) for i in range(len(points))])
    s, rows = T.score_config({'points': pts[['E', 'N', 'dE', 'dN', 'chip']]}, truth, radius_m)
    fm = (float(points['dE'].mean()), float(points['dN'].mean()))
    tm = (float(truth['dE'].mean()), float(truth['dN'].mean()))
    bias = (float(np.hypot(s['truth_mean_dE_m'], s['truth_mean_dN_m']))
            if s.get('truth_mean_dE_m') is not None else None)
    # every point of the file against the truth's own error field (affine or
    # quadratic through the manual points, automatch_truth.truth_field), where
    # the manual points span: each point judged where it is, however few
    # points the file has; the field's leave-one-out error is its own floor
    try:
        field = T.truth_field(truth)
    except Exception:
        field = None
    if field is not None:
        E, N = points['E'].to_numpy(float), points['N'].to_numpy(float)
        fe, fn = T.field_at(field, E, N)
        r = np.hypot(points['dE'].to_numpy(float) - np.asarray(fe, float), points['dN'].to_numpy(float) - np.asarray(fn, float))
        inside = np.ones(len(r), bool)
        if field.get('hull') is not None:
            from shapely import contains_xy
            zone = field['hull'].buffer(max(radius_m, 20000.0))
            inside = np.asarray(contains_xy(zone, E, N), bool)
        ri = r[inside]
        s.update({'field_points': int(len(ri)),
                  'field_median_m': float(np.median(ri)) if len(ri) else None,
                  'field_p90_m': float(np.percentile(ri, 90)) if len(ri) else None,
                  'field_loo_m': float(field['loo_rmse_m']) if field.get('loo_rmse_m') is not None else None})
    s.update({'points': int(len(points)), 'bias_m': bias,
              'file_mean_dE_m': fm[0], 'file_mean_dN_m': fm[1], 'manual_mean_dE_m': tm[0], 'manual_mean_dN_m': tm[1],
              'mean_vs_manual_m': float(np.hypot(fm[0] - tm[0], fm[1] - tm[1]))})
    return s, rows


def check_files(files: List[str], truth_csv: str, radius_m: float = 5000.0, out_dir: str = '',
                xy_crs: str = ''):
    """Score point files (any tool's RIVAL CSV) against one truth file, all the
    same way: TRUTH_CHECK_FILES.csv / _POINTS.csv / .png in out_dir (default
    the first file's folder). Returns the summary table."""
    import pandas as pd
    import automatch_truth as T
    raw = T.load_truth(truth_csv)
    crs = utm_crs_for(float(raw['in_lon'].mean()), float(raw['in_lat'].mean()))
    truth = T.truth_in_crs(raw, crs)
    rows, per = [], []
    for f in files:
        name = os.path.basename(f)
        try:
            s, pr = score_point_file(read_point_file(f, crs, xy_crs), truth, radius_m)
        except Exception as e:
            print(f'[TruthCheck] {name}: not scored ({type(e).__name__}: {e})', flush=True)
            continue
        rows.append({'file': name, **s})
        per += [{'file': name, **r} for r in pr]
        rm = s.get('truth_rmse_m')
        print(f"[TruthCheck] {name}: {s.get('points')} points; "
              + (f"truth RMSE {rm:.0f} m at {s.get('truth_reached')}/{s.get('truth_total')} truth points"
                 if rm is not None else 'no truth point reached')
              + (f", bias {s['bias_m']:.0f} m" if s.get('bias_m') is not None else '')
              + (f"; its points against the truth's error field: median {s['field_median_m']:.0f} m, 90 % within "
                 f"{s['field_p90_m']:.0f} m ({s['field_points']} points; the field itself +-{s['field_loo_m']:.0f} m)"
                 if s.get('field_median_m') is not None and s.get('field_loo_m') is not None else ''), flush=True)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    out_dir = out_dir or os.path.dirname(os.path.abspath(files[0]))
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'TRUTH_CHECK_FILES.csv'), index=False)
    pdf = pd.DataFrame(per)
    pdf.to_csv(os.path.join(out_dir, 'TRUTH_CHECK_POINTS.csv'), index=False)
    png = ''
    try:
        png = plot_files(df, pdf, truth, os.path.join(out_dir, 'TRUTH_CHECK_FILES.png'), os.path.basename(truth_csv),
                         radius_m)
    except Exception as e:
        print(f'[TruthCheck] plot not drawn ({type(e).__name__}: {e})')
    print(f'[TruthCheck] {len(df)} file(s) against {os.path.basename(truth_csv)} ({len(truth)} truth points, UTM '
          f'{crs}) -> TRUTH_CHECK_FILES.csv, TRUTH_CHECK_POINTS.csv' + (f', {os.path.basename(png)}' if png else '')
          + f' in {out_dir}', flush=True)
    return df


def plot_files(df, per, truth, png: str, truth_name: str, radius_m: float) -> str:
    """TRUTH_CHECK_FILES.png: per file its truth RMSE (bars, best first), the
    error at each truth point (dots; hollow where the file had no point within
    the radius and its surface was used), and its estimate at each truth point
    beside the truth's own (dE, dN), a line between them."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    d = df.copy()
    d['_rm'] = d['truth_rmse_m'].astype(float)
    d = d.sort_values('_rm', na_position='last').reset_index(drop=True)
    shown = list(d['file'][:len(FILE_COLORS)])            # the point panels: the three best
    col = {f: FILE_COLORS[i] for i, f in enumerate(shown)}
    big = max([abs(float(v)) for v in list(truth['dE']) + list(truth['dN'])] + [1.0])
    unit, k = ('km', 1000.0) if big >= 5000 else ('m', 1.0)

    fig = plt.figure(figsize=(12, 4.2 + 0.42 * len(d)))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.9 + 0.42 * len(d), 3.4], width_ratios=[1.35, 1], hspace=0.55,
                          wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
    y = np.arange(len(d))
    vals = d['_rm'].fillna(0).to_numpy()
    ax.barh(y, vals, height=0.56, color=[col.get(f, '#9aa0a6') for f in d['file']], zorder=2)
    top = float(np.nanmax(vals)) if len(vals) and np.nanmax(vals) > 0 else 1.0
    for i, r in d.iterrows():
        txt = (f"{r['_rm']:.0f} m at {int(r['truth_reached'])}/{int(r['truth_total'])} truth points"
               if r['_rm'] == r['_rm'] else 'no truth point reached')
        if r.get('bias_m') is not None and r.get('bias_m') == r.get('bias_m'):
            txt += f"  ·  bias {r['bias_m']:.0f} m"
        txt += f"  ·  {int(r['points'])} points"
        fm = r.get('field_median_m')
        if fm is not None and fm == fm:
            txt += f"  ·  points vs truth field: median {fm:.0f} m"
        ax.text((r['_rm'] if r['_rm'] == r['_rm'] else 0) + top * 0.015, i, txt, va='center', fontsize=9,
                color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(d['file'], fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 2.1)
    ax.set_xlabel('error at the truth points: truth RMSE (m)', color=MUTED, fontsize=9)
    ax.grid(axis='x', color=GRID, lw=0.8, zorder=0)
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.set_title('Each file against the truth (best first)', loc='left', fontsize=11, fontweight='bold', color=INK)

    # the error at each truth point
    bx = fig.add_subplot(gs[1, 0])
    ids = list(dict.fromkeys(truth['truth_id']))
    xi = {t: i for i, t in enumerate(ids)}
    n = max(1, len(shown))
    for j, f in enumerate(shown):
        q = per[(per['file'] == f) & per['diff_m'].notna()] if 'diff_m' in per else per.iloc[0:0]
        q = q[q['method'].isin(['local', 'surface'])]
        x = np.array([xi[t] for t in q['truth_id']], float) + (j - (n - 1) / 2) * 0.18
        loc = (q['method'] == 'local').to_numpy()
        bx.scatter(x[loc], q['diff_m'].to_numpy()[loc], s=46, color=col[f], zorder=3, edgecolor='white', lw=0.8)
        bx.scatter(x[~loc], q['diff_m'].to_numpy()[~loc], s=46, facecolor='white', edgecolor=col[f], lw=1.6,
                   zorder=3)
    bx.set_xticks(range(len(ids)))
    bx.set_xticklabels([str(t) for t in ids], fontsize=8, color=MUTED, rotation=90 if len(ids) > 24 else 0)
    bx.set_xlabel('truth point', color=MUTED, fontsize=9)
    bx.set_ylabel('file minus truth (m)', color=MUTED, fontsize=9)
    bx.set_ylim(bottom=0)
    bx.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    for sp in ('top', 'right'):
        bx.spines[sp].set_visible(False)
    bx.set_title('Error at each truth point', loc='left', fontsize=11, fontweight='bold', color=INK)
    hand = [Line2D([], [], ls='', marker='o', ms=7, color=col[f], label=f) for f in shown]
    hand += [Line2D([], [], ls='', marker='o', ms=7, color=MUTED, label=f'its points within {radius_m / 1000:g} km'),
             Line2D([], [], ls='', marker='o', ms=7, mfc='white', mec=MUTED, mew=1.6,
                    label='none that close: its surface')]
    bx.legend(handles=hand, fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.2), ncol=2)

    # the file's estimate at each truth point, beside the truth's (dE, dN)
    cx = fig.add_subplot(gs[1, 1])
    cx.scatter(truth['dE'] / k, truth['dN'] / k, s=60, color='#c2c2c2', zorder=2, label='truth')
    tpos = {t: (e / k, n_ / k) for t, e, n_ in zip(truth['truth_id'], truth['dE'], truth['dN'])}
    for f in shown:
        q = per[(per['file'] == f) & per['method'].isin(['local', 'surface'])]
        if q.empty:
            continue
        ex, ey = q['tool_dE_m'].to_numpy(float) / k, q['tool_dN_m'].to_numpy(float) / k
        for t, x1, y1 in zip(q['truth_id'], ex, ey):
            x0, y0 = tpos[t]
            cx.plot([x0, x1], [y0, y1], color=col[f], lw=1.0, alpha=0.6, zorder=3)
        cx.scatter(ex, ey, s=26, color=col[f], zorder=4, edgecolor='white', lw=0.6, label=f)
    cx.set_xlabel(f'dE, input minus reference ({unit})', color=MUTED, fontsize=9)
    cx.set_ylabel(f'dN ({unit})', color=MUTED, fontsize=9)
    cx.set_aspect('equal', adjustable='datalim')
    cx.grid(color=GRID, lw=0.8, zorder=0)
    for sp in ('top', 'right'):
        cx.spines[sp].set_visible(False)
    cx.set_title('Its error at each truth point', loc='left', fontsize=11, fontweight='bold', color=INK)
    cx.legend(fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.2), markerscale=1.6)
    for a in (ax, bx, cx):
        a.tick_params(colors=MUTED, labelsize=8.5)
    import textwrap
    loo = d['field_loo_m'].dropna() if 'field_loo_m' in d else []
    note = ('Every file scored alike: at each truth point its error from its points within '
            f'{radius_m / 1000:g} km (a local plane), else from a surface over all its points; bias: the mean of '
            'file minus truth.' + (f' Truth field: the manual points\' own error field (leave-one-out '
                                    f'{float(loo.iloc[0]):.0f} m), each file point judged where it lies.'
                                    if len(loo) else ''))
    if len(d) > len(shown):
        note += f' Point panels: the {len(shown)} best files.'
    lines = textwrap.wrap(note, 150)
    fig.text(0.01, 1.005, '\n'.join(lines), fontsize=8.5, color=MUTED, ha='left', va='bottom', linespacing=1.4)
    line_h = 8.5 * 1.4 / 72.0 / fig.get_figheight()
    fig.suptitle(f'Point files against the truth: {truth_name} ({len(truth)} points)', x=0.01,
                 y=1.005 + line_h * len(lines) + 0.012, ha='left', va='bottom', fontsize=13, fontweight='bold',
                 color=INK)
    fig.savefig(png, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return png


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Compare finished runs with truth files, without running them again.')
    ap.add_argument('folders', nargs='+', help='run folders, or folders of runs (server outputs through the share, '
                                               'workstation outputs, auto steps, tiers); or point files (RIVAL CSV, '
                                               'e.g. another tool\'s result) to score against --truth')
    ap.add_argument('--truth', default='', help='one truth file for every run (else --truth-folder)')
    ap.add_argument('--truth-folder', default='',
                    help="the truth files, named after each input (its file name or one of its folders, e.g. the "
                         "request ID); a run without one there uses the truth file its job names")
    ap.add_argument('--all', action='store_true',
                    help='every run with a truth file (default: only those whose truth file changed since their '
                         'last comparison, or that were never compared)')
    ap.add_argument('--radius-km', type=float, default=5.0)
    ap.add_argument('--redo-final', action='store_true',
                    help='also pick the final points again with the truth (an updated truth file): the cross-check '
                         'from the saved matches, its top methods by the new ranking; nothing matched again')
    ap.add_argument('--share-local', default='', help="where the server's share is mounted here, e.g. V:\\")
    ap.add_argument('--share-server', default='', help='the same share on the server, e.g. /maintenance/')
    ap.add_argument('--crs', default='', help='point files without lon/lat: the CRS of their In_X/In_Y/Ref_X/Ref_Y')
    ap.add_argument('--out', default='', help='point files: where TRUTH_CHECK_FILES.* go (default: the first file\'s '
                                              'folder)')
    a = ap.parse_args(argv)
    files = [p for p in a.folders if os.path.isfile(p) and p.lower().endswith('.csv')]
    if files:
        if not a.truth:
            ap.error('point files are scored against one truth file: give --truth')
        df = check_files(files, a.truth, a.radius_km * 1000.0, a.out, a.crs)
        a.folders = [p for p in a.folders if p not in files]
        if not a.folders:
            return 0 if not df.empty else 1
    import pandas as pd
    import automatch_cross as X
    X.SHARE = (a.share_local, a.share_server)
    if not a.truth and not a.truth_folder:
        ap.error('give --truth or --truth-folder')
    tf = TruthFolder(a.truth_folder) if a.truth_folder else None
    rows, done, skipped = [], [], []
    for folder in a.folders:
        runs = run_folders(folder)
        if not runs:
            print(f'[TruthCheck] no finished run (job_used.json) in {folder}')
        frows = []
        for r in runs:
            name = os.path.basename(os.path.normpath(r))
            t = truth_for(r, a.truth, tf)
            if not t:
                skipped.append(f'{name} (no truth file)')
                continue
            if not a.all and not a.truth and not changed(r, t):
                skipped.append(f'{name} (truth unchanged)')
                continue
            print(f'[TruthCheck] {name}: {os.path.basename(t)}', flush=True)
            try:
                frows += check_run(r, t, a.radius_km * 1000.0, a.redo_final)
                done.append(name)
            except Exception as e:
                print(f'[TruthCheck] {name}: not compared ({type(e).__name__}: {e})', flush=True)
        if frows:
            df = pd.DataFrame(frows)
            df.to_csv(os.path.join(folder, 'TRUTH_CHECK.csv'), index=False)
            png = plot(df, os.path.join(folder, 'TRUTH_CHECK.png')) if df['run'].nunique() <= 12 else ''
            print(f'[TruthCheck] {folder}: {df["run"].nunique()} run(s) -> TRUTH_CHECK.csv' + (f', {png}' if png else ''),
                  flush=True)
        rows += frows
    if skipped:
        print(f'[TruthCheck] left alone: {len(skipped)} run(s): ' + ', '.join(skipped[:20])
              + (' ...' if len(skipped) > 20 else ''), flush=True)
    print(f'[TruthCheck] {len(done)} run(s) compared' + (' (final points picked again)' if a.redo_final else ''),
          flush=True)
    return 0 if done or not rows else 1

if __name__ == '__main__':
    sys.exit(main())
