"""
Sensor-wise default settings for a production run (DPQED_automatch_run.py):
one preset per G1A sensor (MV / HV / HS / ML), taken from the benchmark of
finished jobs. DPQED_automatch.py stays the tool for benchmarking; these are
the settings found there, ready to run.

    python automatch_presets.py                 # print the presets
    python automatch_presets.py --write         # write automatch_presets.json to edit

automatch_presets.json beside this file, when present, replaces / adds to the
built-in presets (per sensor, key by key), so a new benchmark result is one
edit away: {"HS": {"detectors": [...], "window_sizes": [512]}, ...}.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PRESETS_FILE = os.path.join(HERE, 'automatch_presets.json')

# What the presets rest on, shown in the run window. They are provisional:
# updated here as the logs and rankings of finished jobs come in.
BASIS = ('as of 2026-12-21: server truth jobs above 1000 (1061-1733): MV 54, HS 14, HV 15, ML 10; only '
         'methods under 1 s per window, run in at least a third of the jobs; C3 uses the MV list')

# For every sensor
COMMON: Dict = {
    'num_features': [None],                  # keypoints per window: auto
    'ransac_methods': ['lmeds'],             # LMedS only: best in 58 of 92 truth jobs (MAGSAC x1.05 the error)
    'smnn_thresholds': [0.9],                # SMNN at the ratio the ranking was measured with (one setup)
    'subcell_px': [],                        # sub-cells off: every benchmark job (the rankings here) ran without them
    'coarse_method': 'auto',
    'max_error_from_truth': True,            # with a truth file: the search range from it
    'channels_from_truth': True,             # ... and the band from its name (pts_band28.csv)
    'top_n': 5,                              # the first N detectors of the sensor's list run (ranked best first)
    'agree': 3,                              # the error is where at least this many of them agree (cross-check)
    'cross_max_points': 500,
    'cross_cell_px': [64, 128],              # agreement levels: the best keypoint where the top detectors agree
    'cloud_mask': 'on', 'cloud_mask_classes': [1],
    'stretch_percentiles': [1, 99], 'window_prep': 'auto',
    'device': 'all', 'resume': True,
}

# Per sensor: what differs. The band(s) are the user's, per run (band_hint: a
# suggestion shown beside the field). 'note' and 'band_hint' are shown in the
# GUI, not sent to the job.
INFO_KEYS = ('note', 'band_hint', 'top_n', 'agree')   # read by the window

# Four tiers per sensor. Each sensor's detector list holds only the methods
# under 1 s per window (median over its truth jobs), ranked best first by
# accuracy: the mean per-job percentile of truth RMSE x (truth points /
# reached)^2 (a detector's best variant per job). A tier runs the first top_n:
# fastest the top 5, fast the top 10, medium the top 20, slow all of them.
# Same RANSAC and sub-cells, so a tier reuses the results of the tiers below it.
# The cross-check compares the top CROSS_COMPARED of the detectors run (one configuration each), the error
# where at least 3 agree: over 98 server truth jobs (2027-01-01) 3 agreeing of 10 gave 1.7 % lower truth RMSE
# than 3 of the top 5 (HV 3.6 %), and more agreeing (4-7 of 10) no lower, with fewer points and truth points reached
CROSS_COMPARED = 10
MODES = {'fastest': {'top_n': 5, 'agree': 3},
         'fast': {'top_n': 10, 'agree': 3},
         'medium': {'top_n': 20, 'agree': 3},
         'slow': {'top_n': 30, 'agree': 3}}
MODE_ALIASES = {'accurate': 'fast', 'most accurate': 'medium'}      # the earlier names
# The run window offers the tiers up to medium (the top 20 of the ranked list): no slow
# tier; its tiers and auto steps all run in the output folder, each adding the next
# detectors down the list (the ones run before are reused there).
RUN_MODES = ('fastest', 'fast', 'medium')
# Auto: a ladder up the ranked list. Each step runs the top N and asks K of
# them to agree; it passes when the cross-check is reliable and the final
# points fill at least AUTO_TILE_SHARE of the sub-tiles (finest level), else
# the next step runs (the same cache: only the new detectors run).
AUTO_STEPS = [(3, 2), (5, 3), (10, 3), (20, 3)]       # (top N, K agreeing; of the top CROSS_COMPARED)
AUTO_TILE_SHARE = 0.8
AUTO_LOW, AUTO_HIGH = 0.8, 0.4                         # rigid share: little / strong distortion (reported)


def auto_step_name(i: int) -> str:
    n, k = AUTO_STEPS[i]
    return f'auto_top{n}_agree{k}'


AUTO_MAX = 20                       # auto's largest step, the run window's limit (its medium tier: no slow)


def auto_steps(max_detectors: int = AUTO_MAX) -> List[Tuple[int, int]]:
    """The auto ladder up to max_detectors: the steps of AUTO_STEPS below it,
    then the top max_detectors with the agreement of the step it cuts short
    (8: top 3 / 2, 5 / 3, then 8 / 5); never more than AUTO_MAX."""
    m = max(2, min(int(max_detectors or AUTO_MAX), AUTO_MAX))
    out = [(n, k) for n, k in AUTO_STEPS if n < m]
    nxt = next(((n, k) for n, k in AUTO_STEPS if n >= m), AUTO_STEPS[-1])
    return out + [(m, min(nxt[1], m))]


def auto_name(n: int, k: int) -> str:
    """An auto step's name: auto_top<N>_agree<K>."""
    return f'auto_top{int(n)}_agree{int(k)}'


def step_passes(out_dir: str, tile_share: float = AUTO_TILE_SHARE) -> Tuple[bool, str]:
    """(passed, why) of a finished auto step from its CROSS_SUMMARY.csv."""
    import pandas as pd
    try:
        c = pd.read_csv(os.path.join(out_dir, 'CROSS_SUMMARY.csv'))
    except (OSError, ValueError):
        return False, 'no cross-check result'
    if not len(c):
        return False, 'no cross-check result'
    r = c.iloc[0].to_dict()
    lv = sorted([int(m.group(1)) for k in r for m in [re.match(r'final_tiles_ok_(\d+)px$', k)] if m])
    sfx = f'_{lv[0]}px' if lv else ''
    ok, tot = r.get(f'final_tiles_ok{sfx}'), r.get(f'final_tiles{sfx}')
    if not bool(r.get('reliable')):
        return False, 'the top detectors do not agree on enough of the scene (not reliable)'
    if ok is None or tot is None or pd.isna(ok) or not tot:
        return False, 'no final points'
    share = float(ok) / float(tot)
    if share < tile_share:
        return False, f'final points in {int(ok)} of {int(tot)} sub-tiles ({100 * share:.0f} % < {100 * tile_share:.0f} %)'
    return True, f'final points in {int(ok)} of {int(tot)} sub-tiles ({100 * share:.0f} %), reliable'


def rigid_share(out_dir: str) -> Optional[float]:
    """The rigid share a finished run's cross-check found (CROSS_SUMMARY.csv:
    the coarsest agreement level), or None."""
    import pandas as pd
    try:
        c = pd.read_csv(os.path.join(out_dir, 'CROSS_SUMMARY.csv'))
    except (OSError, ValueError):
        return None
    cols = sorted([k for k in c.columns if k.startswith('rigid_share')],
                  key=lambda k: int(re.search(r'(\d+)px', k).group(1)) if re.search(r'(\d+)px', k) else 0)
    vals = [float(c[k].dropna().iloc[0]) for k in reversed(cols) if c[k].notna().any()]
    return vals[0] if vals else None


def auto_next(share: Optional[float]) -> Tuple[Optional[str], str]:
    """(the next preset after the fastest, or None to stop; why) by the rigid share."""
    if share is None:
        return 'fast', 'no rigid share (no cross-check): fast to be safe'
    if share >= AUTO_LOW:
        return None, (f'{100 * share:.0f} % of the points fit one offset: little or no distortion -- the fastest '
                      f'result stands (load its _128px_rigid or _128px final points)')
    if share >= AUTO_HIGH:
        return 'fast', f'{100 * share:.0f} % fit one offset: moderate distortion -- fast (top 10)'
    return 'medium', f'only {100 * share:.0f} % fit one offset: strong distortion -- medium (top 20)'


SENSORS: Dict[str, Dict] = {
    'MV': {'detectors': ['disk', 'imw-xoftr', 'imw-sfd2-nn', 'imw-topicfm', 'imw-liftfeat-nn', 'imw-eloftr', 'imw-dkm', 'dog', 'imw-aliked-lg', 'imw-minima-loftr', 'imw-darkfeat-nn', 'sift', 'imw-xfeat-lg', 'imw-sp-lg', 'loftr', 'hessian', 'gftt', 'imw-lanet-nn', 'imw-xfeat-dense', 'dedode', 'loftr-windoornew', 'imw-sp-nn', 'imw-ripe-nn', 'imw-alike-nn', 'loftr-windoor', 'keynet'],
           'window_sizes': [1024], 'band_hint': 'band3 (650 nm)',
           'cloud_method_MV': 'omnicloudmask', 'cloud_bands': ['band5', 'band4', 'band6'],
           # 24 and 48 px agreement cells (1.1 and 2.2 km): 48 px 2.6 % lower truth RMSE than 96 px in the MV
           # jobs, 24 px as good as 48, 12 px no better (98 server truth jobs, 2027-01-01)
           'cross_cell_px': [24, 48],
           'note': 'MX-VNIR: 1024 px windows (better than 2048 in every MV job); clouds by OmniCloudMask on bands '
                   '5, 4, 6. From jobs 1066-1069: disk, MINIMA-RoMa / -LoFTR and loftr were in the top 10 most '
                   'often; the fast list is the ones at 1-3 min per pass among the top 20.'},
    'HV': {'detectors': ['imw-minima-roma', 'imw-dkm', 'imw-gim-roma', 'imw-xoftr', 'dog', 'disk', 'imw-minima-loftr', 'imw-roma', 'imw-aspanformer', 'imw-rdd-nn', 'imw-eloftr', 'imw-topicfm', 'imw-ripe-nn', 'imw-lanet-nn', 'sift', 'imw-darkfeat-nn', 'keynet', 'hessian', 'gftt', 'imw-xfeat-lg', 'imw-d2net-nn', 'imw-sfd2-nn', 'imw-aliked-lg', 'imw-rord-nn', 'imw-liftfeat-nn', 'imw-r2d2-nn', 'imw-alike-nn', 'imw-xfeat-dense', 'dedode', 'imw-sp-lg', 'imw-sp-nn', 'loftr', 'loftr-windoornew', 'loftr-windoor', 'imw-sp-sg'],
           'window_sizes': [512], 'band_hint': 'the band you benchmarked (e.g. band30)',
           # 12 and 24 px agreement cells (3.8 and 7.6 km at 315 m): 12 px 1.1 % lower truth RMSE than 24 px (11 of
           # 19 HV jobs); 64 / 128 px were 20 / 40 km (98 server truth jobs, 2027-01-01)
           'cross_cell_px': [12, 24],
           'note': 'HyS-VNIR: 512 px windows; clouds by the VNIR tests.'},
    'HS': {'detectors': ['imw-gim-roma', 'imw-minima-roma', 'disk', 'imw-minima-loftr', 'imw-topicfm', 'dog', 'imw-darkfeat-nn', 'imw-roma', 'imw-xoftr', 'imw-eloftr', 'imw-xfeat-lg', 'imw-dkm', 'imw-lanet-nn', 'sift', 'keynet', 'imw-aliked-lg', 'imw-sfd2-nn', 'imw-liftfeat-nn', 'imw-d2net-nn', 'imw-rdd-nn', 'gftt', 'dedode', 'imw-r2d2-nn', 'imw-rord-nn', 'hessian', 'imw-alike-nn', 'imw-xfeat-dense', 'imw-sp-lg', 'loftr-windoornew', 'imw-sp-nn', 'loftr-windoor', 'imw-aspanformer', 'imw-ripe-nn', 'loftr'],
           'window_sizes': [512], 'band_hint': 'near 1250, 1650 or 2200 nm (e.g. band28), not 1380 / 1900 nm',
           # 12 px agreement cells: 9 % lower truth RMSE than 24 px (better in 12 of 16 HS jobs; 48 and 96 px no
           # better), the 98 server truth jobs of 2027-01-01
           'cross_cell_px': [12, 24],
           'note': 'HyS-SWIR: 512 px windows; clouds by the SWIR tests. RoMa / MINIMA-RoMa reached 16 of 16 truth '
                   'points.'},
    'C3': {'detectors': ['disk', 'imw-xoftr', 'imw-sfd2-nn', 'imw-topicfm', 'imw-liftfeat-nn', 'imw-eloftr', 'imw-dkm', 'dog', 'imw-aliked-lg', 'imw-minima-loftr', 'imw-darkfeat-nn', 'sift', 'imw-xfeat-lg', 'imw-sp-lg', 'loftr', 'hessian', 'gftt', 'imw-lanet-nn', 'imw-xfeat-dense', 'dedode', 'loftr-windoornew', 'imw-sp-nn', 'imw-ripe-nn', 'imw-alike-nn', 'loftr-windoor', 'keynet'],
           'window_sizes': [1024], 'band_hint': 'the MX band you benchmarked (PAN: band1)',
           'cloud_method_MV': 'omnicloudmask',
           'note': 'Cartosat-3 (MX / PAN): no benchmark yet; the detectors that did best on G1A MV as a start. '
                   'References: C1 over India, L8 elsewhere (the run window chooses by the scene centre).'},
    'ML': {'detectors': ['imw-minima-roma', 'imw-sfd2-nn', 'imw-rdd-nn', 'imw-gim-roma', 'disk', 'imw-darkfeat-nn', 'imw-topicfm', 'imw-d2net-nn', 'imw-ripe-nn', 'imw-roma', 'dog', 'imw-xoftr', 'imw-eloftr', 'dedode', 'imw-dkm', 'imw-minima-loftr', 'sift', 'keynet', 'imw-alike-nn', 'imw-aliked-lg', 'imw-aspanformer', 'hessian', 'gftt', 'imw-liftfeat-nn', 'imw-lanet-nn', 'imw-rord-nn', 'imw-xfeat-lg', 'imw-xfeat-dense', 'loftr-windoornew', 'imw-gim-dkm', 'loftr', 'loftr-windoor', 'imw-sp-sg', 'imw-sp-lg', 'imw-rdd-dense', 'imw-sp-nn'],
           'window_sizes': [512], 'band_hint': 'not band1 (7.35 um) or band6 (13.25 um)',
           # 12 and 24 px agreement cells (14 and 28 km at 1.2 km): 24 px the best tested, 48 px 1.8 % and 96 px 3.1 %
           # higher truth RMSE (9 ML jobs); 64 / 128 px were 75 / 150 km (98 server truth jobs, 2027-01-01)
           'cross_cell_px': [12, 24],
           'note': 'MX-LWIR: ranked on its own 8 truth jobs (up to 1690); gradient window preparation '
                   '(thermal against optical); clouds by the infrared tests.'},
}


# Per detector, the one setup (variant, matcher and their settings) that did
# best for the sensor over its truth jobs (the best mean per-job percentile of
# truth RMSE x (truth points / reached)^2, among setups run in at least half
# of the jobs), so a run tries exactly that setup per detector: not every
# matcher (disk ran smnn, lgm, ada, mnn, ... before), and the settings the
# ranking was measured with (the imcui keypoint methods at keypoint threshold
# 0.2, 'kt0p2', not imcui's own 0.015; SMNN at 0.9, FGINN with its mutual check).
IMCUI_KEYPOINT = ('imw-sp-lg', 'imw-sp-nn', 'imw-sp-sg', 'imw-aliked-lg', 'imw-alike-nn', 'imw-r2d2-nn',
                  'imw-rord-nn', 'imw-d2net-nn', 'imw-sfd2-nn', 'imw-rdd-nn', 'imw-liftfeat-nn', 'imw-ripe-nn',
                  'imw-darkfeat-nn', 'imw-lanet-nn')
IMCUI_KT = 0.2
# Threshold tests 1694-1733 (MV 14, HV 6, HS 4, ML 2 jobs): SuperPoint, LiftFeat and LANet
# do best at imcui's own 0.015 (SuperPoint at 0.2 had 1.5-3.5x its best error); RDD is flat
# (0.2 kept); the others find the same points at any value.
IMCUI_KT_BY = {'imw-sp-lg': 0.015, 'imw-sp-nn': 0.015, 'imw-sp-sg': 0.015,
               'imw-liftfeat-nn': 0.015, 'imw-lanet-nn': 0.015}
KT_TEST_VALUES = [0.015, 0.05, 0.1, 0.2, 0.3]      # the full window's threshold test: imcui's own, ..., the one in use
# The methods the keypoint threshold changes (jobs 1694 / 1695: SuperPoint, LANet,
# LiftFeat, RDD moved; ALIKE, ALIKED, D2Net, DarkFeat, RIPE, RoRD, SFD2 gave the same
# points at every value); R2D2 not yet tested. The threshold test runs only these.
KT_TEST_METHODS = ('imw-sp-lg', 'imw-sp-nn', 'imw-sp-sg', 'imw-lanet-nn', 'imw-liftfeat-nn', 'imw-rdd-nn',
                   'imw-r2d2-nn')


def _imcui(extra: Dict[str, Dict]) -> Dict[str, Dict]:
    """The imcui keypoint methods at the measured keypoint threshold, plus each
    sensor's best extra settings (multiscale 'fm1', sub-pixel 'fsp1')."""
    out = {d: {'api.detect_threshold': [IMCUI_KT_BY.get(d, IMCUI_KT)]} for d in IMCUI_KEYPOINT}
    for d, v in extra.items():
        out[d] = dict(out.get(d, {}), **v)
    return out


BEST_METHOD: Dict[str, Dict] = {
    'MV': {'matchers': {'dedode': 'lgm', 'disk': 'smnn', 'dog': 'lgm', 'gftt': 'smnn', 'hessian': 'ada', 'keynet': 'lgm', 'sift': 'fginn'},
           'detector_params': {'dedode': {'detector_weights': ['L-upright'], 'descriptor_weights': ['B-upright']}, 'disk': {'checkpoint': ['epipolar']}, 'dog': {'descriptor': ['hardnet']},
                               'sift': {'fginn.mutual': [True]},
                               **_imcui({'imw-alike-nn': {'feature.sub_pixel': [True]}, 'imw-rord-nn': {'feature.multiscale': [True]}})}},
    'HS': {'matchers': {'dedode': 'lgm', 'disk': 'smnn', 'dog': 'smnn', 'gftt': 'smnn', 'hessian': 'smnn', 'keynet': 'lgm', 'sift': 'fginn'},
           'detector_params': {'dedode': {'detector_weights': ['L-C4-v2'], 'descriptor_weights': ['B-upright']}, 'disk': {'checkpoint': ['epipolar']}, 'dog': {'descriptor': ['hardnet']},
                               'sift': {'fginn.mutual': [True]},
                               **_imcui({'imw-alike-nn': {'feature.multiscale': [True], 'feature.sub_pixel': [True]}})}},
    'HV': {'matchers': {'dedode': 'lgm', 'disk': 'mnn', 'dog': 'lgm', 'gftt': 'mnn', 'hessian': 'smnn', 'keynet': 'ada', 'sift': 'smnn'},
           'detector_params': {'dedode': {'detector_weights': ['L-C4'], 'descriptor_weights': ['B-upright']}, 'disk': {'checkpoint': ['depth']}, 'dog': {'descriptor': ['hardnet']},
                               **_imcui({'imw-alike-nn': {'feature.multiscale': [True]}, 'imw-rord-nn': {'feature.multiscale': [True]}})}},
    'C3': {'matchers': {'dedode': 'lgm', 'disk': 'smnn', 'dog': 'lgm', 'gftt': 'smnn', 'hessian': 'ada', 'keynet': 'lgm', 'sift': 'fginn'},
           'detector_params': {'dedode': {'detector_weights': ['L-upright'], 'descriptor_weights': ['B-upright']}, 'disk': {'checkpoint': ['epipolar']}, 'dog': {'descriptor': ['hardnet']},
                               'sift': {'fginn.mutual': [True]},
                               **_imcui({'imw-alike-nn': {'feature.sub_pixel': [True]}, 'imw-rord-nn': {'feature.multiscale': [True]}})}},
    # ML: the kornia detectors as HS (too few ML jobs ran them); the imcui ones from its own 7 jobs
    'ML': {'matchers': {'dedode': 'lgm', 'disk': 'smnn', 'dog': 'smnn', 'gftt': 'smnn', 'hessian': 'smnn', 'keynet': 'lgm', 'sift': 'fginn'},
           'detector_params': {'dedode': {'detector_weights': ['L-C4-v2'], 'descriptor_weights': ['B-upright']}, 'disk': {'checkpoint': ['epipolar']}, 'dog': {'descriptor': ['hardnet']},
                               'sift': {'fginn.mutual': [True]},
                               **_imcui({'imw-alike-nn': {'feature.sub_pixel': [True]}, 'imw-rord-nn': {'feature.multiscale': [True]}})}},
}


# The ranking the built-in lists come from; a presets file written for an
# earlier one keeps its own settings but not its detector lists.
PRESETS_VERSION = '2027-01-01c'
RANKED_KEYS = ('detectors',)
RESET_KEYS = ('cross_cell_px',)        # defaults changed since: a presets file from before takes the current ones
GONE_KEYS = ('fast_detectors', 'slow_detectors')       # no longer used
LOAD_NOTE = ''


def load(path: Optional[str] = None) -> Dict[str, Dict]:
    """{sensor: preset} = COMMON + SENSORS + the presets file (per sensor, key
    by key). A file from an earlier ranking (no or another _version) keeps its
    settings, but the detector lists are the current ones (LOAD_NOTE says so)."""
    global LOAD_NOTE
    LOAD_NOTE = ''
    out = {s: {**copy.deepcopy(COMMON), **copy.deepcopy(v)} for s, v in SENSORS.items()}
    path = PRESETS_FILE if path is None else path
    if path and os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            user = json.load(f)
        current = isinstance(user, dict) and user.get('_version') == PRESETS_VERSION
        dropped = []
        for s, v in (user or {}).items():
            if isinstance(v, dict):
                v = {k: x for k, x in v.items() if k not in GONE_KEYS}
                if not current and s in SENSORS:          # a sensor of the file's own keeps its list
                    dropped += [s for k in RANKED_KEYS + RESET_KEYS if k in v and v[k] != out.get(s, {}).get(k)]
                    v = {k: x for k, x in v.items() if k not in RANKED_KEYS + RESET_KEYS}
                out[s] = {**out.get(s, copy.deepcopy(COMMON)), **v}
        if dropped:
            LOAD_NOTE = (f'{os.path.basename(path)} is from an earlier ranking: its detector lists and agreement '
                         f'cells for '
                         f'{", ".join(sorted(set(dropped)))} are replaced by the current ones ({PRESETS_VERSION}); '
                         f'its other settings are kept. Write it again (Presets file…) to edit the current lists.')
    return out


INDIA_REGION = (68.0, 6.0, 98.0, 38.0)          # lon_min, lat_min, lon_max, lat_max: where the C1 references apply
META_SENSORS = {'MX-VNIR': 'MV', 'HYS-VNIR': 'HV', 'HYS-SWIR': 'HS', 'MX-LWIR': 'ML', 'MX': 'C3', 'PAN': 'C3',
                'CARTOSAT-3': 'C3', 'C3': 'C3'}


_NOT_IMAGE = re.compile(r'(mask|cloud|browse|quick_?look|thumb|preview|overview|(^|[_\-. ])ql([_\-. ]|$))', re.I)
_INPUT_NOTES: Dict[str, str] = {}


def input_raster(path: str) -> Tuple[str, str]:
    """(the image to match, a note) for an input: a file as it is; a NISAR
    scene folder (an .h5 in it) as it is; a G1A product (or request) folder:
    its GeoTIFF, beside its .txt / .xml metadata (one folder down too: a
    request folder holding the product folder). Masks, browse and quicklook
    images are left out; of several, the largest (named in the note).
    FileNotFoundError when the folder has neither."""
    import glob
    p = os.path.abspath(path or '')
    if not path or not os.path.isdir(p):
        return path, ''
    if glob.glob(os.path.join(p, '*.h5')) or glob.glob(os.path.join(p, '*.hdf5')):
        return path, ''
    tifs = []
    for pat in ('*', os.path.join('*', '*')):
        for ext in ('.tif', '.tiff', '.TIF', '.TIFF'):
            tifs += glob.glob(os.path.join(p, pat + ext))
        tifs = [t for t in dict.fromkeys(tifs) if os.path.isfile(t)
                and not _NOT_IMAGE.search(os.path.splitext(os.path.basename(t))[0])]
        if tifs:
            break
    if not tifs:
        raise FileNotFoundError(f'No .h5 and no .tif in {path} (nor in its folders)')
    tifs.sort(key=lambda t: (-os.path.getsize(t), t))
    note = f'input folder {path}: the image {tifs[0]}'
    if len(tifs) > 1:
        note += (f' (the largest of {len(tifs)}: ' + ', '.join(os.path.basename(t) for t in tifs[:6])
                 + (' ...' if len(tifs) > 6 else '') + '; choose the file itself for another)')
    _INPUT_NOTES[tifs[0]] = note
    return tifs[0], note


def sensor_of(path: str) -> str:
    """MV / HV / HS / ML / C3 of an input: from its G1A file name, else from
    the product's metadata beside it (BAND_META.txt: Sensor / SatID; a
    Cartosat-3 product -> C3); '' when neither says."""
    try:
        path = input_raster(path)[0]          # a product folder: its image (named by sensor, metadata beside)
    except OSError:
        pass
    m = re.search(r'G1A_?(MV|HV|HS|ML)(?=[_0-9A-Z])', os.path.basename(path or ''))
    if m:
        return m.group(1)
    if re.search(r'(^|[_\-/\\])C3[A-Z]{2}', os.path.basename(path or '').upper()):
        return 'C3'
    meta = product_meta(path)
    for key in ('Sensor', 'SensorName', 'SatID', 'SatelliteID', 'Satellite', 'Mission'):
        v = str(meta.get(key, '')).strip().upper()
        if v in META_SENSORS:
            return META_SENSORS[v]
        if v in ('MV', 'HV', 'HS', 'ML'):
            return v
    return ''


_IMAGE_EXTS = ('.tif', '.tiff', '.img', '.vrt', '.jp2')
_META_MAX_BYTES = 20_000_000


def _product_key(stem: str) -> str:
    """The part of an image's name its metadata files share: the G1A product ID
    (G1AHS026111205EX000006 of G1AHS026111205EX000006_S081557_..._ort), else
    the name up to its last '_' word, else the name."""
    s = stem.lower()
    m = re.match(r'(g1a_?[a-z]{2}[0-9a-z]{6,})', s)
    if m:
        return m.group(1)
    return s.rsplit('_', 1)[0] if '_' in s and len(s.rsplit('_', 1)[0]) >= 8 else s


def meta_files(path: str, exts=('.txt', '.xml')) -> List[str]:
    """The metadata files (.txt / .xml) of the image `path` (a tif, or a product
    folder: its image) in the tif's own folder only, best first: files named
    after the product (its ID or the tif's name); then, when the folder holds
    only this image, its other .txt / .xml (BAND_META.txt). Not the GDAL
    .aux.xml, nor files over 20 MB."""
    if not path:
        return []
    try:
        path = input_raster(path)[0]
    except OSError:
        return []
    p = os.path.abspath(path)
    here = p if os.path.isdir(p) else os.path.dirname(p)
    if not os.path.isdir(here):
        return []
    stem = os.path.splitext(os.path.basename(p))[0].lower()
    key = _product_key(stem)
    folders = [here]                      # the tif's own folder only
    exts = tuple(e.lower() for e in exts)
    named, generic = [], []
    try:
        own_images = [f for f in os.listdir(here) if f.lower().endswith(_IMAGE_EXTS)
                      and not _NOT_IMAGE.search(os.path.splitext(f)[0])]
    except OSError:
        own_images = []
    alone = len(own_images) <= 1
    for d in dict.fromkeys(folders):
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for n in names:
            low = n.lower()
            f = os.path.join(d, n)
            if not low.endswith(exts) or low.endswith('.aux.xml') or not os.path.isfile(f):
                continue
            try:
                if os.path.getsize(f) > _META_MAX_BYTES:
                    continue
            except OSError:
                continue
            if low.startswith(stem) or low.startswith(key):
                named.append(f)
            elif d == here and alone:
                generic.append(f)
    # BAND_META.txt first among the folder's generic files
    generic.sort(key=lambda f: (os.path.basename(f).lower() != 'band_meta.txt',))
    return named + generic


def product_meta(path: str) -> Dict[str, str]:
    """The product's key = value metadata (BAND_META.txt, <product>_meta.txt
    ...: meta_files) of an input, as key: value ({} when there is none)."""
    for p in meta_files(path, ('.txt',)):
        try:
            import automatch_target as TG
            meta = TG.read_band_meta(p)
        except Exception:
            continue
        if meta:
            return meta
    return {}


TXT_RES_KEYS = ('OutputResolutionAcross',)          # the product's .txt metadata (key = value)
XML_RES_TAGS = ('OUTPUT_RESOLUTION',)               # the product's .xml metadata


def _res_value(v) -> Optional[float]:
    m = re.match(r'\s*([0-9]+(?:\.[0-9]+)?)\s*(m|metres?|meters?|km)?\s*$', str(v), re.I)
    if not m:
        return None
    x = float(m.group(1)) * (1000.0 if (m.group(2) or '').lower() == 'km' else 1.0)
    return x if 1.0 <= x <= 5000.0 else None        # metres; a value in degrees is left out


def meta_resolution(path: str) -> Tuple[Optional[float], str]:
    """(pixel size in metres, where it came from) from the product's own
    metadata (meta_files: in the tif's folder): a .txt with OutputResolutionAcross = <m>, else an .xml
    with OUTPUT_RESOLUTION (element or attribute); (None, '') when neither."""
    def files(ext):
        return meta_files(path, (ext,))
    for f in files('.txt'):
        try:
            with open(f, encoding='utf-8', errors='replace') as h:
                for line in h:
                    k, sep, v = line.partition('=')
                    if sep and k.strip() in TXT_RES_KEYS:
                        x = _res_value(v)
                        if x:
                            return round(x, 3), f'{k.strip()} in {os.path.basename(f)}'
        except OSError:
            continue
    for f in files('.xml'):
        try:
            with open(f, encoding='utf-8', errors='replace') as h:
                text = h.read(4_000_000)
        except OSError:
            continue
        for tag in XML_RES_TAGS:
            m = (re.search(rf'<(?:\w+:)?{tag}\b[^>]*>\s*([^<]+?)\s*<', text, re.I)
                 or re.search(rf'\b{tag}\s*=\s*["\']([^"\']+)["\']', text, re.I))
            x = _res_value(m.group(1)) if m else None
            if x:
                return round(x, 3), f'{tag} in {os.path.basename(f)}'
    return None, ''


def scene_centre(path: str) -> Optional[Tuple[float, float]]:
    """(lon, lat) of the input's centre: from its metadata, else its raster bounds."""
    meta = product_meta(path)
    for lon_k, lat_k in (('StripCenterLon', 'StripCenterLat'), ('StripCentreLon', 'StripCentreLat'),
                         ('SceneCenterLon', 'SceneCenterLat'), ('ProdCenterLon', 'ProdCenterLat')):
        try:
            return float(meta[lon_k]), float(meta[lat_k])
        except (KeyError, ValueError):
            pass
    try:
        import rasterio as rio
        from pyproj import CRS, Transformer
        with rio.open(path) as src:
            b, crs = src.bounds, src.crs
        x, y = (b.left + b.right) / 2.0, (b.top + b.bottom) / 2.0
        if crs is None:
            return None
        if CRS.from_user_input(crs).is_geographic:
            return x, y
        return Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True).transform(x, y)
    except Exception:
        return None


def reference_for(path: str, ref_l8: str, ref_c1: str = '', region=INDIA_REGION) -> Tuple[str, str]:
    """(reference folder, why): the C1 references when the scene centre lies
    in the Indian region and a C1 folder is given, else the L8 ones."""
    if not ref_c1:
        return ref_l8, 'L8 (no C1 folder given)'
    c = scene_centre(path)
    if c is None:
        return ref_l8, 'L8 (scene centre unknown)'
    lon, lat = c
    if region[0] <= lon <= region[2] and region[1] <= lat <= region[3]:
        return ref_c1, f'C1 (scene centre {lon:.2f}, {lat:.2f} in the Indian region)'
    return ref_l8, f'L8 (scene centre {lon:.2f}, {lat:.2f} outside the Indian region)'


def parse_levels(text: str) -> List[int]:
    """'64, 128' -> [64, 128]; '' or '0' -> [0] (off)."""
    out = [int(float(t)) for t in re.split(r'[,\s;]+', str(text or '').strip()) if t]
    return out or [0]


def parse_bands(text: str) -> List[str]:
    """'28, band30 5' -> ['band28', 'band30', 'band5']."""
    out = []
    for t in re.split(r'[,\s;]+', str(text or '').strip()):
        if t:
            out.append(f'band{int(t)}' if t.isdigit() else t)
    return out


# Pixel size (m) per G1A sensor, as set in RIVAL: the working resolution of a
# lon/lat input (an _ort / _sys product), whose pixel size is in degrees.
# MV: 6 bands 485-860 nm; HS: 256 bands 900-2500 nm; HV: 158 bands 375-1000 nm;
# ML: 6 bands 7350-13250 nm.
SENSOR_RES_M = {'MV': 42.0, 'HS': 191.0, 'HV': 320.0, 'ML': 1180.0}


# Median seconds per window of each detector, over every uploaded job with a
# truth ranking up to 1695 (all sensors): the fallback when the uploaded logs
# are not there (detector_seconds reads them).
DETECTOR_SECONDS = {
    'loftr-windoor': 0.12, 'loftr-windoornew': 0.15, 'sift': 0.34, 'dog': 0.34, 'imw-sp-nn': 0.34, 'gftt': 0.36,
    'disk': 0.37, 'hessian': 0.37, 'imw-lanet-nn': 0.39, 'imw-alike-nn': 0.39, 'imw-xfeat-dense': 0.43,
    'imw-darkfeat-nn': 0.45, 'imw-liftfeat-nn': 0.50, 'imw-sfd2-nn': 0.50, 'keynet': 0.52, 'imw-xoftr': 0.57,
    'imw-eloftr': 0.58, 'loftr': 0.60, 'dedode': 0.61, 'imw-xfeat-lg': 0.63, 'imw-sp-lg': 0.63,
    'imw-aliked-lg': 0.66, 'imw-minima-loftr': 0.67, 'imw-topicfm': 0.77, 'imw-ripe-nn': 0.85, 'imw-r2d2-nn': 0.86,
    'imw-dkm': 0.90, 'imw-sp-sg': 0.91, 'imw-rdd-nn': 1.02, 'imw-roma': 1.02, 'imw-minima-roma': 1.04,
    'imw-gim-roma': 1.04, 'imw-aspanformer': 1.19, 'imw-d2net-nn': 1.43, 'imw-rord-nn': 1.55, 'imw-gim-dkm': 1.72,
    'imw-dad-roma': 1.83, 'imw-rdd-dense': 7.71, 'imw-omniglue': 21.43}
SPEED_LIMITS_S = {'fast': 2.0, 'medium': 5.0}           # fast <= 2 s per window < medium <= 5 s < slow
LOG_DIR = os.path.join(HERE, 'log')                     # the uploaded logs (TRUTH_RANKING_<job>.csv)
_SECONDS_CACHE: Dict[str, Tuple] = {}


def _base_detector(name: str) -> str:
    """A detector's family name (disk for disk_epipolar, keynet for keynet-fm1 ...)."""
    d = re.sub(r'[-_](kt\d+(?:p\d+)?|fm1|fsp1).*$', '', str(name))
    return re.sub(r'^(disk|dog|dedode)_.*$', r'\1', d)


def seconds_by_job(log_dir: str = '') -> List[Tuple[str, str, float]]:
    """[(job, detector, median seconds per window of its rows in that job)]
    from every TRUTH_RANKING_<job>.csv in log_dir (default LOG_DIR)."""
    import glob
    out: List[Tuple[str, str, float]] = []
    try:
        import pandas as pd
    except ImportError:
        return out
    for f in sorted(glob.glob(os.path.join(log_dir or LOG_DIR, 'TRUTH_RANKING_*.csv'))):
        job = os.path.basename(f)[len('TRUTH_RANKING_'):-4]
        try:
            t = pd.read_csv(f, usecols=['detector', 'sec_per_window']).dropna()
        except (OSError, ValueError):
            continue
        t = t[t['sec_per_window'] > 0]
        for det, v in t.assign(detector=t['detector'].map(_base_detector)).groupby('detector')['sec_per_window']:
            out.append((job, det, float(v.median())))
    return out


def detector_seconds(log_dir: str = '', min_jobs: int = 3) -> Tuple[Dict[str, float], str]:
    """(median seconds per window of each detector, where from): from the
    uploaded logs (every TRUTH_RANKING_<job>.csv in log_dir, default LOG_DIR:
    each detector's median per job, then the median over the jobs; at least
    min_jobs jobs), else DETECTOR_SECONDS. Re-read when a file is added or
    changed."""
    import glob
    d = log_dir or LOG_DIR
    files = sorted(glob.glob(os.path.join(d, 'TRUTH_RANKING_*.csv')))
    stamp = tuple((f, os.path.getmtime(f)) for f in files)
    hit = _SECONDS_CACHE.get(d)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]
    per: Dict[str, List[float]] = {}
    rows = seconds_by_job(d)
    jobs = len({r[0] for r in rows})
    for _, det, v in rows:
        per.setdefault(det, []).append(v)
    import statistics
    out = {k: round(statistics.median(v), 3) for k, v in per.items() if len(v) >= min_jobs}
    if out:
        res = (out, f'median seconds per window over {jobs} uploaded job(s) in {d}')
    else:
        res = (dict(DETECTOR_SECONDS), 'the built-in table (no uploaded logs found)')
    _SECONDS_CACHE[d] = (stamp, res[0], res[1])
    return res


SLOW_EXCEPTION_S = 10.0       # a detector up to this slow counts as medium when it ranks well on accuracy
SLOW_EXCEPTION_TOP = 20       # ranks well: in the top this many on accuracy alone (accuracy_ranks)
_RANK_CACHE: Dict[str, Tuple] = {}


def accuracy_ranks(log_dir: str = '', min_jobs: int = 3) -> Dict[str, int]:
    """{detector: rank} on accuracy alone over the uploaded logs (every
    TRUTH_RANKING_<job>.csv in log_dir, default LOG_DIR): per job, each
    detector's best variant by truth RMSE x (truth points / reached)^2 (missed
    points count) as a percentile among the job's detectors; the mean over the
    jobs (at least min_jobs); 1 = the most accurate. Whatever its time."""
    import glob
    d = log_dir or LOG_DIR
    files = sorted(glob.glob(os.path.join(d, 'TRUTH_RANKING_*.csv')))
    stamp = tuple((f, os.path.getmtime(f)) for f in files)
    hit = _RANK_CACHE.get(d)
    if hit and hit[0] == stamp:
        return hit[1]
    pct: Dict[str, List[float]] = {}
    try:
        import pandas as pd
        for f in files:
            try:
                t = pd.read_csv(f, usecols=['detector', 'truth_rmse_m', 'truth_reached', 'truth_total'])
            except (OSError, ValueError):
                continue
            t = t[(t['truth_reached'] > 0) & t['truth_rmse_m'].notna()]
            if t.empty:
                continue
            t = t.assign(detector=t['detector'].map(_base_detector),
                         score=t['truth_rmse_m'] * (t['truth_total'].max() / t['truth_reached']) ** 2)
            best = t.groupby('detector')['score'].min()
            for det, v in best.rank(pct=True).items():
                pct.setdefault(det, []).append(float(v))
    except ImportError:
        pct = {}
    mean = {k: sum(v) / len(v) for k, v in pct.items() if len(v) >= min_jobs}
    out = {k: i + 1 for i, k in enumerate(sorted(mean, key=mean.get))}
    _RANK_CACHE[d] = (stamp, out)
    return out


def speed_group(det: str, seconds: Optional[Dict[str, float]] = None,
                ranks: Optional[Dict[str, int]] = None) -> str:
    """fast / medium / slow by the measured seconds per window (slow when not
    measured). With ranks (accuracy_ranks): a slow detector up to
    SLOW_EXCEPTION_S that ranks in the top SLOW_EXCEPTION_TOP counts as medium."""
    t = (seconds if seconds is not None else detector_seconds()[0]).get(det)
    if t is None:
        return 'slow'
    g = 'fast' if t <= SPEED_LIMITS_S['fast'] else 'medium' if t <= SPEED_LIMITS_S['medium'] else 'slow'
    if g == 'slow' and ranks and t <= SLOW_EXCEPTION_S and ranks.get(det, 10 ** 6) <= SLOW_EXCEPTION_TOP:
        return 'medium'
    return g


def ranked_well(top: int = 20) -> List[str]:
    """Detectors in the top `top` of any sensor's ranked list (SENSORS)."""
    out: List[str] = []
    for s in SENSORS.values():
        out += [d for d in (s.get('detectors') or [])[:top] if d not in out]
    return out


# The window per sensor, and the larger one once the largest truth error passes a level:
# sensor: (window, larger window, switch above this error in km)
SENSOR_WINDOWS = {'MV': (1024, 2048, 20.0), 'HS': (512, 1024, 40.0), 'HV': (512, 1024, 80.0),
                  'ML': (512, 1024, 30.0), 'C3': (1024, 2048, 20.0)}


def window_for_truth(sensor: str, truth_csv: str, default: List[int]) -> Tuple[List[int], str]:
    """With a truth file: the sensor's window, or its larger one when the
    largest error of the manual points is above the sensor's level
    (SENSOR_WINDOWS); else the preset's. (windows, why)"""
    rule = SENSOR_WINDOWS.get(sensor)
    if not truth_csv or not rule or not os.path.exists(truth_csv):
        return list(default), ''
    try:
        import automatch_report as RP
        from automatch_job import truth_files_beside             # every band's file
        worst = max(float(RP.manual_stats(f).get('max_dist_m') or 0.0)
                    for f in (truth_files_beside(truth_csv) or [truth_csv])) / 1000.0
    except Exception:
        return list(default), ''
    small, big, level = rule
    if worst > level:
        return [big], f'window {big} px: the largest truth error {worst:.1f} km is above {level:g} km ({sensor})'
    return [small], f'window {small} px: the largest truth error {worst:.1f} km is within {level:g} km ({sensor})'


def truth_band(truth_csv: str) -> str:
    """The band a truth file's name carries (pts_band28.csv / pts_B28.csv), else ''."""
    m = re.search(r'(?:band_?|(?<=[_\-. ])b)(\d+)$', os.path.splitext(os.path.basename(truth_csv or ''))[0], re.I)
    return f'band{int(m.group(1))}' if m else ''


def job_for(sensor: str, input_path: str, reference_dir: str, output_dir: str, truth_csv: str = '',
            bands: Optional[List[str]] = None, max_error_km: Optional[float] = None, device: str = '',
            cloud: Optional[bool] = None, weights_dir: str = '', presets: Optional[Dict] = None,
            crispest: int = 0, top_n: Optional[int] = None, agree: Optional[int] = None,
            mode: str = 'fast', final_points: Optional[int] = None, temp_dir: str = '',
            cell_px: Optional[int] = None, cloud_conf: Optional[float] = None,
            subcell_px: Optional[List[int]] = None,
            ) -> Tuple[Dict, str]:
    """(job, note): the sensor's preset with this run's paths and the few
    things chosen in the window (search range without truth, device, clouds
    on / off) and the band(s): the user's; else, when asked, the crispest N;
    else the band in the truth file's name. No band at all is an error."""
    presets = presets or load()
    if sensor not in presets:
        raise ValueError(f'no preset for sensor {sensor!r}: one of {", ".join(presets)}')
    job = copy.deepcopy(presets[sensor])
    mode = MODE_ALIASES.get(mode, mode)
    if mode not in MODES:
        raise ValueError(f'mode {mode!r}: one of {", ".join(MODES)}')
    job.update(copy.deepcopy(MODES[mode]))
    note = job.pop('note', '')
    job.pop('band_hint', None)
    n = int(top_n or job.pop('top_n', 5) or 5)
    k = int(agree or job.pop('agree', 3) or 3)
    job.pop('top_n', None)
    job.pop('agree', None)
    job['detectors'] = list(job.get('detectors') or [])[:n]       # the sensor's list is ranked, best first
    bm = BEST_METHOD.get(sensor, {})              # one method per detector: its best matcher and variant
    dets = set(job['detectors'])
    if not job.get('matchers'):
        job['matchers'] = {d: [m] for d, m in bm.get('matchers', {}).items() if d in dets}
    if not job.get('detector_params'):
        job['detector_params'] = {d: v for d, v in bm.get('detector_params', {}).items() if d in dets}
    job['cross_top_n'] = min(n, len(job['detectors']) if job['detectors'] else n, CROSS_COMPARED)
    job['cross_min_agree'] = max(1, min(k, job['cross_top_n']))
    job.update(input_path=input_path, reference_dir=reference_dir, output_dir=output_dir)
    if truth_csv:
        job['truth_csv'] = truth_csv
        job['window_sizes'], why = window_for_truth(sensor, truth_csv, job.get('window_sizes') or [1024])
        if why:
            note = (note + ' ' if note else '') + f'[{why}]'
    if bands:                                # the user's bands, unless the truth file's name says others
        job.update(channels=list(bands), auto_bands=0, channels_from_truth=bool(truth_csv and truth_band(truth_csv)))
    elif crispest:                           # asked for: the N bands with the most detail
        job.update(channels=[], auto_bands=int(crispest), channels_from_truth=False)
    elif truth_csv and truth_band(truth_csv):
        job.update(channels=[], auto_bands=0, channels_from_truth=True)
    else:
        raise ValueError('name the band(s) to match (or tick crispest, or use a truth file named ..._band<n>.csv)')
    if max_error_km:
        job['max_expected_error_m'] = float(max_error_km) * 1000.0
    if device:
        job['device'] = device
    if cloud is not None:
        job['cloud_mask'] = 'on' if cloud else 'none'
    if cloud_conf:                           # a pixel is cloud only when the mask is this sure
        job['cloud_min_confidence'] = round(float(cloud_conf), 2)
    if weights_dir:
        job['weights_cache_dir'] = weights_dir
    if final_points is not None:
        job['final_points'] = int(final_points)
    if cell_px is not None:
        job['cross_cell_px'] = [int(v) for v in (cell_px if isinstance(cell_px, (list, tuple)) else [cell_px])]
    if subcell_px is not None:
        job['subcell_px'] = [int(v) for v in subcell_px if int(v) > 0]
    if temp_dir:
        job['temp_dir'] = temp_dir
    return job, note


def describe(p: Dict) -> str:
    """A preset in a few lines, for the window."""
    bands = 'yours' + (f" (suggested: {p['band_hint']})" if p.get('band_hint') else '')
    cloud = 'off' if p.get('cloud_mask') in (None, '', 'none') else 'on'
    n = int(p.get('top_n', 5) or 5)
    compared = f', the top {CROSS_COMPARED} of them compared' if n > CROSS_COMPARED else ''
    cells = p.get('cross_cell_px') or []
    return '\n'.join([
        f"Detectors (ranked; the first {n} run{compared}, the error where {p.get('agree', 3)} agree): "
        f"{', '.join(p.get('detectors') or [])}",
        f"Window: {', '.join(str(w) for w in p.get('window_sizes') or [])} px    Band(s): {bands}    "
        f"RANSAC: {', '.join(p.get('ransac_methods') or [])}    Sub-cells: "
        f"{', '.join(str(s) for s in p.get('subcell_px') or []) or 'off'}",
        f"Points for RIVAL: {p.get('cross_max_points')}    Agreement cells: "
        f"{', '.join(str(c) for c in cells) or 'off'} px    Clouds: {cloud}",
        p.get('note', '')])


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--write' in argv:
        if os.path.exists(PRESETS_FILE):
            print(f'{PRESETS_FILE} exists; edit it (delete it to start again from the built-in presets)')
            return 1
        with open(PRESETS_FILE, 'w', encoding='utf-8') as f:
            json.dump(load(''), f, indent=2)
        print(f'written: {PRESETS_FILE}')
        return 0
    for s, p in load().items():
        print(f'== {s}\n{describe(p)}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
