"""
What RIVAL would make of a job's final points, made here: for every
RIVAL_FINAL_<band>.csv and RIVAL_BEST_FINAL_*.csv of a job folder (or any
RIVAL CSV named)

    <job>/REPORT/<name>.shp / .shx / .dbf / .prj   the points (WGS 84) with
                                                   their errors as attributes
    <job>/REPORT/<name>_vectors.png                look vectors: an arrow per
                                                   point from input to reference
                                                   position, coloured by length
    <job>/REPORT/<name>_stats.csv                  RIVAL's statistics file of it
                                                   (Statistic, Value, Unit, Note)
    <job>/REPORT/REPORT_STATS.csv                  RIVAL's statistics per file:
                                                   n, mean / median / std of the
                                                   errors, RMSE (about zero),
                                                   CE90, largest error

The errors are RIVAL's as it computes them now (the mission team's
conventions): Ref - In; on the ground (true east / north on WGS84) for an
input in lon/lat, on its own grid for a projected one; CE90 the 90th
percentile of the radial errors (the circular-normal formula as ce90_nssda).
A CSV's DX_Err / DY_Err are taken as written, as RIVAL's consolidator takes
them (turned to Ref - In when written the other way round, as older files and
the mission team's own are); a CSV without them is measured from its
coordinates.

    python automatch_job.py report <job folder | RIVAL csv> [--all]
        --all: every RIVAL_*.csv of the folder, not only the FINAL ones

Made at the end of every job and by 'finish' and 'cross'; this command makes
them for a finished job. The shapefile is written here (no GDAL needed).
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import struct
import sys
import re
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

WGS84_PRJ = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
             'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')
FIELDS = [('ROW', 'N', 9, 0), ('IN_X', 'N', 18, 3), ('IN_Y', 'N', 18, 3), ('REF_X', 'N', 18, 3),
          ('REF_Y', 'N', 18, 3), ('DX_ERR', 'N', 14, 3), ('DY_ERR', 'N', 14, 3), ('DIST', 'N', 14, 3),
          ('REF_LON', 'N', 14, 7), ('REF_LAT', 'N', 14, 7)]


def _written_errors(ix, iy, rx, ry, wx, wy):
    """The DX_Err / DY_Err columns as written, as Ref - In: turned round when
    they point the other way (In - Ref: older files, the mission team's own),
    as RIVAL's consolidator does. None when a row lacks them."""
    import numpy as np
    wx, wy = np.asarray(wx, float), np.asarray(wy, float)
    if not len(wx) or not (np.isfinite(wx).all() and np.isfinite(wy).all()):
        return None
    agree = float(np.sum(wx * (np.asarray(rx, float) - np.asarray(ix, float))
                         + wy * (np.asarray(ry, float) - np.asarray(iy, float))))
    return (wx, wy) if agree >= 0 else (-wx, -wy)


def read_points(csv_path: str, frame: str = 'grid', info: Optional[Dict] = None) -> List[Dict]:
    """RIVAL's CSV rows as dicts of floats (In_X .. Ref_Lat) with DX_Err /
    DY_Err as RIVAL computes them now: Ref - In, as written in the file (turned
    round when written In - Ref), else from the coordinates in frame ('ground':
    from the lon/lat, 'grid': on the file's X / Y). info, when given, gets
    'frame': 'as written' or the frame used."""
    import csv
    import automatch_rival as R
    out, wx, wy = [], [], []
    with open(csv_path, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            try:
                rec = {k: float(r[k]) for k in ('In_X', 'In_Y', 'Ref_X', 'Ref_Y', 'In_Lon', 'In_Lat', 'Ref_Lon',
                                                'Ref_Lat')}
            except (KeyError, ValueError):
                continue
            rec['Row'] = int(float(r.get('Row') or len(out) + 1))
            out.append(rec)
            for col, acc in (('DX_Err', wx), ('DY_Err', wy)):
                try:
                    acc.append(float(r.get(col)))
                except (TypeError, ValueError):
                    acc.append(float('nan'))
    if not out:
        return out
    get = {k: [p[k] for p in out] for k in ('In_X', 'In_Y', 'Ref_X', 'Ref_Y', 'In_Lon', 'In_Lat', 'Ref_Lon', 'Ref_Lat')}
    w = _written_errors(get['In_X'], get['In_Y'], get['Ref_X'], get['Ref_Y'], wx, wy)
    if info is not None:
        info['frame'] = 'as written' if w is not None else frame
    dx, dy = w if w is not None else R.errors_ref_minus_in(
        get['In_X'], get['In_Y'], get['Ref_X'], get['Ref_Y'], (get['In_Lon'], get['In_Lat']),
        (get['Ref_Lon'], get['Ref_Lat']), frame)
    for p, a, b in zip(out, dx, dy):
        p['DX_Err'], p['DY_Err'] = float(a), float(b)
    return out


def stats(points: List[Dict]) -> Dict:
    """RIVAL's statistics of a point set (automatch_refs.accuracy_stats: RMSE
    about zero, CE90 the 90th percentile of the radial errors and ce90_nssda
    the circular-normal formula) plus mean, median, std (the sample standard
    deviation, as RIVAL's error_summary) and the largest error. The errors:
    DX_Err / DY_Err, Ref - In."""
    import numpy as np
    import automatch_refs as refs
    dx = [p['DX_Err'] for p in points]
    dy = [p['DY_Err'] for p in points]
    st = refs.accuracy_stats(dx, dy)
    out = {'n': st['n'], 'rmse_x_m': st['rmse_x'], 'rmse_y_m': st['rmse_y'], 'ce90_m': st['ce90'],
           'ce90_nssda_m': st.get('ce90_nssda'), 'ce90_circular': st['circular']}
    if dx:
        a, b = np.asarray(dx), np.asarray(dy)
        d = np.hypot(a, b)
        dof = 1 if len(a) > 1 else 0
        out.update({'mean_dx_m': float(a.mean()), 'mean_dy_m': float(b.mean()), 'median_dx_m': float(np.median(a)),
                    'median_dy_m': float(np.median(b)), 'std_dx_m': float(a.std(ddof=dof)),
                    'std_dy_m': float(b.std(ddof=dof)),
                    'mean_dist_m': float(d.mean()), 'max_dist_m': float(d.max()),
                    'rmse_m': float(math.sqrt((a * a + b * b).mean()))})
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def write_shapefile(points: List[Dict], stem: str) -> str:
    """A point shapefile (WGS 84 lon / lat of the input position) with the
    errors as attributes: stem.shp / .shx / .dbf / .prj. Returns the .shp."""
    recs = [(p['In_Lon'], p['In_Lat']) for p in points]
    if recs:
        xs, ys = zip(*recs)
        box = (min(xs), min(ys), max(xs), max(ys))
    else:
        box = (0.0, 0.0, 0.0, 0.0)
    rec_len = (4 + 16) // 2                        # shape type + x, y, in 16-bit words
    content = 100 + len(recs) * (8 + rec_len * 2)
    with open(stem + '.shp', 'wb') as shp, open(stem + '.shx', 'wb') as shx:
        for f, length in ((shp, content), (shx, 100 + 8 * len(recs))):
            f.write(struct.pack('>iiiiiii', 9994, 0, 0, 0, 0, 0, length // 2))
            f.write(struct.pack('<ii', 1000, 1))
            f.write(struct.pack('<dddddddd', *box, 0.0, 0.0, 0.0, 0.0))
        offset = 50
        for i, (x, y) in enumerate(recs, 1):
            shp.write(struct.pack('>ii', i, rec_len))
            shp.write(struct.pack('<idd', 1, x, y))
            shx.write(struct.pack('>ii', offset, rec_len))
            offset += 4 + rec_len
    with open(stem + '.dbf', 'wb') as dbf:
        n_rec = len(recs)
        rec_size = 1 + sum(w for _, _, w, _ in FIELDS)
        head = 32 + 32 * len(FIELDS) + 1
        dbf.write(struct.pack('<BBBBIHH20x', 3, 26, 1, 1, n_rec, head, rec_size))
        for name, typ, width, dec in FIELDS:
            dbf.write(struct.pack('<11sc4xBB14x', name.encode('ascii'), typ.encode('ascii'), width, dec))
        dbf.write(b'\r')
        for p in points:
            row = b' '
            vals = (p['Row'], p['In_X'], p['In_Y'], p['Ref_X'], p['Ref_Y'], p['DX_Err'], p['DY_Err'],
                    math.hypot(p['DX_Err'], p['DY_Err']), p['Ref_Lon'], p['Ref_Lat'])
            for (name, typ, width, dec), v in zip(FIELDS, vals):
                text = f'{v:.{dec}f}' if dec else f'{int(round(v))}'
                row += text.rjust(width)[-width:].encode('ascii')
            dbf.write(row)
        dbf.write(b'\x1a')
    with open(stem + '.prj', 'w', encoding='ascii') as f:
        f.write(WGS84_PRJ)
    return stem + '.shp'


def plot_context(job_dir: str, truth_csv: str = '') -> Dict:
    """What a job's look-vector plots share: the working CRS, the scene's
    extent and outline, the product's quicklook PNG (from the product folder,
    else an overview of the input) as background, the truth points and the
    title as RIVAL writes it (scene_title) from the product metadata.
    Anything that cannot be read here is left out."""
    ctx: Dict = {'title': '', 'extent': None, 'background': None, 'truth': None, 'crs': ''}
    try:
        import json
        import automatch_cross as X
        import automatch_presets as P
        import automatch_truth as T
        ctx['crs'] = T.working_crs_of(job_dir) or ''
        with open(os.path.join(job_dir, 'job_used.json'), encoding='utf-8') as f:
            job = json.load(f)
        inp = job.get('input_path') or ''
        loc = next((p for p in (inp, X.local_path(inp, job_dir, job.get('output_dir') or ''), X._by_share(inp))
                    if p and os.path.isfile(p)), '')
        meta = P.product_meta(loc) if loc else {}
        ctx['title'] = scene_title(title_values(loc or inp))
        if loc and ctx['crs']:
            ctx.update(_scene_background(loc, ctx['crs'], prod_extent(meta, ctx['crs'])))
        tcsv = truth_csv or X.job_truth_csv(job_dir)
        if tcsv and ctx['crs']:
            t = T.truth_in_crs(T.load_truth(tcsv), ctx['crs'])
            ctx['truth'] = t[['E', 'N', 'dE', 'dN']].copy()
    except Exception as e:
        print(f'[Report] plot context partly unavailable ({type(e).__name__}: {e})')
    return ctx


# The title's fields in the product metadata, as RIVAL reads them (TITLE_KEYS
# of DPQED_rival.py): BAND_META.txt keys, then the special products' XML tags.
TITLE_KEYS = {
    'sat': ('SatID', 'SatelliteID', 'Satellite', 'Mission', 'SATID'),
    'sensor': ('Sensor', 'SENSORNAME'),
    'session': ('SessionNumber', 'SessionNo', 'Session', 'SESSION_NUMBER'),
    'strip': ('StripNumber', 'StripNo', 'StripId', 'STRIPID'),
    'date': ('DateOfPass', 'DateofPass', 'DOP', 'DATEOFPASS'),
    'direction': ('ImgDirection', 'ImagingDirection', 'IMAGING_DIRECTION'),
}
# a product name such as G1AHS026111104EX000006_S062321_E063509_11112026DIP_DQ_ort
PRODUCT_NAME_RE = re.compile(r'^([A-Z]\w{2})([A-Z]{2})(\d{9})[A-Z]{2}(\d{6})_S\d+_E\d+_(\d{2})(\d{2})(\d{4})')


def title_values(input_path: str) -> Dict[str, str]:
    """{sat, sensor, session, strip, date, direction} of the product, read as
    RIVAL reads them for its title: the metadata beside the image (key = value
    .txt such as BAND_META.txt, an .xml with a tag per value), else the
    product's name (PRODUCT_NAME_RE; then G1A_<sensor>_... names give the
    satellite and sensor). Empty values for what neither gives."""
    vals: Dict[str, str] = {}
    try:
        import automatch_presets as P
        metas = P.meta_files(input_path) if input_path and os.path.exists(input_path) else []
    except Exception:
        metas = []
    for meta in metas:
        try:
            if meta.lower().endswith('.xml'):
                import xml.etree.ElementTree as ET
                for el in ET.parse(meta).getroot().iter():
                    if el.text and el.text.strip() and el.tag not in vals:
                        vals[el.tag] = el.text.strip()
            else:
                with open(meta, encoding='utf-8', errors='replace') as f:
                    for line in f:
                        if '=' in line:
                            k, v = line.split('=', 1)
                            vals.setdefault(k.strip(), v.strip())
        except Exception:
            continue
    got = {}
    for field, keys in TITLE_KEYS.items():
        v = next((vals[k] for k in keys if vals.get(k) and vals[k] not in ('-9999', '-9999.')), '')
        got[field] = ' '.join(str(v).strip().strip('"').split())          # no padding
    names = [os.path.basename(input_path or ''),            # the image's name, then its folder's
             os.path.basename(os.path.dirname(os.path.abspath(input_path))) if input_path else '']
    if not any(got.values()):
        for name in names:
            m = PRODUCT_NAME_RE.search(name)
            if m:
                sat, sensor, session, strip, dd, mm, yyyy = m.groups()
                got.update(sat=sat, sensor=sensor, session=session, strip=strip, date=f'{dd}-{mm}-{yyyy}')
                break
    if not any(got.values()):
        for name in names:
            if name.startswith(('G1A', 'C3', 'E0')):
                got['sat'] = name.split('_')[0]
                if name.startswith('G1A_') and len(name.split('_')) > 1:
                    got['sensor'] = name.split('_')[1]
                break
    return got


def scene_title(got: Dict[str, str]) -> str:
    """RIVAL's title: 'G1A: MV Direction: D DOP: 17-Dec-2026 Session: S Strip: 6'
    (the date as dd-Mon-yyyy, the strip without its leading zeros; a field
    left out when unknown)."""
    from datetime import datetime as _dt
    dop = got.get('date', '') or ''
    for fmt in ('%d-%b-%Y', '%d-%m-%Y', '%d/%m/%Y', '%Y-%m-%d'):
        try:
            dop = _dt.strptime(dop, fmt).strftime('%d-%b-%Y')            # 17-Dec-2026
            break
        except ValueError:
            pass
    strip = got.get('strip', '') or ''
    if strip.isdigit():
        strip = str(int(strip))                                          # 000006 -> 6
    body = ' '.join(v for v in (
        got.get('sensor', ''),
        f"Direction: {got['direction']}" if got.get('direction') else '',
        f'DOP: {dop}' if dop else '',
        f"Session: {got['session']}" if got.get('session') else '',
        f'Strip: {strip}' if strip else '') if v)
    return (f"{got['sat']}: " if got.get('sat') else '') + body


def prod_extent(meta: Dict, crs: str):
    """(E0, E1, N0, N1) in crs of the product's corners (ProdULLat / ProdULLon
    ... ProdLLLon of BAND_META), or None when the metadata does not give them."""
    try:
        lat = [float(meta[f'Prod{c}Lat']) for c in ('UL', 'UR', 'LR', 'LL')]
        lon = [float(meta[f'Prod{c}Lon']) for c in ('UL', 'UR', 'LR', 'LL')]
    except (KeyError, ValueError, TypeError):
        return None
    from pyproj import CRS, Transformer
    xs, ys = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_user_input(crs), always_xy=True).transform(lon, lat)
    return (min(xs), max(xs), min(ys), max(ys))


def _scene_background(raster: str, crs: str, prod_ext=None) -> Dict:
    """{'extent': (E0, E1, N0, N1) m, 'background': (rgb array, extent)}: the
    extent from the product corners (prod_ext, BAND_META Prod*) when given,
    else the raster's bounds; the product's quicklook PNG (a .png / .jpg in the product folder, the
    largest; 'QL' / 'browse' names first), laid over the raster's extent;
    else an overview of the raster's first band."""
    import glob as _glob
    import numpy as np
    import rasterio as rio
    from pyproj import CRS, Transformer
    from rasterio.enums import Resampling
    with rio.open(raster) as src:
        b, rcrs = src.bounds, src.crs
        s = max(1.0, max(src.width, src.height) / 2000.0)
        ov = src.read(1, out_shape=(max(1, int(src.height / s)), max(1, int(src.width / s))),
                      resampling=Resampling.average).astype('float32')
        nod = src.nodata
    same = rcrs is not None and CRS.from_user_input(rcrs).equals(CRS.from_user_input(crs))
    if same:
        ext = (b.left, b.right, b.bottom, b.top)
    else:
        tr = Transformer.from_crs(rcrs, CRS.from_user_input(crs), always_xy=True)
        xs, ys = tr.transform([b.left, b.right, b.right, b.left], [b.top, b.top, b.bottom, b.bottom])
        ext = (min(xs), max(xs), min(ys), max(ys))
    if prod_ext is not None:                          # the product's own corners (BAND_META), as the plots use
        ext = prod_ext
    folder = os.path.dirname(os.path.abspath(raster))
    pngs = [p for p in _glob.glob(os.path.join(folder, '*')) if p.lower().endswith(('.png', '.jpg', '.jpeg'))]
    pngs.sort(key=lambda p: (not any(k in os.path.basename(p).upper() for k in ('QL', 'BROWSE', 'QUICK')),
                             -os.path.getsize(p)))
    img = None
    if pngs:
        try:
            import matplotlib.image as mpimg
            img = mpimg.imread(pngs[0])
        except Exception:
            img = None
    if img is None:                                   # the raster itself, stretched
        valid = np.isfinite(ov) & (ov != 0) & ((ov != nod) if nod is not None else True)
        if valid.any():
            lo, hi = np.percentile(ov[valid], [2, 98])
            g = np.clip((ov - lo) / max(hi - lo, 1e-9), 0, 1)
            img = np.dstack([g, g, g, valid.astype('float32')])
    return {'extent': ext, 'background': (img, ext) if img is not None else None}


# The look-vector plot as RIVAL draws it (DPQED_rival.py, plot_look_vectors on
# the l-band-accuracy-cog branch, itself ported from here): bright colours only
# (cyan -> green -> yellow -> orange -> red) so every arrow stands out on the
# scene, white point markers, 'Error (m)' / 'Error (km)' over a short colour
# bar; 'Longitude' / 'Latitude' (else 'E (km)' / 'N (km)') in bold 16 pt with
# bold ticks, latitude on whole degrees; the title (scene_title) over
# 'RMSE n N / e E' in bold 14 pt; Mean / Std / CE90 below the plot.
BRIGHT = ((0, 200, 255), (0, 220, 120), (255, 230, 0), (255, 140, 0), (255, 40, 40))
# The manual points: magenta, RIVAL's colour for the pick being measured
# (MARKER_COLOR_INPUT), and outside the bright scale, whose top end is red.
MANUAL_COLOR = '#ff00ff'


def error_unit(errors_m) -> str:
    """'m' when every error is under a kilometre, else 'km' (RIVAL's
    error_unit: a plot of 40 m errors reads in metres, one of 2.7 km in km)."""
    import numpy as np
    e = np.asarray([v for v in errors_m if v == v], float)
    return 'm' if len(e) and float(np.abs(e).max()) < 1000.0 else 'km'


def _len(v, unit: str = 'km') -> str:
    """RIVAL's _fmt_err: metres to one decimal, km to three."""
    v = float(v or 0)
    return f'{v:.1f} m' if unit == 'm' else f'{v / 1000.0:.3f} km'


def degree_ticks(lo: float, hi: float) -> List[float]:
    """Latitude ticks every whole degree; finer (nice steps) only when the scene
    spans less than two degrees, so there are always some (RIVAL's)."""
    if hi - lo >= 2.0:
        return [float(v) for v in range(int(math.ceil(lo)), int(math.floor(hi)) + 1)]
    return _nice_ticks(lo, hi, 4)


def _nice_ticks(lo: float, hi: float, want: int) -> List[float]:
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if (hi - lo) / step <= want:
            k0 = math.ceil(lo / step)
            return [round((k0 + i) * step, 6) for i in range(int(math.floor(hi / step)) - k0 + 1)]
    return [lo, hi]


def _fit_title(fig, ax, margin_in: float = 0.1) -> None:
    """Keep the axes' title inside the figure: moved sideways when it runs past
    an edge (a long scene title over a narrow, tall scene), its lines wrapped
    at spaces when it is wider than the figure itself."""
    import textwrap
    t = ax.title
    W = fig.get_figwidth() * fig.dpi
    m = margin_in * fig.dpi
    for _ in range(6):
        fig.canvas.draw()
        bb = t.get_window_extent(fig.canvas.get_renderer())
        if bb.width > W - 2 * m:                        # wider than the page: wrap its longest line
            lines = t.get_text().split('\n')
            i = max(range(len(lines)), key=lambda k: len(lines[k]))
            if len(lines[i]) < 12:
                return
            keep = max(10, int(len(lines[i]) * (W - 2 * m) / bb.width) - 1)
            lines[i:i + 1] = textwrap.wrap(lines[i], keep) or [lines[i]]
            t.set_text('\n'.join(lines))
            continue
        shift = (m - bb.x0) if bb.x0 < m else ((W - m) - bb.x1) if bb.x1 > W - m else 0.0
        if not shift:
            return
        ab = ax.get_window_extent(fig.canvas.get_renderer())
        x, y = t.get_position()
        t.set_position((x + shift / max(ab.width, 1.0), y))


def _ne(st: Dict, ky: str, kx: str, unit: str = 'km') -> str:
    return f"{_len(st.get(ky), unit)} N / {_len(st.get(kx), unit)} E"


def vectors_title(title: str, st: Optional[Dict], unit: str = 'km') -> str:
    """'<title>' over 'RMSE n km N / e km E' (DPQED_rival.vectors_title); in metres when unit is 'm'."""
    if not (st and st.get('n')):
        return title
    rm = f"RMSE {_ne(st, 'rmse_y_m', 'rmse_x_m', unit)}"
    return f'{title}\n{rm}' if title else rm


def vectors_footer(st: Optional[Dict], unit: str = 'km') -> str:
    """'Mean ...   |   Std ...   |   CE90 c km' (DPQED_rival.vectors_footer); in metres when unit is 'm'."""
    if not (st and st.get('n')):
        return ''
    import automatch_refs as refs
    return (f"n {st['n']}   |   Mean {_ne(st, 'mean_dy_m', 'mean_dx_m', unit)}   |   "
            f"Std {_ne(st, 'std_dy_m', 'std_dx_m', unit)}   |   CE90 {_len(st.get('ce90_m'), unit)}"
            + ('' if st.get('ce90_circular', True) or refs.CE90_METHOD == 'empirical' else ' (axes unequal)'))


def plot_vectors(points: List[Dict], png: str, title: str = '', st: Optional[Dict] = None,
                 ctx: Optional[Dict] = None) -> str:
    """Look vectors: an arrow per point from its input position towards its
    reference position (the geolocation error), coloured by length, on the
    product's quicklook; the truth points (manual) marked with their own
    arrows. The figure takes the scene's shape (a long HS strip: a long
    figure), the colour scale lies along its longer edge, the statistics
    below it, the title as RIVAL writes it (scene_title)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    ctx = ctx or {}
    x = np.asarray([p['In_X'] for p in points], float) / 1000.0
    y = np.asarray([p['In_Y'] for p in points], float) / 1000.0
    dx = np.asarray([p['DX_Err'] for p in points], float)
    dy = np.asarray([p['DY_Err'] for p in points], float)
    d = np.hypot(dx, dy)
    tr = ctx.get('truth')
    if ctx.get('extent'):
        e0, e1, n0, n1 = [v / 1000.0 for v in ctx['extent']]
    elif len(x):
        pad = max(np.ptp(x), np.ptp(y), 1.0) * 0.05
        e0, e1, n0, n1 = x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad
    else:
        e0, e1, n0, n1 = 0.0, 1.0, 0.0, 1.0
    W, H = max(e1 - e0, 1e-3), max(n1 - n0, 1e-3)
    wide = W >= H
    # the figure in inches from the scene's own shape: the map 15 in along the
    # long side, the colour scale along that side, the statistics beyond it
    L = 15.0
    if wide:
        mw, mh = L, max(2.0, L * H / W)
        extra = 0.3 if (st and ctx.get('manual')) else 0.0  # a second statistics line: the manual points
        left, right, top, bottom = 1.2, 1.2, 0.75, 1.45 + extra   # page room for an edge arrow
        fw, fh = left + mw + right, top + mh + bottom
        ax = fig_ax = (left / fw, bottom / fh, mw / fw, mh / fh)
        cax_r = ((left + 0.35 * mw) / fw, (0.55 + extra) / fh, 0.3 * mw / fw, 0.12 / fh)
        key_xy = ((left + 0.72 * mw) / fw, (0.6 + extra) / fh)
        stat_xy, stat_ha, stat_va = (0.5, 0.06 / fh), 'center', 'bottom'
    else:
        mh, mw = L, max(2.0, L * W / H)
        left, top, bottom = 0.9, 1.1, 0.8
        fw, fh = left + mw + 0.3 + 0.15 + 1.1 + 4.6, top + mh + bottom
        ax = fig_ax = (left / fw, bottom / fh, mw / fw, mh / fh)
        cax_r = ((left + mw + 0.3) / fw, (bottom + 0.35 * mh) / fh, 0.15 / fw, 0.3 * mh / fh)
        key_xy = ((left + mw + 0.3) / fw, (bottom + 0.08 * mh) / fh)
        stat_xy, stat_ha, stat_va = ((left + mw + 1.7) / fw, 0.5), 'left', 'center'
    fig = plt.figure(figsize=(fw, fh))
    ax = fig.add_axes(fig_ax)
    cax = fig.add_axes(cax_r)
    bg = ctx.get('background')
    if bg is not None:
        img, ext = bg
        ax.imshow(img, extent=[v / 1000.0 for v in ext], origin='upper', zorder=0, interpolation='bilinear')
    span = max(W, H)
    dmax = max(float(d.max()) if len(d) else 0.0,
               float(np.hypot(tr['dE'], tr['dN']).max()) if tr is not None and len(tr) else 0.0, 1.0)
    scale = (dmax / 1000.0) / (0.06 * span)           # the longest arrow: 6 % of the scene's long side
    unit = error_unit(list(d) or (list(np.hypot(tr['dE'], tr['dN'])) if tr is not None else []))
    uf = 1.0 if unit == 'm' else 1000.0                # errors shown in metres or km (positions stay km)
    if len(x):
        from matplotlib.colors import LinearSegmentedColormap
        bright = LinearSegmentedColormap.from_list('rival_bright', [tuple(c / 255.0 for c in v) for v in BRIGHT])
        # dx, dy are Ref - In: the arrow runs from the input to the reference
        q = ax.quiver(x, y, dx / 1000.0, dy / 1000.0, d / uf, angles='xy', scale_units='xy', scale=scale,
                      units='inches', width=0.035, cmap=bright, zorder=3)
        q.set_clip_on(False)                 # an arrow at the scene's edge may run past the frame
        ax.scatter(x, y, s=14, c='white', edgecolors='0.35', linewidths=0.6, zorder=4)
        cb = fig.colorbar(q, cax=cax, orientation='horizontal' if wide else 'vertical')
        cb.ax.tick_params(labelsize=8)
        cb.ax.set_title(f'Error ({unit})', fontsize=9, loc='left' if wide else 'center')
        ref = float(10 ** np.floor(np.log10(dmax)))
        ax.quiverkey(q, key_xy[0], key_xy[1], ref / 1000.0, f'Arrow: {ref / uf:g} {unit}', labelpos='E',
                     coordinates='figure', color='k')
    else:
        cax.set_visible(False)
    if tr is not None and len(tr):
        tx, ty = tr['E'].to_numpy() / 1000.0, tr['N'].to_numpy() / 1000.0
        ax.quiver(tx, ty, -tr['dE'].to_numpy() / 1000.0, -tr['dN'].to_numpy() / 1000.0, angles='xy',
                  scale_units='xy', scale=scale, units='inches', width=0.05, color=MANUAL_COLOR, zorder=5)
        ax.scatter(tx, ty, s=90, marker='*', c=MANUAL_COLOR, edgecolors='white', linewidths=0.8, zorder=6,
                   label=f'manual points ({len(tr)})')
        ax.legend(loc='upper left', fontsize=9, framealpha=0.85)
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('E (km)', fontweight='bold', fontsize=16)
    ax.set_ylabel('N (km)', fontweight='bold', fontsize=16)
    if ctx.get('crs'):                     # lon / lat on the axes (along the scene's middle row / column)
        try:
            from matplotlib.ticker import FuncFormatter
            from pyproj import CRS, Transformer
            to_ll = Transformer.from_crs(CRS.from_user_input(ctx['crs']), CRS.from_epsg(4326), always_xy=True)
            xc, yc = (e0 + e1) / 2.0 * 1000.0, (n0 + n1) / 2.0 * 1000.0

            def lon_of(v, _pos=None):
                lo = to_ll.transform(v * 1000.0, yc)[0]
                return f'{abs(lo):.2f}°{"E" if lo >= 0 else "W"}'

            def lat_of(v, _pos=None):
                la = to_ll.transform(xc, v * 1000.0)[1]
                return f'{abs(la):.2f}°{"N" if la >= 0 else "S"}'
            from matplotlib.ticker import FixedLocator
            to_xy = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_user_input(ctx['crs']), always_xy=True)
            lon0, lon1 = sorted([to_ll.transform(e0 * 1000.0, yc)[0], to_ll.transform(e1 * 1000.0, yc)[0]])
            lat0, lat1 = sorted([to_ll.transform(xc, n0 * 1000.0)[1], to_ll.transform(xc, n1 * 1000.0)[1]])
            lonc, latc = to_ll.transform(xc, yc)

            def nice(lo, hi, want):
                for st in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
                    if (hi - lo) / st <= want:
                        return [round(v, 6) for v in np.arange(np.ceil(lo / st) * st, hi + 1e-9, st)]
                return [lo, hi]
            nx = 10 if W >= H else 4
            ax.xaxis.set_major_locator(FixedLocator([to_xy.transform(v, latc)[0] / 1000.0 for v in nice(lon0, lon1, nx)]))
            ax.yaxis.set_major_locator(FixedLocator([to_xy.transform(lonc, v)[1] / 1000.0
                                                     for v in degree_ticks(lat0, lat1)]))
            ax.xaxis.set_major_formatter(FuncFormatter(lon_of))
            ax.yaxis.set_major_formatter(FuncFormatter(lat_of))
            ax.set_xlabel('Longitude', fontweight='bold', fontsize=16)
            ax.set_ylabel('Latitude', fontweight='bold', fontsize=16)
        except Exception:
            pass
    ax.grid(True, alpha=0.25)
    name = os.path.splitext(os.path.basename(png))[0].replace('_vectors', '')
    ax.set_title(vectors_title(ctx.get('title') or title or name, st, unit), fontsize=14, fontweight='bold', pad=4)
    if st:
        txt = vectors_footer(st, unit)
        man = ctx.get('manual')
        if man:
            txt += f"\nmanual points: {vectors_footer(man, unit)}   |   RMSE {_ne(man, 'rmse_y_m', 'rmse_x_m', unit)}"
        if not wide:
            txt = txt.replace('   |   ', '\n')
        fig.text(*stat_xy, txt, ha=stat_ha, va=stat_va, fontsize=11)
    _fit_title(fig, ax)                      # draws the figure: the tick labels now exist, bold them
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight('bold')
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def manual_stats(truth_csv: str, frame: str = 'grid') -> Dict:
    """RIVAL's statistics of the manual points (the ground-truth file), its
    errors as RIVAL computes them now: Ref - In; its DX_Err / DY_Err as written
    (turned round when they point In - Ref, as older RIVAL files), else from
    its coordinates (frame 'ground': from the lon/lat). Rows with an end
    unmarked (blank, or 0, 0) are left out."""
    import numpy as np
    import pandas as pd
    import automatch_rival as R
    import automatch_truth as T
    t = T.read_truth_table(truth_csv)       # a RIVAL CSV, or a manual GCP list without a header row
    cols = {c.lower().replace(' ', '_'): c for c in t.columns}

    def col(name):
        return pd.to_numeric(t[cols[name]], errors='coerce').to_numpy(float) if name in cols else None
    ix, iy, rx, ry = col('in_x'), col('in_y'), col('ref_x'), col('ref_y')
    wx, wy = col('dx_err'), col('dy_err')
    have_xy = all(v is not None for v in (ix, iy, rx, ry))
    ok = np.ones(len(t), bool)
    if have_xy:
        ok &= np.isfinite(ix) & np.isfinite(iy) & np.isfinite(rx) & np.isfinite(ry)
        ok &= ~((ix == 0) & (iy == 0)) & ~((rx == 0) & (ry == 0))
    if wx is not None and wy is not None:
        ok &= np.isfinite(wx) & np.isfinite(wy)
        if have_xy:
            dx, dy = _written_errors(ix[ok], iy[ok], rx[ok], ry[ok], wx[ok], wy[ok]) or (wx[ok], wy[ok])
        else:
            dx, dy = wx[ok], wy[ok]
    else:
        ll = [col(k) for k in ('in_lon', 'in_lat', 'ref_lon', 'ref_lat')]
        lonlat = all(v is not None for v in ll)
        dx, dy = R.errors_ref_minus_in(ix[ok], iy[ok], rx[ok], ry[ok],
                                       (ll[0][ok], ll[1][ok]) if lonlat else None,
                                       (ll[2][ok], ll[3][ok]) if lonlat else None, frame)
    pts = [{'DX_Err': float(a), 'DY_Err': float(b)} for a, b in zip(dx, dy)]
    return stats(pts)


COMPARE = ('mean_dx_m', 'mean_dy_m', 'rmse_x_m', 'rmse_y_m', 'rmse_m', 'ce90_m')


def write_rival_stats(points: List[Dict], path: str, frame: str, working_crs: str = '', source: str = '') -> str:
    """<name>_stats.csv as RIVAL writes it beside an export: Statistic, Value,
    Unit, Note (automatch_refs.stats_rows: n, mean / std / RMSE per axis, min /
    max, radial mean / RMSE / max, CE90 and the formula's ce90_nssda, axis
    ratio), then the error frame, the working CRS, the band and the source."""
    import csv as _csv
    import automatch_refs as refs
    summ = refs.error_summary([(p['DX_Err'], p['DY_Err']) for p in points])
    band = re.search(r'_(band\d+)(?:_|\.|$)', os.path.basename(source or path))
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = _csv.writer(f)
        w.writerow(['Statistic', 'Value', 'Unit', 'Note'])
        for row in refs.stats_rows(summ):
            w.writerow(row)
        w.writerow(['error_frame', frame, '',
                    'ground: dx east, dy north, metres on WGS84' if frame == 'ground' else
                    "grid: easting / northing metres on the input's own CRS" if frame == 'grid' else
                    'the file\'s DX_Err / DY_Err as written, as Ref - In'])
        w.writerow(['working_crs', working_crs, '', 'the grid the picks are stored in'])
        w.writerow(['band', band.group(1) if band else '', '', 'from the file name'])
        w.writerow(['source', os.path.basename(source), '', ''])
    return path


def report_file(csv_path: str, out_dir: str, ctx: Optional[Dict] = None) -> Dict:
    """Shapefile, look-vector plot and statistics (RIVAL's <name>_stats.csv)
    of one RIVAL CSV, its errors in the job's frame (ctx['error_frame'])."""
    os.makedirs(out_dir, exist_ok=True)
    ctx = ctx or {}
    name = os.path.splitext(os.path.basename(csv_path))[0]
    info: Dict = {}
    pts = read_points(csv_path, ctx.get('error_frame') or 'grid', info)
    st = stats(pts)
    shp = write_shapefile(pts, os.path.join(out_dir, name))
    png = plot_vectors(pts, os.path.join(out_dir, name + '_vectors.png'), name, st, ctx)
    sp = write_rival_stats(pts, os.path.join(out_dir, name + '_stats.csv'), info.get('frame') or 'grid',
                           ctx.get('crs') or '', csv_path) if pts else ''
    return {'file': os.path.basename(csv_path), **st, 'error_frame': info.get('frame'), 'shapefile': shp,
            'vectors_png': png, 'stats_csv': sp}


def report(job_dir: str, all_files: bool = False, quiet: bool = False, truth_csv: str = '') -> List[Dict]:
    """REPORT/ of a job folder: every RIVAL_FINAL_* and RIVAL_BEST_FINAL_*
    (all_files: every RIVAL_*.csv but the _detail ones); REPORT_STATS.csv,
    with the manual points' statistics (the job's ground truth, or
    truth_csv) as a row of their own and each file's difference to them
    (<stat>_vs_manual: file minus manual; the goal is near 0)."""
    import pandas as pd
    stats_name = 'REPORT_STATS.csv'
    if os.path.isfile(job_dir):              # one CSV (another tool's too): its own stats file beside the job's
        files, out = [job_dir], os.path.join(os.path.dirname(job_dir), 'REPORT')
        stats_name = f'REPORT_STATS_{os.path.splitext(os.path.basename(job_dir))[0]}.csv'
    else:
        allr = [p for p in sorted(glob.glob(os.path.join(job_dir, 'RIVAL_*.csv'))) if not p.endswith('_detail.csv')]
        if all_files:
            files = allr
        else:                              # every set worth looking at: FINAL (each level), BEST_FINAL, BEST,
            keep = ('RIVAL_FINAL_', 'RIVAL_BEST_', 'RIVAL_DENSE_', 'RIVAL_CONSISTENT_')   # DENSE, CONSISTENT
            files = [p for p in allr if os.path.basename(p).startswith(keep)]
        out = os.path.join(job_dir, 'REPORT')
    if not truth_csv:                      # the job's manual points (a CSV given alone: its folder's job)
        try:
            import automatch_cross as X
            jdir = job_dir if os.path.isdir(job_dir) else os.path.dirname(os.path.abspath(job_dir))
            truth_csv = X.job_truth_csv(jdir) or X.job_truth_csv(os.path.dirname(os.path.normpath(jdir)))
        except Exception:
            truth_csv = ''
    jd = job_dir if os.path.isdir(job_dir) else os.path.dirname(job_dir)
    try:                                     # the errors in RIVAL's frame for this job's input
        import automatch_truth as _Tf
        frame = _Tf.error_frame_of(jd)
    except Exception:
        frame = 'grid'
    manual = None
    if truth_csv and os.path.exists(truth_csv):
        try:
            manual = manual_stats(truth_csv, frame)
        except Exception as e:
            print(f'[Report] manual points {os.path.basename(truth_csv)} unreadable: {type(e).__name__}: {e}')
    import automatch_truth as _T
    _T.restore_names(jd)                     # files renamed _<job> to be copied: the usual names back
    if not os.path.exists(os.path.join(jd, 'job_used.json')):          # FILTERED/ or CLOUDFREE/ of a job
        jd = os.path.dirname(os.path.normpath(jd))
    ctx = plot_context(jd, truth_csv) if files else {}
    ctx['manual'] = manual
    ctx['error_frame'] = frame
    per_truth: Dict[str, tuple] = {truth_csv: (ctx, manual)}

    def band_ctx(p):
        """(ctx, manual, truth file) of a point file: its band's own truth file when
        the truth is measured per band (pts_band4.csv, pts_band5.csv ...)."""
        m = re.search(r'_(band\d+)(?:_|\.|$)', os.path.basename(p))
        if not (m and truth_csv):
            return ctx, manual, truth_csv
        import automatch_truth as T
        tc = T.truth_for_channel(truth_csv, m.group(1))
        if tc not in per_truth:
            c = dict(ctx)
            try:
                if ctx.get('crs'):
                    c['truth'] = T.truth_in_crs(T.load_truth(tc), ctx['crs'])[['E', 'N', 'dE', 'dN']].copy()
                c['manual'] = manual_stats(tc, frame)
            except Exception as e:
                print(f'[Report] manual points {os.path.basename(tc)} unreadable: {type(e).__name__}: {e}')
            per_truth[tc] = (c, c.get('manual'))
        return per_truth[tc][0], per_truth[tc][1], tc
    rows, used = [], {}
    for p in files:
        try:
            c, man, tc = band_ctx(p)
            r = report_file(p, out, c)
            if man:
                for k in COMPARE:
                    if r.get(k) is not None and man.get(k) is not None:
                        r[f'{k.replace("_m", "")}_vs_manual_m'] = round(float(r[k]) - float(man[k]), 3)
                used[tc] = man
            rows.append(r)
        except Exception as e:
            print(f'[Report] {os.path.basename(p)}: {type(e).__name__}: {e}')
            rows.append({'file': os.path.basename(p), 'error': f'{type(e).__name__}: {e}'})
    if rows:
        for tc, man in (used.items() if used else ([(truth_csv, manual)] if manual else [])):
            rows.append({'file': f'MANUAL ({os.path.basename(tc)})', **man})
    if rows:
        os.makedirs(out, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, stats_name), index=False)
        if not quiet:
            for r in rows:
                if 'n' in r and not str(r['file']).startswith('MANUAL'):
                    print(f"[Report] {r['file']}: {r['n']} points, mean dE {r.get('mean_dx_m')} m dN "
                          f"{r.get('mean_dy_m')} m, RMSE E {r['rmse_x_m']} N {r['rmse_y_m']} m, CE90 {r['ce90_m']} m"
                          f" -> {os.path.basename(r['shapefile'])}, {os.path.basename(r['vectors_png'])}")
            for tc, man in (used.items() if used else ([(truth_csv, manual)] if manual else [])):
                print(f"[Report] manual points ({os.path.basename(tc)}): {man['n']}, mean dE {man.get('mean_dx_m')} m "
                      f"dN {man.get('mean_dy_m')} m, RMSE E {man['rmse_x_m']} N {man['rmse_y_m']} m, CE90 "
                      f"{man['ce90_m']} m (each file's difference to these: *_vs_manual_m)")
            print(f'[Report] {len(rows)} row(s): shapefiles, look-vector plots and {stats_name} in {out}')
    elif not quiet:
        print(f'[Report] no RIVAL CSV in {job_dir}')
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Shapefile, look-vector plot and RIVAL statistics of the final points')
    ap.add_argument('job_dir', help='a job output folder, or one RIVAL CSV (e.g. another tool\'s points)')
    ap.add_argument('--all', action='store_true', help='every RIVAL_*.csv of the folder, not only the FINAL ones')
    ap.add_argument('--truth', default='', help='the manual points to draw and compare with (default: the job\'s; '
                                                'for a CSV, the job of its folder)')
    ap.add_argument('--truth-folder', default='', help="a folder of truth files here: a job whose own truth file is gone (or that names none) takes its own from it, by its input's file name or request ID, its band first")
    a = ap.parse_args(argv)
    if a.truth_folder:
        import automatch_cross as X
        X.TRUTH_FOLDER = a.truth_folder
    return 0 if report(a.job_dir, a.all, truth_csv=a.truth) else 1


if __name__ == '__main__':
    sys.exit(main())
