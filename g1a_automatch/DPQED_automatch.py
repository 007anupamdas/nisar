#!/usr/bin/env python3
"""
DPQED_automatch -- GUI for automatic geolocation assessment (G1A / NISAR vs
an L8_ref / C1 / any RIVAL-readable reference collection).

Every input of the matcher is a control here: input image and channels,
reference folder and band, detector + matcher, window sizes, keypoints,
large-offset search, RANSAC and consensus. 'Run' writes a job file and runs
automatch_job.py in a separate process, so the window stays responsive, a GPU
failure cannot take the GUI down, and 'Stop' frees the GPU at once. The same
job file runs unchanged from the command line:

    python automatch_job.py run <output_dir>/job_gui.json

Results: one RIVAL CSV per channel x detector x sweep point (open in
DPQED_rival.py with 'Load CSV'), RIVAL_BEST_<scene>_<channel>.csv, and
RUN_MANIFEST.csv. Double-click a result row to open its folder.

Runs with PyQt5, PyQt6 or PySide6 -- whichever is installed.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

try:
    from PyQt5 import QtCore, QtGui, QtWidgets
    QT_API = 'PyQt5'
except ImportError:
    try:
        from PyQt6 import QtCore, QtGui, QtWidgets
        QT_API = 'PyQt6'
    except ImportError:
        from PySide6 import QtCore, QtGui, QtWidgets
        QT_API = 'PySide6'

HERE = os.path.dirname(os.path.abspath(__file__))
JOB_SCRIPT = os.path.join(HERE, 'automatch_job.py')
sys.path.insert(0, HERE)
from automatch_job import AUTOMATCH_VERSION, DEFAULT_JOB, PROGRESS_PREFIX  # noqa: E402  (no torch import)


def kill_tree(proc) -> None:
    """End a QProcess and every process it started (the GPU workers of a
    two-GPU run): taskkill /T on Windows, the children first elsewhere. The
    workers also end themselves when their parent is gone."""
    import subprocess
    try:
        pid = int(proc.processId())
    except Exception:
        pid = 0
    if pid > 0:
        try:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True, timeout=15,
                               creationflags=0x08000000)
            else:
                subprocess.run(['pkill', '-TERM', '-P', str(pid)], capture_output=True, timeout=15)
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass

# Detector groups by minutes per pass (jobs 1068 / 1069, MV) and how they
# ranked against the ground truth (jobs 1064-1069): the GUI ticks a group at once.
SPEED_SOURCE = ''


def _speed_groups(log_dir: str = ''):
    """Fast / medium / slow by the seconds per window measured in the uploaded
    logs (automatch_presets.detector_seconds: fast up to 2 s, medium 2-5 s,
    slow more than 5 s; up to 10 s counts as medium when it is in the top 20 on
    accuracy alone); 'good': in the top 20 of any sensor's ranked list;
    'server': good and not slow."""
    global SPEED_SOURCE
    import automatch_presets as _P
    secs, SPEED_SOURCE = _P.detector_seconds(log_dir)
    ranks = _P.accuracy_ranks(log_dir)
    g = {'fast': [], 'medium': [], 'slow': []}
    for d in sorted(secs, key=secs.get):
        g[_P.speed_group(d, secs, ranks)].append(d)
    g['good'] = _P.ranked_well(20)
    g['server'] = [d for d in g['good'] if d not in g['slow']]
    g['_seconds'] = secs
    return g


DETECTOR_GROUPS = _speed_groups()


def refresh_speed_groups(log_dir: str = '') -> str:
    """Re-read the groups from the logs (new uploads); returns where they came from."""
    DETECTOR_GROUPS.update(_speed_groups(log_dir))
    return SPEED_SOURCE
def detector_set(speeds, good_only: bool) -> List[str]:
    """The detectors of the chosen speed groups ('fast', 'medium', 'slow', any
    combination), only those that ranked well when good_only; the groups
    re-read from the uploaded logs first (refresh_speed_groups)."""
    refresh_speed_groups()
    out = []
    for sp in ('fast', 'medium', 'slow'):
        if sp in speeds:
            out += [d for d in DETECTOR_GROUPS[sp] if d not in out]
    return [d for d in out if d in DETECTOR_GROUPS['good']] if good_only else out


DETECTOR_GROUP_HELP = {
    'server': 'For the server: the fast and medium detectors that ranked well (no slow one)',
    'fast': 'Up to 2 s per window: the median over the uploaded logs (g1a_automatch/log, TRUTH_RANKING_<job>.csv), '
            're-read when new ones are there',
    'medium': '2-5 s per window (and up to 10 s when in the top 20 on accuracy in the logs)',
    'slow': 'More than 5 s per window (RDD-dense, OmniGlue)',
    'all': 'Every offered detector', 'none': 'Untick all',
    'good': 'In the top 20 of any sensor\'s ranked list (the presets: accuracy against the truth, under 1 s per '
            'window for that sensor)',
}


def job_summary(out_dir: str, minutes=None) -> str:
    """What a finished job left, in a few lines, for the job-complete dialog."""
    import glob as _glob
    lines = [f'Output: {out_dir}'] + ([f'Done in {float(minutes):.1f} min'] if minutes not in (None, '') else [])
    try:
        import pandas as pd
        c = pd.read_csv(os.path.join(out_dir, 'CROSS_SUMMARY.csv'))
        for r in c.to_dict('records'):
            ch = r.get('channel')
            lines.append(f"{ch}: cross-check {'reliable' if str(r.get('reliable')).lower() == 'true' else 'NOT reliable'}"
                         f", {r.get('points')} agreed points")
            for k in sorted(k for k in r if k.startswith('final_points_')):
                lv = k[len('final_points_'):]
                share = r.get(f'rigid_share_{lv}')
                lines.append(f"  {lv}: {r[k]} final points ({r.get(f'final_tiles_ok_{lv}')} of "
                             f"{r.get(f'final_tiles_{lv}')} tiles)"
                             + (f", {100 * float(share):.0f} % fit one offset" if share == share and share is not None
                                else ''))
    except Exception:
        pass
    try:
        import pandas as pd
        st = pd.read_csv(os.path.join(out_dir, 'REPORT', 'REPORT_STATS.csv'))
        man = st[st['file'].astype(str).str.startswith('MANUAL')]
        for r in st[st['file'].astype(str).str.startswith('RIVAL_FINAL_')].to_dict('records'):
            m = float(r.get('ce90_m') or 0) < 1000.0          # metres when the error is metres

            def ln(v, m=m):
                return f'{float(v or 0):.0f} m' if m else f'{float(v or 0) / 1000:.3f} km'
            lines.append(f"{r['file']}: mean dE {ln(r.get('mean_dx_m'))}, dN {ln(r.get('mean_dy_m'))}, "
                         f"CE90 {ln(r.get('ce90_m'))}"
                         + (f"  (manual CE90 {ln(man['ce90_m'].iloc[0])})" if len(man) else ''))
    except Exception:
        pass
    auto = os.path.join(os.path.dirname(os.path.normpath(out_dir)), 'AUTO_PRESET.txt')
    if os.path.exists(auto):
        lines.append('Auto: ' + open(auto, encoding='utf-8').read().strip().replace('\n', '; '))
    n_png = len(_glob.glob(os.path.join(out_dir, 'REPORT', '*_vectors.png')))
    if n_png:
        lines.append(f'{n_png} look-vector plot(s) in REPORT/')
    return '\n'.join(lines)


def show_job_done(parent, out_dir: str, minutes=None):
    """A non-blocking job-complete dialog with the summary and buttons to the folder and the plots."""
    box = QtWidgets.QMessageBox(parent)
    box.setWindowTitle('Job complete')
    box.setText(job_summary(out_dir, minutes))
    open_b = box.addButton('Open folder', QtWidgets.QMessageBox.ButtonRole.ActionRole
                           if QT_API != 'PyQt5' else QtWidgets.QMessageBox.ActionRole)
    plots_b = box.addButton('Open plots', QtWidgets.QMessageBox.ButtonRole.ActionRole
                            if QT_API != 'PyQt5' else QtWidgets.QMessageBox.ActionRole)
    box.addButton(QtWidgets.QMessageBox.StandardButton.Close if QT_API != 'PyQt5' else QtWidgets.QMessageBox.Close)

    def clicked(b):
        target = out_dir if b is open_b else os.path.join(out_dir, 'REPORT') if b is plots_b else ''
        if target and os.path.isdir(target):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(target))
    box.buttonClicked.connect(clicked)
    box.setModal(False)
    box.show()
    return box

Qt = QtCore.Qt
CHECKED = Qt.CheckState.Checked if QT_API != 'PyQt5' else Qt.Checked
UNCHECKED = Qt.CheckState.Unchecked if QT_API != 'PyQt5' else Qt.Unchecked
USER_CHECKABLE = Qt.ItemFlag.ItemIsUserCheckable if QT_API != 'PyQt5' else Qt.ItemIsUserCheckable
ITEM_ENABLED = Qt.ItemFlag.ItemIsEnabled if QT_API != 'PyQt5' else Qt.ItemIsEnabled
SEL_ROWS = (QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows if QT_API != 'PyQt5'
            else QtWidgets.QAbstractItemView.SelectRows)
NO_EDIT = (QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers if QT_API != 'PyQt5'
           else QtWidgets.QAbstractItemView.NoEditTriggers)
PROC_NOT_RUNNING = (QtCore.QProcess.ProcessState.NotRunning if QT_API != 'PyQt5'
                else QtCore.QProcess.NotRunning)
MERGED = (QtCore.QProcess.ProcessChannelMode.MergedChannels if QT_API != 'PyQt5'
          else QtCore.QProcess.MergedChannels)
MSG_YES = (QtWidgets.QMessageBox.StandardButton.Yes if QT_API != 'PyQt5'
           else QtWidgets.QMessageBox.Yes)
_DBB = QtWidgets.QDialogButtonBox
BTN_OK = _DBB.StandardButton.Ok if QT_API != 'PyQt5' else _DBB.Ok
BTN_CANCEL = _DBB.StandardButton.Cancel if QT_API != 'PyQt5' else _DBB.Cancel
BTN_DEFAULTS = _DBB.StandardButton.RestoreDefaults if QT_API != 'PyQt5' else _DBB.RestoreDefaults

RANSAC_CHOICES = ['magsac', 'ransac', 'lmeds', 'accurate']
COARSE_CHOICES = ['auto', 'matcher', 'phasecorr', 'manual', 'none']
REF_MODES = ['auto', 'index-shp', 'sidecar', 'degree-tile']
RESULT_COLS = ['sweep', 'channel', 'detector', 'status', 'truth_rmse_m', 'n_points', 'n_chips', 'mean_dx_m',
               'mean_dy_m', 'dE_min_m', 'dE_max_m', 'dN_min_m', 'dN_max_m', 'affine_rot_deg',
               'affine_resid_rmse_m', 'rmse_x_m', 'rmse_y_m', 'ce90_m', 'rival_csv']
CONSENSUS_MODELS = ['auto', 'surface', 'constant', 'none']
SURFACE_DEGREES = ['auto', 'affine', 'bilinear', 'quadratic', 'biquadratic']
MAX_LOG_LINES = 5000


# ─────────────────────────────────────────────────────────────────────────────
# small helpers
# ─────────────────────────────────────────────────────────────────────────────
def parse_float_list(text, name):
    vals = [t for t in re.split(r'[,\s;]+', text.strip()) if t]
    try:
        return [float(v) for v in vals]
    except ValueError:
        raise ValueError(f'{name}: expected numbers separated by commas, got {text!r}')


def parse_int_list(text, name, allow_auto=False):
    out = []
    for t in [t for t in re.split(r'[,\s;]+', text.strip()) if t]:
        if allow_auto and t.lower() == 'auto':
            out.append(None)
            continue
        try:
            out.append(int(float(t)))
        except ValueError:
            raise ValueError(f'{name}: expected whole numbers separated by commas, got {text!r}')
    return out


def parse_band_map(text):
    """'band1:4, band2:3' -> {'band1': 4, 'band2': 3}"""
    out = {}
    for tok in [t for t in re.split(r'[,;]+', text.strip()) if t.strip()]:
        if ':' not in tok:
            raise ValueError(f'band map: expected channel:band, got {tok!r}')
        k, v = tok.split(':', 1)
        out[k.strip()] = int(v)
    return out


def fmt_list(vals):
    return ', '.join('auto' if v is None else (f'{v:g}' if isinstance(v, float) else str(v))
                     for v in vals)


class CheckCombo(QtWidgets.QComboBox):
    """A drop-down of check boxes: a click ticks or unticks an item and the
    list stays open; a click outside closes it. Row 0 is the summary."""

    toggled = QtCore.Signal() if hasattr(QtCore, 'Signal') else QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setModel(QtGui.QStandardItemModel(self))
        self.setMaxVisibleItems(25)
        self.view().pressed.connect(self._pressed)
        self._keep_open = False

    def _pressed(self, index):
        item = self.model().itemFromIndex(index)
        if item is None or index.row() == 0:
            return
        item.setCheckState(UNCHECKED if item.checkState() == CHECKED else CHECKED)
        self._keep_open = True
        self.toggled.emit()

    def hidePopup(self):
        if self._keep_open:
            self._keep_open = False
            return
        super().hidePopup()
        self.setCurrentIndex(0)

    def set_items(self, names, checked=()):
        m = self.model()
        m.clear()
        m.appendRow(QtGui.QStandardItem(''))
        for n in names:
            it = QtGui.QStandardItem(n)
            it.setFlags(USER_CHECKABLE | ITEM_ENABLED)
            it.setCheckState(CHECKED if n in checked else UNCHECKED)
            m.appendRow(it)
        self.setCurrentIndex(0)

    def checked_items(self):
        m = self.model()
        return [m.item(r).text() for r in range(1, m.rowCount()) if m.item(r).checkState() == CHECKED]

    def set_summary(self, text):
        if self.model().rowCount():
            self.model().item(0).setText(text)


class ChannelPicker(QtWidgets.QWidget):
    """Channels to run: a drop-down of check boxes (band1..band180, HH..)
    and a field that takes typed lists and ranges ("47, 50-55", "band47",
    "HH HV"); each follows the other. Empty = all channels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.combo = CheckCombo()
        self.combo.setMinimumWidth(150)
        self.combo.set_items([])
        self.combo.toggled.connect(self._from_checks)
        lay.addWidget(self.combo)
        self.edit = QtWidgets.QLineEdit()
        self.edit.setPlaceholderText('all channels (or e.g. 47, 50-55)')
        self.edit.setToolTip('Channels to run, comma separated: band numbers (47), ranges (50-55), '
                             'band names (band47) or polarisations (HH, HV). Empty = all.')
        lay.addWidget(self.edit, 1)
        b = QtWidgets.QPushButton('All')
        b.setToolTip('Clear the list: run every channel')
        b.clicked.connect(self.edit.clear)
        lay.addWidget(b)
        self.edit.textChanged.connect(self._from_text)
        self.names = []
        self._syncing = False
        self._from_text()

    def set_names(self, names):
        """The input's channels, from Inspect input; the typed list is kept."""
        self.names = list(names or [])
        try:
            cur = self.checked()
        except ValueError:
            cur = []
        self.combo.set_items(self.names, cur)
        self._summary(cur)

    def _summary(self, cur):
        if not self.names:
            self.combo.set_summary('Inspect input first' if not cur else f'{len(cur)} typed')
        else:
            self.combo.set_summary('all channels' if not cur else f'{len(cur)} of {len(self.names)} ticked')

    def _from_checks(self):
        """A box ticked in the drop-down: the field follows, in input order."""
        if self._syncing:
            return
        self._syncing = True
        try:
            self.set_checked(self.combo.checked_items())
        finally:
            self._syncing = False
        self._summary(self.combo.checked_items())

    def _from_text(self):
        """Typed: the boxes follow (an unknown channel leaves them as they are)."""
        if self._syncing:
            return
        try:
            cur = self.checked()
        except ValueError:
            return
        m = self.combo.model()
        self._syncing = True
        try:
            for r in range(1, m.rowCount()):
                m.item(r).setCheckState(CHECKED if m.item(r).text() in cur else UNCHECKED)
        finally:
            self._syncing = False
        self._summary(cur)

    def set_checked(self, chans):
        """Shows the channels, runs of bands as ranges (band50-55)."""
        out, run = [], []

        def flush():
            if run:
                out.append(f'band{run[0]}' if len(run) == 1 else f'band{run[0]}-{run[-1]}')
                run.clear()
        for c in chans or []:
            m = re.fullmatch(r'band(\d+)', str(c))
            if m and run and int(m.group(1)) == run[-1] + 1:
                run.append(int(m.group(1)))
            elif m:
                flush()
                run.append(int(m.group(1)))
            else:
                flush()
                out.append(str(c))
        flush()
        self.edit.setText(', '.join(out))

    def checked(self):
        """The typed channels as names, in order, without repeats. Raises
        ValueError for a channel the inspected input does not have."""
        text = re.sub(r'\s*-\s*', '-', self.edit.text().strip())
        out = []
        for tok in [t for t in re.split(r'[,;\s]+', text) if t]:
            m = re.fullmatch(r'(?i)(?:band)?(\d+)-(?:band)?(\d+)', tok)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if b < a:
                    raise ValueError(f'Channels: {tok!r} runs backwards.')
                names = [f'band{i}' for i in range(a, b + 1)]
            else:
                m = re.fullmatch(r'(?i)(?:band)?(\d+)', tok)
                names = [f'band{int(m.group(1))}'] if m else [tok]
            for n in names:
                if self.names and n not in self.names:
                    hit = next((x for x in self.names if x.lower() == n.lower()), None)
                    if hit is None:
                        raise ValueError(f'Channels: {n} is not in the input '
                                         f'({self.names[0]} … {self.names[-1]}).')
                    n = hit
                if n not in out:
                    out.append(n)
        return out


_GPUS = None


def parse_nvidia_smi(text: str) -> List[Tuple[int, str, float]]:
    """(index, name, memory GB) per line of nvidia-smi
    --query-gpu=index,name,memory.total --format=csv,noheader,nounits."""
    out = []
    for line in (text or '').splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                out.append((int(parts[0]), parts[1], round(float(parts[2]) / 1024.0, 1)))
            except ValueError:
                continue
    return out


def gpu_list() -> List[Tuple[int, str, float]]:
    """This machine's GPUs as nvidia-smi numbers them (the numbering the
    runs pin to, see automatch_job.use_gpu); asked once, no torch needed."""
    global _GPUS
    if _GPUS is None:
        try:
            r = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5,
                               creationflags=0x08000000 if os.name == 'nt' else 0)     # no console window
            _GPUS = parse_nvidia_smi(r.stdout) if r.returncode == 0 else []
        except Exception:
            _GPUS = []
    return _GPUS


CLOUD_METHODS = [('auto', 'per sensor (the choices below; default: each sensor\'s physical tests)'),
                 ('vnir', 'VNIR tests (bright + white + blue: MV / HV)'),
                 ('omnicloudmask', 'OmniCloudMask (red / green / NIR model)'),
                 ('ir', 'infrared tests (thermal: ML)'), ('swir', 'SWIR tests (1.38 µm cirrus + bright: HS)'),
                 ('tirauxcloud', 'TIRAuxCloud model (ML, experimental: needs its checkpoint)'),
                 ('csmask', 'ukis-csmask model (MV / HV, reflectance; pip install ukis-csmask)'),
                 ('spectf', 'SpecTf model (HS + its HV pass, reflectance spectrum; needs current.pt)')]


SENSOR_CLOUD_METHODS = {'MV': ['vnir', 'omnicloudmask', 'csmask'], 'HV': ['vnir', 'omnicloudmask', 'csmask'],
                        'HS': ['swir', 'spectf'], 'ML': ['ir', 'tirauxcloud']}


class CloudMethodCombo(QtWidgets.QComboBox):
    """How clouds are found (automatch_cloud.method_for): value() / setValue();
    compare=True adds the sweep's 'compare' (MV / HV both ways)."""

    def __init__(self, parent=None, compare=False, only=None, auto_text=''):
        super().__init__(parent)
        for k, t in CLOUD_METHODS:
            if only is None or k in only:
                self.addItem(auto_text if (k == 'auto' and auto_text) else t, k)
        if compare:
            self.addItem('all: every method that fits each image (MV / HV: VNIR tests, OmniCloudMask, ukis-csmask '
                         'if installed; HS: SWIR tests, SpecTf with its HV image; ML: infrared tests, TIRAuxCloud '
                         'with its checkpoint)', 'all')
            self.addItem('compare: MV / HV by the VNIR tests and OmniCloudMask; ML by the infrared tests and '
                         'TIRAuxCloud (with its checkpoint)', 'compare')
        self.setToolTip('auto: each image by its sensor, no model. ML (MX-LWIR, thermal) by the infrared tests of '
                        'the operational geostationary cloud masks (colder than clear sky, split window 10.8-12 µm, '
                        'ice 8.5-10.8 µm, CO2 / water-vapour bands, edges; day and night). HS (SWIR) by the 1.38 µm '
                        'cirrus band and bright SWIR blobs. MV / HV by the VNIR tests: brighter than the ground, '
                        'white across blue..NIR and as bright in blue as in red (and 940 nm water vapour on HV). '
                        'OmniCloudMask: the model, as before. Radiance = pixel value x the radiance scale (G1A: 0.001) '
                        'in W/cm²/sr/µm.')

    def value(self):
        return self.currentData() or 'auto'

    def setValue(self, v):
        v = {'ocm': 'omnicloudmask'}.get(str(v or 'auto').lower(), str(v or 'auto').lower())
        i = self.findData(v)
        self.setCurrentIndex(i if i >= 0 else 0)


class DeviceCombo(QtWidgets.QComboBox):
    """Where a tool runs: the first GPU, one GPU by name (that GPU only), or
    the CPU. value() is the device name the tools take: auto, cuda:N, cpu."""

    def __init__(self, parent=None, auto_label='first GPU (or CPU without one)'):
        super().__init__(parent)
        self.addItem(f'auto: {auto_label}', 'auto')
        gpus = gpu_list()
        for i, name, gb in gpus:
            self.addItem(f'GPU {i}: {name} ({gb:g} GB)', f'cuda:{i}')
        if not gpus:                                  # nvidia-smi not found: still offer two GPUs by number
            for i in (0, 1):
                self.addItem(f'GPU {i}', f'cuda:{i}')
        if len(gpus) >= 2 or not gpus:
            self.addItem('all GPUs: the detectors spread over them (one worker per GPU)', 'all')
        self.addItem('CPU', 'cpu')
        self.setToolTip('One GPU: the whole run uses that GPU only (the others are hidden from it), so two '
                        'windows can run on two GPUs at once. All GPUs: a matching run deals its detectors round '
                        'the GPUs, one worker process each, into the same job folder (the cloud test, sweep and '
                        'benchmark take one GPU).')

    def value(self) -> str:
        return str(self.currentData() or self.currentText() or 'auto')

    def setValue(self, v) -> None:
        v = str(v or 'auto').strip().lower()
        i = self.findData(v)
        if i < 0:
            self.addItem(v, v)
            i = self.count() - 1
        self.setCurrentIndex(i)


def jobs_row(edit, parent=None):
    """The Jobs field and a File… button for a text file of job numbers (e.g.
    log/OUR_JOBS.txt: a job or range per line, # comments): only the jobs
    listed are opened, so other teams' jobs in the same output folder are
    left alone. edit stays the QLineEdit the dialog reads."""
    w = QtWidgets.QWidget(parent)
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(edit, 1)
    b = QtWidgets.QPushButton('File…')
    b.setToolTip('A text file of job numbers, e.g. log/OUR_JOBS.txt (a job or range per line, # comments): only '
                 'those jobs are opened -- other teams\' jobs in the same folder are left alone')

    def pick():
        cur = edit.text().strip().strip('"')
        start = cur if os.path.isfile(cur) else os.path.join(HERE, 'log')
        path, _ = QtWidgets.QFileDialog.getOpenFileName(w, 'Job numbers', start, 'Text files (*.txt);;All files (*)')
        if path:
            edit.setText(path)
    b.clicked.connect(pick)
    lay.addWidget(b)
    w.button = b
    return w


class PathRow(QtWidgets.QWidget):
    """Line edit + browse button(s)."""

    def __init__(self, kind='dir', filt='All files (*)', parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QtWidgets.QLineEdit()
        lay.addWidget(self.edit, 1)
        self.kind, self.filt = kind, filt
        if kind in ('file', 'file_or_dir'):
            b = QtWidgets.QPushButton('File…')
            b.clicked.connect(self._pick_file)
            lay.addWidget(b)
        if kind in ('dir', 'file_or_dir'):
            b = QtWidgets.QPushButton('Folder…')
            b.clicked.connect(self._pick_dir)
            lay.addWidget(b)

    def _pick_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Select file', self.text(), self.filt)
        if p:
            self.edit.setText(p)

    def _pick_dir(self):
        p = QtWidgets.QFileDialog.getExistingDirectory(self, 'Select folder', self.text())
        if p:
            self.edit.setText(p)

    def text(self):
        return self.edit.text().strip()

    def setText(self, t):
        self.edit.setText(t or '')


GROUP_TITLES = {
    'detector': 'Detector',
    'lgm': "LightGlue matcher — used when 'lgm' is ticked",
    'ada': "AdaLAM matcher — used when 'ada' is ticked",
    'snn': "SNN matcher (ratio test) — used when 'snn' is ticked",
    'fginn': "FGINN matcher — used when 'fginn' is ticked",
    'api': 'imcui thresholds',
    'feature': 'imcui detector model',
    'matcher': 'imcui matcher model',
}


def _group_of(spec):
    if spec.get('scope', 'detector') != 'detector':
        return spec['scope']
    head = spec['name'].split('.', 1)[0]
    return head if '.' in spec['name'] and head in GROUP_TITLES else 'detector'


def fmt_value(v):
    if isinstance(v, bool):
        return 'on' if v else 'off'
    if isinstance(v, float):
        return f'{v:g}'
    return str(v)


def prune_params(specs, values):
    """Drop parameters left at [default]; what remains goes into the job."""
    defaults = {sp['name']: sp['default'] for sp in specs}
    return {k: v for k, v in values.items() if k in defaults and list(v) != [defaults[k]]}


def count_variants(specs, values):
    """(detector variants, {matcher scope: passes}) for the dialog/summary."""
    n, passes = 1, {}
    for sp in specs:
        k = len(values.get(sp['name']) or [sp['default']])
        if sp.get('scope', 'detector') == 'detector':
            n *= k
        else:
            passes[sp['scope']] = passes.get(sp['scope'], 1) * k
    return n, passes


class ParamDialog(QtWidgets.QDialog):
    """Parameters of one detector (and of the matchers it uses).

    Choices and on/off settings are ticked, numbers and text are typed as a
    comma-separated list. Several values = try each one: every combination of
    detector values runs as its own variant and competes for RIVAL_BEST;
    matcher values add matching passes to each variant."""

    def __init__(self, name, specs, values=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f'{name} — parameters')
        self.name = name
        self.specs = list(specs)
        self.widgets = {}
        values = dict(values or {})
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            'Tick, or list comma-separated, every value to try. Each combination of '
            'detector values runs as its own variant and competes for the best result; '
            'matcher values add matching passes.')
        intro.setWordWrap(True)
        lay.addWidget(intro)
        forms = {}
        for sp in self.specs:
            g = _group_of(sp)
            if g not in forms:
                box = QtWidgets.QGroupBox(GROUP_TITLES.get(g, g))
                forms[g] = QtWidgets.QFormLayout(box)
                lay.addWidget(box)
            w = self._make_widget(sp, values.get(sp['name']) or [sp['default']])
            label = QtWidgets.QLabel(sp.get('label') or sp['name'])
            tip = sp.get('help') or ''
            tip = (tip + '  ' if tip else '') + f"default: {fmt_value(sp['default'])}"
            label.setToolTip(tip)
            w.setToolTip(tip)
            forms[g].addRow(label, w)
        if not self.specs:
            lay.addWidget(QtWidgets.QLabel('This detector has no settable parameters.'))
        self.lbl_count = QtWidgets.QLabel('')
        lay.addWidget(self.lbl_count)
        btns = QtWidgets.QDialogButtonBox(BTN_OK | BTN_CANCEL | BTN_DEFAULTS)
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        btns.button(BTN_DEFAULTS).clicked.connect(self.reset_defaults)
        lay.addWidget(btns)
        self._update_count()

    def _make_widget(self, sp, current):
        kind = sp['kind']
        if kind in ('choice', 'bool'):
            options = sp['choices'] if kind == 'choice' else [True, False]
            box = QtWidgets.QWidget()
            grid = QtWidgets.QGridLayout(box)
            grid.setContentsMargins(0, 0, 0, 0)
            box._items = []
            for i, opt in enumerate(options):
                cb = QtWidgets.QCheckBox(fmt_value(opt))
                cb.setChecked(opt in current)
                cb.toggled.connect(self._update_count)
                grid.addWidget(cb, i // 3, i % 3)
                box._items.append((cb, opt))
            self.widgets[sp['name']] = box
            return box
        edit = QtWidgets.QLineEdit(', '.join(fmt_value(v) for v in current))
        edit.setPlaceholderText(fmt_value(sp['default']))
        edit.textChanged.connect(self._update_count)
        self.widgets[sp['name']] = edit
        return edit

    def _parse(self, sp, text):
        toks = [t.strip() for t in text.split(',') if t.strip()]
        if not toks:
            return [sp['default']]
        out = []
        for t in toks:
            try:
                if sp['kind'] == 'int':
                    f = float(t)
                    if f != int(f):
                        raise ValueError
                    out.append(int(f))
                elif sp['kind'] == 'float':
                    out.append(float(t))
                else:
                    out.append(t)
            except ValueError:
                raise ValueError(f"{sp.get('label') or sp['name']}: {t!r} is not a valid "
                                 f"{'whole number' if sp['kind'] == 'int' else 'number'}")
        return list(dict.fromkeys(out))

    def values(self):
        """{param: [values]} for every parameter; raises ValueError if invalid."""
        out = {}
        for sp in self.specs:
            w = self.widgets[sp['name']]
            if sp['kind'] in ('choice', 'bool'):
                vals = [opt for cb, opt in w._items if cb.isChecked()]
                if not vals:
                    raise ValueError(f"{sp.get('label') or sp['name']}: tick at least one value")
            else:
                vals = self._parse(sp, w.text())
            out[sp['name']] = vals
        return out

    def reset_defaults(self):
        for sp in self.specs:
            w = self.widgets[sp['name']]
            if sp['kind'] in ('choice', 'bool'):
                for cb, opt in w._items:
                    cb.setChecked(opt == sp['default'])
            else:
                w.setText(fmt_value(sp['default']))

    def _update_count(self, *_):
        try:
            n, passes = count_variants(self.specs, self.values())
        except ValueError as e:
            self.lbl_count.setText(f'⚠ {e}')
            return
        extra = ''.join(f' · {GROUP_TITLES[k].split(" ")[0]}: {v} pass(es)' for k, v in passes.items())
        self.lbl_count.setText(f'{n} variant(s) of {self.name}{extra}')

    def _accept(self):
        try:
            self.values()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Parameters', str(e))
            return
        self.accept()


# ─────────────────────────────────────────────────────────────────────────────
# main window
# ─────────────────────────────────────────────────────────────────────────────
def scene_folder_name(job) -> str:
    """A pack subfolder's name for a job: its input's product name (the file's stem, or its folder's when the
    file name is generic, e.g. BAND4.tif), with the characters a folder name cannot hold replaced."""
    p = str(job.get('input_path') or '').rstrip('/\\')
    stem = os.path.splitext(os.path.basename(p))[0]
    parent = os.path.basename(os.path.dirname(p))
    name = parent if (len(stem) < 8 or re.match(r'(?i)^band\d*$', stem)) and parent else stem
    return re.sub(r'[^A-Za-z0-9._-]+', '_', name or 'scene')


def pack_folder_name(input_path: str) -> str:
    """A pack folder's name from its input, as the server's input folders are named (…/g1a/<request ID>):
    the request ID among the input's three nearest folders (all digits, 6 or more:
    …/269468481121/input/scene.tif), else the product (scene_folder_name: the file's name, or its folder's
    when the file name is generic, e.g. BAND4.tif)."""
    p = str(input_path or '').replace('\\', '/').rstrip('/')
    ids = [x for x in p.split('/')[-4:-1][::-1] if re.fullmatch(r'\d{6,}', x)]     # nearest first
    return ids[0] if ids else scene_folder_name({'input_path': input_path})


def pack_items(jobs, args, dest: str, truth_folder: str = '', taken=()) -> list:
    """Queued jobs [(label, job)] as packs: each into its own subfolder of the pack folder dest (its
    pack_folder_name: the request ID, else the product; _2, _3 ... when two share one), the server path
    alike; the Pack dialog's other settings
    (weights, code, GPU memory, cache, detectors when the dialog sets them, list only) for all, each job keeping
    its own detectors, matchers and windows otherwise; the truth folder for a job that names no truth file.
    taken: subfolders already used (the pack queue's). Returns pack-queue entries."""
    a = list(args)
    server = a[a.index('--server-dir') + 1] if '--server-dir' in a else ''
    base, i = [], 0
    while i < len(a):
        if a[i] in ('--to', '--server-dir', '--truth-folder'):
            i += 2
            continue
        base.append(a[i])
        i += 1
    used = {os.path.normcase(os.path.normpath(t)) for t in taken}
    out = []
    for label, job in jobs:
        name = pack_folder_name(job.get('input_path') or '')
        k, nm = 1, name
        while os.path.normcase(os.path.normpath(os.path.join(dest, nm))) in used:
            k += 1
            nm = f'{name}_{k}'
        d = os.path.join(dest, nm)
        used.add(os.path.normcase(os.path.normpath(d)))
        ia = ['--to', d, '--server-dir', server.rstrip('/') + '/' + nm] + base
        if truth_folder and not job.get('truth_csv'):
            ia += ['--truth-folder', truth_folder]
        out.append({'args': ia, 'job': job, 'dest': d, 'dry': '--dry-run' in base, 'label': f'{label} -> {d}'})
    return out


class PackDialog(QtWidgets.QDialog):
    """Settings for packing the current job for the GPU server. Folders that
    stay the same (server weights, code path, drive mapping, GPU request) are
    remembered between sessions."""

    DEFAULTS = {'pack/local': '', 'pack/server': '', 'pack/share_local': 'V:\\',
                'pack/share_server': '/maintenance/',
                'pack/weights': '/maintenance/ICIGDev/GPUPOC/input/dqe/imw_runtime/imw_cache',
                'pack/cache': '', 'pack/code': '/maintenance/ICIGDev/GPUPOC/exe/anup/nisar/g1a_automatch/automatch_gpuaas.py',
                'pack/gpu_mb': 40000,
                'pack/all_det': False, 'pack/all_match': False, 'pack/server_set': True, 'pack/good_only': True,
                'pack/speed_fast': True, 'pack/speed_medium': True, 'pack/speed_slow': False, 'pack/truth_folder': '',
                'pack/use_window': True}

    def __init__(self, settings, job, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Pack for the GPU server')
        self.settings = settings
        self.job = job
        get = (lambda k: settings.value(k, self.DEFAULTS[k]))
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel(
            'Copies the image, only the reference tiles it can need, the ground truth and a settings file with '
            'server paths into a folder the server can read, and writes the curl requests.'))
        f = QtWidgets.QFormLayout()
        self.local = PathRow('dir')
        # the folder packs go under (remembered), and the pack's own folder named after the input: its
        # request ID, else its product (pack_folder_name)
        last = str(get('pack/local') or '').rstrip('\\/')
        self.base = str(settings.value('pack/base', '') or '') or (os.path.dirname(last) if last else '')
        self.auto_name = pack_folder_name(job.get('input_path') or '')
        self.local.setText(os.path.join(self.base, self.auto_name) if self.base and self.auto_name else last)
        self.queue_mode = False
        self.local.edit.setPlaceholderText(r'V:\ICIGDev\GPUPOC\input\dqe\g1a\<request ID>')
        self.local.edit.setToolTip('Where to copy the scene: a folder on a drive the GPU server also sees '
                                   '(V: here is /maintenance/ there), named after the input: its request ID, else '
                                   'its product (the folder packs go under is remembered).')
        f.addRow('Copy to (folder on V:)', self.local)
        self.server = QtWidgets.QLineEdit(get('pack/server'))
        self.server.setPlaceholderText('/maintenance/ICIGDev/GPUPOC/input/dqe/g1a/<set>')
        self.server.setToolTip('The same folder as the server sees it; filled in from the share mapping below.')
        f.addRow('Same folder, server path', self.server)
        self.share_local = QtWidgets.QLineEdit(get('pack/share_local'))
        self.share_server = QtWidgets.QLineEdit(get('pack/share_server'))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.share_local)
        row.addWidget(QtWidgets.QLabel('is'))
        row.addWidget(self.share_server)
        f.addRow('Share mapping', row)
        self.weights = QtWidgets.QLineEdit(get('pack/weights'))
        f.addRow('Weights folder on the server', self.weights)
        self.cache = QtWidgets.QLineEdit(get('pack/cache'))
        self.cache.setPlaceholderText('optional: reused preprocessing cache, e.g. /maintenance/.../inter/g1a')
        f.addRow('Cache folder on the server', self.cache)
        self.code = QtWidgets.QLineEdit(get('pack/code'))
        f.addRow('automatch_gpuaas.py on the server', self.code)
        self.gpu_mb = QtWidgets.QSpinBox()
        self.gpu_mb.setRange(500, 200000)
        self.gpu_mb.setSingleStep(1000)
        self.gpu_mb.setSuffix(' MB')
        self.gpu_mb.setValue(int(get('pack/gpu_mb')))
        self.gpu_mb.setToolTip('max_gpu_mem_required: 40000 for the A100, ~19000 for the A4500')
        f.addRow('GPU memory to request', self.gpu_mb)
        # one place for the window sizes: the main window (a second, remembered
        # field here once replaced a job's [256, ..., 1024] with [2048])
        self.windows_info = QtWidgets.QLabel(
            ("auto (the sensor's window, chosen when packing)" if 'auto' in [str(x) for x in job['window_sizes']]
             else f"{fmt_list(job['window_sizes'])} px")
            + f", at most {job['max_num_features']} keypoints per window "
            f"(from the main window)")
        # editing a queued pack: its window sizes can be changed here
        self.win_auto = QtWidgets.QCheckBox('auto (by sensor)')
        self.win_auto.setChecked('auto' in [str(x) for x in job['window_sizes']])
        self.win_edit = QtWidgets.QLineEdit(', '.join(str(x) for x in job['window_sizes'] if str(x) != 'auto')
                                            or '1024')
        self.win_edit.setPlaceholderText('e.g. 512 or 512, 1024')
        self.win_edit.setEnabled(not self.win_auto.isChecked())
        self.win_auto.toggled.connect(lambda on: self.win_edit.setEnabled(not on))
        self.win_note = QtWidgets.QLabel(f"px, at most {job['max_num_features']} keypoints per window")
        wrow = QtWidgets.QWidget()
        wl = QtWidgets.QHBoxLayout(wrow)
        wl.setContentsMargins(0, 0, 0, 0)
        for x in (self.windows_info, self.win_auto, self.win_edit, self.win_note):
            wl.addWidget(x)
        wl.addStretch(1)
        for x in (self.win_auto, self.win_edit, self.win_note):
            x.setVisible(False)
        self.editing = False
        f.addRow('Window sizes', wrow)
        self.btn_in_window = None
        self.all_det = QtWidgets.QCheckBox('every detector the server offers (kornia + imcui)')
        self.all_det.setChecked(str(get('pack/all_det')).lower() == 'true')
        self.all_match = QtWidgets.QCheckBox('every matcher each detector offers')
        self.all_match.setChecked(str(get('pack/all_match')).lower() == 'true')
        self.server_set = QtWidgets.QCheckBox('by speed group:')
        self.server_set.setToolTip('The detectors of the ticked speed groups (any combination), only those that '
                                   'ranked well when ticked; instead of the main window\'s selection')
        self.server_set.setChecked(str(get('pack/server_set')).lower() == 'true')
        n_win = len(job.get('detectors') or [])
        self.use_window = QtWidgets.QCheckBox(f'as ticked in the main window ({n_win})')
        self.use_window.setToolTip('The detectors ticked in the main window (Select: Fast / Medium / Slow, '
                                   'Tick these), with their matchers and settings')
        self.use_window.setChecked(str(get('pack/use_window')).lower() == 'true' and n_win > 0)
        if self.use_window.isChecked():
            self.server_set.setChecked(False)
            self.all_det.setChecked(False)
        self.server_set.toggled.connect(lambda on: on and (self.all_det.setChecked(False),
                                                           self.use_window.setChecked(False)))
        self.all_det.toggled.connect(lambda on: on and (self.server_set.setChecked(False),
                                                        self.use_window.setChecked(False)))
        self.use_window.toggled.connect(lambda on: on and (self.server_set.setChecked(False),
                                                           self.all_det.setChecked(False)))
        self.pack_speeds = {}
        hs = QtWidgets.QHBoxLayout()
        hs.addWidget(self.server_set)
        for label, key in (('fast', 'fast'), ('medium', 'medium'), ('slow', 'slow')):
            cb = QtWidgets.QCheckBox(label)
            cb.setChecked(str(get(f'pack/speed_{key}')).lower() == 'true')
            self.pack_speeds[key] = cb
            hs.addWidget(cb)
        self.pack_good = QtWidgets.QCheckBox('only those that ranked well')
        self.pack_good.setChecked(str(get('pack/good_only')).lower() == 'true')
        hs.addWidget(self.pack_good)
        hs.addStretch(1)
        f.addRow('Detectors', self.use_window)
        f.addRow('', self.all_det)
        f.addRow('', hs)
        f.addRow('Matchers', self.all_match)
        self.truth_folder = PathRow('dir')
        self.truth_folder.setText(get('pack/truth_folder') or '')
        self.truth_folder.setToolTip('When the job names no truth file: each pack takes its own from this folder '
                                     '(named after the input\'s file or one of its folders, e.g. the request ID; '
                                     'a file per band in a product folder too)')
        f.addRow('Truth folder (optional)', self.truth_folder)
        self.dry = QtWidgets.QCheckBox('only list what would be copied, and its size')
        f.addRow('', self.dry)
        lay.addLayout(f)
        bb = _DBB(BTN_OK | BTN_CANCEL)
        bb.button(BTN_OK).setText('Pack')
        self.queued = False
        self.btn_queue = bb.addButton('Add to pack queue', _DBB.ButtonRole.ActionRole
                                      if QT_API != 'PyQt5' else _DBB.ActionRole)
        self.btn_queue.setToolTip('Keep this pack (the job as it is now, with these settings) in the pack queue; '
                                  'load the next scene and add it too, then Run the pack queue')
        self.btn_queue.clicked.connect(self._queue_accept)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.local.edit.textChanged.connect(self._suggest_server)
        if self.base and self.auto_name:
            self._suggest_server(self.local.text())     # the server path for the folder named after the input

    def _queue_accept(self):
        self.queued = True
        self._accept()

    def for_queue(self, n: int):
        """The dialog packing n queued runs at once: each into its own subfolder of 'Copy to', each with its
        own detectors unless chosen here; no 'Add to pack queue'."""
        self.setWindowTitle(f'Pack the {n} queued run(s) for the GPU server')
        self.queue_mode = True
        if self.base:                                   # the folder the packs go under; each its own subfolder
            self.local.setText(self.base)
        self.btn_queue.setVisible(False)
        self.use_window.setText("each queued run's own detectors")
        self.use_window.setEnabled(True)
        self.local.edit.setToolTip('The folder on the share the packs go under: each queued run in its own '
                                   'subfolder named after its input (its request ID, else its product)')
        self.windows_info.setText("each queued run's own window sizes and keypoints")

    def apply_args(self, args):
        """Fill the dialog from a queued pack's arguments (Edit in the pack queue)."""
        a = list(args or [])

        def val(flag):
            return a[a.index(flag) + 1] if flag in a and a.index(flag) + 1 < len(a) else None
        for flag, w in (('--to', self.local), ('--server-dir', self.server), ('--server-weights', self.weights),
                        ('--code-path', self.code), ('--server-cache', self.cache)):
            v = val(flag)
            if v is not None:
                w.setText(v)
        if val('--gpu-mb'):
            self.gpu_mb.setValue(int(float(val('--gpu-mb'))))
        if val('--truth-folder') is not None:
            self.truth_folder.setText(val('--truth-folder'))
        sets = [a[i + 1] for i, x in enumerate(a) if x == '--set' and i + 1 < len(a)]
        self.all_det.setChecked('detectors=all' in sets)
        self.server_set.setChecked(any(x.startswith('detectors=[') for x in sets))
        self.use_window.setChecked(not any(x.startswith('detectors=') for x in sets))
        self.all_match.setChecked('matchers=all' in sets)
        self.dry.setChecked('--dry-run' in a)

    def set_editing(self, in_window=None):
        """A queued pack being edited: its window sizes editable here, one button that saves it back
        in its place; in_window: a slot for 'Other job settings…' (the job back in the main window)."""
        self.queued = True
        self.editing = True
        self.btn_queue.setVisible(False)
        self.windows_info.setVisible(False)
        for x in (self.win_auto, self.win_edit, self.win_note):
            x.setVisible(True)
        b = self.findChild(QtWidgets.QDialogButtonBox)
        if b is not None and b.button(BTN_OK) is not None:
            b.button(BTN_OK).setText('Save to pack queue')
        if b is not None and in_window is not None:
            self.btn_in_window = b.addButton('Other job settings…', _DBB.ButtonRole.ActionRole
                                             if QT_API != 'PyQt5' else _DBB.ActionRole)
            self.btn_in_window.setToolTip('Load this pack\'s job into the main window to change its input, band, '
                                          'truth, detectors …; then Save to pack queue… there')
            self.btn_in_window.clicked.connect(lambda: (self.reject(), in_window()))
        self.setWindowTitle('Pack for the GPU server -- editing a queued pack')

    def window_sizes(self):
        """The window sizes chosen here (editing): ['auto'] or the sizes typed."""
        if self.win_auto.isChecked():
            return ['auto']
        ws = [w for w in parse_int_list(self.win_edit.text(), 'Window sizes') if w]
        if not ws:
            raise ValueError('Window sizes: give at least one size (e.g. 512), or tick auto.')
        return ws

    def _suggest_server(self, text):
        """V:\\X\\Y -> /maintenance/X/Y with the share mapping."""
        lp, sp = self.share_local.text(), self.share_server.text()
        if lp and text.lower().startswith(lp.lower()):
            rest = text[len(lp):].replace('\\', '/').strip('/')
            self.server.setText(sp.rstrip('/') + '/' + rest)

    def args(self):
        a = ['--to', self.local.text(), '--server-dir', self.server.text().strip(),
             '--server-weights', self.weights.text().strip(), '--code-path', self.code.text().strip(),
             '--gpu-mb', str(self.gpu_mb.value())]
        if self.cache.text().strip():
            a += ['--server-cache', self.cache.text().strip()]
        if self.all_det.isChecked():
            a += ['--set', 'detectors=all']
        elif self.server_set.isChecked():
            chosen = detector_set([k for k, cb in self.pack_speeds.items() if cb.isChecked()], self.pack_good.isChecked())
            if not chosen:
                raise ValueError('Tick at least one speed group (fast, medium, slow).')
            a += ['--set', 'detectors=' + json.dumps(chosen)]
        if self.all_match.isChecked():
            a += ['--set', 'matchers=all']
        if self.dry.isChecked():
            a.append('--dry-run')
        if self.truth_folder.text().strip() and not self.job.get('truth_csv'):
            a += ['--truth-folder', self.truth_folder.text().strip()]
        if self.editing:
            return a, dict(self.job, window_sizes=self.window_sizes())
        return a, self.job

    def _accept(self):
        if not self.local.text() or not self.server.text().strip().startswith('/'):
            QtWidgets.QMessageBox.warning(self, 'Pack', 'Give the folder on the share, and the same folder '
                                                        'as the server sees it (starting with /).')
            return
        try:
            self.args()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Pack', str(e))
            return
        here = self.local.text().rstrip('\\/')
        self.settings.setValue('pack/base', here if self.queue_mode else os.path.dirname(here))
        for key, val in (('pack/local', self.local.text()), ('pack/server', self.server.text().strip()),
                         ('pack/share_local', self.share_local.text()), ('pack/share_server', self.share_server.text()),
                         ('pack/weights', self.weights.text().strip()), ('pack/cache', self.cache.text().strip()),
                         ('pack/code', self.code.text().strip()), ('pack/gpu_mb', self.gpu_mb.value()),
                         ('pack/truth_folder', self.truth_folder.text().strip()),
                         ('pack/all_det', self.all_det.isChecked()), ('pack/all_match', self.all_match.isChecked()),
                         ('pack/server_set', self.server_set.isChecked()), ('pack/good_only', self.pack_good.isChecked()),
                         ('pack/use_window', self.use_window.isChecked()),
                         ('pack/speed_fast', self.pack_speeds['fast'].isChecked()),
                         ('pack/speed_medium', self.pack_speeds['medium'].isChecked()),
                         ('pack/speed_slow', self.pack_speeds['slow'].isChecked())):
            self.settings.setValue(key, val)
        self.accept()


class ReportDialog(QtWidgets.QDialog):
    """A read-only text report with a Copy button."""

    def __init__(self, title, text, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1000, 600)
        lay = QtWidgets.QVBoxLayout(self)
        self.text = QtWidgets.QPlainTextEdit(text)
        self.text.setReadOnly(True)
        mono = QtGui.QFont('Monospace')
        mono.setStyleHint(QtGui.QFont.StyleHint.TypeWriter if QT_API != 'PyQt5' else QtGui.QFont.TypeWriter)
        self.text.setFont(mono)
        lay.addWidget(self.text, 1)
        row = QtWidgets.QHBoxLayout()
        copy = QtWidgets.QPushButton('Copy all')
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.text.toPlainText()))
        row.addWidget(copy)
        row.addStretch(1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)


class WeightsDialog(QtWidgets.QDialog):
    """Result of a weights check: one row per detector x weight file."""

    COLS = ['detector', 'status', 'file', 'model', 'found in / download from', 'needed by']

    def __init__(self, ev, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Model weights')
        self.resize(1100, 600)
        self.ev = ev
        lay = QtWidgets.QVBoxLayout(self)
        s = ev.get('summary', {})
        head = QtWidgets.QLabel(
            f"{s.get('files', 0)} weight file(s) for {s.get('detectors', 0)} detector(s): "
            f"{s.get('found', 0)} found, {s.get('missing', 0)} missing or damaged "
            f"({ev.get('mode', 'check')} mode).\nSearched: "
            + '; '.join(ev.get('torch_folders', []) + ev.get('hf_caches', []))
            + (f"\nPut missing torch-hub files, under the name shown, in: {ev.get('put_in')}"
               if ev.get('missing') else ''))
        head.setWordWrap(True)
        head.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse if QT_API != 'PyQt5'
                                     else Qt.TextSelectableByMouse)
        lay.addWidget(head)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setEditTriggers(NO_EDIT)
        self.table.setSelectionBehavior(SEL_ROWS)
        bad_brush = QtGui.QBrush(QtGui.QColor(255, 215, 215))
        for d in ev.get('detectors', []):
            files = d.get('files') or [{'status': d['status'], 'file': '(none needed)' if d['status'] ==
                                        'no weights' else '', 'model': '', 'source': '', 'folder': '',
                                        'needed_by': [], 'all_variants': True}]
            for f in files:
                r = self.table.rowCount()
                self.table.insertRow(r)
                where = f.get('folder') if f['status'] == 'ok' else f.get('source', '')
                need = 'all variants' if f.get('all_variants') else ', '.join(f.get('needed_by', []))
                vals = [d['detector'], f['status'], f.get('file', ''), f.get('model', ''), where, need]
                for c, v in enumerate(vals):
                    it = QtWidgets.QTableWidgetItem(str(v))
                    it.setToolTip(str(v))
                    if f['status'] not in ('ok', 'no weights'):
                        it.setBackground(bad_brush)
                    self.table.setItem(r, c, it)
            for v in d.get('variants', []):
                if v.get('status') in ('error', 'partial'):
                    r = self.table.rowCount()
                    self.table.insertRow(r)
                    for c, val in enumerate([d['detector'], v['status'], '', '', v.get('error', ''),
                                             v.get('variant', '')]):
                        it = QtWidgets.QTableWidgetItem(str(val))
                        it.setToolTip(str(val))
                        it.setBackground(bad_brush)
                        self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        lay.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        copy = QtWidgets.QPushButton('Copy missing list')
        copy.setEnabled(bool(ev.get('missing')))
        copy.clicked.connect(self.copy_missing)
        row.addWidget(copy)
        row.addStretch(1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)

    def missing_text(self) -> str:
        return '\n'.join(f"{m['file']}\t{m['source']}\t{', '.join(m.get('detectors', []))}"
                         for m in self.ev.get('missing', []))

    def copy_missing(self):
        QtWidgets.QApplication.clipboard().setText(self.missing_text())


class TruthDialog(QtWidgets.QDialog):
    """Detector + matcher ranking against the ground truth (best setting each)."""

    COLS = [('rank', '#'), ('channel', 'channel'), ('detector', 'detector'), ('matcher_family', 'matcher'),
            ('best_matcher_setting', 'setting'), ('ransac', 'RANSAC'), ('sweep', 'sweep'),
            ('truth_rmse_m', 'RMSE m'), ('truth_mean_dE_m', 'bias dE m'), ('truth_mean_dN_m', 'bias dN m'),
            ('truth_max_m', 'max m'), ('truth_reached', 'reached'), ('truth_total', 'of'),
            ('n_chips', 'chips')]

    def __init__(self, ev, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Detector + matcher vs ground truth')
        self.resize(1100, 520)
        lay = QtWidgets.QVBoxLayout(self)
        files = ev.get('files') or {}
        head = QtWidgets.QLabel(
            f"{ev.get('n_truth', '?')} ground-truth point(s). Each detector + matcher at its best setting; "
            f"ranked by truth points reached, then RMSE of (tool - truth).\nAll configurations: "
            f"{files.get('TRUTH_RANKING', '')}\nPer truth point: {files.get('TRUTH_POINTS', '')}")
        head.setWordWrap(True)
        lay.addWidget(head)
        t = QtWidgets.QTableWidget(0, len(self.COLS))
        t.setHorizontalHeaderLabels([c[1] for c in self.COLS])
        t.setEditTriggers(NO_EDIT)
        t.setSelectionBehavior(SEL_ROWS)
        for row in ev.get('top') or []:
            r = t.rowCount()
            t.insertRow(r)
            for c, (key, _) in enumerate(self.COLS):
                v = row.get(key)
                txt = '' if v is None else (f'{v:.1f}' if isinstance(v, float) else str(v))
                t.setItem(r, c, QtWidgets.QTableWidgetItem(txt))
        t.resizeColumnsToContents()
        self.table = t
        lay.addWidget(t, 1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(self.accept)
        lay.addWidget(close)


class CrossResultDialog(QtWidgets.QDialog):
    """CROSS_ALL.csv as a table: each job and channel, cross-checked against
    the best single configuration."""

    COLS = [('job', 'job'), ('channel', 'channel'), ('mode', 'from'), ('top_n', 'top'), ('min_agree', 'agree'),
            ('cells_kept', 'cells kept'), ('cells_with_matches', 'of'), ('points', 'points'),
            ('cross_rmse_m', 'cross RMSE m'), ('truth_rmse_m', 'cross RMSE m (matches)'),
            ('cross_reached', 'reached'), ('truth_total', 'of'), ('best_single_rmse_m', 'best single m'),
            ('reliable', 'reliable'), ('kept_share', 'share of cells'), ('reused', 'read back'),
            ('best_single', 'best single'), ('configs', 'configurations compared'), ('csv', 'RIVAL_CROSS')]

    def __init__(self, path, parent=None):
        super().__init__(parent)
        import csv as _csv
        self.setWindowTitle('Cross-check results')
        self.resize(1300, 560)
        lay = QtWidgets.QVBoxLayout(self)
        rows = list(_csv.DictReader(open(path, encoding='utf-8'))) if os.path.exists(path) else []
        head = QtWidgets.QLabel(f'{len(rows)} row(s) from {path}. "matches": the full check on the match files '
                                f'(RIVAL_CROSS written); "truth points": the check replayed at the ground-truth '
                                f'points. Double-click a row to open its job folder.')
        head.setWordWrap(True)
        lay.addWidget(head)
        cols = [c for c in self.COLS if any(r.get(c[0]) not in (None, '') for r in rows)] or self.COLS
        t = QtWidgets.QTableWidget(0, len(cols))
        t.setHorizontalHeaderLabels([c[1] for c in cols])
        t.setEditTriggers(NO_EDIT)
        t.setSelectionBehavior(SEL_ROWS)
        for row in rows:
            r = t.rowCount()
            t.insertRow(r)
            for c, (key, _) in enumerate(cols):
                v = row.get(key) or ''
                try:
                    v = f'{float(v):.0f}' if key.endswith('_m') and v else v
                except ValueError:
                    pass
                t.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))
        t.resizeColumnsToContents()
        base = os.path.dirname(path)
        t.cellDoubleClicked.connect(lambda r, c: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(
            os.path.join(base, t.item(r, 0).text()))))
        self.table = t
        lay.addWidget(t, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Open folder')
        b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(base)))
        row.addWidget(b)
        row.addStretch(1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)


def csv_table(path, cols=None, where=None):
    """A read-only table of a CSV (all columns, or [(key, header)]), rows
    filtered by where(row) when given."""
    import csv as _csv
    rows = list(_csv.DictReader(open(path, encoding='utf-8'))) if os.path.exists(path) else []
    if where:
        rows = [r for r in rows if where(r)]
    if cols is None:
        cols = [(k, k) for k in (rows[0].keys() if rows else [])]
    t = QtWidgets.QTableWidget(len(rows), len(cols))
    t.setHorizontalHeaderLabels([c[1] for c in cols])
    t.setEditTriggers(NO_EDIT)
    t.setSelectionBehavior(SEL_ROWS)
    for r, row in enumerate(rows):
        for c, (key, _) in enumerate(cols):
            v = row.get(key) or ''
            try:
                if v and ('rmse' in key or key.endswith('_pct') or key.endswith('_km') or key.endswith('_rate')):
                    v = f'{float(v):.3g}' if abs(float(v)) < 10 else f'{float(v):.0f}'
            except ValueError:
                pass
            t.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))
    t.setSortingEnabled(True)
    t.resizeColumnsToContents()
    return t


class FinishDialog(QtWidgets.QDialog):
    """Finish a job folder (automatch_job finish): a server job opened from
    here through the share mapping, or a local one. The detectors it skipped
    (missing weights on the server) run again here, the rest are reused, and
    the truth comparison, the cross-check and the RIVAL files are made afresh
    with the current code."""

    def __init__(self, settings, job, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Finish a job')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        self.folder = PathRow('dir')
        self.folder.setText(settings.value('finish_folder', '') or '')
        self.folder.setToolTip("The job's output folder, e.g. V:\\ICIGDev\\GPUPOC\\output\\output1066")
        f.addRow('Job folder', self.folder)
        self.share_local = QtWidgets.QLineEdit(settings.value('pack/share_local', 'V:\\'))
        self.share_server = QtWidgets.QLineEdit(settings.value('pack/share_server', '/maintenance/'))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.share_local)
        row.addWidget(QtWidgets.QLabel('here  =  on the server'))
        row.addWidget(self.share_server)
        f.addRow('Share mapping', row)
        self.rerun = QtWidgets.QComboBox()
        self.rerun.addItems(['the detectors whose weights were missing', 'every failed detector', 'every detector'])
        f.addRow('Run again', self.rerun)
        self.device = DeviceCombo()
        self.device.setValue(job.get('device') or 'auto')
        f.addRow('Device', self.device)
        note = QtWidgets.QLabel('Reused: every finished detector of the job. Then the truth comparison, the '
                                'cross-check, RIVAL_FINAL and RIVAL_BEST_FINAL are made afresh. The job\'s own '
                                'settings file is kept as job_used_server.json.')
        note.setWordWrap(True)
        f.addRow(note)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton('Finish job', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
                     if QT_API != 'PyQt5' else QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel if QT_API != 'PyQt5'
                     else QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _ok(self):
        d = self.folder.text().strip()
        if not os.path.isfile(os.path.join(d, 'job_used.json')):
            QtWidgets.QMessageBox.warning(self, 'Finish a job', 'Choose a job output folder (it holds job_used.json).')
            return
        self.settings.setValue('finish_folder', d)
        self.settings.setValue('pack/share_local', self.share_local.text().strip())
        self.settings.setValue('pack/share_server', self.share_server.text().strip())
        self.accept()

    def args(self):
        a = ['finish', self.folder.text().strip(), '--rerun', ('missing', 'failed', 'all')[self.rerun.currentIndex()]]
        if self.share_local.text().strip() and self.share_server.text().strip():
            a += ['--share-local', self.share_local.text().strip(), '--share-server', self.share_server.text().strip()]
        if self.device.value() != 'auto':
            a += ['--device', self.device.value()]
        return a


class TruthCheckDialog(QtWidgets.QDialog):
    """Compare finished jobs with their truth files, nothing matched again
    (automatch_job truthcheck): server and workstation job folders, a truth
    folder (truth files named after each input's file or folder), optionally
    the final points picked again with the new truth."""

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Compare finished jobs with truth')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        self.folders = QtWidgets.QListWidget()
        self.folders.setMaximumHeight(80)
        self.folders.setToolTip('Job output folders, or folders of them: the server\'s output (through the share '
                                'mapping) and the workstation\'s; auto steps and tiers too. Or point files (RIVAL '
                                'CSV, e.g. another tool\'s result beside a job\'s RIVAL_FINAL_*.csv): each scored '
                                'alike against the one truth file (TRUTH_CHECK_FILES.png beside the first)')
        for p in json.loads(settings.value('truthcheck_folders', '[]') or '[]'):
            self.folders.addItem(p)
        bl = QtWidgets.QVBoxLayout()
        b_add, b_rem = QtWidgets.QPushButton('Add…'), QtWidgets.QPushButton('Remove')
        b_files = QtWidgets.QPushButton('Add files…')
        b_files.setToolTip('Point files (RIVAL CSV) to score against one truth file, e.g. another team\'s result '
                           'and the job\'s RIVAL_FINAL_<band>_<level>px.csv')
        b_add.clicked.connect(self._add)
        b_files.clicked.connect(self._add_files)
        b_rem.clicked.connect(lambda: [self.folders.takeItem(self.folders.row(i)) for i in self.folders.selectedItems()])
        bl.addWidget(b_add)
        bl.addWidget(b_files)
        bl.addWidget(b_rem)
        bl.addStretch(1)
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(self.folders, 1)
        hl.addLayout(bl)
        f.addRow('Jobs or point files', hl)
        self.truth_folder = PathRow('dir')
        self.truth_folder.setText(settings.value('truthcheck_truth_folder', '') or '')
        self.truth_folder.setToolTip('The truth files, each named after its input: the image\'s file name or one of '
                                     'its folders (e.g. the request ID); pts_<name>_band4.csv also matches. A job '
                                     'without one there uses the truth file it names')
        f.addRow('Truth folder', self.truth_folder)
        self.truth_file = PathRow('file')
        self.truth_file.setText('')
        self.truth_file.setToolTip('Or one truth file for every job given (e.g. one job folder)')
        f.addRow('or one truth file', self.truth_file)
        self.redo = QtWidgets.QCheckBox('redo the final points with the new truth (from the saved matches)')
        self.redo.setChecked(True)
        self.all = QtWidgets.QCheckBox('every job with a truth file (not only those whose truth file changed)')
        for cb in (self.redo, self.all):
            cb.setToolTip('Job folders only: point files are scored as they are. Redoing a job\'s final points picks '
                          'them by the truth -- untick it to keep a blind result for comparing with another tool')
        f.addRow(self.redo)
        f.addRow(self.all)
        self.folders.model().rowsInserted.connect(lambda *_: self._sync())
        self.folders.model().rowsRemoved.connect(lambda *_: self._sync())
        self._sync()
        self.share_local = QtWidgets.QLineEdit(settings.value('pack/share_local', 'V:\\'))
        self.share_server = QtWidgets.QLineEdit(settings.value('pack/share_server', '/maintenance/'))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.share_local)
        row.addWidget(QtWidgets.QLabel('here  =  on the server'))
        row.addWidget(self.share_server)
        f.addRow('Share mapping', row)
        bb = _DBB(BTN_OK | BTN_CANCEL)
        bb.button(BTN_OK).setText('Compare')
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _add(self, path: str = ''):
        p = path or QtWidgets.QFileDialog.getExistingDirectory(self, 'Job folder, or a folder of jobs')
        if p:
            self.folders.addItem(p)

    def _add_files(self, paths=None):
        if not paths:
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, 'Point files (RIVAL CSV) to score against the truth',
                                                              '', 'CSV (*.csv)')
        for p in paths or []:
            self.folders.addItem(p)

    def files(self):
        return [p for p in self.paths() if p.lower().endswith('.csv') and os.path.isfile(p)]

    def jobs(self):
        return [p for p in self.paths() if p not in self.files()]

    def _sync(self):
        """The two ticks act on job folders only: greyed out while the list holds point files alone."""
        on = bool(self.jobs()) or not self.paths()
        for cb in (self.redo, self.all):
            cb.setEnabled(on)

    def paths(self):
        return [self.folders.item(i).text() for i in range(self.folders.count())]

    def _ok(self):
        if not self.paths():
            QtWidgets.QMessageBox.warning(self, 'Compare with truth', 'Add at least one job folder.')
            return
        if not (self.truth_folder.text().strip() or self.truth_file.text().strip()):
            QtWidgets.QMessageBox.warning(self, 'Compare with truth', 'Choose the truth folder (or one truth file).')
            return
        if self.files() and not self.truth_file.text().strip():
            QtWidgets.QMessageBox.warning(self, 'Compare with truth', 'Point files are scored against one truth '
                                          'file: choose it under "or one truth file".')
            return
        self.settings.setValue('truthcheck_folders', json.dumps(self.paths()))
        self.settings.setValue('truthcheck_truth_folder', self.truth_folder.text().strip())
        self.settings.setValue('pack/share_local', self.share_local.text().strip())
        self.settings.setValue('pack/share_server', self.share_server.text().strip())
        self.accept()

    def args(self):
        a = ['truthcheck'] + self.paths()
        if self.truth_file.text().strip():
            a += ['--truth', self.truth_file.text().strip()]
        if self.truth_folder.text().strip():
            a += ['--truth-folder', self.truth_folder.text().strip()]
        if self.redo.isChecked() and self.jobs():
            a.append('--redo-final')
        if self.all.isChecked() and self.jobs():
            a.append('--all')
        if self.share_local.text().strip() and self.share_server.text().strip():
            a += ['--share-local', self.share_local.text().strip(), '--share-server', self.share_server.text().strip()]
        return a


class CollectDialog(QtWidgets.QDialog):
    """Copy what to upload from finished job folders, each file named by its job
    (automatch_collect): nothing has to be renamed inside the job folders."""

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Collect files for upload')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        f.addRow(QtWidgets.QLabel('Copies each finished job\'s log, job_used.json, TRUTH_RANKING and PERFORMANCE '
                                  '(and the extras ticked below) into one folder, named by the job '
                                  '(automatch_1706.log, TRUTH_RANKING_1706.csv ...). The job folders are not '
                                  'changed; PNGs are left out.'))
        self.folder = PathRow('dir')
        self.folder.setText(settings.value('collect_folder', '') or '')
        self.folder.setToolTip('A job folder or a folder of jobs (e.g. V:\\ICIGDev\\GPUPOC\\output)')
        f.addRow('Job folder(s)', self.folder)
        self.jobs = QtWidgets.QLineEdit(settings.value('collect_jobs', '') or '')
        self.jobs.setPlaceholderText('all, or e.g. 1690-1710, or a file of them (File…)')
        f.addRow('Jobs', jobs_row(self.jobs, self))
        self.to = PathRow('dir')
        self.to.setText(settings.value('collect_to', '') or '')
        self.to.setToolTip('A folder of its own for the copies (the one you upload from)')
        f.addRow('Copy to', self.to)
        self.split = QtWidgets.QDoubleSpinBox()
        self.split.setRange(0.0, 1000.0)
        self.split.setDecimals(1)
        self.split.setSuffix(' MB')
        self.split.setValue(float(settings.value('collect_split', 0.0) or 0.0))
        self.split.setToolTip('Logs larger than this are cut into parts aa, ab, ... at line ends (0: whole)')
        f.addRow('Split logs over', self.split)
        self.extras = QtWidgets.QCheckBox('Also extras (CLOUD_INFO, CLOUD_PARAMS, TRUTH_CHECK, CROSS_SUMMARY)')
        self.extras.setChecked(str(settings.value('collect_extras', 'false')).lower() == 'true')
        f.addRow('', self.extras)
        hf = QtWidgets.QHBoxLayout()
        self.take = {}
        for sub in ('CLOUDMASKED', 'FILTERED', 'UNFILTERED'):
            cb = QtWidgets.QCheckBox(sub)
            cb.setChecked(str(settings.value(f'collect_{sub}', 'false')).lower() == 'true')
            cb.setToolTip(f"Filter points' results in <job>/{sub}/" + (' (or CLOUDFREE/, its earlier name)' if sub == 'CLOUDMASKED' else '') + f", as {sub}_TRUTH_RANKING_<job>.csv ...")
            self.take[sub] = cb
            hf.addWidget(cb)
        hf.addStretch(1)
        f.addRow('Also Filter points\' results', hf)
        bb = _DBB(BTN_OK | BTN_CANCEL)
        bb.button(BTN_OK).setText('Collect')
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def args(self):
        a = ['collect', self.folder.text().strip(), '--to', self.to.text().strip()]
        if self.jobs.text().strip():
            a += ['--jobs', self.jobs.text().strip()]
        if self.split.value() > 0:
            a += ['--split-mb', f'{self.split.value():g}']
        if self.extras.isChecked():
            a.append('--extras')
        taken = [k for k, cb in self.take.items() if cb.isChecked()]
        if taken:
            a += ['--filtered'] + taken
        return a

    def _accept(self):
        if not os.path.isdir(self.folder.text().strip()) or not self.to.text().strip():
            QtWidgets.QMessageBox.warning(self, 'Collect', 'Choose an existing job folder (or folder of jobs) and '
                                                           'the folder to copy to.')
            return
        try:
            import automatch_cross as X
            X.parse_jobs(self.jobs.text())
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Collect', str(e))
            return
        for k, v in (('collect_folder', self.folder.text().strip()), ('collect_jobs', self.jobs.text().strip()),
                     ('collect_to', self.to.text().strip()), ('collect_split', self.split.value()),
                     ('collect_CLOUDMASKED', self.take['CLOUDMASKED'].isChecked()),
                     ('collect_extras', self.extras.isChecked()),
                     ('collect_FILTERED', self.take['FILTERED'].isChecked()),
                     ('collect_UNFILTERED', self.take['UNFILTERED'].isChecked())):
            self.settings.setValue(k, v)
        self.accept()


class FilterDialog(QtWidgets.QDialog):
    """Filter finished jobs (automatch_job filter): matches on cloud and
    inside featureless areas (water bodies, uniform blobs) left out, the job
    scored again into <job>/FILTERED/, with RIVAL_FINAL and the report. With
    neither filter ticked nothing is left out: the job is scored and
    cross-checked again with the settings below into <job>/UNFILTERED/."""

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Filter points of finished jobs')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        self.folder = PathRow('dir')
        self.folder.setText(settings.value('filter_folder', '') or '')
        self.folder.setToolTip('A job folder or a folder of jobs (workstation or, through the share mapping, server)')
        f.addRow('Job folder(s)', self.folder)
        self.jobs = QtWidgets.QLineEdit(settings.value('filter_jobs', '') or '')
        self.jobs.setPlaceholderText("all, or e.g. 1064-1069, or a file of them (File…, e.g. log/OUR_JOBS.txt)")
        self.jobs.setToolTip('On the server\'s output folder give the jobs (or a file of them): only those are '
                             'opened and written into, other teams\' jobs there are left alone')
        f.addRow('Jobs', jobs_row(self.jobs, self))
        self.share_local = QtWidgets.QLineEdit(settings.value('pack/share_local', 'V:\\'))
        self.share_server = QtWidgets.QLineEdit(settings.value('pack/share_server', '/maintenance/'))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.share_local)
        row.addWidget(QtWidgets.QLabel('here  =  on the server'))
        row.addWidget(self.share_server)
        f.addRow('Share mapping', row)
        self.truth_folder = PathRow('dir')
        self.truth_folder.setText(settings.value('filter_truth_folder', '') or '')
        self.truth_folder.setToolTip('A folder of truth files here: a job whose own truth file is gone (deleted) or '
                                     'that names none takes its own from it, by its input\'s file name or request '
                                     'ID, its band first')
        f.addRow('Truth folder (optional)', self.truth_folder)
        self.cloud = QtWidgets.QCheckBox('cloud (the sensor\'s cloud method)')
        self.cloud.setChecked(True)
        self.interior = QtWidgets.QCheckBox('inside featureless areas (water, uniform blobs; their edges kept)')
        self.interior.setChecked(True)
        for cb in (self.cloud, self.interior):
            cb.setToolTip('Neither ticked: no filter -- every match kept, the job scored and cross-checked again '
                          'with the settings below (blind, cells, agreement levels ...) into <job>/UNFILTERED/')
        f.addRow(self.cloud)
        self.classes = QtWidgets.QComboBox()
        self.classes.addItems(['as each job set it', 'thick cloud only', 'thick and thin cloud',
                               'thick, thin cloud and shadow'])
        self.classes.setToolTip('Which cloud classes leave their matches out')
        self.cloud.toggled.connect(self.classes.setEnabled)
        f.addRow('Cloud classes', self.classes)
        f.addRow(self.interior)
        self.edge = QtWidgets.QDoubleSpinBox()
        self.edge.setRange(1, 50)
        self.edge.setValue(4)
        self.edge.setSuffix(' px')
        self.edge.setToolTip('A match is inside when no textured pixel lies within this distance (input pixels)')
        f.addRow('Edge distance', self.edge)
        # the cross-check on the filtered matches: consistent points, final picks, RIVAL files
        self.top = QtWidgets.QSpinBox()
        self.top.setRange(2, 40)
        self.top.setValue(int(settings.value('filter_top_n', 10) or 10))     # 10 compared since 2027-01-01
        self.agree = QtWidgets.QSpinBox()
        self.agree.setRange(1, 40)
        self.agree.setValue(int(settings.value('filter_agree', 3) or 3))
        self.cell_px = QtWidgets.QLineEdit(settings.value('filter_cell_px', 'auto') or 'auto')
        self.cell_px.setMaximumWidth(90)
        self.cell_px.setToolTip('Agreement levels (px): consistent points where the top detectors agree in cells '
                                'of this size, and a final pick from each level. auto: each job\'s own (new jobs: by '
                                'sensor, MV 24, 48 px, HS / HV / ML 12, 24, other inputs 64, 128)')
        self.final_points = QtWidgets.QSpinBox()
        self.final_points.setRange(0, 1000)
        self.final_points.setValue(int(settings.value('filter_final_points', 24) or 24))
        self.final_points.setToolTip('Refined points over the scene (one per sub-tile); 0: none')
        self.agree_levels = QtWidgets.QLineEdit(settings.value('filter_agree_levels', '') or '')
        self.agree_levels.setMaximumWidth(80)
        self.agree_levels.setPlaceholderText('off')
        self.agree_levels.setToolTip('Also the consistent points where at least this many detectors agree, each '
                                     'level its own RIVAL_CONSISTENT_<band>_<L>px_a<K>.csv (e.g. 3, 5, 8: compared '
                                     'among the top 8, or the top above when larger). Empty: off')
        self.agree_top = QtWidgets.QSpinBox()
        self.agree_top.setRange(0, 40)
        self.agree_top.setSpecialValueText('auto')
        self.agree_top.setValue(int(settings.value('filter_agree_top', 0) or 0))
        self.agree_top.setToolTip('With agreeing levels: how many detectors are compared (auto: the top above, at '
                                  'least the largest level; one configuration per detector)')
        row2 = QtWidgets.QHBoxLayout()
        for label, wid in (('top', self.top), ('agreeing', self.agree), ('cells', self.cell_px),
                           ('refined points', self.final_points), ('agreeing levels', self.agree_levels),
                           ('of the top', self.agree_top)):
            row2.addWidget(QtWidgets.QLabel(label))
            row2.addWidget(wid)
        row2.addStretch(1)
        f.addRow('Consistent points', row2)
        self.blind = QtWidgets.QCheckBox('pick the top methods without the truth (blind: to compare with another tool)')
        self.blind.setToolTip('By default a job with a truth file (or compared with one) picks its top methods by '
                              'the truth ranking; ticked, they are picked by how well they agree, and the truth only '
                              'scores the result')
        self.blind.setChecked(settings.value('filter_blind', 'false') in (True, 'true', '1'))
        f.addRow(self.blind)
        self.report = QtWidgets.QCheckBox('the report (REPORT/: plots, shapefiles, statistics)')
        self.report.setToolTip('Unticked: faster over many jobs; a later run with it ticked makes only the report')
        self.report.setChecked(settings.value('filter_report', 'true') in (True, 'true', '1'))
        f.addRow(self.report)
        self.redo = QtWidgets.QCheckBox('do jobs again that were filtered before with these settings')
        self.redo.setToolTip('Unticked: a job done before with the same settings is read back, so a run that was cut '
                             'off goes on where it stopped')
        f.addRow(self.redo)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton('Filter', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
                     if QT_API != 'PyQt5' else QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel if QT_API != 'PyQt5'
                     else QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _ok(self):
        if not os.path.isdir(self.folder.text().strip()):
            QtWidgets.QMessageBox.warning(self, 'Filter', 'Choose an existing job folder or folder of jobs.')
            return
        try:
            self.levels()
        except ValueError:
            QtWidgets.QMessageBox.warning(self, 'Filter', 'Agreeing levels: whole numbers, e.g. 3, 5, 8')
            return
        try:
            import automatch_cross as X
            X.parse_jobs(self.jobs.text())
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Filter', str(e))
            return
        if self.truth_folder.text() and not os.path.isdir(self.truth_folder.text()):
            QtWidgets.QMessageBox.warning(self, 'Filter', 'The truth folder does not exist (or leave it empty).')
            return
        self.settings.setValue('filter_truth_folder', self.truth_folder.text())
        self.settings.setValue('filter_folder', self.folder.text().strip())
        self.settings.setValue('filter_jobs', self.jobs.text().strip())
        try:
            import automatch_cross as X
            X.cell_levels(self.cell_px.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, 'Filter', 'Agreement cells: numbers in pixels, e.g. 64, 128')
            return
        for key, v in (('filter_top_n', self.top.value()), ('filter_agree', self.agree.value()),
                       ('filter_cell_px', self.cell_px.text()), ('filter_final_points', self.final_points.value()),
                       ('filter_blind', 'true' if self.blind.isChecked() else 'false'),
                       ('filter_agree_levels', self.agree_levels.text().strip()),
                       ('filter_agree_top', self.agree_top.value()),
                       ('filter_report', 'true' if self.report.isChecked() else 'false')):
            self.settings.setValue(key, v)
        self.settings.setValue('pack/share_local', self.share_local.text().strip())
        self.settings.setValue('pack/share_server', self.share_server.text().strip())
        self.accept()

    def levels(self):
        """The agreeing levels typed ([] when empty); ValueError when not whole numbers."""
        import re as _re
        return [int(v) for v in _re.split(r'[,\s;]+', self.agree_levels.text().strip()) if v]

    def out_folder(self) -> str:
        """Where the run writes in each job: CLOUDMASKED, FILTERED or UNFILTERED (no filter ticked)."""
        import automatch_cloudfilter as CF
        return CF.out_name_for([k for k, cb in (('cloud', self.cloud), ('interior', self.interior))
                                if cb.isChecked()] or ())

    def args(self):
        import automatch_cross as X
        a = ['filter', self.folder.text().strip(), '--edge-px', f'{self.edge.value():g}',
             '--top', str(self.top.value()), '--min-agree', str(self.agree.value()),
             '--final-points', str(self.final_points.value())]
        if self.cell_px.text().strip().lower() not in ('auto', ''):      # auto: each job's own
            lv = X.cell_levels(self.cell_px.text())
            a += ['--cell-px'] + [str(v) for v in (lv or [0])]
        if self.blind.isChecked():
            a += ['--rank-by', 'agreement']
        try:
            lv_a = self.levels()
        except ValueError:
            lv_a = []
        if lv_a:
            a += ['--agree-levels'] + [str(v) for v in lv_a]
            if self.agree_top.value():
                a += ['--agree-top', str(self.agree_top.value())]
        if not self.report.isChecked():
            a.append('--no-report')
        if self.redo.isChecked():
            a.append('--recompute')
        if self.jobs.text().strip():
            a += ['--jobs', self.jobs.text().strip()]
        if not self.cloud.isChecked():
            a.append('--no-cloud')
        elif self.classes.currentIndex() > 0:
            a += ['--classes'] + {1: ['1'], 2: ['1', '2'], 3: ['1', '2', '3']}[self.classes.currentIndex()]
        if not self.interior.isChecked():
            a.append('--no-interior')
        if self.share_local.text().strip() and self.share_server.text().strip():
            a += ['--share-local', self.share_local.text().strip(), '--share-server', self.share_server.text().strip()]
        if self.truth_folder.text():
            a += ['--truth-folder', self.truth_folder.text()]
        return a


class NeighbourDialog(QtWidgets.QDialog):
    """The neighbour filter (automatch_job neighbours) on finished jobs' point
    sets: a point whose offset disagrees with its neighbours' (a robust plane
    through them) is left out, the final points picked again, each set scored
    before and after; nothing matched again (the sets Filter points or the job
    wrote are read)."""

    FROM = (('auto', 'auto: UNFILTERED when there, else the job folder'), ('UNFILTERED', 'UNFILTERED'),
            ('FILTERED', 'FILTERED'), ('CLOUDMASKED', 'CLOUDMASKED'), ('.', 'the job folder itself'))

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Neighbour filter of finished jobs')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        val = lambda k, d='': settings.value(k, d) or d
        self.folder = PathRow('dir')
        self.folder.setText(val('nb_folder', val('filter_folder')))
        self.folder.setToolTip('A job folder or a folder of jobs (workstation or, through the share mapping, server)')
        f.addRow('Job folder(s)', self.folder)
        self.jobs = QtWidgets.QLineEdit(val('nb_jobs', val('filter_jobs')))
        self.jobs.setPlaceholderText('all, or e.g. 1064-1069, or a file of them (File…, e.g. log/OUR_JOBS.txt)')
        self.jobs.setToolTip('On the server\'s output folder give the jobs (or a file of them): only those are '
                             'opened and written into, other teams\' jobs there are left alone')
        f.addRow('Jobs', jobs_row(self.jobs, self))
        self.src = QtWidgets.QComboBox()
        for key, label in self.FROM:
            self.src.addItem(label, key)
        i = self.src.findData(val('nb_from', 'auto'))
        self.src.setCurrentIndex(max(0, i))
        self.src.setToolTip('The job\'s folder whose point sets (RIVAL_CONSISTENT_*.csv) are filtered; the '
                            'results go beside them (..._nb.csv, NEIGHBOUR_LEVELS.csv)')
        f.addRow('Point sets from', self.src)
        self.neighbours = QtWidgets.QSpinBox()
        self.neighbours.setRange(6, 200)
        self.neighbours.setValue(int(val('nb_neighbours', 24)))
        self.neighbours.setToolTip('How many nearest points each point is compared with (a plane through them)')
        self.radius = QtWidgets.QDoubleSpinBox()
        self.radius.setRange(0.5, 100.0)
        self.radius.setDecimals(1)
        self.radius.setSuffix(' km')
        self.radius.setValue(float(val('nb_radius_km', 10.0)))
        self.radius.setToolTip('Only neighbours this close count; a point with fewer than 6 in reach is kept')
        self.k = QtWidgets.QDoubleSpinBox()
        self.k.setRange(1.5, 10.0)
        self.k.setDecimals(1)
        self.k.setSingleStep(0.5)
        self.k.setValue(float(val('nb_k', 3.5)))
        self.k.setToolTip('Left out beyond this many times the neighbours\' scatter')
        self.floor = QtWidgets.QDoubleSpinBox()
        self.floor.setRange(0.0, 20.0)
        self.floor.setDecimals(1)
        self.floor.setSuffix(' px')
        self.floor.setValue(float(val('nb_floor_px', 1.5)))
        self.floor.setToolTip('Never left out for less than this (the cross-check\'s own tolerance: 1.5 px)')
        row = QtWidgets.QHBoxLayout()
        for label, wid in (('neighbours', self.neighbours), ('within', self.radius), ('left out beyond', self.k),
                           ('x their scatter, at least', self.floor)):
            row.addWidget(QtWidgets.QLabel(label))
            row.addWidget(wid)
        row.addStretch(1)
        f.addRow('Each point against', row)
        self.final_points = QtWidgets.QSpinBox()
        self.final_points.setRange(-1, 1000)
        self.final_points.setSpecialValueText("the job's")
        self.final_points.setValue(int(val('nb_final_points', -1)))
        self.final_points.setToolTip('Final points picked again from each filtered consistent set (one per '
                                     'sub-tile); the job\'s number, or 0: none')
        self.final_points.setMaximumWidth(110)
        f.addRow('Final points again', self.final_points)
        self.all_sets = QtWidgets.QCheckBox('also RIVAL_CROSS and RIVAL_DENSE (default: the consistent sets)')
        self.all_sets.setChecked(str(val('nb_all_sets', 'false')).lower() == 'true')
        f.addRow(self.all_sets)
        self.truth_folder = PathRow('dir')
        self.truth_folder.setText(val('nb_truth_folder', val('filter_truth_folder')))
        self.truth_folder.setToolTip('A folder of truth files here: a job whose own truth file is gone (deleted) or '
                                     'that names none takes its own from it, by its input\'s file name or request '
                                     'ID, its band first')
        f.addRow('Truth folder (optional)', self.truth_folder)
        self.share_local = QtWidgets.QLineEdit(val('pack/share_local', 'V:\\'))
        self.share_server = QtWidgets.QLineEdit(val('pack/share_server', '/maintenance/'))
        srow = QtWidgets.QHBoxLayout()
        srow.addWidget(self.share_local)
        srow.addWidget(QtWidgets.QLabel('here  =  on the server'))
        srow.addWidget(self.share_server)
        f.addRow('Share mapping', srow)
        self.redo = QtWidgets.QCheckBox('do jobs again that were done before with these settings')
        self.redo.setToolTip('Unticked: a job done before with the same settings is read back, so a run that was cut '
                             'off goes on where it stopped')
        f.addRow(self.redo)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton('Filter', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
                     if QT_API != 'PyQt5' else QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel if QT_API != 'PyQt5'
                     else QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def from_folder(self) -> str:
        """--from: auto, UNFILTERED, FILTERED, CLOUDMASKED or . (the job folder)."""
        return str(self.src.currentData() or 'auto')

    def _ok(self):
        if not os.path.isdir(self.folder.text().strip()):
            QtWidgets.QMessageBox.warning(self, 'Neighbour filter', 'Choose an existing job folder or folder of jobs.')
            return
        try:
            import automatch_cross as X
            X.parse_jobs(self.jobs.text())
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Neighbour filter', str(e))
            return
        if self.truth_folder.text() and not os.path.isdir(self.truth_folder.text()):
            QtWidgets.QMessageBox.warning(self, 'Neighbour filter', 'The truth folder does not exist (or leave it '
                                                                    'empty).')
            return
        for k, v in (('nb_folder', self.folder.text().strip()), ('nb_jobs', self.jobs.text().strip()),
                     ('nb_from', self.from_folder()), ('nb_neighbours', self.neighbours.value()),
                     ('nb_radius_km', self.radius.value()), ('nb_k', self.k.value()),
                     ('nb_floor_px', self.floor.value()), ('nb_final_points', self.final_points.value()),
                     ('nb_all_sets', 'true' if self.all_sets.isChecked() else 'false'),
                     ('nb_truth_folder', self.truth_folder.text()),
                     ('pack/share_local', self.share_local.text().strip()),
                     ('pack/share_server', self.share_server.text().strip())):
            self.settings.setValue(k, v)
        self.accept()

    def args(self):
        a = ['neighbours', self.folder.text().strip(), '--from', self.from_folder(),
             '--neighbours', str(self.neighbours.value()), '--radius-km', f'{self.radius.value():g}',
             '--k', f'{self.k.value():g}', '--floor-px', f'{self.floor.value():g}']
        if self.final_points.value() >= 0:
            a += ['--final-points', str(self.final_points.value())]
        if self.all_sets.isChecked():
            a.append('--all-sets')
        if self.jobs.text().strip():
            a += ['--jobs', self.jobs.text().strip()]
        if self.truth_folder.text():
            a += ['--truth-folder', self.truth_folder.text()]
        if self.redo.isChecked():
            a.append('--recompute')
        if self.share_local.text().strip() and self.share_server.text().strip():
            a += ['--share-local', self.share_local.text().strip(), '--share-server', self.share_server.text().strip()]
        return a


class TargetDialog(QtWidgets.QDialog):
    """Targeting accuracy (automatch_target): a product folder, its
    BAND_META.txt or a request ID, the range files folder, the output."""

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Targeting accuracy')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        self.what = QtWidgets.QLineEdit(settings.value('target_what', '') or '')
        self.what.setPlaceholderText('request ID (e.g. 268568631), or a product folder / BAND_META.txt')
        f.addRow('Product / request ID', self.what)
        self.root = PathRow('dir')
        self.root.setText(settings.value('target_root', 'X:/DPS/G1A') or '')
        f.addRow('Products root (for a request ID)', self.root)
        self.rv = PathRow('dir')
        self.rv.setText(settings.value('target_rv', 'T:/PRODG1A/RV') or '')
        f.addRow('Range files (intended tracks)', self.rv)
        self.out = PathRow('dir')
        self.out.setText(settings.value('target_out', '') or '')
        self.out.setToolTip('TARGET_<...>.csv / .png / shapefiles and TARGET_ALL.csv go here (empty: beside the '
                            'product\'s BAND_META.txt)')
        f.addRow('Output folder', self.out)
        self.all_scenes = QtWidgets.QCheckBox('a request ID: also its further scenes (ID21, ID31, ...)')
        f.addRow(self.all_scenes)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton('Run', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
                     if QT_API != 'PyQt5' else QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel if QT_API != 'PyQt5'
                     else QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _ok(self):
        if not self.what.text().strip():
            QtWidgets.QMessageBox.warning(self, 'Targeting', 'Give a request ID, a product folder or a BAND_META.txt.')
            return
        for k, w in (('target_what', self.what), ('target_root', self.root), ('target_rv', self.rv),
                     ('target_out', self.out)):
            self.settings.setValue(k, w.text().strip())
        self.accept()

    def args(self):
        a = ['target', self.what.text().strip(), '--root', self.root.text().strip() or 'X:/DPS/G1A',
             '--rv', self.rv.text().strip() or 'T:/PRODG1A/RV']
        if self.out.text().strip():
            a += ['--out', self.out.text().strip()]
        if self.all_scenes.isChecked():
            a.append('--all-scenes')
        return a


class BenchDialog(QtWidgets.QDialog):
    """Benchmark finished jobs (automatch_bench): which detector does best on
    which kind of image (sensor, clouds, error level)."""

    def __init__(self, settings, defaults, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Benchmark & cross-check over finished jobs')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        head = QtWidgets.QLabel('Reads every finished job (nothing is matched again; of several jobs on one scene the '
                                'newest): cross-checks its top detectors (where most agree, per cell), then records '
                                'its sensor and band, its error from its own ground truth, a cloud estimate of the '
                                'band it ran (SCENE_CLOUD.png) and every detector\'s result. Writes BENCH_JOBS / '
                                'BENCH_DETECTORS / BENCH_SUMMARY / CROSS_ALL.csv in the folder. Results already made '
                                'with the same settings are read back.')
        head.setWordWrap(True)
        f.addRow(head)
        self.folder = PathRow('dir')
        self.folder.setText(settings.value('bench_folder', '') or settings.value('cross_folder', '')
                            or defaults.get('output_dir', ''))
        self.folder.setToolTip('One job folder, or a folder of jobs. Several separated by ; (e.g. the workstation\'s '
                               'D:\\g1a\\automatch; the server\'s V:\\ICIGDev\\GPUPOC\\output): one benchmark over '
                               'all of them, its tables in the first')
        f.addRow('Job output folder(s)', self.folder)
        self.out = PathRow('dir')
        self.out.setText(settings.value('bench_out', '') or '')
        self.out.setToolTip('Where BENCH_*.csv, CROSS_ALL.csv and the cloud-free tables go; the job folders are '
                            'only read (each job\'s own cross-check files are written into its folder)')
        f.addRow('Results folder', self.out)
        self.jobs = QtWidgets.QLineEdit(settings.value('bench_jobs', '') or '')
        self.jobs.setPlaceholderText('all finished automatch jobs (or e.g. 335-366, 370, or a file of them: File…)')
        f.addRow('Jobs', jobs_row(self.jobs, self))
        self.success = QtWidgets.QDoubleSpinBox()
        self.success.setRange(0.5, 50)
        self.success.setSuffix(' px')
        self.success.setValue(3.0)
        self.success.setToolTip('A detector succeeds on a job when it reaches half of the truth points within this')
        f.addRow('Success within', self.success)
        self.cross_on = QtWidgets.QCheckBox('cross-check the top detectors of each job')
        self.cross_on.setChecked(True)
        f.addRow(self.cross_on)
        self.top = QtWidgets.QSpinBox()
        self.top.setRange(2, 30)
        self.top.setValue(max(2, int(defaults.get('cross_top_n') or 10)))
        self.agree = QtWidgets.QSpinBox()
        self.agree.setRange(0, 30)
        self.agree.setSpecialValueText('auto (3)')
        self.agree.setValue(int(defaults.get('cross_min_agree') or 3))
        self.keep = QtWidgets.QSpinBox()
        self.keep.setRange(1, 30)
        self.keep.setValue(int(defaults.get('cross_keep_per_cell') or 3))
        self.cell = QtWidgets.QDoubleSpinBox()
        self.cell.setRange(1, 500)
        self.cell.setSuffix(' km')
        self.cell.setValue(float(defaults.get('cross_cell_km') or 25.0))
        self.tol = QtWidgets.QDoubleSpinBox()
        self.tol.setRange(0, 100000)
        self.tol.setSuffix(' m')
        self.tol.setSpecialValueText('auto (1.5 x RANSAC threshold)')
        self.max_points = QtWidgets.QSpinBox()
        self.max_points.setRange(0, 100000)
        self.max_points.setSingleStep(50)
        self.max_points.setSpecialValueText('off')
        self.max_points.setValue(int(settings.value('bench_max_points', 500) or 0))
        self.max_points.setToolTip('RIVAL_FINAL_<band>.csv and RIVAL_BEST_FINAL_*.csv of every job: at most this many '
                                   'points, the best of each cell of a fine grid over the whole coverage (the files '
                                   'to load in RIVAL)')
        hl = QtWidgets.QHBoxLayout()
        for lab, wdg in (('top', self.top), ('agreeing', self.agree), ('keep', self.keep), ('cell', self.cell),
                         ('tolerance', self.tol), ('points for RIVAL', self.max_points)):
            hl.addWidget(QtWidgets.QLabel(lab))
            hl.addWidget(wdg)
        f.addRow('Cross-check', hl)
        self.cross_on.toggled.connect(lambda on: [w.setEnabled(on) for w in (self.top, self.agree, self.keep,
                                                                            self.cell, self.tol, self.max_points)])
        self.share_local = QtWidgets.QLineEdit(settings.value('pack/share_local', 'V:\\'))
        self.share_server = QtWidgets.QLineEdit(settings.value('pack/share_server', '/maintenance/'))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.share_local)
        row.addWidget(QtWidgets.QLabel('here  =  on the server'))
        row.addWidget(self.share_server)
        f.addRow('Share mapping', row)
        self.recompute = QtWidgets.QCheckBox('measure the scenes again (else SCENE_INFO.json is read back)')
        f.addRow(self.recompute)
        self.cloud = QtWidgets.QComboBox()
        self.cloud.addItems(['quick estimate (brightness)', 'OmniCloudMask (the model, on each input)'])
        self.cloud.setToolTip('Jobs that ran with cloud masking always report the model\'s cloud %. For the '
                              'others: a quick brightness estimate, or the model run now on their input.')
        self.device = DeviceCombo()
        self.device.setValue(defaults.get('device') or 'auto')
        self.device.setEnabled(False)
        self.cloud.currentIndexChanged.connect(lambda i: self.device.setEnabled(i == 1))
        hc = QtWidgets.QHBoxLayout()
        hc.addWidget(self.cloud, 1)
        hc.addWidget(QtWidgets.QLabel('on'))
        hc.addWidget(self.device)
        f.addRow('Cloud estimate', hc)
        self.weights = defaults.get('weights_cache_dir') or ''
        self.accuracy = QtWidgets.QCheckBox('match accuracy: score every job\'s saved matches against its truth, by '
                                            'window size and keypoints (slower; nothing matched again)')
        self.subcell = QtWidgets.QLineEdit()
        self.subcell.setPlaceholderText('off (or e.g. 256, 512)')
        self.subcell.setToolTip('Also judge the saved large windows in sub-cells of these sizes, keeping the least '
                                'distorted matches per cell (written into <job>/SUBCELLS_<px>/); sizes made before '
                                'stay in the results')
        self.subcell_keep = QtWidgets.QSpinBox()
        self.subcell_keep.setRange(1, 1000)
        self.subcell_keep.setValue(int(defaults.get('subcell_keep') or 10))
        ha = QtWidgets.QHBoxLayout()
        ha.addWidget(self.accuracy, 1)
        ha.addWidget(QtWidgets.QLabel('sub-cells'))
        ha.addWidget(self.subcell)
        ha.addWidget(QtWidgets.QLabel('keep'))
        ha.addWidget(self.subcell_keep)
        f.addRow(ha)
        self.accuracy.toggled.connect(lambda on: [w.setEnabled(on) for w in (self.subcell, self.subcell_keep)])
        self.cloud_free = QtWidgets.QCheckBox('cloud-free: also score every job without its matches on cloud')
        self.cloud_free.setToolTip('The cloud mask of each job\'s input by its sensor (MV: OmniCloudMask on bands '
                                   '5, 4, 6; HV VNIR, HS SWIR, ML infrared tests), results in <job>/CLOUDMASKED/; '
                                   'adds cloudfree_* columns and BENCH_*_CLOUDFREE.csv')
        self.cloud_free.setChecked(str(settings.value('bench_cloud_free', 'false')).lower() == 'true')
        f.addRow(self.cloud_free)
        self.subcell.setEnabled(False)
        self.subcell_keep.setEnabled(False)
        self.all_jobs = QtWidgets.QCheckBox('count every job (else only the newest job of each scene)')
        self.all_jobs.setToolTip('Newest: the newest automatch version in its log, then the latest finish, '
                                 'then the highest job number. The others are listed as superseded.')
        f.addRow(self.all_jobs)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton('Run benchmark', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
                     if QT_API != 'PyQt5' else QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel if QT_API != 'PyQt5'
                     else QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def folders(self):
        """The job folders named (several separated by ';'): the results go to the first."""
        return [p.strip() for p in self.folder.text().split(';') if p.strip()]

    def _ok(self):
        missing = [p for p in self.folders() if not os.path.isdir(p)]
        if not self.folders() or missing:
            QtWidgets.QMessageBox.warning(self, 'Benchmark', 'Choose existing folder(s)'
                                          + (': not found: ' + '; '.join(missing) if missing else '.'))
            return
        if not self.out.text().strip():
            QtWidgets.QMessageBox.warning(self, 'Benchmark', 'Choose the results folder (where the tables go).')
            return
        try:
            import automatch_cross as X
            X.parse_jobs(self.jobs.text())
            parse_int_list(self.subcell.text(), 'sub-cells')
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Benchmark', str(e))
            return
        self.settings.setValue('bench_folder', self.folder.text())
        self.settings.setValue('bench_jobs', self.jobs.text())
        self.settings.setValue('bench_max_points', self.max_points.value())
        self.settings.setValue('bench_out', self.out.text().strip())
        self.settings.setValue('bench_cloud_free', 'true' if self.cloud_free.isChecked() else 'false')
        self.settings.setValue('pack/share_local', self.share_local.text().strip())
        self.settings.setValue('pack/share_server', self.share_server.text().strip())
        self.accept()

    def args(self):
        a = ['bench'] + self.folders() + ['--out', self.out.text().strip(), '--success-px', f'{self.success.value():g}']
        if self.jobs.text().strip():
            a += ['--jobs', self.jobs.text().strip()]
        if self.share_local.text().strip() and self.share_server.text().strip():
            a += ['--share-local', self.share_local.text().strip(), '--share-server', self.share_server.text().strip()]
        if self.recompute.isChecked():
            a += ['--recompute']
        if self.all_jobs.isChecked():
            a += ['--all-jobs']
        if self.cloud_free.isChecked():
            a += ['--cloud-free']
        if self.accuracy.isChecked():
            a += ['--accuracy']
            sizes = [s for s in parse_int_list(self.subcell.text(), 'sub-cells') if s > 0]
            if sizes:
                a += ['--subcell-px'] + [str(s) for s in sizes] + ['--subcell-keep', str(self.subcell_keep.value())]
        if self.cloud.currentIndex() == 1:
            a += ['--cloud', 'omnicloudmask']
            if self.device.value() != 'auto':
                a += ['--device', self.device.value()]
            if self.weights:
                a += ['--cloud-model-dir', os.path.join(self.weights, 'omnicloudmask')]
        if self.cross_on.isChecked():
            a += ['--top', str(self.top.value()), '--min-agree', str(self.agree.value()), '--keep',
                  str(self.keep.value()), '--cell-km', f'{self.cell.value():g}', '--max-points',
                  str(self.max_points.value())]
            if self.tol.value() > 0:
                a += ['--tolerance-m', f'{self.tol.value():g}']
        else:
            a += ['--no-cross']
        return a


class BenchResultDialog(QtWidgets.QDialog):
    """BENCH_JOBS.csv and BENCH_SUMMARY.csv: the jobs, and the detectors per group."""

    JOB_COLS = [('job', 'job'), ('sensor', 'sensor'), ('band', 'band'), ('pixel_m', 'pixel m'),
                ('error_km', 'error km'), ('error_spread_km', 'error spread km'), ('cloud_pct', 'cloud %'),
                ('texture', 'texture'), ('truth_points', 'truth pts'), ('best_detector', 'best detector'),
                ('best_rmse_m', 'best RMSE m'), ('best_rmse_px', 'best RMSE px'), ('cross_reliable', 'cross reliable'),
                ('cross_kept_share', 'cells agreeing'), ('cross_rmse_m', 'cross RMSE m'),
                ('cross_points_rmse_m', 'cross RMSE m (truth pts)'), ('cloud_source', 'cloud from'),
                ('shadow_pct', 'shadow %'),
                ('automatch', 'version'), ('used', 'used'), ('superseded_by', 'superseded by')]
    ACC_COLS = [('level', 'level'), ('sensor', 'sensor'), ('window_size', 'window px'),
                ('num_features', 'keypoints'), ('subcell_px', 'sub-cells px'), ('configuration', 'detector + matcher'),
                ('jobs', 'jobs'), ('precision_inliers', 'good share (inliers)'),
                ('good_inliers_per_window', 'good per window'), ('windows_90pct_good', 'windows >= 90 % good'),
                ('windows_mostly_wrong', 'windows mostly wrong'), ('truth_rmse_m', 'truth RMSE m')]
    SUM_COLS = [('detector', 'detector'), ('jobs', 'jobs'), ('success_rate', 'success rate'),
                ('median_rmse_px', 'median px'), ('median_rmse_m', 'median m'), ('times_first', 'first'),
                ('median_parallel_share', 'parallel lines')]

    def __init__(self, folder, parent=None):
        super().__init__(parent)
        import csv as _csv
        self.setWindowTitle('Detector benchmark')
        self.resize(1250, 640)
        self.folder = folder
        lay = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget()
        self.jobs_table = csv_table(os.path.join(folder, 'BENCH_JOBS.csv'), self.JOB_COLS)
        self.jobs_table.cellDoubleClicked.connect(lambda r, c: QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(os.path.join(folder, self.jobs_table.item(r, 0).text()))))
        tabs.addTab(self.jobs_table, 'Jobs')
        w = QtWidgets.QWidget()
        wl = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel('Group'))
        self.group = QtWidgets.QComboBox()
        sp = os.path.join(folder, 'BENCH_SUMMARY.csv')
        groups = []
        if os.path.exists(sp):
            for r in _csv.DictReader(open(sp, encoding='utf-8')):
                g = f"{r['group_by']}: {r['group']}"
                if g not in groups:
                    groups.append(g)
        self.group.addItems(groups or ['all: all'])
        top.addWidget(self.group, 1)
        wl.addLayout(top)
        self.sum_holder = QtWidgets.QVBoxLayout()
        wl.addLayout(self.sum_holder, 1)
        self.sum_table = None
        self.group.currentTextChanged.connect(self._show_group)
        self._show_group(self.group.currentText())
        tabs.addTab(w, 'Detectors')
        self.cross_table = csv_table(os.path.join(folder, 'CROSS_ALL.csv'), CrossResultDialog.COLS)
        tabs.addTab(self.cross_table, 'Cross-check')
        if os.path.exists(os.path.join(folder, 'ACCURACY_SUMMARY.csv')):
            self.acc_table = csv_table(os.path.join(folder, 'ACCURACY_SUMMARY.csv'), self.ACC_COLS)
            tabs.addTab(self.acc_table, 'Match accuracy')
        lay.addWidget(tabs, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Open folder')
        b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder)))
        row.addWidget(b)
        row.addStretch(1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)

    def _show_group(self, text):
        gb, _, gv = text.partition(': ')
        if self.sum_table is not None:
            self.sum_table.setParent(None)
        self.sum_table = csv_table(os.path.join(self.folder, 'BENCH_SUMMARY.csv'), self.SUM_COLS,
                                   lambda r: r['group_by'] == gb and r['group'] == gv)
        self.sum_holder.addWidget(self.sum_table)


class CloudTestDialog(QtWidgets.QDialog):
    """The cloud mask of one image at several confidence thresholds, without
    a matching run (automatch_cloud.standalone)."""

    def __init__(self, settings, job, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Cloud mask test')
        self.settings = settings
        f = QtWidgets.QFormLayout(self)
        head = QtWidgets.QLabel('Runs OmniCloudMask once on one image and makes a mask and a quicklook for each '
                                'confidence threshold (thick cloud purple, thin yellow, shadow blue), with their cloud '
                                '% side by side; ML (thermal) and HS (SWIR) images get one mask by the infrared / '
                                'SWIR tests instead. Nothing is matched.')
        head.setWordWrap(True)
        f.addRow(head)
        self.image = PathRow('file', 'Rasters (*.tif *.tiff *.vrt *.img);;All (*)')
        self.image.setText(job.get('input_path') or settings.value('cloud_test/image', ''))
        f.addRow('Image', self.image)
        self.job_out = job.get('output_dir') or ''
        self.out = PathRow('dir')
        self.out.edit.setPlaceholderText('<job output folder>/cloud_test_<image>' if self.job_out
                                         else '<image folder>/cloud_test_<image>')
        self.out.edit.setToolTip('Each band choice gets its own folder inside (bands_3-2-6, ...), so tests do not '
                                 'overwrite each other; CLOUD_TEST_ALL.csv lists them all')
        self.out.setText(settings.value('cloud_test/out', '') or '')
        f.addRow('Output folder', self.out)
        self.conf = QtWidgets.QLineEdit(settings.value('cloud_test/conf', '') or
                                        f"0.5, {float(job.get('cloud_min_confidence') or 0.7):g}, 0.85")
        self.conf.setToolTip('A pixel is cloud when P(thick) + P(thin) is at least this; one mask per value')
        f.addRow('Confidence thresholds', self.conf)
        self.sensor = QtWidgets.QComboBox()
        self.sensor.addItems(['from the file name / pixel size', 'MV', 'HV', 'HS', 'ML', 'other'])
        f.addRow('Sensor', self.sensor)
        self.sensor_methods = {k: v for k, v in job.items() if k.startswith('cloud_method_')}
        self.method = CloudMethodCombo()
        self.method.setValue(job.get('cloud_method') or 'auto')
        f.addRow('Method', self.method)
        g = (lambda k, d: float(job[k]) if job.get(k) not in (None, '') else d)
        self.scale = QtWidgets.QDoubleSpinBox()
        self.scale.setDecimals(6)
        self.scale.setRange(1e-6, 1e6)
        self.scale.setValue(g('radiance_scale', 0.001))
        self.scale.setToolTip('radiance = pixel value x this (G1A metadata: scaled radiance, scaling factor 0.001)')
        self.unit = QtWidgets.QComboBox()
        self.unit.setEditable(True)
        self.unit.addItems(['W/cm2/sr/um', 'mW/cm2/sr/um', 'W/m2/sr/um', 'mW/m2/sr/cm-1', 'K', 'auto'])
        self.unit.setCurrentText(str(job.get('radiance_unit') or 'W/cm2/sr/um'))
        self.unit.setToolTip('unit of the scaled radiance (G1A: W/cm²/sr/µm); K: the values are brightness '
                             'temperature (x the scale, e.g. 0.01). ML: a reading is taken only when it gives Earth '
                             'temperatures with the window bands agreeing; G1A ML products storing brightness '
                             'temperature in hundredths of a kelvin are recognised (a note in the log); when nothing '
                             'fits, the cloud step says so and stops.')
        hu = QtWidgets.QHBoxLayout()
        hu.addWidget(self.scale)
        hu.addWidget(QtWidgets.QLabel('unit'))
        hu.addWidget(self.unit, 1)
        f.addRow('Radiance scale', hu)
        self.ir_dt = QtWidgets.QDoubleSpinBox()
        self.ir_dt.setRange(1, 40)
        self.ir_dt.setSuffix(' K')
        self.ir_dt.setValue(g('cloud_ir_dt_k', 8.0))
        self.ir_dt.setToolTip('cloud: this much colder than clear sky at 10.8 µm (thick: twice that)')
        self.ir_split = QtWidgets.QDoubleSpinBox()
        self.ir_split.setRange(0.1, 5)
        self.ir_split.setSingleStep(0.25)
        self.ir_split.setPrefix('x ')
        self.ir_split.setValue(g('cloud_ir_split_scale', 1.0))
        self.ir_split.setToolTip('thin cirrus: BT10.8 - BT12 above the split-window threshold for its temperature '
                                 'x this (higher: less cirrus, fewer false alarms over dry ground)')
        self.ir_cold = QtWidgets.QDoubleSpinBox()
        self.ir_cold.setRange(150, 300)
        self.ir_cold.setSuffix(' K')
        self.ir_cold.setValue(g('cloud_ir_cold_k', 240.0))
        self.ir_cold.setToolTip('colder than this at 10.8 µm is thick cloud whatever the clear sky')
        hi = QtWidgets.QHBoxLayout()
        for lab, w in (('colder than clear by', self.ir_dt), ('split window', self.ir_split),
                       ('thick below', self.ir_cold)):
            hi.addWidget(QtWidgets.QLabel(lab))
            hi.addWidget(w)
        f.addRow('Infrared tests (ML)', hi)
        self.ir_clear = QtWidgets.QLineEdit('; '.join(job.get('cloud_ir_clear') or []))
        self.ir_clear.setPlaceholderText('optional: earlier ML scenes of the same ground, separated by ; '
                                         '(clear sky = each pixel\'s warmest)')
        f.addRow('Clear-sky scenes (ML / MV / HV)', self.ir_clear)
        self.swir_k = QtWidgets.QDoubleSpinBox()
        self.swir_k.setRange(0.5, 20)
        self.swir_k.setSuffix(' sd')
        self.swir_k.setValue(g('cloud_swir_k', 4.0))
        self.swir_k.setToolTip('cirrus: L1380 / L1250 this many robust standard deviations above clear')
        self.swir_bright = QtWidgets.QDoubleSpinBox()
        self.swir_bright.setRange(0.5, 20)
        self.swir_bright.setSuffix(' spreads')
        self.swir_bright.setValue(g('cloud_swir_bright_sd', 3.0))
        self.swir_bright.setToolTip('thick cloud: brighter than the clear ground at 1250 nm by this many spreads (the '
                                    'median\'s distance down to the 16th percentile), and above it at 1650 nm '
                                    '(snow is dark there)')
        hs = QtWidgets.QHBoxLayout()
        for lab, w in (('cirrus above clear by', self.swir_k), ('thick brighter than', self.swir_bright)):
            hs.addWidget(QtWidgets.QLabel(lab))
            hs.addWidget(w)
        f.addRow('SWIR tests (HS)', hs)
        self.vis_bright = QtWidgets.QDoubleSpinBox()
        self.vis_bright.setRange(0.5, 20)
        self.vis_bright.setSuffix(' spreads')
        self.vis_bright.setValue(g('cloud_vis_bright_sd', 3.0))
        self.vis_bright.setToolTip('thick cloud: brighter than the ground (vegetation, soil, water) by this many '
                                   'spreads; thin at half')
        self.vis_white = QtWidgets.QDoubleSpinBox()
        self.vis_white.setRange(0.02, 1)
        self.vis_white.setSingleStep(0.05)
        self.vis_white.setValue(g('cloud_vis_white', 0.25))
        self.vis_white.setToolTip('cloud is white: mean |R - mean| / mean over blue, green, red, NIR below this '
                                  '(vegetation, water, coloured soil are not)')
        self.vis_factor = QtWidgets.QDoubleSpinBox()
        self.vis_factor.setRange(1.01, 5)
        self.vis_factor.setSingleStep(0.1)
        self.vis_factor.setPrefix('x ')
        self.vis_factor.setValue(g('cloud_vis_clear_factor', 1.3))
        self.vis_factor.setToolTip('with clear-sky scenes: cloud is brighter than the clear sky by this factor '
                                   '(snow and bright desert then stay clear)')
        hv = QtWidgets.QHBoxLayout()
        for lab, w in (('brighter than ground by', self.vis_bright), ('white below', self.vis_white),
                       ('or than clear sky', self.vis_factor)):
            hv.addWidget(QtWidgets.QLabel(lab))
            hv.addWidget(w)
        f.addRow('VNIR tests (MV / HV)', hv)
        self.choice = QtWidgets.QComboBox()
        self.choice.addItems(['red / green / NIR by the band specs', 'the 3 crispest bands'])
        self.choice.setCurrentIndex(1 if job.get('cloud_band_choice') == 'quality' else 0)
        f.addRow('Bands', self.choice)
        self.bands = QtWidgets.QLineEdit(' '.join(str(b) for b in (job.get('cloud_bands') or [])))
        self.bands.setPlaceholderText('or three bands: red green nir, e.g. 3 2 6')
        f.addRow('', self.bands)
        self.mask_from = PathRow('file', 'Rasters (*.tif *.tiff *.vrt *.img);;All (*)')
        self.mask_from.edit.setPlaceholderText('HS / ML: the HV / MV image of the same pass (its mask added where '
                                               'it covers)')
        self.mask_from.setText(job.get('cloud_mask_from') or '')
        f.addRow('Mask from', self.mask_from)
        self.tiraux = PathRow('file', 'TIRAuxCloud checkpoints (*.pth);;All (*)')
        self.tiraux.edit.setPlaceholderText('ML, method TIRAuxCloud: a model_hash_<...>.pth from its model_files.tar.gz')
        import automatch_cloud as _C
        self.tiraux.setText(job.get('cloud_tiraux_checkpoint') or _C.default_model_file(job, 'tiraux'))
        self.tiraux_arch = QtWidgets.QComboBox()
        self.tiraux_arch.addItems(['SegFormer', 'Unet'])
        self.tiraux_arch.setCurrentText(str(job.get('cloud_tiraux_arch') or 'SegFormer'))
        self.tiraux_mode = QtWidgets.QComboBox()
        self.tiraux_mode.addItem('OLS input (its "VIIRS" models, 200 m)', 'ols')
        self.tiraux_mode.addItem('Landsat input (100 m; scaling unpublished)', 'landsat')
        self.tiraux_mode.setCurrentIndex(1 if str(job.get('cloud_tiraux_mode') or 'ols') == 'landsat' else 0)
        ht = QtWidgets.QHBoxLayout()
        ht.addWidget(self.tiraux, 1)
        ht.addWidget(self.tiraux_arch)
        ht.addWidget(self.tiraux_mode)
        f.addRow('TIRAuxCloud (ML, experimental)', ht)
        self.spectf = PathRow('file', 'SpecTf weights (*.pt);;All (*)')
        self.spectf.edit.setPlaceholderText('HS with method SpecTf: its current.pt (the HV image: Mask from)')
        import automatch_cloud as _C
        self.spectf.setText(job.get('cloud_spectf_weights') or _C.default_model_file(job, 'spectf'))
        f.addRow('SpecTf weights', self.spectf)
        self.sun_zen = QtWidgets.QDoubleSpinBox()
        self.sun_zen.setRange(0, 89)
        self.sun_zen.setSuffix(' deg')
        self.sun_zen.setSpecialValueText('from the metadata')
        self.sun_zen.setValue(float(job.get('cloud_sun_zenith_deg') or 0))
        self.acq_time = QtWidgets.QLineEdit(str(job.get('cloud_acq_time_utc') or ''))
        self.acq_time.setPlaceholderText('from the metadata, or e.g. 2026-03-01T05:30:00 (UTC)')
        hz = QtWidgets.QHBoxLayout()
        hz.addWidget(QtWidgets.QLabel('sun zenith'))
        hz.addWidget(self.sun_zen)
        hz.addWidget(QtWidgets.QLabel('or time'))
        hz.addWidget(self.acq_time, 1)
        f.addRow('Reflectance (csmask / SpecTf)', hz)

        wdir = job.get('cloud_model_dir') or (os.path.join(job['weights_cache_dir'], 'omnicloudmask')
                                              if job.get('weights_cache_dir') else '')
        self.model_dir = PathRow('dir')
        self.model_dir.setText(wdir)
        self.model_dir.edit.setPlaceholderText("OmniCloudMask's own folder")
        f.addRow('Model weights', self.model_dir)
        self.device = DeviceCombo()
        self.device.setValue(job.get('device') or 'auto')
        f.addRow('Device', self.device)
        self.refine = QtWidgets.QCheckBox('bright clouds only: keep the model\'s clouds that are brighter than '
                                          'most clear ground')
        self.refine.setChecked(bool(job.get('cloud_refine', True)))
        self.refine.setToolTip('The model takes water and vegetation for cloud on G1A MV. A cloud must be above '
                               'this percentile of the clear ground in both visible bands (and, if a size is set, '
                               'in a patch at least that big); shadows only near cloud. The model\'s own result is '
                               'shown beside.')
        self.bright = QtWidgets.QDoubleSpinBox()
        self.bright.setRange(50, 99.9)
        self.bright.setSuffix(' percentile')
        self.bright.setValue(float(job.get('cloud_bright_pct') or 90))
        self.blob = QtWidgets.QDoubleSpinBox()
        self.blob.setRange(0, 1000)
        self.blob.setDecimals(2)
        self.blob.setSuffix(' km²')
        self.blob.setValue(float(job.get('cloud_min_blob_km2') if job.get('cloud_min_blob_km2') is not None else 0))
        self.blob.setSpecialValueText('any size')
        self.blob.setToolTip('0 (any size): every cloud pixel counts -- clouds come in every shape and size. Above 0: '
                             'cloud patches smaller than this are dropped (specks of noise).')
        self.near = QtWidgets.QDoubleSpinBox()
        self.near.setRange(0, 200)
        self.near.setSuffix(' km')
        self.near.setValue(float(job.get('cloud_shadow_near_km') if job.get('cloud_shadow_near_km') is not None
                                 else 10))
        hr = QtWidgets.QHBoxLayout()
        for lab, w in (('brighter than', self.bright), ('blob ≥', self.blob), ('shadow within', self.near)):
            hr.addWidget(QtWidgets.QLabel(lab))
            hr.addWidget(w)
        f.addRow(self.refine)
        f.addRow('', hr)
        self.refine.toggled.connect(lambda on: [w.setEnabled(on) for w in (self.bright, self.blob, self.near)])
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton('Run cloud test', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
                     if QT_API != 'PyQt5' else QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel if QT_API != 'PyQt5'
                     else QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def thresholds(self):
        vals = [float(v) for v in re.split(r'[,;\s]+', self.conf.text().strip()) if v]
        if not vals or any(not 0 < v < 1 for v in vals):
            raise ValueError('confidence thresholds are numbers between 0 and 1, e.g. 0.5, 0.7, 0.85')
        return vals

    def out_dir(self):
        img = self.image.text()
        name = 'cloud_test_' + os.path.splitext(os.path.basename(img))[0]
        return self.out.text() or os.path.join(self.job_out or os.path.dirname(os.path.abspath(img)), name)

    def _ok(self):
        if not os.path.isfile(self.image.text()):
            QtWidgets.QMessageBox.warning(self, 'Cloud mask test', 'Choose an existing image.')
            return
        try:
            self.thresholds()
            if self.bands.text().strip() and len(self.bands.text().split()) != 3:
                raise ValueError('name three bands (red green nir), or leave the field empty')
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Cloud mask test', str(e))
            return
        self.settings.setValue('cloud_test/image', self.image.text())
        self.settings.setValue('cloud_test/out', self.out.text())
        self.settings.setValue('cloud_test/conf', self.conf.text())
        self.accept()

    def args(self):
        a = ['cloud', self.image.text(), '--out', self.out_dir(), '--conf'] + [f'{v:g}' for v in self.thresholds()]
        if self.sensor.currentIndex() > 0:
            a += ['--sensor', self.sensor.currentText()]
        if self.bands.text().strip():
            a += ['--bands'] + self.bands.text().split()
        elif self.choice.currentIndex() == 1:
            a += ['--choice', 'quality']
        if self.mask_from.text():
            a += ['--from', self.mask_from.text()]
        if self.tiraux.text():
            a += ['--tiraux-checkpoint', self.tiraux.text(), '--tiraux-arch', self.tiraux_arch.currentText(),
                  '--tiraux-mode', self.tiraux_mode.currentData()]
        if self.spectf.text():
            a += ['--spectf-weights', self.spectf.text()]
        if self.sun_zen.value() > 0:
            a += ['--sun-zenith', f'{self.sun_zen.value():g}']
        if self.acq_time.text().strip():
            a += ['--acq-time', self.acq_time.text().strip()]
        if self.model_dir.text():
            a += ['--model-dir', self.model_dir.text()]
        if self.device.value() != 'auto':
            a += ['--device', self.device.value()]
        if self.refine.isChecked():
            a += ['--bright-pct', f'{self.bright.value():g}', '--shadow-near-km', f'{self.near.value():g}']
        else:
            a += ['--model-only']
        a += ['--min-blob-km2', f'{self.blob.value():g}']
        if self.method.value() != 'auto':
            a += ['--method', self.method.value()]
        else:
            sm = ','.join(f"{k[-2:]}={v}" for k, v in self.sensor_methods.items() if v != 'auto')
            if sm:
                a += ['--sensor-methods', sm]
        a += ['--radiance-unit', self.unit.currentText().strip() or 'W/cm2/sr/um',
              '--vis-bright', f'{self.vis_bright.value():g}', '--vis-white', f'{self.vis_white.value():g}',
              '--vis-clear-factor', f'{self.vis_factor.value():g}']
        a += ['--radiance-scale', f'{self.scale.value():g}', '--ir-dt', f'{self.ir_dt.value():g}',
              '--ir-split', f'{self.ir_split.value():g}', '--ir-cold', f'{self.ir_cold.value():g}',
              '--swir-k', f'{self.swir_k.value():g}', '--swir-bright', f'{self.swir_bright.value():g}']
        clear = [p.strip() for p in self.ir_clear.text().split(';') if p.strip()]
        if clear:
            a += ['--clear'] + clear
        return a


class CloudSweepDialog(QtWidgets.QDialog):
    """The cloud mask benchmark (automatch_cloudsweep): every combination of
    thresholds, band sets and bright-blob settings on one or more images."""

    def __init__(self, settings, job, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Cloud sweep (benchmark)')
        self.settings = settings
        self.resize(760, 560)
        f = QtWidgets.QFormLayout(self)
        head = QtWidgets.QLabel('Every combination of the cloud settings, nothing matched. The model runs once per band '
                                'set (the spec bands, and every 3 of the N crispest); thresholds and bright-blob '
                                'settings are applied to its result. Ranges: lo-hi:step (0.6-0.99:0.1 = 0.6, 0.7, 0.8, '
                                '0.9, 0.99) or values. With reference cloud masks (a raster, or outlines drawn as '
                                '.geojson / .shp polygons, one per image), each combination gets IoU / F1.')
        head.setWordWrap(True)
        f.addRow(head)

        def paths_box(key, first=''):
            box = QtWidgets.QPlainTextEdit()
            box.setPlaceholderText('one path per line')
            box.setPlainText(settings.value(key, '') or first)
            box.setMaximumHeight(70)
            b = QtWidgets.QPushButton('Add…')
            b.clicked.connect(lambda: box.appendPlainText('\n'.join(QtWidgets.QFileDialog.getOpenFileNames(
                self, 'Add files', '', 'Rasters and outlines (*.tif *.tiff *.vrt *.img *.geojson *.json *.shp);;All (*)'
            )[0])))
            w = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(w)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(box, 1)
            hl.addWidget(b)
            return box, w
        self.images, wi = paths_box('cloud_sweep/images', job.get('input_path') or '')
        f.addRow('Images', wi)
        self.refs, wr = paths_box('cloud_sweep/refs')
        f.addRow('Reference masks (optional)', wr)
        self.tiraux = PathRow('file', 'TIRAuxCloud checkpoints (*.pth);;All (*)')
        self.tiraux.edit.setPlaceholderText('ML, method TIRAuxCloud: a model_hash_<...>.pth from its model_files.tar.gz')
        import automatch_cloud as _C
        self.tiraux.setText(job.get('cloud_tiraux_checkpoint') or _C.default_model_file(job, 'tiraux'))
        self.tiraux_arch = QtWidgets.QComboBox()
        self.tiraux_arch.addItems(['SegFormer', 'Unet'])
        self.tiraux_arch.setCurrentText(str(job.get('cloud_tiraux_arch') or 'SegFormer'))
        self.tiraux_mode = QtWidgets.QComboBox()
        self.tiraux_mode.addItem('OLS input (its "VIIRS" models, 200 m)', 'ols')
        self.tiraux_mode.addItem('Landsat input (100 m; scaling unpublished)', 'landsat')
        self.tiraux_mode.setCurrentIndex(1 if str(job.get('cloud_tiraux_mode') or 'ols') == 'landsat' else 0)
        ht = QtWidgets.QHBoxLayout()
        ht.addWidget(self.tiraux, 1)
        ht.addWidget(self.tiraux_arch)
        ht.addWidget(self.tiraux_mode)
        f.addRow('TIRAuxCloud (ML, experimental)', ht)
        self.csmask = QtWidgets.QCheckBox('compare: MV / HV also by ukis-csmask (needs pip install ukis-csmask)')
        f.addRow('', self.csmask)
        self.spectf = PathRow('file', 'SpecTf weights (*.pt);;All (*)')
        self.spectf.edit.setPlaceholderText('compare: HS also by SpecTf (its current.pt)')
        import automatch_cloud as _C
        self.spectf.setText(job.get('cloud_spectf_weights') or _C.default_model_file(job, 'spectf'))
        f.addRow('SpecTf weights', self.spectf)
        self.spectf_hv, wsh = paths_box('cloud_sweep/spectf_hv')
        self.spectf_hv.setPlaceholderText('SpecTf: the HV image of the same pass, one line per image in order '
                                          '(an empty line where none)')
        f.addRow('HV images (SpecTf)', wsh)

        self.job_out = job.get('output_dir') or ''
        self.out = PathRow('dir')
        self.out.edit.setPlaceholderText('<job output folder>/cloud_sweep' if self.job_out
                                         else '<first image folder>/cloud_sweep')
        self.out.setText(settings.value('cloud_sweep/out', '') or '')
        f.addRow('Output folder', self.out)
        self.conf = QtWidgets.QLineEdit(settings.value('cloud_sweep/conf', '') or '0.6-0.99:0.1')
        f.addRow('Confidence thresholds', self.conf)
        self.spec = QtWidgets.QCheckBox('the spec bands (red / green / NIR)')
        self.spec.setChecked(True)
        self.crisp = QtWidgets.QSpinBox()
        self.crisp.setRange(0, 12)
        self.crisp.setValue(6)
        self.crisp.setPrefix('+ every 3 of the ')
        self.crisp.setSuffix(' crispest')
        self.crisp.setSpecialValueText('no crisp combinations')
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.spec)
        hb.addWidget(self.crisp)
        f.addRow('Band sets', hb)
        self.manual_bands = QtWidgets.QLineEdit(settings.value('cloud_sweep/manual_bands', '') or '')
        self.manual_bands.setPlaceholderText("+ your own: three bands per set, ';' between sets, e.g. "
                                             "3 2 6; 650nm 560nm 860nm (nm: the nearest band)")
        self.manual_bands.setToolTip('Band sets for OmniCloudMask beside the spec and crispest ones (set crispest to '
                                     '0 for yours only). Wavelengths pick the nearest band of each image, so one '
                                     'set works across HV / HS images with different band counts.')
        f.addRow('', self.manual_bands)
        self.bright = QtWidgets.QLineEdit(settings.value('cloud_sweep/bright', '') or '60-90:5')
        f.addRow('Brighter than (percentile)', self.bright)
        self.blob = QtWidgets.QLineEdit(settings.value('cloud_sweep/blob', '') or '0, 0.25, 1')
        f.addRow('Blob at least (km²)', self.blob)
        self.shadow = QtWidgets.QLineEdit(settings.value('cloud_sweep/shadow', '') or '5, 10, 20')
        f.addRow('Shadow within (km)', self.shadow)
        self.sensor_methods = {k: v for k, v in job.items() if k.startswith('cloud_method_')}
        self.method = CloudMethodCombo(compare=True)
        self.method.setValue(job.get('cloud_method') or 'auto')
        f.addRow('Method', self.method)
        self.vis_bright = QtWidgets.QLineEdit(settings.value('cloud_sweep/vis_bright', '') or '2-5:1')
        self.vis_bright.setToolTip('thick cloud brighter than the ground by (spreads)')
        self.vis_white = QtWidgets.QLineEdit(settings.value('cloud_sweep/vis_white', '') or '0.15, 0.25, 0.35')
        self.vis_white.setToolTip('whiteness limits (spectral spread over blue..NIR)')
        hv = QtWidgets.QHBoxLayout()
        for lab, w in (('brighter by (spreads)', self.vis_bright), ('white below', self.vis_white)):
            hv.addWidget(QtWidgets.QLabel(lab))
            hv.addWidget(w)
        f.addRow('MV / HV: VNIR tests', hv)
        self.ir_dt = QtWidgets.QLineEdit(settings.value('cloud_sweep/ir_dt', '') or '4-12:2')
        self.ir_dt.setToolTip('colder than clear sky at 10.8 µm by (K)')
        self.ir_split = QtWidgets.QLineEdit(settings.value('cloud_sweep/ir_split', '') or '0.75, 1, 1.5')
        self.ir_split.setToolTip('split-window (10.8 - 12 µm) threshold scales')
        hi = QtWidgets.QHBoxLayout()
        for lab, w in (('colder by (K)', self.ir_dt), ('split window x', self.ir_split)):
            hi.addWidget(QtWidgets.QLabel(lab))
            hi.addWidget(w)
        f.addRow('ML: infrared tests', hi)
        self.swir_k = QtWidgets.QLineEdit(settings.value('cloud_sweep/swir_k', '') or '2-6:1')
        self.swir_k.setToolTip('cirrus: L1380 / L1250 above clear by (robust sd)')
        self.swir_bright = QtWidgets.QLineEdit(settings.value('cloud_sweep/swir_bright', '') or '2-5:1')
        self.swir_bright.setToolTip('thick cloud: brighter than the clear ground at 1250 nm by (spreads)')
        hs = QtWidgets.QHBoxLayout()
        for lab, w in (('cirrus sd', self.swir_k), ('thick, spreads above ground', self.swir_bright)):
            hs.addWidget(QtWidgets.QLabel(lab))
            hs.addWidget(w)
        f.addRow('HS: SWIR tests', hs)
        self.scale = QtWidgets.QLineEdit(settings.value('cloud_sweep/scale_v2', '') or
                                         f"{float(job.get('radiance_scale') or 0.001):g}")
        self.scale.setToolTip('radiance = pixel value x this (G1A: 0.001)')
        f.addRow('Radiance scale (ML / HS)', self.scale)
        wdir = job.get('cloud_model_dir') or (os.path.join(job['weights_cache_dir'], 'omnicloudmask')
                                              if job.get('weights_cache_dir') else '')
        self.model_dir = PathRow('dir')
        self.model_dir.setText(wdir)
        self.model_dir.edit.setPlaceholderText("OmniCloudMask's own folder")
        f.addRow('Model weights', self.model_dir)
        self.device = DeviceCombo()
        self.device.setValue(job.get('device') or 'auto')
        f.addRow('Device', self.device)
        self.pngs = QtWidgets.QComboBox()
        self.pngs.addItems(['one per threshold x brightness (at the middle blob and shadow)',
                            'one per combination (thousands)', 'none'])
        self.sheets = QtWidgets.QCheckBox('also stacked contact sheets')
        hp = QtWidgets.QHBoxLayout()
        hp.addWidget(self.pngs, 1)
        hp.addWidget(self.sheets)
        f.addRow('Images', hp)
        self.lbl_n = QtWidgets.QLabel('')
        f.addRow('', self.lbl_n)
        for w in (self.conf, self.bright, self.blob, self.shadow, self.ir_dt, self.ir_split, self.swir_k,
                  self.swir_bright, self.vis_bright, self.vis_white):
            w.textChanged.connect(self._count)
        self.crisp.valueChanged.connect(self._count)
        self.spec.toggled.connect(self._count)
        self._count()
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton('Run sweep', QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole
                     if QT_API != 'PyQt5' else QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton(QtWidgets.QDialogButtonBox.StandardButton.Cancel if QT_API != 'PyQt5'
                     else QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    @staticmethod
    def _lines(box):
        return [ln.strip() for ln in box.toPlainText().splitlines() if ln.strip()]

    def _ranges(self):
        import automatch_cloudsweep as CS
        return (CS.parse_range(self.conf.text()), CS.parse_range(self.bright.text()), CS.parse_range(self.blob.text()),
                CS.parse_range(self.shadow.text()))

    def _phys_ranges(self):
        import automatch_cloudsweep as CS
        return (CS.parse_range(self.ir_dt.text()), CS.parse_range(self.ir_split.text()),
                CS.parse_range(self.swir_k.text()), CS.parse_range(self.swir_bright.text()),
                CS.parse_range(self.vis_bright.text()), CS.parse_range(self.vis_white.text()))

    def _count(self, *_):
        try:
            c, b, k, s = self._ranges()
            dt, sp, sk, sb, vb, vw = self._phys_ranges()
        except ValueError as e:
            self.lbl_n.setText(str(e))
            return
        import math
        try:
            import automatch_cloudsweep as CS
            nman = len(CS.parse_manual_sets(self.manual_bands.text()))
        except ValueError as e:
            self.lbl_n.setText(str(e))
            return
        sets = int(self.spec.isChecked()) + (math.comb(self.crisp.value(), 3) if self.crisp.value() >= 3 else 0) + nman
        n = len(c) * (1 + len(b) * len(k) * len(s))
        self.lbl_n.setText(f'MV / HV: {len(vb) * len(vw) * len(k)}, ML: {len(dt) * len(sp) * len(k)}, HS: '
                           f'{len(sk) * len(sb) * len(k)} rows per image; with OmniCloudMask (method omnicloudmask '
                           f'or compare): {sets} band set(s) (model runs per image) x {n} combinations = {sets * n}')

    def out_dir(self):
        imgs = self._lines(self.images)
        return self.out.text() or os.path.join(self.job_out or os.path.dirname(os.path.abspath(imgs[0] if imgs else '.')),
                                               'cloud_sweep')

    def _ok(self):
        imgs, refs = self._lines(self.images), self._lines(self.refs)
        try:
            if not imgs or not all(os.path.isfile(p) for p in imgs):
                raise ValueError('give existing images, one per line')
            if refs and len(refs) != len(imgs):
                raise ValueError(f'{len(refs)} reference(s) for {len(imgs)} image(s): one per image, in order '
                                 f'(or none)')
            c, *_ = self._ranges()
            if any(not 0 < v < 1 for v in c):
                raise ValueError('confidence thresholds lie between 0 and 1')
            self._phys_ranges()
            if float(self.scale.text()) <= 0:
                raise ValueError('the radiance scale is a positive number (G1A: 0.001)')
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Cloud sweep', str(e))
            return
        for k, w in (('images', self.images), ('refs', self.refs), ('spectf_hv', self.spectf_hv)):
            self.settings.setValue(f'cloud_sweep/{k}', w.toPlainText())
        for k, w in (('out', self.out), ('conf', self.conf), ('bright', self.bright), ('blob', self.blob),
                     ('shadow', self.shadow), ('ir_dt', self.ir_dt), ('ir_split', self.ir_split),
                     ('swir_k', self.swir_k), ('swir_bright', self.swir_bright), ('scale_v2', self.scale),
                     ('vis_bright', self.vis_bright), ('vis_white', self.vis_white),
                     ('manual_bands', self.manual_bands)):
            self.settings.setValue(f'cloud_sweep/{k}', w.text())
        self.accept()

    def args(self):
        a = ['cloudsweep'] + self._lines(self.images) + ['--out', self.out_dir(), '--conf', self.conf.text().strip(),
                                                         '--bright', self.bright.text().strip(),
                                                         '--crisp', str(self.crisp.value())]
        if self.manual_bands.text().strip():
            a += ['--bands', self.manual_bands.text().strip()]
        a += ['--blob-km2'] + [f'{v:g}' for v in self._ranges()[2]]
        a += ['--shadow-km'] + [f'{v:g}' for v in self._ranges()[3]]
        if not self.spec.isChecked():
            a += ['--no-spec']
        refs = self._lines(self.refs)
        if refs:
            a += ['--reference'] + refs
        if self.model_dir.text():
            a += ['--model-dir', self.model_dir.text()]
        if self.device.value() != 'auto':
            a += ['--device', self.device.value()]
        a += ['--images', ['grid', 'all', 'none'][self.pngs.currentIndex()]]
        if self.sheets.isChecked():
            a += ['--sheets']
        if self.method.value() != 'auto':
            a += ['--method', self.method.value()]
        else:
            sm = ','.join(f"{k[-2:]}={v}" for k, v in self.sensor_methods.items() if v != 'auto')
            if sm:
                a += ['--sensor-methods', sm]
        a += ['--ir-dt', self.ir_dt.text().strip(), '--ir-split', self.ir_split.text().strip(),
              '--swir-k', self.swir_k.text().strip(), '--swir-bright', self.swir_bright.text().strip(),
              '--radiance-scale', f'{float(self.scale.text()):g}',
              '--vis-bright', self.vis_bright.text().strip(), '--vis-white', self.vis_white.text().strip()]
        if self.tiraux.text():
            a += ['--tiraux-checkpoint', self.tiraux.text(), '--tiraux-arch', self.tiraux_arch.currentText(),
                  '--tiraux-mode', self.tiraux_mode.currentData()]
        if self.csmask.isChecked():
            a += ['--csmask']
        if self.spectf.text():
            a += ['--spectf-weights', self.spectf.text()]
            hv = [ln.strip() for ln in self.spectf_hv.toPlainText().splitlines()]
            if any(hv):
                a += ['--spectf-vnir'] + [h or '-' for h in hv]
        return a


class CloudSweepResultDialog(QtWidgets.QDialog):
    """CLOUD_SWEEP_SUMMARY.csv and the contact sheets of one sweep."""

    COLS = [('sensor', 'sensor'), ('band_set', 'band set / method'), ('confidence', 'confidence'), ('check', 'check'),
            ('bright_pct', 'bright'), ('min_blob_km2', 'blob km²'), ('shadow_near_km', 'shadow km'),
            ('ir_dt_k', 'IR colder by K'), ('ir_split_scale', 'IR split x'), ('swir_k', 'SWIR cirrus sd'),
            ('swir_bright_sd', 'SWIR thick spreads'), ('vis_bright_sd', 'VNIR bright spreads'),
            ('vis_white', 'VNIR white'), ('images', 'images'), ('ref_f1', 'F1'),
            ('ref_iou', 'IoU'), ('ref_precision', 'precision'), ('ref_recall', 'recall'), ('cloud_pct', 'cloud %'),
            ('masked_pct', 'masked %'), ('dark_cloud_pct', 'dark cloud %'), ('brightness_gap', 'brightness gap'),
            ('blobs', 'blobs')]

    def __init__(self, folder, parent=None):
        super().__init__(parent)
        import glob as _glob
        self.setWindowTitle('Cloud sweep')
        self.resize(1300, 900)
        lay = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel('Summary: each combination, median over the images (ranked by F1 when reference '
                                'masks were given). Images: pick a combination to see its quicklook (thick cloud '
                                'purple, thin yellow, shadow blue).')
        note.setWordWrap(True)
        lay.addWidget(note)
        tabs = QtWidgets.QTabWidget()
        tabs.addTab(csv_table(os.path.join(folder, 'CLOUD_SWEEP_SUMMARY.csv'), self.COLS), 'Summary')
        pngs = sorted(os.path.relpath(p, folder) for p in _glob.glob(os.path.join(folder, '*', '*', '*.png')))
        if pngs:
            w = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(w)
            self.png_list = QtWidgets.QListWidget()
            self.png_list.addItems(pngs)
            self.png_list.setMaximumWidth(460)
            self.png_view = QtWidgets.QLabel()
            self.png_view.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter if QT_API != 'PyQt5'
                                       else QtCore.Qt.AlignCenter)
            sc = QtWidgets.QScrollArea()
            sc.setWidget(self.png_view)
            sc.setWidgetResizable(True)

            def show(row):
                pm = QtGui.QPixmap(os.path.join(folder, pngs[row])) if 0 <= row < len(pngs) else QtGui.QPixmap()
                self.png_view.setPixmap(pm.scaled(1000, 760, QtCore.Qt.AspectRatioMode.KeepAspectRatio
                                                  if QT_API != 'PyQt5' else QtCore.Qt.KeepAspectRatio)
                                        if not pm.isNull() else pm)
            self.png_list.currentRowChanged.connect(show)
            hl.addWidget(self.png_list)
            hl.addWidget(sc, 1)
            tabs.addTab(w, f'Images ({len(pngs)})')
            self.png_list.setCurrentRow(0)
        for p in sorted(_glob.glob(os.path.join(folder, 'SHEET_*.png'))):
            lab = QtWidgets.QLabel()
            pm = QtGui.QPixmap(p)
            if not pm.isNull():
                lab.setPixmap(pm)
            sc = QtWidgets.QScrollArea()
            sc.setWidget(lab)
            tabs.addTab(sc, os.path.splitext(os.path.basename(p))[0][len('SHEET_'):])
        lay.addWidget(tabs, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Open folder')
        b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder)))
        row.addWidget(b)
        row.addStretch(1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)


class CloudResultDialog(QtWidgets.QDialog):
    """Every cloud test made in a folder (CLOUD_TEST_ALL.csv: each band choice
    at each threshold), and each one's quicklook beside the model's own."""

    COLS = [('run', 'run'), ('variant', 'bands / method'), ('confidence', 'confidence'), ('cloud_pct', 'cloud %'),
            ('thick_pct', 'thick %'), ('thin_pct', 'thin %'), ('shadow_pct', 'shadow %'),
            ('model_cloud_pct', 'model said cloud %'), ('removed_dark_cloud_pct', 'removed: not bright %'),
            ('removed_small_blob_pct', 'removed: specks %'), ('removed_far_shadow_pct', 'removed: far shadow %'),
            ('blobs', 'cloud blobs'), ('dark_cloud_pct', 'dark cloud %'), ('band_choice', 'bands from'),
            ('model_seconds', 'model s')]

    def __init__(self, folder, parent=None):
        super().__init__(parent)
        import csv as _csv
        self.setWindowTitle('Cloud mask test')
        self.resize(1250, 860)
        lay = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel('Left: the mask kept (thick cloud purple, thin yellow, shadow blue); right: what the '
                                'model alone said (ML / HS with a VNIR image: that image\'s mask). dark cloud %: the '
                                'share of "cloud" darker than the median clear ground -- over 20 % means ground is '
                                'taken for cloud. ML quicklooks show 10.8 µm inverted: cold (cloud) is bright.')
        note.setWordWrap(True)
        lay.addWidget(note)
        path = os.path.join(folder, 'CLOUD_TEST_ALL.csv')
        if not os.path.exists(path):
            path = os.path.join(folder, 'CLOUD_TEST.csv')
        table = csv_table(path, self.COLS)
        table.setMaximumHeight(190)
        lay.addWidget(table)
        tabs = QtWidgets.QTabWidget()
        rows = list(_csv.DictReader(open(path, encoding='utf-8'))) if os.path.exists(path) else []
        runs = []                                    # the newest run first, thresholds in order within a run
        for r in rows:
            key = (r.get('run'), r.get('folder') or r.get('variant'))
            if not runs or runs[-1][0] != key:
                runs.append((key, []))
            runs[-1][1].append(r)
        rows = [r for _, g in reversed(runs) for r in g][:40]

        def image(p):
            lab = QtWidgets.QLabel()
            lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter if QT_API != 'PyQt5' else QtCore.Qt.AlignCenter)
            pm = QtGui.QPixmap(p) if p and os.path.exists(p) else QtGui.QPixmap()
            if pm.isNull():
                lab.setText('no quicklook here (HS: see the VNIR image\'s)')
            else:
                lab.setPixmap(pm.scaled(600, 640, QtCore.Qt.AspectRatioMode.KeepAspectRatio
                                        if QT_API != 'PyQt5' else QtCore.Qt.KeepAspectRatio))
            return lab
        for r in rows:
            w = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(w)
            hl.addWidget(image(r.get('quicklook') or ''), 1)
            if r.get('quicklook_model'):
                hl.addWidget(image(r['quicklook_model']), 1)
            sc = QtWidgets.QScrollArea()
            sc.setWidget(w)
            sc.setWidgetResizable(True)
            model = f" (model {float(r['model_cloud_pct']):.1f} %)" if r.get('model_cloud_pct') else ''
            at = f" @ {float(r['confidence']):g}" if str(r.get('confidence') or '').strip() else ''
            tabs.addTab(sc, f"{r.get('run', '')} {r.get('variant', '')}{at}: "
                            f"{float(r['cloud_pct']):.1f} % cloud{model}".strip())
        lay.addWidget(tabs, 1)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Open folder')
        b.clicked.connect(lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder)))
        row.addWidget(b)
        row.addStretch(1)
        close = QtWidgets.QPushButton('Close')
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)


class AutoMatchWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        # a window per GPU: the first window keeps the saved queue, others get their own
        self._slot, self._slot_lock = 1, None
        for i in range(1, 10):
            lk = QtCore.QLockFile(os.path.join(QtCore.QDir.tempPath(), f'dpqed_automatch_window{i}.lock'))
            if lk.tryLock(0):
                self._slot, self._slot_lock = i, lk
                break
        self._queue_key = 'run_queue' if self._slot == 1 else f'run_queue_{self._slot}'
        self.setWindowTitle(f'DPQED AutoMatch {AUTOMATCH_VERSION} — geolocation vs reference'
                            + (f' — window {self._slot}' if self._slot > 1 else ''))
        self.resize(1250, 900)
        self.proc = None
        self.proc_kind = None
        self.proc_buffer = ''
        self._queue = []              # quick commands waiting for the process
        self._run_queue = []          # queued runs: {'path','output','name','not_before'}
        self._running_output = ''
        self._pack_lines, self._pack_dry, self._pack_dest = [], False, ''
        self.detector_info = []       # [{'name','source','matchers','params'}]
        self.detector_specs = {}      # name -> [param spec dicts]
        self.detector_defaults = {}   # name -> matchers ticked by default
        self.detector_params = {}     # name -> {param: [values]} (non-default only)
        self.settings = QtCore.QSettings('DPQED', 'AutoMatch')

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        split = QtWidgets.QSplitter(Qt.Orientation.Vertical if QT_API != 'PyQt5' else Qt.Vertical)
        root.addWidget(split, 1)

        self.tabs = QtWidgets.QTabWidget()
        split.addWidget(self.tabs)
        self._build_data_tab()
        self._build_algo_tab()
        self._build_offset_tab()
        self._build_ransac_tab()
        self._build_run_tab()

        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        # two rows, so no button ends up past the window's edge: the job, then the tools on finished results
        job_tools = (('Load job…', self.load_job_dialog), ('Save job…', self.save_job_dialog),
                     ('Preflight', self.preflight), ('Run', self.run_job), ('Queue run', self.queue_run),
                     ('Stop', self.stop), ('Open output', self.open_output), ('Pack for server…', self.pack_dialog),
                     ('Collect for upload…', self.collect_dialog))
        analysis = (('Benchmark & cross-check…', self.bench_dialog), ('Finish a job…', self.finish_dialog),
                    ('Report…', self.report_dialog), ('Filter points…', self.filter_dialog),
                    ('Neighbour filter…', self.neighbour_dialog),
                    ('Compare with truth…', self.truthcheck_dialog), ('Targeting…', self.target_dialog),
                    ('Train matchers…', self.train_tool),
                    ('Cloud mask test…', self.cloud_dialog), ('Cloud sweep…', self.cloud_sweep_dialog))
        menu = self.menuBar().addMenu('Tools')
        for row_items, title in ((job_tools, ''), (analysis, 'Analysis:')):
            btns = QtWidgets.QHBoxLayout()
            if title:
                btns.addWidget(QtWidgets.QLabel(title))
            for label, slot in row_items:
                b = QtWidgets.QPushButton(label.replace('&', '&&'))   # a lone & would show as _
                b.clicked.connect(slot)
                btns.addWidget(b)
                name = 'btn_' + label.split()[0].lower().rstrip('…').replace('-', '_')
                if hasattr(self, name):              # 'Cloud sweep…' after 'Cloud mask test…': btn_cloud_sweep
                    name = 'btn_' + '_'.join(w.lower().rstrip('…') for w in label.split()[:2])
                setattr(self, name, b)
                if title:
                    menu.addAction(label.replace('&', '&&'), slot)   # also in the menu bar: Tools
            if title:
                btns.addStretch(1)
            bl.addLayout(btns)
        menu.addAction('Collect files for upload…', self.collect_dialog)    # also a button (Collect for upload…)
        self.btn_stop.setEnabled(False)
        self.lbl_status = QtWidgets.QLabel('Ready.')
        bl.addWidget(self.lbl_status)
        self.bar_sweep = QtWidgets.QProgressBar()
        self.bar_sweep.setFormat('sweep %v / %m')
        self._det_done, self._det_total = 0, 0
        self.bar_step = QtWidgets.QProgressBar()
        self.bar_step.setFormat('%p%')
        self.bar_step2 = QtWidgets.QProgressBar()      # the second GPU of a two-GPU run
        self.bar_step2.setFormat('%p%')
        self.bar_step2.setVisible(False)
        self._gpu_bars = {}
        bl.addWidget(self.bar_sweep)
        bl.addWidget(self.bar_step)
        bl.addWidget(self.bar_step2)

        self.results = QtWidgets.QTableWidget(0, len(RESULT_COLS))
        self.results.setHorizontalHeaderLabels(RESULT_COLS)
        self.results.setSelectionBehavior(SEL_ROWS)
        self.results.setEditTriggers(NO_EDIT)
        self.results.cellDoubleClicked.connect(self._open_result)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(MAX_LOG_LINES)
        mono = QtGui.QFont('Monospace')
        mono.setStyleHint(QtGui.QFont.StyleHint.TypeWriter if QT_API != 'PyQt5' else QtGui.QFont.TypeWriter)
        self.log.setFont(mono)
        out_tabs = QtWidgets.QTabWidget()
        out_tabs.addTab(self.results, 'Results')
        out_tabs.addTab(self.log, 'Log')
        bl.addWidget(out_tabs, 1)
        split.addWidget(bottom)
        split.setSizes([480, 420])

        self.set_job(DEFAULT_JOB)
        last = self.settings.value('last_job')
        if last:
            try:
                self.set_job({**DEFAULT_JOB, **json.loads(last)})
            except Exception:
                pass
        self._restore_queue()
        self._queue_timer = QtCore.QTimer(self)
        self._queue_timer.setInterval(30000)
        self._queue_timer.timeout.connect(self._maybe_start_queued)
        self._queue_timer.start()
        QtCore.QTimer.singleShot(0, self.refresh_detectors)

    # ── tabs ─────────────────────────────────────────────────────────────────
    def _form_tab(self, title):
        w = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(w)
        self.tabs.addTab(w, title.replace('&', '&&'))      # a lone & would mark a shortcut, shown as _
        return form

    def _build_data_tab(self):
        f = self._form_tab('Data')
        self.in_path = PathRow('file_or_dir', 'Rasters/HDF5 (*.tif *.tiff *.vrt *.jp2 *.img *.h5 *.hdf5);;All (*)')
        f.addRow('Input image (G1A / NISAR)', self.in_path)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton('Inspect input')
        b.clicked.connect(self.inspect_input)
        row.addWidget(b)
        self.lbl_input = QtWidgets.QLabel('—')
        self.lbl_input.setWordWrap(True)
        row.addWidget(self.lbl_input, 1)
        f.addRow(row)
        self.channels = ChannelPicker()
        f.addRow('Channels', self.channels)
        self.auto_bands = QtWidgets.QSpinBox()
        self.auto_bands.setRange(0, 50)
        self.auto_bands.setSpecialValueText('off: every channel above')
        self.auto_bands.setToolTip('With no channel ticked, match only this many bands: the crispest, with the most '
                                   'fine detail above their noise (soft, noisy, striped and empty bands score low). For '
                                   'hyperspectral cubes whose good bands change from image to image. '
                                   'The scores are written to BAND_QUALITY.csv.')
        self.auto_range = QtWidgets.QLineEdit()
        self.auto_range.setPlaceholderText('all bands (or e.g. 1-70)')
        self.auto_range.setToolTip('Bands Auto bands searches, first-last. G1A HS/HV: the good bands are '
                                   'usually within the first 60-70.')
        self.auto_bands.setMaximumWidth(190)
        self.auto_range.setMaximumWidth(150)
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(self.auto_bands)
        hl.addWidget(QtWidgets.QLabel('within bands'))
        hl.addWidget(self.auto_range)
        hl.addStretch(1)
        f.addRow('Auto bands (N crispest)', hl)
        self.cloud_mask = QtWidgets.QCheckBox('mask clouds before matching')
        self.cloud_mask.setToolTip('Clouds (and, if chosen, shadow) are left out of matching. By sensor (the method '
                                   'beside, no model): MV / HV VNIR tests, ML infrared tests, HS SWIR tests. '
                                   'OmniCloudMask (sensor-agnostic model, red / green / NIR: MV B3, B2, B6) can be '
                                   'chosen instead; it needs the omnicloudmask package and its weights in <weights '
                                   'folder>/omnicloudmask. The band, sure ≥ and bright-blob settings beside are '
                                   'OmniCloudMask\'s.')
        self.cloud_method = CloudMethodCombo()
        self.cloud_method.setToolTip('One method for every image, or "per sensor": each sensor as chosen in the '
                                     'row below')
        self.cloud_sensor = {}
        hps = QtWidgets.QHBoxLayout()
        for sn, phys in (('MV', 'VNIR tests'), ('HV', 'VNIR tests'), ('HS', 'SWIR tests'), ('ML', 'infrared tests')):
            cb = CloudMethodCombo(only=['auto'] + SENSOR_CLOUD_METHODS[sn][1:],
                                  auto_text=f'{phys} (no model)')
            self.cloud_sensor[sn] = cb
            hps.addWidget(QtWidgets.QLabel(sn))
            hps.addWidget(cb, 1)
        self.cloud_bands = QtWidgets.QLineEdit()
        self.cloud_bands.setPlaceholderText('red, green, nir bands: automatic (or e.g. band3, band2, band6)')
        self.cloud_choice = QtWidgets.QComboBox()
        self.cloud_choice.addItems(['bands: red / green / NIR by the band specs', 'bands: the 3 crispest (quality)'])
        self.cloud_choice.setToolTip('By the band specs (MV B3/B2/B6; HV nearest 650/560/860 nm) is what the model '
                                     'was trained on. The 3 crispest bands: whatever their wavelength (the model '
                                     'takes exactly three). Bands typed beside it win over both.')
        hl2 = QtWidgets.QHBoxLayout()
        hl2.addWidget(self.cloud_mask)
        hl2.addWidget(self.cloud_method)
        hl2.addWidget(self.cloud_choice)
        hl2.addWidget(self.cloud_bands, 1)
        self.cloud_conf = QtWidgets.QDoubleSpinBox()
        self.cloud_conf.setRange(0.3, 0.99)
        self.cloud_conf.setSingleStep(0.05)
        self.cloud_conf.setPrefix('sure ≥ ')
        self.cloud_conf.setToolTip('A pixel is cloud / shadow only when the model is this sure. Raise it (0.85) '
                                   'when ground is taken for cloud (see CLOUD_QUICKLOOK.png and dark_cloud_pct).')
        hl2.addWidget(self.cloud_conf)
        self.cloud_what = QtWidgets.QComboBox()
        self.cloud_what.addItems(['mask thick cloud', 'thick cloud + shadow', 'thick + thin cloud + shadow'])
        self.cloud_what.setToolTip('What is left out of matching')
        hl2.addWidget(self.cloud_what)
        self.cloud_refine = QtWidgets.QCheckBox('bright clouds only')
        self.cloud_refine.setToolTip('Keep only the model\'s clouds that are bright (above the 90th percentile of '
                                     'the clear ground in both visible bands); shadows only within 10 km of cloud. '
                                     'The model alone took water and vegetation for cloud on G1A MV.')
        hl2.addWidget(self.cloud_refine)
        f.addRow('Clouds', hl2)
        f.addRow('Cloud method per sensor', hps)
        self.cloud_from = PathRow('file', 'Rasters (*.tif *.tiff *.vrt);;All (*)')
        self.cloud_from.edit.setPlaceholderText('HS / ML: the HV / MV product of the same pass; its cloud mask is '
                                                'added to this image\'s own where it covers it')
        self.cloud_from.edit.setToolTip('SWIR has no red / green / NIR, and OmniCloudMask finds no clouds from SWIR '
                                        'bands (tested on Sentinel-2). HS and HV are acquired together: the mask is '
                                        'made on the HV product and laid on by map coordinates. Each payload covers '
                                        'its own ground, so an HS / ML image keeps its own mask (SWIR / infrared '
                                        'tests) and the VNIR mask is added only where it covers the image.')
        f.addRow('Cloud mask from', self.cloud_from)
        self.cloud_tiraux = PathRow('file', 'TIRAuxCloud checkpoints (*.pth);;All (*)')
        self.cloud_tiraux.edit.setPlaceholderText('ML with method TIRAuxCloud (experimental): its checkpoint '
                                                  'model_hash_<...>.pth (SegFormer, OLS input)')
        f.addRow('TIRAuxCloud checkpoint', self.cloud_tiraux)
        self.cloud_spectf = PathRow('file', 'SpecTf weights (*.pt);;All (*)')
        self.cloud_spectf.edit.setPlaceholderText('HS with method SpecTf: its current.pt (the HV image of the same '
                                                  'pass: Cloud mask from)')
        f.addRow('SpecTf weights', self.cloud_spectf)

        self.ref_path = PathRow('dir')
        f.addRow('Reference folder (L8_ref / C1 / …)', self.ref_path)
        # NISAR: a reference collection per polarisation (co: HH / VV, cross: HV / VH); empty: the one above
        self.ref_copol = PathRow('dir')
        self.ref_copol.edit.setPlaceholderText('NISAR: co-pol (HH, VV) against this folder; empty: the reference folder')
        self.ref_copol.setToolTip('NISAR: the co-pol channels (HH, VV) are matched against this reference collection '
                                  '(e.g. a VV or HH mosaic); empty: the reference folder above')
        f.addRow('Co-pol reference (HH / VV)', self.ref_copol)
        self.ref_crosspol = PathRow('dir')
        self.ref_crosspol.edit.setPlaceholderText('NISAR: cross-pol (HV, VH) against this folder; empty: the '
                                                  'reference folder')
        self.ref_crosspol.setToolTip('NISAR: the cross-pol channels (HV, VH) are matched against this reference '
                                     'collection (e.g. a VH or HV mosaic); empty: the reference folder above. With '
                                     'both set, the reference folder above may stay empty')
        f.addRow('Cross-pol reference (HV / VH)', self.ref_crosspol)
        self.ref_mode = QtWidgets.QComboBox()
        self.ref_mode.addItems(REF_MODES)
        self.ref_label = QtWidgets.QLineEdit()
        self.ref_label.setPlaceholderText('default: folder name')
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(QtWidgets.QLabel('mode'))
        hl.addWidget(self.ref_mode)
        hl.addWidget(QtWidgets.QLabel('label'))
        hl.addWidget(self.ref_label)
        f.addRow('Reference discovery', hl)
        self.ref_band = QtWidgets.QSpinBox()
        self.ref_band.setRange(1, 64)
        self.ref_band_map = QtWidgets.QLineEdit()
        self.ref_band_map.setPlaceholderText('optional per channel, e.g. band1:4, band2:3')
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(self.ref_band)
        hl.addWidget(self.ref_band_map, 1)
        f.addRow('Reference band', hl)
        self.ref_fill = QtWidgets.QLineEdit()
        self.ref_scale = QtWidgets.QDoubleSpinBox()
        self.ref_scale.setDecimals(6)
        self.ref_scale.setRange(1e-6, 1e6)
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(QtWidgets.QLabel('fill values'))
        hl.addWidget(self.ref_fill)
        hl.addWidget(QtWidgets.QLabel('DN scale'))
        hl.addWidget(self.ref_scale)
        f.addRow('Reference values', hl)

        self.out_path = PathRow('dir')
        f.addRow('Output folder', self.out_path)
        self.tmp_path = PathRow('dir')
        self.tmp_path.edit.setPlaceholderText('default: <output>/_cache')
        self.tmp_path.edit.setToolTip('A cache folder for many products: each gets <cache>/<product name>/ '
                                      '(input folder + file name). Empty: <output>/_cache')
        f.addRow('Cache folder', self.tmp_path)
        self.gcp_path = PathRow('file', 'CSV (*.csv);;All (*)')
        self.gcp_path.edit.setToolTip('NISAR-style GCPs (columns scan, pix, Map_X, Map_Y, Map_X_ref, Map_Y_ref) '
                                      'that steer the chip consensus. Manually measured RIVAL points go in '
                                      'Ground truth CSV below; leave this empty when choosing a detector.')
        f.addRow('Manual GCP CSV (optional)', self.gcp_path)
        self.truth_path = PathRow('file', 'Truth (*.csv *.dat *.txt);;All (*)')   # .dat: GCP lists without a header
        self.truth_path.edit.setToolTip('Manually measured points as a RIVAL CSV (In/Ref lon/lat columns). '
                                        'After the run every detector + matcher is ranked against them '
                                        '(TRUTH_BY_DETECTOR_MATCHER.csv). Evaluation only: it does not '
                                        'steer the matching.')
        f.addRow('Ground truth CSV (optional)', self.truth_path)
        self.truth_folder = PathRow('dir')
        self.truth_folder.setText(self.settings.value('truth_folder', '') or '')
        self.truth_folder.edit.setToolTip('When no ground truth CSV is chosen above: the input\'s own from this folder, '
                                          'named after its file or one of its folders (e.g. the request ID); a file '
                                          'per band in a product folder too')
        f.addRow('Truth folder (optional)', self.truth_folder)
        self.truth_found = QtWidgets.QLabel('')
        self.truth_found.setStyleSheet('color: gray')
        f.addRow('', self.truth_found)
        for w_ in (self.truth_path.edit, self.truth_folder.edit, self.in_path.edit):
            w_.textChanged.connect(self.show_truth_found)
        self.truth_radius = QtWidgets.QDoubleSpinBox()
        self.truth_radius.setRange(0.5, 100.0)
        self.truth_radius.setSuffix(' km')
        self.truth_radius.setToolTip('Tool matches this close to a truth point estimate its error there '
                                     '(else the tool\'s error surface is used)')
        f.addRow('Truth neighbourhood', self.truth_radius)
        self.cross_top = QtWidgets.QSpinBox()
        self.cross_top.setRange(0, 30)
        self.cross_top.setSpecialValueText('off')
        self.cross_top.setToolTip('After the run, compare the best N detector + matcher configurations (one '
                                  'per detector; by ground truth when given, else by agreement) and keep '
                                  'the matches where most of them agree: RIVAL_CROSS_<channel>.csv.')
        self.cross_agree = QtWidgets.QSpinBox()
        self.cross_agree.setRange(0, 30)
        self.cross_agree.setSpecialValueText('auto (3)')
        self.cross_cell = QtWidgets.QDoubleSpinBox()
        self.cross_cell.setRange(1, 500)
        self.cross_cell.setSuffix(' km')
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(self.cross_top)
        hl.addWidget(QtWidgets.QLabel('agreeing'))
        hl.addWidget(self.cross_agree)
        self.cross_keep = QtWidgets.QSpinBox()
        self.cross_keep.setRange(1, 30)
        self.cross_keep.setToolTip('Of those agreeing in a cell, keep the least distorted')
        hl.addWidget(QtWidgets.QLabel('keep'))
        hl.addWidget(self.cross_keep)
        self.cross_max = QtWidgets.QSpinBox()
        self.cross_max.setRange(0, 100000)
        self.cross_max.setSingleStep(100)
        self.cross_max.setValue(500)
        self.cross_max.setToolTip('RIVAL_DENSE_<band>.csv: at most this many of the cross-checked points, spread '
                                  'over what has matches (0: off)')
        hl.addWidget(QtWidgets.QLabel('dense points'))
        hl.addWidget(self.cross_max)
        hl.addWidget(QtWidgets.QLabel('per cell of'))
        hl.addWidget(self.cross_cell)
        f.addRow('Cross-check top detectors', hl)
        self.final_points = QtWidgets.QSpinBox()
        self.final_points.setRange(0, 1000)
        self.final_points.setValue(24)
        self.final_points.setToolTip('RIVAL_FINAL_<band>.csv, the file for RIVAL: one best agreed point per sub-tile '
                                     'of a grid of about this many over the whole scene; tiles on water, cloud or '
                                     'featureless ground fail (FINAL_TILES_<band>.csv says why). 0: off')
        self.interior_on = QtWidgets.QCheckBox('leave out matches inside featureless areas (water, uniform blobs)')
        self.interior_on.setChecked(True)
        self.interior_on.setToolTip('The middle of a lake, river, the sea or a uniform blob has nothing to match on; '
                                    'shore and ridge lines are kept')
        self.interior_edge = QtWidgets.QDoubleSpinBox()
        self.interior_edge.setRange(1.0, 50.0)
        self.interior_edge.setValue(4.0)
        self.interior_edge.setSuffix(' px')
        self.interior_edge.setToolTip('A match is inside when no textured pixel lies within this distance (input '
                                      'pixels): larger keeps more of the shore, smaller rejects more')
        self.interior_on.toggled.connect(self.interior_edge.setEnabled)
        self.interior_skip = QtWidgets.QSpinBox()
        self.interior_skip.setRange(0, 100)
        self.interior_skip.setValue(90)
        self.interior_skip.setSuffix(' %')
        self.interior_skip.setSpecialValueText('off')
        self.interior_skip.setToolTip('A window at least this featureless (open water, uniform ground) is not matched '
                                      'at all: it would only give wrong matches the filter leaves out later. 0: off')
        self.interior_on.toggled.connect(self.interior_skip.setEnabled)
        self.cell_px = QtWidgets.QLineEdit('auto')
        self.cell_px.setMaximumWidth(90)
        self.cell_px.setToolTip('Agreement levels (px, e.g. 64, 128): cells of each size (64: 8 x 8 in a 512 px window); a '
                                'cell counts where the top detectors agree, its best keypoint is kept '
                                '(RIVAL_CONSISTENT), and the final points are picked only among these. auto: by sensor '
                                '(MV 24, 48 px; HS / HV / ML 12, 24; other inputs 64, 128: small cells on the ground '
                                'gave lower truth RMSE over 98 truth jobs). '
                                '0: off')
        hf = QtWidgets.QHBoxLayout()
        hf.addWidget(QtWidgets.QLabel('agreement cells'))
        hf.addWidget(self.cell_px)
        hf.addWidget(self.final_points)
        hf.addWidget(self.interior_on)
        hf.addWidget(QtWidgets.QLabel('edge distance'))
        hf.addWidget(self.interior_edge)
        hf.addWidget(QtWidgets.QLabel('skip windows ≥'))
        hf.addWidget(self.interior_skip)
        hf.addStretch(1)
        f.addRow('Final points (one per sub-tile)', hf)

    def _build_algo_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel('kornia first; imcui adds what kornia lacks (greyed rows: not '
                                       'offered, with the reason). Unticked matchers run only if ticked.'))
        top.addStretch(1)
        b = QtWidgets.QPushButton('Refresh list')
        b.clicked.connect(self.refresh_detectors)
        top.addWidget(b)
        wb = QtWidgets.QToolButton()
        wb.setText('Check weights')
        wb.setToolTip('Which model weight files the detectors need, and whether they are on this '
                      'machine (nothing is downloaded)')
        menu = QtWidgets.QMenu(wb)
        menu.addAction('Selected detectors (as configured)', lambda: self.check_weights('selected'))
        menu.addAction('All detectors, every weight choice', lambda: self.check_weights('all'))
        menu.addAction('Selected detectors — load each model (slower)',
                       lambda: self.check_weights('selected', load=True))
        wb.setMenu(menu)
        wb.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup if QT_API != 'PyQt5'
                        else QtWidgets.QToolButton.InstantPopup)
        top.addWidget(wb)
        self.btn_weights = wb
        lay.addLayout(top)
        grp = QtWidgets.QHBoxLayout()
        grp.addWidget(QtWidgets.QLabel('Select:'))
        self.speed_boxes = {}
        for label, key in (('Fast (≤ 2 s/window)', 'fast'), ('Medium (2-5 s)', 'medium'), ('Slow (> 5 s)', 'slow')):
            cb = QtWidgets.QCheckBox(label)
            cb.setToolTip(DETECTOR_GROUP_HELP.get(key, ''))
            cb.setChecked(key != 'slow')
            self.speed_boxes[key] = cb
            grp.addWidget(cb)
        self.good_only = QtWidgets.QCheckBox('only those that ranked well')
        self.good_only.setToolTip(DETECTOR_GROUP_HELP['good'])
        self.good_only.setChecked(True)
        grp.addWidget(self.good_only)
        tb = QtWidgets.QPushButton('Tick these')
        tb.setToolTip('Tick the detectors of the chosen groups (any combination)')
        tb.clicked.connect(lambda: self.select_detector_speeds(
            [k for k, cb in self.speed_boxes.items() if cb.isChecked()], self.good_only.isChecked()))
        grp.addWidget(tb)
        for label, key in (('All', 'all'), ('None', 'none')):
            gb = QtWidgets.QPushButton(label)
            gb.clicked.connect(lambda _=False, k=key: self.select_detector_group(k))
            grp.addWidget(gb)
        self.group_add = QtWidgets.QCheckBox('add to the ticked ones')
        self.group_add.setToolTip('Off: the group replaces the selection. On: the group is ticked in addition')
        grp.addWidget(self.group_add)
        grp.addStretch(1)
        lay.addLayout(grp)
        tst = QtWidgets.QHBoxLayout()
        self.kt_test = QtWidgets.QCheckBox('threshold test: the ticked SuperPoint, LANet, LiftFeat, RDD, R2D2 at '
                                           'keypoint thresholds 0.015, 0.05, 0.1, 0.2, 0.3')
        self.kt_test.setToolTip('A test run (here or packed for the server): each ticked imcui keypoint method '
                                'the threshold changes (SuperPoint, LANet, LiftFeat, RDD, R2D2; jobs 1694 / 1695: '
                                'ALIKE, ALIKED, D2Net, DarkFeat, RIPE, RoRD, SFD2 gave the same points at every '
                                'value, so they run once) runs once per keypoint threshold in the same job (0.015 is imcui\'s own, 0.2 the one the presets use). '
                                'With a truth file, THRESHOLD_TEST.png in the output folder compares their truth '
                                'error, truth points reached and time per window; the best value then goes into '
                                'the presets automatch_run uses')
        tst.addWidget(self.kt_test)
        tst.addStretch(1)
        lay.addLayout(tst)
        self.det_table = QtWidgets.QTableWidget(0, 5)
        self.det_table.setHorizontalHeaderLabels(['detector', 'source', 'matchers (check to run)',
                                                  'parameters', 'weights'])
        self.det_table.horizontalHeader().setStretchLastSection(True)
        self.det_table.setEditTriggers(NO_EDIT)
        lay.addWidget(self.det_table, 1)
        form = QtWidgets.QFormLayout()
        self.smnn = QtWidgets.QLineEdit()
        form.addRow('SMNN thresholds', self.smnn)
        self.weights_cache = PathRow('dir')
        self.weights_cache.edit.setToolTip('Extra folder searched for model weights (kornia and imcui), e.g. '
                                           'the output of prefetch_weights.py. kornia\'s own default '
                                           'folder is always searched too.')
        form.addRow('Weights folder (offline)', self.weights_cache)
        self.lbl_imcui = QtWidgets.QLabel('')
        self.lbl_imcui.setWordWrap(True)
        form.addRow(self.lbl_imcui)
        lay.addLayout(form)
        self.tabs.addTab(w, 'Detectors && matchers')

    def _build_offset_tab(self):
        f = self._form_tab('Windows & offsets')
        self.windows = QtWidgets.QLineEdit()
        self.windows.setToolTip('Window sizes in px (e.g. 1024 or 512, 1024), used when auto is not ticked')
        self.win_auto = QtWidgets.QCheckBox('auto (by sensor)')
        self.win_auto.setToolTip('The sensor\'s window, from the input\'s name: MV / C3 1024 px (2048 when the '
                                 'truth\'s largest error is above 20 km), HS 512 (1024 above 40 km), HV 512 (1024 '
                                 'above 80 km), ML 512 (1024 above 30 km). Untick to give the sizes yourself')
        self.win_auto.toggled.connect(lambda on: self.windows.setEnabled(not on))
        hw = QtWidgets.QHBoxLayout()
        hw.addWidget(self.win_auto)
        hw.addWidget(self.windows, 1)
        f.addRow('Window sizes (px)', hw)
        self.nfeat = QtWidgets.QLineEdit()
        self.kp_test = QtWidgets.QCheckBox('keypoint test (also 5000 / MP)')
        self.kp_test.setToolTip('A test run (here or packed for the server): each detector twice in the same job, '
                                'at the usual keypoint density and at 5000 per megapixel, on one window size (the '
                                'first; auto: the sensor\'s), each its own sweep folder (win<W>_nfauto, '
                                'win<W>_nf<N>). With a truth file, KEYPOINT_TEST.png in the output folder compares '
                                'their truth error and time per window. Overrides the keypoints given here')
        hk = QtWidgets.QHBoxLayout()
        hk.addWidget(self.nfeat, 1)
        hk.addWidget(self.kp_test)
        f.addRow('Keypoints per window (list, "auto")', hk)
        self.kp_density = QtWidgets.QSpinBox()
        self.kp_density.setRange(100, 200000)
        f.addRow('Keypoint density for auto (/Mpx)', self.kp_density)
        self.max_feat = QtWidgets.QSpinBox()
        self.max_feat.setRange(1000, 1000000)
        self.max_feat.setSingleStep(1000)
        self.max_feat.setToolTip('Cap on keypoints per window. Raise it to keep the density at large windows '
                                 '(e.g. 90000 for 3072 px on a 40 GB GPU); matching is done in slices, so '
                                 'memory stays bounded, but time grows with the count.')
        f.addRow('Max keypoints per window', self.max_feat)
        self.gpu_win = QtWidgets.QSpinBox()
        self.gpu_win.setRange(0, 16384)
        self.gpu_win.setSingleStep(256)
        self.gpu_win.setSpecialValueText('automatic: each detector finds what fits the GPU')
        self.gpu_win.setToolTip('Largest piece of a window a detector matches at once. A larger window is '
                                'matched in tiles whose matches are pooled into the window. Automatic: start '
                                'whole and cut into smaller tiles whenever the GPU runs out of memory.')
        f.addRow('GPU window (px)', self.gpu_win)
        self.subcell = QtWidgets.QLineEdit()
        self.subcell.setPlaceholderText('off (or e.g. 256, 512)')
        self.subcell.setToolTip('Match whole windows (context), then judge each in cells of this size: per cell '
                                'the least distorted matches are kept. Each size is written beside the plain result '
                                'as RANSAC variant <method>-sc<px>, so all are ranked in the same run.')
        self.subcell_keep = QtWidgets.QSpinBox()
        self.subcell_keep.setRange(1, 1000)
        self.subcell_keep.setToolTip('Matches kept per sub-cell: the least distorted')
        hs = QtWidgets.QHBoxLayout()
        hs.addWidget(self.subcell)
        hs.addWidget(QtWidgets.QLabel('keep per cell'))
        hs.addWidget(self.subcell_keep)
        f.addRow('Sub-cells (px)', hs)
        self.lbl_kp = QtWidgets.QLabel('')
        self.lbl_kp.setWordWrap(True)
        f.addRow('', self.lbl_kp)
        for w in (self.windows, self.nfeat):
            w.textChanged.connect(self._update_kp_label)
        for w in (self.kp_density, self.max_feat):
            w.valueChanged.connect(self._update_kp_label)
        self.target_res = QtWidgets.QLineEdit()
        self.target_res.setPlaceholderText('native')
        f.addRow('Working resolution (m, blank = native)', self.target_res)
        self.max_err = QtWidgets.QDoubleSpinBox()
        self.max_err.setRange(0, 500)
        self.max_err.setSuffix(' km')
        self.max_err_truth = QtWidgets.QCheckBox('from the truth file when there is one (largest error + a third)')
        self.max_err_truth.setChecked(True)
        self.max_err_truth.setToolTip('With a truth file, the run measures the largest error among its points '
                                      '(sqrt(dx\u00b2 + dy\u00b2)), adds a third and uses that instead of the value '
                                      'typed here; the log says so. Without a truth file the value typed here is used.')
        hme = QtWidgets.QHBoxLayout()
        hme.addWidget(self.max_err)
        hme.addWidget(self.max_err_truth, 1)
        f.addRow('Max expected error', hme)
        self.coarse = QtWidgets.QComboBox()
        self.coarse.addItems(COARSE_CHOICES)
        f.addRow('Coarse alignment', self.coarse)
        self.coarse_res = QtWidgets.QDoubleSpinBox()
        self.coarse_res.setRange(5, 5000)
        self.coarse_res.setSuffix(' m')
        f.addRow('Coarse resolution', self.coarse_res)
        self.use_init = QtWidgets.QCheckBox('use')
        self.init_dx = QtWidgets.QDoubleSpinBox()
        self.init_dy = QtWidgets.QDoubleSpinBox()
        for s in (self.init_dx, self.init_dy):
            s.setRange(-1e6, 1e6)
            s.setDecimals(1)
            s.setSuffix(' m')
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(self.use_init)
        hl.addWidget(QtWidgets.QLabel('dE'))
        hl.addWidget(self.init_dx)
        hl.addWidget(QtWidgets.QLabel('dN'))
        hl.addWidget(self.init_dy)
        f.addRow('Known offset (input − reference)', hl)
        self.margin = QtWidgets.QDoubleSpinBox()
        self.margin.setRange(0, 50000)
        self.margin.setSuffix(' m')
        f.addRow('Fine search margin', self.margin)
        self.coarse_local = QtWidgets.QCheckBox('estimate the offset per cell (errors that vary across the scene)')
        f.addRow('Local coarse offsets', self.coarse_local)
        self.coarse_cell = QtWidgets.QDoubleSpinBox()
        self.coarse_cell.setRange(0, 500)
        self.coarse_cell.setDecimals(1)
        self.coarse_cell.setSuffix(' km')
        self.coarse_cell.setSpecialValueText('one window')
        f.addRow('Offset cell size', self.coarse_cell)
        self.coarse_shared = QtWidgets.QCheckBox('one coarse offset for all detectors, measured by a few of them')
        self.coarse_shared.setToolTip('The offset belongs to the image. Off: each detector measures its own; '
                                      'on G1A HS (job 342) detectors whose coarse step found nothing then '
                                      'borrowed wrong offsets on most pairs.')
        f.addRow('Shared coarse offset', self.coarse_shared)
        self.coarse_dets = QtWidgets.QLineEdit()
        self.coarse_dets.setPlaceholderText('automatic: up to 3 of TopicFM, MINIMA-RoMa, LoFTR, GIM-RoMa, … in the job')
        f.addRow('Coarse detectors', self.coarse_dets)

    def _build_ransac_tab(self):
        f = self._form_tab('RANSAC & consensus')
        hl = QtWidgets.QHBoxLayout()
        self.ransac_boxes = {}
        for m in RANSAC_CHOICES:
            cb = QtWidgets.QCheckBox(m)
            self.ransac_boxes[m] = cb
            hl.addWidget(cb)
        f.addRow('Estimators', hl)
        self.ransac_px = QtWidgets.QLineEdit()
        f.addRow('Thresholds (pixels)', self.ransac_px)
        self.ransac_conf = QtWidgets.QLineEdit()
        f.addRow('Confidences', self.ransac_conf)
        self.cons_tol = QtWidgets.QDoubleSpinBox()
        self.cons_tol.setRange(0.1, 1000)
        self.cons_tol.setSuffix(' px')
        f.addRow('Consensus tolerance', self.cons_tol)
        self.cons_bin = QtWidgets.QDoubleSpinBox()
        self.cons_bin.setRange(0.05, 100)
        self.cons_bin.setSuffix(' px')
        f.addRow('Consensus mode bin', self.cons_bin)
        self.min_inl = QtWidgets.QSpinBox()
        self.min_inl.setRange(3, 100000)
        f.addRow('Min inliers per chip', self.min_inl)
        self.min_chips = QtWidgets.QSpinBox()
        self.min_chips.setRange(1, 10000)
        f.addRow('Min surviving chips', self.min_chips)
        self.cons_model = QtWidgets.QComboBox()
        self.cons_model.addItems(CONSENSUS_MODELS)
        self.cons_model.setToolTip('auto: constant for NISAR (no distortion), else surface. surface: chips must agree '
                                   'with a smooth error surface (error varies across the scene); constant: with the '
                                   'most common error; none: keep all')
        f.addRow('Chip consistency', self.cons_model)
        self.cons_surface = QtWidgets.QComboBox()
        self.cons_surface.addItems(SURFACE_DEGREES)
        f.addRow('Error surface', self.cons_surface)

    def _build_run_tab(self):
        f = self._form_tab('Output & run')
        self.rival_pts = QtWidgets.QSpinBox()
        self.rival_pts.setRange(0, 1000000)
        self.rival_pts.setSpecialValueText('all')
        f.addRow('RIVAL points per chip', self.rival_pts)
        self.device = DeviceCombo()
        f.addRow('Device', self.device)
        self.min_gpu = QtWidgets.QDoubleSpinBox()
        self.min_gpu.setRange(0, 80)
        self.min_gpu.setSuffix(' GB')
        f.addRow('Min free GPU memory per window', self.min_gpu)
        self.min_area = QtWidgets.QDoubleSpinBox()
        self.min_area.setRange(0, 1e6)
        self.min_area.setSuffix(' km²')
        f.addRow('Min overlap area', self.min_area)
        self.min_valid = QtWidgets.QDoubleSpinBox()
        self.min_valid.setRange(0.01, 1.0)
        self.min_valid.setSingleStep(0.05)
        f.addRow('Min valid fraction per window', self.min_valid)
        self.stretch_lo = QtWidgets.QDoubleSpinBox()
        self.stretch_lo.setRange(0, 49)
        self.stretch_lo.setSuffix(' %')
        self.stretch_hi = QtWidgets.QDoubleSpinBox()
        self.stretch_hi.setRange(51, 100)
        self.stretch_hi.setSuffix(' %')
        self.stretch_hi.setToolTip('Each window is stretched so that these percentiles of its valid pixels '
                                   '(after log) become black and white. Lower the high end (e.g. 90 or 85) to '
                                   'spread the darker ground over more grey levels; brighter pixels saturate.')
        hl = QtWidgets.QHBoxLayout()
        hl.addWidget(self.stretch_lo)
        hl.addWidget(QtWidgets.QLabel('to'))
        hl.addWidget(self.stretch_hi)
        self.stretch_mode = QtWidgets.QComboBox()
        self.stretch_mode.addItems(['one stretch per window', '+ local contrast (CLAHE)'])
        self.stretch_mode.setToolTip('CLAHE gives each part of a window its own contrast: dark ground next to bright '
                                     'cloud is brought up (job 369 matched on clouds because the ground went black). '
                                     'Cloud masking removes the clouds from the stretch altogether.')
        hl.addWidget(self.stretch_mode)
        self.window_prep = QtWidgets.QComboBox()
        for k, t in (('auto', 'window prep: auto (thermal ML: gradient)'), ('none', 'window prep: none'),
                     ('gradient', 'window prep: gradient (polarity-free edges)'),
                     ('invert', 'window prep: invert the input')):
            self.window_prep.addItem(t, k)
        self.window_prep.setToolTip('What both windows of a pair become after the stretch. Thermal vs optical: land '
                                    'and water swap sign between day and night, so the detectors see the gradient '
                                    'magnitude (edges: coastlines, lakes, rivers, field and city boundaries), which '
                                    'has the same sign either way, as the GOES / Himawari landmarking does. auto turns '
                                    'it on for ML only.')
        hl.addWidget(self.window_prep)
        hl.addStretch(1)
        f.addRow('Contrast stretch (percentiles)', hl)
        self.amp = QtWidgets.QCheckBox('mixed precision (AMP)')
        self.resume = QtWidgets.QCheckBox('resume finished sweep points')
        self.save_imgs = QtWidgets.QCheckBox('save match preview images (imcui)')
        self.debug = QtWidgets.QCheckBox('debug logging')
        for cb in (self.amp, self.resume, self.save_imgs, self.debug):
            f.addRow(cb)

        # queued runs (one GPU, jobs one after another)
        self.queue_list = QtWidgets.QListWidget()
        self.queue_list.setMaximumHeight(120)
        f.addRow('Queued runs', self.queue_list)
        row = QtWidgets.QHBoxLayout()
        self.queue_on = QtWidgets.QCheckBox('Run the queue')
        self.queue_on.setChecked(True)
        self.queue_on.setToolTip('Start the next queued run when nothing is running. Stop pauses the queue.')
        self.queue_on.toggled.connect(lambda on: on and self._maybe_start_queued())
        row.addWidget(self.queue_on)
        self.use_not_before = QtWidgets.QCheckBox('Queue run: start no earlier than')
        row.addWidget(self.use_not_before)
        self.not_before = QtWidgets.QDateTimeEdit(QtCore.QDateTime.currentDateTime())
        self.not_before.setCalendarPopup(True)
        self.not_before.setDisplayFormat('yyyy-MM-dd HH:mm')
        row.addWidget(self.not_before)
        row.addStretch(1)
        for label, slot in (('Up', self._queue_up), ('Edit', self._queue_edit), ('Remove', self._queue_remove)):
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(slot)
            row.addWidget(b)
        self.btn_queue_pack = QtWidgets.QPushButton('Pack these for the server…')
        self.btn_queue_pack.setToolTip('The queued runs packed for the GPU server instead of run here: the Pack '
                                       'dialog once (folders, GPU, detectors), then each run into its own subfolder '
                                       'through the pack queue; they leave this queue')
        self.btn_queue_pack.clicked.connect(lambda *_: self.pack_run_queue())
        row.addWidget(self.btn_queue_pack)
        self.btn_queue_back = QtWidgets.QPushButton('Save to queue')
        self.btn_queue_back.setToolTip('Put the run being edited back in the queue with the settings as they are now')
        self.btn_queue_back.clicked.connect(self.queue_run)
        self.btn_queue_back.setVisible(False)
        row.addWidget(self.btn_queue_back)
        f.addRow(row)
        # queued packs for the GPU server (Pack for server… -> Add to pack queue)
        self.pack_queue_list = QtWidgets.QListWidget()
        self.pack_queue_list.setMaximumHeight(90)
        self.pack_queue_list.setToolTip('Packs waiting, top first: each keeps its job and pack settings as they '
                                        'were when added')
        f.addRow('Queued packs', self.pack_queue_list)
        prow = QtWidgets.QHBoxLayout()
        self.btn_pack_queue = QtWidgets.QPushButton('Run the pack queue')
        self.btn_pack_queue.setToolTip('Pack the queued scenes one after another (Stop pauses it)')
        self.btn_pack_queue.clicked.connect(self._pack_queue_start)
        prow.addWidget(self.btn_pack_queue)
        prow.addStretch(1)
        for label, slot in (('Up', self._pack_queue_up), ('Down', self._pack_queue_down),
                            ('Edit', self._pack_queue_edit), ('Remove', self._pack_queue_remove)):
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(slot)
            prow.addWidget(b)
        self.btn_pack_save = QtWidgets.QPushButton('Save to pack queue…')
        self.btn_pack_save.setToolTip('The pack being edited back in its place: the job as it is now in this window '
                                      '(window size, input, band, truth …) with its pack settings (in the dialog)')
        self.btn_pack_save.clicked.connect(self._pack_queue_save)
        self.btn_pack_cancel = QtWidgets.QPushButton('Cancel edit')
        self.btn_pack_cancel.clicked.connect(self._pack_queue_cancel)
        for b in (self.btn_pack_save, self.btn_pack_cancel):
            b.setVisible(False)
            prow.addWidget(b)
        self.pack_queue_list.itemDoubleClicked.connect(lambda *_: self._pack_queue_edit())
        self._pack_editing = None
        f.addRow(prow)
        try:
            self._pack_queue = json.loads(self.settings.value('pack_queue') or '[]')
        except (TypeError, ValueError):
            self._pack_queue = []
        self._pack_queue_on = False
        self._pack_queue_changed()

    # ── job <-> widgets ──────────────────────────────────────────────────────
    def set_job(self, job):
        j = {**DEFAULT_JOB, **job}
        self.in_path.setText(j['input_path'])
        self.ref_path.setText(j['reference_dir'])
        self.ref_copol.setText(j.get('reference_dir_copol') or '')
        self.ref_crosspol.setText(j.get('reference_dir_crosspol') or '')
        self.ref_mode.setCurrentText(j['reference_mode'] or 'auto')
        self.ref_label.setText(j['reference_label'])
        self.ref_band.setValue(int(j['reference_band']))
        self.ref_band_map.setText(', '.join(f'{k}:{v}' for k, v in (j['reference_band_map'] or {}).items()))
        self.ref_fill.setText(fmt_list(j['reference_fill_values']))
        self.ref_scale.setValue(float(j['reference_scale']))
        self.out_path.setText(j['output_dir'])
        self.tmp_path.setText(j['temp_dir'])
        self.gcp_path.setText(j['manual_gcp_csv'])
        self.truth_path.setText(j.get('truth_csv') or '')
        self.truth_radius.setValue(float(j.get('truth_radius_m') or 5000) / 1000.0)
        self.cross_top.setValue(int(j.get('cross_top_n', 10) or 0))
        self.cross_agree.setValue(int(j.get('cross_min_agree') or 0))
        self.cross_cell.setValue(float(j.get('cross_cell_km') or 25.0))
        self.cross_keep.setValue(int(j.get('cross_keep_per_cell') or 3))
        self.cross_max.setValue(int(500 if j.get('cross_max_points') is None else j['cross_max_points']))
        self.final_points.setValue(int(24 if j.get('final_points') is None else j['final_points']))
        cv = j.get('cross_cell_px')
        self.cell_px.setText('auto' if cv in (None, '') or (isinstance(cv, str) and cv.strip().lower() == 'auto')
                             else ', '.join(str(v) for v in (cv if isinstance(cv, (list, tuple)) else [cv])))
        self.interior_on.setChecked(bool(True if j.get('interior_filter') is None else j['interior_filter']))
        self.interior_edge.setValue(float(j.get('interior_edge_px') or 4.0))
        self.interior_skip.setValue(int(round(100 * float(j.get('interior_skip_share', 0.9) or 0))))
        self.channels.set_checked(list(j['channels'] or []))
        self.detector_params = {k: {p: list(v) for p, v in d.items()}
                                for k, d in (j.get('detector_params') or {}).items()}
        import automatch_presets as _P
        kt = [k for k, d in self.detector_params.items()
              if k in _P.IMCUI_KEYPOINT and d.get('api.detect_threshold') == list(_P.KT_TEST_VALUES)]
        self.kt_test.setChecked(bool(kt))          # a saved threshold test: the checkbox, not the settings
        for k in kt:
            self.detector_params[k].pop('api.detect_threshold', None)
        self._pending_detectors = (list(j['detectors']), dict(j['matchers'] or {}))
        self._apply_detector_selection()
        self._refresh_param_summaries()
        self.smnn.setText(fmt_list(j['smnn_thresholds']))
        self.weights_cache.setText(j['weights_cache_dir'])
        auto = any(str(w).strip().lower() in ('auto', 'none', '') for w in (j['window_sizes'] or ['auto']))
        self.win_auto.setChecked(auto)
        self.windows.setText(fmt_list([w for w in j['window_sizes'] if str(w).strip().lower() not in
                                       ('auto', 'none', '')]) or ('' if auto else '1024'))
        self.windows.setEnabled(not auto)
        self.nfeat.setText(fmt_list(j['num_features']))
        self.kp_test.setChecked(float(j.get('keypoint_test_per_mp') or 0) > 0)
        self.kp_density.setValue(int(j['keypoint_density']))
        self.max_feat.setValue(int(j.get('max_num_features') or 32000))
        self.gpu_win.setValue(int(j.get('gpu_window_px') or 0))
        sc = j.get('subcell_px') or []
        self.subcell.setText(fmt_list(sc if isinstance(sc, list) else [sc]))
        self.subcell_keep.setValue(int(j.get('subcell_keep') or 10))
        self.auto_bands.setValue(int(j.get('auto_bands') or 0))
        r = j.get('auto_bands_range') or []
        self.cloud_mask.setChecked(str(j.get('cloud_mask') or 'none').strip().lower()
                                   not in ('none', 'off', 'no', 'false', '0', ''))
        self.cloud_method.setValue(j.get('cloud_method') or 'auto')
        for sn, cb in self.cloud_sensor.items():
            cb.setValue(j.get(f'cloud_method_{sn}') or 'auto')
        self.cloud_bands.setText(', '.join(j.get('cloud_bands') or []))
        self.cloud_choice.setCurrentIndex(1 if str(j.get('cloud_band_choice') or 'spec') == 'quality' else 0)
        self.cloud_conf.setValue(float(j.get('cloud_min_confidence') or 0.7))
        cl = sorted(int(c) for c in (j.get('cloud_mask_classes') or [1]))
        self.cloud_what.setCurrentIndex(2 if 2 in cl else (1 if 3 in cl else 0))
        self.cloud_refine.setChecked(bool(j.get('cloud_refine', True)))
        self.cloud_from.setText(j.get('cloud_mask_from') or '')
        self.cloud_tiraux.setText(j.get('cloud_tiraux_checkpoint') or '')
        self.cloud_spectf.setText(j.get('cloud_spectf_weights') or '')
        self.auto_range.setText(f'{r[0]}-{r[1]}' if len(r) == 2 else '')
        self._update_kp_label()
        self.target_res.setText('' if j['target_resolution'] is None else f"{j['target_resolution']:g}")
        self.max_err.setValue(float(j['max_expected_error_m']) / 1000.0)
        self.max_err_truth.setChecked(bool(j.get('max_error_from_truth', True)))
        self.coarse.setCurrentText(j['coarse_method'])
        self.coarse_res.setValue(float(j['coarse_resolution_m']))
        off = j['initial_offset_m']
        self.use_init.setChecked(bool(off))
        self.init_dx.setValue(float(off[0]) if off else 0.0)
        self.init_dy.setValue(float(off[1]) if off else 0.0)
        self.margin.setValue(float(j['search_margin_m']))
        self.coarse_local.setChecked(bool(j['coarse_local']))
        self.coarse_cell.setValue(float(j['coarse_cell_km'] or 0))
        self.coarse_shared.setChecked(bool(j.get('coarse_shared', True)))
        self.coarse_dets.setText(', '.join(j.get('coarse_detectors') or []))
        for m, cb in self.ransac_boxes.items():
            cb.setChecked(m in [str(x) for x in j['ransac_methods']])
        self.ransac_px.setText(fmt_list(j['ransac_thresholds_px']))
        self.ransac_conf.setText(fmt_list(j['ransac_confidences']))
        self.cons_tol.setValue(float(j['consensus_tolerance_px']))
        self.cons_bin.setValue(float(j['consensus_mode_bin_px']))
        self.min_inl.setValue(int(j['min_inliers_per_chip']))
        self.min_chips.setValue(int(j['min_surviving_chips']))
        self.cons_model.setCurrentText(j['consensus_model'])
        self.cons_surface.setCurrentText(j['consensus_surface'])
        self.rival_pts.setValue(int(j['rival_max_points_per_chip']))
        self.device.setValue(j['device'])
        self.min_gpu.setValue(float(j['min_gpu_free_gb']))
        self.min_area.setValue(float(j['min_area_km2']))
        self.min_valid.setValue(float(j['min_valid_fraction']))
        sp = list(j.get('stretch_percentiles') or [1, 99])
        self.stretch_lo.setValue(float(sp[0]))
        self.stretch_hi.setValue(float(sp[1]))
        self.stretch_mode.setCurrentIndex(1 if str(j.get('stretch_mode') or '') == 'clahe' else 0)
        self.window_prep.setCurrentIndex(max(0, self.window_prep.findData(str(j.get('window_prep') or 'auto'))))
        self.amp.setChecked(bool(j['use_amp']))
        self.resume.setChecked(bool(j['resume']))
        self.save_imgs.setChecked(bool(j['save_match_images']))
        self.debug.setChecked(bool(j['debug']))

    def _auto_range(self) -> list:
        t = self.auto_range.text().strip()
        if not t:
            return []
        m = re.fullmatch(r'\s*(\d+)\s*[-:,]\s*(\d+)\s*', t)
        if not m or int(m.group(1)) < 1 or int(m.group(2)) < int(m.group(1)):
            raise ValueError(f'Auto bands range {t!r}: give first-last, e.g. 1-70.')
        return [int(m.group(1)), int(m.group(2))]

    def get_job(self):
        """Widgets -> job dict. Raises ValueError with a readable message."""
        dets, matchers = self._selected_detectors()
        if not dets:
            raise ValueError('Select at least one detector (Detectors & matchers tab).')
        methods = [m for m, cb in self.ransac_boxes.items() if cb.isChecked()]
        if not methods:
            raise ValueError('Select at least one RANSAC estimator.')
        tr = self.target_res.text().strip()
        job = dict(DEFAULT_JOB)
        job.update({
            'input_path': self.in_path.text(),
            'channels': self.channels.checked(),
            'reference_dir': self.ref_path.text(),
            'reference_dir_copol': self.ref_copol.text(),
            'reference_dir_crosspol': self.ref_crosspol.text(),
            'reference_label': self.ref_label.text().strip(),
            'reference_mode': self.ref_mode.currentText(),
            'reference_band': self.ref_band.value(),
            'reference_band_map': parse_band_map(self.ref_band_map.text()),
            'reference_fill_values': parse_float_list(self.ref_fill.text(), 'fill values'),
            'reference_scale': self.ref_scale.value(),
            'output_dir': self.out_path.text(),
            'temp_dir': self.tmp_path.text(),
            'temp_per_product': bool(self.tmp_path.text().strip()),
            'manual_gcp_csv': self.gcp_path.text(),
            'truth_csv': self.truth_file(),
            'truth_radius_m': self.truth_radius.value() * 1000.0,
            'cross_top_n': self.cross_top.value(),
            'cross_min_agree': self.cross_agree.value(),
            'cross_cell_km': self.cross_cell.value(),
            'cross_keep_per_cell': self.cross_keep.value(),
            'cross_max_points': self.cross_max.value(),
            'final_points': self.final_points.value(),
            'cross_cell_px': ('auto' if self.cell_px.text().strip().lower() == 'auto'
                              else parse_int_list(self.cell_px.text(), 'agreement cells') or [0]),
            'interior_filter': self.interior_on.isChecked(),
            'interior_edge_px': self.interior_edge.value(),
            'interior_skip_share': round(self.interior_skip.value() / 100.0, 2),
            'detectors': dets,
            'matchers': matchers,
            'detector_params': self._test_params(dets),
            'smnn_thresholds': parse_float_list(self.smnn.text(), 'SMNN thresholds'),
            'weights_cache_dir': self.weights_cache.text(),
            'window_sizes': ['auto'] if self.win_auto.isChecked() else parse_int_list(self.windows.text(),
                                                                                      'window sizes'),
            'num_features': parse_int_list(self.nfeat.text(), 'keypoints', allow_auto=True) or [None],
            'keypoint_test_per_mp': 5000 if self.kp_test.isChecked() else 0,
            'keypoint_density': self.kp_density.value(),
            'max_num_features': self.max_feat.value(),
            'gpu_window_px': self.gpu_win.value(),
            'subcell_px': parse_int_list(self.subcell.text(), 'sub-cells') or [],
            'subcell_keep': self.subcell_keep.value(),
            'auto_bands': self.auto_bands.value(),
            'auto_bands_range': self._auto_range(),
            'cloud_mask': 'on' if self.cloud_mask.isChecked() else 'none',
            'cloud_method': self.cloud_method.value(),
            **self.sensor_methods(),
            'cloud_bands': [t for t in re.split(r'[,;\s]+', self.cloud_bands.text().strip()) if t],
            'cloud_mask_from': self.cloud_from.text(),
            'cloud_tiraux_checkpoint': self.cloud_tiraux.text(),
            'cloud_spectf_weights': self.cloud_spectf.text(),
            'cloud_band_choice': 'quality' if self.cloud_choice.currentIndex() == 1 else 'spec',
            'cloud_min_confidence': round(self.cloud_conf.value(), 2),
            'cloud_mask_classes': [[1], [1, 3], [1, 2, 3]][self.cloud_what.currentIndex()],
            'cloud_refine': self.cloud_refine.isChecked(),
            'target_resolution': float(tr) if tr else None,
            'max_expected_error_m': self.max_err.value() * 1000.0,
            'max_error_from_truth': self.max_err_truth.isChecked(),
            'coarse_method': self.coarse.currentText(),
            'coarse_resolution_m': self.coarse_res.value(),
            'initial_offset_m': [self.init_dx.value(), self.init_dy.value()] if self.use_init.isChecked() else None,
            'search_margin_m': self.margin.value(),
            'coarse_local': self.coarse_local.isChecked(),
            'coarse_cell_km': self.coarse_cell.value(),
            'coarse_shared': self.coarse_shared.isChecked(),
            'coarse_detectors': [t for t in re.split(r'[,\s]+', self.coarse_dets.text().strip()) if t],
            'ransac_methods': methods,
            'ransac_thresholds_px': parse_float_list(self.ransac_px.text(), 'RANSAC thresholds'),
            'ransac_thresholds_m': [],
            'ransac_confidences': parse_float_list(self.ransac_conf.text(), 'RANSAC confidences'),
            'consensus_tolerance_px': self.cons_tol.value(),
            'consensus_mode_bin_px': self.cons_bin.value(),
            'min_inliers_per_chip': self.min_inl.value(),
            'min_surviving_chips': self.min_chips.value(),
            'consensus_model': self.cons_model.currentText(),
            'consensus_surface': self.cons_surface.currentText(),
            'rival_max_points_per_chip': self.rival_pts.value(),
            'device': self.device.value(),
            'min_gpu_free_gb': self.min_gpu.value(),
            'min_area_km2': self.min_area.value(),
            'min_valid_fraction': self.min_valid.value(),
            'stretch_percentiles': [self.stretch_lo.value(), self.stretch_hi.value()],
            'stretch_mode': 'clahe' if self.stretch_mode.currentIndex() == 1 else 'percentile',
            'window_prep': self.window_prep.currentData() or 'auto',
            'use_amp': self.amp.isChecked(),
            'resume': self.resume.isChecked(),
            'save_match_images': self.save_imgs.isChecked(),
            'debug': self.debug.isChecked(),
        })
        if not job['window_sizes']:
            raise ValueError('Give at least one window size.')
        return job

    # ── channels ─────────────────────────────────────────────────────────────
    # ── detectors ────────────────────────────────────────────────────────────
    def _test_params(self, dets) -> dict:
        """The detector settings, with the threshold test's keypoint thresholds for the ticked imcui
        keypoint methods when it is on (their other settings kept)."""
        out = {k: v for k, v in self.detector_params.items() if v}
        if getattr(self, 'kt_test', None) is not None and self.kt_test.isChecked():
            import automatch_presets as _P
            for d in dets:
                if d in _P.KT_TEST_METHODS:
                    out[d] = dict(out.get(d) or {}, **{'api.detect_threshold': list(_P.KT_TEST_VALUES)})
        return out

    def select_detector_speeds(self, speeds, good_only: bool) -> None:
        """Tick the detectors of any combination of speed groups (detector_set),
        the groups re-read from the uploaded logs first."""
        DETECTOR_GROUPS['_chosen'] = detector_set(speeds, good_only)
        self.select_detector_group('_chosen')
        self.lbl_status.setText(f"{len(DETECTOR_GROUPS['_chosen'])} detector(s) of {' + '.join(speeds) or 'no group'}"
                                + (' that ranked well' if good_only else '') + f' ticked (where offered); speeds: {SPEED_SOURCE}')

    def select_detector_group(self, key: str) -> None:
        """Tick a group of detectors (DETECTOR_GROUPS) in the table; the others
        are unticked unless 'add to the ticked ones'."""
        add = self.group_add.isChecked() and key not in ('all', 'none')
        want = DETECTOR_GROUPS.get(key)
        n = 0
        for r in range(self.det_table.rowCount()):
            if not self._selectable(r):
                continue
            item = self.det_table.item(r, 0)
            name = item.text()
            on = (key == 'all') or (want is not None and name in want)
            if on:
                item.setCheckState(CHECKED)
                n += 1
            elif not add:
                item.setCheckState(UNCHECKED)
        self.lbl_status.setText(f'{n} detector(s) of the group "{key}" ticked' + (' (added)' if add else ''))

    def _selectable(self, r):
        """False for the greyed catalogue rows that are not offered."""
        item = self.det_table.item(r, 0)
        return item is not None and bool(item.flags() & USER_CHECKABLE)

    def _selected_detectors(self):
        dets, matchers = [], {}
        for r in range(self.det_table.rowCount()):
            if not self._selectable(r):
                continue
            name = self.det_table.item(r, 0).text()
            if self.det_table.item(r, 0).checkState() != CHECKED:
                continue
            dets.append(name)
            box = self.det_table.cellWidget(r, 2)
            all_m = [cb.text() for cb in box.findChildren(QtWidgets.QCheckBox)]
            on = [cb.text() for cb in box.findChildren(QtWidgets.QCheckBox) if cb.isChecked()]
            if not on:
                raise ValueError(f'{name}: check at least one matcher.')
            if set(on) != set(self.detector_defaults.get(name, all_m)):
                matchers[name] = on
        return dets, matchers

    def _fill_detector_table(self, info, not_offered=()):
        self.detector_info = info
        self.det_table.setRowCount(0)
        for d in info:
            r = self.det_table.rowCount()
            self.det_table.insertRow(r)
            it = QtWidgets.QTableWidgetItem(d['name'])
            it.setFlags(USER_CHECKABLE | ITEM_ENABLED)
            it.setCheckState(UNCHECKED)
            self.det_table.setItem(r, 0, it)
            self.det_table.setItem(r, 1, QtWidgets.QTableWidgetItem(d['source']))
            box = QtWidgets.QWidget()
            hl = QtWidgets.QHBoxLayout(box)
            hl.setContentsMargins(4, 0, 4, 0)
            defaults = d.get('default_matchers', d['matchers'])
            self.detector_defaults[d['name']] = list(defaults)
            for m in d['matchers']:
                cb = QtWidgets.QCheckBox(m)
                cb.setChecked(m in defaults)
                if m not in defaults:
                    cb.setToolTip('optional kornia matcher: runs only when ticked')
                hl.addWidget(cb)
            hl.addStretch(1)
            self.det_table.setCellWidget(r, 2, box)
            self.detector_specs[d['name']] = d.get('params') or []
            pbox = QtWidgets.QWidget()
            pl = QtWidgets.QHBoxLayout(pbox)
            pl.setContentsMargins(4, 0, 4, 0)
            btn = QtWidgets.QPushButton('Configure…')
            btn.setEnabled(bool(self.detector_specs[d['name']]))
            btn.clicked.connect(lambda _=False, n=d['name']: self.open_param_dialog(n))
            pl.addWidget(btn)
            summary = QtWidgets.QLabel('')
            summary.setObjectName('summary')
            pl.addWidget(summary, 1)
            self.det_table.setCellWidget(r, 3, pbox)
            self.det_table.setItem(r, 4, QtWidgets.QTableWidgetItem(''))
        # the rest of the catalogue: shown, greyed, with the reason
        for row in not_offered:
            r = self.det_table.rowCount()
            self.det_table.insertRow(r)
            it = QtWidgets.QTableWidgetItem(f"imw-{row['tag']}")
            it.setFlags(Qt.ItemFlag.NoItemFlags if QT_API != 'PyQt5' else Qt.NoItemFlags)
            it.setToolTip(row['reason'])
            self.det_table.setItem(r, 0, it)
            src = QtWidgets.QTableWidgetItem('imcui — not offered')
            src.setFlags(Qt.ItemFlag.NoItemFlags if QT_API != 'PyQt5' else Qt.NoItemFlags)
            self.det_table.setItem(r, 1, src)
            use = QtWidgets.QLabel(f"use kornia {row['use']}" if row.get('use') else '—')
            use.setEnabled(False)
            self.det_table.setCellWidget(r, 2, use)
            why = QtWidgets.QLabel(row['reason'])
            why.setEnabled(False)
            why.setToolTip(row['reason'])
            self.det_table.setCellWidget(r, 3, why)
        self.det_table.resizeColumnsToContents()
        self._apply_detector_selection()
        self._refresh_param_summaries()

    def _apply_detector_selection(self):
        dets, matchers = getattr(self, '_pending_detectors', ([], {}))
        # older job files name the DISK weights as detectors
        legacy = {'disk_depth': 'depth', 'disk_epipolar': 'epipolar'}
        want = set()
        for d in dets:
            if d in legacy:
                want.add('disk')
                ck = self.detector_params.setdefault('disk', {}).setdefault('checkpoint', [])
                if legacy[d] not in ck:
                    ck.append(legacy[d])
            else:
                want.add(d)
        for r in range(self.det_table.rowCount()):
            if not self._selectable(r):
                continue
            name = self.det_table.item(r, 0).text()
            self.det_table.item(r, 0).setCheckState(CHECKED if name in want else UNCHECKED)
            if name in matchers:
                for cb in self.det_table.cellWidget(r, 2).findChildren(QtWidgets.QCheckBox):
                    cb.setChecked(cb.text() in matchers[name])

    # ── detector parameters ──────────────────────────────────────────────────
    def _row_of(self, name):
        for r in range(self.det_table.rowCount()):
            if self.det_table.item(r, 0).text() == name:
                return r
        return None

    def _param_summary(self, name):
        specs = self.detector_specs.get(name) or []
        if not specs:
            return ''
        chosen = prune_params(specs, self.detector_params.get(name) or {})
        if not chosen:
            return 'defaults'
        full = {sp['name']: chosen.get(sp['name'], [sp['default']]) for sp in specs}
        n, passes = count_variants(specs, full)
        labels = {sp['name']: (sp.get('label') or sp['name']) for sp in specs}
        text = '; '.join(f"{labels[k]}: {', '.join(fmt_value(v) for v in vals)}"
                         for k, vals in chosen.items())
        extra = f' → {n} variants' if n > 1 else ''
        extra += ''.join(f', {v} {k} passes' for k, v in passes.items() if v > 1)
        return text + extra

    def _refresh_param_summaries(self):
        for name in self.detector_specs:
            r = self._row_of(name)
            if r is None:
                continue
            lbl = self.det_table.cellWidget(r, 3).findChild(QtWidgets.QLabel, 'summary')
            lbl.setText(self._param_summary(name))
        self.det_table.resizeColumnToContents(3)

    def open_param_dialog(self, name, run=True):
        """Open the parameter dialog of one detector. run=False returns the
        dialog without showing it (tests drive it directly)."""
        specs = self.detector_specs.get(name) or []
        current = {sp['name']: (self.detector_params.get(name) or {}).get(sp['name'], [sp['default']])
                   for sp in specs}
        dlg = ParamDialog(name, specs, current, self)
        dlg.accepted.connect(lambda: self._store_params(name, dlg))
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def _store_params(self, name, dlg):
        chosen = prune_params(dlg.specs, dlg.values())
        if chosen:
            self.detector_params[name] = chosen
        else:
            self.detector_params.pop(name, None)
        self._refresh_param_summaries()

    def refresh_detectors(self):
        try:
            self._pending_detectors = self._selected_detectors() if self.det_table.rowCount() else \
                self._pending_detectors
        except ValueError:
            pass
        args = ['detectors']
        if self.weights_cache.text():
            args += ['--weights-cache', self.weights_cache.text()]
        self._start(args, 'detectors')

    # ── subprocess plumbing ──────────────────────────────────────────────────
    def _start(self, args, kind):
        if self.proc is not None and self.proc.state() == PROC_NOT_RUNNING:
            self.proc = None
        if self.proc is not None:
            if kind in ('detectors', 'inspect', 'weights'):
                self._queue = [q for q in self._queue if q[1] != kind] + [(args, kind)]
                self.lbl_status.setText(f'{kind}: queued until {self.proc_kind} finishes')
                return True
            QtWidgets.QMessageBox.information(self, 'Busy', f'Busy ({self.proc_kind}); try again when it finishes.')
            return False
        self.proc = QtCore.QProcess(self)
        self.proc.setProcessChannelMode(MERGED)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert('PYTHONUNBUFFERED', '1')
        env.insert('PYTHONIOENCODING', 'utf-8')
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self._read_output)
        self.proc.finished.connect(self._finished)
        self.proc_kind = kind
        self.proc_buffer = ''
        self._events = []
        self.proc.start(sys.executable, [JOB_SCRIPT] + args)
        busy = kind in ('run', 'preflight', 'pack', 'bench', 'cloud', 'cloudsweep', 'report', 'target', 'filter',
                        'neighbours')
        self.btn_run.setEnabled(not busy)
        self.btn_preflight.setEnabled(not busy)
        self.btn_stop.setEnabled(kind in ('run', 'pack', 'bench', 'cloud', 'cloudsweep', 'report', 'target', 'filter',
                                          'neighbours'))
        self.lbl_status.setText(f'{kind} …')
        return True

    def _read_output(self):
        data = bytes(self.proc.readAllStandardOutput()).decode('utf-8', 'replace')
        self.proc_buffer += data.replace('\r', '\n')
        lines = self.proc_buffer.split('\n')
        self.proc_buffer = lines.pop()
        for line in lines:
            if line.startswith(PROGRESS_PREFIX):
                try:
                    ev = json.loads(line[len(PROGRESS_PREFIX):])
                except ValueError:
                    continue
                self._events.append(ev)
                self._on_event(ev)
            elif line.strip():
                self.log.appendPlainText(line)
                if self.proc_kind == 'pack':
                    self._pack_lines.append(line)
                    m = re.match(r'\[pack\] \((\d+)/(\d+)\) (.*)', line)
                    if m:
                        self.bar_step.setMaximum(int(m.group(2)))
                        self.bar_step.setValue(int(m.group(1)) - (0 if ' done' in line or 'already' in line else 1))
                        self.bar_step.setFormat('copying  %v/%m')
                    if line.startswith('[pack]'):
                        self.lbl_status.setText(line[:160])

    def _finished(self, code, _status=None):
        if self.proc_buffer.strip():
            self.log.appendPlainText(self.proc_buffer)
        kind, events = self.proc_kind, list(self._events)
        self.proc = None
        if kind == 'run':
            self._running_output = ''
        if self._queue:
            QtCore.QTimer.singleShot(0, lambda: self._start(*self._queue.pop(0)))
        QtCore.QTimer.singleShot(0, self._pack_next)
        QtCore.QTimer.singleShot(0, self._maybe_start_queued)
        self.btn_run.setEnabled(True)
        self.btn_preflight.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if kind == 'detectors':
            ev = next((e for e in events if e.get('event') == 'detectors'), None)
            if ev:
                imw = ev.get('imcui') or {}
                not_offered = imw.get('not_offered') or [
                    {'tag': t, 'reason': why, 'use': ''} for t, why in imw.get('skipped', [])]
                self._fill_detector_table(ev['detectors'], not_offered)
                txt = imw.get('error') or (f"imcui: {len(imw.get('registered', []))} detector(s) offered")
                n_k = sum(1 for r in not_offered if r.get('kind', 'kornia') == 'kornia')
                n_u = len(not_offered) - n_k
                if n_k:
                    txt += f'; {n_k} not offered because kornia provides them'
                if n_u:
                    txt += f'; {n_u} not in the installed imcui'
                self.lbl_imcui.setText(txt)
                self.lbl_status.setText('Detector list updated.')
            else:
                self.lbl_status.setText('Could not list detectors — see Log.')
        elif kind == 'inspect':
            ev = next((e for e in events if e.get('event') == 'inspect'), None)
            if ev:
                self.channels.set_names(ev['channels'])
                res = ev.get('native_res')
                self.lbl_input.setText(
                    f"{ev['kind']} · {ev['name']} · {len(ev['channels'])} channel(s) · "
                    f"working CRS {ev['working_crs']}" + (f' · {res:g} m' if res else ''))
                self.lbl_status.setText('Input inspected.')
            else:
                self.lbl_status.setText('Input could not be read — see Log.')
        elif kind == 'preflight':
            ev = next((e for e in events if e.get('event') == 'preflight'), None)
            self._show_preflight(ev)
        elif kind == 'pack':
            self._pack_finished(code)
        elif kind == 'truthcheck':
            self.lbl_status.setText('Compared with truth: each job\'s TRUTH_RANKING, REPORT/, DETECTOR_PLOTS/ (and its '
                                    'final points, when redone); point files: TRUTH_CHECK_FILES.png beside the first '
                                    '— see Log.' if code == 0 else 'Compare with truth: not done — see Log.')
            dlg = getattr(self, '_last_truthcheck_dialog', None)
            pf = dlg.files() if dlg is not None else []
            png = os.path.join(os.path.dirname(pf[0]), 'TRUTH_CHECK_FILES.png') if pf else ''
            if code == 0 and png and os.path.exists(png):
                self._open_path(png)
        elif kind == 'filter':
            fdlg = getattr(self, '_last_filter_dialog', None)
            sub = fdlg.out_folder() if fdlg is not None else 'FILTERED'
            self.lbl_status.setText(f'Filter done: each job\'s {sub}/ (RIVAL_FINAL, REPORT); all jobs side by side '
                                    f'in {sub}_ALL.csv and {sub}_LEVELS_ALL.csv — see Log.'
                                    if code == 0 else 'Filter: not done — see Log.')
        elif kind == 'neighbours':
            ndlg = getattr(self, '_last_neighbour_dialog', None)
            src = ndlg.from_folder() if ndlg is not None else 'auto'
            where = {'auto': 'UNFILTERED/ (else the job folder)', '.': 'folder'}.get(src, src + '/')
            self.lbl_status.setText(f"Neighbour filter done: each job's {where} (..._nb.csv, NEIGHBOUR_LEVELS.csv); all "
                                    f"jobs before / after in NEIGHBOUR_ALL.csv — see Log."
                                    if code == 0 else 'Neighbour filter: not done — see Log.')
        elif kind == 'target':
            self.lbl_status.setText('Targeting done — see Log (TARGET_*.csv / .png / shapefiles'
                                    + (f' in {self._target_out}' if getattr(self, '_target_out', '') else '') + ')'
                                    if code == 0 else 'Targeting: not computed — see Log.')
            if code == 0 and getattr(self, '_target_out', ''):
                self._open_path(self._target_out)
        elif kind == 'report':
            rd = os.path.join(getattr(self, '_report_dir', ''), 'REPORT')
            if code == 0 and os.path.isdir(rd):
                self.lbl_status.setText(f'Report written in {rd} (shapefiles, look-vector plots, REPORT_STATS.csv)')
                self._open_path(rd)
            else:
                self.lbl_status.setText('Report: no RIVAL file found — see Log.')
        elif kind == 'bench':
            folder = getattr(self, '_bench_dir', '')
            if code == 0 and os.path.exists(os.path.join(folder, 'BENCH_JOBS.csv')):
                dlg = BenchResultDialog(folder, self)
                dlg.show()
                self._last_bench_dialog = dlg
                self.lbl_status.setText(f'Benchmark written in {folder}')
            else:
                self.lbl_status.setText('Benchmark found no finished job — see Log.')
        elif kind == 'cloud':
            folder = getattr(self, '_cloud_dir', '')
            if code == 0 and os.path.exists(os.path.join(folder, 'CLOUD_TEST_ALL.csv')):
                dlg = CloudResultDialog(folder, self)
                dlg.show()
                self._last_cloud_dialog = dlg
                self.lbl_status.setText(f'Cloud test written in {folder}')
            else:
                self.lbl_status.setText('Cloud test failed — see Log.')
        elif kind == 'cloudsweep':
            import glob as _glob
            parent = getattr(self, '_sweep_dir', '')
            made = sorted(p for p in _glob.glob(os.path.join(parent, '*_sweep*'))
                          if os.path.exists(os.path.join(p, 'CLOUD_SWEEP_SUMMARY.csv')))
            if code == 0 and made:
                dlg = CloudSweepResultDialog(max(made, key=os.path.getmtime), self)
                dlg.show()
                self._last_sweep_dialog = dlg
                self.lbl_status.setText(f'Cloud sweep written in {made[-1]}')
            else:
                self.lbl_status.setText('Cloud sweep failed — see Log.')
        elif kind == 'weights':
            tmp_job = getattr(self, '_weights_job_file', None)
            if tmp_job:
                try:
                    os.remove(tmp_job)
                except OSError:
                    pass
                self._weights_job_file = None
            ev = next((e for e in events if e.get('event') == 'weights'), None)
            if ev:
                self._show_weights(ev)
            else:
                self.lbl_status.setText('Weights check did not complete — see Log.')
        elif kind == 'run':
            done = next((e for e in events if e.get('event') == 'done'), None)
            if done:
                self.lbl_status.setText(f"Done in {done.get('minutes')} min. Best: "
                                        + ', '.join(f'{k}: {os.path.basename(v)}' for k, v in done['best'].items()))
                self.bar_sweep.setValue(self.bar_sweep.maximum())
                self._done_box = show_job_done(self, self.out_path.text(), done.get('minutes'))
            else:
                failed = next((e for e in events if e.get('event') == 'failed'), None)
                msg = '; '.join(failed['errors']) if failed else f'exit code {code} — see Log'
                self.lbl_status.setText(f'Run stopped: {msg}')

    def _on_event(self, ev):
        kind = ev.get('event')
        if kind == 'job':
            self.bar_sweep.setMaximum(max(1, len(ev.get('sweep', []))))
            self.bar_sweep.setValue(0)
            gpus = [g for g in (ev.get('gpus') or [])][:2]
            self._det_done = 0
            self._det_total = len(ev.get('detectors') or []) * max(1, len(ev.get('sweep') or [])) * max(
                1, len(ev.get('channels') or []))
            self.bar_sweep.setFormat(f'sweep %v / %m   detectors 0 / {self._det_total}')
            self._gpu_bars = {g: b for g, b in zip(gpus, (self.bar_step, self.bar_step2))}
            self.bar_step2.setVisible(len(gpus) > 1)
            for g, b in self._gpu_bars.items():
                b.setValue(0)
                b.setFormat(f'GPU {g}: waiting')
        elif kind == 'sweep':
            if ev.get('gpu') is None:          # a GPU worker's own sweep counts are shown on its bar
                self.bar_sweep.setValue(ev['done'])
                self.lbl_status.setText(f"Sweep point {ev['point']}")
        elif kind in ('window', 'preprocess', 'h5_read', 'coarse') and ev.get('total'):
            bar = self._bar_for(ev)
            bar.setMaximum(int(ev['total']))
            bar.setValue(int(ev['done']))
            label = ev.get('matcher') or (f"coarse offsets: {ev.get('detector', '')}" if kind == 'coarse' else kind)
            gpu = f"GPU {ev['gpu']}: " if ev.get('gpu') is not None else ''
            if kind == 'window' and ev.get('detector'):
                label = f"{ev['detector']} {label}"
            if kind == 'window' and ev.get('pairs'):
                label += f"  pair {ev.get('pair_no')}/{ev['pairs']}, window"
            elif kind == 'window' and ev.get('pair') is not None:
                label += f"  pair {ev['pair']}, window"
            bar.setFormat(f'{gpu}{label}  %v/%m')
        elif kind == 'stage':
            gpu = f"GPU {ev['gpu']}: " if ev.get('gpu') is not None else ''
            self.lbl_status.setText(f"{gpu}{ev.get('channel', '')}: {ev['stage']} "
                                    f"{ev.get('detector', '')} {ev.get('pair', '')}".strip())
        elif kind == 'detector':
            gpu = f"GPU {ev['gpu']}: " if ev.get('gpu') is not None else ''
            self.lbl_status.setText(f"{gpu}{ev['channel']}: running {ev['detector']}")
            if ev.get('gpu') is not None:
                bar = self._bar_for(ev)
                bar.setValue(0)
                bar.setFormat(f"{gpu}{ev['detector']}: starting")
        elif kind == 'detector_done':
            self._det_done += 1
            self.bar_sweep.setFormat(f'sweep %v / %m   detectors {self._det_done} / {self._det_total}')
        elif kind == 'result':
            self._add_result(ev)
        elif kind == 'truth_result':
            self._set_truth_cell(ev)
        elif kind == 'truth':
            self._show_truth(ev)
        elif kind == 'weights_progress':
            self.bar_step.setMaximum(int(ev['total']))
            self.bar_step.setValue(int(ev['done']))
            self.bar_step.setFormat(f"weights: {ev['detector']}  %v/%m")

    def _bar_for(self, ev):
        """The progress bar of the GPU an event comes from: in a two-GPU run
        one bar each (under the sweep bar), else the one step bar."""
        g = ev.get('gpu')
        if g is None or not self._gpu_bars:
            return self.bar_step
        if g not in self._gpu_bars and len(self._gpu_bars) < 2:
            self._gpu_bars[g] = self.bar_step2
            self.bar_step2.setVisible(True)
        return self._gpu_bars.get(g, self.bar_step)

    def _add_result(self, ev):
        r = self.results.rowCount()
        self.results.insertRow(r)
        for c, key in enumerate(RESULT_COLS):
            v = ev.get(key)
            if isinstance(v, float):
                v = f'{v:.2f}'
            self.results.setItem(r, c, QtWidgets.QTableWidgetItem('' if v is None else str(v)))
        if ev.get('error'):
            self.results.item(r, 3).setToolTip(ev['error'])
        self.results.resizeColumnsToContents()

    def _set_truth_cell(self, ev):
        c = RESULT_COLS.index('truth_rmse_m')
        for r in range(self.results.rowCount()):
            vals = [self.results.item(r, RESULT_COLS.index(k)) for k in ('sweep', 'channel', 'detector')]
            if [v.text() if v else '' for v in vals] == [str(ev.get(k)) for k in ('sweep', 'channel', 'detector')]:
                v = ev.get('truth_rmse_m')
                it = QtWidgets.QTableWidgetItem('' if v is None else f'{v:.1f}')
                it.setToolTip(f"RMSE against the ground truth at {ev.get('truth_reached')} point(s)")
                self.results.setItem(r, c, it)
        self.results.resizeColumnsToContents()

    def _show_truth(self, ev):
        top = ev.get('top') or []
        if not top:
            self.lbl_status.setText('Ground truth: no configuration could be scored — see Log.')
            return
        dlg = TruthDialog(ev, self)
        dlg.show()
        self._last_truth_dialog = dlg
        b = top[0]
        rmse = b.get('truth_rmse_m')
        self.lbl_status.setText(f"Best vs ground truth: {b.get('detector')} + {b.get('matcher_family')} "
                                f"({b.get('best_matcher_setting')} {b.get('ransac')}), RMSE "
                                + ('-' if rmse is None else f'{rmse:.1f} m')
                                + f" at {b.get('truth_reached')}/{b.get('truth_total')} truth points")

    def _open_result(self, row, _col):
        item = self.results.item(row, RESULT_COLS.index('rival_csv'))
        path = item.text() if item else ''
        self._open_path(os.path.dirname(path) if path else self.out_path.text())

    def _show_preflight(self, ev):
        if not ev:
            self.lbl_status.setText('Preflight did not complete — see Log.')
            return
        info = ev.get('info', {})
        lines = []
        if ev['errors']:
            lines += ['ERRORS:'] + [f'  • {e}' for e in ev['errors']] + ['']
        if ev['warnings']:
            lines += ['Warnings:'] + [f'  • {w}' for w in ev['warnings']] + ['']
        refs = info.get('references', {})
        if refs:
            lines.append(f"References: {refs.get('n_footprints')} footprint(s) of "
                         f"{refs.get('n_rasters')} raster(s), mode {refs.get('mode')}")
        if 'candidate_references' in info:
            c = info['candidate_references']
            lines.append(f"Within the search buffer: {len(c)} — {', '.join(c[:8])}{' …' if len(c) > 8 else ''}")
        if 'working_resolution_m' in info:
            lines.append(f"Working resolution: {info['working_resolution_m']} m")
        if info.get('runs'):
            parts = ', '.join(f"{r['detector']}: {r['variants']} variant(s), {r['passes']} pass(es)"
                              for r in info['runs'])
            lines.append(f"Matching passes in total: {info.get('matching_passes')} ({parts}), "
                         f"each filtered with {info.get('ransac_sets_per_pass')} RANSAC setting(s)")
        if 'gpu' in info:
            lines.append(f"GPU: {info['gpu']}")
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle('Preflight ' + ('FAILED' if ev['errors'] else 'OK'))
        box.setText('\n'.join(lines) or 'All checks passed.')
        box.show()
        self.lbl_status.setText('Preflight: ' + (f"{len(ev['errors'])} error(s)" if ev['errors'] else 'OK'))
        self._last_preflight_box = box

    # ── actions ──────────────────────────────────────────────────────────────
    def _write_job(self):
        try:
            job = self.get_job()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Job', str(e))
            return None
        if not job['output_dir']:
            QtWidgets.QMessageBox.warning(self, 'Job', 'Choose an output folder.')
            return None
        os.makedirs(job['output_dir'], exist_ok=True)
        path = os.path.join(job['output_dir'], 'job_gui.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(job, f, indent=2)
        self.settings.setValue('last_job', json.dumps(job))
        return path

    def inspect_input(self):
        if not self.in_path.text():
            QtWidgets.QMessageBox.warning(self, 'Input', 'Choose an input image first.')
            return
        self._start(['inspect', self.in_path.text()], 'inspect')

    def preflight(self):
        path = self._write_job()
        if path:
            self._start(['preflight', path], 'preflight')

    def _update_kp_label(self, *_):
        """Keypoints each window size gets with 'auto', as the run computes them."""
        try:
            sizes = parse_int_list(self.windows.text(), 'window sizes')
        except ValueError:
            self.lbl_kp.setText('')
            return
        dens, cap = self.kp_density.value(), self.max_feat.value()
        parts = []
        for w in sizes:
            want = int(dens * w * w / 1e6)
            n = max(1000, min(want, cap))
            parts.append(f'{w} px: {n:,}' + (f' (capped; {want:,} at this density)' if want > cap else ''))
        self.lbl_kp.setText('auto gives ' + ' · '.join(parts) if parts else '')

    def collect_dialog(self, *_, run=True):
        """Copy finished jobs' upload files, named by job; run=False returns it unshown (tests)."""
        dlg = CollectDialog(self.settings, self)
        dlg.accepted.connect(lambda: self._start_simple(dlg.args(), 'collect'))
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def filter_dialog(self, *_, run=True):
        """Filter finished jobs' points (cloud, featureless interiors); run=False returns it unshown (tests)."""
        dlg = FilterDialog(self.settings, self)
        dlg.accepted.connect(lambda: self._start_simple(dlg.args(), 'filter'))
        if run:
            dlg.show()
            self._last_filter_dialog = dlg
        return dlg

    def neighbour_dialog(self, *_, run=True):
        """The neighbour filter on finished jobs' point sets; run=False returns it unshown (tests)."""
        dlg = NeighbourDialog(self.settings, self)
        dlg.accepted.connect(lambda: self._start_simple(dlg.args(), 'neighbours'))
        if run:
            dlg.show()
            self._last_neighbour_dialog = dlg
        return dlg

    def truthcheck_dialog(self, *_, run=True):
        """Finished jobs against their truth files, nothing matched again; run=False returns it unshown (tests)."""
        dlg = TruthCheckDialog(self.settings, self)
        dlg.accepted.connect(lambda: self._start_simple(dlg.args(), 'truthcheck'))
        if run:
            dlg.show()
            self._last_truthcheck_dialog = dlg
        return dlg

    def _start_simple(self, args, kind):
        self.log.appendPlainText('--- ' + ' '.join(args))
        self._start(args, kind)

    def truth_file(self) -> str:
        """The ground truth: the CSV chosen, else the input's own in the truth folder ('' when none)."""
        if self.truth_path.text().strip():
            return self.truth_path.text().strip()
        folder = self.truth_folder.text().strip()
        self.settings.setValue('truth_folder', folder)
        if not (folder and self.in_path.text().strip()):
            return ''
        import automatch_truthcheck as TC
        try:
            bands = self.channels.checked()
        except Exception:
            bands = []
        return TC.find_truth(folder, self.in_path.text().strip(), bands,
                             (self.out_path.text().strip(),))   # also by the output folder's name (request ID)

    def show_truth_found(self, *_):
        if self.truth_path.text().strip() or not self.truth_folder.text().strip():
            self.truth_found.setText('')
            return
        t = self.truth_file()
        if t:
            self.truth_found.setText(f'truth from the folder: {t}')
            return
        import automatch_truthcheck as TC
        near = TC.near_truth(self.truth_folder.text().strip(), self.in_path.text().strip())
        self.truth_found.setText('no truth file for this input in the truth folder'
                                 + (f' (closest: {", ".join(near)})' if near else ''))

    def train_tool_path(self) -> str:
        """gcp_train's window (gcp_train_gui.py): the one chosen before, else beside
        this folder (../gcp_train), else ''."""
        for p in (self.settings.value('gcp_train_gui', '') or '',
                  os.path.join(os.path.dirname(HERE), 'gcp_train', 'gcp_train_gui.py'),
                  os.path.join(HERE, 'gcp_train', 'gcp_train_gui.py')):
            if p and os.path.isfile(p):
                return p
        return ''

    def train_tool(self, *_, start=True):
        """Open gcp_train's window (fine-tune LightGlue on the consistent points) as
        its own program: nothing of it is imported here. start=False: the
        command only (tests)."""
        path = self.train_tool_path()
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, 'Where is gcp_train_gui.py (the gcp_train folder of the repository)?', '',
                'gcp_train_gui.py (gcp_train_gui.py)')
            if not path:
                return None
            self.settings.setValue('gcp_train_gui', path)
        cmd = [sys.executable, path]
        if start:
            ok = QtCore.QProcess.startDetached(cmd[0], cmd[1:], os.path.dirname(path))
            ok = ok[0] if isinstance(ok, tuple) else ok
            self.lbl_status.setText('gcp_train window opened' if ok else f'could not start {path}')
            self.log.appendPlainText(f'--- gcp_train: {path}' + ('' if ok else ' (did not start)'))
        return cmd

    def target_dialog(self, *_, run=True):
        """Targeting accuracy of a product (automatch_target); run=False returns the dialog unshown (tests)."""
        dlg = TargetDialog(self.settings, self)
        dlg.accepted.connect(lambda: self._start_target(dlg))
        if run:
            dlg.show()
            self._last_target_dialog = dlg
        return dlg

    def _start_target(self, dlg):
        args = dlg.args()
        self._target_out = dlg.out.text().strip()
        self.log.appendPlainText('--- ' + ' '.join(args))
        self._start(args, 'target')

    def report_dialog(self, *_, folder=''):
        """Shapefile, look-vector plot and RIVAL statistics of a finished job's final points (REPORT/)."""
        d = folder or QtWidgets.QFileDialog.getExistingDirectory(
            self, 'Job folder to report (shapefile, look vectors, statistics of its RIVAL_FINAL points)',
            self.settings.value('finish_folder', '') or self.out_path.text() or '')
        if not d:
            return
        self.settings.setValue('finish_folder', d)
        self._report_dir = d
        self.log.appendPlainText(f'--- report {d}')
        self._start(['report', d], 'report')

    def finish_dialog(self, *_, run=True):
        """Finish a job folder (also a server one) from a dialog; run=False returns it unshown (tests)."""
        try:
            job = self.get_job()
        except ValueError:
            job = dict(DEFAULT_JOB)
        job['device'] = self.device.value()
        dlg = FinishDialog(self.settings, job, self)
        dlg.accepted.connect(lambda: self._start_finish(dlg))
        if run:
            dlg.show()
            self._last_finish_dialog = dlg
        return dlg

    def _start_finish(self, dlg):
        args = dlg.args()
        self.log.appendPlainText('--- ' + ' '.join(args))
        self._start(args, 'run')

    def bench_dialog(self, *_, run=True):
        """Benchmark finished jobs from a dialog; run=False returns it unshown (tests)."""
        try:
            job = self.get_job()
        except ValueError:
            job = dict(DEFAULT_JOB)
        job['device'] = self.device.value()          # the window's GPU, even with the job unfinished
        dlg = BenchDialog(self.settings, job, self)
        dlg.accepted.connect(lambda: self._start_bench(dlg))
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def sensor_methods(self):
        """{'cloud_method_MV': ..., ...}: the method chosen for each sensor."""
        return {f'cloud_method_{sn}': cb.value() for sn, cb in self.cloud_sensor.items()}

    def cloud_dialog(self, *_, run=True):
        """Test the cloud mask of one image; run=False returns the dialog unshown (tests).
        Its settings come straight from the controls, so an unfinished job
        elsewhere in the window does not matter."""
        job = dict(DEFAULT_JOB, input_path=self.in_path.text(), weights_cache_dir=self.weights_cache.text(),
                   output_dir=self.out_path.text(), device=self.device.value(),
                   cloud_min_confidence=self.cloud_conf.value(), cloud_mask_from=self.cloud_from.text(),
                   cloud_tiraux_checkpoint=self.cloud_tiraux.text(), cloud_spectf_weights=self.cloud_spectf.text(),
                   cloud_refine=self.cloud_refine.isChecked(), cloud_method=self.cloud_method.value(),
                   **self.sensor_methods(),
                   cloud_bands=[t for t in re.split(r'[,;\s]+', self.cloud_bands.text().strip()) if t],
                   cloud_band_choice='quality' if self.cloud_choice.currentIndex() == 1 else 'spec')
        dlg = CloudTestDialog(self.settings, job, self)
        dlg.accepted.connect(lambda: self._start_cloud(dlg))
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def cloud_sweep_dialog(self, *_, run=True):
        """The cloud mask benchmark; run=False returns the dialog unshown (tests)."""
        job = dict(DEFAULT_JOB, input_path=self.in_path.text(), weights_cache_dir=self.weights_cache.text(),
                   output_dir=self.out_path.text(), device=self.device.value(), cloud_method=self.cloud_method.value(),
                   **self.sensor_methods(),
                   cloud_tiraux_checkpoint=self.cloud_tiraux.text(), cloud_spectf_weights=self.cloud_spectf.text())
        dlg = CloudSweepDialog(self.settings, job, self)
        dlg.accepted.connect(lambda: self._start_sweep(dlg))
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def _start_sweep(self, dlg):
        self._sweep_dir = dlg.out_dir()
        args = dlg.args()
        self.log.appendPlainText('--- ' + ' '.join(args))
        self._start(args, 'cloudsweep')

    def _start_cloud(self, dlg):
        self._cloud_dir = dlg.out_dir()
        args = dlg.args()
        self.log.appendPlainText('--- ' + ' '.join(args))
        self._start(args, 'cloud')

    def _start_bench(self, dlg):
        self._bench_dir = dlg.out.text().strip() or (dlg.folders() or [''])[0]
        args = dlg.args()
        self.log.appendPlainText('--- ' + ' '.join(args))
        self._start(args, 'bench')

    def pack_dialog(self, *_, run=True):
        """Pack the current job for the GPU server (automatch_pack) from a
        dialog; run=False returns the dialog without showing it (tests).
        run is keyword-only: a button's clicked signal passes checked=False
        positionally, which used to land in run and the dialog never opened."""
        try:
            job = self.get_job()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Pack', str(e))
            return None
        dlg = PackDialog(self.settings, job, self)
        dlg.accepted.connect(lambda: self._queue_pack(dlg) if dlg.queued else self._start_pack(dlg))
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def _start_pack(self, dlg):
        args, job = dlg.args()
        return self._start_pack_item(args, job, dlg.local.text(), dlg.dry.isChecked())

    def _start_pack_item(self, args, job, dest, dry):
        fd, path = tempfile.mkstemp(prefix='automatch_pack_', suffix='.json')
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(job, f, indent=2)
        self._pack_job_file = path
        self._pack_dest = dest
        self._pack_dry = dry
        self._pack_lines = []
        self.log.appendPlainText(f'--- pack to {self._pack_dest}')
        return self._start(['pack', path] + args, 'pack')

    # ── the pack queue: packs one after another ──────────────────────────────
    def _queue_pack(self, dlg):
        args, job = dlg.args()
        dest = dlg.local.text()
        if any(os.path.normcase(os.path.normpath(e['dest'])) == os.path.normcase(os.path.normpath(dest))
               for e in self._pack_queue):
            QtWidgets.QMessageBox.warning(self, 'Pack queue', f'{dest} is already the folder of a queued pack: '
                                                              'give each pack its own folder.')
            return
        self._pack_queue.append({'args': args, 'job': job, 'dest': dest, 'dry': dlg.dry.isChecked(),
                                 'label': f"{job.get('input_path') or ''} -> {dest}"})
        self._pack_queue_changed()
        self.lbl_status.setText(f'Pack queued ({len(self._pack_queue)} in the pack queue): Run the pack queue to '
                                'start')

    def pack_run_queue(self, run: bool = True):
        """The queued runs packed for the GPU server instead of run here: the Pack dialog once, then each
        queued run's job into its own subfolder of the pack folder, through the pack queue (started); the runs
        leave the run queue. run=False: the dialog returned unshown (tests)."""
        jobs = []
        for e in list(self._run_queue):
            try:
                with open(e['path'], encoding='utf-8') as f:
                    jobs.append((e, json.load(f)))
            except (OSError, ValueError) as ex:
                self.log.appendPlainText(f"--- pack the queue: {e.get('path')} not read ({ex}); left in the queue")
        if not jobs:
            QtWidgets.QMessageBox.information(self, 'Pack the queue', 'No queued run to pack: Queue run first.')
            return None
        dlg = PackDialog(self.settings, dict(DEFAULT_JOB, **jobs[0][1]), self)
        dlg.for_queue(len(jobs))
        dlg.accepted.connect(lambda: self._pack_run_queue_accept(dlg, jobs))
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def _pack_run_queue_accept(self, dlg, jobs):
        args, _ = dlg.args()
        items = pack_items([(e.get('name') or os.path.basename(str(j.get('input_path') or '')), j) for e, j in jobs],
                           args, dlg.local.text(), dlg.truth_folder.text().strip(),
                           taken=[x['dest'] for x in self._pack_queue])
        self._pack_queue.extend(items)
        moved = [e for e, _ in jobs]
        self._run_queue = [e for e in self._run_queue if not any(e is m for m in moved)]
        self._queue_changed()
        self._pack_queue_changed()
        self.log.appendPlainText(f'--- pack the queue: {len(items)} queued run(s) into the pack queue, each in its '
                                 f'own folder under {dlg.local.text()}')
        self._pack_queue_start()

    def _pack_queue_changed(self):
        self.pack_queue_list.clear()
        for e in self._pack_queue:
            self.pack_queue_list.addItem(e['label'] + ('  (list only)' if e.get('dry') else ''))
        try:
            self.settings.setValue('pack_queue', json.dumps(self._pack_queue))
        except (TypeError, ValueError):
            pass

    def _pack_queue_start(self):
        if not self._pack_queue:
            self.lbl_status.setText('The pack queue is empty: Pack for server… -> Add to pack queue')
            return
        self._pack_queue_on = True
        self._pack_next()

    def _pack_next(self):
        """The next queued pack, when the pack queue runs and nothing else does."""
        if not getattr(self, '_pack_queue_on', False):
            return
        if self.proc is not None and self.proc.state() != PROC_NOT_RUNNING:
            return                                   # after what runs now (_finished calls again)
        if not self._pack_queue:
            self._pack_queue_on = False
            self.log.appendPlainText('--- pack queue: all packed')
            return
        e = self._pack_queue.pop(0)
        if e is self._pack_editing:
            self._pack_queue_cancel()
        self._pack_queue_changed()
        self.log.appendPlainText(f"--- pack queue: {e['label']} ({len(self._pack_queue)} more)")
        if not self._start_pack_item(e['args'], e['job'], e['dest'], e.get('dry', False)):
            self._pack_queue.insert(0, e)
            self._pack_queue_changed()

    def _pack_queue_up(self):
        i = self.pack_queue_list.currentRow()
        if 0 < i < len(self._pack_queue):
            q = self._pack_queue
            q[i - 1], q[i] = q[i], q[i - 1]
            self._pack_queue_changed()
            self.pack_queue_list.setCurrentRow(i - 1)

    def _pack_queue_down(self):
        i = self.pack_queue_list.currentRow()
        if 0 <= i < len(self._pack_queue) - 1:
            q = self._pack_queue
            q[i + 1], q[i] = q[i], q[i + 1]
            self._pack_queue_changed()
            self.pack_queue_list.setCurrentRow(i + 1)

    def _pack_queue_edit(self, *_, run=True):
        """Edit a queued pack: the Pack dialog opens with its settings and its window sizes (auto or given);
        Save to pack queue puts it back in its place. 'Other job settings…' there loads its job into this
        window instead (input, band, truth, detectors …). run=False: the dialog unshown (tests)."""
        if not self._pack_queue:
            QtWidgets.QMessageBox.information(self, 'Pack queue', 'The pack queue is empty: add a pack with '
                                              'Pack for server… -> Add to pack queue.')
            return None
        i = self.pack_queue_list.currentRow()
        if not 0 <= i < len(self._pack_queue):
            i = 0
            self.pack_queue_list.setCurrentRow(0)
        e = self._pack_queue[i]
        return self._pack_edit_dialog(e, dict(e['job']), run=run, in_window=lambda: self._pack_queue_in_window(e))

    def _pack_queue_in_window(self, e):
        """A queued pack's job back in this window; Save to pack queue… (beside the queue) puts it back."""
        if not any(x is e for x in self._pack_queue):
            return
        self._pack_editing = e
        self.set_job(e['job'])
        for b in (self.btn_pack_save, self.btn_pack_cancel):
            b.setVisible(True)
        self.log.appendPlainText(f"--- pack queue: editing {e['label']} here: change the job (input, band, truth "
                                 f"…), then Save to pack queue…")
        self.lbl_status.setText('Editing a queued pack: change the job, then Save to pack queue…')

    def _pack_queue_cancel(self):
        self._pack_editing = None
        for b in (self.btn_pack_save, self.btn_pack_cancel):
            b.setVisible(False)

    def _pack_queue_save(self, *_, run=True):
        """'Save to pack queue…' beside the queue: the job as it is now in this window, into the Pack
        dialog with the edited pack's settings; Save puts it back in its place. run=False: unshown (tests)."""
        e = self._pack_editing
        if e is None or not any(x is e for x in self._pack_queue):
            QtWidgets.QMessageBox.information(self, 'Pack queue', 'That pack has already run (or was removed).')
            self._pack_queue_cancel()
            return None
        try:
            job = self.get_job()
        except ValueError as err:
            QtWidgets.QMessageBox.warning(self, 'Pack queue', str(err))
            return None
        return self._pack_edit_dialog(e, job, run=run)

    def _pack_edit_dialog(self, e, job, run=True, in_window=None):
        dlg = PackDialog(self.settings, job, self)
        dlg.apply_args(e['args'])
        dlg.set_editing(in_window)

        def saved():
            args, job2 = dlg.args()
            dest = dlg.local.text()
            k = next((n for n, x in enumerate(self._pack_queue) if x is e), None)
            if k is None:
                return
            self._pack_queue[k] = {'args': args, 'job': job2, 'dest': dest, 'dry': dlg.dry.isChecked(),
                                   'label': f"{job2.get('input_path') or ''} -> {dest}"}
            self._pack_queue_changed()
            self.pack_queue_list.setCurrentRow(k)
            self._pack_queue_cancel()
            self.log.appendPlainText(f"--- pack queue: saved {self._pack_queue[k]['label']} (windows "
                                     f"{', '.join(str(w) for w in job2.get('window_sizes') or [])} px)")
            self.lbl_status.setText('Queued pack saved in its place')
        dlg.accepted.connect(saved)
        if run:
            dlg.exec() if hasattr(dlg, 'exec') else dlg.exec_()
        return dlg

    def _pack_queue_remove(self):
        i = self.pack_queue_list.currentRow()
        if 0 <= i < len(self._pack_queue):
            del self._pack_queue[i]
            self._pack_queue_changed()

    def _pack_finished(self, code):
        if getattr(self, '_pack_job_file', None):
            try:
                os.remove(self._pack_job_file)
            except OSError:
                pass
            self._pack_job_file = None
        report = os.path.join(getattr(self, '_pack_dest', ''), 'PACK_REPORT.txt')
        if not self._pack_dry and os.path.exists(report):
            text = open(report, encoding='utf-8').read()
        else:
            text = '\n'.join(getattr(self, '_pack_lines', []))
        self.lbl_status.setText('Pack ' + ('listed (nothing copied)' if self._pack_dry else
                                           'finished' if code == 0 else f'stopped (exit code {code}) — see Log'))
        box = ReportDialog('Pack for the GPU server', text, self)
        box.show()
        self._last_pack_report = box

    def check_weights(self, scope='selected', load=False):
        """Run the weights check (automatch_weights) for the selected
        detectors as configured, or for every detector and weight choice."""
        args = ['weights']
        if scope == 'selected':
            try:
                job = self.get_job()
            except ValueError as e:
                QtWidgets.QMessageBox.warning(self, 'Check weights', str(e))
                return
            if not job['detectors']:
                QtWidgets.QMessageBox.information(self, 'Check weights', 'Tick at least one detector, '
                                                  'or choose "All detectors".')
                return
            fd, path = tempfile.mkstemp(prefix='automatch_weights_', suffix='.json')
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(job, f, indent=2)
            self._weights_job_file = path
            args += ['--job', path]
        elif self.weights_cache.text():
            args += ['--weights-cache', self.weights_cache.text()]
        if load:
            args.append('--load')
        self.log.appendPlainText(f"--- weights check ({scope}{', load' if load else ''})")
        self._start(args, 'weights')

    def _show_weights(self, ev):
        per_det = {d['detector']: d for d in ev.get('detectors', [])}
        for r in range(self.det_table.rowCount()):
            item0 = self.det_table.item(r, 0)
            it = self.det_table.item(r, 4)
            d = per_det.get(item0.text()) if item0 else None
            if it is None or d is None:
                continue
            bad = [f for f in d.get('files', []) if f['status'] != 'ok']
            it.setText({'ok': 'ok', 'no weights': 'none needed', 'partial': 'partly checked',
                        'error': 'error'}.get(d['status'], f'{len(bad)} missing'))
            it.setToolTip('\n'.join(f"{f['status']}: {f['file']}" for f in d.get('files', []))
                          or 'no weight files')
        dlg = WeightsDialog(ev, self)
        dlg.show()
        self._last_weights_dialog = dlg
        s = ev.get('summary', {})
        self.lbl_status.setText(f"Weights: {s.get('found', 0)} of {s.get('files', 0)} file(s) found"
                                + (f", {s.get('missing')} missing" if s.get('missing') else ''))

    def run_job(self):
        path = self._write_job()
        if not path:
            return
        out = self.out_path.text()
        if self._output_taken(out):
            QtWidgets.QMessageBox.warning(self, 'Run', f'{out} is already the output of a queued or running '
                                                       f'run; choose another output folder.')
            return
        self._launch_run(path, out)

    def _launch_run(self, path, out):
        if not self._start(['run', path], 'run'):
            return False
        self._running_output = out
        self.results.setRowCount(0)
        self.bar_sweep.setValue(0)
        self.bar_step.setValue(0)
        self.bar_step2.setValue(0)
        self.bar_step2.setVisible(False)
        self._gpu_bars = {}
        self.log.appendPlainText(f'--- run {path}')
        return True

    # ── queued runs ──────────────────────────────────────────────────────────
    @staticmethod
    def _same_dir(a, b):
        return bool(a and b) and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))

    def _output_taken(self, out):
        running = self._running_output if (self.proc is not None and self.proc_kind == 'run') else ''
        return any(self._same_dir(out, o) for o in [running] + [e['output'] for e in self._run_queue])

    def queue_run(self):
        """Queue the job as it stands now (a copy of its settings), to run
        after the runs before it -- at once when nothing is running, or not
        before the time set beside the queue."""
        path = self._write_job()
        if not path:
            return None
        with open(path, encoding='utf-8') as f:
            job = json.load(f)
        out = job['output_dir']
        if self._output_taken(out):
            QtWidgets.QMessageBox.warning(self, 'Queue run', f'{out} is already the output of a queued or running '
                                                             f'run; two runs in one folder would mix their results.')
            return None
        snap = os.path.join(out, f'job_queued_{time.strftime("%Y%m%d_%H%M%S")}.json')
        with open(snap, 'w', encoding='utf-8') as f:
            json.dump(job, f, indent=2)
        nb = self.not_before.dateTime().toString('yyyy-MM-dd HH:mm') if self.use_not_before.isChecked() else ''
        entry = {'path': snap, 'output': out, 'name': os.path.basename(str(job['input_path']).rstrip('/\\')),
                 'not_before': nb}
        pos = getattr(self, '_editing_queued', None)
        self._editing_queued = None
        self.btn_queue_back.setVisible(False)
        if pos is not None and 0 <= pos <= len(self._run_queue):
            self._run_queue.insert(pos, entry)
        else:
            self._run_queue.append(entry)
        self._queue_changed()
        self.lbl_status.setText(f'Queued: {entry["name"]} -> {out}' + (f' (not before {nb})' if nb else ''))
        self._maybe_start_queued()
        return entry

    @staticmethod
    def _due(entry, now=None):
        nb = entry.get('not_before') or ''
        return not nb or (now or time.strftime('%Y-%m-%d %H:%M')) >= nb

    def _maybe_start_queued(self):
        if not self._run_queue or not self.queue_on.isChecked():
            return
        if self.proc is not None and self.proc.state() != PROC_NOT_RUNNING:
            return
        entry = next((e for e in self._run_queue if self._due(e)), None)
        if entry is None:
            return
        if not os.path.exists(entry['path']):
            self.log.appendPlainText(f'--- queued job file gone, skipped: {entry["path"]}')
            self._run_queue.remove(entry)
            self._queue_changed()
            return self._maybe_start_queued()
        self._run_queue.remove(entry)
        self._queue_changed()
        self.log.appendPlainText(f'--- queued run {len(self._run_queue)} left after this one')
        self._launch_run(entry['path'], entry['output'])

    def _queue_changed(self):
        self.queue_list.clear()
        for i, e in enumerate(self._run_queue, 1):
            self.queue_list.addItem(f'{i}. {e["name"]} -> {e["output"]}'
                                    + (f'   (not before {e["not_before"]})' if e.get('not_before') else ''))
        self.settings.setValue(getattr(self, '_queue_key', 'run_queue'), json.dumps(self._run_queue))

    def _restore_queue(self):
        """Runs still queued when the window was closed come back paused."""
        try:
            saved = json.loads(self.settings.value(getattr(self, '_queue_key', 'run_queue')) or '[]')
        except (TypeError, ValueError):
            saved = []
        self._run_queue = [e for e in saved if isinstance(e, dict) and os.path.exists(e.get('path', ''))]
        self._queue_changed()
        if self._run_queue:
            self.queue_on.setChecked(False)
            self.lbl_status.setText(f'{len(self._run_queue)} queued run(s) from last time, paused: '
                                    f'tick "Run the queue" (Output & run) to start them.')

    def _queue_up(self):
        i = self.queue_list.currentRow()
        if i > 0:
            q = self._run_queue
            q[i - 1], q[i] = q[i], q[i - 1]
            self._queue_changed()
            self.queue_list.setCurrentRow(i - 1)

    def _queue_edit(self):
        """Load a queued run's settings into the window to change them; Queue
        run then puts the changed run back in its place."""
        i = self.queue_list.currentRow()
        if not (0 <= i < len(self._run_queue)):
            return
        e = self._run_queue[i]
        try:
            with open(e['path'], encoding='utf-8') as f:
                job = json.load(f)
        except (OSError, ValueError) as ex:
            QtWidgets.QMessageBox.warning(self, 'Edit queued run', f'{e["path"]} could not be read: {ex}')
            return
        self.set_job(job)
        if e.get('not_before'):
            self.use_not_before.setChecked(True)
            self.not_before.setDateTime(QtCore.QDateTime.fromString(e['not_before'], 'yyyy-MM-dd HH:mm'))
        else:
            self.use_not_before.setChecked(False)
        del self._run_queue[i]
        self._editing_queued = i
        self._queue_changed()
        self.btn_queue_back.setVisible(True)
        self.lbl_status.setText(f'Editing queued run {e["name"]}: change the settings, then "Save to queue" '
                                f'(or Queue run) puts it back at position {i + 1}.')

    def _queue_remove(self):
        i = self.queue_list.currentRow()
        if 0 <= i < len(self._run_queue):
            del self._run_queue[i]
            self._queue_changed()

    def stop(self):
        if self.proc is None:
            return
        if self.proc_kind == 'run' and self._run_queue and self.queue_on.isChecked():
            self.queue_on.setChecked(False)
            self.log.appendPlainText(f'--- queue paused ({len(self._run_queue)} waiting): tick "Run the queue" '
                                     f'to go on')
        if self.proc_kind == 'pack' and getattr(self, '_pack_queue_on', False):
            self._pack_queue_on = False
            self.log.appendPlainText(f'--- pack queue paused ({len(self._pack_queue)} waiting): Run the pack queue '
                                     f'to go on')
        self.lbl_status.setText('Stopping … (the run and its GPU workers)')
        kill_tree(self.proc)

    def open_output(self):
        self._open_path(self.out_path.text())

    def _open_path(self, path):
        if path and os.path.exists(path):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def load_job_dialog(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load job', self.out_path.text(), 'Job (*.json)')
        if p:
            with open(p, encoding='utf-8') as f:
                self.set_job({**DEFAULT_JOB, **json.load(f)})

    def save_job_dialog(self):
        try:
            job = self.get_job()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, 'Job', str(e))
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save job', self.out_path.text(), 'Job (*.json)')
        if p:
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(job, f, indent=2)

    def closeEvent(self, ev):
        if self.proc is not None:
            answer = QtWidgets.QMessageBox.question(
                self, 'Quit', 'A job is running. Stop it and quit?'
                + (f' The {len(self._run_queue)} queued run(s) are kept and come back paused.' if self._run_queue else ''))
            if answer != MSG_YES:
                ev.ignore()
                return
            self.proc.kill()
        if getattr(self, '_slot_lock', None) is not None:
            self._slot_lock.unlock()                     # the window's number is free again
            self._slot_lock = None
        ev.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = AutoMatchWindow()
    w.show()
    return app.exec() if hasattr(app, 'exec') else app.exec_()


if __name__ == '__main__':
    sys.exit(main())
