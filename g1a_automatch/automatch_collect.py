"""
Copy what to upload from finished job folders, each file named by its job,
so nothing has to be renamed inside the job folders.

    python automatch_job.py collect <job folder | folder of jobs> --to <folder>
        [--jobs 1690-1710] [--split-mb 1.8]

From each finished job (output1706 -> job 1706: the last digits of the
folder's name, else the whole name), into --to:

    automatch_1706.log              the log (--split-mb > 0: parts of at most
                                    that size, automatch_1706aa.log, ab, ...,
                                    split at line ends)
    job_used_1706.json              the settings it ran with
    TRUTH_RANKING_1706.csv          every detector + matcher against the truth
    PERFORMANCE_1706.csv            time per detector
    THRESHOLD_TEST_1706.csv         a threshold test's numbers
    CLOUD_INFO_1706.json            the cloud mask's summary, and
    CLOUD_PARAMS_<time>_1706.txt    its settings and what each test found
    TRUTH_CHECK_1706.csv, CROSS_SUMMARY_1706.csv when there
    CLOUDMASKED_TRUTH_RANKING_1706.csv, CLOUDMASKED_SUMMARY_1706.csv,
    CLOUDMASKED_CLOUD_PARAMS_<time>_1706.txt ... (FILTERED_ alike)
                                    Filter points' results, when it ran

Only what a job has is copied. The job folders are not changed. Pictures
(PNG) are left out; they are drawn again from these files.

Folders whose files were renamed in place earlier (job_used_1706.json,
automatch_1706.log ...) get the usual names back first (copies; the
renamed files stay), so every tool reads them again.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import sys
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

UPLOAD_FILES = ('job_used.json', 'TRUTH_RANKING.csv', 'PERFORMANCE.csv')        # with the log: what is needed
EXTRA_FILES = ('CLOUD_INFO.json', 'TRUTH_CHECK.csv', 'CROSS_SUMMARY.csv')         # --extras
UPLOAD_PATTERNS = ('CLOUD_PARAMS_*.txt',)                                          # --extras
# Filter points' folders (cloud-free / filtered results) and what is taken from them, as
# CLOUDMASKED_TRUTH_RANKING_1706.csv, FILTERED_CROSS_SUMMARY_1706.csv ...
FILTER_FOLDERS = ('CLOUDMASKED', 'CLOUDFREE', 'FILTERED', 'UNFILTERED')   # CLOUDFREE: the earlier name
FILTER_FILES = ('TRUTH_RANKING.csv', 'CROSS_SUMMARY.csv', 'CLOUDMASKED_SUMMARY.csv', 'CLOUDFREE_SUMMARY.csv',
                'FILTERED_SUMMARY.csv', 'UNFILTERED_SUMMARY.csv',
                'TRUTH_CHECK.csv', 'CROSS_LEVELS.csv', 'NEIGHBOUR_LEVELS.csv')


def job_id(job_dir: str) -> str:
    """output1706 -> '1706' (the last digits of the folder's name), else the name."""
    name = os.path.basename(os.path.normpath(job_dir))
    m = re.search(r'(\d+)\D*$', name)
    return m.group(1) if m else name


def split_log(src: str, dst_stem: str, max_bytes: int) -> List[str]:
    """src cut into parts of at most max_bytes at line ends: <dst_stem>aa.log, ab, ..."""
    out, part, size, idx = [], [], 0, 0

    def flush():
        nonlocal part, size, idx
        if not part:
            return
        a, b = divmod(idx, 26)
        p = f'{dst_stem}{chr(97 + a)}{chr(97 + b)}.log'
        with open(p, 'wb') as f:
            f.writelines(part)
        out.append(p)
        part, size, idx = [], 0, idx + 1
    with open(src, 'rb') as f:
        for line in f:
            if size and size + len(line) > max_bytes:
                flush()
            part.append(line)
            size += len(line)
    flush()
    return out


def collect_job(job_dir: str, to: str, split_mb: float = 0.0, filtered=(), extras: bool = False) -> Dict:
    """The upload files of one job folder into to, named by its job (module docstring)."""
    import automatch_truth as T
    T.restore_names(job_dir)
    jid = job_id(job_dir)
    os.makedirs(to, exist_ok=True)
    copied: List[str] = []
    logs = T.job_logs(job_dir)
    if logs:
        src = logs[0] if len(logs) == 1 else None
        if src is None:                          # parts only: join them first
            src = os.path.join(to, f'.automatch_{jid}.joined')
            with open(src, 'wb') as out:
                for p in logs:
                    with open(p, 'rb') as f:
                        shutil.copyfileobj(f, out)
        max_b = int(float(split_mb) * 1024 * 1024) if split_mb and split_mb > 0 else 0
        for old in glob.glob(os.path.join(to, f'automatch_{glob.escape(jid)}*.log')):
            os.remove(old)                       # an earlier collect: its parts are replaced
        if max_b and os.path.getsize(src) > max_b:
            copied += [os.path.basename(p) for p in split_log(src, os.path.join(to, f'automatch_{jid}'), max_b)]
        else:
            shutil.copyfile(src, os.path.join(to, f'automatch_{jid}.log'))
            copied.append(f'automatch_{jid}.log')
        if src.endswith('.joined'):
            os.remove(src)
    names = [n for n in UPLOAD_FILES + (EXTRA_FILES if extras else ()) if os.path.exists(os.path.join(job_dir, n))]
    for pat in (UPLOAD_PATTERNS if extras else ()):
        names += sorted(os.path.basename(p) for p in glob.glob(os.path.join(job_dir, pat))
                        if not re.search(rf'_{re.escape(jid)}\.[A-Za-z0-9]+$', p))   # not the renamed copies
    for n in names:
        stem, ext = os.path.splitext(n)
        dst = f'{stem}_{jid}{ext}'
        shutil.copyfile(os.path.join(job_dir, n), os.path.join(to, dst))
        copied.append(dst)
    take = set(filtered or ())
    if 'CLOUDMASKED' in take:
        take.add('CLOUDFREE')
    for sub in [x for x in FILTER_FOLDERS if x in take]:                 # Filter points' results: prefixed, never taken for the job's own
        sd = os.path.join(job_dir, sub)
        if not os.path.isdir(sd):
            continue
        names = [n for n in FILTER_FILES if os.path.exists(os.path.join(sd, n))]
        names += sorted(os.path.basename(p) for p in glob.glob(os.path.join(sd, 'CLOUD_PARAMS_*.txt')))
        for n in names:
            stem, ext = os.path.splitext(n)
            dst = f'{sub}_{stem}_{jid}{ext}' if not stem.startswith(sub) else f'{stem}_{jid}{ext}'
            shutil.copyfile(os.path.join(sd, n), os.path.join(to, dst))
            copied.append(dst)
    return {'job': jid, 'folder': job_dir, 'files': copied}


def collect(folder: str, to: str, jobs: str = '', split_mb: float = 0.0, filtered=(), extras: bool = False) -> List[Dict]:
    """collect_job for one job folder, or every finished job under folder."""
    import automatch_cross as X
    import automatch_truth as T
    T.restore_names(folder)
    if os.path.exists(os.path.join(folder, 'job_used.json')):
        found = [folder]
    else:
        found, skipped = X.find_jobs(folder, X.parse_jobs(jobs))
        for name, why in skipped.items():
            print(f'[Collect] {name}: skipped ({why})', flush=True)
    rows = []
    for d in found:
        try:
            r = collect_job(d, to, split_mb, filtered, extras)
            rows.append(r)
            print(f"[Collect] job {r['job']}: {', '.join(r['files']) or 'nothing to copy'}", flush=True)
        except OSError as e:
            print(f'[Collect] {os.path.basename(os.path.normpath(d))}: not copied ({e})', flush=True)
    print(f'[Collect] {len(rows)} job(s) -> {to}', flush=True)
    return rows


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('folder', help='a job folder or a folder of jobs')
    ap.add_argument('--to', required=True, help='where the files go (a folder of its own, e.g. the upload folder)')
    ap.add_argument('--jobs', default='', help='only these jobs, e.g. 1690-1710, or a text file of them (log\\OUR_JOBS.txt); '
                         'default: every finished one')
    ap.add_argument('--split-mb', type=float, default=0.0,
                    help='logs larger than this are cut into parts aa, ab, ... (default 0: whole)')
    ap.add_argument('--extras', action='store_true', help='also CLOUD_INFO, CLOUD_PARAMS, TRUTH_CHECK, CROSS_SUMMARY')
    ap.add_argument('--filtered', nargs='*', default=[], choices=list(FILTER_FOLDERS),
                    help="also Filter points' results: CLOUDMASKED (and CLOUDFREE, its earlier name), FILTERED, "
                         "UNFILTERED (no filter: the cross-check redone) (default none)")
    a = ap.parse_args(argv)
    rows = collect(a.folder, a.to, a.jobs, a.split_mb, a.filtered, a.extras)
    return 0 if rows else 1


if __name__ == '__main__':
    sys.exit(main())
