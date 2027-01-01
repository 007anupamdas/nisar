# g1a_automatch — automatic geolocation assessment for G1A (and NISAR)

Measures the geolocation error of an image (G1A multi-band raster, or a NISAR
GSLC/GCOV `.h5`) against a reference collection (**L8_ref**, **C1**, or any
folder `DPQED_rival.py` understands) by automatic feature matching. It writes
**CSV files that `DPQED_rival.py` loads directly** (*Load CSV*), so every
automatic match can be inspected and edited in RIVAL.

This folder is self-contained (no imports from the rest of the repo). The
NISAR↔S1 production scripts in the repo root are separate and untouched.

## Files

| File | Role |
|------|------|
| `DPQED_automatch.py` | GUI (PyQt5 / PyQt6 / PySide6). Every setting is a control; runs jobs as a subprocess. |
| `automatch_job.py` | Job file + CLI: `template`, `preflight`, `run`, `detectors`, `weights`, `compare`, `inspect`. The GUI uses exactly this. |
| `automatch_engine.py` | Engine: input reader (raster bands / NISAR pols), reference search, coarse-to-fine matching, RANSAC, statistics, chip consensus. Derived from `dqeagdq_integrated_v2.py`. |
| `automatch_refs.py` | Reference discovery. The rules are **copied verbatim from `DPQED_rival.py`** (index-shp / sidecar / degree-tile); the tests check they still match. No QGIS needed. |
| `automatch_rival.py` | RIVAL CSV writer (RIVAL's own header, `csv_record` and `accuracy_stats`). |
| `automatch_imcui.py` | image-matching-webui models, **only for algorithms kornia lacks**. |
| `imw_configs.py` | imcui catalogue: the full matrix (22 sparse + 16 dense rows), resolved from the installed imcui's registry. |
| `automatch_weights.py` | Which weight files each detector needs and whether they are on this machine (nothing is downloaded). |
| `automatch_truth.py` | Ranks every detector + matcher of a run against manually measured ground truth. |
| `automatch_accuracy.py` | Match accuracy of finished jobs (good / bad matches against the truth field; sub-cells). |
| `automatch_cloud.py` | Cloud masks before matching, and the stand-alone cloud test: the physical tests (MV / HV, ML, HS), OmniCloudMask or TIRAuxCloud. |
| `automatch_cloudphys.py` | Physical cloud tests: VNIR (MV / HV: bright, white, blue), infrared (ML: brightness temperature, split window, ice, CO₂ / water vapour) and SWIR (HS: 1.38 µm cirrus, bright SWIR). |
| `automatch_cloudsweep.py` | Cloud benchmark: every combination of the cloud settings, against reference outlines. |
| `automatch_tirauxcloud.py` | TIRAuxCloud's released thermal checkpoints as an experimental ML cloud method. |
| `automatch_reflect.py` | TOA reflectance: sun angle / time from the metadata, per-pixel sun zenith, Earth-Sun distance, solar irradiance. |
| `automatch_cloudmodels.py` | Learned cloud masks on reflectance: ukis-csmask (MV / HV) and SpecTf (HS + HV). |
| `automatch_gpuaas.py` | Entry point for the GPU service (`submit_job` `code_path`). |
| `automatch_server.py` | HTTP front end for a GPU server: submit and follow jobs with curl. |
| `prefetch_weights.py` | Collect all kornia + imcui weights into one folder for an offline workstation. |
| `tests_automatch.py`, `synthetic_data.py` | Tests, with synthetic data whose geolocation error is known. |

## Install (workstation, 16 GB GPU)

```bash
conda create -n automatch python=3.12        # imcui needs Python below 3.13; kornia 0.9 needs 3.11+
conda activate automatch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
pip install "kornia==0.9.1"                  # 0.8.3 and 0.9.1 both pass the tests
# optional, for SuperPoint/SuperGlue/RoMa/DKM/eLoFTR/ASpanFormer:
pip install -e /path/to/image-matching-webui
```

## Use

**GUI:** `python DPQED_automatch.py`
1. *Data*: input image → **Inspect input** (fills the Channels drop-down
   with band1…bandN or HH/HV…). Tick channels in the drop-down or type
   them: `47, 50-55`, `band47`, `HH, HV`. Empty = all; *Auto bands* picks
   the cleanest bands of a hyperspectral cube. Reference folder (mode is detected like RIVAL).
   Output folder.
2. *Detectors & matchers*: tick detectors and their matchers. **Check weights**
   shows which weight files they need and whether they are on this machine.
3. *Windows & offsets*: window sizes, keypoints, **max expected error**
   (default 50 km), coarse method, optional known offset from RIVAL.
4. **Preflight** (checks paths, bands, reference coverage, detectors, weight
   files, GPU), then **Run**. Results appear in the table; double-click a row
   to open its folder.
5. **Queue run** adds the job as it stands to a queue (*Output & run* tab)
   instead: runs go one after another on the GPU, the next starting when
   the running one finishes.
   - Each queued run keeps a copy of its settings
     (`job_queued_<time>.json` in its output folder), so the window can be
     changed for the next job meanwhile.
   - *Start no earlier than* holds a run until a set time (e.g. overnight).
   - Two runs never share an output folder.
   - **Stop** pauses the queue; tick *Run the queue* to go on. *Up* and
     *Remove* reorder it.
   - Runs still queued when the window closes come back, paused, the next
     time it opens.

**Command line (same job file):**
```bash
python automatch_job.py template > job.json      # edit paths
python automatch_job.py preflight job.json
python automatch_job.py run job.json --set window_sizes=[1024,2048]
python automatch_job.py weights job.json          # weight files that job needs
python automatch_job.py compare <output> --truth manual_pts_rival.csv
python automatch_job.py bands G1A_HV.tif --top 3  # band quality of a cube
```

## The short window: run with sensor defaults

`python DPQED_automatch_run.py` is a second, small window for routine runs:
input image, reference folder, output folder, optionally a ground-truth file,
then **Run**. The settings come from the preset of the image's sensor (from
the file name `G1A_MV_ / G1A_HV_ / G1A_HS_ / G1A_ML_`, or chosen), shown in
the window before the run; **Check** runs the preflight only. The band(s)
are yours to name each run (no preset picks one); empty is accepted only with
*crispest* ticked or a truth file named `..._band<n>.csv`. The
largest expected error (without truth), the device and clouds on / off can be
changed there, nothing else. At the end it names the files for RIVAL
(`RIVAL_FINAL_<band>.csv`, `RIVAL_BEST_FINAL_*`). `DPQED_automatch.py` stays
the window for every setting, sweeps and the benchmark.

| | MV | HV | HS | ML |
|---|---|---|---|---|
| Detectors | imw-eloftr, imw-xoftr, imw-xfeat-dense, imw-rdd-nn, imw-darkfeat-nn | imw-lanet-nn, imw-ripe-nn, imw-rdd-nn, imw-minima-loftr, disk | imw-minima-roma, imw-roma, imw-eloftr, imw-topicfm, imw-lanet-nn | as HS (no benchmark yet) |
| Window | 1024 | 512 | 512 | 512 |
| Band | yours (suggested band3) | yours | yours (near 1250 / 1650 / 2200 nm) | yours (not band1 / band6) |
| Clouds | OmniCloudMask, bands 5, 4, 6 | VNIR tests | SWIR tests | infrared tests |

Four tiers per sensor (**Preset**), all prefixes of one list per sensor: only
the methods under 1 s per window (median over the sensor's truth jobs), ranked
by accuracy (the mean per-job percentile of truth RMSE × (truth points /
reached)², over MV 38, HS 19, HV 12 truth jobs up to 1121). ML uses the HS
list, C3 the MV list. *fastest* — top 5,
3 agreeing; *fast* — top 10, 3 agreeing; *medium* — top 20 run, the top 10
of them compared, 3 agreeing; *slow* — all 30 run, the top 10 compared, 3
agreeing. The cross-check compares at most 10 detectors (`CROSS_COMPARED`)
with 3 agreeing: over 98 server truth jobs (2027-01-01) 3 agreeing of 10 gave
1.7 % lower truth RMSE than 3 of the top 5 (HV 3.6 %), and 4-7 agreeing of 10
no lower, with far fewer points and truth points reached. Agreement cells: HS
12 and 24 px (12 px: 9 % lower truth RMSE than 24 px in 12 of 16 HS jobs), MV
24 and 48 px (48 px: 2.6 % lower than 96 px; 24 px as good as 48, 12 px no
better: smaller cells stopped helping below about 1 km on the ground), HV
12 and 24 px (3.8 / 7.6 km; 12 px 1.1 % lower than 24), ML 12 and 24 px
(14 / 28 km; 24 px the best tested, 48 / 96 px 1.8 / 3.1 % higher); 64 and
128 px (the earlier default) were 20-40 km for HV and 75-150 km for ML. Other
inputs (C3, NISAR) keep 64 and 128. A presets file written before takes these cells (its
other settings kept). The same RANSAC and sub-cells, so a tier reuses
what the tiers below it ran. The earlier names still work: *accurate* = fast,
*most accurate* = medium.

| Tier | MV | HS | HV |
|---|---|---|---|
| top 5 | imw-topicfm, imw-sfd2-nn, imw-xoftr, disk, imw-dkm | imw-minima-roma, imw-minima-loftr, imw-topicfm, disk, imw-gim-roma | disk, dog, imw-darkfeat-nn, imw-ripe-nn, imw-rdd-nn |
| 6-10 | imw-eloftr, imw-liftfeat-nn, imw-minima-loftr, imw-aliked-lg, dog | imw-xoftr, dedode, imw-d2net-nn, dog, imw-ripe-nn | dedode, imw-sfd2-nn, imw-minima-loftr, keynet, imw-topicfm |
| 11-20 | imw-darkfeat-nn, imw-xfeat-lg, keynet, sift, loftr, imw-xfeat-dense, hessian, gftt, imw-sp-lg, imw-lanet-nn | imw-sfd2-nn, imw-aspanformer, imw-eloftr, imw-darkfeat-nn, imw-liftfeat-nn, sift, loftr, imw-rord-nn, keynet, imw-lanet-nn | imw-aspanformer, sift, gftt, imw-lanet-nn, hessian, imw-eloftr, imw-aliked-lg, imw-d2net-nn, imw-xfeat-lg, loftr |

**One method per detector**: a preset runs each detector with only its best
matcher and variant for the sensor (`BEST_METHOD` in `automatch_presets.py`,
from the truth jobs), e.g. MV: DISK epipolar + AdaLAM, DoG HardNet8 + AdaLAM,
KeyNet + LightGlue; before, DISK ran every matcher and could fill the top N on
its own. The cross-check's top N are also N detector families (DISK depth and
epipolar count as one).

**Detector by detector, against the manual points** (`DETECTOR_PLOTS/`). The
manual points have their own distortion, so the methods are chosen by how close
they come to them: each method's best configuration within 1.5 x the best
truth RMSE, reaching at least half the truth points (at most 8). Among those,
only their agreement counts: per 64 px cell a method's points are kept where at
least 2 of them agree there; how the offset changes from cell to cell does not
matter (no single-offset filter), and nothing is thinned to the 24 / 48 final
points. One look-vector plot per method with the manual points on it
(`<detector>_<matcher>_vectors.png`), one with all of them
(`ALL_AGREED_vectors.png`), and DETECTOR_PLOTS.csv (each method's truth RMSE
over all its points and over its agreed points). Made at the end of a job with
a truth file and by *Compare with truth*; by hand:
`python automatch_job.py detplots <job> [--truth pts.csv] [--within 1.5] [--max 8] [--need 2]`.

**Compare with truth** (run window): a run made without a truth file (e.g.
*Run auto*) is scored afterwards against one, without matching again: every
detector + matcher (TRUTH_RANKING), each final point set's truth RMSE (final,
rigid, consistent, best final), REPORT with the manual points, and
TRUTH_CHECK.png over the runs in the output folder (each auto step or tier).
**A truth folder instead of a truth file** (both windows, Pack for server,
Compare with truth): leave the truth file empty and give the folder.
- **Matching:** the input's own file is found there by exact names only:
  - the input's file name;
  - one of its folders (e.g. the request ID);
  - else the pack's destination folder (Pack) or the output folder (windows),
    e.g. `…/g1a/265270485411`.

  A file per band in a product folder works too. A part of the file name is
  never used.
- **When none matches:** the full input path, the names tried and the closest
  truth names are shown.
- **Shown:** the window says under the field which file it found.
- **The run:** takes that file and the other bands' files beside it.
- **Queue:** queued runs keep the folder and find their own.

**Several truth files for one image, one per band.** Name them with a common
stem and the band at the end, in one folder: `pts_band4.csv`, `pts_band5.csv`,
`pts_band6.csv` (or `<id>_B4.csv` …).
- **Which bands run:** choose any one of them as the truth file (run window:
  *Ground truth*; full window: the truth field) and leave the band empty. The
  job matches every band the files name (`channels_from_truth`).
- **Scoring:** each band is ranked, cross-checked and scored against its own
  file. So are the report (one MANUAL row per file), Compare with truth and
  the per-method plots (`<band>_<method>_vectors.png`).
- **Window and search range:** from the largest error over all the files.
- **With a truth folder,** the job's band picks its file first, and the
  others are found beside it.

**All jobs at once, server and workstation** (full window: Tools →
**Compare with truth…**):
- **Job folders:** list them all, e.g. the server's output through the share
  mapping and the workstation's output.
- **Truth folder:** each job's truth file is found there by its input's file
  name or one of its folders (e.g. the request ID), the job's band first
  (band4, B4). A job without one there uses the truth file it names.
  - **Layouts:** files named after the product, or product folders holding a
    file per band (`truth/<product or request ID>/pts_band4.csv, pts_band5.csv
    …`), any number of them.
  - **Ambiguous names are not used:** a name found in more than one folder
    (`pts_band4.csv` in every product folder), and generic folder names of the
    input (`MV`, `ADRIN`: only names with a digit and at least 6 characters
    count, like a request ID or a product).
- **Which jobs run:** only those whose truth file changed since they were last
  compared, or were never compared (*every job* to redo all).
- **Final points:** redone with the new truth when ticked.
- Command line: `python automatch_job.py truthcheck <folder> [<folder> ...]
  --truth-folder <truth> --redo-final [--all] --share-local V:\ --share-server /maintenance/`.

**An updated truth file:** keep *redo final points* ticked (the default; on
the command line `--redo-final`). The final points are then picked again from
the saved matches with the new ranking: RIVAL_BEST, the consistent points, the
final and rigid picks, RIVAL_BEST_FINAL. Then everything is scored against the
new truth, the report and the detector plots are drawn again, and nothing is
matched again. The job's settings (top N, agreeing, levels, refined points)
are kept. job_used.json then names the new truth file; the one before is kept
as job_used_before_truth.json.
Running again *with* the truth file processes the scene again, because the
truth file also sets the job (window size from its largest error, the search
range, the band). Command line: `python automatch_job.py truthcheck <run |
folder of runs> --truth pts.csv`.

**Another tool's points against the truth.** A result made elsewhere, in
RIVAL's CSV layout, is scored the same way as a job's: add the files with
*Add files…* in **Compare with truth…** (or name them on the command line)
and choose the one truth file:

    python automatch_job.py truthcheck theirs_1707.csv output1707/RIVAL_FINAL_band4_96px.csv --truth pts_1707.csv [--out D:/compare]

- **Which of the job's files:** `RIVAL_FINAL_<band>_<level>px.csv`, the final
  points the job hands to RIVAL (the same as `input_<product>_<band>.csv`).
  `RIVAL_CONSISTENT_<band>_<level>px.csv` (dense) suits a dense file from the
  other tool.
- **Pick them blind:** a job with a truth file, or one compared with truth
  since (its folder then holds `TRUTH_RANKING.csv`), picks its top methods by
  the truth ranking, so its points are not a blind result. For a fair
  comparison redo them with `cross <job> --rank-by agreement` (Filter points:
  tick *pick the top methods without the truth*): the top methods are then
  picked by how well they agree, and the truth only scores the result. The
  log says which: `top 5 by agreement with the other configurations` or
  `top 5 by ground-truth ranking`.
- **More final points:** `--final-points` sets the sub-tiles, each giving at
  most one point (tiles outside the image or on sea, cloud or featureless
  ground give none), so the count grows with it. Several at once read the
  matches only once: `--final-points 500 1000` writes
  `RIVAL_FINAL_<band>_<L>px.csv` (500 tiles) and `..._<L>px_n1000.csv`.
- **How many detectors agree:** `--agree-levels 3 5 8` also writes, at each
  cell level, the consistent points where at least 3, 5 and 8 detectors agree,
  each in its own `RIVAL_CONSISTENT_<band>_<L>px_a<K>.csv` (nested: an a8 point
  is in a5 and a3 too), with their truth scores in `CROSS_SUMMARY.csv`. They
  are compared among the top `--agree-top` detectors (default: `--top`, at
  least the largest level; 8 of the top 8 means all of them agree), one
  configuration each, picked as the top ones are; the usual files keep `--top`.
  The cell size is `--cell-px` as usual, and there is no lower limit
  (`--cell-px 12 24` works).
- **Scoring:** at each truth point, each file's error from its points within
  5 km (`--radius-km`; a local plane), else from a robust surface over all its
  points, minus the truth: truth RMSE, how many truth points it reaches, and
  its bias (the mean of file minus truth). Every file is scored alike, each
  point its own measurement, so the numbers can differ a little from a job's
  own log (which groups points by detector).
- **Each point where it lies:** with few points far apart (a few hundred over
  a 2000 km scene) a truth point rarely has one of them close by, and the
  score above then rests on the file's surface. So every point of each file
  is also compared with the truth's own error field (affine or quadratic
  through the manual points, where they span): median and 90th percentile
  of the differences, beside the field's own leave-one-out error, its floor.
- **Out:** `TRUTH_CHECK_FILES.png` (the files best first; the error at each
  truth point; each file's estimate beside the truth's dE/dN),
  `TRUTH_CHECK_FILES.csv` and `TRUTH_CHECK_POINTS.csv`, beside the first file
  or in `--out`. Files read from In_Lon/In_Lat/Ref_Lon/Ref_Lat; a file with
  only In_X/In_Y/Ref_X/Ref_Y needs `--crs` (the CRS of those).

**Keypoint test.** Do fewer keypoints lose accuracy? Tick *keypoint test*
beside *Keypoints per window* in the full window (here or packed for the
server): each detector runs at the usual density and at 5000 per
megapixel in the same job (`win1024_nfauto`, `win1024_nf5243`). With a truth
file, `KEYPOINT_TEST.png` shows per detector the truth RMSE, the truth points
reached and the seconds per window at both, and the median change. The usual
results already in the output folder are reused.

**Fine-tuned LightGlue** (from gcp_train, trained on consistent points): name
the exported weights in the job and run them as a LightGlue pass beside the
official ones, then compare the two in TRUTH_RANKING:

    "lightglue_weights": {"g1a_mv": {"feature": "disk", "weights": "/maintenance/.../g1a_mv_lightglue.pth",
                                     "modality": ["nir", "visible"]}},
    "detector_params": {"disk": {"lgm.weights": ["official", "g1a_mv"]}},
    "matchers": {"disk": ["lgm"]}

The conditioning (`g1a_mv_lightglue_condition.pth`) is found beside the
weights and applied to the descriptors of each view (input, reference); the
pixel size is the working resolution unless `px_m` is given. Weights trained
for other features are refused, and a missing file stops the job in preflight.
Nothing from gcp_train is imported: only its files are read.

**Queue** (run window): *Add to queue* keeps the window's settings as they
are (input, output, band, preset, cloud threshold, ...) with what to do (Run,
Run auto, Run tiers up to the preset, Run all 3 tiers); *Run the queue* runs them one after another, Stop
pauses it, *Load* puts a queued run's settings back in the window. The queue
is kept between sessions. **sure ≥** beside *mask clouds* is the cloud mask
threshold (`cloud_min_confidence`, 0.7).

**Final points under the product's name**: beside `RIVAL_FINAL_<band>*.csv`
each job also writes `<input folder>_<input file stem>_<band>.csv` (the finest
agreement level), `..._<band>_<L>px.csv` per level, `..._<L>px_rigid.csv` and
`..._best.csv` (both windows; the folder is left out when the file name
already starts with it).

**Run auto** climbs the ranked list: top 3 with 2 agreeing; if that fails,
top 5 with 3; then top 10 with 3; then top 20 (the top 10 of them compared)
with 3. All in the output folder:
each step adds the next detectors down the list (the ones run before are
reused there) and its results replace the step before's. A step passes when
the cross-check is reliable and the final points fill 80 % of the sub-tiles at
the finest level. `AUTO_PRESET.txt` lists each step and the one chosen. The
box beside the button limits the climb (*up to 8 detectors*: top 3, top 5,
then top 8 with the 5 agreeing of the step it cuts short; at most 20); a
queued *Run auto* keeps its own limit.

| Tier | MV | HS | HV |
|---|---|---|---|
| fastest | MINIMA-RoMa, DISK, DarkFeat, DoG, TopicFM | MINIMA-RoMa, XoFTR, MINIMA-LoFTR, TopicFM, DeDoDe | DISK, MINIMA-RoMa, DoG, DeDoDe, DarkFeat |
| fast (+) | SFD2, XoFTR, D2-Net, KeyNet, RDD | ASpanFormer, GIM-RoMa, DISK, D2-Net, ELoFTR | RIPE, RDD, TopicFM, SFD2, MINIMA-LoFTR |

Each sensor's
list is ranked, best first: **Detectors: top X** runs the
first X of it (5), and **error from top Y** (3) is how many of them must
agree on an offset for it to count (the cross-check's `RIVAL_FINAL`). Both
are per sensor, in the presets, and can be changed for a run. All: keypoints
auto, LMedS, sub-cells off (**Sub-cells**: e.g. 512 for MV's 1024 px windows,
an extra RANSAC variant the cross-check may pick; every benchmark job ran
without them), all GPUs, resume; with a truth file
the search range and the band come from it. The presets live in
`automatch_presets.py` and are provisional: they change as the results of
more finished jobs come in (the window shows what they rest on);
**Presets file…** writes `automatch_presets.json`
to edit (per sensor, key by key) when a new benchmark says otherwise.

## Targeting accuracy (DPQED_targeting, as a tool here)

Tools → **Targeting…**, or `python automatch_job.py target <request ID |
product folder | BAND_META.txt> [--root X:/DPS/G1A] [--rv T:/PRODG1A/RV]
[--out ...] [--all-scenes]`: the port of `DPQED_targeting.py` (the g1a
repository) without GDAL or geopandas. From the product's `BAND_META.txt`
(corners, strip times, orbit / strip / scene, sensor, mode) and the day's
range file in the RV folder (named with the date, the sensor's long name and
`101600`) it interpolates the intended track at the scene's start, centre
and end and gives the along / across-track targeting error in the local UTM,
with `TARGET_<suffix>.csv` (the same columns as before), the plot and the
shapefiles (acquired line and points, intended lines and points), plus
`TARGET_ALL.csv` gathering the rows. One change from the script: the
acquired centre line is the pair of edge mid-points that runs along the
intended track (rather than always the left / right edges turned by the
imaging mode), computed in metres.

## Other sensors (C3) and the two reference sets

The sensor of an input comes from its G1A file name, else from the product's
`BAND_META.txt` beside it (`Sensor` / `SatID`; a Cartosat-3 product → the
`C3` preset, a placeholder until it is benchmarked). The run window takes
two reference folders: **L8**, and optionally **C1 (India)**; with a scene
centre in the Indian region (68–98 °E, 6–38 °N, from the metadata or the
raster) the C1 references are used, else the L8 ones; the log says which.

## Matches inside water and featureless blobs; the final points

**Interior filter.** A match in the middle of a lake, a river, the sea or a
uniform blob (snow, cloud top, smooth shadow) is a coincidence even when
detectors agree; shore lines and ridge lines are where good matches are.
`automatch_interior` marks, on the matched band, the pixels farther than
`interior_edge_px` (4 input pixels) from any textured pixel (local standard
deviation above 3 x the image's noise). New jobs leave such matches out
everywhere (`interior_filter`, on by default; `INTERIOR_MASK_<band>.tif`
in the job folder). For finished jobs, workstation or server: Tools →
**Filter points…**, or `python automatch_job.py filter <job | folder of jobs>
[--jobs 1064-1069 | --jobs log\OUR_JOBS.txt] [--no-cloud] [--no-interior] [--edge-px 4] [--top 10 --min-agree 3]
[--cell-px 64 128] [--final-points 24] --share-local V:\ --share-server /maintenance/`
— cloud and interior masks, the job scored again into `<job>/FILTERED/`
(ranking, consistent points per agreement level, final and rigid picks, the
product-named CSVs, REPORT, FILTERED_SUMMARY.csv; FILTERED_ALL.csv for a
folder of jobs). The dialog has the same settings under *Consistent points*,
with *agreeing levels* (e.g. `3, 5, 8`: `--agree-levels`, the consistent points
where at least that many detectors agree, each level its own file) compared
among *of the top* detectors (`--agree-top`; auto: the top, at least the
largest level). With
neither filter ticked (`--no-cloud --no-interior`) nothing is left out: the
job is cross-checked again with those settings (blind pick, cells,
agreeing levels ...) into `<job>/UNFILTERED/`, beside FILTERED/ to compare, its
own files untouched (Collect takes it with *UNFILTERED*); its own truth
ranking is copied, not scored again (nothing changed it, and scoring reads
every match file over the share).

Over many jobs: each job's cross-check, one row per point set (`set` =
cross / consistent / agree / final, `cell_px`, `agree_min` of `compared`
detectors, `points`, `truth_rmse_m`, `truth_reached` of `truth_total`), is
`<job>/<FOLDER>/CROSS_LEVELS.csv`, and every job's in one table beside the
jobs, `<FOLDER>_LEVELS_ALL.csv` (e.g. `UNFILTERED_LEVELS_ALL.csv`), with
`<FOLDER>_ALL.csv`; both are rewritten after each job. A job already done
with the same settings (`FILTER_SETTINGS.json`) is read back, so a run cut
off goes on where it stopped; `--recompute` (*do jobs again*) redoes them,
and so does a newer truth ranking or manifest in the job. `--no-report`
(the *report* box unticked) skips REPORT/ (look vectors of every RIVAL
file: slow for 100 jobs); a later run with it makes only the report. The
log gives each job's time and how long the rest will take.

**Workstation runs** take the same commands (and dialogs), pointed at the
workstation's output folder: no share mapping, and no `--jobs` needed on your
own disk (every finished run in the folder and one level below it is taken;
`--jobs 268697011` picks by the digits ending a folder's name). An earlier run
window run split into `fastest` / `fast` / `medium` subfolders: point at that
run's folder, its subfolders are found. A run without a truth file gets the
point sets and counts, no truth scores (or `--truth-folder`).

Inputs deleted from the share take their truth files with them: with
`--truth-folder <a folder here>` (the dialog's *Truth folder*; also for
`cross`, `report`) a job whose own truth file is gone, or that names none,
takes its own from that folder, found as truthcheck and Pack find them: by
the input's file name or one of its folders (the request ID,
`truth/<request ID>/pts_band5.csv`), its band first; a name that matches
files in several folders is not used. The log says once per job where its
truth came from. A job's own truth file comes first while it is there. The
error frame of a deleted input (ground for lat/lon, grid for projected) is
taken from the CRS its log names for it (`source_crs`).

**Neighbour filter** (Tools → *Neighbour filter…*, beside *Filter points…*:
the same settings, the job folder and jobs file taken from Filter points).
The cross-check keeps a point where several detectors
agree within a cell, so a wrong match that several detectors share (a
repeated pattern, a cloud edge) passes it. `python automatch_job.py
neighbours <job | folder of jobs> --jobs log\OUR_JOBS.txt [--from auto]
[--neighbours 24] [--radius-km 10] [--k 3.5] [--floor-px 1.5]
[--final-points N] [--all-sets] [--truth-folder <folder>] [--recompute]`
compares each point with a robust plane through its 24 nearest neighbours
(within 10 km, the point itself left out: the error slopes up to ~40 m per
km, so a plane, not their median) and leaves it out beyond 3.5 times their
scatter, never for less than 1.5 px (the cross-check's tolerance); a point
with fewer than 6 neighbours in reach is kept, not judged. Nothing is
matched or read over the share again: the consistent sets already in
`<job>/UNFILTERED/` (else the job folder; `--from`) are filtered into
`..._nb.csv` beside them (with `_detail.csv`), the final points picked again
from each filtered consistent set (`RIVAL_FINAL_<band>_<L>px_nb.csv`), and
`NEIGHBOUR_LEVELS.csv` gives each set before and after: points, left out,
not judged, truth RMSE and points reached (scored as the cross-check scores
them); `NEIGHBOUR_ALL.csv` beside the jobs holds every job's, rewritten after
each job. On a simulated scene (a point per 1.08 km, 40 m per km, 33 m
noise, 3 % wrong) the defaults left out every point 250 m or more off, 93 %
of those 120-300 m off, and 0.6 % of the right ones. Done with the same
settings: read back (`NEIGHBOUR_SETTINGS.json`). `--all-sets`: also
RIVAL_CROSS and RIVAL_DENSE. Without scipy it uses OpenCV's
nearest-neighbour search. Collect takes NEIGHBOUR_LEVELS.csv with
*UNFILTERED*. `python
automatch_cross.py <job> --cell-px 64 128 --final-points 24` (or `<folder of
jobs> --batch --jobs 1064-1080 --recompute`) redoes the same in the job folder
itself.

**Window sizes: auto or given.** In the full window, *auto (by sensor)*
(ticked by default) chooses each run's window from the input's name, the same
as automatch_run. Pack turns it into the actual size, and the log says which:
| Sensor | Window | Above this largest truth error |
|---|---|---|
| MV, C3 | 1024 px | 20 km: 2048 px |
| HS | 512 px | 40 km: 1024 px |
| HV | 512 px | 80 km: 1024 px |
| ML | 512 px | 30 km: 1024 px |

An unknown sensor gets 1024 px. Untick it to type the sizes yourself (e.g.
1024, or 512, 1024).

**Pack queue.** In *Pack for server…*, **Add to pack queue** keeps that pack
(the job as it is, with the pack settings); load the next scene and add it
too, then **Run the pack queue** (under *Queued packs*) packs them one after
another. Stop pauses it; the queue is kept between sessions.
- **Edit** (or double-click) loads a queued pack's job back into the window,
  to change the window size, input, band, truth …
- **Save to pack queue…** then opens the Pack dialog with that pack's
  settings, and puts it back in its place.
- **Up** / **Down** reorder, **Remove** takes it out.

**Pack folder named after the input.** *Copy to* fills itself: the folder the
packs go under (remembered from the last pack) and a folder named after the
input. That name is its request ID when one of its three nearest folders is
all digits, 6 or more (`…\269468481121\input\scene.tif` -> `…\g1a\269468481121`).
Otherwise it is the product: the file's name, or its folder's when the file
name is generic (`BAND4.tif`). The server path follows from the share
mapping. Change it before packing if it should go elsewhere.

**Queued runs packed for the server.** Runs already queued to run here can go
to the server instead, all at once. In the full window, **Pack these for the
server…** (beside *Queued runs*); in the run window, **Pack for server…** (in
the queue row). The Pack dialog opens once (folder on the share, weights,
code path, GPU memory, detectors, truth folder; the run window shares the full
window's remembered settings), *Copy to* at the folder the packs go under.
Each queued run then goes into its own subfolder of it, named after its input
as above (`_2`, `_3` for one input queued again), with the server path
alike. Each keeps its own detectors, matchers and
windows unless the dialog sets them, and the truth folder only serves a run
that names no truth file. The packed runs leave the run queue. In the full
window they go through the pack queue; the run window packs them one after
another itself (Stop stops). A queued *Run tiers* is packed as its chosen
preset, which holds the tiers below it. A queued *Run auto* is packed as its
largest step (top N up to its limit), since the server runs one job and has
no ladder to climb.

**Windows on water are not matched.** A window that is 90 % or more
featureless by the same mask (open sea, a large lake, uniform ground) is skipped
before matching (`interior_skip_share`, 0.9; 0: off; *skip windows ≥* in the
window): it costs time and gives only wrong matches the filter removes later.
The log says per pair how many windows were skipped. Earlier results are still
reused: the matches they have there are left out when read.

**Final points.** `RIVAL_FINAL_<band>.csv` is now one point per sub-tile of
a grid of `final_points` (24) tiles over the whole scene (the image's extent,
read through the share mapping; else the matches' extent): of the
cross-checked points in a tile (several detectors agree, cloud and interiors
out), the one closest to the offset they agree on. A tile with none fails,
and `FINAL_TILES_<band>.csv` says why (outside the image, or no agreed
matches: water, cloud, featureless). `RIVAL_BEST_FINAL` is picked the same way
from the best single configuration. The many-point set is now
`RIVAL_DENSE_<band>.csv` (`cross_max_points`, 500). `cross --final-points N`
redoes it for a finished job.

**Agreement cells.** Within the windows (e.g. 512 px), the scene is cut into
cells of `cross_cell_px` (64) working pixels, 8 x 8 per window. A cell counts
only where at least Y of the top X detectors agree on the offset (within the
cross-check tolerance); its best keypoint (closest to the agreed offset) is
kept, with how many detectors agree there and how far apart they are
(`n_agree`, `agree_spread_m`): `RIVAL_CONSISTENT_<band>.csv`,
`CONSISTENT_CELLS_<band>.csv`. `RIVAL_FINAL` picks only among these, per
sub-tile the most agreeing and tightest point (FINAL_TILES gives both
numbers), and `RIVAL_BEST_FINAL` keeps only the best detector's points in
such cells that agree with them. GUI and run window: *agreement cells* (px);
`cross --cell-px`.

**Two agreement levels and the no-distortion check.** `cross_cell_px` is a
list (default `auto`: by sensor, MV 24 and 48 px, HS / HV / ML 12 and 24, other inputs 64 and 128;
jobs from before keep the 64 and 128 they were run with; GUI: *agreement
cells* `auto`): each level gives `RIVAL_CONSISTENT_<band>_<L>px`
and `RIVAL_FINAL_<band>_<L>px` (24 points), and a no-distortion pick
`RIVAL_FINAL_<band>_<L>px_rigid` -- only the points that fit one offset for the
whole scene (within 2 x the tolerance; CROSS_SUMMARY gives the offset and the
share that fits). The consensus so far always allowed distortion
(`consensus_model` surface); the rigid pick shows what is left without it.
`RIVAL_BEST_FINAL` uses the finest level. For old jobs: `cross <job folder>`
(and `--cell-px 64 128`). The report now plots every set: FINAL (each level,
and rigid), BEST_FINAL, BEST, DENSE, CONSISTENT; title
`G1A: HS 17-Nov-2026 54321/4`.

**Against the manual points.** `REPORT/REPORT_STATS.csv` has the manual
points' own statistics (the truth file: n, mean dE / dN, RMSE, CE90) as a
row, and each final file's difference to them (`*_vs_manual_m`): the goal is
near 0.

**GPU memory.** With two GPUs, the job reads each GPU's memory and ranks the
detectors by the memory they need (per detector and window, `GPU_NEED_GB`
from jobs 1068 / 1069, raised by what was seen on the machine): the
least-memory half is the smaller GPU's own share, the rest the larger's (the
log lists both). Each GPU runs its own share first and takes over work from
the other only when its own is done, from the end of the other's list; the
smaller one never takes a detector needing more than 85 % of its memory.
**Stop** ends the run and its GPU workers (the whole process tree; a worker
also ends itself within seconds when its parent is gone). Each detector's peak is also learned on the machine
(`~/.automatch/gpu_peaks.json`, the largest seen per detector and window
size), so a detector that once filled a GPU (imw-rdd-nn: 16 GB on the A4000
at 2048 px) goes to the larger one next time. The progress bars read
`GPU 0: loftr internal  pair 17/30, window 12/96`.

## Report: shapefile, look vectors, RIVAL statistics

The look-vector plot takes the scene's own shape (a long HS strip gives a
long, narrow figure), over the extent of the product's corners (`ProdULLat`
... `ProdLLLon` of BAND_META; the raster's bounds without them), with the
product's quicklook PNG from the product folder as background (an overview
of the raster without one), the manual points as magenta stars with their own
magenta arrows (RIVAL's colour for the pick being measured, and outside the
arrows' colour scale, whose top end is red), the colour scale along the longer
edge, the statistics of the points and of the manual points outside the map.
Titles and axes as RIVAL's own look-vector plot (`DPQED_rival.py`): the title
`G1A: MV Direction: Ascending DOP: 17-Dec-2026 Session: 261217045239 Strip: 5`
from the metadata beside the image (BAND_META.txt, or a special product's
XML; else the product's name) over `RMSE n N / e E` (metres to one decimal
when every error is under a kilometre, else km to three); `Longitude` /
`Latitude` (`E (km)` / `N (km)` without the CRS) in bold, latitude on whole
degrees; `Error (m)` / `Error (km)` over the colour bar; the standard
deviation the sample one, as RIVAL's. A title too long for a narrow scene's
figure moves or wraps to stay on the page. The detector plots put their
method on a line of its own under the title.

**Several presets on one input.** The run window offers no slow tier: its
presets are fastest, fast and medium (the top 5, 10 and 20 of the sensor's
ranked list). The tiers button runs them from fastest up to the one chosen
under **Preset** (*medium*: all three) one after another, all in the output
folder: each tier adds the next detectors down the ranked list, the ones run
before are reused there, and its results replace the tier before's
(`TIERS.txt` lists the tiers run). One cache (`<output>/_cache`): references,
pairs, the extracted band and the cloud mask are made once. To compare tiers
side by side, run each preset into its own output folder. **Refined points** sets `final_points` (24). A
pixel-interleaved cube (the 256-band HS) has its matched band extracted once,
in one pass, so the pairs no longer read through every band.

Every job ends with `REPORT/`: for each final RIVAL file
(`RIVAL_FINAL_<band>.csv`, `RIVAL_BEST_FINAL_*.csv`) a point shapefile (WGS 84,
the errors as attributes), a look-vector plot (`<name>_vectors.png`: an
arrow per point from input to reference position, coloured by length),
`<name>_stats.csv` in RIVAL's own layout (Statistic, Value, Unit, Note) and
`REPORT_STATS.csv` with RIVAL's statistics (n, mean / median / std of the
errors, RMSE about zero, CE90, largest error). The errors follow RIVAL's
current code (the mission team's conventions): **Ref - In** (how far and
which way the reference lies from the input: DX_Err / DY_Err in the CSVs, the
shapefile and the means); an input in **lon/lat** (G1A _ort / _sys) measured
**on the ground** (true east / north on WGS84, RIVAL's ground_offset), a
projected one on its own grid (`error_frame` in RUN_MANIFEST.csv and the
stats file; for jobs from before that, the input image, or the CRS the log
names for it when the image is gone); **CE90 the 90th percentile of the radial errors** (sorted, index
floor(0.9 (n - 1))), the circular-normal formula (2.146 sigma) beside it as
`ce90_nssda`: under a large common bias it overstates CE90 (215 points ~14.8
km off: 15.6 km against 22.5 km). A CSV's DX_Err / DY_Err are taken as
written, as RIVAL's consolidator takes them, and turned round when they point
In - Ref (older files, the mission team's own); a row with an end at 0, 0 is
not a measurement. RIVAL CSVs written before this hold In - Ref on the grid:
run the cross-check or Filter points again to rewrite them. For a finished job: Tools →
**Report…**, or `python automatch_job.py report <job folder> [--all]`
(`--all`: every RIVAL file of the folder). `cross` and `finish` make it too.

The progress bars name the pair and window being matched
(`GPU 1: loftr internal  pair 3, window 12/96`) and the sweep bar counts the
detectors done (`detectors 8 / 28`).

## Finishing a job from the workstation (server output)

A job that ended on the server with detectors skipped (weights missing
there) or that crashed at its end (older code) is completed here, without
matching the rest again: Tools → **Finish a job…** (or
`python automatch_job.py finish V:\ICIGDev\GPUPOC\output\output1066
--share-local V:\ --share-server /maintenance/ [--device all] [--rerun
missing|failed|all]`). Every finished detector is reused from the job's
summaries (its server paths mapped onto the folder as seen here), the
skipped ones run again on this machine's weights, and the truth comparison,
the cross-check, `RIVAL_FINAL` and `RIVAL_BEST_FINAL` are made afresh with
the current code. The server's own settings file is kept as
`job_used_server.json`. The benchmark's `BENCH_SUMMARY.csv` also shows each
detector's median minutes per pass, to weigh its result against its cost.

**Windows per sensor** (with a truth file: the larger one once its largest
error is above the level): MV 1024 / 2048 above 20 km; HS 512 / 1024 above
40 km; HV 512 / 1024 above 80 km; ML 512 / 1024 above 30 km; C3 1024 / 2048
above 20 km (`SENSOR_WINDOWS`). The run window logs the choice.

**Run auto (by distortion)** (run window) runs the fastest preset, reads its
rigid share (the share of consistent points that fit one offset for the whole
scene, at the coarsest agreement level) and goes on: 80 % or more -- stop,
little distortion; 40-80 % -- fast; under 40 % -- medium (one cache,
so only the added detectors run). The choice is in `AUTO_PRESET.txt`.

## Hyperspectral cubes: which band (auto_bands)

The good bands of a G1A HS/HV cube change from image to image. In one, the
first bands are poor and those around 50 are crisp. In another, everything
above 40 is junk. `auto_bands: N` (GUI: *Auto bands*) matches only the N
crispest bands: those with the most fine detail above their noise. No
reference is needed. It applies to
rasters when `channels` is `[]`; ticked channels win.

How each band is scored:
- **noise**: the pixel noise on six full-resolution 256 px blocks, measured
  with a kernel that cancels flat areas, ramps and most edges (Immerkær).
  Striping (column and row gains) is added to it.
- **signal**: the spread of the band's own values (p98 − p2), with the noise
  taken out.
- **detail**: fine features 2–6 px across (a difference of Gaussians), with
  the share of the noise and the striping taken out.
- **sharpness** = detail / signal: how much of the band's contrast is in
  edges and small features rather than in broad shading.
- **detail dB** = 20·log10(detail / the noise's detail).
- **score** = 100 × sharpness × d² / (d² + 4), where d is the detail over the
  noise's detail (half weight at 6 dB). Bands are ranked by this score.
- **SNR dB** (signal / noise) is shown for reference only. It ranked a
  soft, hazy band 3 of a G1A HV cube above a band 30 ten times crisper:
  smooth bands have almost no measurable noise.
- A band with no signal above its noise, or less than half of the best
  band's data, scores 0. A band whose detail does not beat its noise
  (detail dB ≤ 0) is never picked.
- The picks are at least 1/30 of the band count apart (6 bands in a
  180-band cube), so a top-3 is not three neighbours of one peak.

`auto_bands_range: [1, 70]` (GUI: *within bands* `1-70`) limits the search.
In G1A HS/HV cubes the good bands are usually within the first 60–70 of 180,
and a third of the bands is scored in a third of the time.

The scores are written to `BAND_QUALITY.csv` in the output folder and the
log. **Pack for server** picks the bands on the workstation and writes them
into the server's settings as `channels`. The server then runs exactly the
bands preflight showed, and `BAND_QUALITY.csv` goes into the pack. The image
footprint comes from the picked band; a band with no valid pixels (a corrupt
band 1) is passed over. Preflight prints them too, so a server preflight shows the pick before
a long run. With more than 20 bands, `channels` `[]` and `auto_bands` 0,
preflight warns that every band will be matched.

The score measures image quality, not the spectral match to the reference.
Among bands of similar score, the one closest to the reference's band (e.g.
Landsat red / NIR) may match better.

## A local reference set for the G1A region

G1A sees India and its neighbours only, so a job never needs the rest of a
global reference set; scanning the whole share each time is the slow part
of building pairs. Copy the region once:

    python automatch_job.py refsubset Y:/RefImagesNRSC/L8Ref D:/refs/L8Ref_G1A --dry-run
    python automatch_job.py refsubset Y:/RefImagesNRSC/L8Ref D:/refs/L8Ref_G1A [--per-tile 1]

- **Region:** `--region 40 -10 110 45` (lon/lat) by default; every
  reference whose footprint meets it is copied.
- **`--per-tile N`:** keep only the newest N dates of each Landsat
  path/row (your set has two or three per tile; each date is its own pair
  in a job).
- **`--dry-run`:** the count and total size, nothing copied. Run this first:
  pan tiles are large.
- **Footprints:** each copy gets a `<name>.met` sidecar with its footprint,
  so the local folder needs no index and is scanned in seconds. A second
  run copies only what is new; `REFSUBSET.csv` lists what was taken.
- Point the jobs' reference folder at the local folder.
- **Hull cache:** independently, each reference's valid-data outline is
  now computed once and kept in `~/.automatch/ref_valid_hulls.json`
  (`AUTOMATCH_REF_CACHE` to move it), shared by every job, channel, window
  size and GPU worker.

### Building the pairs (the cache)

Each reference that meets the scene is cropped and warped onto the input's
grid, beside a crop of the input (`_cache/.../pairNNN_s1.tif`,
`pairNNN_nisar.tif`). With ~50 Landsat pan references (15 m) a job, this was
the longest step of ML, HV and HS jobs: GDAL's bilinear warp widens its
kernel by the size reduction, so every 15 m pixel was visited about four
times, at 1170 m as much as at 45 m. The pairs are now built faster, with
the same grid:

- **Only the window** of the reference around the crop is read, at its own
  data type, in strips (each reference was read whole, as float, before).
- **A block average first** when the reference is much finer than the
  input: k x k reference pixels (k = the reduction / 4: 3x3 for HS, 5x5
  for HV, 19x19 for ML; none for MV) are averaged, data pixels only, then
  the same bilinear warp. The kernel is about 1.5 % wider; on test scenes the
  values agree with the original way within 0.1 % of their range. At no
  reduction (MV) the crop is the same, pixel for pixel.
- **The input crop** is no longer resampled onto its own grid (an
  identity, ~4 s a pair at 45 m); it is the same, pixel for pixel.
- **Several references at a time** (up to 4, one per CPU; fewer when the
  free memory would not hold them), the warp on the remaining CPU threads.
  The valid-data outlines of references not yet in the hull cache are
  scanned several at a time too.
- On a 4-CPU test machine, 8 references took 6 s instead of 61 s (HV,
  315 m), 5 s instead of 64 s (ML, 1170 m) and 21 s instead of 110 s (MV,
  45 m).

The log says how long it took: `[Preprocessor] 54 of 54 pair(s) in 0.6 min
(4 at a time, ...)`. A resumed job reuses pairs built the original way.
`cache_workers` (0: automatic) sets how many at a time, and
`fast_reference_prep: false` goes back to the original way (one at a time,
each reference read whole).

## Output → RIVAL

```
<output>/RIVAL_BEST_<scene>_<channel>.csv   best run per channel (highest consensus score)
<output>/rival/RIVAL_<scene>_win<W>_nf<N>_<channel>_to<ref>_<detector>_<matcher>_r<thr>.csv
<output>/rival/..._detail.csv               same rows + detector/RANSAC/chip provenance
<output>/RUN_MANIFEST.csv                   every run: status, coarse offsets, mean dE/dN, RMSE, CE90
<output>/automatch.log
```
Columns are RIVAL's export layout: `In_X, In_Y, Ref_X, Ref_Y, DX_Err, DY_Err,
Row, In_Lon, In_Lat, Ref_Lon, Ref_Lat`. In = the assessed image, Ref = the
reference, in the working CRS (the input's projected CRS, or the UTM zone of
its centre when the input is in lon/lat, the same rule RIVAL uses). DX/DY =
In − Ref. In RIVAL: load the input raster and the reference folder, then
*Load CSV*; RIVAL recomputes RMSE and CE90 itself.

### Cloud masking a finished job (cloudfilter)

A job that ran without cloud masking need not be matched again:

```bash
python automatch_job.py cloudfilter <job folder | folder of jobs> [--jobs 335-366]
    [--method auto|vnir|ir|swir|omnicloudmask|csmask] [--classes 1] [--dilate 2] [--device cuda:0]
    [--share-local V:\ --share-server /maintenance/] [--top 10 --min-agree 3]
```

The cloud mask of the job's input is made with the job's own cloud settings
(the method per sensor, radiance scale and unit; `--method` overrides), every
the method goes by the sensor where the job chose none: MV OmniCloudMask on
bands 5, 4, 6 (`--mv-bands`), HV VNIR, HS SWIR, ML infrared tests), every
match whose input position lies on cloud is left out, and the job is scored
again into `<job>/CLOUDFREE/` (the job's own files are not touched):
`RIVAL_CROSS_<band>.csv` (the file for RIVAL), `TRUTH_RANKING.csv`,
`TRUTH_BY_DETECTOR_MATCHER.csv`, the mask and its quicklook, and
`CLOUDFREE_SUMMARY.csv` (cloud %, share of matches rejected, best
configuration and RMSE before and after). A folder of jobs gets
`CLOUDFREE_ALL.csv`. The input image must be reachable from where it runs.

The benchmark takes these in with `--cloud-free` (GUI: *cloud-free* in
Benchmark & cross-check): each job is filtered (or its `CLOUDFREE/` read
back), `BENCH_JOBS.csv` and `BENCH_DETECTORS.csv` gain `cloudfree_*` columns
beside the unfiltered results, and `BENCH_DETECTORS_CLOUDFREE.csv` /
`BENCH_SUMMARY_CLOUDFREE.csv` are the same tables from the filtered points.

## Errors of kilometres

Windows compared at the same map position cannot match when the error is
2–30 km (a 1024 px window at 10–20 m is only 10–20 km wide). So:

1. References are searched, and cropped, **`max_expected_error_m` beyond** the
   declared overlap.
2. Per image/reference pair, a **coarse offset** is estimated at ~60 m (at
   the image's own pixel size when that is coarser, and coarser still for
   very large pairs): the selected matcher first (robust 2-D mode of all
   match offsets), then phase correlation of gradient magnitude, then
   `initial_offset_m` if given. All pairs share one image, so the estimates
   are then checked against each other. First the matcher's own: offsets
   are grouped with their neighbours (within 5 km, plus 50 m per km between
   the pairs, which the scene's own distortion needs), each group weighing
   its matches. When the heaviest group outweighs every other at least
   twice and rests on a well-supported matcher offset, matcher offsets
   outside it are replaced by the nearest group member's (`from-pair-N
   (matcher outlier)`; job 325: XoFTR had five pairs 19–51 km off on 8–13
   matches). Then a phase-correlation offset more than 5 km (or 3 x
   `search_margin_m`) from every offset the matcher measured is replaced by
   the nearest matcher pair's offset, as a failed pair is
   (`from-pair-N (phasecorr disagreed)` in the log).
   When the pairs still differ by more than half of `max_expected_error_m`,
   the log warns. Every estimate is written to `raw_matches_*/COARSE_OFFSETS.csv`.
   **One coarse offset per channel, for every detector** (`coarse_shared`,
   on by default). The offset belongs to the image, not to the detector. It
   is measured once, by a panel of up to three of the job's detectors that
   are best at it: TopicFM, MINIMA-RoMa, LoFTR, GIM-RoMa, ALIKED-LG, SFD2,
   DISK, SIFT, in that order; `coarse_detectors` names them instead.
   - Each pair keeps the panel's best-supported estimate, and the checks
     above run on the pooled set. Every detector then gets the result.
   - It is written to `COARSE_SHARED.csv` in each sweep's channel folder.
     It is cached in the pair cache (`COARSE_SHARED.json`) while the coarse
     settings, panel and pairs stay the same. With `coarse_cell_km` set, every
     window size reuses it; with 0, the cell follows the window size.
   - A panel detector without weights is skipped.
   - Why: when each detector measured its own offset (job 342, G1A HS), 18
     detectors whose coarse matcher found nothing borrowed phase-correlation
     guesses. They put 34 of 55 pairs 60–110 km off, so their windows
     compared ground that does not match. `coarse_shared: false` brings back
     per-detector offsets.
   - A coarse matcher that runs out of GPU memory retries once at twice the
     coarse pixel (job 346, RDD on a 16 GB card).
   - **Errors that change across a long scene.** With 6 or more measured
     pairs spanning 50 km or more, a plane is fitted through their offsets.
     Pairs more than 25 km from any measured pair take the plane's value,
     with a search margin that widens with that distance, instead of copying
     the nearest pair. A phase-correlation offset that agrees with the plane
     is kept. The plane is only used when it fits the measured pairs within
     5 km. Why: job 347/359 (G1A HV, ~800 km) had errors growing from +49 km
     in the west to +77 km in the east. Only western pairs were measured, and
     eastern pairs copying them were up to 27 km wrong.
   - An estimate longer than `max_expected_error_m` is refused. The
     references are only searched that far, so such a match lies outside the
     search (job 356: one pair's 167 km offset, with a 150 km buffer, had been
     given to all 23 pairs). When the shared offset rests on fewer than 3
     measured pairs, the log warns. Then a RIVAL point as `initial_offset_m`,
     or other `coarse_detectors`, may be needed.
3. Fine windows read the reference **shifted by that offset and padded by
   `search_margin_m`**. The final errors are measured from the matched
   coordinates themselves, so they contain the full offset.

The reference is reprojected onto a grid **snapped to the input's pixel grid**
(same origin modulo one pixel). With an arbitrary sub-pixel phase between the
two grids, integer-precision keypoints split the measured offset between two
values either side of the truth.

RANSAC thresholds and consensus tolerance are given **in pixels** of the
working resolution (the input's native resolution unless `target_resolution`
is set), so the defaults suit any pixel size.

**A folder as the input.** A G1A product folder (the tif with its .txt / .xml
metadata), or the request folder above it (e.g. `X:\DPS\G1A\269715041`),
can be the input. The run, preflight and Pack use its GeoTIFF and read the
metadata beside it. Masks, cloud, browse and quicklook images are left out;
if several images remain, the largest is used and the log names the others
(choose the file itself for another). Pack copies the product's .txt / .xml
files with the image. A folder holding an .h5 is still read as a NISAR scene.

**NISAR with a reference per polarisation.** `reference_dir_copol` (GUI:
*Co-pol reference (HH / VV)*) and `reference_dir_crosspol` (*Cross-pol
reference (HV / VH)*): the co-pol channels (HH, VV) are matched against the
first collection, the cross-pol ones (HV, VH) against the second; a channel
without its own folder (compact pol RH / RV, or a pol whose folder is empty)
uses `reference_dir`, which may stay empty when both are given. Each pol's
outputs are named after its folder (`HH_to<co folder>`, `HV_to<cross
folder>`, e.g. `HH_toS1VVmosaic`). The preflight reads each folder and checks
its footprints reach the scene; Pack takes each to the server under
`reference/<its name>` (only the references within reach, as for
`reference_dir`) and points the settings there.

**NISAR: no distortion.** `consensus_model: auto` (the default) takes
`constant` for a NISAR input: every chip must agree with the one most common
error (the NISAR rule), no error surface; the log says so. Choose `surface`
to allow distortion. A NISAR product name (~90 characters) is shortened in
cache paths (its first 40 characters and a hash): it came three times into a
cache path of 320 characters, past Windows' 260, and the amplitude raster
could not be written (job of 2027-01-01). Names up to 80 characters, G1A's
among them, stay as they were, with their caches. Each worker writes the
amplitude raster under its own partial name, so two workers, or a partial
file left by a run that died, no longer stop it.

**A tif chosen itself** gets its metadata from its own folder only (not the
folder above or beside it): .txt / .xml files named after the product (its
G1A ID, or the tif's name). A generic name such as `BAND_META.txt` counts only
when that folder holds no other image, so one product never takes another's
metadata. Pack copies the files it finds.

An input in lon/lat (a G1A `_ort` / `_sys` product: its pixel size is in
degrees) takes its working resolution, in this order, from:

1. **The product's .txt metadata** beside the input (its folder, then the one
   above): `OutputResolutionAcross = <m>`.
2. **The product's .xml metadata:** `OUTPUT_RESOLUTION`.
3. **The tif:** its `OutputResolutionAcross` / `OUTPUT_RESOLUTION` tag, else
   its lon/lat pixel measured in metres on the UTM grid it is warped onto.
4. **Only if none of these can be read,** the sensor's pixel size as set in
   RIVAL:

   | Sensor | Pixel size | Bands |
   |---|---|---|
   | MV | 42 m | 6: 485–860 nm |
   | HS | 191 m | 256: 900–2500 nm |
   | HV | 320 m | 158: 375–1000 nm |
   | ML | 1180 m | 6: 7350–13250 nm |

Before this, such inputs ran with 10 m. RANSAC and the detectors' agreement
then allowed only 10–15 m on 191–320 m pixels, so the cross-check was never
reliable and auto never passed on HS / HV. The run, preflight and Pack log the
resolution chosen and where it came from. Results from the old 10 m runs are
not reused.

## Errors that vary across the scene (internal distortion)

Scenes with a large scale or warp error do not have "an" error: in the manual
RIVAL points seen so far the east-west error ran from 17 to 40 km across one
scene, and from -8.6 to +3.9 km across another. The tool treats the error as
a field:

- **Coarse offsets per cell.** The coarse stage estimates the offset in a grid
  of cells about one window wide (`coarse_cell_km`, 0 = one window) and each
  window reads the reference at its own interpolated offset. The field is
  written to `raw_matches_*/COARSE_FIELD_pair###.csv`.
- **Search margin per window** grows by how much the offset changes between
  the window's centre and its corners.
- **Chip consistency against a surface** (`consensus_model: surface`, what
  `auto`, the default, takes for every input but NISAR; NISAR takes
  `constant`: no distortion). Chips are compared with a robust smooth surface through all chips'
  errors (`consensus_surface`: auto picks affine / bilinear / quadratic /
  biquadratic from the chip count), with a tolerance that adapts to how well
  the surface fits, and against their neighbours when it cannot fit closely.
  `constant` (the NISAR rule: agree with the most common error) keeps only the
  chips near that value when the error varies -- on a synthetic 6 % scale
  error it kept a handful of 25 windows. `none` keeps every chip that passed
  RANSAC.
- **Distortion summary** in `RUN_MANIFEST.csv` and the GUI results: error range
  (`dE_min_m`..`dE_max_m`, `dN_min_m`..`dN_max_m`), an affine fit of the error
  over the scene (`affine_dE_m`, `affine_dN_m` at the points' centroid,
  `affine_rot_deg`, `affine_scale_E_ppm`, `affine_scale_N_ppm`,
  `affine_shear_ppm`) and `affine_resid_rmse_m`, the distortion left after the
  best affine correction.

How to read the results:

1. The per-point errors in the RIVAL CSV *are* the result. Load it in
   `DPQED_rival.py` (or `quiver.py`) to see the field; a mean, RMSE or CE90
   over such a scene mixes different errors and describes no single place.
2. `affine_*` says how much is a simple rotation / scale / shear (a sensor or
   projection model error that a first-order correction removes);
   `affine_resid_rmse_m` says how much is left for a higher-order model.
3. Keep windows small enough that the error is close to linear inside each one
   (per-window RANSAC fits an affine); where the error curves strongly, try
   smaller windows in the window-size sweep.
4. With a manual GCP CSV the consensus score uses each chip's distance from
   the GCP-fitted error surface, which is the most direct check of the result.

## Detectors

`python automatch_job.py detectors` (or the GUI's list) shows the whole
catalogue: what can be selected, and every imcui row that is not offered with
the reason.

**kornia first.** Detectors: `sift`, `disk`, `dedode`, `aliked`, `xfeat`,
`xfeatstar` (XFeat* semi-dense), `keynet` (with or without AffNet), `dog` (DoG
keypoints with a learned descriptor: HardNet, HardNet8, SOSNet, HyNet or
TFeat, AffNet on/off), `gftt` and `hessian` (GFTT- / Hessian-AffNet-HardNet),
`loftr`.

Matchers run by default: `smnn`; `ada` (AdaLAM) for every sparse detector;
`lgm` (LightGlue) for SIFT, DISK, DeDoDe (`dedodeb`/`dedodeg` weights from the
descriptor), ALIKED, KeyNet and DoG-HardNet. kornia's LightGlue cannot run
XFeat, so XFeat has no `lgm`. Offered but run only when ticked: `mnn` (mutual
nearest neighbour), `snn` (ratio test), `nn` and `fginn`. On a synthetic pair
shifted by (7, −4) px every detector recovered the shift with every matcher.
AdaLAM uses kornia's own defaults (search expansion 4, 128 iterations, min
confidence 200); the NISAR-S1 pipeline's 1 / 2048 / 1000 can be set in
Configure….

A detector whose class the installed kornia lacks is not offered on that
machine (kornia 0.8.1 has no ALIKED or XFeat); imcui's version of it is
offered there instead, and `detectors` / the env check list it as
"not available here".

**imcui adds only what kornia lacks.** The catalogue is the full matrix
(`imw_configs.py`): SuperPoint + LightGlue / SuperGlue / mutual-NN, R2D2,
RoRD, D2-Net, ALIKE, SFD2, RDD, LiftFeat, RIPE, DarkFeat, LANet (each with
mutual-NN), MINIMA-LoFTR / -RoMa, XoFTR, OmniGlue, GIM-RoMa / -DKM, eLoFTR,
ASpanFormer, TopicFM, RoMa, DKM, DaD-RoMa, RDD-dense and XFeat+LightGlue. Rows
kornia covers are refused, each with the kornia replacement named (DISK/ALIKED
/SIFT LightGlue → `disk`/`aliked`/`sift` with `lgm`; `hardnet-nn`,
`sosnet-nn` → `dog` with that descriptor and `mnn`; `rootsift-nn` → `sift`;
`dedode-nn` → `dedode`; AdaLAM rows → `ada`; `loftr` → `loftr`;
`xfeat-dense` → `xfeatstar`). MINIMA and GIM rows are always offered: kornia
does not ship those weights. Rows missing from the installed imcui are listed
as such.

### Detector and matcher parameters

In the GUI, **Configure…** on a detector's row opens its parameters. Tick
several choices, or type a comma-separated list, to try each value:

| Detector | Parameters |
|---|---|
| `sift` | RootSIFT on/off, upright on/off, response threshold |
| `disk` | weights: depth / epipolar |
| `dedode` | detector weights × descriptor weights, as listed by the installed kornia (0.8: L-upright / L-C4 / L-SO2 / L-C4-v2 × B-/G- upright / C4 / SO2; G-* load a 1.2 GB DINOv2-L) |
| `aliked` | model t16 / n16 / n16rot / n32, detection threshold, NMS radius |
| `xfeat` | detection threshold |
| `keynet` | AffNet on/off, upright on/off, response threshold |
| `dog` | descriptor HardNet / HardNet8 / SOSNet / HyNet / TFeat, AffNet on/off, upright on/off, response threshold |
| `gftt`, `hessian` | upright on/off |
| `loftr` | weights: outdoor / indoor / indoor_new, coarse match threshold (kornia default 0.2) |
| LightGlue (`lgm`) | filter threshold, depth confidence, width confidence |
| AdaLAM (`ada`) | search expansion, RANSAC iterations, min confidence, min inliers, refit, mutual-NN seeds |
| SNN (`snn`), FGINN (`fginn`) | ratio threshold; FGINN also spatial threshold and mutual check |
| imcui models | detection / match threshold, plus each model's own settings read from the installed imcui |

- Every combination of **detector** values runs as its own variant, named
  after the values that differ from the default (`sift-rs0` = RootSIFT off,
  `dedode_L-C4-v2_B-upright`, `aliked_aliked-n16-dt0p3`). Variants compete
  with each other and with the other detectors for `RIVAL_BEST_*`.
- **Matcher** values (LightGlue, AdaLAM) add matching passes inside one
  variant (`lgm`, `lgm_lf0p2`, …) and compete in that variant's consensus,
  like the SMNN thresholds.
- Preflight shows how many matching passes the job will make. Only one model
  is loaded at a time, whatever the number of variants.

The same thing in a job file:
```json
"detector_params": {
  "sift":   {"rootsift": [true, false]},
  "dedode": {"detector_weights": ["L-C4-v2"], "descriptor_weights": ["B-upright", "G-upright"]},
  "disk":   {"checkpoint": ["depth", "epipolar"], "lgm.filter_threshold": [0.1, 0.2]}
}
```

**What "best" means.** Without a manual GCP CSV the consensus score is the
number of matches that agree with each other, which favours dense matchers
and high keypoint counts. With `manual_gcp_csv` the score uses each chip's
distance from the GCP-fitted error surface, which is the better basis for
choosing between variants.

## Which detector + matcher is most accurate? (ground truth)

Give the manually measured points (a RIVAL CSV such as `manual_pts_rival.csv`:
`In_X … In_Lon, In_Lat, Ref_Lon, Ref_Lat`) as **Ground truth CSV** (`truth_csv`).
A manual GCP list without a header row (the NISAR team's `truth.dat`) is read
too: per line, tab- or space-separated, id, line, pixel, line, pixel, the
input point's northing, easting, latitude, longitude, the reference point's
line, pixel, northing, easting, latitude, longitude, then height, two more
numbers, the reference chip and Y / N (rows marked N are left out). The
truth folder finds `.dat` files as it finds `.csv` and `.txt`.
After the run, **every configuration each detector ran** -- detector variant ×
matcher × matcher setting × RANSAC setting, not only the one the consensus
picked -- is scored against it:

- at each truth point the configuration's own error is estimated from its
  matches within `truth_radius_m` (5 km): a robust plane through them,
  evaluated at the truth point, so the error gradient of a distorted scene
  does not bias it (the median of the neighbours did: on a synthetic scene
  with a 60 m/km east-west gradient it scored points that are accurate to
  17 m at 82 m RMSE, the plane at 8 m; `compare --local median` gives the
  earlier rule). Without neighbours, its robust error surface; points outside
  its coverage are listed as extrapolated and not scored. Truth errors are
  recomputed from the lon/lat columns in the working CRS, so the truth file's
  own X/Y grid does not matter;
- `TRUTH_BY_DETECTOR_MATCHER.csv`: each detector + matcher at its best setting,
  with the bias (mean dE, dN) and the largest disagreement. Ranked: the
  configurations that reach at least half of the truth points first, among
  them the lowest RMSE of (tool − truth), then the most points reached. (The
  number reached used to come before the RMSE, and on job 315 a GFTT + NN
  set 63 km off at all 8 points ranked above sets within 250 m at 6 of 8.)
  A warning follows the ranking when rank 1 is more than 1 km off while a
  configuration reaching fewer points (at least 2) is three times closer:
  the matches then cover only part of the scene (job 343: 1.1 km at 5 of 9
  points against 179 m at 2 of 9), and no configuration is reliable across it;
  `TRUTH_RANKING.csv` has every configuration, `TRUTH_POINTS.csv` every
  configuration × truth point; `PERFORMANCE.csv` follows the same order;
- the GUI shows the ranking when the run ends and adds `truth_rmse_m` to each
  result row; `RUN_MANIFEST.csv` gets the same columns;
- `RIVAL_TRUTH_BEST_<channel>.csv`: the points of the configuration ranked
  first, for RIVAL. With ground truth, `RIVAL_BEST_*` is that file; the pick
  of the chip consensus is kept as `RIVAL_CONSENSUS_BEST_*` (on the first G1A
  scene the consensus picked a DeDoDe set 13 km off the truth: many
  consistent but wrong matches outvote the right ones).

Existing results can be scored again, e.g. with more truth points, without
matching again:
```bash
python automatch_job.py compare <output> --truth manual_pts_rival.csv [--radius-km 5] [--chips all]
```
To choose a detector + matcher first and fine-tune later: tick all detectors
and all matchers (including the optional ones), keep one window size and one
RANSAC setting, and read `TRUTH_BY_DETECTOR_MATCHER.csv`. The ground truth is
used for evaluation only; it does not steer matching or the consensus.

**Manual GCP CSV is a different input**: NISAR-style GCPs (`scan, pix, Map_X,
Map_Y, Map_X_ref, Map_Y_ref`) that steer the chip consensus. A RIVAL file
there is refused by preflight; leave it empty when choosing a detector +
matcher (the same file in both fields would score the consensus with the
points that picked it). If a run's consensus did not complete, `compare`
rebuilds it from the saved matches, so the run can still be ranked without
matching again.

### Ground truth per band

Truth points measured on one band can be kept in one file per band, named
with the band as a suffix: `pts_band4.csv`, `pts_band5.csv` (also `_B4`,
`_b4`, `_4`). Set `truth_csv` to any one of them: a band whose own file
exists is scored against that file; the others use the file given.
Preflight lists which band gets which file, and `TRUTH_*` outputs carry the
band's own points. A file without a band suffix applies to every band.

## Cross-check between detectors (RIVAL_CROSS)

In the GUI these settings are in *Benchmark & cross-check…* (top, agreeing,
keep, cell, tolerance, *points for RIVAL*, the share mapping for jobs on the
server); the folder may be one job or a folder of jobs.

**The file for RIVAL is `RIVAL_FINAL_<band>.csv`**: at most `cross_max_points`
(500; *points for RIVAL* in the GUI, `--max-points`) of the cross-checked
points, spread over everything they cover: a grid as fine as gives that many
occupied cells, and of each cell the one point closest to the offset the
points there agree on. Dense areas are thinned, sparse areas keep their
point. `RIVAL_CROSS_<band>.csv` stays the full set (it can hold thousands).
`python automatch_job.py cross <job folder> --max-points 300` makes it for a
finished job without matching again (no GPU is used; `--device cpu` is
accepted). The best single configuration gets the same:
`RIVAL_BEST_FINAL_<scene>_<band>.csv` beside `RIVAL_BEST_<scene>_<band>.csv`.

A single configuration can be consistently wrong: many matches on the wrong
ground pass its own RANSAC and chip consensus. After every run, and after
compare, the top `cross_top_n` configurations (default 10 since 2027-01-01,
one per detector; 5 before) are checked against each other:

- **Choosing the top N:** with ground truth they follow `TRUTH_RANKING.csv`.
  Without it, they are the configurations that agree most with all the
  others; a detector that is 20 km off everywhere does not get in, however
  many matches it has.
- **Agreement per cell:** the scene is cut into `cross_cell_km` cells
  (default 25 km). In each cell every top configuration with matches gives
  its median offset. The cell counts when `cross_min_agree` of them (default
  3; 0: 3, or more than half when fewer than 5 are compared) lie within 1.5 ×
  the RANSAC threshold (3 px by default) of
  their common median. The chip-consensus tolerance is not used, because
  jobs set it loosely (job 364: 31.5 km) and then nothing would be filtered.
- **The least distorted per cell:** of the configurations that agree in a
  cell, only the `cross_keep_per_cell` (default 3) whose matches scatter
  least there give the points; that scatter reflects local distortion, noise
  and stray wrong matches. `CROSS_CELLS` lists their scatter and how far
  apart their medians are.
- **Stray points:** within each kept cell, points further than 3 × that
  cell's own scatter from the cell's centre are dropped. Distortion differs
  from cell to cell, so each cell is judged against itself, not against one
  scene-wide limit. `CROSS_CELLS` lists the cell's scatter and the points
  dropped.
- **Reliable or not:** a job counts as reliable when at least 15 % of its
  cells pass. In 34 earlier jobs, every job whose best single configuration
  was kilometres off kept 0–4 % of its cells, and the good ones 17–85 %.
  `CROSS_SUMMARY`, `CROSS_ALL` and the GUI table carry the flag.
- **Output:**
  - `RIVAL_CROSS_<channel>.csv` (+ `_detail.csv` naming each point's
    detector): the matches of the agreeing configurations in the kept cells.
  - `CROSS_CELLS_<channel>.csv`: every cell.
  - `CROSS_SUMMARY.csv`: the configurations used and, with ground truth, the
    truth RMSE of the cross-checked points.

GUI: *Cross-check top detectors* (Output & run tab) sets it for runs; 0
turns it off. On finished jobs it runs as part of **Benchmark & cross-check…**
(see Benchmark below). Choose a
job output folder, or a folder of them, then the top N, the agreement, the
cell size. Each job's ground truth is taken from its own settings
(`truth_csv` in `job_used.json`), with the server path translated to the
share as this machine mounts it. The results open as a table, one row
per job and channel, with the cross-checked RMSE beside the best single
configuration's. Double-click a row to open that job's folder.

Finished jobs, without rerunning:

```bash
python automatch_job.py cross <output folder>                        # full, from the match files
python automatch_job.py cross <output folder> --from-truth-points    # from TRUTH_POINTS.csv + TRUTH_RANKING.csv only
python automatch_job.py cross <folder of output folders> --batch     # every job; one table, CROSS_ALL.csv
```

In a shared output folder (`output/output359`, …), `--batch` takes only
finished automatch jobs. A job counts as finished when its folder has
`job_used.json` and `RUN_MANIFEST.csv`, and `[Job] done` ends its
`automatch.log`; compare jobs with `TRUTH_RANKING.csv` + `TRUTH_POINTS.csv`
count too. Running jobs are listed as skipped, and other tools' folders are
ignored. `--jobs "335-363, 370"` (GUI: *Jobs*) limits the check to those job
numbers. Another team's automatch jobs look like ours, so on the server's
shared output folder always give the jobs, best as a text file of them:
`--jobs log\OUR_JOBS.txt` (a job or range per line, `#` comments; GUI: the
*File…* button beside *Jobs*). Only the jobs listed are opened, nothing in
the others is read or written, for every command that takes `--jobs`
(filter, cloudfilter, cross `--batch`, collect, bench). A file that lists no
job, or a file name that is not there, is refused, never taken as every
job. `log/OUR_JOBS.txt` lists our 96 server jobs with ground truth above
1000 (from `log/SERVER_TRUTH_JOBS.csv`).

A folder that already holds a cross-check made with the same settings
(`CROSS_SETTINGS.json` beside `CROSS_SUMMARY.csv` /
`CROSS_FROM_TRUTH_POINTS.csv`) is read back instead of computed again. Runs
record theirs. It is computed again when the settings differ, when
`TRUTH_RANKING.csv` is newer (a later compare), or with `--recompute` (GUI:
*compute again*). CROSS_ALL.csv marks the rows read back.

`--from-truth-points` replays the check at the truth points: there the top
configurations' estimates are compared, and their median is used where
enough agree. It needs only the two small CSVs each job with ground truth
writes. Its tolerance defaults to 1.5 × the RANSAC threshold.

## Parallel match lines (a quality check without ground truth)

In a match image, good matches all move the same way and their lines run
parallel; bad matches point anywhere. `PERFORMANCE.csv` measures this per
detector and matcher:
- `parallel_share`: of all matches, the share whose displacement lies within
  the RANSAC threshold of their window's median displacement.
- `windows_parallel`: the share of windows where most are parallel.

The benchmark adds both to `BENCH_DETECTORS.csv`, with
`median_parallel_share` per detector in `BENCH_SUMMARY.csv`, so it can be
checked against the truth error. On the synthetic scene, 90–94 % of
matches are parallel; random matches give about 0 %.

## Two GPUs

- **One run over both GPUs:** set the device to *all GPUs* (Output & run;
  jobs: `device: all`, or `cuda:0,1`). The job does preflight and the
  cloud mask once, then starts one worker process per GPU, each pinned to
  its GPU. The workers share one queue of the detectors: a GPU takes the
  next detector as soon as it has finished (or skipped) one, so a GPU is
  never idle while detectors remain, e.g. when some fail in seconds for
  missing weights or some take much longer than others. The log ends with
  `detectors run per GPU: GPU 0: n, GPU 1: m`. Each finished detector is
  kept in `<sweep>/_units/<band>__<detector>.json`; with resume, a finished
  one is reused whichever GPU made it, and a failed one runs again. Both
  write into the same job folder (`POL_RUN_SUMMARY_gpu<n>.csv`,
  `RUN_MANIFEST_gpu<n>.csv`);
  the parent merges them into `RUN_MANIFEST.csv` and picks the best, runs
  the truth comparison and the cross-check as usual. Worker lines show as
  `[GPU n]` in the log. A job with one detector runs on the first GPU.
- **Two runs at once:** open two windows, one per GPU (each window picks
  its GPU and has its own queue), as before.
- **Cloud sweep and benchmark over both GPUs:** with *all GPUs* (or
  `--device cuda:0,1`) the sweep deals its images round the GPUs and the
  benchmark its job folders, one worker per GPU. The workers write
  `CLOUD_SWEEP_gpu<n>.csv` into one `<time>_sweep` folder, or
  `BENCH_JOBS_gpu<n>.csv` and the like, and the parent merges them into
  the usual files and summaries. A sweep of one image, or a benchmark
  whose jobs all land in one share, gains nothing from it.
- **The cloud test and the GPU service** take one GPU; with *all GPUs*
  they use the first.

## Thermal (ML) against an optical reference

A thermal image shares its edges with an optical one (coastlines, lakes,
rivers, field and city boundaries) but not their sign: by day land is
warm and bright, water cool and dark; by night the other way round, and
inland contrast collapses. The operational geostationary systems (GOES
ABI, Himawari, MTG) therefore register thermal images on shoreline chips
with edge or phase correlation, on the 10.8 µm window band. Here:
- **`window_prep`** (GUI: *window prep*, Output & run): what both windows
  of a pair become after the stretch. `auto` (default) uses `gradient`
  for ML and nothing for the others. `gradient` is the Scharr gradient
  magnitude with local contrast normalisation, so the detectors see edge
  strength, which has the same sign in both images. `invert` flips the
  input only. Tested: opposite-polarity synthetic images correlate at
  −0.9 raw and +0.9 as gradient.
- **Bands:** match ML's band 4 (10.8 µm), then band 5 (12.0) or band 2
  (8.5). Bands 1 (7.35 µm, water vapour) and 6 (13.25 µm, CO₂) see the
  atmosphere, not the ground; preflight warns when a job selects them.
- **Reference:** the evidence (NASA's ABI landmarking) matches thermal
  against Landsat's thermal band 10 rather than the panchromatic band.
  Thermal references would need to be added to the reference set.
- **Deep matchers:** vanilla SIFT / DISK / ALIKED / XFeat were trained on
  optical pairs. Cross-modal weights exist for the same architectures
  (MINIMA for RoMa / LoFTR / LightGlue, MatchAnything for ELoFTR; both
  Apache-2.0) and did best on aerial thermal-to-satellite benchmarks, but
  none has been evaluated at kilometre-scale thermal; not wired in.

## Clouds (OmniCloudMask)

`cloud_mask: on` (`omnicloudmask`, as older jobs say, means the same; GUI:
*Clouds*, Data tab) masks clouds before matching. `cloud_method` says how:
`auto` (the default) uses the physical tests of the next section, with no
model: VNIR tests for MV / HV, infrared tests for ML, SWIR tests for HS.
`vnir`, `ir`, `swir` or `omnicloudmask` choose one for every image.
OmniCloudMask did poorly on G1A MV, even with the brightness check below,
and is kept as an option. OmniCloudMask finds thick cloud,
thin cloud and cloud shadow (Wright et al., *Remote
Sensing of Environment* 2025; sensor-agnostic, MIT licence). Those pixels
are left out of matching: each band the job matches is copied with them set
to no data, and the job matches that copy.
- **Bands:** `cloud_band_choice` picks how. `spec` (the default) takes Red,
  Green and NIR by the band specs, which is what the model was trained on.
  `quality` takes the three crispest bands, whatever their wavelength; the
  model takes exactly three bands, so not four. `cloud_bands` names three
  bands and wins over both. By the specs:
  - **MV** (MX-VNIR: B1 485, B2 555, B3 650, B4 815, B5 725, B6 860 nm):
    B3, B2, B6.
  - **HV** (Hysis-VNIR, 375–1000 nm): the bands nearest 650, 560 and 860 nm.
  - **HS** (Hysis-SWIR, 900–2500 nm): none, so HS gets the SWIR tests
    (next section). `cloud_mask_from` adds the mask of the HV (or MV)
    product of the same pass, laid on by map coordinates (grown by
    `cloud_from_margin_px`, 10, for the few km their geolocation differs),
    where that product covers the HS image.
- **Contrast normalisation:** OmniCloudMask standardises each band per
  patch, so raw DN works. Before matching, each window is stretched (log,
  then `stretch_percentiles`, default the 1st–99th percentile) over its valid
  pixels only. With [1, 90] or [1, 85] (GUI: *Contrast stretch*, Output &
  run tab), the brightest tenth or more saturates, and the darker ground is
  spread over more grey levels. `stretch_mode: clahe` (GUI: *+ local contrast*)
  adds contrast-limited adaptive histogram equalisation after the stretch,
  so each part of a window gets its own contrast. In job 369 the bright
  clouds took the grey levels, the ground went nearly black, and most
  matches landed on cloud. CLAHE brings that ground up, but it also brings
  up texture inside clouds. Cloud masking, which takes the clouds out of
  the stretch altogether, is the main remedy. Masked cloud is
  no data, so it neither flattens the land's contrast nor yields keypoints.
- **Resolution:** the model runs at the image's own resolution, as its
  documentation asks. It is trained at 10–50 m; 180 m and 315 m are outside
  that range but work (below).
- **Masked classes:** `cloud_mask_classes`, default `[1]`: thick cloud
  only (2 thin cloud, 3 shadow; GUI: *mask thick cloud* / *+ shadow* /
  *+ thin + shadow*). The mask is grown by `cloud_dilate_px` (2).
- **Bright clouds only** (`cloud_refine`, on by default):
  - **Why:** the model standardises each band per 1000 px tile. In a
    cloud-free tile the brightest ground then looks like cloud, and on G1A
    MV it took water and vegetation for cloud at every confidence from 0.2
    to 0.9.
  - **The check:** its clouds are kept only where they are bright, above
    the `cloud_bright_pct` (90th) percentile of the clear ground in both
    visible bands. `cloud_min_blob_km2` can also drop patches smaller than
    a size. It is 0 by default: clouds come in every shape and size, so
    every pixel is judged on its own.
  - **Shadows:** kept only within `cloud_shadow_near_km` (10 km) of
    cloud.
  - **What is reported:** the log says what the model said and what the
    check removed. `CLOUD_QUICKLOOK_MODEL.png` beside the quicklook is the
    model's own result.
- **Confidence:** a pixel is cloud only when the model gives
  P(thick) + P(thin) ≥ `cloud_min_confidence` (0.7), and shadow only when
  P(shadow) reaches it; otherwise the pixel is clear. The plain most-likely
  class took haze and bright ground for thin cloud on G1A MV. On the
  Sentinel-2 test, false clouds fell from 5.3 % at 0.5 to 2.7 % at 0.7 and
  1.2 % at 0.85, at the cost of missing more thin cloud edges.
- **Checks:** `CLOUD_INFO.json` gives `dark_cloud_pct`, the share of cloud
  pixels darker in red than the median clear pixel. Real clouds are
  brighter, so above 20 % the log warns that ground is probably being taken
  for cloud (with the bright-blob check on, little such cloud is left).
  `CLOUD_QUICKLOOK.png` in the
  output folder shows false colour (NIR, red, green) with thick cloud purple,
  thin yellow and shadow blue.
- **Outputs and reuse:** the mask (`CLOUD_MASK.tif`) and its statistics are
  kept in the job's cache and reused for the same image. `CLOUD_INFO.json`
  in the output folder gives the cloud and shadow %.
- **Installation:** `pip install omnicloudmask==1.8.0` in the job's
  environment. Its two weight files go into `<weights folder>/omnicloudmask`
  (or `cloud_model_dir`), from https://huggingface.co/NickWright/OmniCloudMask:
  - `PM_model_OCM_7.97_R_G_NIR_3_smp_regnety_004.pycls_in1k_PT_state.safetensors`
  - `PM_model_OCM_7.97_R_G_NIR_3_smp_edgenext_small.usi_in1k_PT_state.safetensors`

  Preflight names anything missing, and a job never matches clouds without
  saying so.
- **Testing the mask alone, without a matching run:**

      python automatch_job.py cloud <image> --out <folder> --conf 0.5 0.7 0.85
          [--bands 3 2 6 | --choice quality] [--from <HV image of the same pass>]
          [--model-dir <weights>/omnicloudmask] [--device cpu]
          [--model-only | --bright-pct 90 --min-blob-km2 1 --shadow-near-km 10]

  (GUI: *Cloud mask test…*; its output folder defaults to the job's output
  folder, not the image's.)
  - **One model pass:** the model runs once for all the thresholds.
  - **One folder per run,** named by when it ran and its bands, e.g.
    `20261028_101500_bands_3-2-6/`. No run overwrites another, whether it
    used other bands or other settings.
  - **In each folder:** every threshold has its `conf_<c>/CLOUD_MASK.tif`,
    `CLOUD_QUICKLOOK.png` (thick cloud purple, thin yellow, shadow blue),
    `CLOUD_QUICKLOOK_MODEL.png` (the model alone) and
    `CLOUD_PARAMS_<time>.txt`. The params file records how the mask was made
    (image, bands and wavelengths, confidence, the bright-blob settings,
    model weights, device, code version) and what it found.
  - **`CLOUD_TEST_ALL.csv`** in the output folder lists every run made
    there: cloud, thick, thin and shadow %, what the model alone said, what
    the bright-blob check removed, and `dark_cloud_pct`.
  - **The GUI** shows the runs newest first, each quicklook beside the
    model's own.
  - **A job with cloud masking** also writes `CLOUD_PARAMS_<time>.txt` into
    its output folder, with what it masked and how far it grew the mask.

  On the GPU service, use
  `<image>,<reference folder>,<mode_cloud.json>` with
  `{"mode": "cloud", "cloud_test_confidences": [0.5, 0.7, 0.85]}`. The
  job's other `cloud_*` settings apply (`cloud_mask_from` for HS), and the
  results go to `<output>/cloud_test/`.
- **Benchmark: every combination** (`automatch_cloudsweep.py`; GUI: *Cloud
  sweep…*):

      python automatch_job.py cloudsweep <image> [<image> ...] --out <folder>
          [--conf 0.6-0.99:0.1] [--crisp 6] [--no-spec] [--bright 60-90:5]
          [--blob-km2 0.25 1 4] [--shadow-km 5 10 20]
          [--reference <mask .tif | outlines .geojson / .shp> ...] [--images grid|all|none] [--sheets]

  - **Ranges:** `lo-hi:step`, keeping the end (`0.6-0.99:0.1` = 0.6, 0.7,
    0.8, 0.9, 0.99), or a list.
  - **Band sets:** the spec bands, plus every 3 of the N crispest (MV: all
    20 combinations of its 6 bands).
  - **What runs:** the model runs once per band set. Every threshold, and
    every brightness × blob × shadow setting, is applied to its
    probabilities on an overview (at most 2048 px). The model alone is
    included each time.
  - **Cost:** on MV, about 21 model runs, then minutes, for about 7000
    combinations per image.
  - **Per combination** (`CLOUD_SWEEP.csv`): cloud, thick, thin and shadow
    %, the masked share, cloud blobs, `dark_cloud_pct` and
    `brightness_gap`. The gap is how far the clouds' median brightness
    stands above the clear ground's 95th percentile, in robust standard
    deviations.
  - **Quicklooks, one PNG per combination:** in `<image>/<band set>/`, e.g.
    `conf0.7_model.png` and `conf0.7_bright75_blob1_shadow10.png`, with the
    settings written above the picture. The `png` column of
    `CLOUD_SWEEP.csv` names each row's image.
    - `--images grid` (the default) writes, per threshold, the model alone
      and each brightness at the middle blob and shadow values.
    - `--images all` writes every combination (thousands of images);
      `none` writes none.
    - `--sheets` also stacks a band set's grid into one
      `SHEET_<image>_<band set>.png`.
    - The GUI's results have an image browser: pick a combination from the
      list to see it.
  - **With references** (a cloud mask raster, or outlines drawn in QGIS as
    polygons, one per image): IoU, precision, recall and F1 of the masked
    classes. `CLOUD_SWEEP_SUMMARY.csv` is then ranked by the median F1 over
    the images, and the best combinations are written at full size
    (`top_<k>_*/`). Without references the numbers describe the masks but
    cannot say which one is right.
  - **Output:** each sweep goes into its own `<time>_sweep/` folder, with
    `CLOUD_SWEEP_PARAMS_<time>.txt`.
  - **GPU service:** mode `cloudsweep`, with `cloud_sweep_conf`,
    `cloud_sweep_bright`, `cloud_sweep_blob_km2`, `cloud_sweep_shadow_km`,
    `cloud_sweep_crisp`, `cloud_sweep_reference`, `cloud_sweep_images` (more
    images than `input_path`) and `cloud_sweep_pngs` (grid / all / none).

Checked here on two cloudy Sentinel-2 scenes over India (tile 43QGU,
52–59 % cloud), against the scenes' own cloud classification:

| Bands | 40 m | 180 m | 320 m |
|---|---|---|---|
| Red / Green / NIR | IoU 0.71 | IoU 0.68–0.81 | IoU 0.82 |
| SWIR only (945, 1610, 2190 nm, as HS has) | | IoU 0.00–0.04 | |

With SWIR only, the model found 0–3 % cloud. Hence the SWIR tests and
`cloud_mask_from` for HS.

## Clouds from physical tests (MV / HV, ML, HS)

OmniCloudMask needs red, green and NIR, which ML (MX-LWIR: six thermal
bands at 1.2–1.5 km) and HS (SWIR) do not have, and it did poorly on MV.
So every payload gets physical tests (`automatch_cloudphys.py`). No model
is involved, so nothing needs installing and nothing runs on the GPU.
Every pixel is judged on its own. Clouds come in every shape and size
(broken cumulus, cirrus streaks, haze), so there is no blob-size limit
unless `cloud_min_blob_km2` sets one (0 by default).

- **Radiance:** pixel value × `radiance_scale` (0.001), in `radiance_unit`
  (W/cm²/sr/µm for every G1A sensor); `radiance_unit` `K` means the values
  are brightness temperatures (× `radiance_scale`, e.g. 0.01).
- **ML values, how they are read.** A reading is taken only if it gives Earth
  temperatures (median BT10.8 200–330 K) and the window bands agree:
  BT10.8 − BT12.0 between −2 and +6 K, BT8.5 − BT10.8 between −10 and +4 K.
  In order:
  1. the stated unit;
  2. **stored brightness temperature:** every band's median reads 170–340 K
     at × 0.01 (or 0.1, 1), and all bands lie within a factor 1.35 of each
     other (radiance differs about fourfold between 7.35 and 10.8 µm);
  3. the radiance unit that fits.

  G1A ML products hold brightness temperature in hundredths of a kelvin
  (about 30 000 = 300 K). Read as scaled radiance, job 1701's scene came out
  at 231 K in the unit that looked most Earth-like, with the bands 11 K and
  30 K apart, and every test masked it all. When nothing fits, the cloud
  step stops with a message instead of masking with nonsense. The log and
  `CLOUD_PARAMS` say how the values were read and the median temperature
  (about 280–310 K over warm clear ground).
- **MV / HV, the VNIR tests** (Fmask-like, without SWIR or thermal;
  daylight). Reflectance is relative: radiance / solar irradiance at the
  band centre. The unknown sun elevation scales every band alike, so the
  ratios between bands are true.
  - **bright:** the visible mean is brighter than the ground by
    `cloud_vis_bright_sd` (3) spreads. The ground is the pixels that are
    not cloud-coloured (vegetation, soil, water), so a scene mostly under
    cloud still has a ground to compare with (tested at 70 % cloud).
  - **white:** the spectral spread over blue, green, red and NIR is below
    `cloud_vis_white` (0.25). Vegetation, water and coloured soil fail it.
  - **blue:** blue is at least 0.8 × red, the colour side of the
    haze-optimised transform. Bright desert, sand and roofs fail it.
  - **classes:** thick = bright + white + blue; thin = half as bright
    (and on HV, high cloud by the 940 nm water-vapour band). Shadow = dark
    in NIR, not water, within `cloud_shadow_near_km` of cloud.
  - **snow** is white and bright, so from one scene it is taken for
    cloud. `cloud_vis_clear` lists earlier MV / HV scenes of the same
    ground; each pixel's darkest (second darkest from three scenes) is the
    clear sky, and cloud must be `cloud_vis_clear_factor` (1.3) × brighter.
    Snow and bright desert then stay clear (tested).
- **ML, the infrared tests** (as the GOES ABI, Himawari AHI and SEVIRI
  cloud masks use on the same channels; day and night). Brightness
  temperatures come from inverse Planck at 7.35, 8.5, 9.6, 10.8, 12.0 and
  13.25 µm (B1–B6), unless the band descriptions state other centres.
  - **cold:** BT10.8 is colder than the clear sky by `cloud_ir_dt_k` (8 K).
    Thick cloud is twice that, or colder than `cloud_ir_cold_k` (240 K).
    The 240 K test applies only where the clear sky around is warmer than
    240 K by `cloud_ir_dt_k`, so cold clear ground (a winter night in the
    mountains) is not cloud.
  - **clear sky:** taken from earlier scenes of the same ground when
    `cloud_ir_clear` lists them (each pixel's warmest; the same hour is
    best). Otherwise it comes from the scene itself: the 90th percentile of
    ~100 km blocks. From the scene alone, a cold mountain looks like cloud;
    with earlier scenes it does not (tested).
  - **Band differences against the scene's own clear ground.** The split,
    ice and high tests also compare each pixel with the clear ground: the
    median difference over the scene's warmest pixels at 10.8 µm. A
    calibration offset of a kelvin or two between two ML bands shifts every
    pixel alike, and with fixed thresholds alone it put a whole ML scene
    under cloud. The clear-ground levels are written to `CLOUD_PARAMS_*.txt`
    (`split_clear_k`, `ice_clear_k`, `high_*_clear_k`).
  - **split window:** BT10.8 − BT12.0 above the Saunders & Kriebel
    threshold for its temperature, × `cloud_ir_split_scale` (1), and 1 K
    above the clear ground's difference. This finds thin cirrus.
  - **ice:** BT8.5 − BT10.8 > 0.5 K and 1 K above the clear ground's.
  - **high:** the CO₂ (13.25 µm) or water-vapour (7.35 µm) band has made up
    three quarters of its clear-ground deficit to the window band (within
    8 K at most), while the window band is colder than clear sky. A band
    with under 2 K of deficit over clear ground is left out.
  - **edges:** a ragged 10.8 µm field next to cold pixels.
  - **snow** (`cloud_ir_snow`, on): a pixel the cold tests flag counts as
    snow, not cloud, when the air above it is clear-sky air (the 13.25 and
    7.35 µm bands keep at least 60 % of their clear-ground deficit to the
    window band), the split and ice tests are quiet, and the 10.8 µm field
    is smooth (3 × 3 spread ≤ 1 K); the rim of such a field too.
    `test_snow_pct` in `CLOUD_PARAMS` says how much. Thick low cloud
    (fog, stratus) over cold ground looks the same in thermal bands and
    may be kept as snow; earlier clear scenes (`cloud_ir_clear`) remain the
    surest fix for cold ground.
  - **Classes:** thick = cold by twice the threshold, very cold, or high;
    thin = the other tests. Blobs smaller than `cloud_min_blob_km2` are
    dropped.
- **A mask that would hide nearly the whole scene is not applied.** If the
  masked classes cover more than `cloud_max_share` (0.9) of the valid
  pixels, the log says *NOT APPLIED* with the tests that fired, and the
  scene is matched unmasked; the cross-check keeps only where the detectors
  agree. This applies to every sensor. Set `cloud_max_share` to 1 to apply
  such a mask anyway. `CLOUD_INFO.json` records `masked_share` and
  `mask_applied`.
- **HS, the SWIR tests** (daylight; at night they say so and mask nothing):
  - **cirrus:** L1380 / L1250 is above its clear level by `cloud_swir_k`
    (4) robust standard deviations. Water vapour hides the ground at
    1.38 µm, so high and thin cloud shows; this is Landsat 8 band 9 and
    Sentinel-2 B10. High terrain shows through a little too.
  - **thick:** L1250 is brighter than the clear ground by
    `cloud_swir_bright_sd` (3) spreads, and L1650 is above the ground too
    (snow is dark at 1.65 µm). A spread is the median's distance down to
    the 16th percentile, and the dark half of the scene is ground even when
    much of it is cloud.
  - Low cloud over bright ground stays hard from SWIR alone.
- **Banding** (full-width bright lines from the detector or line
  calibration) is removed before the VNIR / SWIR tests and the
  reflectance models, so it is not taken for cloud. Each image row is
  scaled to the running median of the row medians over
  `cloud_destripe_window` (31) rows. Clouds taller than about half of that
  stay. `cloud_destripe`: `rows` (default), `cols`, `both` or `off`
  (`--destripe` in the cloud test and sweep). ML is left as it is.
- **Method per sensor** (GUI: Data tab, *Cloud method per sensor*; jobs:
  `cloud_method_MV`, `_HV`, `_HS`, `_ML`; `--sensor-methods MV=csmask,HS=spectf`):
  each sensor uses its physical tests unless a model is chosen for it
  (MV / HV: `omnicloudmask`, `csmask`; HS: `spectf`; ML: `tirauxcloud`).
- **Each sensor its own mask:** the payloads cover different ground, so ML
  and HS always make their own. With `cloud_mask_from` (the MV / HV
  product of the same pass), that product's mask is added where it covers
  the image: thick over thin over shadow over clear.
  `covered_by_laid_pct` says how much it covered. `cloud_from_method`
  says how that product is masked (`auto`: VNIR tests; `omnicloudmask`).
- **Cloud test:**

      python automatch_job.py cloud <ML or HS image> --out <folder>
          [--method auto|omnicloudmask|ir|swir] [--radiance-scale 0.001]
          [--ir-dt 8 --ir-split 1 --ir-cold 240 --clear <earlier ML scenes>]
          [--swir-k 4 --swir-bright 3] [--vis-bright 3 --vis-white 0.25 --vis-clear-factor 1.3]
          [--radiance-unit W/cm2/sr/um] [--min-blob-km2 0] [--from <MV/HV image>]
          [--clear <earlier scenes of the same sensor>]

  It writes `<time>_ir/own/` (or `_swir`, `_vnir`): the mask, the quicklook and
  `CLOUD_PARAMS`. ML quicklooks show 10.8 µm inverted, so cold cloud looks
  bright. With `--from`, it also writes `plus_vnir_conf_<c>/`, one for each
  threshold of the VNIR mask. The GUI's *Cloud mask test…* has the method
  and these settings.
- **Sweep:** `cloudsweep` sweeps ML images over `--ir-dt` (4-12:2) ×
  `--ir-split` (0.75 1 1.5) × blob size. It sweeps HS images over
  `--swir-k` (2-6:1) × `--swir-bright` (2-5:1) × blob size. It sweeps
  MV / HV images over `--vis-bright` (2-5:1) × `--vis-white` (0.15 0.25
  0.35) × blob size. `--method compare` also runs OmniCloudMask's sweep
  on the MV / HV images, so the two can be ranked side by side against
  reference outlines. Rows carry `method` ir / swir / vnir and those
  settings. PNGs go into `<image>/ir/`, `swir/` or `vnir/`. The blob sizes
  default to 0, 0.25 and 1 km². With reference outlines, the rows have F1 / IoU as for
  OmniCloudMask, and the best one is written at full size. GPU-service
  keys: `cloud_sweep_ir_dt`, `cloud_sweep_ir_split`, `cloud_sweep_swir_k`,
  `cloud_sweep_swir_bright`, `cloud_sweep_vis_bright`,
  `cloud_sweep_vis_white` and `cloud_sweep_method` (auto / compare).
- **Thresholds:** these are starting points from the literature, not tuned
  on G1A. Draw cloud outlines on a few ML and HS scenes and let the sweep
  pick.
- **Where model files go** (found there when no path is set): the
  weights folder (GUI: Output & run, the one holding `omnicloudmask/`):
  `<weights folder>/spectf/current.pt` and
  `<weights folder>/tirauxcloud/model_hash_<...>.pth` (the OLS SegFormer
  `78713d1f6de22d2` is taken first). For the GPU server, the same layout
  under its weights folder.
- **Learned masks on TOA reflectance** (`automatch_reflect.py`,
  `automatch_cloudmodels.py`): options to compare with the tests, not the
  default.
  - **Reflectance:** ρ = π·L·d² / (E0·cos θs). L is the radiance as above;
    E0 is the solar irradiance at the band centre; d is the Earth–Sun
    distance on the day. The sun zenith θs is computed per pixel from the
    acquisition time and each pixel's latitude / longitude, else taken from
    the scene's sun elevation or zenith.
  - **Where the sun and time come from:** the raster's tags, or the
    metadata files beside the image (`<name>.xml / .json / .txt / .met`,
    `*META*.txt`), with keys like `SunElevation`, `SolarZenith`,
    `SceneCenterTime`, `AcquisitionTime`, or `DateOfPass` plus a time.
    Processing and creation dates are skipped. The log names the key it
    used. `cloud_sun_zenith_deg` or `cloud_acq_time_utc` overrides it (GUI:
    the cloud test's *Reflectance* row). Preflight lists the sun and time
    keys it saw when none fits.
  - **ukis-csmask** (`cloud_method: csmask`, MV / HV; DLR, Apache-2.0):
    its 4-band model (blue, green, red, NIR), trained on Sentinel-2 /
    Landsat at about 30 m. It gives cloud and cloud shadow.
    `pip install ukis-csmask[gpu]` (or `[cpu]`); the weights come with it.
  - **SpecTf** (`cloud_method: spectf`, HS with its HV pass; NASA JPL,
    Apache-2.0): the EMIT cloud mask (F1 0.95 on EMIT), a per-pixel
    transformer over the spectrum (405–2455 nm).
    - Its small model is rebuilt here; only its weights `current.pt`
      (109 KB) are needed, from
      https://raw.githubusercontent.com/emit-sds/SpecTf/main/spectf_cloud/weights/current.pt
      (`cloud_spectf_weights`; GUI: Data tab).
    - It needs the whole spectrum. Checked with its published weights: on
      the SWIR part alone, or the VNIR part alone, it calls vegetation and
      soil cloud. So on HS it is refused unless `cloud_spectf_vnir` (or
      `cloud_mask_from`) names the HV image of the same pass. That image's
      bands below 900 nm are added on the HS grid.
    - On full spectra it gave thick and high cloud 0.99, cirrus over
      vegetation 1.0, vegetation 0.0 and bright sand 0.16. Snow came out as
      cloud (1.0).
  - **Compare:** `cloudsweep --method compare --csmask` adds ukis-csmask
    on MV / HV. `--spectf-weights current.pt --spectf-vnir <HV per image>`
    adds SpecTf on HS, with thresholds `--spectf-threshold 0.3-0.7:0.1`.
- **TIRAuxCloud (ML, experimental;** `cloud_method: tirauxcloud`,
  `automatch_tirauxcloud.py`**):** a learned thermal cloud mask (Orion-AI-
  Lab, arXiv 2602.21905; code Apache-2.0, data and weights CC BY 4.0).
  Only its architectures are rebuilt here, with segmentation-models-pytorch;
  none of its code runs.
  - **What its checkpoints take** (read from its code): one thermal
    channel, normalised to about 0–1 when its training patches were made.
    ML's split-window, CO₂ and water-vapour bands go unused.
    - Its "VIIRS" models are, by their files, DMSP-OLS night thermal at
      200 m. Their input works out as (BT − 190 K) / 118.1, from the mean
      of BT10.8 and BT12.0 (`cloud_tiraux_mode: ols`, the default). This is
      inferred from the data, not stated by the authors.
    - Its Landsat models (100 m, radiance) need scaling constants that are
      published nowhere. `cloud_tiraux_norm` [0, 72] W/m²/sr/µm is a guess
      to tune.
    - Moving its models to another sensor without retraining gave
      mIoU 0.22–0.24 in its authors' own tests. So score it against
      reference outlines before trusting it.
  - **Install** on the workstation, in the job's environment:
    `pip install segmentation-models-pytorch==0.5.0`. Then take
    `model_files.tar.gz` (10.6 GB) from
    https://huggingface.co/datasets/tirauxcloud/TIRAuxCloud and unpack it.
    Point `cloud_tiraux_checkpoint` (GUI: Data tab, the cloud test, the
    sweep) at one checkpoint:
    - OLS: SegFormer `model_hash_78713d1f6de22d2.pth` (the default
      architecture) or Unet `model_hash_8ce85fd78026576.pth` (set
      `cloud_tiraux_arch: Unet`);
    - Landsat: Unet `41be05a2c8237ec`, SegFormer `50d4e5a4775675d`.
    Which file sits in which tarball is unverified; check with
    `tar tzvf`.
  - **How it runs:** each ML tile of about 256 model pixels is resampled
    to the model's pixel size and predicted. The cloud probability is
    averaged back onto the ML grid; cloud where it is ≥
    `cloud_tiraux_threshold` (0.5). It uses the GPU when there is one
    (`cloud_device`).
  - **Compare:** `cloudsweep --method compare --tiraux-checkpoint <pth>`
    runs the infrared tests and TIRAuxCloud (thresholds
    `--tiraux-threshold 0.3-0.7:0.2`) on the same ML images, with F1
    against reference outlines.

The benchmark reports the model's cloud % for jobs that ran with masking.
`--cloud omnicloudmask` (GUI: *Cloud estimate*) runs the model on the other
jobs' inputs too, so their cloud classes come from the model instead of
the rough brightness estimate.

## Benchmark: which detector on which kind of image

Jobs run in more than one place (the workstation and the server) go into one
benchmark: name the folders together, `python automatch_job.py bench
D:\g1a\automatch V:\ICIGDev\GPUPOC\output --share-local V:\ --share-server
/maintenance/` (GUI: the folders separated by `;`). The tables are written to
the first folder (or `--out`); `BENCH_JOBS.csv` says in `folder` where each
job is, and of several jobs on one scene the newest counts, wherever it ran.

`python automatch_job.py bench <folder of job outputs> [--jobs 335-366]`
(GUI: **Benchmark & cross-check…**) reads every finished job; nothing is
matched again. Each job is cross-checked first, with its results read back
when they were made with the same settings. The cross-check's reliability
and RMSE go into `BENCH_JOBS.csv`, and its rows into `CROSS_ALL.csv`;
`--no-cross` skips it.
For each job it records:
- the sensor (MV / HS / HV from the G1A name), the band run and the pixel size;
- the image's error from the job's own ground truth: the mean In − Ref, and
  how much it changes across the scene;
- a cloud estimate of the band that ran, with `SCENE_CLOUD.png` showing the
  mask in red so you can check it by eye;
- a ground-texture measure;
- every detector's best result against the truth, in metres and pixels;
- the cross-check's reliability, when the job has one.

A scene is named by its G1A product name, or else by the packed set folder
plus the file name (`267403461/cog`). Jobs packed as `cog.tif` would
otherwise all look like one scene. Without a G1A name, the sensor comes
from the pixel size: 45 m is MV, 180 m HS, 315 m HV.

The automatic cloud estimate is rough. Your own values replace it: fill in
`SCENE_NOTES_TEMPLATE.csv`, which the first run writes, and save it as
`SCENE_NOTES.csv` in the same folder. Its columns are `job` or `scene`,
`cloud_pct`, `water_pct` and `notes`. `BENCH_JOBS.csv` marks the source in
`cloud_source` (manual or estimate).

Of several jobs on one scene, only the newest counts. Newest means the
newest automatch version in its log, then the latest finish, then the
highest job number. The older ones are listed in `BENCH_JOBS.csv` as
superseded; `--all-jobs` (GUI: *count every job*) counts them all.

It writes three files:
- `BENCH_JOBS.csv`: one row per job.
- `BENCH_DETECTORS.csv`: one row per job × detector.
- `BENCH_SUMMARY.csv`: per detector **and sensor**, the number of jobs, the
  success rate (half of the truth points reached within `--success-px`,
  default 3 px), the median error and how often it was first. Detectors are
  never ranked across sensors, because MV, HS and HV favour different
  detectors. Within each sensor the table is also split per cloud class
  (<10 %, 10–30 %, >30 %) and per error class (<20 km, 20–80 km, >80 km).

The GUI shows the jobs and, per group, the detector table, sortable by
column.

**Match accuracy of finished jobs** (`--accuracy`; GUI: *match accuracy*).
Every job's saved matches are scored again against its own truth: the share
of each window's matches that are right (see *Few but right*), by window
size, keypoint count and RANSAC setting. Nothing is matched again.
- **Sub-cells afterwards:** `--subcell-px 256 512` (`--subcell-keep 10`)
  also makes the sub-cell variants of the jobs' large windows from the saved
  raw matches and RANSAC inliers. They go into `<job>/SUBCELLS_256/` and
  `SUBCELLS_512/`, never into the job's own folders, and are scored beside
  the plain results.
- **Per job, one file:** `TRUTH_MATCH_ACCURACY.csv` holds every window
  size, keypoint count and sub-cell size as columns (`window_size`,
  `num_features`, `subcell_px`, 0 = plain). Sizes made before stay in it
  when you ask for another, so 256 after 512 keeps both. With sub-cells,
  `TRUTH_RANKING_SUBCELLS.csv` ranks them all. The job's own
  `TRUTH_RANKING.csv` stays as it was. Results made with the same settings
  are read back.
- **Over the jobs:** `ACCURACY_ALL.csv` (every job × configuration × window
  size) and `ACCURACY_SUMMARY.csv` (medians per sensor × window size ×
  keypoints × plain or sub-cells, then per detector + matcher). The log
  prints the per-sensor table, and the GUI adds a *Match accuracy* tab.

The cloud estimate is needed because G1A comes with no cloud mask.
- How it works: the band's brightness is split in two (Otsu). When the two
  groups are clearly apart (4 standard deviations), the bright pixels that
  are at least twice as smooth as the land count as cloud.
- Its limit: bright smooth ground (sand, snow, salt flats) can pass for
  cloud, so check `SCENE_CLOUD.png`.
- Scene measures are kept in `SCENE_INFO.json` and read back on later runs;
  *measure again* (`--recompute`) redoes them.
- Input and truth paths go through the same share mapping as Pack.

## GPU service (gpuaas submit_job): step by step

The GPU server already has the packages and weights the NISAR runs use, but
not the G1A image or the reference collection. Everything below is done from
the workstation; the server is only reached through the GPU service.

**1. Copy the code once.** Copy this folder to the server's exe folder, e.g.
`V:\ICIGDev\GPUPOC\exe\g1a_automatch` (= `/maintenance/ICIGDev/GPUPOC/exe/g1a_automatch`).
Copy it again after updating the code, **into the folder the curl's
`code_path` names** (pack's default is `/maintenance/ICIGDev/GPUPOC/exe/anup/nisar/g1a_automatch/`).
Every log starts with the code it ran, `automatch 2026.10.05, code 1a2b3c4d (<folder>)`,
and `PACK_REPORT.txt` shows the workstation's: the two fingerprints match
only when the server runs the same code. A settings file holds the paths and
only the settings that differ from the defaults, and a setting the server's
code does not know is ignored with a warning (`PREFLIGHT.json` lists it) --
code older than 2026.10.05 refuses it instead: `Unknown job key(s)` (jobs 304–307).

**2. Make a job in the GUI on the workstation**, as for a local run (input,
reference folder, Ground truth CSV, Manual GCP CSV empty, detectors,
matchers, window size, ...), and *Save job…*. This only collects the
settings and paths; nothing needs to run locally.

**3. Pack the scene for the server.** In the GUI: *Pack for server…* (bottom
row). It remembers the folders that stay the same (server weights folder,
code path, the `V:\` = `/maintenance/` share mapping, GPU memory to request),
fills the server folder from the share folder, and shows the copying in the
Log and the curl requests at the end. Window sizes and the keypoint cap come
from the main window only (the dialog shows them). Or from the conda prompt:
```bat
python automatch_job.py pack D:\jobs\set1.json ^
   --to V:\ICIGDev\GPUPOC\input\g1a\set1 ^
   --server-dir /maintenance/ICIGDev/GPUPOC/input/g1a/set1 ^
   --server-weights /maintenance/ICIGDev/GPUPOC/input/dqe/imw_runtime/imw_cache ^
   --set window_sizes=[3072] --set detectors=all --set matchers=all
```
It prints its progress (copying references can take a while: one scene
with 24 Landsat-8 pan tiles was 12 GB) and copies the image (with its sidecars), **only the reference rasters within
`max_expected_error_m` of the image** together with the collection's index
shapefile or sidecars, and the truth CSV, and writes
`automatch_settings.json` with the server paths, the three `mode_*.json`
files, `submit_gpuaas.sh` and `PACK_REPORT.txt` (the four curl requests,
ready to paste). It also checks, through the share, that `code_path` and
`--server-weights` exist on the server. An interrupted pack can be started
again: files already copied are kept. `--dry-run`
shows the list and size first. `--server-weights` is the folder `imw.py` uses
(imcui weights; kornia's default folder on the server is searched as well).
`--set` changes settings for the server only: 3072 px windows suit a 40 GB
A100; `"all"` takes every detector and every matcher the server offers
(kornia + imcui).

**4. Submit, in this order** (from `PACK_REPORT.txt`, or `./submit_gpuaas.sh <mode>`).
The service checks that every item of `input_path` is an existing file, so
the check to run is chosen with a file: the settings, plus `mode_env.json`,
`mode_weights.json` or `mode_preflight.json` (written by pack, each just
`{"mode": "env"}` etc.); the run is the settings file alone.
```bash
curl -X POST "http://gpuaas.private.nrsc.gov.in:8000/submit_job" -H "Content-Type: application/json" -H "X-User-Name: $(whoami)" -d '{
 "code_path": "/maintenance/ICIGDev/GPUPOC/exe/g1a_automatch/automatch_gpuaas.py",
 "conda_env": "mpad",
 "max_gpu_mem_required": 40000,
 "input_path": "/maintenance/ICIGDev/GPUPOC/input/g1a/set1/automatch_settings.json,/maintenance/ICIGDev/GPUPOC/input/g1a/set1/mode_env.json"
 }'
```
then the same with `mode_weights.json`, `mode_preflight.json`, and finally
`"input_path": ".../automatch_settings.json"` alone for the run:

| input_path | what it does (seconds unless run) | read in the job's output folder |
|---|---|---|
| settings + `mode_env.json` | packages and versions, GPU and free memory, internet, weight folders, detector list on the node | `ENVIRONMENT.txt` |
| settings + `mode_weights.json` | every weight file the selection needs, found or missing (nothing downloaded) | `WEIGHTS_REPORT.txt` |
| settings + `mode_preflight.json` | image, references, truth, settings; number of matching passes; warns about windows too large on the ground for the pixel size or larger than the image, and settings the code does not know | `PREFLIGHT.json` |
| settings alone | the run | `PERFORMANCE.csv`, `TRUTH_BY_DETECTOR_MATCHER.csv`, `RUN_MANIFEST.csv`, `rival/`, `automatch.log` |

If `weights` lists missing files (a detector the NISAR runs never used),
either drop that detector, or run `python prefetch_weights.py D:\w --only <detectors>`
on a connected machine and copy `D:\w\torch\hub\checkpoints\*` into
`<weights folder>/torch/hub/checkpoints/`.

**5. Read the result.** `PERFORMANCE.csv`: one row per detector + matcher,
best first -- truth RMSE, seconds per window, chips and inliers kept, peak
GPU memory, and `gpu_window_px`: the largest piece of a window the detector
could match on that GPU (smaller than the window size when it had to work
in tiles, see *GPU windows*). `TRUTH_BY_DETECTOR_MATCHER.csv`: the accuracy
ranking alone.

Notes:
- All paths in the settings are server paths (`/maintenance/...`), never `V:\`.
- To rank a finished run again on the server (newer scoring rule, more truth
  points), make a mode file `{"mode": "compare", "compare_dir": "/maintenance/.../output297"}`
  and submit settings + that file (`max_gpu_mem_required` can be small: no
  GPU is used). The truth comes from the settings' `truth_csv`; the TRUTH files
  and `RIVAL_TRUTH_BEST_*.csv` go into that run's folder and the job's own, and
  `PERFORMANCE.csv` and `RIVAL_BEST_*` are rewritten in the new order. A run
  made by an older version (e.g. under the earlier ranking rule) needs only
  this, not a new run. On the workstation: `python automatch_job.py compare
  <output folder> --truth <truth.csv>` does the same.
- To change a setting, edit `automatch_settings.json` on the server share (or
  re-run pack with other `--set` values: files already copied are kept).
- `"env": {"NISAR_IMW_RESIZE_MAX": "3072"}` in the settings sets environment
  variables for the job (here: imcui models see the full 3072 px window
  instead of 2048).
- Without pack: put the image, references and truth on the server yourself
  and use `examples/gpuaas_g1a_select.json` with its paths filled in.

## A100 server: run it with curl

`automatch_server.py` puts an HTTP front end on the same job runner (standard
library only). Jobs are the same JSON files; paths in them are paths on the
server. Jobs run one at a time on the GPU.

```bash
# on the server
python automatch_server.py --port 8765 --jobs-dir /data/automatch_jobs        # localhost only
#   or reachable from other machines:  --host 0.0.0.0 --token SECRET
# from the workstation: ssh -L 8765:localhost:8765 user@server   (then use localhost:8765)

H="Authorization: Bearer SECRET"                    # only if --token was given
curl -s -H "$H" -X POST localhost:8765/weights   --data-binary @examples/a100_select_job.json
curl -s -H "$H" -X POST localhost:8765/preflight --data-binary @examples/a100_select_job.json
curl -s -H "$H" -X POST localhost:8765/jobs      --data-binary @examples/a100_select_job.json   # -> {"id": ...}
curl -s -H "$H" localhost:8765/jobs/<id>                        # state, progress, results, truth ranking
curl -s -H "$H" "localhost:8765/jobs/<id>/log?tail=50"
curl -s -H "$H" localhost:8765/jobs/<id>/files                  # output files
curl -s -H "$H" localhost:8765/jobs/<id>/files/TRUTH_BY_DETECTOR_MATCHER.csv -o ranking.csv
curl -s -H "$H" -X POST localhost:8765/jobs/<id>/stop
curl -s -H "$H" -X POST localhost:8765/compare -d '{"output_dir": "/data/out", "truth_csv": "/data/manual.csv"}'
```
Without HTTP: `nohup python automatch_job.py run job.json > run.log 2>&1 &` does the same.

`examples/a100_select_job.json` is a detector + matcher selection run for a
40 GB A100: every kornia detector with every matcher, one RANSAC setting,
3072 px windows, the ground truth. Window size: at 2048 px the keypoint budget
already reaches its 32 000 cap, so larger windows mostly grow the image-sized
memory, about with window area -- 16 GB full at 2048 px scales to about 3072 px
on 40 GB (2.25x the area); 4096 px (4x) is likely too much for DeDoDe-G / DISK.
Add imcui detectors (`imw-...`) to `detectors` as listed by `/detectors`.

**Speed next to accuracy.** Each run records the wall time of every matching
pass (`PASS_TIMING.csv`: seconds and seconds per window, detection included,
since each pass detects again) and each detector's total time and peak GPU
memory (`detector_seconds`, `gpu_peak_gb` in `RUN_MANIFEST.csv`); the truth
ranking carries `sec_per_window` beside the RMSE.

## Keypoints per window

With `num_features` "auto", a window gets `keypoint_density` keypoints per
megapixel (9000), up to `max_num_features` (32000, GUI: *Max keypoints per
window*; the Windows tab shows what each window size gets). 2048 px windows
already reach 32000, so larger windows get fewer keypoints per km² unless the
cap is raised: 90000 keeps the density at 3072 px. Matching then builds no
keypoints × keypoints distance table (29 GB at 85000 a side): SMNN, MNN, SNN,
NN, FGINN and AdaLAM find nearest neighbours a slice at a time above
1.5e8 pairs, with the same matches as kornia's functions. LightGlue and the
detectors' time still grow with the count. FGINN follows the method row by
row (kornia's version compares every row with the first row's candidates).
The log prints each detector's time and peak GPU memory when it finishes.

### Large windows, judged in sub-cells

A large window gives the matcher context: a whole city is easier to place
than one of its streets. But one RANSAC model over 2048 px (92 km at 45 m)
has to bend with the scene's distortion, and the matches crowd where the
texture is. `"subcell_px": 512` (or a list, `[256, 512]`: each size its own
variant) keeps the large windows and then judges each of them in 512 px
cells:
- **The window plane:** the window's RANSAC inliers give its error plane.
- **Each cell's own correction:** in each cell, the inliers there correct
  the plane. With 6 or more, a plane through their misfit; with 3 or more,
  their median shift. A cell with fewer keeps the window's plane.
- **The pick:** the matches within the RANSAC threshold of the corrected
  plane are ranked by misfit, and the `subcell_keep` (10) least distorted
  of each cell are kept. A match the window RANSAC rejected can come back
  this way.
- **Side by side:** the result is written beside the plain one as RANSAC
  variant `<method>-sc512` (label e.g. `magsac90-sc512`). The truth ranking,
  `TRUTH_MATCH_ACCURACY.csv`, the consensus and RIVAL export treat it as a
  configuration of its own, so one run shows whether it helps.

With windows of 512 px or less nothing changes. Compare window sizes with
`"window_sizes": [512, 1024, 2048]`; the accuracy table then lists each
configuration by window size.

### Few but right: accuracy by keypoint count

`num_features` takes several values; each is its own sweep point
(`win<W>_nf<N>`), with the same windows and references. With a truth CSV,
`TRUTH_MATCH_ACCURACY.csv` then says, per configuration and keypoint count,
how many of each window's matches are right. When the run swept several
counts, the log prints a table of the inliers' precision (and good inliers
per window) by count.

- **The truth field:** the truth points give the scene's error field
  (affine, or quadratic when it predicts left-out points better). A
  mis-marked truth point is dropped (up to three).
- **A good match:** its displacement lies within its RANSAC threshold of the
  field at its position (or twice the field's leave-one-out error, if that
  is larger). Matches beyond 5 km of the truth points' area are not judged.
- **Columns:**
  - `precision_all`: of all matches, before RANSAC;
  - `precision_inliers`: of the RANSAC inliers, the matches that are used;
  - `good_inliers_per_window` (median);
  - `windows_90pct_good`: the share of windows whose inliers are at least
    90 % right;
  - `windows_mostly_wrong`: under 50 % right, where RANSAC was fooled;
  - `windows_no_inliers`: fewer than 3 inliers.
- **Every window counts,** not only those that survive the chip
  consensus. A configuration that never reaches `min_inliers_per_chip` is
  still measured.
- **Finished jobs:** `compare` adds this without matching again.

A sweep for this, e.g. `"num_features": [10, 25, 50, 100, 300, 1000]` with
one window size:
- **Inliers per window:** set `"min_inliers_per_chip": 4`. At 10 keypoints a
  window rarely keeps 6 inliers, and with fewer the consensus drops it.
- **Which detectors:** only keypoint detectors use the count (SIFT, DISK,
  ALIKED, XFeat, DeDoDe, KeyNet, DoG, GFTT, Hessian, SuperPoint…). Dense
  matchers (LoFTR, ELoFTR, RoMa, TopicFM, XoFTR…) match the same at every
  value, so leave them out of such a sweep.
- **GPU tiles:** when a window is matched in GPU tiles, each tile gets its
  area's share of the count (at least `min_num_features`, but never more
  than the window's own count).

## Two or more GPUs

Every tool can run on one chosen GPU: *Device* on Output & run (a run),
and the device list in *Cloud mask test…*, *Cloud sweep…* and the
benchmark's OmniCloudMask cloud estimate. The lists name the GPUs as
`nvidia-smi` numbers them, e.g. "GPU 1: NVIDIA RTX A4000 (16 GB)".
- **One GPU means only that GPU:** the process hides the other GPUs before
  torch loads (`CUDA_VISIBLE_DEVICES`, numbered as `nvidia-smi` lists them).
  Every model, memory check and cache clear of the run then uses that GPU,
  not only the parts that take a device. The log says
  `[Device] GPU 1 only`.
- **Two at once:** open the GUI twice. The second window says "window 2"
  in its title and keeps its own run queue, and each window runs on the GPU
  set on its own Output & run tab.
- **Command line:** `--device cuda:1` (run: `"device": "cuda:1"` in the job
  file; `cloud`, `cloudsweep`, `bench --cloud omnicloudmask`: `--device
  cuda:1`).
- **Resume:** the device is not a result setting, so a run started on one
  GPU resumes on the other.

## GPU memory (16 GB workstation, GPU windows)

Defaults: 1024 px windows, one model resident at a time (unloaded after its
run), windows skipped rather than crashing when less than `min_gpu_free_gb`
is free. Dense imcui models (RoMa, DKM, the LoFTR family) are the heaviest;
they now find their own tile size (below).

**GPU windows.** A window that does not fit in the GPU is matched in tiles.
Each detector starts with whole windows; when it runs out of GPU memory it
cuts every window into 2 x 2 tiles, then 3 x 3, 4 x 4, 6 x 6, 8 x 8 (never
below 256 px) until its tiles fit, and keeps that size for the rest of its
run. So each detector finds the window size that fits this GPU, whatever
`window_sizes` says. The tiles share the window's keypoint budget by area,
and their matches are pooled into the window: every detector still gives one
result per window, comparable with the others. The log says when a detector
steps down (`out of GPU memory in 2048 px (...): 2048 px windows now matched
in 1024 px tiles on NVIDIA A100-SXM4-40GB (40 GB), 8000 keypoints per tile`),
and `RUN_MANIFEST.csv` and `PERFORMANCE.csv` give each detector's
`gpu_window_px`. Setting `gpu_window_px` forces a tile size (0 = find it).
Before this, runs 297 (A4500, 20 GB, 2048 px) and 299 (A100, 40 GB, 3072 px)
lost 217 and 190 windows to out-of-memory, 178 and 169 of them in RDD, XoFTR,
ELoFTR, ASpanFormer, MINIMA-LoFTR and TopicFM, whose match matrix grows with
the fourth power of the window side.

On Windows the NVIDIA driver can hand out more memory than the card has,
spilling into system RAM ("CUDA - Sysmem Fallback Policy"): nothing runs out,
everything slows down. On the 16 GB RTX 5000 DeDoDe reached 25–27 GB and took
14–30 min per variant (0.5–2 min on the A100). A detector whose memory spills
is treated as out of memory: smaller tiles from the next window on, and the
log names the setting. NVIDIA Control Panel > Manage 3D settings > CUDA -
Sysmem Fallback Policy > *Prefer No Sysmem Fallback* (for python.exe) makes
it a plain out-of-memory, handled at the first window.

## Offline weights

Weights are looked for, before any download, in kornia's default folder
(`~/.cache/torch/hub/checkpoints`, on Windows `%USERPROFILE%\.cache\torch\hub\checkpoints`),
in `TORCH_HOME` if set, and in the GUI's **Weights folder** (`weights_cache_dir`);
imcui's HuggingFace files likewise in the active HuggingFace cache, the Weights
folder's and `~/.cache/huggingface/hub`. Weights downloaded earlier with kornia
or imcui are therefore used as they are.

**Checking** (GUI: *Check weights*; CLI below; preflight does it for the
selected detectors): every model is built on the CPU while its weight requests
are intercepted and looked up; nothing is downloaded and no weight file is
read, so the whole catalogue takes about half a minute. For each detector it
lists every file with its model, status (ok / MISSING / TRUNCATED -- an
interrupted download / EMPTY), the folder it was found in, and for missing
files the URL and the exact name to save it under.
```bash
python automatch_weights.py                          # every detector, every weight choice
python automatch_weights.py --detectors dedode,dog   # or: automatch_job.py weights job.json
python automatch_weights.py --load                   # also load each model from the files (slower)
```
Some imcui models load their weights in ways the quick check cannot follow;
they are marked `partial` -- use `--load` for those.

For anything missing, on a connected machine run
`python prefetch_weights.py /path/cache` (every weight choice of every
detector and the imcui models; `--defaults-only` for just the defaults;
`--only dog,sift`): files already on that machine are copied into the folder,
the rest downloaded under the names the loaders expect. Copy the folder and
set it as the Weights folder. A model whose weights cannot be found stops that
detector at once with a message naming the folders searched; the other
detectors go on.

## Tests

```bash
python tests_automatch.py                                  # fast
python tests_automatch.py --e2e --rival /path/DPQED_rival.py
```
The e2e test builds a 3-band raster whose georeferencing is wrong by
(4013 m, −2487 m), a C1 degree-tile set and an L8 index collection, runs the
CLI with SIFT and requires the RIVAL CSV to recover the offset within half a
pixel (achieved: C1 4013.3 / −2487.2 m, L8 4013.5 / −2484.4 m).

## Moving to its own repository

```bash
git subtree split --prefix=g1a_automatch -b g1a-automatch
git push <new-repo-url> g1a-automatch:main
```
(or simply copy this folder).

## Known limits

- **imcui XFeat + LighterGlue and kornia LightGlue in one process:**
  LighterGlue replaces kornia's LightGlue defaults (a class attribute) with
  its own 96-dimension settings, and every kornia LightGlue built after it
  failed to load its weights (job 318, second sweep: SIFT, DISK, KeyNet, DoG,
  DeDoDe). automatch keeps kornia's defaults and puts them back before each
  kornia LightGlue it builds.

- **Coarse offsets of dense matchers:** RoMa, DKM, GIM, XoFTR and similar
  sometimes return a wrong coarse offset for a few pairs (run 297: 3 of 22
  pairs for MINIMA-RoMa; job 325: 5 of 15 for XoFTR). Offsets outside the
  clearly heaviest group are replaced (see *Errors of kilometres*); when no
  group clearly outweighs the others they are kept, and the log warns when
  the pairs disagree by more than half of `max_expected_error_m`.
- **Window size is a ground size.** 2048 px is 92 km at 45 m (G1A MX-VNIR)
  but 369 km at 180 m (G1A HS) and 645 km at 315 m. Run 300 (315 m, 2048 px)
  got 4–6 chips and results tens of km off; on jobs 312–317 (180 m and 315 m)
  most reference pairs gave no window or one (windows under 500 px a side were
  skipped; now windows go down to 128 px, for strips like a 39 km wide HS
  scene, 216 px at 180 m), and on job 313 (3072 px) no detector reached a
  consensus. Choose windows of about 90 km: 2048 px at 45 m, 512 px at 180 m,
  about 300 px at 315 m. Preflight warns when a window is more than twice
  that, or larger than the image.

- **Mixed conda / pip environments (Linux):** if a pip wheel (pandas, torch)
  loads the system C++ runtime before conda-forge GDAL, rasterio fails with
  "GLIBCXX_3.4.30 not found". `automatch_native.py` imports rasterio first in
  every entry module to avoid it.

- **G1A format:** read through rasterio (GeoTIFF/VRT/JP2/…, any georeferenced
  multi-band raster). A product that needs per-pixel lat/lon arrays (no
  affine georeferencing) needs a small reader added to `InputScene`.
- Not verified here: the imcui models themselves (imcui is not installed in
  the test sandbox; the bridge, the catalogue and the HuggingFace lookup are
  tested against a mock with imcui's registry layout).
- LightGlue for SIFT and KeyNet used to find no matches: their descriptors
  came as a (1, N, D) batch, which kornia's LightGlue matcher reads as a
  single descriptor. Fixed; with LightGlue they now match (95–100 % correct
  on the synthetic test).
- LoFTR used a configuration (Sinkhorn coarse matching with an untrained
  dustbin score, threshold 1) that finds no matches with the released weights,
  and a module kornia does not ship. It now uses kornia's own configuration for
  those weights (dual softmax, threshold 0.2, settable).

## Detector speed groups

The full window's **Select: Fast / Medium / Slow** groups (and Pack's "by speed
group") come from the uploaded logs. For each `TRUTH_RANKING_<job>.csv` in
`g1a_automatch/log`, the run takes each detector's median seconds per window,
then the median over the jobs. The groups are:

- **fast:** up to 2 s per window
- **medium:** 2 to 5 s
- **slow:** more than 5 s

A detector of 5 to 10 s counts as medium when it is in the top 20 on accuracy
alone in the same logs. On the logs so far RDD-dense (8 s) ranks 37th of 39, so
it stays slow; OmniGlue (22 s) is slow either way.

The groups are re-read whenever new logs are added. Without logs, a built-in
table (jobs up to 1121) is used. "Only those that ranked well" means in the top
20 of any sensor's ranked list.

`python automatch_deviation.py` also draws `DETECTOR_TIME.png`: seconds per
window, detector by detector, for all sensors and per sensor. The dot is the
median over the jobs, the bar the middle half of the jobs, and the colour the
detector's group.

Pack's detectors default to **as ticked in the main window**.

## One setup per detector in the presets; the threshold test

Each preset method runs once, with the setup it was ranked with
(`automatch_presets.BEST_METHOD`, per sensor):
- **kornia detectors:** one variant and one matcher, e.g. disk epipolar with
  SMNN 0.9 for MV, sift with FGINN and its mutual check.
- **imcui keypoint methods** (SFD2, ALIKED, DarkFeat, RDD, RIPE, LiftFeat,
  D2Net, RoRD, SuperPoint …): keypoint threshold 0.2, the value every logged
  run used, not imcui's own 0.015. ALIKE adds sub-pixel or multiscale and RoRD
  multiscale where those measured better.
- **SMNN:** one ratio, 0.9.
- **RANSAC:** LMedS only (best in 58 of 92 truth jobs; MAGSAC gave 1.05x the error). New jobs in the full
  window default to LMedS too.

**Keypoint test** (full window, beside *Keypoints per window*): each detector
runs twice in the same job, at the usual density and at 5000 keypoints per
megapixel, on one window size (auto: the sensor's). With a truth file,
`KEYPOINT_TEST.png` compares them. It is no longer in automatch_run; tests
belong in the full window, and the presets carry what they validated.

**Threshold test** (full window, Detectors: *threshold test*): each ticked
imcui keypoint method the threshold changes (SuperPoint, LANet, LiftFeat, RDD,
R2D2) runs at keypoint thresholds 0.015, 0.05, 0.1, 0.2 and 0.3 in the same
job, here or packed for the server. In jobs 1694 and 1695, ALIKE, ALIKED,
D2Net, DarkFeat, RIPE, RoRD and SFD2 found the same points at every value, so
they run once. `python automatch_deviation.py` pools every threshold test in
the logs into `THRESHOLD_TESTS.png`: per method and threshold, the error
against the method's best, as the median over the jobs. With a truth file,
`THRESHOLD_TEST.png` in the output folder compares truth error, truth points
reached and time per window, and rings the best threshold per method. The
values that win across test jobs then go into the presets automatch_run uses.

## Collecting files to upload; job folders with renamed files

**Collect files for upload** (full window, Tools menu; or
`python automatch_job.py collect <job folder | folder of jobs> --to <folder>
[--jobs 1690-1710] [--split-mb 1.8]`) copies each finished job's files into
a folder of its own, named by the job: `automatch_1706.log`,
`job_used_1706.json`, `TRUTH_RANKING_1706.csv`, `PERFORMANCE_1706.csv`,
`THRESHOLD_TEST_1706.csv`, `CLOUD_INFO_1706.json`,
`CLOUD_PARAMS_<time>_1706.txt` (and TRUTH_CHECK / CROSS_SUMMARY when there).

- **Job number:** the last digits of the folder's name (`output1706` → 1706).
- **Large logs:** cut into parts `aa`, `ab` … at line ends, with
  `--split-mb`.
- **The job folders are not changed,** and PNGs are left out (they are drawn
  again from these files).

**Job folders whose files were renamed in place** (`job_used_1706.json`,
`TRUTH_RANKING_1706.csv`, `automatch_1706.log` or its parts …) still work
with every tool: truth check, filter points, benchmark, cross-check, report,
detector plots and finish. When a tool opens such a folder, it copies the
files back to the usual names wherever those are missing, and logs it; the
renamed copies stay. A folder holding several jobs' files (an upload folder)
is left alone. New runs also record their pixel size in `RUN_MANIFEST.csv`,
so a missing log no longer matters for it; without that or the log, a server
input path is tried through the share mapping before the pixel size is
given up.
