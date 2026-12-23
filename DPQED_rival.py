"""RIVAL - Reference Image Validation and Accuracy Logger (QGIS).

Two linked canvases: the input raster on the left, a reference tile on the right.
Drag on either to fill the selected row; the table reports DX/DY in the working
CRS's metres, with RMSE and CE90 underneath.

Reference tiles are discovered by whichever means the collection uses to declare
its footprints; the folder is inspected and the mode chosen automatically.

  index-shp    a shapefile indexing the set, one attribute naming each raster
               (L8: Meta/index.shp)
  sidecar      one metadata file per raster (NISAR and S1):
                 <product>.met         JSON        -- Image* swath corners
                 <product>.h5.iso.xml  ISO 19115-2 -- gml:posList footprint
                 <stem>_meta.txt       gdalinfo    -- legacy corner lines
  degree-tile  the name is the footprint (C1: N16E73.tif is 16-17 N, 73-74 E)

An index or sidecar states the real footprint while a tile name only implies a
nominal cell, so the name is the last resort rather than the first guess. Set
REF_MODE_OVERRIDE to force one. Imagery at the top of the folder and metadata in
a 'Meta' subfolder are matched across that split. A sidecar is recognised by a
known suffix ('.met', '_meta.txt', '.h5.iso.xml') or by carrying 'meta' in its
name with a text or XML extension -- '<scene>_META.txt' beside the tif is read
as readily as a Meta/ subfolder, while a raster called '..._metadata.tif' stays
a raster, because the extension decides.

NISAR footprints are tagged LSAR or SSAR -- from the '.met' Sensor field, else
the tag in the granule name, else the centre frequency (L ~1.24 GHz, S ~3.2 GHz).
Nothing is guessed: an untaggable footprint is UNK and shows unprefixed, and the
band filter offers only tags the folder actually holds.

Marking on the input canvas drives the reference canvas: the tile covering that
ground is brought up, centred and marked, so the reference is always showing the
place being measured. Clicking the same feature on the right then fills Ref X/Y
and the row's error.

After the first pick that provisional mark is offset by the error already
measured rather than mirroring the input exactly -- if the references so far sat
30 m west and 10 m north of their inputs, the next mark sits 30 m west and 10 m
north of this one, which is where the feature is expected to be. It is a guide
only: nothing reaches the table until the reference is actually clicked.

An index states one box per image, nodata corners included, so a point can sit
inside two or three boxes and be in the fill of one of them. The pixel under
the point is read from each candidate before it is offered, smallest box
first; a tile that cannot be read is trusted rather than refused.

Mark / Pan / Zoom In / Zoom Out (Ctrl+1..4) is one exclusive row applied to both
canvases at once -- leaving one marking while the other is being zoomed only
produces stray picks. Mark is the only tool that fills the table; the rest move
the view. With 'Sync Maps' on the reference follows the input's centre and
scale, so zooming either side keeps both at the same ground width, and the tile
under the new centre is brought up once the view settles -- panning the input
moves the reference onto the right tile rather than off the loaded one.

'Export CSV' writes the table with both ends also in lon/lat, so the file means
the same thing whichever grid the picks were measured on. The working CRS is
whatever projected CRS the input raster carries -- UTM, Lambert Conformal Conic,
anything -- and only an input with NO projected CRS falls back to a derived UTM
zone.

'Export SHP' writes the marked rows as a point shapefile in the working CRS --
or in WGS84 lon/lat when that CRS cannot be written into a '.prj', since a
shapefile without one opens as 'unknown' and lands nowhere. dx/dy/mag stay
metres on the working grid either way, so size a quiver marker in millimetres
rather than map units:
a point per pick at its input position, carrying in/ref coordinates in both map
units and lon/lat, the error as dx/dy (Ref - In, as in the table and the CSV),
and its magnitude and compass bearing. Two scenes over one area export to two
files that overlay directly, and quiver.py can read the lat/lon columns. In QGIS
the arrows come from either a rotated marker (rotation = bearing, size = mag) or
a geometry generator, since a metres-long error is invisible at scene scale and
has to be drawn scaled.

The mark is a solid cross, magenta for the input and yellow for its reference.
The input is commonly shown as a red/cyan composite and the reference as
greyscale, so red, green and any grey each vanish into one of the two.

Every GCP in the table also stays drawn on the input canvas, in orange, with its
row number beside it -- so the set being measured is visible as a set: where the
points are, where the gaps are, and which row a mark on the ground belongs to.
The overlay is rebuilt from the table, so a deleted row takes its mark away and
a loaded CSV brings its marks with it. Clicking one of them selects its row --
taking both canvases to it -- rather than writing a second pick on top of it;
the current row is excluded, so clicking your own mark still refines it.

The arrow keys over a canvas move that side's mark by one source pixel (Shift
for ten), rather than panning the view: while measuring, the thing being
refined is the point. The input's own pixel size is used on the left and the
reference tile's on the right, converted from its CRS, so a step is one pixel of
whatever is under the cursor. Arrow keys in the table still move between cells.

A multi-band input is composed from an R/G/B picker over the left canvas. Every
slot offers every band and a band may be repeated, so a two-band NISAR chip can
be shown any way round; the default puts band 1 in all three, which renders
grey. Bands are listed by the names the raster carries -- cog_locate's --gtiff
writes the polarization into each description, so a chip offers HH and HV rather
than 'Band 1'.

Each canvas carries a translucent 'Normalize' tool with a clip percentage. It
is an action, not a mode: it measures WHAT IS IN VIEW -- the statistics and the
pixel read are both restricted to the visible extent -- applies the SAR
sqrt-gamma stretch, and pins the result. Panning and zooming afterwards do not
re-stretch, so the picture cannot change under a measurement in progress and two
views of one scene stay comparable. Press it again to re-measure where you are;
loading another raster clears its pinning.

The clip is the same idiom as QGIS's cumulative count cut -- 2% ignores the
brightest and darkest 2% of the stretched values, 0% is a true min/max. The
range the gamma is applied over is read from the raster per band, since NISAR
products turn up as linear amplitude (0.158-0.580 on one L-band chip), as
float32 dB (about -28..+2) and as DN in the thousands; NORM_MIN..NORM_MAX
survives only as the fallback for a raster that cannot be measured. Until
Normalize is pressed, the input clips each channel at its 2%-98% percentiles
over the whole raster.

Every measurement prints the view range, the clip and the resulting stretch, so
it can be checked against what QGIS reports for the same raster.

NISAR rasters are UTM and the C1/L8 references are WGS84. By default both
canvases are pinned to the working CRS and QGIS reprojects the reference as it
draws, so In and Ref are directly comparable and a pick needs no conversion; set
REF_CANVAS_CRS = "wgs84" to draw the reference in its own CRS instead, converting
picks rather than pixels. The working CRS is adopted from the input raster when
that carries a projected one, falling back to WORKING_CRS_DEFAULT -- a fixed zone
is wrong as soon as a scene sits in another, and an LSAR frame is wide enough to
straddle two.

Which references are offered is decided against the input scene's own lon/lat
footprint, read from its sidecar when one sits beside it, rather than its
north-up extent.
"""

import csv
import json
import math
import os
import sys
import re
import threading
import xml.etree.ElementTree as ET
import numpy as np
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QTableWidget, QTableWidgetItem, QPushButton,
                             QFileDialog, QHeaderView, QCheckBox, QComboBox,
                             QMessageBox, QApplication, QShortcut, QLabel,
                             QFrame, QButtonGroup, QDialog, QDialogButtonBox,
                             QInputDialog, QProgressDialog)
from PyQt5.QtCore import Qt, QObject, QEvent, QTimer, QRectF, QSettings
from PyQt5.QtGui import QKeySequence, QFont, QColor, QPen
from qgis.gui import (QgsMapCanvas, QgsMapTool, QgsMapToolPan, QgsMapToolZoom,
                      QgsVertexMarker, QgsMapCanvasItem)
from qgis.core import (QgsProject, QgsPointXY, QgsRasterLayer, QgsVectorLayer,
                       QgsGeometry, QgsCoordinateReferenceSystem,
                       QgsCoordinateTransform, QgsSingleBandGrayRenderer,
                       QgsMultiBandColorRenderer, QgsContrastEnhancement,
                       QgsRasterBandStats, QgsRectangle, QgsFields, QgsField,
                       QgsFeature, QgsVectorFileWriter, QgsWkbTypes)
from PyQt5.QtCore import QVariant


# ── CONSTANTS ─────────────────────────────────────────────────────────────────
# Both views are now set from an explicit ground rectangle -- see
# REF_VIEW_WIDTH_M below for why. The old fixed zoom scales are gone with the
# last zoomScale() call that used them.
left_view_width = 5000       # ground width of the input view, metres (fallback)
# Selecting a row zooms both canvases to the input's own resolution, not a
# fixed ground width: ROW_VIEW_ZOOM screen pixels per input pixel (10 = 10x
# magnified from 1:1). A fixed 5 km was 26 pixels of a 191 m HS scene -- a
# few blurry blocks -- and 860 pixels of a 5.8 m LISS-4 one. Clamped to
# ROW_VIEW_MIN_M .. ROW_VIEW_MAX_M of ground.
ROW_VIEW_ZOOM  = 10.0         # the reference canvas's width (judged good)
# The input is coarser than its reference (191 m HS over 15 m Landsat): at 10
# screen pixels per pixel it is a few blurry blocks. It gets its own, gentler
# magnification -- each canvas zoomed for the resolution it shows.
ROW_VIEW_ZOOM_INPUT = 2.0
ROW_VIEW_MIN_M = 200.0
ROW_VIEW_MAX_M = 200000.0
NORM_GAMMA  = 0.5         # gamma exponent for sqrt stretch (0.5 = square root)

# The range the gamma is applied over is read from the raster, per band: NISAR
# products turn up as linear amplitude (an L-band chip here reads 0.158-0.580 on
# band 1 and 0.07-0.27 on band 2), as float32 dB (about -28..+2), and as DN in
# the thousands. No single hard-coded range fits those, and the failure is
# silent -- a range far above the data leaves every pixel at the bottom of the
# curve and the scene renders black.
# Clip taken off each end when Normalize measures a view, as a percentage. The
# same idiom as QGIS's cumulative count cut: 2% ignores the brightest and
# darkest 2% of the stretched values, so a few bright scatterers cannot set the
# whole scene. 0% is a true min/max.
NORM_CLIP_CHOICES = (0.0, 0.5, 1.0, 2.0, 5.0)
NORM_CLIP_DEFAULT = 2.0

NORM_USE_DATA_RANGE = True
NORM_MIN    = 0           # fallback range, used only when the raster cannot be
NORM_MAX    = 1500        # measured, or with NORM_USE_DATA_RANGE off

# Working (projected) CRS the table's In/Ref columns and the error metres live in.
# Adopted from the input TIF when that carries a projected CRS; this is the fallback.
WORKING_CRS_DEFAULT = "EPSG:32644"     # UTM 44N
# A geographic input carries no metric CRS to adopt, so one is derived from the
# scene's own centre rather than leaving the default standing over a scene that
# may be anywhere on Earth. Standard 6 deg zones: the Norway/Svalbard exceptions
# move a boundary, which changes which zone a scene near it lands in but not
# whether the measurement is sound.
UTM_ZONE_WIDTH_DEG = 6.0
UTM_LAT_LIMITS     = (-80.0, 84.0)

# Sidecar metadata sitting beside '<product>.h5': SSAR ships '<product>.met',
# a plain text file; LSAR ships '<product>.h5.iso.xml', ISO 19115-2. Both are
# scanned, and each footprint is tagged with its band.
# '_meta.txt' is kept for folders written before the '.met' convention.
META_SUFFIXES_TEXT = (".met", "_meta.txt")
META_SUFFIX_XML    = ".iso.xml"

# A sidecar is also recognised by carrying 'meta' anywhere in its NAME, which is
# how some processors label one -- '<scene>_META.txt', 'METADATA.xml' -- rather
# than by a fixed suffix. The EXTENSION still decides which parser runs, and
# only these are considered: a raster called '..._metadata.tif' and an index
# called '..._meta.shp' both have 'meta' in the name and are not sidecars.
META_NAME_TOKEN     = "meta"
META_NAME_EXTS_XML  = (".xml",)
META_NAME_EXTS_TEXT = (".txt", ".met", ".json", ".hdr", ".ini", ".dat")

# NISAR L-band is centred near 1.24 GHz, S-band near 3.2 GHz. Anything below this
# split is LSAR, anything above is SSAR.
BAND_SPLIT_HZ = 2.0e9
BAND_UNKNOWN  = "UNK"

# A reference collection declares its tile footprints in one of three ways. The
# folder is inspected and the mode chosen automatically; set REF_MODE_OVERRIDE to
# one of the REF_MODE_* values below to force it when the guess is wrong.
REF_MODE_SIDECAR = "sidecar"       # one metadata file per raster (NISAR, S1)
REF_MODE_INDEX   = "index-shp"     # one shapefile indexing the whole set (L8)
REF_MODE_TILE    = "degree-tile"   # the footprint is in the name (C1: N16E73)
REF_MODE_HEADER  = "raster-header"  # fallback for user testing: corners from a
                                    # meta file beside each tif, else its own header
REF_MODE_OVERRIDE = None
REF_HEADER_FALLBACK = True          # use REF_MODE_HEADER when nothing else places

# 'N16E73.tif' is the cell whose SOUTH-WEST corner is 16 N, 73 E, i.e. 16-17 N
# by 73-74 E. Change this if a collection is tiled at another step.
DEGREE_TILE_SIZE = 1.0

RASTER_EXTS = (".tif", ".tiff", ".vrt")

# Subfolder names that hold the metadata rather than the imagery.
META_DIR_NAMES = ("meta", "metadata")

# A reference collection is often filed into subfolders -- by region, by year, or
# imagery above with a Meta/ beside it. The whole tree is walked to this depth,
# stopping at the file cap so pointing the picker at a huge drive cannot hang.
REF_SCAN_DEPTH    = 4
# A full Landsat or Sentinel archive is hundreds of thousands of files once the
# sidecars are counted, and the cap is on files walked rather than rasters kept,
# so a low one silently truncates a real collection. High enough to hold one,
# still low enough that a drive root reports instead of hanging.
REF_SCAN_MAX_FILES = 250000

# Which CRS the reference canvas draws in. "working" matches the input canvas,
# so In and Ref are directly comparable and a pick needs no conversion, at the
# cost of QGIS reprojecting the WGS84 reference as it draws. Switch to "wgs84"
# if that reprojection is slow on a given machine -- picks are then converted
# instead, and every other behaviour is identical.
REF_CANVAS_CRS = "working"      # "working" | "wgs84"

# How long the input view must sit still before the reference TILE is swapped.
# With Sync Maps on the reference centre follows every extentsChanged, which is
# cheap; choosing which tile sits under a new centre walks the filtered
# footprint list, which is not something to do on every mouse-move of a drag.
SYNC_TILE_DEBOUNCE_MS = 150

# Ground width of the reference view, in metres. The extent is set from an
# explicit rectangle rather than setCenter + zoomScale: a scale depends on the
# widget's size and DPI and quietly does nothing on a canvas that has not been
# laid out yet, which leaves the view at the origin with the raster off-screen.
REF_VIEW_WIDTH_M = 2000.0
# Draw the reference at the input's resolution (the L8 15 m pan averaged to
# 42 m for MV, 191 m HS, 320 m HV, 1180 m ML) so the two canvases show the same
# level of detail. A cached copy; picks land where they would on the original.
REF_MATCH_INPUT_RES = True

# Map tools offered on both canvases, in button order. "mark" is the measuring
# tool -- it is what fills the table; the rest only move the view.
TOOL_MARK     = "mark"
TOOL_PAN      = "pan"
TOOL_ZOOM_IN  = "zoom in"
TOOL_ZOOM_OUT = "zoom out"
MAP_TOOLS = (TOOL_MARK, TOOL_PAN, TOOL_ZOOM_IN, TOOL_ZOOM_OUT)

# Arrow keys nudge the marked point by this many source pixels; Shift multiplies
# it, for closing a gap of tens of pixels without holding the key down.
NUDGE_PIXELS       = 1
NUDGE_SHIFT_FACTOR = 10

# A solid cross, in a colour that is not in the imagery. The input is commonly
# shown as a red/cyan composite and the reference as greyscale, so red, green
# and any grey are all poor marks; magenta and yellow sit outside both.
MARKER_SIZE        = 20
MARKER_PEN_WIDTH   = 2
MARKER_COLOR_INPUT = (255, 0, 255)     # magenta: the pick being measured
MARKER_COLOR_REF   = (255, 255, 0)     # yellow: its reference

# Every GCP in the table stays drawn on the INPUT canvas, numbered by its row,
# so the set being measured is visible as a set: where the points are, where
# the gaps are, and which row a mark on the ground belongs to. One pick at a
# time says nothing about coverage, and coverage is what an accuracy figure
# rests on. The reference canvas is deliberately left alone -- it only ever
# shows the one tile the current row is measured against, so a numbered set
# there would be marks from other tiles drawn over this one's ground.
GCP_SHOW_ALL_INPUT  = True
GCP_LABEL_INPUT     = True     # set False if the numbers misbehave on a build
MARKER_COLOR_GCP    = (255, 140, 0)    # orange: a GCP already recorded
GCP_MARKER_SIZE     = 14       # smaller than the live cross, which stays magenta
GCP_MARKER_PEN      = 2
GCP_LABEL_OFFSET_PX = 9
GCP_LABEL_FONT_PT   = 9

# Clicking a GCP already on the canvas selects its row rather than writing a
# second pick on top of it. In screen pixels, so the reach is the same however
# far the view is zoomed in -- in map units it would be metres at one zoom and
# kilometres at another.
GCP_CLICK_SELECTS_ROW = True
GCP_PICK_RADIUS_PX    = 10

# Rows are started by marking, not by 'Add Row'. A press on the input canvas
# starts a new row when the selected one is already complete (input AND
# reference) -- unless it lands on that row's own input mark, which refines it,
# or Shift is held, which always marks the selected row. A row still missing
# either pick is filled in rather than abandoned. The reference canvas never
# starts a row while one is selected: a second click there is a correction to
# the reference just picked, far more often than the start of a new point.
AUTO_ADD_ROWS = True

# Give a canvas the keyboard as soon as the cursor is over it, so the arrow-key
# nudge works without clicking first. A table cell being typed into keeps it.
CANVAS_FOCUS_ON_HOVER = True

# An index states one box per image, nodata corners included, so a point can
# sit inside two or three boxes and be in the fill of one of them -- and the
# smallest box is as likely to be the empty one as any other. Before a tile is
# offered, the pixel under the point is read from the tile itself: fill there
# means it does not cover this ground, whatever its box says. One pixel per
# candidate, and only at the moment a point is picked.
# Where the provisional reference mark goes when a point is marked on the input.
# The first pick has nothing to go on and mirrors the input exactly; after that
# the offset already measured is the best guess at where the same feature sits
# on the reference, which is a far shorter distance for the eye to travel at the
# zoom this work is done at.
#
# It is a GUIDE ONLY. Nothing is written to the table until the reference is
# actually clicked: a predicted position written as a measurement would feed
# back into the statistics it came from, and every error after the first would
# read as exactly the mean, driving RMSE and CE90 towards zero.
# It also governs 'Sync Maps': panning the input shows the reference where the
# feature should be, not at the same coordinates. Off, both are exact mirrors.
PREDICT_REF_MARK = True
AUTO_MARK_KEY = "auto_mark"      # Auto-mark checkbox, remembered
PREDICT_FROM     = "mean"      # "mean" | "median" | "last"

REF_PROBE_PIXEL = True
# What counts as "no data here" on top of the raster's own declared nodata and
# NaN. 0 is the usual fill; 3 is what an earlier ADRIN pipeline wrote, and is
# carried over from the corner_coord definition used there.
REF_FILL_VALUES = (0, 3)

# Which CRS 'Export SHP' writes the GEOMETRY in.
#   "working" -- the input raster's own CRS, so the points land on the scene and
#                on a second export over the same area. Falls back to lon/lat
#                unless that CRS carries a PUBLIC authority code, and again
#                afterwards if the '.prj' did not get written -- see
#                export_crs_choice and prj_is_usable.
#   "wgs84"   -- always lon/lat, which every GIS reads.
# dx/dy/mag stay METRES on the working grid either way: they are the
# measurement, not a length in the output CRS. Size a quiver marker in
# millimetres rather than map units, or a lon/lat layer reads metres as degrees.
SHP_EXPORT_CRS = "working"        # "working" | "wgs84"

# Shapefile export, for quiver.py and for comparing two scenes over one area in
# QGIS. DBF caps a field name at 10 characters, so these are already at the
# limit -- do not lengthen them.
SHP_FIELDS = [
    ("row",     "int"),      # 1-based table row, so a point maps back to a pick
    ("in_x",    "double"), ("in_y",    "double"),
    ("in_lon",  "double"), ("in_lat",  "double"),
    ("ref_x",   "double"), ("ref_y",   "double"),
    ("ref_lon", "double"), ("ref_lat", "double"),
    ("dx",      "double"), ("dy",      "double"),
    ("mag",     "double"), ("bearing", "double"),
]

# Percentile clip for the input composite. A min/max stretch on SAR is dominated
# by a handful of bright scatterers and leaves the scene black.
# CE90: the radius holding 90% of a circular normal error. The radial error is
# then Rayleigh and its 90th percentile is 2.146 sigma, with sigma the RMS of
# the two axes -- equivalently 1.5175 x the radial RMSE. The circle is only a
# fair model while the two axes are comparable; NSSDA draws that line at a
# min/max ratio of 0.6, below which the figure is reported with a caveat rather
# than presented as if the error really were circular.
CE90_SIGMA = 2.146
# Which CE90 is reported. "empirical" (the mission team's): the 90th percentile
# of the radial errors themselves -- sorted, the value at index
# floor(0.9 x (n - 1)). Right whatever the errors look like, including the
# usual case here of a large common bias with little scatter, where the
# circular-normal formula above (2.146 sigma, kept as ce90_nssda) overstates
# it: 215 points all ~14.8 km off read 15.6 km empirically, 22.5 km by formula.
# "nssda": the formula.
CE90_METHOD = "empirical"


# What the error columns measure.
#   "ground" -- true east / north metres on the WGS84 ellipsoid, from the
#               geodesic between the two picks' lon/lat. Independent of any
#               map grid, so it holds across a 500 km swath that spans 2-3 UTM
#               zones: one grid stretches distance by ~0.4% and turns its axes
#               ~1.6 deg from north 580 km from its central meridian, which at
#               a 70 km error is ~300 m of magnitude and ~2 km moved between
#               X and Y. Bearing is then a true bearing.
#   "grid"   -- Ref - In on the working CRS.
# Sign: every error is Ref - In (the mission team's convention): how far, and
# which way, the reference lies from where the input put the feature -- the
# correction to apply to the input.
# The provisional reference mark always uses grid offsets: it moves a view on
# that grid. A row whose ends cannot be put in lon/lat falls back to grid.
ERROR_FRAME = "auto"
#   "auto"   -- the mission team's convention where it exists: an input with
#               its own projected CRS (LCC, UTM) is measured on that map grid,
#               easting / northing as the product defines them; a geographic
#               (lat/lon) input has no product grid -- RIVAL's UTM zone would be
#               arbitrary and distort its edges -- so it is measured on the
#               ground.
# Print each finished row's picks, step by step, to the QGIS Python console:
# working-CRS, lon/lat, each raster's own CRS and pixel, grid and ground error.
TRACE_PICKS = True

# Every export also writes <name>_stats.csv beside it: the accuracy figures for
# the fully marked rows, so a run's numbers travel with its picks.
EXPORT_STATS = True

# Exports ask only for a FOLDER; the files are named after the folder the
# input sits in, <folder name><EXPORT_SUFFIX>.csv / .shp / _stats.csv. The
# output folder is remembered.
EXPORT_SUFFIX = "_rival"
# Each kind of export gets its own subfolder of the output folder.
EXPORT_SUBDIRS = {"csv": "csv", "shp": "shp", "stats": "stats", "plots": "plots"}

# 'Load Input' takes a scene FOLDER. Of its many rasters (*_Height.tif,
# *_SatEle.tif, ...) the scene is the one named *GTD_*_1.tif or *ITD_*_1.tif
# (INPUT_SCENE_PATTERN, matched on the name without extension, any case) --
# asked which when more than one is there. The chosen bands are written to a
# COG beside it, which is what the canvas loads; an existing COG for the same
# bands is reused rather than rebuilt.
# With more than three bands the display bands are picked automatically, the
# way the G1A automatch engine picks bands to match on (band_quality and
# pick_bands, ported from g1a_automatch/automatch_engine.py on branch
# claude/fervent-goldberg-asdn6s): every band is scored for fine detail above
# its own noise and striping, and the best three at least 1/30 of the bands
# apart are taken -- so a hazy, dark, noisy or striped band, and three
# neighbours of one peak, are not. A choice made by hand (Shift+Load Input
# Folder) is remembered for that product type and wins.
AUTO_PICK_BANDS = True
# Always ask which 3 bands go into the COG (Red/Green/Blue drop-downs),
# preselected with the last choice for this band count, else the automatic
# pick. Bands of one product can be misregistered by kilometres against each
# other, so the bands measured on must be a deliberate choice.
ALWAYS_ASK_BANDS = True
COG_COUNT_KEY = "cog_count"     # last 1-or-3 answer
INPUT_SCENE_PATTERN = r"(ITD|GTD)_.*_1$"
COG_SUFFIX = "_cog"
# COGs are written on this machine, never beside the product: the product
# folder is on the server. One subfolder per product folder keeps two scenes
# with the same tif name apart. Empty = beside the source (the old way).
COG_CACHE_DIR = "~/RIVAL_cog"   # default; the COG Folder button overrides it
COG_FOLDER_KEY = "cog_folder"
COG_CREATION_OPTIONS = ["COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER",
                        "NUM_THREADS=ALL_CPUS", "OVERVIEWS=AUTO"]

# The reference folder is remembered between sessions and loaded on start-up;
# 'Select Reference Folder' is then only needed to change it.
REMEMBER_REF_FOLDER = True
SETTINGS_ORG, SETTINGS_APP = "NRSC", "RIVAL"
CE90_MIN_AXIS_RATIO = 0.6

RGB_CLIP_LOW  = 0.02
RGB_CLIP_HIGH = 0.98

# Pixels sampled when working out a stretch. Unbounded, QGIS reads the WHOLE
# raster at full resolution to build the histogram -- per band, on the GUI
# thread -- which on a large COG is minutes of a frozen window. This is the
# same figure QGIS itself uses for its estimated min/max.
RASTER_SAMPLE_SIZE = 250000

# Which band each channel starts on. All three on band 1 renders grey, so the
# scene is legible before any choice is made; NISAR carries HH and HV, and which
# pairing is useful depends on the scene.
RGB_DEFAULT_BANDS = (1, 1, 1)


# ── BEGIN PURE HELPERS ────────────────────────────────────────────────────────
# Everything between these markers is plain Python -- no Qt, no QGIS -- so the
# metadata parsing can be exercised without a QGIS session. tests_rival_meta.py
# execs exactly this slice.

_ISO_NS = {
    "gmd": "http://www.isotc211.org/2005/gmd",
    "gco": "http://www.isotc211.org/2005/gco",
    "gml": "http://www.opengis.net/gml/3.2",
    "gmx": "http://www.isotc211.org/2005/gmx",
    "eos": "http://earthdata.nasa.gov/schema/eos",
    "gmi": "http://www.isotc211.org/2005/gmi",
}


def band_from_name(name):
    """LSAR / SSAR spelled out in a file or granule name, if it is there."""
    upper = (name or "").upper()
    for tag in ("LSAR", "SSAR"):
        if tag in upper:
            return tag
    return None


def band_from_frequency(hz):
    """NISAR centre frequency -> band tag. L-band ~1.24 GHz, S-band ~3.2 GHz."""
    try:
        hz = float(hz)
    except (TypeError, ValueError):
        return None
    if hz <= 0:
        return None
    return "LSAR" if hz < BAND_SPLIT_HZ else "SSAR"


def close_ring(ring):
    """Return the ring with its first vertex repeated at the end."""
    if len(ring) >= 3 and ring[0] != ring[-1]:
        return list(ring) + [ring[0]]
    return list(ring)


def ring_wkt(ring):
    """POLYGON WKT for an ordered vertex list. Returns None if under 3 vertices."""
    if not ring or len(ring) < 3:
        return None
    closed = close_ring(ring)
    pts = ",".join(f"{x} {y}" for x, y in closed)
    return f"POLYGON(({pts}))"


def gcp_points(rows):
    """(number, x, y) for every table row carrying an input pick.

    The number is the table's own 1-based row, so a mark on the canvas, a line
    in the table and a point in the exported shapefile all carry one identifier.
    A row with no input pick yet -- blank, mid-typing, or the (0, 0) a new row
    starts at -- contributes nothing rather than a mark at the projection
    origin, which for a UTM scene is several hundred kilometres away.
    """
    out = []
    for i, pair in enumerate(rows, start=1):
        try:
            x, y = float(pair[0]), float(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        if x == 0.0 and y == 0.0:
            continue
        out.append((i, x, y))
    return out


def predicted_offset(errors, mode="mean"):
    """The (dx, dy) to expect on the next pick, from the errors already measured.

    None when there is nothing to go on, which is the first pick of a session.

    'mean' averages every completed row, 'median' resists one bad pick, 'last'
    follows the most recent. The axes are taken independently, so a median pair
    need not be an error that was actually measured -- which is fine, since this
    is a guess at where to look rather than a measurement.
    """
    pts = []
    for e in errors:
        try:
            pts.append((float(e[0]), float(e[1])))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    if not pts:
        return None
    if mode == "last":
        return pts[-1]
    if mode == "median":
        def med(v):
            v = sorted(v)
            mid = len(v) // 2
            return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2.0
        return (med([p[0] for p in pts]), med([p[1] for p in pts]))
    n = len(pts)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


# Authority prefixes that look like a code and are not one: QGIS mints
# 'USER:100001' for a CRS it stored in the local profile, so nothing outside
# that one QGIS installation can resolve it.
LOCAL_AUTHORITIES = ("USER", "CUSTOM")

# What the root of a '.prj' looks like, WKT1 and WKT2 alike.
PRJ_ROOTS = ("PROJCS", "GEOGCS", "GEOCCS", "PROJCRS", "GEOGCRS",
             "BOUNDCRS", "COMPD_CS", "COMPOUNDCRS")


def portable_authid(authid):
    """True when the code names a CRS another GIS can look up.

    'EPSG:32644' and 'ESRI:102024' travel; 'USER:100001' is an authority code
    in shape only, and an empty one is none at all.
    """
    if not authid or ":" not in authid:
        return False
    authority, _, code = authid.partition(":")
    if not code.strip():
        return False
    return authority.strip().upper() not in LOCAL_AUTHORITIES


def prj_is_usable(text):
    """True when '.prj' text actually names a CRS.

    A missing or empty '.prj' is the failure this guards. The layer then opens
    as 'unknown' and QGIS draws it in the PROJECT CRS -- which reads Lambert
    metres as degrees and scatters the points far off the scene they were
    measured on, while the raster beside them sits exactly where it should.
    """
    if not text:
        return False
    head = text.replace("\ufeff", "").strip().upper()
    return any(head.startswith(root + "[") for root in PRJ_ROOTS)


def export_crs_choice(mode, is_valid, authid):
    """Whether the shapefile geometry goes out in the working CRS or in lon/lat.

    (use_lonlat, reason). A shapefile carries its CRS in a sidecar '.prj', and
    whether one gets written -- and whether what lands in it resolves anywhere
    else -- is the writer's decision, not ours. Two things looked like evidence
    and were not: a CRS QGIS draws perfectly well can still yield no '.prj', and
    a WKT it will print for you is not a WKT it will write. A Lambert Conformal
    Conic read off a raster is exactly that case.

    So the test is the one property that does travel: a public authority code.
    Without one the geometry goes out in lon/lat, because EPSG:4326 is resolved
    by every GIS there is, and because the same lon/lat already goes into the
    CSV, so the two exports agree. save_shapefile then reads the '.prj' back and
    falls back a second time if the writer still produced nothing.
    """
    if mode == "wgs84":
        return True, "SHP_EXPORT_CRS='wgs84'"
    if not is_valid:
        return True, "the working CRS is not valid"
    if portable_authid(authid):
        return False, None
    return True, ("the working CRS ({}) is not one another GIS can look up, so "
                  "a '.prj' naming it would not travel with the file".format(
                      authid or "no authority code"))


_WGS84_A = 6378137.0
_WGS84_F = 1 / 298.257223563


def ground_offset(in_lonlat, ref_lonlat):
    """(east, north) metres from the reference to the input pick, on WGS84.

    Vincenty's inverse formula: the geodesic distance s and its azimuth a at
    the reference, so east = s sin a, north = s cos a -- the error as a
    surveyor on the ground at the reference would measure it, in no map grid.
    Agrees with PROJ's geodesic (pyproj.Geod) to well under a millimetre at
    these distances. None if the iteration does not converge (only for
    near-antipodal points, never two picks of one feature).
    """
    lon1, lat1 = map(math.radians, ref_lonlat)
    lon2, lat2 = map(math.radians, in_lonlat)
    a, f = _WGS84_A, _WGS84_F
    b = a * (1 - f)
    L = lon2 - lon1
    U1 = math.atan((1 - f) * math.tan(lat1))
    U2 = math.atan((1 - f) * math.tan(lat2))
    sU1, cU1, sU2, cU2 = math.sin(U1), math.cos(U1), math.sin(U2), math.cos(U2)
    lam = L
    for _ in range(200):
        sl, cl = math.sin(lam), math.cos(lam)
        ss = math.hypot(cU2 * sl, cU1 * sU2 - sU1 * cU2 * cl)
        if ss == 0:
            return (0.0, 0.0)
        cs = sU1 * sU2 + cU1 * cU2 * cl
        sigma = math.atan2(ss, cs)
        sa = cU1 * cU2 * sl / ss
        c2a = 1 - sa * sa
        c2sm = cs - 2 * sU1 * sU2 / c2a if c2a else 0.0
        C = f / 16 * c2a * (4 + f * (4 - 3 * c2a))
        prev = lam
        lam = L + (1 - C) * f * sa * (sigma + C * ss * (c2sm + C * cs * (-1 + 2 * c2sm * c2sm)))
        if abs(lam - prev) < 1e-12:
            break
    else:
        return None
    u2 = c2a * (a * a - b * b) / (b * b)
    A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)))
    B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)))
    ds = B * ss * (c2sm + B / 4 * (cs * (-1 + 2 * c2sm * c2sm)
                                   - B / 6 * c2sm * (-3 + 4 * ss * ss) * (-3 + 4 * c2sm * c2sm)))
    dist = b * A * (sigma - ds)
    az = math.atan2(cU2 * math.sin(lam), cU1 * sU2 - sU1 * cU2 * math.cos(lam))
    return (dist * math.sin(az), dist * math.cos(az))


def csv_record(index, cells, in_lonlat, ref_lonlat):
    """One CSV row: the table's own six columns, then the row number and lon/lat.

    The first six keep their order and meaning, so a file written before this
    still reads and anything parsing by position is unaffected.

    lon/lat is left BLANK rather than zero for an end that has not been marked.
    A (0, 0) map coordinate transforms to a real place on Earth -- the Gulf of
    Guinea for a geographic CRS, some point offshore for a projected one -- and
    writing that would read as a measurement rather than an empty cell.
    """
    out = [("" if c is None else str(c)) for c in cells[:6]]
    out += [""] * (6 - len(out))

    def pair(ll):
        try:
            return [f"{float(ll[0]):.8f}", f"{float(ll[1]):.8f}"]
        except (TypeError, ValueError, IndexError):
            return ["", ""]

    return out + [str(index)] + pair(in_lonlat) + pair(ref_lonlat)


def pixel_for_point(gt, x, y):
    """(col, row) in a north-up raster for a map coordinate in its own CRS.

    GDAL's geotransform is (originX, pixelW, rowRot, originY, colRot, pixelH),
    with pixelH negative for a north-up raster -- an ordering that makes a
    misread place the point somewhere plausible rather than fail. A rotated
    grid (either rotation term non-zero) returns None rather than a position
    computed as though it were north-up.
    """
    try:
        ox, px, rx, oy, ry, py = gt
    except (TypeError, ValueError):
        return None
    if not px or not py or rx or ry:
        return None
    return (int(math.floor((x - ox) / px)), int(math.floor((y - oy) / py)))


def is_data_value(value, nodata, fill_values):
    """Does a pixel carry data, or is it fill?

    NaN is fill however it was declared: NaN != NaN, so comparing it against a
    nodata value would keep it, which is the same trap that once rendered a
    whole scene black here. Fill values are compared as floats so an integer
    band and a float one behave alike.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    if v != v:
        return False
    try:
        if nodata is not None and v == float(nodata):
            return False
    except (TypeError, ValueError):
        pass
    return not any(v == float(f) for f in fill_values)


def pick_starts_new_row(on_input, has_row, has_in, has_ref, near_own_input,
                        keep_row=False):
    """Whether a press on a canvas starts a new table row.

    No row selected: always -- there is nowhere else for the pick to go.
    Otherwise the selected row is marked, except in one case: it is already
    complete, the press is on the input canvas, and it is not on that row's own
    input mark. That is the next point being measured. keep_row (Shift) forces
    the selected row whatever else holds.
    """
    if not has_row:
        return True
    if keep_row or not (has_in and has_ref):
        return False
    return bool(on_input and not near_own_input)


def nearest_gcp(points, x, y, radius):
    """The nearest (number, x, y) within `radius` of a position, or None.

    Ties go to the lower row number, so clicking where two picks coincide lands
    on the same one every time rather than on whichever came first out of the
    table.
    """
    best, best_d2 = None, None
    r2 = radius * radius
    for n, px, py in points:
        d2 = (px - x) ** 2 + (py - y) ** 2
        if d2 > r2:
            continue
        if best is None or d2 < best_d2 or (d2 == best_d2 and n < best[0]):
            best, best_d2 = (n, px, py), d2
    return best


def utm_epsg_for(lon, lat):
    """The EPSG code of the UTM zone covering a lon/lat, or None outside them.

    UTM is undefined beyond 84 N / 80 S, and a scene there needs a polar
    stereographic CRS rather than a silently wrong zone.
    """
    if not (-180.0 <= lon <= 180.0):
        return None
    if not (UTM_LAT_LIMITS[0] <= lat <= UTM_LAT_LIMITS[1]):
        return None
    zone = int((lon + 180.0) // UTM_ZONE_WIDTH_DEG) + 1
    zone = min(max(zone, 1), 60)
    return (32600 if lat >= 0 else 32700) + zone


def rings_bounds(rings):
    """(min_lon, min_lat, max_lon, max_lat) over several rings, or None."""
    xs = [x for ring in rings for x, _ in ring]
    ys = [y for ring in rings for _, y in ring]
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def format_bounds(b):
    """A lon/lat box as something readable in a dialog."""
    if not b:
        return "empty"
    return (f"{b[1]:.3f}..{b[3]:.3f} lat, {b[0]:.3f}..{b[2]:.3f} lon")


def parse_pos_list(text):
    """gml:posList -> [(lon, lat), ...].

    NISAR writes comma-separated 'lon lat height' triples; the GML default is one
    whitespace-separated run. Both are accepted, and a 2-value (lon lat) run too.
    """
    if not text:
        return []
    chunks = [c for c in text.replace("\n", " ").split(",") if c.strip()]
    if len(chunks) > 1:
        ring = []
        for chunk in chunks:
            parts = chunk.split()
            if len(parts) >= 2:
                ring.append((float(parts[0]), float(parts[1])))
        return ring
    parts = text.split()
    for step in (3, 2):
        if len(parts) >= 3 * step and len(parts) % step == 0:
            return [(float(parts[i]), float(parts[i + 1]))
                    for i in range(0, len(parts), step)]
    return []


def parse_meta_json(obj, source="<met>"):
    """SSAR '.met' JSON -> footprint record, or None.

    Two corner sets are given. Image* is the real slanted swath; Prod* is the
    north-up product grid the raster spans, which includes the nodata wedges
    either side. Image* is preferred for the same reason the ISO ring is
    preferred over a bounding box -- it does not claim ground the scene has no
    data over. Prod* is the fallback.
    """
    def ring_for(prefix):
        out = []
        for corner in ("UL", "UR", "LR", "LL"):
            lat = obj.get(f"{prefix}{corner}Lat")
            lon = obj.get(f"{prefix}{corner}Lon")
            if lat is None or lon is None:
                return None
            try:
                out.append((float(lon), float(lat)))
            except (TypeError, ValueError):
                return None
        return out

    ring = ring_for("Image")
    extent = "image"
    if ring is None:
        ring, extent = ring_for("Prod"), "product-grid"
    if ring is None:
        print(f"[META] {source}: no Image*/Prod* corner set")
        return None

    band = band_from_name(str(obj.get("Sensor", ""))) or band_from_name(source)
    if band is None:
        band = band_from_name(str(obj.get("OTSProductID", "")))

    crs = None
    epsg = obj.get("EPSG")
    if epsg not in (None, ""):
        try:
            crs = f"EPSG:{int(epsg)}"
        except (TypeError, ValueError):
            crs = None

    # OTSProductID is the bare product id, no extension. Leave it that way: what
    # sits in the reference folder is '<product>.tif', not the '.h5', and
    # match_raster only ever looks for rasters.
    return {
        "ring": ring,
        "band": band or BAND_UNKNOWN,
        "crs": crs,
        "granule": obj.get("OTSProductID") or None,
        "source": f"met-json ({extent})",
    }


def parse_meta_text(content, source="<text>"):
    """Text sidecar -> footprint record, or None.

    SSAR '.met' is JSON; the older '_meta.txt' is gdalinfo output, whose corner
    lines look like  Upper Left  ( 78.0312500,  17.1234500).
    """
    stripped = content.lstrip()
    if stripped.startswith("{"):
        try:
            return parse_meta_json(json.loads(stripped), source)
        except (ValueError, AttributeError) as e:
            print(f"[META] {source}: JSON parse error: {e}")
            return None

    corners = {}
    label_map = {
        "Upper Left":  "UL", "Upper Right": "UR",
        "Lower Left":  "LL", "Lower Right": "LR",
    }
    for raw_line in content.splitlines():
        line = raw_line.strip()
        for label, key in label_map.items():
            if label in line and "(" in line and "," in line:
                try:
                    lon = float(line.split("(")[1].split(",")[0].strip())
                    lat = float(line.split("(")[1].split(",")[1]
                                .strip().split(")")[0])
                    corners[key] = (lon, lat)
                except (IndexError, ValueError) as e:
                    print(f"[META] {label} in {source}: {e}")
                break
    if len(corners) != 4:
        missing = {"UL", "UR", "LL", "LR"} - set(corners.keys())
        print(f"[META] {source}: missing {sorted(missing)}")
        return None

    band = band_from_name(content)
    if band is None:
        m = re.search(r"(?:centre|center)\s*frequency\s*[:=]?\s*"
                      r"([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)",
                      content, re.IGNORECASE)
        if m:
            band = band_from_frequency(m.group(1))
    if band is None:
        m = re.search(r"\bband\s*[:=]\s*([LS])\b", content, re.IGNORECASE)
        if m:
            band = m.group(1).upper() + "SAR"

    m = re.search(r"Files\s*:?\s+(\S+\.(?:tif|tiff|vrt))", content, re.IGNORECASE)
    return {
        "ring": [corners["UL"], corners["UR"], corners["LR"], corners["LL"]],
        "band": band or BAND_UNKNOWN,
        "crs": None,
        "granule": m.group(1) if m else None,
        "source": "text",
    }


def _iso_text(root, path):
    node = root.find(path, _ISO_NS)
    return node.text.strip() if node is not None and node.text else None


def parse_meta_iso_xml(content, source="<xml>"):
    """NISAR ISO 19115-2 '.iso.xml' -> footprint record, or None.

    Takes the full bounding polygon rather than a corner box: a NISAR frame is a
    slanted swath, so its four extreme corners over-cover it badly.
    """
    try:
        root = ET.fromstring(content)
    except ET.ParseError as e:
        print(f"[META] {source}: XML parse error: {e}")
        return None

    ring = []
    for node in root.iter("{%s}posList" % _ISO_NS["gml"]):
        ring = parse_pos_list(node.text)
        if len(ring) >= 3:
            break
    if len(ring) < 3:
        print(f"[META] {source}: no usable gml:posList")
        return None

    crs = None
    for node in root.iter("{%s}referenceSystemInfo" % _ISO_NS["gmd"]):
        code = _iso_text(node, ".//gmd:code/gco:CharacterString")
        if code:
            m = re.search(r"EPSG:*(\d{4,6})", code)
            crs = f"EPSG:{m.group(1)}" if m else code
            break

    granule = None
    for tag in ("{%s}FileName" % _ISO_NS["gmx"],
                "{%s}CharacterString" % _ISO_NS["gco"]):
        for node in root.iter(tag):
            if node.text and node.text.strip().endswith(".h5"):
                granule = node.text.strip()
                break
        if granule:
            break

    band = band_from_name(granule or "") or band_from_name(source)
    if band is None:
        for node in root.iter("{%s}EOS_AdditionalAttribute" % _ISO_NS["eos"]):
            name = _iso_text(node, ".//eos:name/eos:CharacterString") or ""
            if name.strip().lower() != "center frequency":
                continue
            band = band_from_frequency(
                _iso_text(node, "./eos:value/eos:CharacterString"))
            if band:
                break

    return {
        "ring": ring,
        "band": band or BAND_UNKNOWN,
        "crs": crs,
        "granule": granule,
        "source": "iso-xml",
    }


def meta_base_stem(meta_name):
    """Strip the sidecar suffix, leaving the stem its raster shares.

    '<product>.h5.iso.xml' and '<product>.met' both reduce to '<product>'.

    A name-token sidecar loses its extension and then the 'meta' label, with
    the separator beside it: '<scene>_META.txt' and 'META_<scene>.txt' both
    reduce to '<scene>'. The label is only taken as a label when a separator
    marks it off, so '<scene>_METADATA.xml' still reduces to '<scene>' while a
    file named only for being metadata -- 'METADATA.xml' -- reduces to '',
    naming no raster at all. The caller decides what an empty stem is worth:
    beside a single input raster it is that raster's, and in a reference folder
    of many it names none of them.
    """
    for suffix in (META_SUFFIX_XML,) + META_SUFFIXES_TEXT:
        if meta_name.lower().endswith(suffix.lower()):
            stem = meta_name[: -len(suffix)]
            break
    else:
        stem = os.path.splitext(meta_name)[0]
        idx = stem.lower().rfind(META_NAME_TOKEN)
        if idx != -1:
            before = stem[:idx].rstrip("_-. ")
            rest   = stem[idx + len(META_NAME_TOKEN):]
            after  = rest.lstrip("_-. ") if rest[:1] in ("_", "-", ".", " ") else ""
            stem = before or after
    if stem.lower().endswith(".h5"):
        stem = stem[:-3]
    return stem


def match_raster(files, stem, granule=None):
    """Pick the raster a sidecar describes, out of a folder listing.

    Exact stem match first, then the granule name the metadata itself gives, then
    any raster whose name starts with the stem -- DPQED_h52tif writes
    '<product>1.tif', so a plain stem+'.tif' does not always exist.

    Only rasters are ever considered. The metadata names the '.h5' it was written
    from, but what sits in the reference folder is the '.tif', so any '.h5' the
    caller passes in is reduced to its stem rather than looked for.
    """
    exts = (".tif", ".tiff", ".vrt")
    lower = {f.lower(): f for f in files}

    stems = [stem] if stem else []
    if granule:
        g = os.path.basename(granule)
        if g.lower().endswith(".h5"):
            g = g[:-3]
        stems.append(os.path.splitext(g)[0] if "." in g else g)

    for cand in stems:
        for ext in exts:
            hit = lower.get((cand + ext).lower())
            if hit:
                return hit

    if not stem:
        # '' is a prefix of every name, so the fallback below would hand back
        # whichever raster sorted first -- a silent misattribution.
        return None
    prefixed = sorted(
        f for f in files
        if f.lower().startswith(stem.lower()) and f.lower().endswith(exts)
    )
    return prefixed[0] if prefixed else None


# Degree counts are not reliably zero-padded: 'N8E76_ortho.tif' is as real as
# 'N16E073.tif'. Latitude takes 1-2 digits, longitude 1-3, and the trailing
# lookahead stops a longer run being read as a tile.
_TILE_RE = re.compile(r"^([NS])(\d{1,2})([EW])(\d{1,3})(?![0-9])", re.IGNORECASE)


def parse_degree_tile(name, size=DEGREE_TILE_SIZE):
    """'N16E73.tif' -> the degree cell it names, or None.

    The token gives the cell's south-west corner, so N16E73 spans 16-17 N by
    73-74 E. Padding is not assumed: 'N8E76', 'N16E73' and 'N16E073' all parse.
    NISAR granule names cannot collide: they start 'NISAR', and a digit must
    follow the hemisphere letter.
    """
    m = _TILE_RE.match(os.path.basename(name))
    if not m:
        return None
    ns, lat_s, ew, lon_s = m.groups()
    lat = float(lat_s) * (-1 if ns.upper() == "S" else 1)
    lon = float(lon_s) * (-1 if ew.upper() == "W" else 1)
    if not (-90.0 <= lat <= 90.0 - size) or not (-180.0 <= lon <= 180.0 - size):
        print(f"[META] {name}: tile {lat},{lon} out of range")
        return None
    return {
        "ring": [(lon, lat + size), (lon + size, lat + size),
                 (lon + size, lat), (lon, lat)],
        "band": BAND_UNKNOWN,
        "crs": None,
        "granule": None,
        "source": f"tile-name ({size:g} deg)",
    }


# Attribute names a shapefile index plausibly stores its raster names under,
# best first. Matched exactly before being matched as a substring.
NAME_FIELD_HINTS = ("filename", "file_name", "fname", "file", "name", "tile",
                    "tilename", "tile_name", "image", "scene", "location",
                    "path", "label", "id")


def rank_name_fields(field_names):
    """Order a shapefile's attributes by how likely they name the raster."""
    def score(field):
        low = field.lower()
        for i, hint in enumerate(NAME_FIELD_HINTS):
            if low == hint:
                return (0, i)
        for i, hint in enumerate(NAME_FIELD_HINTS):
            if hint in low:
                return (1, i)
        return (2, 0)
    return sorted(field_names, key=lambda f: (score(f), f.lower()))


def build_name_lookup(raster_names):
    """Case-insensitive name -> actual name, built once for a whole index pass."""
    return {n.lower(): n for n in raster_names}


def resolve_index_name(value, raster_names):
    """An index attribute's value -> the raster it names, or None.

    Values seen in the wild are a bare stem, a filename, or a full path from
    whatever machine wrote the index -- so only the basename is trusted, and a
    missing extension is filled in.

    `raster_names` is a sequence of names, or a mapping from build_name_lookup;
    pass the mapping when walking an index so the lookup is not rebuilt per
    feature.
    """
    if value is None:
        return None
    text = str(value).strip().replace("\\", "/")
    if not text:
        return None
    base = os.path.basename(text)
    if not base:
        return None
    lower = (raster_names if isinstance(raster_names, dict)
             else build_name_lookup(raster_names))
    if base.lower() in lower:
        return lower[base.lower()]
    stem = os.path.splitext(base)[0]
    for ext in RASTER_EXTS:
        hit = lower.get((stem + ext).lower())
        if hit:
            return hit
    return None


def pick_index_shapefile(names):
    """Choose the indexing shapefile from a listing, preferring 'index.shp'."""
    shps = sorted(n for n in names if n.lower().endswith(".shp"))
    if not shps:
        return None
    for shp in shps:
        if os.path.splitext(os.path.basename(shp))[0].lower() == "index":
            return shp
    return shps[0]


CORNER_RE = re.compile(
    r"(?:^|[^A-Za-z])(?:prod|img|image|scene|product)?_?(UL|UR|LR|LL)_?(LAT|LON)\w*"
    r"\s*(?:=|:|>)\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def corners_from_meta_text(text):
    """[(lon, lat)] UL, UR, LR, LL from any metadata text, or None.

    A last resort for an ad-hoc reference folder: key = value lines
    (ProdULLat = 28.35), XML tags (<ULLAT>28.35</ULLAT>, <UL_LAT>) -- the first
    complete set of the four corners wins. -9999 placeholders are skipped."""
    got = {}
    for m in CORNER_RE.finditer(text or ""):
        c, ax, v = m.group(1).upper(), m.group(2).upper(), float(m.group(3))
        if v <= -999:
            continue
        got.setdefault((c, ax), v)
    try:
        ring = [(got[(c, "LON")], got[(c, "LAT")]) for c in ("UL", "UR", "LR", "LL")]
    except KeyError:
        return None
    if not all(-180 <= lo <= 180 and -90 <= la <= 90 for lo, la in ring):
        return None
    return ring


def detect_reference_mode(names):
    """Work out how a reference folder declares its footprints, or None.

    Order matters: an explicit index or per-raster sidecar states the real
    footprint, while a tile name only implies a nominal cell, so the name is the
    last resort rather than the first guess.
    """
    if pick_index_shapefile(names):
        return REF_MODE_INDEX
    if any(is_meta_file(n) for n in names):
        return REF_MODE_SIDECAR
    if any(parse_degree_tile(n) for n in names
           if n.lower().endswith(RASTER_EXTS)):
        return REF_MODE_TILE
    return None


def is_meta_file(name):
    """Which sidecar parser a filename belongs to, or None.

    Two ways in. A known suffix -- '.met', '_meta.txt', '.h5.iso.xml' -- or
    'meta' anywhere in the name together with an extension a sidecar is
    actually written with. The extension, never the name, decides which parser
    runs; a name-token match with an extension outside the two lists is refused
    rather than guessed at, which is what keeps '..._metadata.tif' a raster and
    '..._meta.shp' an index.

    An extension is required on the token path, so a directory called 'meta'
    beside the imagery is not mistaken for a file to parse -- META_DIR_NAMES
    handles those.
    """
    low = name.lower()
    if low.endswith(META_SUFFIX_XML.lower()):
        return "iso-xml"
    if any(low.endswith(suffix.lower()) for suffix in META_SUFFIXES_TEXT):
        return "text"
    if META_NAME_TOKEN not in low:
        return None
    ext = os.path.splitext(low)[1]
    if ext in META_NAME_EXTS_XML:
        return "iso-xml"
    if ext in META_NAME_EXTS_TEXT:
        return "text"
    return None


def quiver_row(index, ix, iy, rx, ry, in_lonlat=None, ref_lonlat=None, err=None):
    """One export record: the pick, its reference, and the error between them.

    dx/dy are Ref - In (the mission team's sign), matching the table's own
    Error columns, the CSV export
    and the dqe_imw convention. quiver.py forms Ref - In, so an arrow drawn from
    these fields points the opposite way to one drawn from its x_err/y_err --
    negate, or read the arrow as the offset of the image from the truth.

    bearing is the compass direction of (dx, dy): 0 north, 90 east, so it can
    drive a rotated marker directly. err, when given, is the (dx, dy) to use --
    ground east/north (see ERROR_FRAME) -- instead of the grid difference.
    """
    dx, dy = err if err is not None else (rx - ix, ry - iy)
    row = {
        "row": int(index),
        "in_x": float(ix), "in_y": float(iy),
        "ref_x": float(rx), "ref_y": float(ry),
        "dx": dx, "dy": dy,
        "mag": math.hypot(dx, dy),
        "bearing": math.degrees(math.atan2(dx, dy)) % 360.0,
    }
    for prefix, lonlat in (("in", in_lonlat), ("ref", ref_lonlat)):
        lon, lat = lonlat if lonlat else (None, None)
        row[f"{prefix}_lon"] = None if lon is None else float(lon)
        row[f"{prefix}_lat"] = None if lat is None else float(lat)
    return row


def ce90_empirical(radial):
    """90th percentile of radial errors, as the mission team computes it."""
    r = sorted(float(v) for v in radial)
    if not r:
        return 0.0
    return r[int(math.floor(0.9 * (len(r) - 1)))]


def accuracy_stats(err_x, err_y):
    """Per-axis RMSE and CE90 for a set of picked errors, in map metres.

    RMSE is taken about zero, not about the mean, so a systematic shift counts
    against the accuracy instead of being quietly subtracted out of it -- an
    absolute location error is the whole point of the measurement.

    'circular' reports whether the two axes are close enough for CE90 to mean
    what it says; see CE90_MIN_AXIS_RATIO. The number is returned either way,
    so the caller can caveat it rather than withhold it. No picks is all zeros,
    not an error: the panel shows this before anything has been marked.
    """
    n = len(err_x)
    if n == 0 or n != len(err_y):
        return {"n": 0, "rmse_x": 0.0, "rmse_y": 0.0, "ce90": 0.0,
                "ce90_empirical": 0.0, "ce90_nssda": 0.0, "circular": True}
    rmse_x = math.sqrt(sum(e * e for e in err_x) / n)
    rmse_y = math.sqrt(sum(e * e for e in err_y) / n)
    sigma = math.sqrt((rmse_x ** 2 + rmse_y ** 2) / 2.0)
    hi = max(rmse_x, rmse_y)
    ratio = min(rmse_x, rmse_y) / hi if hi else 1.0
    nssda = CE90_SIGMA * sigma
    emp = ce90_empirical(math.hypot(a, b) for a, b in zip(err_x, err_y))
    return {"n": n, "rmse_x": rmse_x, "rmse_y": rmse_y,
            "ce90": emp if CE90_METHOD == "empirical" else nssda,
            "ce90_empirical": emp, "ce90_nssda": nssda,
            "circular": ratio >= CE90_MIN_AXIS_RATIO}


def error_summary(errors):
    """Everything worth reporting about a set of (dx, dy) errors, in metres.

    Per axis: mean (the bias), sample standard deviation (the scatter about
    that bias), RMSE about zero (bias included -- the accuracy), min and max.
    Radially: mean, RMSE and max of sqrt(dx^2 + dy^2). Then CE90 and the axis
    ratio it is judged by, from accuracy_stats, so the file and the panel can
    never disagree.
    """
    xs = [float(e[0]) for e in errors]
    ys = [float(e[1]) for e in errors]
    n = len(xs)
    acc = accuracy_stats(xs, ys)
    out = {"n": n, "ce90": acc["ce90"], "circular": acc["circular"],
           "ce90_empirical": acc["ce90_empirical"], "ce90_nssda": acc["ce90_nssda"],
           "rmse_x": acc["rmse_x"], "rmse_y": acc["rmse_y"]}
    if n == 0:
        return out

    def mean(v):
        return sum(v) / len(v)

    def std(v):
        if len(v) < 2:
            return 0.0
        m = mean(v)
        return math.sqrt(sum((a - m) ** 2 for a in v) / (len(v) - 1))

    rad = [math.hypot(a, b) for a, b in zip(xs, ys)]
    hi = max(acc["rmse_x"], acc["rmse_y"])
    out.update({
        "mean_x": mean(xs), "mean_y": mean(ys),
        "std_x": std(xs), "std_y": std(ys),
        "min_x": min(xs), "max_x": max(xs),
        "min_y": min(ys), "max_y": max(ys),
        "mean_r": mean(rad), "rmse_r": math.sqrt(mean([r * r for r in rad])),
        "max_r": max(rad),
        "axis_ratio": (min(acc["rmse_x"], acc["rmse_y"]) / hi) if hi else 1.0,
    })
    return out


def stats_rows(summary):
    """(statistic, value, unit, note) rows for the stats file, in report order."""
    n = summary["n"]
    rows = [("n_points", str(n), "", "fully marked rows only")]
    if n == 0:
        return rows
    f = lambda v: f"{v:.3f}"
    rows += [
        ("mean_dx", f(summary["mean_x"]), "m", "bias, Ref - In"),
        ("mean_dy", f(summary["mean_y"]), "m", "bias, Ref - In"),
        ("std_dx", f(summary["std_x"]), "m", "sample std (n-1)"),
        ("std_dy", f(summary["std_y"]), "m", "sample std (n-1)"),
        ("rmse_dx", f(summary["rmse_x"]), "m", "about zero, bias included"),
        ("rmse_dy", f(summary["rmse_y"]), "m", "about zero, bias included"),
        ("min_dx", f(summary["min_x"]), "m", ""),
        ("max_dx", f(summary["max_x"]), "m", ""),
        ("min_dy", f(summary["min_y"]), "m", ""),
        ("max_dy", f(summary["max_y"]), "m", ""),
        ("mean_radial", f(summary["mean_r"]), "m", "sqrt(dx^2 + dy^2)"),
        ("rmse_radial", f(summary["rmse_r"]), "m", ""),
        ("max_radial", f(summary["max_r"]), "m", ""),
        ("ce90", f(summary["ce90"]), "m",
         "90th percentile of the radial errors (as the mission team)"
         if CE90_METHOD == "empirical" else
         f"{CE90_SIGMA} x sqrt((rmse_dx^2 + rmse_dy^2) / 2)"),
        ("ce90_nssda", f(summary["ce90_nssda"]), "m",
         f"formula: {CE90_SIGMA} x sqrt((rmse_dx^2 + rmse_dy^2) / 2); assumes "
         f"zero-mean circular errors"),
        ("axis_ratio", f(summary["axis_ratio"]), "",
         f"min/max rmse; the CE90 formula needs >= {CE90_MIN_AXIS_RATIO}"
         + ("" if summary["circular"] else " -- NOT met, axes uneven")),
    ]
    return rows


def export_paths(folder, input_path, name_from="folder", band=""):
    """{'csv', 'shp', 'stats'} in folder, named after the input.

    name_from="folder" (Load Input Folder): after the folder the input sits
    in -- /data/NISAR_L2_0042/G1A_ort.tif -> NISAR_L2_0042_rival.csv, since
    the folder carries the product name and the tif inside is often generic.
    Taken whole: a folder has no extension to drop.

    name_from="file" (Load Input TIF): after the file itself --
    /data/scenes/G1A_ort.tif -> G1A_ort_rival.csv. Only the extension goes.

    With no input loaded (or a folder at a filesystem root) the stem is 'rival'.

    band (band_tag) names the band evaluated: NISAR_L2_0042_rival_band6.csv, so
    one run per band lands in its own files rather than replacing the last.
    """
    if not input_path:
        stem = ""
    elif name_from == "file":
        stem = os.path.splitext(os.path.basename(input_path))[0]
    else:
        parent = os.path.dirname(os.path.abspath(input_path))
        stem = os.path.basename(parent.rstrip("/\\"))
    name = (stem + EXPORT_SUFFIX) if stem else "rival"
    if band:
        name = f"{name}_{band}"
    sub = lambda k: os.path.join(folder, EXPORT_SUBDIRS[k], name)
    return {"csv": sub("csv") + ".csv", "shp": sub("shp") + ".shp",
            "stats": sub("stats") + "_stats.csv",
            "plots": sub("plots") + "_vectors.png"}


def pick_scene_tifs(names, pattern=INPUT_SCENE_PATTERN):
    """The scene rasters among a folder's file names, sorted.

    A scene is a .tif whose name without extension matches the pattern, any
    case: X_GTD_Y_1.tif and X_ITD_Y_1.TIF qualify; X_GTD_Y_1_Height.tif,
    X_SatEle.tif and a COG this tool wrote (X_GTD_Y_1_b1-2_cog.tif) do not,
    because their names do not end in _1.
    """
    rx = re.compile(pattern, re.IGNORECASE)
    out = []
    for n in names:
        stem, ext = os.path.splitext(n)
        if ext.lower() in (".tif", ".tiff") and rx.search(stem):
            out.append(n)
    return sorted(out)


def band_choice_key(band_count):
    """Settings key for the remembered display bands of an n-band product."""
    return f"cog_rgb/{int(band_count)}"


def parse_band_choice(text, band_count):
    """'34,22,11' -> [34, 22, 11], or None if empty or out of range."""
    try:
        bands = [int(b) for b in str(text or "").split(",") if b.strip()]
    except ValueError:
        return None
    if not bands or len(bands) > 3 or any(b < 1 or b > band_count for b in bands):
        return None
    return bands


def row_view_width(pixel_m, canvas_px, zoom=None, lo=None, hi=None):
    """Ground width (m) for a row's view: canvas_px screen pixels at `zoom`
    screen pixels per input pixel of pixel_m metres, clamped; None if unknown."""
    zoom = ROW_VIEW_ZOOM if zoom is None else zoom
    lo = ROW_VIEW_MIN_M if lo is None else lo
    hi = ROW_VIEW_MAX_M if hi is None else hi
    try:
        w = float(pixel_m) * float(canvas_px) / float(zoom)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not w > 0 or w != w:
        return None
    return min(max(w, lo), hi)


def default_rgb(band_count):
    """First guess for R, G, B: bands 1, 2, 3, or as many as there are."""
    return list(range(1, min(3, int(band_count)) + 1))


def cog_path_for(src, bands, cache_dir=None):
    """<stem>_b1-2-3_cog.tif for src: one COG per band choice.

    Written locally, in cache_dir (COG_CACHE_DIR by default) under the name of
    the folder the product sits in -- not in the product folder, which is on
    the server. cache_dir '' puts it beside src."""
    cache_dir = COG_CACHE_DIR if cache_dir is None else cache_dir
    name = (os.path.splitext(os.path.basename(src))[0]
            + f"_b{'-'.join(str(int(b)) for b in bands)}{COG_SUFFIX}.tif")
    if not cache_dir:
        return os.path.join(os.path.dirname(src), name)
    cache_dir = os.path.expanduser(cache_dir)
    parent = os.path.basename(os.path.dirname(os.path.abspath(src))) or "scene"
    return os.path.join(cache_dir, parent, name)


def cog_source_bands(path):
    """The scene bands a COG this tool wrote holds, in order, or None.

    X_b6-4-3_cog.tif -> [6, 4, 3]: COG band 1 is scene band 6. Any other file
    holds the scene's bands as they are.
    """
    m = re.search(r"_b(\d+(?:-\d+)*)" + re.escape(COG_SUFFIX) + r"$",
                  os.path.splitext(os.path.basename(path or ""))[0], re.IGNORECASE)
    return [int(b) for b in m.group(1).split("-")] if m else None


def evaluated_bands(path, shown):
    """The scene bands on screen, given the displayed (R, G, B) of path.

    One band in all three channels -- the usual way to mark, one band at a
    time -- gives one band. Displayed bands are mapped through the COG to
    the scene's own numbering, so the COG's band 1 of b6-4-3 is band 6.
    """
    src = cog_source_bands(path)
    out = []
    for b in shown:
        b = int(b)
        b = src[b - 1] if src and 0 < b <= len(src) else b
        if b not in out:
            out.append(b)
    return out


def band_tag(bands):
    """'band6' for one band, 'band6-4-3' for a composite, '' for none."""
    return ("band" + "-".join(str(b) for b in bands)) if bands else ""


def stats_path_for(export_path):
    """Where the stats for an export go.

    An export in an output folder's csv/ or shp/ subfolder puts its stats in
    the sibling stats/ subfolder; anywhere else, beside the export.
    """
    stem = os.path.splitext(os.path.basename(export_path))[0] + "_stats.csv"
    parent = os.path.dirname(export_path)
    if os.path.basename(parent) in (EXPORT_SUBDIRS["csv"], EXPORT_SUBDIRS["shp"]):
        return os.path.join(os.path.dirname(parent), EXPORT_SUBDIRS["stats"], stem)
    return os.path.join(parent, stem)



# ── LOOK-VECTOR PLOT (ported from the matcher's automatch_report) ─────────────
TITLE_KEYS = {          # BAND_META.txt keys, then the special products' XML tags
    "sat":     ("SatID", "SatelliteID", "Satellite", "Mission", "SATID"),
    "sensor":  ("Sensor", "SENSORNAME"),
    "session": ("SessionNumber", "SessionNo", "Session", "SESSION_NUMBER"),
    "strip":   ("StripNumber", "StripNo", "StripId", "STRIPID"),
    "date":    ("DateOfPass", "DateofPass", "DOP", "DATEOFPASS"),
    "direction": ("ImgDirection", "ImagingDirection", "IMAGING_DIRECTION"),
}


def extents_overlap(a, b, frac=0.5):
    """Do two (x0, x1, y0, y1) boxes share at least frac of the smaller one?"""
    ix = min(a[1], b[1]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[2], b[2])
    if ix <= 0 or iy <= 0:
        return False
    small = min((a[1] - a[0]) * (a[3] - a[2]), (b[1] - b[0]) * (b[3] - b[2]))
    return small > 0 and ix * iy >= frac * small


def prod_corners(input_path):
    """[(lon, lat)] x4 of the product's own corners -- Prod{UL,UR,LR,LL}{Lat,Lon}
    of BAND_META.txt beside the input -- or None. The look-vector plot takes its
    extent from them, as the matcher's report does."""
    for meta in input_meta_files(input_path):
        try:
            with open(meta, encoding="utf-8", errors="replace") as f:
                ring = corners_from_meta_text(f.read())
        except OSError:
            continue
        if ring:
            return ring
    return None


def input_meta_files(input_path):
    """Metadata files for an input tif, best first: <stem>_META.xml / .txt,
    BAND_META.txt, then any other *meta*.txt/.xml -- in the tif's folder and
    a meta/ or metadata/ subfolder of it. Works the same whether the scene
    came by Load Input Folder or Load Input TIF."""
    if not input_path:
        return []
    folder = os.path.dirname(os.path.abspath(input_path))
    stem = os.path.splitext(os.path.basename(input_path))[0].lower()
    dirs = [folder]
    try:
        dirs += [os.path.join(folder, d) for d in sorted(os.listdir(folder))
                 if d.lower() in ("meta", "metadata")
                 and os.path.isdir(os.path.join(folder, d))]
    except OSError:
        return []
    # the other scenes in this folder: an ADRIN folder holds several tifs,
    # each with its own <tif>_META.xml -- a tif whose own XML is missing must
    # not borrow a neighbour's (its corners put the plot over another scene,
    # its session / strip into the title)
    try:
        others = [os.path.splitext(n)[0].lower() for n in os.listdir(folder)
                  if n.lower().endswith((".tif", ".tiff"))
                  and os.path.splitext(n)[0].lower() != stem]
    except OSError:
        others = []
    others = [o for o in others if not stem.startswith(o)]
    found = []
    for d in dirs:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for n in names:
            low = n.lower()
            if not low.endswith((".txt", ".xml")):
                continue
            # text or XML: named after the tif (scene.xml, scene_info.txt),
            # or with 'meta' in the name, or anything in a meta/ subfolder
            if not (low.startswith(stem) or "meta" in low or d != folder):
                continue
            if not low.startswith(stem):
                if any(low.startswith(o) for o in others):
                    continue                     # another tif's own meta
                base = re.sub(r"[_.-]?meta(data)?$", "", os.path.splitext(low)[0])
                if base and base != "band" and others:
                    continue                     # some product's meta; not knowably ours
            rank = (0 if low.startswith(stem) else
                    1 if low == "band_meta.txt" else 2)
            found.append((rank, os.path.join(d, n)))
    return [p for _, p in sorted(found)]


PRODUCT_NAME_RE = re.compile(
    r"^([A-Z]\w{2})([A-Z]{2})(\d{9})[A-Z]{2}(\d{6})_S\d+_E\d+_(\d{2})(\d{2})(\d{4})")


def title_from_name(path):
    """{sat, sensor, session, strip, date} read from a product name such as
    G1AHS026111104EX000006_S062321_E063509_11112026DIP_DQ_ort -- for when no
    metadata is found. Empty values when the name does not follow it."""
    name = os.path.basename(path or "")
    m = PRODUCT_NAME_RE.search(name)
    if not m:
        return {"sat": "", "sensor": "", "session": "", "strip": "", "date": "",
                "direction": ""}
    sat, sensor, session, strip, dd, mm, yyyy = m.groups()
    return {"sat": sat, "sensor": sensor, "session": session, "strip": strip,
            "date": f"{dd}-{mm}-{yyyy}"}


def cog_source_of(path):
    """The original scene a COG was built from (recorded beside it as
    <cog>.source.txt by build), or path itself."""
    try:
        with open(path + ".source.txt", encoding="utf-8") as f:
            src = f.read().strip()
        return src or path
    except OSError:
        return path


def scene_title(input_path):
    """'Satellite - Sensor - Session - Strip' from the product metadata beside
    the input: BAND_META.txt (key = value lines) or <tif stem>_META.xml (special
    products, a tag per value). '' when neither gives anything."""
    if not input_path:
        return ""
    vals = {}
    for meta in input_meta_files(input_path):
        try:
            if meta.lower().endswith(".xml"):
                import xml.etree.ElementTree as ET
                for el in ET.parse(meta).getroot().iter():
                    if el.text and el.text.strip() and el.tag not in vals:
                        vals[el.tag] = el.text.strip()
            else:
                with open(meta, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if "=" in line:
                            k, v = line.split("=", 1)
                            vals.setdefault(k.strip(), v.strip())
        except Exception:
            continue
    got = {}
    for field in TITLE_KEYS:
        v = next((vals[k] for k in TITLE_KEYS[field]
                  if vals.get(k) and vals[k] not in ("-9999", "-9999.")), "")
        got[field] = " ".join(str(v).strip().strip('"').split())   # no padding
    if not any(got.values()):
        got.update(title_from_name(input_path))
    dop = got.get("date", "")
    from datetime import datetime as _dt
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            dop = _dt.strptime(dop, fmt).strftime("%d-%b-%Y")     # 17-Nov-2026
            break
        except ValueError:
            pass
    strip = got["strip"]
    if strip.isdigit():
        strip = str(int(strip))                  # 000006 -> 6
    body = " ".join(v for v in (
        got["sensor"],
        f"Direction: {got['direction']}" if got.get("direction") else "",
        f"DOP: {dop}" if dop else "",
        f"Session: {got['session']}" if got["session"] else "",
        f"Strip: {strip}" if strip else "") if v)
    return (f"{got['sat']}: " if got["sat"] else "") + body


def error_unit(max_error_m):
    """('m', 1.0) when every error is under a kilometre, else ('km', 1000.0):
    a plot of 40 m errors reads in metres, one of 2.7 km errors in km."""
    try:
        return ("m", 1.0) if float(max_error_m or 0.0) < 1000.0 else ("km", 1000.0)
    except (TypeError, ValueError):
        return ("km", 1000.0)


def _fmt_err(v_m, unit):
    u, k = unit
    return f"{float(v_m or 0) / k:.{1 if u == 'm' else 3}f} {u}"


def vectors_title(title, st):
    """'<scene>' over 'RMSE n km N / e km E | Mean ... | Std ...'."""
    if not (st and st.get("n")):
        return title
    unit = error_unit(st.get("max_r"))

    def ne(ky, kx):
        return f"{_fmt_err(st.get(ky), unit)} N / {_fmt_err(st.get(kx), unit)} E"
    rm = f"RMSE {ne('rmse_y', 'rmse_x')}"
    return f"{title}\n{rm}" if title else rm      # RMSE on its own line, below


def vectors_footer(st):
    """'Mean n km N / e km E   |   Std ...   |   CE90 c km' for below the plot."""
    if not (st and st.get("n")):
        return ""

    unit = error_unit(st.get("max_r"))

    def ne(ky, kx):
        return f"{_fmt_err(st.get(ky), unit)} N / {_fmt_err(st.get(kx), unit)} E"
    return (f"Mean {ne('mean_y', 'mean_x')}   |   Std {ne('std_y', 'std_x')}"
            f"   |   CE90 {_fmt_err(st.get('ce90'), unit)}"
            + ("" if st.get("circular", True) or CE90_METHOD == "empirical"
               else " (axes unequal)"))


def plot_look_vectors(rows, png, title="", st=None, extent=None, background=None,
                      to_ll=None, to_xy=None):
    """Look vectors: an arrow per point from its input position towards its
    reference position (the error), coloured by length, over the scene.

    rows: export_rows() records (in_x/in_y in the working CRS, m; dx/dy In -
    Ref, m). extent (E0, E1, N0, N1) m: the scene's; background (rgb(a)
    array, extent) laid under it. The figure takes the scene's shape -- a long
    HS strip gives a long figure -- with the colour scale along its longer
    edge and the statistics (st, error_summary) beyond it. Rendered with the
    Agg canvas directly, never pyplot, so QGIS's own GUI backend is untouched.

    to_ll(x, y) -> (lon, lat) and to_xy(lon, lat) -> (x, y), working CRS in m:
    when given, the axes read longitude / latitude (along the scene's middle
    row / column) instead of E / N km. Errors are in km throughout, as in the
    matcher's report.
    """
    import numpy as np
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError:
        # a shared QGIS server without matplotlib: draw it with Qt instead
        return plot_look_vectors_qt(rows, png, title, st, extent, background,
                                    to_ll, to_xy)
    x = np.asarray([r["in_x"] for r in rows], float) / 1000.0
    y = np.asarray([r["in_y"] for r in rows], float) / 1000.0
    dx = np.asarray([r["dx"] for r in rows], float)
    dy = np.asarray([r["dy"] for r in rows], float)
    d = np.hypot(dx, dy)
    if extent:
        e0, e1, n0, n1 = [v / 1000.0 for v in extent]
    elif len(x):
        pad = max(np.ptp(x), np.ptp(y), 1.0) * 0.05
        e0, e1, n0, n1 = x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad
    else:
        e0, e1, n0, n1 = 0.0, 1.0, 0.0, 1.0
    W, H = max(e1 - e0, 1e-3), max(n1 - n0, 1e-3)
    wide = W >= H
    L = 15.0                     # the map, inches along its long side
    if wide:
        mw, mh = L, max(2.0, L * H / W)
        # page room beyond the map (not map margin) for an edge arrow: the
        # longest is 6 % of the long side, 0.9 in
        left, right, top, bottom = 1.2, 1.2, 0.75, 1.45
        fw, fh = left + mw + right, top + mh + bottom
        ax_r = (left / fw, bottom / fh, mw / fw, mh / fh)
        cax_r = ((left + 0.35 * mw) / fw, 0.55 / fh, 0.3 * mw / fw, 0.12 / fh)
        key_xy = ((left + 0.72 * mw) / fw, 0.6 / fh)
        stat_xy, stat_ha, stat_va = (0.5, 0.15 / fh), "center", "bottom"
    else:
        mh, mw = L, max(2.0, L * W / H)
        left, top, bottom = 0.9, 1.1, 0.8
        fw, fh = left + mw + 0.3 + 0.15 + 1.1, top + mh + bottom
        ax_r = (left / fw, bottom / fh, mw / fw, mh / fh)
        cax_r = ((left + mw + 0.3) / fw, (bottom + 0.35 * mh) / fh, 0.15 / fw, 0.3 * mh / fh)
        key_xy = ((left + mw + 0.3) / fw, (bottom + 0.08 * mh) / fh)
        stat_xy, stat_ha, stat_va = ((left + mw + 1.7) / fw, 0.5), "left", "center"
    fig = Figure(figsize=(fw, fh))
    FigureCanvasAgg(fig)
    ax = fig.add_axes(ax_r)
    cax = fig.add_axes(cax_r)
    if background is not None:
        img, ext = background
        ax.imshow(img, extent=[v / 1000.0 for v in ext], origin="upper", zorder=0,
                  interpolation="bilinear")
    dmax = max(float(d.max()) if len(d) else 0.0, 1.0)
    scale = (dmax / 1000.0) / (0.06 * max(W, H))   # longest arrow: 6% of the long side
    if len(x):
        from matplotlib.colors import LinearSegmentedColormap
        bright = LinearSegmentedColormap.from_list(
            "rival_bright", [tuple(c / 255.0 for c in v) for v in VIRIDIS])
        un, uk = error_unit(float(d.max()) if len(d) else 0.0)
        # dx, dy are Ref - In: the arrow runs from the input to the reference
        if TRUTH_COLOUR:
            tc = tuple(c / 255.0 for c in TRUTH_COLOUR)
            q = ax.quiver(x, y, dx / 1000.0, dy / 1000.0, angles="xy",
                          scale_units="xy", scale=scale, units="inches", width=0.035,
                          color=tc, zorder=3)
        else:
            q = ax.quiver(x, y, dx / 1000.0, dy / 1000.0, d / uk, angles="xy",
                          scale_units="xy", scale=scale, units="inches", width=0.035,
                          cmap=bright, zorder=3)
        q.set_clip_on(False)        # an arrow at the scene's edge may run past the frame
        ax.scatter(x, y, s=14, c="white", edgecolors="0.35", linewidths=0.6, zorder=4)
        if TRUTH_COLOUR:
            cax.set_visible(False)
            fig.text(cax_r[0] + cax_r[2] * (0.5 if wide else 0.0), cax_r[1] + cax_r[3] / 2,
                     f"\u2192  Truth points ({len(x)})", color=tc, fontsize=11,
                     fontweight="bold", ha="center" if wide else "left", va="center")
        else:
            cb = fig.colorbar(q, cax=cax, orientation="horizontal" if wide else "vertical")
            cb.ax.tick_params(labelsize=8)
            cb.ax.set_title(f"Error ({un})", fontsize=9, loc="left" if wide else "center")
        ref = float(10 ** np.floor(np.log10(dmax)))
        ax.quiverkey(q, key_xy[0], key_xy[1], ref / 1000.0, f"Arrow: {ref / uk:g} {un}",
                     labelpos="E", coordinates="figure", color="k")
    else:
        cax.set_visible(False)
    ax.set_xlim(e0, e1)
    ax.set_ylim(n0, n1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("E (km)", fontweight="bold", fontsize=16)
    ax.set_ylabel("N (km)", fontweight="bold", fontsize=16)
    ax.grid(True, alpha=0.25)
    if to_ll and to_xy:
        try:
            from matplotlib.ticker import FixedLocator, FuncFormatter
            xc, yc = (e0 + e1) / 2.0 * 1000.0, (n0 + n1) / 2.0 * 1000.0
            lonc, latc = to_ll(xc, yc)
            lon0, lon1 = sorted([to_ll(e0 * 1000.0, yc)[0], to_ll(e1 * 1000.0, yc)[0]])
            lat0, lat1 = sorted([to_ll(xc, n0 * 1000.0)[1], to_ll(xc, n1 * 1000.0)[1]])

            def nice(lo, hi, want):
                for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
                    if (hi - lo) / step <= want:
                        return [round(v, 6) for v in
                                np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)]
                return [lo, hi]
            ax.xaxis.set_major_locator(FixedLocator(
                [to_xy(v, latc)[0] / 1000.0 for v in nice(lon0, lon1, 10 if wide else 4)]))
            ax.yaxis.set_major_locator(FixedLocator(
                [to_xy(lonc, v)[1] / 1000.0 for v in degree_ticks(lat0, lat1)]))

            def lon_of(v, _pos=None):
                lo = to_ll(v * 1000.0, yc)[0]
                return f"{abs(lo):.2f}°{'E' if lo >= 0 else 'W'}"

            def lat_of(v, _pos=None):
                la = to_ll(xc, v * 1000.0)[1]
                return f"{abs(la):.2f}°{'N' if la >= 0 else 'S'}"
            ax.xaxis.set_major_formatter(FuncFormatter(lon_of))
            ax.yaxis.set_major_formatter(FuncFormatter(lat_of))
            ax.set_xlabel("Longitude", fontweight="bold", fontsize=16)
            ax.set_ylabel("Latitude", fontweight="bold", fontsize=16)
        except Exception:
            pass
    name = os.path.splitext(os.path.basename(png))[0].replace("_vectors", "")
    ax.set_title(vectors_title(title or name, st), fontsize=14, fontweight="bold", pad=4)
    foot = vectors_footer(st)
    if foot:
        fig.text(0.5, 0.06 / fh, foot, ha="center", va="bottom", fontsize=11)
    # tick labels exist once the figure is drawn: draw, bold them, save
    fig.canvas.draw()
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")
    fig.savefig(png, dpi=150)
    return png


# Bright only -- no dark end -- so every arrow stands out on the scene:
# cyan (smallest error) -> green -> yellow -> orange -> red (largest).
# The plotted points are the truth picks: drawn in magenta, one colour (the
# arrow key gives the length scale). TRUTH_COLOUR = None colours them by error
# size instead (cyan .. red, with a colour scale).
TRUTH_COLOUR = (255, 0, 255)

VIRIDIS = ((0, 200, 255), (0, 220, 120), (255, 230, 0), (255, 140, 0), (255, 40, 40))


def _viridis(t):
    """(r, g, b) of viridis at t in 0..1 (five stops, linear between)."""
    t = min(max(float(t), 0.0), 1.0) * (len(VIRIDIS) - 1)
    i = min(int(t), len(VIRIDIS) - 2)
    f = t - i
    a, b = VIRIDIS[i], VIRIDIS[i + 1]
    return tuple(int(round(a[k] + (b[k] - a[k]) * f)) for k in range(3))


def degree_ticks(lo, hi):
    """Latitude ticks every whole degree; finer (nice steps) only when the
    scene spans less than two degrees, so there are always some."""
    if hi - lo >= 2.0:
        return [float(v) for v in range(int(math.ceil(lo)), int(math.floor(hi)) + 1)]
    return _nice_ticks(lo, hi, 4)


def _nice_ticks(lo, hi, want):
    for step in (0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 20, 25, 50,
                 100, 200, 250, 500, 1000):
        if (hi - lo) / step <= want:
            k0 = math.ceil(lo / step)
            return [round((k0 + i) * step, 6)
                    for i in range(int(math.floor(hi / step)) - k0 + 1)]
    return [lo, hi]


def plot_look_vectors_qt(rows, png, title="", st=None, extent=None, background=None,
                         to_ll=None, to_xy=None):
    """plot_look_vectors drawn with Qt (QPainter on a QImage) -- the same plot
    for a QGIS without matplotlib: arrows from input towards reference coloured
    by length (viridis), the scene's shape, lat/lon (or E/N km) axes, a colour
    scale and arrow key, the statistics, the title. Errors in km."""
    import numpy as np
    from PyQt5.QtCore import Qt, QPointF, QRectF
    from PyQt5.QtGui import QImage, QPainter, QColor, QPen, QFont, QPolygonF, QBrush
    xs = [r["in_x"] for r in rows]
    ys = [r["in_y"] for r in rows]
    d = [math.hypot(r["dx"], r["dy"]) for r in rows]
    if extent:
        e0, e1, n0, n1 = extent
    elif xs:
        pad = max(max(xs) - min(xs), max(ys) - min(ys), 1000.0) * 0.05
        e0, e1, n0, n1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    else:
        e0, e1, n0, n1 = 0.0, 1000.0, 0.0, 1000.0
    W, H = max(e1 - e0, 1.0), max(n1 - n0, 1.0)
    L = 1800.0
    mw, mh = (L, max(300.0, L * H / W)) if W >= H else (max(300.0, L * W / H), L)
    left, right, top, bottom = 150, 150, 90, 140    # page room for edge arrows
    img = QImage(int(left + mw + right), int(top + mh + bottom), QImage.Format_ARGB32)
    img.fill(QColor(255, 255, 255))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)

    def px(x, y):
        return QPointF(left + (x - e0) / W * mw, top + (n1 - y) / H * mh)
    frame = QRectF(left, top, mw, mh)
    if background is not None:
        try:
            arr, ext = background
            a = np.asarray(arr)
            if a.dtype != np.uint8:
                a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
            if a.ndim == 2:
                a = np.dstack([a, a, a, np.full_like(a, 255)])
            if a.shape[2] == 3:
                a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
            a = np.ascontiguousarray(a)
            qi = QImage(a.data, a.shape[1], a.shape[0], 4 * a.shape[1],
                        QImage.Format_RGBA8888).copy()
            tl, br = px(ext[0], ext[3]), px(ext[1], ext[2])
            p.save()
            p.setClipRect(frame)
            p.drawImage(QRectF(tl, br), qi)
            p.restore()
        except Exception:
            pass
    # grid and ticks: lon / lat along the scene's middle, else E / N km
    font = QFont("Sans", 13)
    font.setBold(True)                 # axis titles and ticks in bold
    p.setFont(font)
    grid = QPen(QColor(0, 0, 0, 40), 1)
    xticks, yticks = [], []
    if to_ll and to_xy:
        try:
            xc, yc = (e0 + e1) / 2.0, (n0 + n1) / 2.0
            lonc, latc = to_ll(xc, yc)
            lon0, lon1 = sorted([to_ll(e0, yc)[0], to_ll(e1, yc)[0]])
            lat0, lat1 = sorted([to_ll(xc, n0)[1], to_ll(xc, n1)[1]])
            for v in _nice_ticks(lon0, lon1, 10 if W >= H else 4):
                xticks.append((to_xy(v, latc)[0], f"{abs(v):.2f}°{'E' if v >= 0 else 'W'}"))
            for v in degree_ticks(lat0, lat1):
                yticks.append((to_xy(lonc, v)[1], f"{abs(v):.2f}°{'N' if v >= 0 else 'S'}"))
            xlabel, ylabel = "Longitude", "Latitude"
        except Exception:
            xticks, yticks = [], []
    if not xticks:
        xticks = [(v * 1000, f"{v:g}") for v in _nice_ticks(e0 / 1000, e1 / 1000, 10)]
        yticks = [(v * 1000, f"{v:g}") for v in _nice_ticks(n0 / 1000, n1 / 1000, 6)]
        xlabel, ylabel = "E (km)", "N (km)"
    for x, lab in xticks:
        q = px(x, n0)
        if left <= q.x() <= left + mw:
            p.setPen(grid)
            p.drawLine(QPointF(q.x(), top), QPointF(q.x(), top + mh))
            p.setPen(QColor(0, 0, 0))
            p.drawText(QRectF(q.x() - 70, top + mh + 6, 140, 22), Qt.AlignHCenter, lab)
    for y, lab in yticks:
        q = px(e0, y)
        if top <= q.y() <= top + mh:
            p.setPen(grid)
            p.drawLine(QPointF(left, q.y()), QPointF(left + mw, q.y()))
            p.setPen(QColor(0, 0, 0))
            p.drawText(QRectF(0, q.y() - 11, left - 8, 22), Qt.AlignRight | Qt.AlignVCenter, lab)
    p.setPen(QPen(QColor(0, 0, 0), 1.5))
    p.drawRect(frame)
    big = QFont("Sans", 17)
    big.setBold(True)
    p.setFont(big)
    p.drawText(QRectF(left, top + mh + 30, mw, 30), Qt.AlignHCenter, xlabel)
    p.save()
    p.translate(22, top + mh / 2)
    p.rotate(-90)
    p.drawText(QRectF(-mh / 2, -15, mh, 30), Qt.AlignHCenter, ylabel)
    p.restore()
    p.setFont(font)
    # arrows: longest 6 % of the long side
    dmax = max(max(d) if d else 0.0, 1.0)
    dmin = min(d) if d else 0.0
    k = 0.06 * max(mw, mh) / dmax                # px per metre of error

    def arrow(a, dxm, dym, col, width=4.0):
        b = QPointF(a.x() + dxm * k, a.y() - dym * k)    # Ref - In: towards the reference
        p.setPen(QPen(col, width, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(a, b)
        ang = math.atan2(b.y() - a.y(), b.x() - a.x())
        hl = 14.0
        head = QPolygonF([b, QPointF(b.x() - hl * math.cos(ang - 0.4), b.y() - hl * math.sin(ang - 0.4)),
                          QPointF(b.x() - hl * math.cos(ang + 0.4), b.y() - hl * math.sin(ang + 0.4))])
        p.setBrush(QBrush(col))
        p.setPen(Qt.NoPen)
        p.drawPolygon(head)
    p.save()                    # no clip: an edge arrow may run past the frame
    for r, dd in zip(rows, d):
        a = px(r["in_x"], r["in_y"])
        t = (dd - dmin) / (dmax - dmin) if dmax > dmin else 1.0
        arrow(a, r["dx"], r["dy"],
              QColor(*TRUTH_COLOUR) if TRUTH_COLOUR else QColor(*_viridis(t)))
        p.setBrush(QBrush(QColor(255, 255, 255)))
        p.setPen(QPen(QColor(90, 90, 90), 1))
        p.drawEllipse(a, 4.0, 4.0)
    p.restore()
    # colour scale and arrow key
    cy = top + mh + 68
    cx0, cw = left + 0.35 * mw, 0.3 * mw          # a small scale
    un, uk = error_unit(max(d) if d else 0.0)
    if TRUTH_COLOUR:                              # one colour: a legend, no scale
        lf = QFont("Sans", 14)
        lf.setBold(True)
        p.setFont(lf)
        arrow(QPointF(cx0 + cw / 2 - 120, cy + 6), 1.0 / k * 40, 0.0,
              QColor(*TRUTH_COLOUR), 4.0)
        p.setPen(QColor(*TRUTH_COLOUR))
        p.drawText(QRectF(cx0 + cw / 2 - 70, cy - 8, 400, 28),
                   Qt.AlignLeft | Qt.AlignVCenter, f"Truth points ({len(rows)})")
        p.setFont(font)
    p.setRenderHint(QPainter.Antialiasing, False)
    for i in (range(int(cw)) if not TRUTH_COLOUR else ()):
        p.setPen(QPen(QColor(*_viridis(i / max(cw - 1, 1))), 1))
        p.drawLine(QPointF(cx0 + i, cy), QPointF(cx0 + i, cy + 12))
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setPen(QPen(QColor(0, 0, 0), 1))
    p.setBrush(Qt.NoBrush)
    if not TRUTH_COLOUR:
        p.drawRect(QRectF(cx0, cy, cw, 12))
        if dmax - dmin < 1e-6:
            dmin = max(dmax - 1.0, 0.0)
        for v in _nice_ticks(dmin / uk, dmax / uk, 6):
            xx = cx0 + (v * uk - dmin) / max(dmax - dmin, 1e-9) * cw
            p.drawLine(QPointF(xx, cy + 12), QPointF(xx, cy + 17))
            p.drawText(QRectF(xx - 50, cy + 17, 100, 22), Qt.AlignHCenter, f"{v:g}")
        p.drawText(QRectF(cx0 - 260, cy - 5, 250, 22), Qt.AlignRight | Qt.AlignVCenter,
                   f"Error ({un})")
    ref = float(10 ** math.floor(math.log10(dmax)))
    ka = QPointF(left + 0.72 * mw, cy + 6)
    arrow(ka, ref, 0.0, QColor(0, 0, 0), 3.0)       # points right, ref m long
    p.setPen(QColor(0, 0, 0))
    p.drawText(QRectF(ka.x() + ref * k + 10, cy - 5, 260, 22), Qt.AlignLeft | Qt.AlignVCenter,
               f"Arrow: {ref / uk:g} {un}")
    # title and statistics
    name = os.path.splitext(os.path.basename(png))[0].replace("_vectors", "")
    tf = QFont("Sans", 20)
    tf.setBold(True)
    p.setFont(tf)
    p.drawText(QRectF(0, 4, img.width(), top - 8), Qt.AlignHCenter | Qt.AlignBottom,
               vectors_title(title or name, st))
    foot = vectors_footer(st)
    if foot:
        p.setFont(QFont("Sans", 13))           # not bold
        p.drawText(QRectF(0, img.height() - 34, img.width(), 30),
                   Qt.AlignHCenter | Qt.AlignVCenter, foot)
    p.end()
    if not img.save(png):
        raise IOError(f"could not write {png}")
    return png


LOG_DIR = "~/RIVAL_logs"     # per user; the Log Folder button overrides it
LOG_FOLDER_KEY = "log_folder"


def session_identity(env=None):
    """(user, workstation, host) for this session.

    On a shared QGIS server reached by Remote Desktop from several
    workstations at once, the host is the same for everyone; CLIENTNAME is the
    workstation the session comes from. Run locally it is just the machine."""
    import getpass
    import socket
    env = os.environ if env is None else env
    try:
        user = env.get("USERNAME") or env.get("USER") or getpass.getuser()
    except Exception:
        user = "user"
    host = env.get("COMPUTERNAME") or socket.gethostname() or "host"
    client = env.get("CLIENTNAME") or ""
    if not client or client.lower() == "console":
        client = host
    return user, client, host


def log_file_name(user, client, host, when, pid):
    """RIVAL_<yyyymmdd_hhmmss>_<user>_<workstation>[@<host>]_<pid>.log --
    unique per session even with many users on one server at once."""
    def safe(v):
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(v)).strip("-") or "x"
    who = safe(client) if client == host else f"{safe(client)}@{safe(host)}"
    return f"RIVAL_{when:%Y%m%d_%H%M%S}_{safe(user)}_{who}_{int(pid)}.log"


class TeeLog:
    """A stream that writes to the original (the QGIS console) and to a log
    file, each new line stamped with the time. Line-buffered and flushed, so
    the file is complete up to a crash."""

    def __init__(self, stream, fh):
        self.stream, self.fh, self._bol = stream, fh, True

    def write(self, text):
        try:
            if self.stream is not None:
                self.stream.write(text)
        except Exception:
            pass
        try:
            from datetime import datetime as _dt
            out = []
            for part in str(text).splitlines(True):
                if self._bol and part.strip():
                    out.append(f"{_dt.now():%H:%M:%S} ")
                out.append(part)
                self._bol = part.endswith("\n")
            self.fh.write("".join(out))
            self.fh.flush()
        except Exception:
            pass
        return len(text)

    def flush(self):
        for f in (self.stream, self.fh):
            try:
                f.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


# GISAT-1 sensors by band count: (name, first nm, last nm, resolution m).
# HS and HV are evenly spaced; MV and ML have few bands, all usable.
SENSOR_BANDS = {256: ("HS", 900.0, 2500.0, 191.0),
                158: ("HV", 375.0, 1000.0, 320.0)}
# Atmospheric absorption and detector-edge windows: bands here look like
# noise or haze and are never picked automatically.
BAD_WINDOWS_NM = ((0.0, 420.0),       # HV blue edge: little signal, much haze
                  (750.0, 770.0),     # O2-A
                  (925.0, 980.0),     # water vapour 940
                  (1110.0, 1160.0),   # water vapour 1130
                  (1330.0, 1490.0),   # water vapour 1400 -- opaque
                  (1780.0, 1990.0),   # water vapour 1900 -- opaque
                  (2400.0, 99999.0))  # SWIR edge: detector noise


def band_wavelengths(n):
    """Centre wavelength (nm) of each band of an n-band GISAT-1 cube, or None."""
    spec = SENSOR_BANDS.get(int(n))
    if not spec:
        return None
    _name, lo, hi, _res = spec
    step = (hi - lo) / max(n - 1, 1)
    return [lo + i * step for i in range(n)]


def usable_bands(n):
    """(usable 1-based bands, sensor name) for an n-band cube: the absorption
    and edge windows (BAD_WINDOWS_NM) left out of the automatic pick. All
    bands for a sensor not in SENSOR_BANDS."""
    wl = band_wavelengths(n)
    if wl is None:
        return list(range(1, int(n) + 1)), None
    keep = [i + 1 for i, w in enumerate(wl)
            if not any(a <= w <= b for a, b in BAD_WINDOWS_NM)]
    return keep, SENSOR_BANDS[int(n)][0]

# ── END PURE HELPERS ──────────────────────────────────────────────────────────


# ── COG BUILDER ───────────────────────────────────────────────────────────────
def build_cog(src, dst, bands, progress=None):
    """Write the chosen 1-based bands of src to a COG at dst. True on success.

    GDAL first, because QGIS ships it; rasterio when there is no osgeo.
    progress(fraction) is called as the copy runs and may return False to
    cancel. Written to a temporary name and renamed into place, so a cancelled
    or failed build never leaves a half-written file that would later be
    reused as though it were complete.
    """
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".part"
    try:
        from osgeo import gdal
        gdal.UseExceptions()

        def cb(frac, _msg, _data):
            return 1 if progress is None or progress(frac) is not False else 0

        opts = gdal.TranslateOptions(format="COG", bandList=list(bands),
                                     creationOptions=COG_CREATION_OPTIONS,
                                     callback=cb)
        ds = gdal.Translate(tmp, src, options=opts)
        if ds is None:
            raise RuntimeError("gdal.Translate returned nothing")
        ds = None
    except ImportError:
        import rasterio
        from rasterio.shutil import copy as rio_copy
        mem = tmp + ".src.tif"
        with rasterio.open(src) as s_ds:
            prof = s_ds.profile.copy()
            prof.update(count=len(bands), driver="GTiff", tiled=True,
                        blockxsize=512, blockysize=512, compress="deflate")
            with rasterio.open(mem, "w", **prof) as d:
                for i, b in enumerate(bands, start=1):
                    d.write(s_ds.read(int(b)), i)
                    desc = s_ds.descriptions[int(b) - 1]
                    if desc:
                        d.set_band_description(i, desc)
                    if progress is not None and progress(i / len(bands) * 0.9) is False:
                        raise RuntimeError("cancelled")
        rio_copy(mem, tmp, driver="COG", compress="DEFLATE")
        os.remove(mem)
        if progress is not None:
            progress(1.0)
    except Exception as e:
        for f in (tmp, tmp + ".src.tif"):
            try:
                os.remove(f)
            except OSError:
                pass
        print(f"[COG] {os.path.basename(src)}: {e}")
        return False
    os.replace(tmp, dst)
    return True


# ── BAND QUALITY (ported from the G1A automatch engine) ───────────────────────
# A faithful port of band_quality / pick_bands from
# g1a_automatch/automatch_engine.py (branch claude/fervent-goldberg-asdn6s),
# so RIVAL displays the bands the matcher matches on. QGIS ships neither
# OpenCV nor rasterio, so cv2.GaussianBlur and cv2.erode are replaced by numpy
# equivalents with the same kernel size and border rules, and the raster is
# read through GDAL (rasterio when there is no osgeo). tests_rival_gui_stub
# checks the port against the original on the same rasters.
UNUSABLE_DB = -99.0
_NOISE_KERNEL = None
_DOG_SIGMAS = (1.0, 2.0)
_DOG_GAIN = None


def _gauss_blur(a, sigma):
    """cv2.GaussianBlur(a, (0, 0), sigma) for float32: kernel size
    round(8 sigma + 1) | 1, border BORDER_REFLECT_101 (numpy 'reflect')."""
    import numpy as np
    k = int(round(sigma * 8 + 1)) | 1
    r = k // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-(x ** 2) / (2 * sigma * sigma))
    w /= w.sum()
    a = a.astype(np.float64)
    p = np.pad(a, ((r, r), (0, 0)), mode="reflect")
    a = sum(w[i] * p[i:i + a.shape[0]] for i in range(k))
    p = np.pad(a, ((0, 0), (r, r)), mode="reflect")
    return sum(w[i] * p[:, i:i + a.shape[1]] for i in range(k))


def _erode_box(valid, size):
    """cv2.erode(valid, ones((size, size))): a pixel stays only if its whole
    window is valid; outside the image counts as valid, as in OpenCV."""
    import numpy as np
    r = size // 2
    bad = np.pad(~valid, r, mode="constant", constant_values=False).astype(np.int64)
    c = np.pad(bad.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    h, w = valid.shape
    tot = (c[size:size + h, size:size + w] - c[:h, size:size + w]
           - c[size:size + h, :w] + c[:h, :w])
    return tot == 0


def _noise_sigma(block, valid):
    import numpy as np
    global _NOISE_KERNEL
    if _NOISE_KERNEL is None:
        _NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    if block.shape[0] < 3 or block.shape[1] < 3:
        return float("nan")
    b = block.astype(np.float64)
    r = sum(_NOISE_KERNEL[i, j] * b[i:i + b.shape[0] - 2, j:j + b.shape[1] - 2]
            for i in range(3) for j in range(3))
    ok = np.ones_like(r, bool)
    for i in range(3):
        for j in range(3):
            ok &= valid[i:i + valid.shape[0] - 2, j:j + valid.shape[1] - 2]
    if ok.sum() < 100:
        return float("nan")
    return float(1.4826 * np.median(np.abs(r[ok])) / 6.0)


def _dog(a):
    import numpy as np
    a = a.astype(np.float32)
    return (_gauss_blur(a, _DOG_SIGMAS[0]) - _gauss_blur(a, _DOG_SIGMAS[1])).astype(np.float64)


def _dog_noise_gain():
    import numpy as np
    rng = np.random.default_rng(1)
    r = _dog(rng.normal(size=(256, 256)))
    c = _dog(np.repeat(rng.normal(size=(1, 256)), 256, axis=0))
    return float(r[16:-16, 16:-16].std()), float(c[16:-16, 16:-16].std())


def _detail_rms(block, valid):
    import numpy as np
    if min(block.shape) < 32:
        return float("nan")
    fill = np.where(valid, block, np.median(block[valid]) if valid.any() else 0.0)
    r = _dog(fill)
    ok = _erode_box(valid, 15)
    if ok.sum() < 500:
        return float("nan")
    return float(np.sqrt(np.mean(r[ok] ** 2)))


def _quant_step(block, valid):
    import numpy as np
    u = np.unique(block[valid])
    if u.size < 2:
        return 0.0
    return float(np.min(np.diff(u)))


def _stripe_sigma(block, valid):
    import numpy as np
    out = 0.0
    b = np.where(valid, block.astype(np.float64), np.nan)
    for axis in (0, 1):
        with np.errstate(all="ignore"):
            m = np.nanmean(b, axis=axis)
        m = m[np.isfinite(m)]
        if m.size < 20:
            continue
        pad = np.pad(m, 4, mode="edge")
        run = np.array([np.median(pad[i:i + 9]) for i in range(m.size)])
        out = max(out, float(1.4826 * np.median(np.abs(m - run))))
    return out


class _BandReader:
    """The few reads band_quality needs, through GDAL or rasterio."""

    def __init__(self, path):
        import numpy as np
        try:
            from osgeo import gdal
            self.ds, self.gdal = gdal.Open(path), True
            self.count, self.height, self.width = (self.ds.RasterCount,
                                                   self.ds.RasterYSize, self.ds.RasterXSize)
            b1 = self.ds.GetRasterBand(1)
            self.nodata = b1.GetNoDataValue()
            dt = gdal.GetDataTypeName(b1.DataType).lower()
            self.is_int = ("int" in dt) or dt == "byte"
        except ImportError:
            import rasterio
            self.ds, self.gdal = rasterio.open(path), False
            self.count, self.height, self.width = self.ds.count, self.ds.height, self.ds.width
            self.nodata = self.ds.nodata
            self.is_int = np.issubdtype(np.dtype(self.ds.dtypes[0]), np.integer)

    def overview(self, bands, oh, ow):
        import numpy as np
        if self.gdal:
            from osgeo import gdal
            return np.stack([self.ds.GetRasterBand(b).ReadAsArray(
                buf_xsize=ow, buf_ysize=oh, resample_alg=gdal.GRIORA_NearestNeighbour)
                for b in bands]).astype(np.float64)
        return self.ds.read(bands, out_shape=(len(bands), oh, ow)).astype(np.float64)

    def window(self, bands, x, y, w, h):
        import numpy as np
        if self.gdal:
            return np.stack([self.ds.GetRasterBand(b).ReadAsArray(x, y, w, h)
                             for b in bands]).astype(np.float64)
        import rasterio.windows
        return self.ds.read(bands, window=rasterio.windows.Window(x, y, w, h)
                            ).astype(np.float64)

    def close(self):
        if not self.gdal:
            self.ds.close()
        self.ds = None


BANDING_HALF_PCT = 2.0     # a band whose own banding is 2 % of its level scores half


def _band_banding(rowp, colp):
    """Each band's own banding (%), as the matcher's engine measures it: its
    row (and column) mean profile fitted as the terrain's shape -- the pattern
    all bands share most, their first principal component -- plus a smooth
    trend; the p95 - p5 spread of what is left. Strips across the swath that
    only some bands carry (HS / HV detector banding) stand out; terrain does
    not. Fitted twice, the second time without the banded bands, so their
    strips do not leak into the terrain's shape."""
    import numpy as np
    out = {}
    if len(rowp) < 3:
        return {b: 0.0 for b in rowp}
    for profs in (rowp, colp):
        names = list(profs)
        stack = np.vstack([profs[b] for b in names])
        good = np.all(np.isfinite(stack), axis=0)
        use = [i for i in range(len(stack)) if np.nanstd(stack[i]) > 0]
        if good.sum() < 20 or len(use) < 3:
            continue
        x = np.linspace(-1.0, 1.0, int(good.sum()))

        def amps(rows):
            M = stack[rows][:, good]
            M = M - M.mean(axis=1, keepdims=True)
            M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
            common = np.linalg.svd(M, full_matrices=False)[2][0]
            A = np.column_stack([np.ones(len(x)), common, x, x * x])
            res = {}
            for i in use:
                p = stack[i][good]
                coef, *_ = np.linalg.lstsq(A, p, rcond=None)
                r = p - A @ coef
                res[i] = float(np.subtract(*np.percentile(r, [95, 5]))) * 100.0
            return res
        a1 = amps(use)
        med = float(np.median(list(a1.values())))
        clean = [i for i in use if a1[i] <= max(3.0 * med, 1.0)]
        a2 = amps(clean) if 3 <= len(clean) < len(use) else a1
        for i, v in a2.items():
            out[names[i]] = max(out.get(names[i], 0.0), v)
    return out


def band_quality(path, bands=None, max_side=1024, block=256, n_blocks=6, nodata=None):
    """Score every band for crisp detail above its noise (see the engine's
    docstring); returns one dict per band with 'band', 'score', 'detail_db',
    'banding_pct'. A band carrying its own strips across the swath (HS / HV
    detector banding) is scored down, as the matcher now does."""
    import warnings
    import numpy as np
    global _DOG_GAIN
    if _DOG_GAIN is None:
        _DOG_GAIN = _dog_noise_gain()
    rows = []
    src = _BandReader(path)
    try:
        idx = list(bands or range(1, src.count + 1))
        nd = src.nodata if nodata is None else nodata
        scale = max(1.0, max(src.height, src.width) / float(max_side))
        oh, ow = max(8, int(round(src.height / scale))), max(8, int(round(src.width / scale)))

        def valid_of(a):
            v = np.isfinite(a)
            if nd is not None and not (isinstance(nd, float) and np.isnan(nd)):
                v &= a != nd
            else:
                v &= a != 0
            return v

        spread, cover, ovalid = {}, {}, np.zeros((oh, ow), np.float32)
        rowp, colp = {}, {}              # each band's row / column mean profile (banding)
        for k in range(0, len(idx), 16):
            chunk = idx[k:k + 16]
            arr = src.overview(chunk, oh, ow)
            for b, a in zip(chunk, arr):
                v = valid_of(a)
                cover[b] = float(v.mean())
                ovalid += v
                spread[b] = (float(np.subtract(*np.percentile(a[v], [98, 2])))
                             if v.sum() > 50 else 0.0)
                xb = np.where(v, a.astype(np.float64), np.nan)
                med = float(np.nanmedian(xb)) if v.any() else 0.0
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    # means, not medians: a mean scales with the band's
                    # contrast, so the terrain fits out
                    rowp[b] = np.nanmean(xb, axis=1) / med if med else np.full(oh, np.nan)
                    colp[b] = np.nanmean(xb, axis=0) / med if med else np.full(ow, np.nan)
        ovalid /= max(1, len(idx))

        bs = int(min(block, src.height, src.width))
        cells = []
        step = max(1, int(bs / scale))
        for r in range(0, oh - step + 1, step):
            for c in range(0, ow - step + 1, step):
                if ovalid[r:r + step, c:c + step].mean() >= 0.9:
                    cells.append((r, c))
        if not cells:
            cells = [(max(0, (oh - step) // 2), max(0, (ow - step) // 2))]
        pick = [cells[int(i)] for i in np.linspace(0, len(cells) - 1,
                                                   min(n_blocks, len(cells)))]
        wins = [(min(int(c * scale), src.width - bs), min(int(r * scale), src.height - bs))
                for r, c in pick]
        noise = {b: [] for b in idx}
        stripe = {b: [] for b in idx}
        detail = {b: [] for b in idx}
        qstep = {b: [] for b in idx}
        for x0, y0 in wins:
            for k in range(0, len(idx), 16):
                chunk = idx[k:k + 16]
                arr = src.window(chunk, x0, y0, bs, bs)
                for b, a in zip(chunk, arr):
                    v = valid_of(a)
                    noise[b].append(_noise_sigma(a, v))
                    stripe[b].append(_stripe_sigma(a, v))
                    detail[b].append(_detail_rms(a, v))
                    qstep[b].append(_quant_step(a, v))
        best_cover = max(cover.values()) if cover else 0.0
        banding = _band_banding(rowp, colp)
        for b in idx:
            n = [x for x in noise[b] if np.isfinite(x)]
            sn = float(np.median(n)) if n else float("nan")
            st = float(np.median(stripe[b])) if stripe[b] else 0.0
            eff = float(np.hypot(sn, st)) if np.isfinite(sn) else float("nan")
            q = [x for x in qstep[b] if x > 0]
            floor = (float(np.median(q)) if q else (1.0 if src.is_int else 0.0)) / np.sqrt(12.0)
            if np.isfinite(eff):
                eff = max(eff, floor)
            ok = (spread[b] > 0 and np.isfinite(eff) and eff > 0
                  and cover[b] >= 0.5 * best_cover > 0)
            sig = float(np.sqrt(max((spread[b] / 4.11) ** 2 - eff ** 2, 0.0))) if ok else 0.0
            snr = sig / eff if ok else 0.0
            d = [x for x in detail[b] if np.isfinite(x)]
            nd_ = (float(np.hypot(_DOG_GAIN[0] * max(sn, floor), _DOG_GAIN[1] * st))
                   if ok else float("nan"))
            det = (float(np.sqrt(max(float(np.median(d)) ** 2 - nd_ ** 2, 0.0)))
                   if (ok and d) else 0.0)
            sharp = det / sig if sig > 0 else 0.0
            dsnr = det / nd_ if (ok and nd_ > 0) else 0.0
            score = 100.0 * sharp * dsnr ** 2 / (dsnr ** 2 + 4.0) if snr > 0 else 0.0
            # banding: strips across the swath this band has and the others
            # do not -- half weight at BANDING_HALF_PCT
            bnd = banding.get(b, 0.0)
            score *= 1.0 / (1.0 + (bnd / BANDING_HALF_PCT) ** 2)
            rows.append({"band": b, "score": float(round(score, 3)),
                         "detail_db": (float(round(20 * np.log10(dsnr), 2))
                                       if dsnr > 0 else UNUSABLE_DB),
                         "banding_pct": float(round(bnd, 2))})
    finally:
        src.close()
    return rows


def pick_bands(rows, n, spacing=None):
    """The n best band numbers by score, at least `spacing` apart (default a
    30th of the bands); bands without detail above their noise never."""
    if n <= 0 or not rows:
        return []
    if spacing is None:
        spacing = max(1, int(round(len(rows) / 30.0)))
    chosen = []
    for r in sorted(rows, key=lambda r: -r["score"]):
        if r["score"] <= 0:
            break
        if r["detail_db"] <= 0:
            continue
        if all(abs(r["band"] - c["band"]) >= spacing for c in chosen):
            chosen.append(r)
        if len(chosen) == n:
            break
    return [c["band"] for c in chosen]


def auto_rgb(path):
    """The three best bands for display, highest band number first (red), or None."""
    picked = pick_bands(band_quality(path), 3)
    return sorted(picked, reverse=True) if len(picked) == 3 else None


def quality_pick(rows, k):
    """The best k bands by quality: [b] for one, highest band first for three."""
    if not rows:
        return []
    if k == 1:
        usable = [r for r in rows if r.get("detail_db", 0) > 0] or rows
        return [max(usable, key=lambda r: r["score"])["band"]]
    picked = pick_bands(rows, k)
    return sorted(picked, reverse=True) if len(picked) == k else []


def quality_labels(names, rows):
    """Band names with their quality appended, for the manual drop-downs."""
    by = {r["band"]: r for r in rows or []}
    out = []
    for i, name in enumerate(names, start=1):
        r = by.get(i)
        out.append(f"{name}   [{r['score']:.1f}, {r['detail_db']:+.1f} dB]"
                   if r else name)
    return out


def raster_band_names(path):
    """['1: HH', '2: HV', ...] -- band numbers with whatever description exists."""
    try:
        from osgeo import gdal
        ds = gdal.Open(path)
        names = [ds.GetRasterBand(i).GetDescription() for i in range(1, ds.RasterCount + 1)]
        ds = None
    except ImportError:
        import rasterio
        with rasterio.open(path) as ds:
            names = list(ds.descriptions)
    return [f"{i}: {d}" if d else f"{i}" for i, d in enumerate(names, start=1)]


# ── MAP TOOL ──────────────────────────────────────────────────────────────────
class DragMapTool(QgsMapTool):
    def __init__(self, canvas, parent, is_left_map):
        super().__init__(canvas)
        self.canvas      = canvas
        self.parent      = parent
        self.is_left_map = is_left_map
        self.dragging    = False
        self.setCursor(Qt.CrossCursor)

    def canvasPressEvent(self, e):
        # A click on a GCP already recorded selects its row instead of writing
        # over it. Decided on the press: update_data runs on press, move AND
        # release, so anything later would already have overwritten the row.
        point = self.toMapCoordinates(e.pos())
        if self.parent.select_gcp_at(point, on_input=self.is_left_map):
            self.dragging = False
            return
        # Which row this pick belongs to -- starting one if it is a new point --
        # is settled here too, once, so a drag keeps writing to the same row.
        try:
            keep = bool(e.modifiers() & Qt.ShiftModifier)
        except Exception:
            keep = False
        if self.parent.row_for_pick(self.is_left_map, point, keep) < 0:
            self.dragging = False
            return
        self.dragging = True
        self.update_data(e.pos())

    def canvasMoveEvent(self, e):
        if self.dragging:
            self.update_data(e.pos())

    def canvasReleaseEvent(self, e):
        was_marking, self.dragging = self.dragging, False
        if was_marking:
            self.update_data(e.pos())

    def update_data(self, pos):
        row = self.parent.table.currentRow()
        if row < 0:
            return
        point = self.toMapCoordinates(pos)
        col = 0 if self.is_left_map else 2
        # Both canvases render in the working CRS -- QGIS reprojects the WGS84
        # reference on the fly -- so a pick is already in the units the table
        # and the error columns use. No transform, and none to get wrong.
        if self.is_left_map:
            sx, sy = point.x(), point.y()
        else:
            p = self.parent._from_ref_canvas(point)
            sx, sy = p.x(), p.y()
        try:
            self.parent.table.blockSignals(True)
            self.parent.table.setItem(row, col,     QTableWidgetItem(f"{sx:.3f}"))
            self.parent.table.setItem(row, col + 1, QTableWidgetItem(f"{sy:.3f}"))
        finally:
            self.parent.table.blockSignals(False)
        self.parent.draw_marker(
            point, self.canvas,
            MARKER_COLOR_INPUT if self.is_left_map else MARKER_COLOR_REF)
        self.parent.calculate_error(row)
        if self.is_left_map:
            self.parent.follow_input_point(QgsPointXY(sx, sy))
        else:
            self.parent.follow_reference_point(QgsPointXY(sx, sy))


# ── GCP NUMBER LABEL ──────────────────────────────────────────────────────────
class GcpLabel(QgsMapCanvasItem):
    """A GCP's row number, drawn beside its cross and pinned to the ground.

    A QgsMapCanvasItem rather than a plain graphics item because the number has
    to stay on its point through every pan and zoom: QGIS calls updatePosition()
    on each extent change, and toCanvasCoordinates does the map-to-screen step.
    Painting a plain item at screen coordinates would leave the numbers behind
    the moment the view moved.
    """

    def __init__(self, canvas, point, text, colour):
        super().__init__(canvas)
        self.map_point = point
        self.text      = str(text)
        self.colour    = QColor(*colour) if isinstance(colour, tuple) else colour
        self.font      = QFont()
        self.font.setPointSize(GCP_LABEL_FONT_PT)
        self.font.setBold(True)
        self.updatePosition()

    def updatePosition(self):
        try:
            self.setPos(self.toCanvasCoordinates(self.map_point))
        except Exception:
            pass
        self.update()

    def boundingRect(self):
        w = GCP_LABEL_FONT_PT * (1.4 * len(self.text) + 2.0)
        h = GCP_LABEL_FONT_PT * 2.6
        return QRectF(GCP_LABEL_OFFSET_PX - 2, -h, w, h)

    def paint(self, painter, option=None, widget=None):
        """The number, haloed, so it reads over both bright and dark imagery.

        The halo is the same text drawn in black one pixel out in each
        direction. A QPainterPath stroke would be neater, but this needs no
        extra class and cannot fail differently across QGIS builds.
        """
        try:
            painter.setFont(self.font)
            x, y = GCP_LABEL_OFFSET_PX, -GCP_LABEL_OFFSET_PX
            painter.setPen(QPen(QColor(0, 0, 0)))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                painter.drawText(x + dx, y + dy, self.text)
            painter.setPen(QPen(self.colour))
            painter.drawText(x, y, self.text)
        except Exception as e:
            print(f"[GCP] label paint: {e}")


# ── ARROW-KEY NUDGE ───────────────────────────────────────────────────────────
class ArrowNudgeFilter(QObject):
    """Turn the arrow keys over a canvas into a one-pixel move of the mark.

    QgsMapCanvas takes the arrow keys to pan, which is the wrong thing while
    measuring: the position being refined is the point, not the view. The event
    is swallowed only when a nudge actually happened, so panning still works
    when there is no point to move -- and the table keeps its own arrow-key cell
    navigation, since this filter only sees keys while a canvas has focus.
    """

    _DELTAS = None      # built lazily; Qt.Key_* are not available at import in
                        # a stubbed environment

    def __init__(self, parent, is_left_map):
        super().__init__(parent)
        self.dashboard   = parent
        self.is_left_map = is_left_map

    def _deltas(self):
        if ArrowNudgeFilter._DELTAS is None:
            ArrowNudgeFilter._DELTAS = {
                Qt.Key_Left:  (-1, 0),
                Qt.Key_Right: (1, 0),
                Qt.Key_Up:    (0, 1),      # north is +Y in a projected CRS
                Qt.Key_Down:  (0, -1),
            }
        return ArrowNudgeFilter._DELTAS

    def eventFilter(self, obj, event):
        try:
            if event.type() == QEvent.Enter:
                self.dashboard.focus_canvas(self.is_left_map)
            elif event.type() == QEvent.KeyPress:
                delta = self._deltas().get(event.key())
                if delta is not None:
                    step = NUDGE_PIXELS
                    if event.modifiers() & Qt.ShiftModifier:
                        step *= NUDGE_SHIFT_FACTOR
                    if self.dashboard.nudge_point(
                            self.is_left_map, delta[0] * step, delta[1] * step):
                        return True         # handled: do not let the canvas pan
        except Exception as e:
            print(f"[NUDGE] {e}")
        return super().eventFilter(obj, event)


# ── DROPDOWN RESIZE FILTER ────────────────────────────────────────────────────
class DropdownResizeFilter(QObject):
    def __init__(self, parent, container):
        super().__init__(parent)
        self.container     = container
        self.parent_widget = parent

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize:
            self.container.setGeometry(
                10, 10, self.parent_widget.width() - 20, 35
            )
        return super().eventFilter(obj, event)


# ── MAIN DASHBOARD ────────────────────────────────────────────────────────────
class QCDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self._log_fh = None
        self.start_log()
        self.setWindowTitle("RIVAL - Reference Image Validation and Accuracy Logger")
        self.resize(1500, 900)

        self.markers           = {"left": [], "right": []}
        # Every recorded GCP, redrawn on the input canvas from the table.
        self.gcp_items         = []
        self._bulk_table_edit  = False
        self.ref_folder_path   = None
        self.ref_footprints    = {}
        self.ref_mode          = None
        self.input_ring        = None
        self._stretch_cache    = {}
        # Stretch bounds pinned by the Normalize buttons: {"input": {band: (lo,hi)},
        # "ref": {1: (lo, hi)}}. Set only when the button is pressed, and kept
        # until it is pressed again or the raster changes -- panning must not
        # silently re-stretch under a measurement.
        self.norm_bounds       = {"input": {}, "ref": {}}
        self.ref_tif_list      = []
        self.input_tif_layer   = None
        self.current_ref_layer = None
        self._syncing          = False
        self._last_sync_offset = None
        self.lbl_input_path    = None
        self.input_path        = None
        self.input_naming      = "folder"   # "file" when loaded by Load Input TIF
        self.input_projected   = False      # input has its own map grid (ERROR_FRAME auto)
        self.input_source      = None
        # Panning moves the reference centre at once and swaps the tile under it
        # once the view settles; see _sync_reference_tile.
        self._sync_tile_timer = QTimer(self)
        self._sync_tile_timer.setSingleShot(True)
        self._sync_tile_timer.timeout.connect(self._sync_reference_tile)
        # panning the REFERENCE itself: bring up the neighbouring tile once
        # the view settles past the edge of the one showing
        self._ref_pan_timer = QTimer(self)
        self._ref_pan_timer.setSingleShot(True)
        self._ref_pan_timer.timeout.connect(self._ref_pan_tile)

        self.wgs84_crs = QgsCoordinateReferenceSystem("EPSG:4326")
        self.proj_crs  = QgsCoordinateReferenceSystem(WORKING_CRS_DEFAULT)
        self._rebuild_transforms()

        self._configure_gdal_cache()

        self.canvas_left  = QgsMapCanvas()
        self.canvas_right = QgsMapCanvas()
        self.canvas_left.enableAntiAliasing(False)
        self.canvas_right.enableAntiAliasing(False)
        self.canvas_left.setCachingEnabled(True)
        self.canvas_right.setCachingEnabled(True)
        self.canvas_left.setParallelRenderingEnabled(True)
        self.canvas_right.setParallelRenderingEnabled(True)

        # The band picker overlay also has to exist before the band combos are
        # built, so the Normalize tool is created here and parented into it.
        self.band_container = QWidget(self.canvas_left)
        self.band_container.setGeometry(10, 10, 420, 35)
        self.band_container.setStyleSheet("background-color: rgba(255,255,255,153);")
        _bl = QHBoxLayout(self.band_container)
        _bl.setContentsMargins(5, 5, 5, 5)
        self.btn_norm_input = self._normalize_button(
            "Stretch the input to what is currently in view.\n"
            "The result is kept until you press it again -- panning and\n"
            "zooming do not re-stretch, so a scene stays comparable while\n"
            "you measure across it.")
        self.clip_combos = {}
        self.clip_combos["input"] = self._clip_combo()
        _bl.addWidget(self.btn_norm_input)
        _bl.addWidget(self.clip_combos["input"])
        _bl.addWidget(QLabel("R G B"))
        self.band_combos = []
        for channel in ("red", "green", "blue"):
            combo = QComboBox()
            combo.setToolTip(
                f"Band shown as {channel} on the input canvas.\n"
                f"Set all three for a composite; set red alone for greyscale.")
            _bl.addWidget(combo, 1)
            self.band_combos.append(combo)
        self.band_container.hide()
        self.band_resize_filter = DropdownResizeFilter(self.canvas_left,
                                                       self.band_container)
        self.canvas_left.installEventFilter(self.band_resize_filter)

        self.dropdown_container = QWidget(self.canvas_right)
        self.dropdown_container.setGeometry(10, 10, 600, 35)
        self.dropdown_container.setStyleSheet("background-color: rgba(255,255,255,153);")
        _dl = QHBoxLayout(self.dropdown_container)
        _dl.setContentsMargins(5, 5, 5, 5)
        self.dropdown_band = QComboBox()
        self.dropdown_band.addItem("All bands")
        self.dropdown_band.setToolTip(
            "Restrict the reference list to one NISAR band.\n"
            "The tag comes from the sidecar metadata: LSAR/SSAR in the granule\n"
            "name, else the centre frequency (L ~1.24 GHz, S ~3.2 GHz)."
        )
        self.dropdown_ref = QComboBox()
        self.btn_norm_ref = self._normalize_button(
            "Stretch the reference tile to what is currently in view.\n"
            "Kept until pressed again, or until another tile loads.")
        self.clip_combos["ref"] = self._clip_combo()
        _dl.addWidget(self.btn_norm_ref)
        _dl.addWidget(self.clip_combos["ref"])
        _dl.addWidget(self.dropdown_band)
        _dl.addWidget(self.dropdown_ref, 1)
        self.dropdown_container.hide()
        self.resize_filter = DropdownResizeFilter(self.canvas_right, self.dropdown_container)
        self.canvas_right.installEventFilter(self.resize_filter)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["In X", "In Y", "Ref X", "Ref Y", "Error in X", "Error in Y"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)

        self.btn_input_tif        = QPushButton("Load Input Folder")
        self.btn_input_tif.setToolTip(
            "Choose a scene folder: its *GTD_*_1.tif or *ITD_*_1.tif is picked, you\n"
            "choose the bands, and a COG of them is built beside it and loaded.\n"
            "Exports are named after the folder.\n"
            "Bands are remembered per product type; Shift+click to choose again.")
        self.btn_input_file       = QPushButton("Load Input TIF")
        self.btn_input_file.setToolTip(
            "Choose one raster: its bands are picked, a COG of them is built\n"
            "beside it and loaded, as with a folder. Exports are named after\n"
            "this file.")
        self.btn_clear_input      = QPushButton("Clear Input")
        self.btn_clear_input.setToolTip(
            "Unload the input raster so a new one can be given.\n"
            "The table is kept: export or Clear Rows separately.")
        self.btn_reference_folder = QPushButton("Select Reference Folder")
        self.btn_load  = QPushButton("Load CSV")
        self.btn_load.setToolTip("Load CSV  (Ctrl+O)")
        self.btn_add   = QPushButton("Add Row")
        self.btn_add.setToolTip(
            "Add Row  (Ctrl+N)\nNot needed to measure: marking on the input "
            "starts a new row\nonce the selected one has both picks.")
        self.btn_export = QPushButton("Export")
        self.btn_export.setToolTip(
            "Export everything to the output folder  (Ctrl+S):\n"
            "csv/  the table, both ends also in lon/lat\n"
            "shp/  the picks as points, dx/dy/mag/bearing (quiver-ready)\n"
            "stats/  mean, std, RMSE, CE90")
        self.btn_save  = QPushButton("Export CSV")
        self.btn_save.setToolTip("Export CSV  (Ctrl+S)")
        self.btn_shp   = QPushButton("Export SHP")
        self.btn_shp.setToolTip(
            "Export the marked rows as a point shapefile  (Ctrl+Shift+S).\n"
            "Points sit at the input pick, carrying dx/dy, magnitude and\n"
            "bearing, so two scenes over one area overlay as quiver plots.")
        self.btn_out_folder = QPushButton("Output Folder")
        self.btn_out_folder.setToolTip("Where Export CSV / SHP write -- kept until changed")
        self.btn_log_folder = QPushButton("Log Folder")
        self.btn_log_folder.setToolTip(
            "Folder the session log files go to -- one file per session, named\n"
            "time_user_workstation@server_pid, so parallel sessions never clash")
        self.btn_cog_folder = QPushButton("COG Folder")
        self.btn_cog_folder.setToolTip(
            "Local folder the COGs are built in (not the server's product folder)\n"
            "-- kept until changed")
        self.btn_del   = QPushButton("Delete Row")
        self.btn_del.setToolTip("Delete Row  (Ctrl+Delete)")
        self.btn_clear = QPushButton("Clear Rows")
        self.btn_clear.setToolTip(
            "Remove every row from the table  (Ctrl+Shift+Delete).\n"
            "Asks first: it cannot be undone, so export before if needed.")
        self.cb_sync      = QCheckBox("Sync Maps")
        self.cb_sync.setChecked(True)
        # Marking on one canvas jumps the other to the predicted spot and puts
        # a provisional cross there. Good for a well-behaved scene; under heavy
        # distortion the prediction misleads, so it can be switched off.
        self.cb_ref_res = QCheckBox("Ref at input res")
        self.cb_ref_res.setToolTip(
            "Draw the reference averaged to the input's pixel size (e.g. L8 15 m\n"
            "-> 191 m for HS), so both show the same detail. Applies to the next\n"
            "tile loaded.")
        try:
            self.cb_ref_res.setChecked(str(self._settings().value(
                "ref_input_res", "true" if REF_MATCH_INPUT_RES else "false")).lower() != "false")
        except Exception:
            self.cb_ref_res.setChecked(REF_MATCH_INPUT_RES)
        self.cb_ref_res.toggled.connect(lambda on: self._settings().setValue(
            "ref_input_res", "true" if on else "false"))
        self.cb_auto_mark = QCheckBox("Auto-mark")
        self.cb_auto_mark.setToolTip(
            "On: marking a point on one canvas moves the other to where the\n"
            "errors so far predict it, with a provisional cross.\n"
            "Off: the other canvas stays put -- find and mark it yourself\n"
            "(for highly distorted scenes). Remembered between sessions.")
        try:
            on = str(self._settings().value(AUTO_MARK_KEY, "true")).lower() != "false"
        except Exception:
            on = True
        self.cb_auto_mark.setChecked(on)
        self.cb_auto_mark.toggled.connect(self._save_auto_mark)
        # One exclusive row of map tools, applied to both canvases at once.
        self.tool_buttons = {}
        self.tool_group   = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        tips = {
            TOOL_MARK: "Click or drag to mark the point being measured (Ctrl+1)",
            TOOL_PAN: "Drag to move the view (Ctrl+2)",
            TOOL_ZOOM_IN: "Drag a box, or click, to zoom in (Ctrl+3)",
            TOOL_ZOOM_OUT: "Drag a box, or click, to zoom out (Ctrl+4)",
        }
        for i, mode in enumerate(MAP_TOOLS):
            button = QPushButton(mode.title())
            button.setCheckable(True)
            button.setToolTip(tips[mode] + "\n\nApplies to both canvases; the "
                              "mouse wheel zooms whichever tool is active.")
            self.tool_group.addButton(button, i)
            self.tool_buttons[mode] = button
        self.tool_buttons[TOOL_MARK].setChecked(True)


        _stat_font = QFont()
        _stat_font.setBold(True)
        _stat_font.setPointSize(10)
        self.lbl_rmse_x = QLabel("RMSE X:  0.000 m")
        self.lbl_rmse_y = QLabel("RMSE Y:  0.000 m")
        self.lbl_ce90   = QLabel("CE90:    0.000 m")
        for lbl in [self.lbl_rmse_x, self.lbl_rmse_y, self.lbl_ce90]:
            lbl.setFont(_stat_font)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFrameShape(QFrame.StyledPanel)
            lbl.setStyleSheet(
                "QLabel {"
                "  background-color: #1e1e2e;"
                "  color: #cdd6f4;"
                "  border: 1px solid #45475a;"
                "  border-radius: 4px;"
                "  padding: 4px 10px;"
                "}"
            )

        stats_layout = QHBoxLayout()
        stats_layout.addStretch()
        stats_layout.addWidget(self.lbl_rmse_x)
        stats_layout.addWidget(self.lbl_rmse_y)
        stats_layout.addWidget(self.lbl_ce90)

        map_layout = QHBoxLayout()
        map_layout.addWidget(self.canvas_left)
        map_layout.addWidget(self.canvas_right)

        btn_layout = QHBoxLayout()
        for w in ([self.btn_input_tif, self.btn_input_file, self.btn_clear_input,
                   self.btn_reference_folder,
                   self.btn_load, self.btn_add, self.btn_export,
                   self.btn_del, self.btn_clear, self.btn_out_folder,
                   self.btn_cog_folder, self.btn_log_folder]
                  + [self.tool_buttons[m] for m in MAP_TOOLS]
                  + [self.cb_sync, self.cb_auto_mark, self.cb_ref_res]):
            btn_layout.addWidget(w)

        main_layout = QVBoxLayout()
        main_layout.addLayout(map_layout, 4)
        main_layout.addLayout(btn_layout)
        main_layout.addWidget(self.table, 2)
        main_layout.addLayout(stats_layout)

        central = QWidget()
        central.setLayout(main_layout)
        self.setCentralWidget(central)

        self.btn_input_tif.clicked.connect(self.load_input_folder)
        self.btn_input_file.clicked.connect(self.load_input_tif)
        self.btn_clear_input.clicked.connect(self.clear_input)
        self.btn_out_folder.clicked.connect(self.choose_output_folder)
        self.btn_cog_folder.clicked.connect(self.choose_cog_folder)
        self.btn_log_folder.clicked.connect(self.choose_log_folder)
        self.btn_reference_folder.clicked.connect(self.select_reference_folder)
        self.btn_load.clicked.connect(self.load_csv_smart)
        self.btn_add.clicked.connect(self.add_manual_row)
        self.btn_export.clicked.connect(self.export_all)
        self.btn_save.clicked.connect(self.save_csv)
        self.btn_shp.clicked.connect(self.save_shapefile)
        self.btn_del.clicked.connect(self.delete_row)
        self.btn_clear.clicked.connect(self.clear_rows)
        self.table.itemChanged.connect(self.handle_manual_typing)
        self.table.itemSelectionChanged.connect(self.sync_view_to_row)
        self.canvas_left.extentsChanged.connect(self.sync_canvas_extents)
        self.canvas_right.extentsChanged.connect(self.on_ref_extents_changed)
        self.dropdown_ref.currentIndexChanged.connect(self.load_reference_tif_from_dropdown)
        self.dropdown_band.currentIndexChanged.connect(lambda _: self.filter_reference_tifs())
        self.btn_norm_ref.clicked.connect(lambda: self.normalize_to_view("ref"))
        self.tool_group.buttonClicked.connect(lambda _: self.apply_map_tool())
        self.btn_norm_input.clicked.connect(
            lambda: self.normalize_to_view("input"))
        for combo in self.band_combos:
            combo.currentIndexChanged.connect(lambda _: self.apply_input_bands())

        QShortcut(QKeySequence("Ctrl+N"),      self).activated.connect(self.add_manual_row)
        QShortcut(QKeySequence("Ctrl+S"),      self).activated.connect(self.export_all)
        QShortcut(QKeySequence("Ctrl+O"),      self).activated.connect(self.load_csv_smart)
        QShortcut(QKeySequence("Ctrl+Delete"), self).activated.connect(self.delete_row)
        QShortcut(QKeySequence("Ctrl+Shift+Delete"), self).activated.connect(
            self.clear_rows)
        QShortcut(QKeySequence("F5"),          self).activated.connect(self.sync_view_to_row)
        QShortcut(QKeySequence("Escape"),      self).activated.connect(self.clear_markers)
        for i, mode in enumerate(MAP_TOOLS, start=1):
            QShortcut(QKeySequence(f"Ctrl+{i}"), self).activated.connect(
                lambda m=mode: self.set_map_tool(m))

        self.auto_connect_layers()
        self.init_map_tools()
        # after the window is up, so a large folder scan does not hold it back
        QTimer.singleShot(0, self.restore_reference_folder)

    # ── GDAL CACHE ────────────────────────────────────────────────────────────
    def _configure_gdal_cache(self):
        try:
            from osgeo import gdal
            gdal.SetCacheMax(512 * 1024 * 1024)
            gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
            gdal.SetConfigOption("VSI_CACHE",        "TRUE")
            gdal.SetConfigOption("VSI_CACHE_SIZE",   "20000000")
            gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
        except Exception as e:
            print(f"GDAL cache config skipped: {e}")

    # ── OVERVIEW PYRAMIDS ─────────────────────────────────────────────────────
    def ensure_overviews(self, tif_path):
        def _build():
            ds = None
            try:
                from osgeo import gdal
                ds = gdal.Open(tif_path, gdal.GA_ReadOnly)
                if (ds and ds.GetRasterBand(1) and
                        ds.GetRasterBand(1).GetOverviewCount() == 0):
                    print(f"[OVR] Building: {os.path.basename(tif_path)} ...")
                    ds.BuildOverviews("AVERAGE", [2, 4, 8, 16, 32])
                    print("[OVR] Done.")
            except Exception as e:
                print(f"[OVR] Skipped for {os.path.basename(tif_path)}: {e}")
            finally:
                ds = None
        threading.Thread(target=_build, daemon=True).start()

    # ── NORMALIZATION: SAR SQRT-GAMMA STRETCH ─────────────────────────────────
    def view_extent_for(self, layer, canvas):
        """The canvas's current view as a rectangle in the layer's own CRS.

        Statistics are asked for over this, so a stretch describes the ground
        being looked at rather than the whole scene -- a 20 km frame averaged
        whole is set by terrain nowhere near the feature being measured.
        """
        try:
            extent = canvas.extent()
        except Exception:
            return None
        try:
            src, dst = self.proj_crs, layer.crs()
            if src.authid() and dst.authid() and src.authid() == dst.authid():
                return extent
            return QgsCoordinateTransform(
                src, dst, QgsProject.instance()).transformBoundingBox(extent)
        except Exception as e:
            print(f"[NORM] view extent: {e}")
            return None

    def normalize_range(self, provider, band, extent=None):
        """The range to apply the gamma over, read from the raster itself.

        Full min/max of a bounded sample rather than a percentile clip: the
        percentiles are taken later, on the stretched values, and clipping twice
        would compound. Restricted to `extent` when one is given. Falls back to
        NORM_MIN..NORM_MAX only when the raster cannot be measured at all.
        """
        if NORM_USE_DATA_RANGE:
            lo, hi = self.sampled_cut(provider, band, 0.0, 1.0, extent)
            if lo is None or hi is None or hi <= lo:
                stats = self.sampled_stats(provider, band, extent)
                if stats is not None:
                    lo, hi = stats.minimumValue, stats.maximumValue
            if lo is not None and hi is not None and hi > lo:
                return (float(lo), float(hi))
            print(f"[NORM] band {band}: could not measure a range, "
                  f"falling back to {NORM_MIN}..{NORM_MAX}")
        return (float(NORM_MIN), float(NORM_MAX))

    def pixel_window(self, layer, extent):
        """`extent` (in the layer's CRS) as a raster pixel window, or None."""
        if extent is None or layer is None:
            return None
        try:
            full = layer.extent()
            px = abs(float(layer.rasterUnitsPerPixelX()))
            py = abs(float(layer.rasterUnitsPerPixelY()))
            if px <= 0 or py <= 0:
                return None
            x0 = int((extent.xMinimum() - full.xMinimum()) / px)
            y0 = int((full.yMaximum() - extent.yMaximum()) / py)
            w  = int(max(extent.xMaximum() - extent.xMinimum(), px) / px)
            h  = int(max(extent.yMaximum() - extent.yMinimum(), py) / py)
            return (x0, y0, max(w, 1), max(h, 1))
        except Exception as e:
            print(f"[NORM] pixel window: {e}")
            return None

    def _gamma_bounds(self, source, band_no=1, dn_min=None, dn_max=None,
                      window=None, clip_pct=NORM_CLIP_DEFAULT):
        """(min_dn, max_dn) for the SAR sqrt-gamma stretch, or (None, None).

        Reads a downsampled tile, applies the power stretch, and inverse-maps
        the 2%-98% output percentiles back to input values so the result can
        drive a plain QgsContrastEnhancement.

        The range the gamma is applied over defaults to NORM_MIN..NORM_MAX,
        which is tuned for the S-band reference's DN. That range is meaningless
        for a NISAR chip in float32 dB (roughly -30..+5): clipping to 0..1500
        puts every pixel at the very bottom of the curve and the scene renders
        black. Callers with data on another scale pass their own range, and the
        input canvas passes the band's own sampled percentiles.
        """
        if dn_min is None:
            dn_min = NORM_MIN
        if dn_max is None:
            dn_max = NORM_MAX
        try:
            from osgeo import gdal
            ds = gdal.Open(source, gdal.GA_ReadOnly)
            if not ds:
                return (None, None)
            band   = ds.GetRasterBand(band_no)
            if band is None:
                return (None, None)
            x0, y0, w, h = window or (0, 0, band.XSize, band.YSize)
            x0 = max(0, min(int(x0), band.XSize - 1))
            y0 = max(0, min(int(y0), band.YSize - 1))
            w  = max(1, min(int(w), band.XSize - x0))
            h  = max(1, min(int(h), band.YSize - y0))
            xsize  = min(w, 1000)
            ysize  = min(h, 1000)
            data   = band.ReadAsArray(x0, y0, w, h,
                                      xsize, ysize).astype(float)
            nodata = band.GetNoDataValue()
            ds     = None

            # Valid-pixel mask. NaN must be excluded explicitly: cog_locate's
            # --gtiff writes NaN as the nodata value, and NaN != NaN is True, so
            # a nodata test alone lets every NaN through -- one NaN then makes
            # every percentile NaN and the whole scene renders black.
            mask = np.isfinite(data)
            if nodata is not None and np.isfinite(nodata):
                mask &= (data != nodata)

            # Gamma stretch: clip to the range, normalise, apply the power
            dn_range     = float(dn_max - dn_min)
            if not np.isfinite(dn_range) or dn_range <= 0:
                return (None, None)
            data_clipped = np.clip(data, dn_min, dn_max)
            norm         = (data_clipped - dn_min) / dn_range
            stretched    = np.power(norm, NORM_GAMMA) * 255.0

            valid = stretched[mask]
            if valid.size == 0:
                return (None, None)

            clip    = min(max(float(clip_pct), 0.0), 49.0)
            p2_out  = float(np.percentile(valid, clip))
            p98_out = float(np.percentile(valid, 100.0 - clip))
            if not (np.isfinite(p2_out) and np.isfinite(p98_out)):
                return (None, None)

            # Inverse-map stretched percentiles back to input values
            inv_gamma = 1.0 / NORM_GAMMA
            min_dn = dn_min + dn_range * ((p2_out  / 255.0) ** inv_gamma)
            max_dn = dn_min + dn_range * ((p98_out / 255.0) ** inv_gamma)

            if not (np.isfinite(min_dn) and np.isfinite(max_dn)) or max_dn <= min_dn:
                return (None, None)
            return (min_dn, max_dn)
        except Exception as e:
            print(f"[NORM] Error: {e}")
            return (None, None)

    def normalize_to_view(self, side):
        """Stretch one canvas to what is currently in view, and keep it.

        This is an action, not a mode. Re-measuring on every pan would change
        the picture under a measurement in progress and make two views of the
        same scene incomparable, so the bounds are pinned until the button is
        pressed again or the raster changes.
        """
        if side == "input":
            layer, canvas = self.input_tif_layer, self.canvas_left
            bands = sorted(set(self._selected_bands())) or [1]
        else:
            layer, canvas = self.current_ref_layer, self.canvas_right
            bands = [1]
        if layer is None or not layer.isValid():
            QMessageBox.warning(self, "Normalize",
                                f"No {side} raster loaded.")
            return

        provider = layer.dataProvider()
        extent   = self.view_extent_for(layer, canvas)
        window   = self.pixel_window(layer, extent)
        clip     = self.clip_percent(side)
        pinned   = {}
        for band in bands:
            base_lo, base_hi = self.normalize_range(provider, band, extent)
            lo, hi = self._gamma_bounds(layer.source(), band,
                                        base_lo, base_hi, window, clip)
            if lo is None or hi is None or hi <= lo:
                print(f"[NORM] {side} band {band}: view has no usable range, "
                      f"leaving it as it was")
                continue
            pinned[band] = (lo, hi)
            print(f"[NORM] {side} band {band}: view {base_lo:.6g}..{base_hi:.6g}"
                  f" clip {clip:g}% -> stretch {lo:.6g}..{hi:.6g}")
        if not pinned:
            QMessageBox.warning(
                self, "Normalize",
                "Nothing measurable in the current view -- it may be all "
                "nodata. Move to where there is data and press again.")
            return

        self.norm_bounds[side].update(pinned)
        if side == "input":
            self.apply_input_bands()
        else:
            self._apply_ref_stretch(layer)
            self.canvas_right.refresh()

    def _apply_ref_stretch(self, layer):
        """Render the reference with its pinned bounds, or QGIS's own stretch."""
        bounds = self.norm_bounds["ref"].get(1)
        if bounds is None:
            self.reset_normalization(layer)
            return
        try:
            provider = layer.dataProvider()
            ce = QgsContrastEnhancement(provider.dataType(1))
            ce.setContrastEnhancementAlgorithm(
                QgsContrastEnhancement.StretchToMinimumMaximum)
            ce.setMinimumValue(bounds[0])
            ce.setMaximumValue(bounds[1])
            renderer = QgsSingleBandGrayRenderer(provider, 1)
            renderer.setContrastEnhancement(ce)
            layer.setRenderer(renderer)
            layer.triggerRepaint()
        except Exception as e:
            print(f"[NORM] reference: {e}")

    def normalize_layer(self, layer):
        """Apply the SAR sqrt-gamma stretch to the reference layer."""
        if not layer or not layer.isValid():
            return
        provider = layer.dataProvider()
        base_lo, base_hi = self.normalize_range(provider, 1)
        min_dn, max_dn = self._gamma_bounds(layer.source(), 1, base_lo, base_hi,
                                            None, self.clip_percent("ref"))
        if min_dn is None:
            print("[NORM] reference: gamma bounds unavailable, "
                  "leaving the current stretch")
            return
        print(f"[NORM] reference band 1: data {base_lo:.6g}..{base_hi:.6g} "
              f"-> stretch {min_dn:.6g}..{max_dn:.6g}")
        try:
            ce = QgsContrastEnhancement(provider.dataType(1))
            ce.setMinimumValue(min_dn)
            ce.setMaximumValue(max_dn)
            ce.setContrastEnhancementAlgorithm(
                QgsContrastEnhancement.StretchToMinimumMaximum
            )
            renderer = QgsSingleBandGrayRenderer(provider, 1)
            renderer.setContrastEnhancement(ce)
            layer.setRenderer(renderer)
            layer.triggerRepaint()
        except Exception as e:
            print(f"[NORM] Error: {e}")

    # ── RESET: QGIS DEFAULT AUTO-STRETCH ─────────────────────────────────────
    def reset_normalization(self, layer):
        """Restore QGIS default auto-stretch using full band statistics.
        This gives the natural, visually accurate look preferred by the user."""
        if not layer or not layer.isValid():
            return
        try:
            provider  = layer.dataProvider()
            stats     = self.sampled_stats(provider, 1)
            if stats is None:
                return
            ce        = QgsContrastEnhancement(provider.dataType(1))
            ce.setContrastEnhancementAlgorithm(
                QgsContrastEnhancement.StretchToMinimumMaximum
            )
            ce.setMinimumValue(stats.minimumValue)
            ce.setMaximumValue(stats.maximumValue)
            renderer = QgsSingleBandGrayRenderer(provider, 1)
            renderer.setContrastEnhancement(ce)
            layer.setRenderer(renderer)
            layer.triggerRepaint()
        except Exception as e:
            print(f"[RESET NORM] Error: {e}")

    # ── REFERENCE TIF LOADER ─────────────────────────────────────────────────
    @staticmethod
    def _ref_source(lyr):
        """The reference tile a layer shows -- the original, also when the
        layer draws a copy resampled to the input's resolution."""
        try:
            v = lyr.customProperty("rival_source")
            return v if isinstance(v, str) and v else lyr.source()
        except Exception:
            return lyr.source()

    def _ref_display_path(self, tif_path):
        """The file to draw for a reference tile: the tile itself, or -- with
        REF_MATCH_INPUT_RES and an input coarser than the reference (L8 pan
        15 m against MV 42 m, HS 191 m, HV 320 m, ML 1180 m) -- a copy
        averaged to the input's pixel size, cached locally beside the COGs,
        so both canvases show the same level of detail. Same grid origin and
        CRS, so picks on it are where they would be on the original."""
        cb = getattr(self, "cb_ref_res", None)
        on = REF_MATCH_INPUT_RES if cb is None else bool(cb.isChecked())
        in_px = self._input_pixel_m() if on else None
        if not in_px:
            return tif_path
        try:
            try:
                from osgeo import gdal
            except ImportError:
                gdal = None
            if gdal is not None:
                src = gdal.Open(tif_path)
                gt = src.GetGeoTransform()
                srs = src.GetSpatialRef()
                geographic = srs is not None and srs.IsGeographic()
            else:                                   # rasterio (tests, outside QGIS)
                import rasterio
                with rasterio.open(tif_path) as r:
                    gt = r.transform.to_gdal()
                    geographic = bool(r.crs and r.crs.is_geographic)
            px, py = abs(gt[1]), abs(gt[5])
            if geographic:
                px, py = px * 111320.0, py * 111320.0
            if in_px < 1.5 * max(px, py):
                return tif_path                     # already about as coarse
            res_m = int(round(in_px))
            k = res_m / max(px, py)                 # in the tile's own units
            dst_dir = os.path.join(self._cog_folder(), f"ref_{res_m}m")
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, os.path.splitext(os.path.basename(tif_path))[0]
                               + f"_{res_m}m.tif")
            if (os.path.exists(dst)
                    and os.path.getmtime(dst) >= os.path.getmtime(tif_path)):
                return dst
            print(f"[REF] {os.path.basename(tif_path)}: {max(px, py):.0f} m -> "
                  f"{res_m} m (input resolution) ...")
            tmp = dst + ".part.tif"
            if gdal is not None:
                gdal.Translate(tmp, src, format="GTiff", xRes=abs(gt[1]) * k,
                               yRes=abs(gt[5]) * k, resampleAlg="average",
                               creationOptions=["TILED=YES", "COMPRESS=DEFLATE",
                                                "BIGTIFF=IF_SAFER"])
                src = None
            else:
                import rasterio
                from rasterio.enums import Resampling
                with rasterio.open(tif_path) as r:
                    h = max(1, int(math.ceil(r.height / k)))
                    w = max(1, int(math.ceil(r.width / k)))
                    data = r.read(out_shape=(r.count, h, w), resampling=Resampling.average)
                    prof = r.profile.copy()
                    prof.pop("blockxsize", None)
                    prof.pop("blockysize", None)
                    prof.update(driver="GTiff", height=h, width=w, tiled=False,
                                compress="deflate",
                                transform=r.transform * r.transform.scale(k, k))
                with rasterio.open(tmp, "w", **prof) as o:
                    o.write(data)
            os.replace(tmp, dst)
            return dst
        except Exception as e:
            print(f"[REF] keeping full resolution: {e}")
            return tif_path

    def _load_ref_layer(self, tif_path, set_extent=True):
        """Single entry point for all reference TIF loads."""
        shown = self._ref_display_path(tif_path)
        self.ensure_overviews(shown)
        self.canvas_right.setRenderFlag(False)
        try:
            lyr = QgsRasterLayer(shown, "Reference_TIF")
            lyr.setCustomProperty("rival_source", tif_path)
            if not lyr.isValid():
                print(f"[LOAD] Failed: {tif_path}")
                self.canvas_right.setLayers([])
                return None
            QgsProject.instance().addMapLayer(lyr, False)
            self.current_ref_layer = lyr
            self.canvas_right.setLayers([lyr])

            # only touch extent if caller really wants it -- and in the CRS the
            # canvas is drawing in, not the layer's
            ext = self._extent_in_ref_canvas(lyr)
            try:
                print(f"[LOAD] {os.path.basename(tif_path)} "
                      f"[{lyr.crs().authid()}] spans "
                      f"{ext.xMinimum():.1f},{ext.yMinimum():.1f} .. "
                      f"{ext.xMaximum():.1f},{ext.yMaximum():.1f} "
                      f"in the reference canvas CRS")
            except Exception:
                pass
            if set_extent:
                self.canvas_right.setExtent(ext)

            self._apply_ref_stretch(lyr)
            return lyr
        except Exception as e:
            print(f"[LOAD] Error: {e}")
            self.canvas_right.setLayers([])
            return None
        finally:
            self.canvas_right.setRenderFlag(True)
            self.canvas_right.refresh()

    # ── WORKING CRS ──────────────────────────────────────────────────────────
    @staticmethod
    def _clip_combo():
        """The percentage Normalize clips off each end."""
        combo = QComboBox()
        combo.setFixedWidth(64)
        for pct in NORM_CLIP_CHOICES:
            combo.addItem(f"{pct:g}%", pct)
        combo.setCurrentIndex(NORM_CLIP_CHOICES.index(NORM_CLIP_DEFAULT))
        combo.setToolTip(
            "Percentage clipped off each end when Normalize measures.\n"
            "2% ignores the brightest and darkest 2%, so a handful of bright\n"
            "scatterers cannot set the whole scene. 0% is a true min/max.")
        combo.setStyleSheet("QComboBox { background-color: rgba(255,255,255,170); }")
        return combo

    def clip_percent(self, side):
        combo = self.clip_combos.get(side)
        try:
            value = combo.currentData()
            if value is None:
                value = float(combo.currentText().rstrip("%"))
            return float(value)
        except Exception:
            return NORM_CLIP_DEFAULT

    @staticmethod
    def _normalize_button(tooltip):
        """A compact 'Normalize' that sits translucently over a canvas.

        On the canvas rather than in the button row because it acts on what is
        in view: it belongs with the thing it measures, and the row is for
        actions on the table.
        """
        button = QPushButton("Normalize")
        button.setToolTip(tooltip)
        button.setFixedWidth(90)
        button.setStyleSheet(
            "QPushButton { background-color: rgba(255,255,255,170);"
            " border: 1px solid rgba(0,0,0,90); border-radius: 3px;"
            " padding: 2px 6px; }"
            "QPushButton:hover { background-color: rgba(255,255,255,215); }")
        return button

    def _rebuild_transforms(self):
        """Rebuild the WGS84 <-> working-CRS transforms after a CRS change."""
        self.transform_proj_to_wgs = QgsCoordinateTransform(
            self.proj_crs, self.wgs84_crs, QgsProject.instance()
        )
        self.transform_wgs_to_proj = QgsCoordinateTransform(
            self.wgs84_crs, self.proj_crs, QgsProject.instance()
        )
        self._apply_canvas_crs()

    def _ref_canvas_crs(self):
        return self.wgs84_crs if REF_CANVAS_CRS == "wgs84" else self.proj_crs

    def _to_ref_canvas(self, pt):
        """A point in the working CRS -> the reference canvas's CRS."""
        if REF_CANVAS_CRS == "wgs84":
            return self.transform_proj_to_wgs.transform(pt)
        return pt

    def _from_ref_canvas(self, pt):
        """A point picked on the reference canvas -> the working CRS."""
        if REF_CANVAS_CRS == "wgs84":
            return self.transform_wgs_to_proj.transform(pt)
        return pt

    def _extent_in_ref_canvas(self, lyr):
        """A layer's extent expressed in the reference canvas's CRS."""
        return self._extent_in_canvas(lyr, self._ref_canvas_crs())

    def _extent_in_input_canvas(self, lyr):
        """A layer's extent expressed in the input canvas's CRS."""
        return self._extent_in_canvas(lyr, self.proj_crs)

    def _extent_in_canvas(self, lyr, dest):
        """A layer's extent expressed in a canvas's CRS.

        The extent comes back in the LAYER's CRS. Handing a WGS84 rectangle to a
        canvas drawing in UTM puts the view at (73, 16) metres -- off the coast
        of Africa, with the raster nowhere in sight and no error raised. The
        reference canvas was converted and the input canvas was not, so a
        geographic input scene loaded into a UTM working CRS drew nothing at
        all, on either side.
        """
        src = lyr.crs()
        try:
            if src.authid() and dest.authid() and src.authid() == dest.authid():
                return lyr.extent()
            return QgsCoordinateTransform(
                src, dest, QgsProject.instance()
            ).transformBoundingBox(lyr.extent())
        except Exception as e:
            print(f"[LOAD] extent transform failed: {e}")
            return lyr.extent()

    def _left_view_width(self):
        """The input canvas's current ground width in metres, or None."""
        try:
            extent = self.canvas_left.extent()
            width = float(extent.xMaximum()) - float(extent.xMinimum())
        except Exception:
            return None
        return width if width > 0 else None

    def _ref_view_rect(self, pt, width_m=None):
        """A view box of ground width around a working-CRS point.

        Built in metres and then converted, so it is the same patch of ground
        whichever CRS the reference canvas is drawing in.

        With 'Sync Maps' on, the width follows the input canvas, so zooming
        either side keeps the two showing the same scale -- which is the point
        of having a zoom tool at all. Otherwise it is REF_VIEW_WIDTH_M.
        """
        if width_m is None:
            width_m = None
            try:
                if self.cb_sync.isChecked():
                    # the same ratio a row selection sets, so panning or
                    # zooming the input keeps the reference at its finer zoom
                    lw = self._left_view_width()
                    width_m = lw * ROW_VIEW_ZOOM_INPUT / ROW_VIEW_ZOOM if lw else None
            except Exception:
                width_m = None
            if width_m is None:
                width_m = REF_VIEW_WIDTH_M
        aspect = 1.0
        try:
            size = self.canvas_right.size()
            aspect = float(size.width()) / max(float(size.height()), 1.0)
        except Exception:
            pass
        if not aspect or aspect <= 0:
            aspect = 1.0
        half_w = width_m / 2.0
        half_h = (width_m / aspect) / 2.0
        rect = QgsRectangle(pt.x() - half_w, pt.y() - half_h,
                            pt.x() + half_w, pt.y() + half_h)
        if REF_CANVAS_CRS == "wgs84":
            try:
                rect = self.transform_proj_to_wgs.transformBoundingBox(rect)
            except Exception as e:
                print(f"[VIEW] rect transform failed: {e}")
        return rect

    def _measured_errors(self, skip_row=None):
        """(dx, dy) for every fully marked row, in table order.

        The row being marked is skipped, so a row that already carries a
        reference does not predict its own position from its own error.
        """
        out = []
        for r in range(self.table.rowCount()):
            if skip_row is not None and r == skip_row:
                continue
            try:
                ix, iy = float(self._cell_text(r, 0)), float(self._cell_text(r, 1))
                rx, ry = float(self._cell_text(r, 2)), float(self._cell_text(r, 3))
            except (TypeError, ValueError):
                continue
            if (ix == 0.0 and iy == 0.0) or (rx == 0.0 and ry == 0.0):
                continue
            out.append((ix - rx, iy - ry))
        return out

    def predicted_reference_point(self, pt):
        """Where the same feature is expected on the reference.

        (point, offset, n). The offset is None until something has been
        measured, and the point is then the input position unchanged -- the
        first pick has nothing to go on.

        The offset here is In - Ref from the coordinates themselves (not the
        table's Ref - In columns), so Ref = In - (dx, dy): if the
        references measured so far sat 30 m west and 10 m north of their inputs,
        the next provisional mark sits 30 m west and 10 m north of this one.

        Nothing here writes to the table. The mark is where to LOOK; the row's
        Ref X/Y stay empty until the reference canvas is actually clicked.
        """
        off, n = self._predicted_offset_now()
        if off is None:
            return pt, None, 0
        return QgsPointXY(pt.x() - off[0], pt.y() - off[1]), off, n

    def predicted_input_point(self, pt):
        """Where a feature picked on the reference is expected on the input.

        The inverse of predicted_reference_point: Ref = In - (dx, dy), so
        In = Ref + (dx, dy). Same offset, same rows, same switch, and the same
        rule that nothing is written -- the input's In X/Y stay empty until the
        input canvas is clicked.
        """
        off, n = self._predicted_offset_now()
        if off is None:
            return pt, None, 0
        return QgsPointXY(pt.x() + off[0], pt.y() + off[1]), off, n

    def _predicted_offset_now(self):
        """(offset, n) from the rows measured so far, the current row left out.

        (None, 0) when PREDICT_REF_MARK is off or nothing has been measured.
        """
        if not PREDICT_REF_MARK:
            return None, 0
        try:
            errs = self._measured_errors(skip_row=self.table.currentRow())
            off = predicted_offset(errs, PREDICT_FROM)
        except Exception as e:
            print(f"[PREDICT] {e}")
            return None, 0
        return (off, len(errs)) if off is not None else (None, 0)

    def _row_point(self, row, col):
        """The (col, col+1) pair of a row as a point, or None if it is unset.

        (0, 0) is how a new row starts, not a position, so it reads as unset.
        """
        try:
            x = float(self._cell_text(row, col))
            y = float(self._cell_text(row, col + 1))
        except (TypeError, ValueError, AttributeError):
            return None
        if x == 0.0 and y == 0.0:
            return None
        return QgsPointXY(x, y)

    def _centre_input_on(self, pt):
        """Centre the input canvas on a working-CRS point, keeping its zoom."""
        extent = self.canvas_left.extent()
        hw = (float(extent.xMaximum()) - float(extent.xMinimum())) / 2.0
        hh = (float(extent.yMaximum()) - float(extent.yMinimum())) / 2.0
        self.canvas_left.setExtent(QgsRectangle(
            pt.x() - hw, pt.y() - hh, pt.x() + hw, pt.y() + hh))
        self.canvas_left.refresh()

    def show_ref_at(self, pt, colour, width_m=None):
        """Put the reference canvas over a working-CRS point and mark it."""
        rect = self._ref_view_rect(pt, width_m)
        self.canvas_right.setExtent(rect)
        self.canvas_right.refresh()
        self.draw_marker(self._to_ref_canvas(pt), self.canvas_right, colour)

    def _apply_canvas_crs(self):
        """Pin each canvas to the CRS it draws in.

        The input canvas is always the working CRS. The reference canvas follows
        REF_CANVAS_CRS: the working CRS by default, so QGIS reprojects the WGS84
        reference as it draws and a pick needs no conversion; or WGS84, which
        skips that reprojection and converts picks instead.

        Either way it must be set explicitly. A bare QgsMapCanvas inherits the
        project's CRS, so a pick could otherwise be read in whatever CRS the
        reference happened to carry -- silently wrong numbers, not an error.
        """
        left = getattr(self, "canvas_left", None)
        right = getattr(self, "canvas_right", None)
        if left is None or right is None:
            return          # called from __init__ before the canvases exist
        try:
            left.setDestinationCrs(self.proj_crs)
            ref = self._ref_canvas_crs()
            right.setDestinationCrs(ref)
            print(f"[CRS] input canvas "
                  f"{self.proj_crs.authid() or self.proj_crs.description()}, "
                  f"reference canvas {ref.authid() or ref.description()}")
        except Exception as e:
            print(f"[CRS] could not pin canvas CRS: {e}")

    def adopt_working_crs(self, crs):
        """Take the working CRS from the input raster.

        The table's In/Ref columns and the error metres are expressed in it, so a
        hard-coded zone is wrong the moment a scene sits in another one -- and an
        LSAR frame is wide enough to straddle two. Geographic CRSs are refused:
        the errors have to come out in metres.
        """
        if crs is None or not crs.isValid() or crs.isGeographic():
            return False
        if crs.authid() and crs.authid() == self.proj_crs.authid():
            return False
        old = self.proj_crs.authid() or self.proj_crs.description()
        self.proj_crs = crs
        self._rebuild_transforms()
        self._reproject_footprints()
        print(f"[CRS] Working CRS {old} -> "
              f"{crs.authid() or crs.description()} (from input raster)")
        return True

    def _reproject_footprints(self):
        """Re-derive every footprint's projected ring in the current working CRS.

        Not every footprint can be expressed in it, and that is normal rather
        than exceptional. A tile index is often global -- a WRS-2 index carries
        entries on the far side of the world -- and UTM 44N refuses a point in
        the Pacific outright, raising QgsCsException. A tile that cannot be put
        on the same grid as the scene is simply not comparable with it, so it is
        dropped and counted; aborting the whole folder load over one of them
        loses the dozen tiles that do overlap.

        The drop is all-or-nothing per footprint on purpose. Keeping whichever
        vertices happened to transform would leave a polygon of a different
        shape to the tile, which is worse than having none: the consumers treat
        an empty ring_proj as 'not placed' and skip it, which is the truth.
        """
        dropped = []
        for path, rec in self.ref_footprints.items():
            try:
                rec["ring_proj"] = [
                    (lambda q: (q.x(), q.y()))(
                        self.transform_wgs_to_proj.transform(QgsPointXY(lon, lat)))
                    for lon, lat in rec["ring"]
                ]
            except Exception as e:
                rec["ring_proj"] = []
                dropped.append((os.path.basename(path), e))

        if dropped:
            where = self.proj_crs.authid() or self.proj_crs.description()
            eg = ", ".join(n for n, _ in dropped[:3])
            print(f"[CRS] {len(dropped)} of {len(self.ref_footprints)} "
                  f"footprint(s) lie outside {where} and were dropped "
                  f"(e.g. {eg})")
            print(f"[CRS]   first reason: {dropped[0][1]}")

    # ── REFERENCE FOLDER ─────────────────────────────────────────────────────
    def _folder_entries(self, folder_path):
        """Rasters, sidecars and everything else under the chosen folder.

        Collections get filed into subfolders -- by region, by year, or imagery
        above with a Meta/ beside it -- so the tree is walked rather than just
        listed, and the two halves are matched by name across that split. Files
        are keyed by basename, so a name appearing twice keeps the first and is
        reported rather than silently shadowing.
        """
        rasters, metas, others = {}, {}, {}
        dupes, count, truncated = [], 0, False
        root_depth = folder_path.rstrip(os.sep).count(os.sep)

        for dirpath, dirnames, filenames in os.walk(folder_path):
            if dirpath.rstrip(os.sep).count(os.sep) - root_depth >= REF_SCAN_DEPTH:
                dirnames[:] = []
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for name in sorted(filenames):
                count += 1
                if count > REF_SCAN_MAX_FILES:
                    truncated = True
                    break
                full = os.path.join(dirpath, name)
                if name.lower().endswith(RASTER_EXTS):
                    bucket = rasters
                elif is_meta_file(name):
                    bucket = metas
                else:
                    bucket = others
                if name in bucket:
                    dupes.append(name)
                else:
                    bucket[name] = full
            if truncated:
                break

        if truncated:
            print(f"[META] STOPPED after {REF_SCAN_MAX_FILES} files with "
                  f"{len(rasters)} raster(s) kept -- the rest of the folder was "
                  f"NOT read, so reference tiles are almost certainly missing. "
                  f"Point the picker at a narrower folder.")
        if dupes:
            print(f"[META] {len(dupes)} duplicate filename(s) across subfolders, "
                  f"first kept (e.g. {', '.join(sorted(set(dupes))[:3])})")
        return rasters, metas, others

    def _settings(self):
        return QSettings(SETTINGS_ORG, SETTINGS_APP)

    def _saved_ref_folder(self):
        """The folder remembered from a previous session, if it still exists."""
        if not REMEMBER_REF_FOLDER:
            return None
        try:
            value = self._settings().value("ref_folder", "")
        except Exception:
            return None
        if isinstance(value, str) and value and os.path.isdir(value):
            return value
        return None

    def restore_reference_folder(self):
        """Load the remembered reference folder, without asking."""
        folder = self._saved_ref_folder()
        if folder:
            print(f"[META] reference folder from last session: {folder}")
            self.load_reference_folder(folder)

    def select_reference_folder(self):
        """Ask for a reference folder -- only needed to change the remembered one."""
        start = self.ref_folder_path or self._saved_ref_folder() or ""
        folder_path = QFileDialog.getExistingDirectory(
            self, "Select Reference Folder", start)
        if not folder_path:
            return
        self.load_reference_folder(folder_path)

    def load_reference_folder(self, folder_path):
        self.ref_folder_path = folder_path
        if REMEMBER_REF_FOLDER:
            try:
                self._settings().setValue("ref_folder", folder_path)
            except Exception as e:
                print(f"[META] could not remember the folder: {e}")
        self.ref_footprints  = {}
        self.ref_mode        = None
        self._refresh_band_choices()
        errors = []

        rasters, metas, others = self._folder_entries(folder_path)
        if not rasters:
            QMessageBox.critical(
                self, "Error",
                f"No rasters ({', '.join(RASTER_EXTS)}) in {folder_path} "
                f"or its subfolders.")
            self.filter_reference_tifs()
            return

        listing = list(rasters) + list(metas) + list(others)
        mode = REF_MODE_OVERRIDE or detect_reference_mode(listing)
        if mode is None and REF_HEADER_FALLBACK:
            mode = REF_MODE_HEADER
        if mode is None:
            QMessageBox.warning(
                self, "Reference Folder",
                f"{len(rasters)} raster(s) found, but no footprints could be "
                f"read from them.\n\nExpected one of:\n"
                f"  - a shapefile index (e.g. Meta/index.shp)\n"
                f"  - a sidecar per raster ('.met', '.h5.iso.xml', '_meta.txt')\n"
                f"  - degree-tile names (e.g. N16E73.tif)\n\n"
                f"Set REF_MODE_OVERRIDE in the script to force one.")
            self.filter_reference_tifs()
            return

        print(f"[META] {os.path.basename(folder_path)}: {len(rasters)} raster(s), "
              f"footprints from {mode}")
        if mode == REF_MODE_INDEX:
            errors = self._scan_index(rasters, {**metas, **others})
        elif mode == REF_MODE_SIDECAR:
            errors = self._scan_sidecars(rasters, metas)
        elif mode == REF_MODE_TILE:
            errors = self._scan_tile_names(rasters)
        else:
            errors = self._scan_headers(rasters, {**metas, **others})
        if (not self.ref_footprints and mode != REF_MODE_HEADER
                and REF_HEADER_FALLBACK):
            print(f"[META] {mode} placed nothing; falling back to {REF_MODE_HEADER}")
            mode = REF_MODE_HEADER
            errors = self._scan_headers(rasters, {**metas, **others})

        self.ref_mode = mode
        self._reproject_footprints()
        self._refresh_band_choices()

        counts = {}
        for rec in self.ref_footprints.values():
            counts[rec["band"]] = counts.get(rec["band"], 0) + 1
        if counts:
            print("[META] Tagged: "
                  + ", ".join(f"{n} {b}" for b, n in sorted(counts.items())))
        if self.ref_footprints:
            bounds = rings_bounds([r["ring"] for r in self.ref_footprints.values()])
            print(f"[META] {len(self.ref_footprints)} footprint(s) covering "
                  f"{format_bounds(bounds)}")
        if errors:
            txt = "\n".join(errors[:10])
            if len(errors) > 10:
                txt += f"\n\n...and {len(errors) - 10} more"
            QMessageBox.warning(self, "Parsing Warnings", txt)
        elif not self.ref_footprints:
            QMessageBox.warning(
                self, "Reference Folder",
                f"Read footprints from {mode}, but none matched a raster.")
        self.filter_reference_tifs()

    def _input_footprint_ring(self, raster_path):
        """The input NISAR scene's true lon/lat footprint from its own sidecar.

        The raster's extent is the north-up product grid, which includes the
        nodata wedges either side of a slanted swath. The '.met' Image* corners
        and the ISO gml:posList give the swath itself, so selecting reference
        tiles against it offers only tiles the scene actually has data over.
        Falls back to the extent when no sidecar sits beside the raster.
        """
        folder = os.path.dirname(raster_path)
        base   = os.path.basename(raster_path)
        dirs   = [folder]
        try:
            for entry in sorted(os.listdir(folder)):
                if (os.path.isdir(os.path.join(folder, entry))
                        and entry.lower() in META_DIR_NAMES):
                    dirs.append(os.path.join(folder, entry))
        except OSError as e:
            print(f"[INPUT] {folder}: {e}")
            return None

        for d in dirs:
            try:
                names = sorted(os.listdir(d))
            except OSError:
                continue
            for name in names:
                kind = is_meta_file(name)
                if not kind:
                    continue
                stem = meta_base_stem(name)
                if stem and match_raster([base], stem) != base:
                    continue       # it names a different raster, not this one
                # an empty stem names no raster: beside the scene being loaded,
                # in its own folder, it is that scene's
                try:
                    with open(os.path.join(d, name), "r",
                              encoding="utf-8", errors="replace") as f:
                        content = f.read()
                except OSError as e:
                    print(f"[INPUT] {name}: {e}")
                    continue
                rec = (parse_meta_iso_xml(content, name) if kind == "iso-xml"
                       else parse_meta_text(content, name))
                if rec and rec.get("ring"):
                    print(f"[INPUT] footprint from {name}: "
                          f"{len(rec['ring'])} vertices, "
                          f"{format_bounds(rings_bounds([rec['ring']]))}")
                    return rec["ring"]
        return None

    def _scan_sidecars(self, rasters, metas):
        """One metadata file per raster: NISAR '.met' / '.h5.iso.xml', or gdalinfo."""
        errors = []
        for meta_file, meta_path in sorted(metas.items()):
            kind = is_meta_file(meta_file)
            try:
                with open(meta_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                rec = (parse_meta_iso_xml(content, meta_file) if kind == "iso-xml"
                       else parse_meta_text(content, meta_file))
                if not rec:
                    errors.append(f"{meta_file}: could not parse footprint")
                    continue
                stem = meta_base_stem(meta_file)
                tif  = match_raster(list(rasters), stem, rec.get("granule"))
                if not tif:
                    errors.append(f"{meta_file}: no raster found for '{stem}'")
                    continue
                rec["meta"] = meta_path
                self.ref_footprints[rasters[tif]] = rec
            except Exception as e:
                errors.append(f"{meta_file}: {e}")
        return errors

    def _scan_headers(self, rasters, candidates):
        """Fallback (user testing): every raster placed by itself.

        First a metadata file named after the raster (or a lone one in its
        folder) with four corners in it (corners_from_meta_text); else the
        raster's own header -- its extent, corners taken to lon/lat. Slower
        than an index (each file is opened) and the extent includes any nodata
        collar, so operational collections should keep their index/sidecars.
        """
        errors = []
        by_dir = {}
        for name, path in candidates.items():
            if name.lower().endswith((".txt", ".xml", ".met")):
                by_dir.setdefault(os.path.dirname(path), []).append(path)
        n_meta = n_hdr = 0
        for name, path in sorted(rasters.items()):
            stem = os.path.splitext(name)[0].lower()
            near = by_dir.get(os.path.dirname(path), [])
            mine = [m for m in near if os.path.basename(m).lower().startswith(stem)]
            if not mine and len(near) == 1:
                mine = near
            ring, src = None, None
            for m in mine:
                try:
                    with open(m, encoding="utf-8", errors="replace") as f:
                        ring = corners_from_meta_text(f.read())
                except OSError:
                    ring = None
                if ring:
                    src = f"meta corners ({os.path.basename(m)})"
                    n_meta += 1
                    break
            if ring is None:
                ring = self._header_ring(path)
                if ring:
                    src = "raster header"
                    n_hdr += 1
            if ring is None:
                errors.append(f"{name}: no corners in a meta file and no "
                              f"georeferencing in its header")
                continue
            self.ref_footprints[path] = {"ring": ring, "band": BAND_UNKNOWN,
                                         "crs": None, "granule": None,
                                         "source": src, "meta": None}
        print(f"[META] fallback: {n_meta} footprint(s) from meta corners, "
              f"{n_hdr} from raster headers")
        return errors

    def _header_ring(self, path):
        """The raster's extent corners in lon/lat (UL, UR, LR, LL), or None."""
        try:
            lyr = QgsRasterLayer(path, "hdr")
            if not lyr.isValid() or not lyr.crs().isValid():
                return None
            e = lyr.extent()
            tf = QgsCoordinateTransform(lyr.crs(), self.wgs84_crs,
                                        QgsProject.instance())
            pts = [tf.transform(QgsPointXY(x, y)) for x, y in (
                (e.xMinimum(), e.yMaximum()), (e.xMaximum(), e.yMaximum()),
                (e.xMaximum(), e.yMinimum()), (e.xMinimum(), e.yMinimum()))]
            return [(p.x(), p.y()) for p in pts]
        except Exception as ex:
            print(f"[META] {os.path.basename(path)}: header unreadable ({ex})")
            return None

    def _scan_tile_names(self, rasters):
        """The footprint is the name: 'N16E73.tif' is a degree cell."""
        errors = []
        for name, path in sorted(rasters.items()):
            rec = parse_degree_tile(name)
            if rec is None:
                errors.append(f"{name}: name is not a degree tile "
                              f"(expected e.g. N16E73, N8E76, S34E018)")
                continue
            rec["meta"] = None
            self.ref_footprints[path] = rec
        return errors

    def _scan_index(self, rasters, candidates):
        """One shapefile indexes the set, its attributes naming each raster."""
        errors = []
        shp_name = pick_index_shapefile(list(candidates))
        shp_path = candidates[shp_name]
        lyr = QgsVectorLayer(shp_path, "ref_index", "ogr")
        if not lyr.isValid():
            return [f"{shp_name}: not a readable vector layer"]

        tf = QgsCoordinateTransform(lyr.crs(), self.wgs84_crs, QgsProject.instance())
        fields = rank_name_fields([f.name() for f in lyr.fields()])
        if not fields:
            return [f"{shp_name}: no attributes to match raster names against"]

        # Lock onto the first attribute that actually resolves to a raster, so a
        # later feature with a blank cell cannot silently switch fields.
        lookup = build_name_lookup(rasters)
        name_field, unmatched = None, 0
        for feat in lyr.getFeatures():
            if name_field is None:
                for field in fields:
                    if resolve_index_name(feat[field], lookup):
                        name_field = field
                        print(f"[META] {shp_name}: raster names from "
                              f"attribute '{field}'")
                        break
                if name_field is None:
                    unmatched += 1
                    continue

            tif = resolve_index_name(feat[name_field], lookup)
            if not tif:
                unmatched += 1
                continue
            ring = self._geometry_ring(feat.geometry(), tf)
            if not ring:
                errors.append(f"{shp_name}: '{tif}' has no usable polygon")
                continue
            self.ref_footprints[rasters[tif]] = {
                "ring": ring, "band": BAND_UNKNOWN, "crs": lyr.crs().authid() or None,
                "granule": None, "source": f"index ({shp_name}:{name_field})",
                "meta": shp_path,
            }

        if name_field is None:
            errors.append(
                f"{shp_name}: no attribute matched any raster name. Fields are: "
                + ", ".join(fields[:12]))
        elif unmatched:
            # An index routinely spans more than the folder holds. Worth stating,
            # not worth a dialog on every load.
            print(f"[META] {shp_name}: {unmatched} index entr(ies) name a raster "
                  f"not in this folder; {len(self.ref_footprints)} matched")
        return errors

    @staticmethod
    def _geometry_ring(geom, transform):
        """A feature's exterior ring in WGS84, largest part if multipart."""
        if geom is None or geom.isEmpty():
            return None
        try:
            if geom.isMultipart():
                parts = [p[0] for p in geom.asMultiPolygon() if p]
                if not parts:
                    return None
                pts = max(parts, key=len)
            else:
                poly = geom.asPolygon()
                if not poly:
                    return None
                pts = poly[0]
            ring = []
            for pt in pts:
                q = transform.transform(QgsPointXY(pt))
                ring.append((q.x(), q.y()))
            return ring if len(ring) >= 3 else None
        except Exception as e:
            print(f"[META] geometry: {e}")
            return None

    # ── STAGE 1 FILTER ────────────────────────────────────────────────────────
    def _band_choice(self):
        txt = self.dropdown_band.currentText()
        return None if txt.startswith("All") else txt

    def _refresh_band_choices(self):
        """Offer only the band tags this folder actually holds.

        A NISAR reference splits LSAR/SSAR; a C1 or L8 reference has no band at
        all, so the filter collapses to a single disabled entry rather than
        listing choices that would empty the list.
        """
        tags = sorted({rec.get("band", BAND_UNKNOWN)
                       for rec in self.ref_footprints.values()} - {BAND_UNKNOWN})
        try:
            self.dropdown_band.blockSignals(True)
            self.dropdown_band.clear()
            self.dropdown_band.addItem("All bands")
            for tag in tags:
                self.dropdown_band.addItem(tag)
        finally:
            self.dropdown_band.blockSignals(False)
        self.dropdown_band.setEnabled(bool(tags))

    def _label_for(self, tif_path):
        rec  = self.ref_footprints.get(tif_path, {})
        band = rec.get("band", BAND_UNKNOWN)
        name = os.path.basename(tif_path)
        return f"[{band}] {name}" if band != BAND_UNKNOWN else name

    def _describe_input_extent(self):
        """The input layer's own CRS and extent, in its own units.

        When the lon/lat box above comes out somewhere the scene plainly is not,
        this is the line that says whether the extent is wrong or the CRS on it
        is, which the reprojected box alone cannot distinguish.
        """
        try:
            crs = self.input_tif_layer.crs()
            ext = self.input_tif_layer.extent()
            name = crs.authid() or crs.description() or "unknown"
            if not crs.isValid():
                name += " (INVALID)"
            return (f"{name}, native extent "
                    f"{ext.xMinimum():.1f}..{ext.xMaximum():.1f} x, "
                    f"{ext.yMinimum():.1f}..{ext.yMaximum():.1f} y")
        except Exception as e:
            return f"unreadable: {e}"

    def filter_reference_tifs(self):
        self.ref_tif_list = []
        self.dropdown_ref.blockSignals(True)
        self.dropdown_ref.clear()
        self.dropdown_ref.blockSignals(False)
        if not self.ref_footprints:
            self.dropdown_container.hide()
            return

        band = self._band_choice()
        candidates = [t for t, rec in self.ref_footprints.items()
                      if band is None or rec.get("band") == band]

        if not self.input_tif_layer or not self.input_tif_layer.isValid():
            self.ref_tif_list = candidates
        else:
            try:
                if self.input_ring:
                    origin = "footprint"
                    input_geom = QgsGeometry.fromWkt(ring_wkt(self.input_ring))
                else:
                    origin = "full extent"
                    tf = QgsCoordinateTransform(
                        self.input_tif_layer.crs(), self.wgs84_crs,
                        QgsProject.instance()
                    )
                    input_geom = QgsGeometry.fromRect(
                        tf.transformBoundingBox(self.input_tif_layer.extent())
                    )
                for tif_path in candidates:
                    try:
                        wkt = ring_wkt(self.ref_footprints[tif_path]["ring"])
                        if wkt and QgsGeometry.fromWkt(wkt).intersects(input_geom):
                            self.ref_tif_list.append(tif_path)
                    except Exception as e:
                        print(f"[FILTER] {tif_path}: {e}")
                if candidates and not self.ref_tif_list:
                    # Footprints read fine, they just do not cover this scene.
                    # Say so with both extents rather than an empty dropdown.
                    box = input_geom.boundingBox()
                    ref_b = rings_bounds(
                        [self.ref_footprints[t]["ring"] for t in candidates])
                    print(f"[FILTER] none of {len(candidates)} reference "
                          f"footprint(s) overlap the input.")
                    print(f"[FILTER]   input     : "
                          f"{format_bounds((box.xMinimum(), box.yMinimum(), box.xMaximum(), box.yMaximum()))}"
                          f"  (from its {origin})")
                    print(f"[FILTER]   input CRS : {self._describe_input_extent()}")
                    print(f"[FILTER]   reference : {format_bounds(ref_b)}")
            except Exception as e:
                print(f"[FILTER] Error: {e}")
                self.ref_tif_list = candidates

        if self.ref_tif_list:
            self.dropdown_ref.blockSignals(True)
            for p in self.ref_tif_list:
                self.dropdown_ref.addItem(self._label_for(p))
            self.dropdown_ref.blockSignals(False)
            self.dropdown_container.show()
            self.dropdown_container.raise_()
            self.dropdown_ref.setCurrentIndex(0)
        else:
            label = ("No matches found" if not candidates else
                     f"None of {len(candidates)} tile(s) overlap the input")
            self.dropdown_ref.blockSignals(True)
            self.dropdown_ref.addItem(label)
            self.dropdown_ref.blockSignals(False)
            self.dropdown_container.show()
            self.dropdown_container.raise_()
            self.cleanup_reference_layer()
            self.canvas_right.setLayers([])
            self.canvas_right.refresh()

    # ── DROPDOWN LOAD ─────────────────────────────────────────────────────────
    def load_reference_tif_from_dropdown(self, index):
        if index < 0 or index >= len(self.ref_tif_list):
            return
        tif_path = self.ref_tif_list[index]
        self.norm_bounds["ref"] = {}
        self._remove_markers(self.canvas_right, "right")
        self.cleanup_reference_layer()
        self._load_ref_layer(tif_path)

    def cleanup_reference_layer(self):
        if self.current_ref_layer and self.current_ref_layer.isValid():
            QgsProject.instance().removeMapLayer(self.current_ref_layer.id())
        self.current_ref_layer = None

    # ── STAGE 2 AUTO-SWITCH ───────────────────────────────────────────────────
    def _probe_decide(self, wkt, gt, width, height, pt, read):
        """Place a working-CRS point in a raster's own grid, read it, judge it.

        The half both backends share. None means "cannot tell" at every step --
        an unusable CRS, a rotated grid, a read that failed -- and the caller
        then trusts the footprint rather than refusing the tile.
        """
        p = pt
        if wkt:
            crs = QgsCoordinateReferenceSystem.fromWkt(wkt)
            if not crs.isValid():
                return None
            if crs.authid() != self.proj_crs.authid():
                p = QgsCoordinateTransform(
                    self.proj_crs, crs, QgsProject.instance()).transform(pt)
        cell = pixel_for_point(gt, p.x(), p.y())
        if cell is None:
            return None
        col, row = cell
        if not (0 <= col < width and 0 <= row < height):
            return False            # off the grid entirely: the box over-claimed
        got = read(col, row)
        if got is None:
            return None
        return is_data_value(got[0], got[1], REF_FILL_VALUES)

    def _probe_gdal(self, tif_path, pt):
        ds = None
        try:
            from osgeo import gdal
            ds = gdal.Open(tif_path, gdal.GA_ReadOnly)
            if ds is None:
                return None
            band = ds.GetRasterBand(1)

            def read(col, row):
                arr = band.ReadAsArray(col, row, 1, 1)
                return None if arr is None else (arr[0][0], band.GetNoDataValue())

            return self._probe_decide(ds.GetProjection(), ds.GetGeoTransform(),
                                      ds.RasterXSize, ds.RasterYSize, pt, read)
        except Exception:
            return None
        finally:
            ds = None

    def _probe_rasterio(self, tif_path, pt):
        try:
            import rasterio
            from rasterio.windows import Window
            with rasterio.open(tif_path) as src:

                def read(col, row):
                    arr = src.read(1, window=Window(col, row, 1, 1))
                    if arr is None or not arr.size:
                        return None
                    return (arr[0][0], src.nodatavals[0])

                return self._probe_decide(
                    src.crs.to_wkt() if src.crs else "",
                    src.transform.to_gdal(), src.width, src.height, pt, read)
        except Exception:
            return None

    def _has_data_at(self, tif_path, pt):
        """Is there data in this reference under a working-CRS point?

        True yes, False only fill, None cannot be told. QGIS ships GDAL and not
        rasterio, so GDAL is tried first; rasterio is what makes this testable
        and usable outside QGIS, the same two-backend split the AUTO tool uses.
        """
        if not REF_PROBE_PIXEL:
            return None
        for backend in (self._probe_gdal, self._probe_rasterio):
            verdict = backend(tif_path, pt)
            if verdict is not None:
                return verdict
        return None

    def reference_for_point(self, pt):
        """The smallest reference actually carrying data at a working-CRS point.

        Containment alone is not enough. An index states one box per image,
        nodata corners included, so a point can sit inside two or three boxes
        and be in the fill wedge of one of them -- and the smallest box is as
        likely to be that one as any other, which is how a tile showing nothing
        got offered over a tile that had the feature on it. Candidates are
        ordered smallest first, as before, and the first one whose own pixel
        under the point is data wins.
        """
        target = QgsGeometry.fromPointXY(pt)
        inside = self._tiles_containing(target, self.ref_tif_list)
        if not inside:
            # The dropdown holds tiles overlapping the INPUT's footprint. With a
            # large error the feature sits on the reference well away from
            # where the input puts it -- 70 km in the case reported -- and the
            # tile that has it can lie wholly outside that footprint. Look
            # through the rest of the folder before giving up.
            band = self._band_choice()
            listed = set(self.ref_tif_list)
            rest = [t for t, rec in self.ref_footprints.items()
                    if t not in listed
                    and (band is None or rec.get("band") == band)]
            inside = self._tiles_containing(target, rest)
            if inside:
                print(f"[FOLLOW] {len(inside)} tile(s) outside the input's "
                      f"footprint cover this point; offering them")
        if not inside:
            return None
        inside.sort()

        unreadable = None
        for _, tif_path in inside:
            has = self._has_data_at(tif_path, pt)
            if has is True:
                return tif_path
            if has is None and unreadable is None:
                unreadable = tif_path
        if unreadable is not None:
            return unreadable
        if len(inside) > 1:
            print(f"[PROBE] all {len(inside)} reference(s) covering this point "
                  f"are fill there; showing the smallest")
        return inside[0][1]

    def _tiles_containing(self, target, tif_paths):
        """(area, path) of every tile among tif_paths whose footprint contains target."""
        inside = []
        for tif_path in tif_paths:
            rec = self.ref_footprints.get(tif_path)
            if not rec or not rec.get("ring_proj"):
                continue
            wkt = ring_wkt(rec["ring_proj"])
            if not wkt:
                continue
            geom = QgsGeometry.fromWkt(wkt)
            if geom.contains(target):
                inside.append((geom.area(), tif_path))
        return inside

    def on_ref_extents_changed(self):
        """The reference view moved by hand: settle, then check the tile.

        Moves made by the program (following the input, a row, a click) run
        under _syncing and are ignored here -- they already chose the tile.
        """
        if self._syncing:
            return
        try:
            self._ref_pan_timer.start(SYNC_TILE_DEBOUNCE_MS)
        except Exception:
            self._ref_pan_tile()

    def _ref_pan_tile(self):
        """Swap to the tile under the reference view's centre, if it changed.

        Errors can run past 50-100 km, further than one tile reaches. Panning
        the reference north off its tile now brings up the one north of it,
        and so on in every direction -- searching the whole folder, not only
        the tiles that overlap the input. Over a gap with no tile, the current
        one stays rather than the canvas going blank. The view itself is never
        moved: it is where it was panned to.
        """
        if self._syncing:
            return
        self._syncing = True
        try:
            centre = self._from_ref_canvas(self.canvas_right.center())
            if self._current_ref_holds(centre):
                return           # still on this tile's data: pan it to its edge
            best = self.reference_for_point(centre)
            if best:
                self.show_reference_for(centre)
        except Exception as e:
            print(f"[REF PAN] {e}")
        finally:
            self._syncing = False

    def _current_ref_holds(self, pt):
        """Does the tile on screen still have data under a working-CRS point?

        Panning keeps the tile until its own data runs out under the view
        centre. Tiles overlap, and swapping to the 'best' (smallest) one as
        soon as the centre entered a neighbour made the edge of a tile
        unreachable: the neighbour took over before the edge came into view.
        """
        lyr = self.current_ref_layer
        if lyr is None or not lyr.isValid():
            return False
        path = self._ref_source(lyr)
        inside = self._tiles_containing(QgsGeometry.fromPointXY(pt), [path])
        if not inside:
            return False
        return self._has_data_at(path, pt) is not False

    def show_reference_for(self, pt):
        """Bring up the reference tile covering a point. True if one is showing."""
        best = self.reference_for_point(pt)
        if not best:
            self.cleanup_reference_layer()
            self.canvas_right.setLayers([])
            self.canvas_right.refresh()
            return False
        if (self.current_ref_layer and self.current_ref_layer.isValid()
                and os.path.normpath(self._ref_source(self.current_ref_layer))
                == os.path.normpath(best)):
            return True          # already showing; do not reload on every drag
        try:
            self.dropdown_ref.blockSignals(True)
            if best not in self.ref_tif_list:
                # found outside the input's footprint: add it, rather than
                # failing on .index() and showing nothing. An empty list means
                # the dropdown holds only a "none overlap" label -- drop it.
                if not self.ref_tif_list:
                    self.dropdown_ref.clear()
                self.ref_tif_list.append(best)
                self.dropdown_ref.addItem(self._label_for(best))
            self.dropdown_ref.setCurrentIndex(self.ref_tif_list.index(best))
        finally:
            self.dropdown_ref.blockSignals(False)
        self.cleanup_reference_layer()
        self._load_ref_layer(best, set_extent=False)
        return True

    def _save_auto_mark(self, on):
        try:
            self._settings().setValue(AUTO_MARK_KEY, "true" if on else "false")
        except Exception:
            pass
        print(f"[AUTO-MARK] {'on' if on else 'off'}")

    def _auto_mark_on(self):
        cb = getattr(self, "cb_auto_mark", None)
        try:
            return cb is None or bool(cb.isChecked())
        except Exception:
            return True

    def follow_input_point(self, pt):
        """Point the reference canvas at a position marked on the input canvas.

        The reference is only useful at the place being measured, so marking on
        the left brings up the tile covering that ground, centres the right
        canvas on the same position and marks it. The marker is red -- it mirrors
        the input, and is not a reference pick until clicked on the right, which
        redraws it green.

        With Auto-mark off nothing happens on the reference: the operator finds
        and marks the feature there.
        """
        if self._syncing or not self._auto_mark_on():
            return
        self._syncing = True
        try:
            # A row that already has its reference -- started from the right,
            # or being re-marked -- shows that pick, not a guess drawn over it.
            recorded = self._row_point(self.table.currentRow(), 2)
            if recorded is not None:
                if self.show_reference_for(recorded):
                    self.show_ref_at(recorded, MARKER_COLOR_REF)
                return
            guess, off, n = self.predicted_reference_point(pt)
            if not self.show_reference_for(guess):
                # No tile there at all. Still go to the predicted spot and mark
                # it: returning silently left the reference where it was, which
                # looked exactly like the error not being applied.
                print(f"[FOLLOW] no reference tile covers the predicted point "
                      f"({guess.x():.1f}, {guess.y():.1f})")
            self.show_ref_at(guess, MARKER_COLOR_INPUT)
            if off is not None:
                print(f"[PREDICT] reference mark put {-off[0]:+.3f} E "
                      f"{-off[1]:+.3f} N of the input, the {PREDICT_FROM} of "
                      f"{n} measured error(s) -- click the feature to record it")
        except Exception as e:
            print(f"[FOLLOW] {e}")
        finally:
            self._syncing = False

    def follow_reference_point(self, pt):
        """Point the input canvas at a position picked on the reference.

        The mirror of follow_input_point, so a row can be started from either
        canvas. If the row already has an input pick, the input view goes to it
        -- that is the measurement this reference belongs to. If not, it goes
        where the errors measured so far say the feature sits on the input,
        In = Ref + (dx, dy), and a provisional cross is drawn there in the
        reference's colour, because it mirrors the reference pick; clicking the
        feature on the left records it and redraws it magenta. Nothing is
        written to the table here. With Auto-mark off nothing happens on the
        input.

        The input moves under the _syncing guard. Without it, 'Sync Maps' would
        answer the move by re-centring the reference on the input's new centre
        -- pulling it off the pick that was just made by exactly the offset.
        """
        if self._syncing or not self._auto_mark_on():
            return
        self._syncing = True
        try:
            recorded = self._row_point(self.table.currentRow(), 0)
            if recorded is not None:
                self._centre_input_on(recorded)
                return
            guess, off, n = self.predicted_input_point(pt)
            self._centre_input_on(guess)
            self.draw_marker(guess, self.canvas_left, MARKER_COLOR_REF)
            if off is not None:
                print(f"[PREDICT] input mark put {off[0]:+.3f} E "
                      f"{off[1]:+.3f} N of the reference, the {PREDICT_FROM} of "
                      f"{n} measured error(s) -- click the feature to record it")
        except Exception as e:
            print(f"[FOLLOW REF] {e}")
        finally:
            self._syncing = False

    def auto_switch_reference_tif(self, row):
        if not self.ref_tif_list:
            return
        try:
            ri = self.table.item(row, 2)
            rj = self.table.item(row, 3)
            if not ri or not rj:
                return
            rx, ry = float(ri.text()), float(rj.text())
            if rx == 0.0 and ry == 0.0:
                # no reference pick yet -- follow the input point instead of
                # blanking the canvas, so the row is still usable
                ii, ij = self.table.item(row, 0), self.table.item(row, 1)
                try:
                    ix, iy = float(ii.text()), float(ij.text())
                except (AttributeError, ValueError):
                    ix = iy = 0.0
                if ix or iy:
                    self.show_reference_for(QgsPointXY(ix, iy))
                else:
                    self.cleanup_reference_layer()
                    self.canvas_right.setLayers([])
                    self.canvas_right.refresh()
                return
            self.show_reference_for(QgsPointXY(rx, ry))
        except Exception as e:
            print(f"[AUTO-SWITCH] {e}")

    # ── MARKERS & SYNC ────────────────────────────────────────────────────────
    def handle_manual_typing(self, item):
        if item.column() < 4:
            self.calculate_error(item.row())
            text = item.text().strip()
            try:
                float(text)
                if text and not text.endswith(".") and not text.endswith("-"):
                    self.sync_view_to_row()
            except ValueError:
                pass

    def _remove_markers(self, canvas, key):
        """Take this canvas's marker items off its scene."""
        existing = self.markers.get(key) or []
        if not isinstance(existing, (list, tuple)):
            existing = [existing]
        scene = canvas.scene()
        for item in existing:
            if item is None:
                continue
            try:
                if scene:
                    scene.removeItem(item)
            except Exception as e:
                print(f"[MARKER] {e}")
        self.markers[key] = []

    def draw_marker(self, point, canvas, color):
        """A solid cross in `color`, which may be a QColor or an RGB tuple."""
        key = "left" if canvas == self.canvas_left else "right"
        self._remove_markers(canvas, key)

        cross = QgsVertexMarker(canvas)
        cross.setCenter(point)
        cross.setIconType(QgsVertexMarker.ICON_CROSS)
        cross.setColor(QColor(*color) if isinstance(color, tuple) else color)
        cross.setPenWidth(MARKER_PEN_WIDTH)
        cross.setIconSize(MARKER_SIZE)

        self.markers[key] = [cross]
        canvas.refresh()

    def _log_folder(self):
        try:
            v = str(QSettings(SETTINGS_ORG, SETTINGS_APP).value(LOG_FOLDER_KEY, "") or "")
        except Exception:
            v = ""
        return v or os.path.expanduser(LOG_DIR)

    def start_log(self):
        """Copy everything RIVAL prints (and every traceback) to a log file of
        this session: RIVAL_<time>_<user>_<workstation>@<server>_<pid>.log in
        the log folder. Several workstations on one QGIS server each get their
        own file. Never stops RIVAL from starting."""
        import sys as _sys
        from datetime import datetime as _dt
        try:
            folder = self._log_folder()
            os.makedirs(folder, exist_ok=True)
            user, client, host = session_identity()
            path = os.path.join(folder, log_file_name(user, client, host,
                                                      _dt.now(), os.getpid()))
            self._log_fh = open(path, "a", encoding="utf-8")
            self._log_streams = (_sys.stdout, _sys.stderr)
            _sys.stdout = TeeLog(_sys.stdout, self._log_fh)
            _sys.stderr = TeeLog(_sys.stderr, self._log_fh)
            self.log_path = path
            prev_hook = _sys.excepthook
            fh = self._log_fh

            def hook(t, v, tb, _prev=prev_hook, _fh=fh):
                # QGIS shows a slot's exception in its own dialog, not stdout:
                # put it in the log too
                try:
                    import traceback
                    if not _fh.closed:
                        _fh.write("".join(traceback.format_exception(t, v, tb)))
                        _fh.flush()
                except Exception:
                    pass
                _prev(t, v, tb)
            self._prev_excepthook = prev_hook
            _sys.excepthook = hook
            try:
                from qgis.core import Qgis
                qv = Qgis.QGIS_VERSION
            except Exception:
                qv = "?"
            print(f"[LOG] RIVAL session: user {user}, workstation {client}, "
                  f"host {host}, pid {os.getpid()}, QGIS {qv}, "
                  f"Python {_sys.version.split()[0]}")
            print(f"[LOG] {path}")
        except Exception as e:
            self.log_path = None
            print(f"[LOG] no log file: {e}")

    def stop_log(self):
        import sys as _sys
        if not getattr(self, "_log_fh", None):
            return
        print("[LOG] session closed")
        try:
            if isinstance(_sys.stdout, TeeLog):
                _sys.stdout = self._log_streams[0]
            if isinstance(_sys.stderr, TeeLog):
                _sys.stderr = self._log_streams[1]
            if getattr(self, "_prev_excepthook", None):
                _sys.excepthook = self._prev_excepthook
            self._log_fh.close()
        except Exception:
            pass
        self._log_fh = None

    def choose_log_folder(self):
        """Pick the folder session logs go to (e.g. a shared one); remembered,
        used from the next session."""
        folder = QFileDialog.getExistingDirectory(
            self, "Folder for RIVAL log files", self._log_folder())
        if not folder:
            return None
        try:
            self._settings().setValue(LOG_FOLDER_KEY, folder)
        except Exception:
            pass
        print(f"[LOG] log files go to {folder} from the next session")
        return folder

    def closeEvent(self, event):
        self.stop_log()
        try:
            super().closeEvent(event)
        except Exception:
            pass

    def _cog_folder(self):
        """The local COG folder: the one chosen with COG Folder, else
        COG_CACHE_DIR."""
        try:
            v = str(self._settings().value(COG_FOLDER_KEY, "") or "")
        except Exception:
            v = ""
        return v or os.path.expanduser(COG_CACHE_DIR)

    def choose_cog_folder(self):
        """Pick the local folder COGs are built in; remembered."""
        folder = QFileDialog.getExistingDirectory(
            self, "Folder to build COGs in (local)", self._cog_folder())
        if not folder:
            return None
        try:
            self._settings().setValue(COG_FOLDER_KEY, folder)
        except Exception:
            pass
        print(f"[COG] COGs are built in {folder}")
        return folder

    def _input_pixel_m(self):
        """The input raster's pixel size in working-CRS metres, or None."""
        lyr = getattr(self, "input_tif_layer", None)
        try:
            if lyr is None or not lyr.isValid() or lyr.width() <= 0:
                return None
            return self._extent_in_input_canvas(lyr).width() / float(lyr.width())
        except Exception:
            return None

    def _row_view_width(self, zoom=None):
        """Ground width for a selected row's view (row_view_width), metres:
        zoom screen pixels per input pixel (ROW_VIEW_ZOOM by default)."""
        try:
            px = self.canvas_left.size().width()
        except Exception:
            px = None
        w = row_view_width(self._input_pixel_m(), px, zoom)
        return w if w else left_view_width

    def sync_view_to_row(self):
        """Snap both canvases to selected row — left and right at fixed per-canvas zoom."""
        row = self.table.currentRow()
        if row < 0:
            return
        self.clear_markers()

        # enforce fixed zoom on left/input
        

        sync_was = self.cb_sync.isChecked()
        if sync_was:
            self.cb_sync.setChecked(False)
        try:
            self.auto_switch_reference_tif(row)

            def gc(r, c):
                it = self.table.item(r, c)
                try:
                    return float(it.text()) if it and it.text() else 0.0
                except (ValueError, AttributeError):
                    return 0.0

            ix, iy = gc(row, 0), gc(row, 1)
            rx, ry = gc(row, 2), gc(row, 3)

            if (ix != 0.0) or (iy != 0.0):
                p = QgsPointXY(ix, iy)
                self.draw_marker(p, self.canvas_left, MARKER_COLOR_INPUT)
                canvas_size = self.canvas_left.size()
                aspect = canvas_size.width() / max(canvas_size.height(), 1)
                
                width_m = self._row_view_width(ROW_VIEW_ZOOM_INPUT)
                height_m = width_m / aspect
                rect = QgsRectangle(
                ix - width_m / 2,
                iy - height_m / 2,
                ix + width_m / 2,
                iy + height_m / 2)
                
                
                self.canvas_left.setExtent(rect)
                self.canvas_left.refresh()
                
                
                
                
                
                

            # the reference zoomed further in: it is the finer of the two
            ref_w = self._row_view_width(ROW_VIEW_ZOOM)
            if rx != 0.0 or ry != 0.0:
                self.show_ref_at(QgsPointXY(rx, ry), MARKER_COLOR_REF, ref_w)
            elif ix != 0.0 or iy != 0.0:
                # no reference pick on this row yet: sit where the errors
                # measured so far say the feature should be, not on the input
                guess, _, _ = self.predicted_reference_point(QgsPointXY(ix, iy))
                self.show_ref_at(guess, MARKER_COLOR_INPUT, ref_w)

        except Exception as e:
            print(f"[SYNC ROW] {e}")
        finally:
            if sync_was:
                self.cb_sync.setChecked(True)

    def sync_canvas_extents(self):
        """Follow the input canvas: same centre, same scale, same tile.

        Fired by extentsChanged, so it covers panning and zooming alike -- the
        reference tracks whatever the input view does. The centre and scale move
        immediately; which tile sits under that centre is settled afterwards, on
        a timer, because working it out costs a walk of the footprint list.
        """
        if not self.cb_sync.isChecked() or self._syncing:
            return
        self._syncing = True
        try:
            self.canvas_right.setExtent(
                self._ref_view_rect(self._ref_centre_for_input_view()))
            self.canvas_right.refresh()
        except Exception as e:
            print(f"[SYNC EXTENTS] {e}")
        finally:
            self._syncing = False
        try:
            self._sync_tile_timer.start(SYNC_TILE_DEBOUNCE_MS)
        except Exception:
            self._sync_reference_tile()

    def _ref_centre_for_input_view(self, log=False):
        """Where the reference should be centred for the input's current view.

        The input centre, corrected by the error measured so far -- the same
        prediction a click uses, so panning and clicking cannot disagree.
        Following the raw centre instead put the reference off the feature by
        the whole offset on every pan: invisible at a few metres, 70 km away
        and on another tile at the offsets seen in use.
        """
        centre = self.canvas_left.center()
        guess, off, n = self.predicted_reference_point(centre)
        if log:
            if off is not None and off != getattr(self, "_last_sync_offset", None):
                print(f"[SYNC] reference follows the input {-off[0]:+.1f} E "
                      f"{-off[1]:+.1f} N ({PREDICT_FROM} of {n} error(s))")
            self._last_sync_offset = off
        return guess

    def _sync_reference_tile(self):
        """Bring up the reference tile under the input canvas's centre.

        Panning moved the reference view but never changed which tile was under
        it, so panning off the current tile showed empty ground and the
        reference only caught up when a point was marked -- which is the one
        moment it was already right. show_reference_for returns straight away
        when the tile has not changed, so the common case costs one walk of the
        filtered list per settled view rather than a reload.
        """
        if not self.cb_sync.isChecked() or self._syncing:
            return
        self._syncing = True
        try:
            centre = self._ref_centre_for_input_view(log=True)
            if self.show_reference_for(centre):
                self.canvas_right.setExtent(self._ref_view_rect(centre))
                self.canvas_right.refresh()
        except Exception as e:
            print(f"[SYNC TILE] {e}")
        finally:
            self._syncing = False

    def _cell_text(self, row, col):
        it = self.table.item(row, col)
        return it.text() if it is not None else ""

    def _clear_gcp_overlay(self):
        scene = self.canvas_left.scene()
        for item in self.gcp_items:
            try:
                if scene:
                    scene.removeItem(item)
            except Exception as e:
                print(f"[GCP] {e}")
        self.gcp_items = []

    def refresh_gcp_overlay(self):
        """Redraw every recorded GCP on the input canvas, numbered by its row.

        Driven from the table rather than accumulated as picks happen, so it
        cannot drift from it: a deleted row takes its mark away, a loaded CSV
        brings its marks with it, and a corrected coordinate moves its mark. The
        live magenta cross is untouched -- these are a separate set of items, so
        the point being measured stays the one that stands out.
        """
        if not GCP_SHOW_ALL_INPUT or self._bulk_table_edit:
            return
        self._clear_gcp_overlay()
        try:
            rows = [(self._cell_text(r, 0), self._cell_text(r, 1))
                    for r in range(self.table.rowCount())]
        except Exception as e:
            print(f"[GCP] reading the table: {e}")
            return

        for n, x, y in gcp_points(rows):
            try:
                pt    = QgsPointXY(x, y)
                cross = QgsVertexMarker(self.canvas_left)
                cross.setCenter(pt)
                cross.setIconType(QgsVertexMarker.ICON_CROSS)
                cross.setColor(QColor(*MARKER_COLOR_GCP))
                cross.setPenWidth(GCP_MARKER_PEN)
                cross.setIconSize(GCP_MARKER_SIZE)
                self.gcp_items.append(cross)
                if GCP_LABEL_INPUT:
                    self.gcp_items.append(
                        GcpLabel(self.canvas_left, pt, n, MARKER_COLOR_GCP))
            except Exception as e:
                print(f"[GCP] row {n}: {e}")
        self.canvas_left.refresh()

    def select_gcp_at(self, point, on_input=True):
        """Select the table row of a GCP clicked on either canvas.

        On the input canvas the rows' input picks are hit-tested; on the
        reference canvas their reference picks. Selecting the row centres and
        zooms both canvases on it (sync_view_to_row).

        Clicking a point already recorded is far more often "take me to that
        one" than "put a second pick on top of it": the measurement lives in the
        row, and the rows are what the statistics are computed over. True means
        a row was selected and the click must not also become a mark.

        The current row is excluded on purpose, so clicking your own mark still
        refines it -- which is what the measuring tool is for. It also gives the
        way out: the first click moves to that GCP, and a second click in the
        same place, now on the current row, marks there as normal.
        """
        if not GCP_CLICK_SELECTS_ROW or not GCP_SHOW_ALL_INPUT:
            return False
        try:
            canvas = self.canvas_left if on_input else self.canvas_right
            radius = canvas.mapUnitsPerPixel() * GCP_PICK_RADIUS_PX
            if not on_input:
                point = self._from_ref_canvas(point)
            cx, cy = (0, 1) if on_input else (2, 3)
            rows = [(self._cell_text(r, cx), self._cell_text(r, cy))
                    for r in range(self.table.rowCount())]
            current = self.table.currentRow() + 1       # gcp_points is 1-based
            hit = nearest_gcp([p for p in gcp_points(rows) if p[0] != current],
                              point.x(), point.y(), radius)
        except Exception as e:
            print(f"[GCP] pick: {e}")
            return False
        if not hit:
            return False
        n, x, y = hit
        print(f"[GCP] {n} selected on the {'input' if on_input else 'reference'} "
              f"at ({x:.3f}, {y:.3f})")
        self.table.setCurrentCell(n - 1, 0)
        return True

    def row_for_pick(self, on_input, point, keep_row=False):
        """The row a press on a canvas marks, starting a new one if it should.

        -1 means nothing is to be marked (no row, and AUTO_ADD_ROWS is off). See
        pick_starts_new_row for the rule; the one thing measured here is
        whether an input press lands on the selected row's own mark, which is
        GCP_PICK_RADIUS_PX screen pixels -- the same reach a click on any other
        GCP has.
        """
        row = self.table.currentRow()
        if not AUTO_ADD_ROWS:
            return row
        has_row = row >= 0
        inp = self._row_point(row, 0) if has_row else None
        ref = self._row_point(row, 2) if has_row else None
        near = False
        if on_input and inp is not None:
            try:
                reach = self.canvas_left.mapUnitsPerPixel() * GCP_PICK_RADIUS_PX
                near = math.hypot(point.x() - inp.x(),
                                  point.y() - inp.y()) <= reach
            except Exception as e:
                print(f"[ROW] {e}")
        if pick_starts_new_row(on_input, has_row, inp is not None,
                               ref is not None, near, keep_row):
            return self._append_row(on_input)
        return row

    def _append_row(self, on_input=True):
        """Add an empty row at the end and make it the selected one.

        Selected with the table's signals blocked. Selecting a row normally
        snaps both canvases to it, and a new row is all zeros -- which would
        blank the reference canvas at the very moment it is about to be used.
        """
        r = self.table.rowCount()
        try:
            self.table.blockSignals(True)
            self.table.insertRow(r)
            for i in range(6):
                self.table.setItem(r, i, QTableWidgetItem("0.000"))
            self.table.setCurrentCell(r, 0)
        finally:
            self.table.blockSignals(False)
        try:
            self.table.scrollToItem(self.table.item(r, 0))
        except Exception:
            pass
        print(f"[ROW] {r + 1} started by a pick on the "
              f"{'input' if on_input else 'reference'}")
        return r

    def focus_canvas(self, is_left_map):
        """Give a canvas the keyboard as soon as the cursor is over it.

        The arrow-key nudge only reaches a canvas with focus, and focus
        otherwise stays where the last click was -- usually the table or a
        button -- so the keys moved the table's cell instead of the mark. A cell
        being typed into keeps it: taking focus away would commit a half-typed
        value.
        """
        if not CANVAS_FOCUS_ON_HOVER:
            return
        try:
            if self.table.state() == QTableWidget.EditingState:
                return
        except Exception:
            pass
        (self.canvas_left if is_left_map else self.canvas_right).setFocus()

    def clear_markers(self):
        for key, canvas in [("left", self.canvas_left), ("right", self.canvas_right)]:
            self._remove_markers(canvas, key)
        self.canvas_left.refresh()
        self.canvas_right.refresh()

    # ── ERROR & STATS ─────────────────────────────────────────────────────────
    def error_frame(self):
        """'ground' or 'grid' for this input (ERROR_FRAME, 'auto' resolved:
        grid for a projected input, ground for a geographic one)."""
        if ERROR_FRAME in ("ground", "grid"):
            return ERROR_FRAME
        return "grid" if getattr(self, "input_projected", False) is True else "ground"

    def pick_error(self, ix, iy, rx, ry):
        """(dx, dy) Ref - In for one pair of picks, in the ERROR_FRAME.

        "ground": true east/north metres on WGS84 from the two picks' lon/lat
        (ground_offset), whatever UTM zone or grid the scene and the reference
        are in. Falls back to the grid difference when either end cannot be
        put in lon/lat.
        """
        if self.error_frame() == "ground":
            a, b = self._to_lonlat(ix, iy), self._to_lonlat(rx, ry)
            if a and b:
                g = ground_offset(a, b)          # In - Ref, east/north at the reference
                if g is not None:
                    return (-g[0], -g[1])        # Ref - In (mission sign)
        return (rx - ix, ry - iy)

    def _ground_errors(self):
        """pick_error for every fully marked row: what the statistics use."""
        out = []
        for r in range(self.table.rowCount()):
            p, q = self._row_point(r, 0), self._row_point(r, 2)
            if p is not None and q is not None:
                out.append(self.pick_error(p.x(), p.y(), q.x(), q.y()))
        return out

    def calculate_error(self, row):
        """The row's error columns: Ref - In, in the ERROR_FRAME.

        Ground east/north metres by default (pick_error), so a scene whose
        swath spans several UTM zones is measured the same everywhere in it.
        A half-marked row keeps the plain grid difference; it is not a
        measurement and the statistics skip it.
        """
        try:
            self.table.blockSignals(True)
            ix = float(self.table.item(row, 0).text())
            iy = float(self.table.item(row, 1).text())
            rx = float(self.table.item(row, 2).text())
            ry = float(self.table.item(row, 3).text())
            if (ix or iy) and (rx or ry):
                dx, dy = self.pick_error(ix, iy, rx, ry)
            else:
                dx, dy = rx - ix, ry - iy
            self.table.setItem(row, 4, QTableWidgetItem(f"{dx:.3f}"))
            self.table.setItem(row, 5, QTableWidgetItem(f"{dy:.3f}"))
        except Exception:
            pass
        finally:
            self.table.blockSignals(False)
        if TRACE_PICKS:
            try:
                self.trace_row(row)
            except Exception as e:
                print(f"[TRACE] row {row + 1}: {e}")
        self.update_stats()

    def _native_pixel(self, lyr, x, y):
        """A working-CRS point in a layer's own CRS and (col, row) pixel."""
        try:
            p = QgsCoordinateTransform(self.proj_crs, lyr.crs(),
                                       QgsProject.instance()).transform(
                QgsPointXY(x, y))
            e = lyr.extent()
            col = (p.x() - e.xMinimum()) / (e.width() / lyr.width())
            line = (e.yMaximum() - p.y()) / (e.height() / lyr.height())
            return p.x(), p.y(), col, line, lyr.crs().authid()
        except Exception:
            return None

    def trace_row(self, row):
        """Print every step from a row's picks to its error, for checking.

        Each pick in the working CRS, in lon/lat, and in the CRS and pixel grid
        of the raster it was picked on, plus the grid and ground errors. The
        pixel positions can be checked outside QGIS (gdallocationinfo), so a
        surprising error can be pinned on the data, on the drawing, or on the
        arithmetic.
        """
        p, q = self._row_point(row, 0), self._row_point(row, 2)
        if p is None or q is None:
            return
        a, b = self._to_lonlat(p.x(), p.y()), self._to_lonlat(q.x(), q.y())
        print(f"[TRACE] row {row + 1}, working CRS {self.proj_crs.authid()}")
        for name, pt, ll, lyr in (
                ("in ", p, a, (self.canvas_left.layers() or [None])[0]),
                ("ref", q, b, self.current_ref_layer)):
            line = f"[TRACE]   {name} grid ({pt.x():.2f}, {pt.y():.2f})"
            if ll:
                line += f"  lon/lat ({ll[0]:.7f}, {ll[1]:.7f})"
            nat = self._native_pixel(lyr, pt.x(), pt.y()) if lyr else None
            if nat:
                line += (f"  {nat[4]} ({nat[0]:.7f}, {nat[1]:.7f})"
                         f"  pixel col {nat[2]:.1f} line {nat[3]:.1f}"
                         f"  [{os.path.basename(self._ref_source(lyr))}]")
            print(line)
        gx, gy = q.x() - p.x(), q.y() - p.y()            # Ref - In
        print(f"[TRACE]   grid error   dx {gx:.1f} dy {gy:.1f} "
              f"|{math.hypot(gx, gy):.1f}| m")
        g = ground_offset(a, b) if a and b else None
        g = (-g[0], -g[1]) if g else None                 # Ref - In
        if g:
            print(f"[TRACE]   ground error dE {g[0]:.1f} dN {g[1]:.1f} "
                  f"|{math.hypot(*g):.1f}| m")

    def update_stats(self):
        # Fully marked rows only. Reading the error columns instead counted a
        # half-marked row too: one with only its input "erred" by its whole
        # coordinate, and an empty row added a perfect 0 -- and with rows now
        # started by marking, the row being measured is half-marked most of
        # the time.
        errs = self._ground_errors()
        stats = accuracy_stats([e[0] for e in errs], [e[1] for e in errs])
        self.lbl_rmse_x.setText(f"RMSE X:  {stats['rmse_x']:.3f} m")
        self.lbl_rmse_y.setText(f"RMSE Y:  {stats['rmse_y']:.3f} m")
        # A CE90 on plainly elliptical errors is still worth showing -- it is
        # the right order of magnitude -- but not worth showing unqualified.
        caveat = ("" if stats["circular"] or CE90_METHOD == "empirical"
                  else "  (axes uneven)")
        self.lbl_ce90.setText(f"CE90:    {stats['ce90']:.3f} m{caveat}")
        self.refresh_gcp_overlay()

    # ── CSV ───────────────────────────────────────────────────────────────────
    def load_csv_smart(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open QC CSV", "", "CSV Files (*.csv)")
        if not path:
            return
        self.table.setRowCount(0)
        self._clear_gcp_overlay()
        # One row at a time would rebuild the whole overlay per row, on top of
        # the per-row statistics pass; a long CSV is exactly where that bites.
        self._bulk_table_edit = True
        mapping = {
            "ix": ["In X", "In_X", "x1-map"],
            "iy": ["In Y", "In_Y", "y1-map"],
            "rx": ["Ref X", "Ref_X", "x2-map"],
            "ry": ["Ref Y", "Ref_Y", "y2-map"],
        }
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                for row_data in csv.DictReader(f):
                    r = self.table.rowCount()
                    try:
                        self.table.blockSignals(True)
                        self.table.insertRow(r)
                        for i, key in enumerate(["ix", "iy", "rx", "ry"]):
                            val = next(
                                (row_data[k] for k in mapping[key] if k in row_data),
                                "0.000"
                            )
                            self.table.setItem(r, i, QTableWidgetItem(val))
                    finally:
                        self.table.blockSignals(False)
                    self.calculate_error(r)
        finally:
            # whatever the file turned out to be, the overlay comes back on:
            # leaving this set would silently kill it for the rest of the session
            self._bulk_table_edit = False
        self.update_stats()

    # ── SHAPEFILE EXPORT ──────────────────────────────────────────────────────
    def export_rows(self):
        """Every fully marked row as an export record, in table order.

        A row needs both a pick and its reference to describe an error, so rows
        with either side unset are skipped rather than exported as an offset
        from the origin.
        """
        rows = []
        for r in range(self.table.rowCount()):
            try:
                ix = float(self.table.item(r, 0).text())
                iy = float(self.table.item(r, 1).text())
                rx = float(self.table.item(r, 2).text())
                ry = float(self.table.item(r, 3).text())
            except (AttributeError, ValueError):
                continue
            if (ix == 0.0 and iy == 0.0) or (rx == 0.0 and ry == 0.0):
                continue
            rows.append(quiver_row(r + 1, ix, iy, rx, ry,
                                   self._to_lonlat(ix, iy),
                                   self._to_lonlat(rx, ry),
                                   err=self.pick_error(ix, iy, rx, ry)))
        return rows

    def _to_lonlat(self, x, y):
        try:
            p = self.transform_proj_to_wgs.transform(QgsPointXY(x, y))
            return (p.x(), p.y())
        except Exception:
            return None

    def save_shapefile(self, path=None):
        """Write the marked rows as a point layer, one point per pick.

        Points sit at the input position -- where the feature was measured --
        carrying the error as dx/dy plus its magnitude and bearing, so the same
        file serves a scaled quiver in QGIS and quiver.py's lat/lon columns. Two
        scenes over one area export to two files and overlay directly.
        """
        rows = self.export_rows()
        if not rows:
            QMessageBox.warning(
                self, "Export SHP",
                "No fully marked rows. A row needs both an input and a "
                "reference pick before it describes an error.")
            return
        if path is None:
            path = self._export_target("shp", "Export SHP")
        if not path:
            return

        fields = QgsFields()
        types = {"int": QVariant.Int, "double": QVariant.Double}
        for name, kind in SHP_FIELDS:
            fields.append(QgsField(name, types[kind]))

        out_crs, lonlat, why = self._export_crs()
        if why:
            print(f"[EXPORT] writing lon/lat in EPSG:4326 because {why}")

        try:
            written, skipped = self._write_points(path, fields, rows,
                                                  out_crs, lonlat)
        except Exception as e:
            QMessageBox.critical(self, "Export SHP", f"Could not write:\n{e}")
            return
        if written is None:
            return

        # Reading the '.prj' back is the only way to know one was written: the
        # writer decides that, and a shapefile without it opens as 'unknown',
        # drawn in the project CRS -- metres read as degrees, points nowhere
        # near the scene. Cheaper to re-export than to hand that out.
        if not lonlat and not self._prj_ok(path):
            why = ("the writer produced no usable '.prj' for "
                   f"{out_crs.authid() or out_crs.description() or 'it'}, so "
                   "the file would have opened as 'unknown'")
            print(f"[EXPORT] re-exporting in lon/lat because {why}")
            out_crs, lonlat = self.wgs84_crs, True
            try:
                written, skipped = self._write_points(path, fields, rows,
                                                      out_crs, lonlat)
            except Exception as e:
                QMessageBox.critical(self, "Export SHP",
                                     f"Could not write:\n{e}")
                return
            if written is None:
                return

        crs = out_crs.authid() or out_crs.description()
        stats_file = self.write_stats(path)
        note = ""
        if stats_file:
            note += f"\nStatistics: {os.path.basename(stats_file)}"
        if why:
            note += f"\nGeometry is lon/lat because {why}."
        if skipped:
            note += (f"\n{skipped} row(s) skipped: their position could not be "
                     f"converted to lon/lat.")
        print(f"[EXPORT] {written} point(s) -> {path} [{crs}]"
              + (f"; {skipped} skipped" if skipped else ""))
        QMessageBox.information(
            self, "Export SHP",
            f"{written} point(s) written to\n{path}\n\nCRS: {crs}\n"
            f"Fields: {', '.join(n for n, _ in SHP_FIELDS)}\n\n"
            f"dx/dy/mag are metres on the working grid, not lengths in this "
            f"CRS -- size a quiver marker in millimetres, not map units."
            + note)

    def _write_points(self, path, fields, rows, crs, lonlat):
        """Every row as a point; (written, skipped), or (None, 0) with no writer.

        lonlat picks which pair of columns the geometry comes from: the same
        picks either way, one pair on the working grid and one in degrees.
        """
        # A '.prj' left over from an earlier export would answer for this one,
        # so it goes before the write rather than after it. Everything else
        # under this stem is about to be overwritten anyway.
        try:
            os.remove(os.path.splitext(path)[0] + ".prj")
        except OSError:
            pass
        writer = self._make_writer(path, fields, crs)
        if writer is None:
            return None, 0
        written, skipped = 0, 0
        try:
            for row in rows:
                if lonlat:
                    lon, lat = row.get("in_lon"), row.get("in_lat")
                    if lon is None or lat is None:
                        skipped += 1
                        continue
                    pt = QgsPointXY(lon, lat)
                else:
                    pt = QgsPointXY(row["in_x"], row["in_y"])
                feat = QgsFeature(fields)
                feat.setGeometry(QgsGeometry.fromPointXY(pt))
                feat.setAttributes([row[name] for name, _ in SHP_FIELDS])
                writer.addFeature(feat)
                written += 1
        finally:
            del writer          # flushes and closes the .shp/.dbf/.shx/.prj
        return written, skipped

    def _prj_ok(self, path):
        """True when the '.prj' beside the shapefile just written names a CRS."""
        prj = os.path.splitext(path)[0] + ".prj"
        try:
            with open(prj, "r", encoding="utf-8", errors="replace") as f:
                return prj_is_usable(f.read())
        except OSError:
            return False

    def _export_crs(self):
        """(crs, write lon/lat?, why) for the shapefile geometry.

        See export_crs_choice for why a CRS QGIS can draw is not always one it
        can write a '.prj' from.
        """
        crs = self.proj_crs
        try:
            valid, authid = crs.isValid(), crs.authid()
        except Exception as e:
            return self.wgs84_crs, True, f"the working CRS could not be read ({e})"
        lonlat, why = export_crs_choice(SHP_EXPORT_CRS, bool(valid), authid)
        return (self.wgs84_crs if lonlat else crs), lonlat, why

    def _make_writer(self, path, fields, crs=None):
        """QgsVectorFileWriter across the versions that changed its API."""
        if crs is None:
            crs = self.proj_crs
        options = None
        try:
            options = QgsVectorFileWriter.SaveVectorOptions()
            options.driverName = "ESRI Shapefile"
            options.fileEncoding = "UTF-8"
        except Exception:
            options = None
        if options is not None:
            for factory in ("create", "createWriter"):
                make = getattr(QgsVectorFileWriter, factory, None)
                if make is None:
                    continue
                try:
                    return make(path, fields, QgsWkbTypes.Point, crs,
                                QgsProject.instance().transformContext(),
                                options)
                except Exception:
                    continue
        try:
            return QgsVectorFileWriter(path, "UTF-8", fields, QgsWkbTypes.Point,
                                       crs, "ESRI Shapefile")
        except Exception as e:
            QMessageBox.critical(self, "Export SHP",
                                 f"No usable shapefile writer:\n{e}")
            return None

    def _lonlat_for(self, sx, sy):
        """lon/lat for a pair of table cells, or None if they are not a position."""
        try:
            x, y = float(sx), float(sy)
        except (TypeError, ValueError):
            return None
        if x == 0.0 and y == 0.0:
            return None
        return self._to_lonlat(x, y)

    def save_csv(self, path=None):
        """Export the table, with each end also in lon/lat.

        The map coordinates are in the working CRS, which is whatever the input
        raster carries: UTM for a NISAR scene, Lambert Conformal Conic for a
        national grid, a derived zone for a geographic input. lon/lat is the one
        pair of columns that means the same thing whichever it is, so the file
        can be read, plotted or joined against a survey without first knowing
        which grid the picks were measured on.
        """
        if path is None:
            path = self._export_target("csv", "Export CSV")
        if not path:
            return
        crs = self.proj_crs.authid() or self.proj_crs.description()
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["In_X", "In_Y", "Ref_X", "Ref_Y", "DX_Err", "DY_Err",
                        "Row", "In_Lon", "In_Lat", "Ref_Lon", "Ref_Lat"])
            for r in range(self.table.rowCount()):
                cells = [self._cell_text(r, c) or "0.000" for c in range(6)]
                w.writerow(csv_record(
                    r + 1, cells,
                    self._lonlat_for(cells[0], cells[1]),
                    self._lonlat_for(cells[2], cells[3])))
        print(f"[CSV] {self.table.rowCount()} row(s) -> {os.path.basename(path)}; "
              f"map coordinates in {crs}, lon/lat in EPSG:4326")
        self.write_stats(path)

    def _saved_output_folder(self):
        try:
            saved = self._settings().value("export_folder", "")
        except Exception:
            return None
        return saved if isinstance(saved, str) and os.path.isdir(saved) else None

    def choose_output_folder(self):
        """Ask for the export folder and keep it until changed. Returns it or None."""
        start = self._saved_output_folder() or (
            os.path.dirname(os.path.abspath(self.input_path)) if self.input_path else "")
        folder = QFileDialog.getExistingDirectory(
            self, "Output folder for Export CSV / SHP", start)
        if not folder:
            return None
        try:
            self._settings().setValue("export_folder", folder)
        except Exception as e:
            print(f"[EXPORT] could not remember the folder: {e}")
        try:
            self.btn_out_folder.setToolTip(f"Exports go to:\n{folder}\n(click to change)")
        except Exception:
            pass
        print(f"[EXPORT] output folder: {folder}")
        return folder

    def _export_target(self, kind, title):
        targets = self._export_targets((kind,), title)
        return targets[kind] if targets else None

    def export_all(self):
        """One button for every export: CSV, shapefile and statistics.

        Asks before replacing once, for all the files together, then writes
        each without asking again. With no fully marked row there is nothing
        to export.
        """
        if not self.export_rows():
            QMessageBox.warning(
                self, "Export",
                "No fully marked rows. A row needs both an input and a "
                "reference pick before it describes an error.")
            return
        targets = self._export_targets(("csv", "shp", "plots"), "Export")
        if not targets:
            return
        # each step on its own: one failing (a locked shapefile, a missing
        # library) must not stop the others -- the plot came last and was the
        # one silently lost
        for label, step in (("CSV", lambda: self.save_csv(path=targets["csv"])),
                            ("shapefile", lambda: self.save_shapefile(path=targets["shp"]))):
            try:
                step()
            except Exception as e:
                import traceback
                traceback.print_exc()
                QMessageBox.warning(self, "Export", f"{label} failed:\n{e}")
        png = self.write_vector_plot(targets["plots"])
        if png:
            try:
                self.statusBar().showMessage(f"Look-vector plot: {png}", 15000)
            except Exception:
                pass

    def _export_targets(self, kinds, title):
        """{kind: path} for each kind (and 'stats') in the output folder, or None.

        The folder is the remembered one -- asked only the first time, or via
        the Output Folder button.

        The name is not asked for: it comes from the input scene, so every
        run on a scene lands under the same recognisable name. Because that
        name is fixed, an existing file is not replaced without a yes.
        """
        folder = self._saved_output_folder() or self.choose_output_folder()
        if not folder:
            return None
        # named after the scene, not the COG made from it: <tif>_b3-2-1_cog
        # would otherwise leak into every export name
        targets = export_paths(folder, self.input_source or self.input_path,
                               self.input_naming, band_tag(self.evaluated_bands()))
        wanted = list(kinds) + ["stats"]
        for k in wanted:
            os.makedirs(os.path.dirname(targets[k]), exist_ok=True)
        clash = [targets[k] for k in wanted if os.path.exists(targets[k])]
        if clash:
            answer = QMessageBox.question(
                self, title,
                "Replace the existing file(s)?\n\n"
                + "\n".join(os.path.basename(p) for p in clash),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return None
        return {k: targets[k] for k in wanted}

    def _canvas_background(self, max_px=2000):
        """(rgba array, (E0, E1, N0, N1)) of the WHOLE input scene rendered as
        the input canvas draws it -- the bands and stretch on screen -- in the
        working CRS, about max_px on its long side; or None.

        Rendered off-screen with the canvas's layer and CRS, so the visible
        view is not disturbed and the plot sees exactly what was marked on."""
        lyr = getattr(self, "input_tif_layer", None)
        if lyr is None or not lyr.isValid():
            return None
        try:
            from qgis.core import QgsMapSettings, QgsMapRendererSequentialJob
            from PyQt5.QtCore import QSize
            from PyQt5.QtGui import QImage
            e = self._extent_in_input_canvas(lyr)
            k = max(e.width(), e.height()) / float(max_px)
            w, h = max(1, int(e.width() / k)), max(1, int(e.height() / k))
            ms = QgsMapSettings()
            ms.setLayers([lyr])
            ms.setDestinationCrs(self.proj_crs)
            ms.setOutputSize(QSize(w, h))
            ms.setExtent(e)
            ms.setBackgroundColor(QColor(0, 0, 0, 0))
            job = QgsMapRendererSequentialJob(ms)
            job.start()
            job.waitForFinished()
            img = job.renderedImage().convertToFormat(QImage.Format_RGBA8888)
            iw, ih = img.width(), img.height()
            ptr = img.constBits()
            ptr.setsize(getattr(img, "sizeInBytes", img.byteCount)())
            a = np.frombuffer(ptr, np.uint8).reshape(ih, img.bytesPerLine())
            a = a[:, :iw * 4].reshape(ih, iw, 4).copy()
            v = ms.visibleExtent()          # the canvas fits the extent to w x h
            return a, (v.xMinimum(), v.xMaximum(), v.yMinimum(), v.yMaximum())
        except Exception as e:
            print(f"[VECTORS] canvas render failed ({e}); reading the raster")
            return None

    def _scene_background(self, max_px=1500):
        """(rgb array, (E0, E1, N0, N1)) of the input warped into the working
        CRS at about max_px on its long side, or None. GDAL only (QGIS ships
        it); the COG's overviews make this a quick read."""
        lyr = getattr(self, "input_tif_layer", None)
        if lyr is None or not lyr.isValid():
            return None
        try:
            import numpy as np
            from osgeo import gdal
            src = gdal.Open(lyr.source())
            w, h = src.RasterXSize, src.RasterYSize
            k = max(1.0, max(w, h) / float(max_px))
            ds = gdal.Warp("", src, format="MEM", dstSRS=self.proj_crs.toWkt(),
                           width=max(1, int(w / k)), height=max(1, int(h / k)),
                           resampleAlg="average", dstAlpha=False)
            a = ds.GetRasterBand(1).ReadAsArray().astype("float32")
            nod = ds.GetRasterBand(1).GetNoDataValue()
            gt = ds.GetGeoTransform()
            ext = (gt[0], gt[0] + gt[1] * ds.RasterXSize,
                   gt[3] + gt[5] * ds.RasterYSize, gt[3])
            valid = np.isfinite(a) & (a != 0)
            if nod is not None:
                valid &= a != nod
            if not valid.any():
                return None
            lo, hi = np.percentile(a[valid], [2, 98])
            g = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
            return np.dstack([g, g, g, valid.astype("float32")]), ext
        except Exception as e:
            print(f"[VECTORS] no background: {e}")
            return None

    def write_vector_plot(self, png):
        """_write_vector_plot, never raising: a failure is printed with its
        traceback and shown, so a missing plot is never silent."""
        try:
            out = self._write_vector_plot(png)
        except Exception as e:
            out, err = None, e
            import traceback
            traceback.print_exc()
        else:
            err = getattr(self, "_vector_plot_error", None)
        if out is None and err is not None:
            hint = ("\n\nmatplotlib is missing from this QGIS's Python: "
                    "install it (OSGeo4W Setup -> python3-matplotlib)."
                    if isinstance(err, ImportError) else "")
            QMessageBox.warning(self, "Look-vector plot",
                                f"The plot was not written:\n{err}{hint}")
        return out

    def _write_vector_plot(self, png):
        """The look-vector plot of the marked rows (plot_look_vectors) to png.

        Over the input scene as the input canvas renders it (bands and
        stretch on screen; a GDAL read if that fails), in the working CRS, titled Satellite - Sensor -
        Session - Strip from the product metadata beside the input. A plot
        that cannot be drawn (no matplotlib) is reported and skipped; the CSV,
        shapefile and statistics are already written."""
        self._vector_plot_error = None
        rows = self.export_rows()
        if not rows:
            return None
        extent = None
        lyr = getattr(self, "input_tif_layer", None)
        try:
            if lyr is not None and lyr.isValid():
                e = self._extent_in_input_canvas(lyr)
                extent = (e.xMinimum(), e.xMaximum(), e.yMinimum(), e.yMaximum())
        except Exception:
            extent = None
        src = self.input_source or self.input_path
        corners = prod_corners(src)
        if corners:                  # the product's own corners, as the matcher
            try:
                pts = [self.transform_wgs_to_proj.transform(QgsPointXY(lo, la))
                       for lo, la in corners]
                cext = (min(p.x() for p in pts), max(p.x() for p in pts),
                        min(p.y() for p in pts), max(p.y() for p in pts))
                if extent is None or extents_overlap(cext, extent, 0.5):
                    extent = cext
                else:
                    print("[VECTORS] the metadata corners do not match the scene "
                          "on screen; using the scene's own extent")
            except Exception:
                pass

        def to_ll(x, y):
            p = self.transform_proj_to_wgs.transform(QgsPointXY(x, y))
            return p.x(), p.y()

        def to_xy(lon, lat):
            p = self.transform_wgs_to_proj.transform(QgsPointXY(lon, lat))
            return p.x(), p.y()
        try:
            os.makedirs(os.path.dirname(png), exist_ok=True)
            title = scene_title(src)
            print(f"[VECTORS] title '{title}' from "
                  f"{', '.join(os.path.basename(m) for m in input_meta_files(src)) or 'the file name'}")
            plot_look_vectors(
                rows, png, title,
                error_summary(self._ground_errors()), extent,
                self._canvas_background() or self._scene_background(),
                to_ll, to_xy)
            print(f"[VECTORS] look-vector plot -> {png}")
            return png
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[VECTORS] plot skipped: {e}")
            self._vector_plot_error = e
            return None

    def write_stats(self, export_path):
        """Write <name>_stats.csv beside an export. Returns its path, or None."""
        if not EXPORT_STATS:
            return None
        out = stats_path_for(export_path)
        summary = error_summary(self._ground_errors())
        try:
            crs = self.proj_crs.authid() or self.proj_crs.description()
        except Exception:
            crs = ""
        try:
            with open(out, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["Statistic", "Value", "Unit", "Note"])
                for row in stats_rows(summary):
                    w.writerow(row)
                fr = self.error_frame()
                w.writerow(["error_frame", fr, "",
                            "ground: dx east, dy north, metres on WGS84"
                            if fr == "ground" else
                            "grid: easting / northing metres on the input's own CRS"])
                w.writerow(["working_crs", crs, "", "the grid the picks are stored in"])
                w.writerow(["band", band_tag(self.evaluated_bands()), "",
                            "scene band(s) on screen when exported"])
                w.writerow(["source", os.path.basename(export_path), "", ""])
        except OSError as e:
            QMessageBox.warning(self, "Statistics",
                                f"Could not write {out}:\n{e}")
            return None
        print(f"[STATS] n={summary['n']}"
              + (f", CE90 {summary['ce90']:.3f} m" if summary["n"] else "")
              + f" -> {os.path.basename(out)}")
        return out

    def add_manual_row(self):
        r = self.table.rowCount()
        try:
            self.table.blockSignals(True)
            self.table.insertRow(r)
            for i in range(6):
                self.table.setItem(r, i, QTableWidgetItem("0.000"))
        finally:
            self.table.blockSignals(False)
        self.table.setCurrentCell(r, 0)
        self.update_stats()

    def delete_row(self):
        """Remove the selected rows; the views stay where they are.

        Removing a row moves the selection to a neighbouring one, which used to
        fire sync_view_to_row and jump both canvases to that row's point. The
        selection is cleared with signals blocked instead.
        """
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        try:
            self.table.blockSignals(True)
            for row in rows:
                self.table.removeRow(row)
            self.table.clearSelection()
        finally:
            self.table.blockSignals(False)
        self.update_stats()

    def clear_rows(self):
        """Empty the table, after asking.

        Delete Row takes the selected rows; this takes every one, and every
        measurement with it, so it asks -- with No as the default -- and says
        how many of the rows are fully marked, which is what an export would
        have kept.
        """
        n = self.table.rowCount()
        if n == 0:
            return
        marked = len(self._measured_errors())
        answer = QMessageBox.question(
            self, "Clear Rows",
            f"Remove all {n} row(s)? {marked} of them are fully marked.\n\n"
            f"This cannot be undone -- export first if you need them.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        self.table.setRowCount(0)
        self.clear_markers()
        self.update_stats()
        print(f"[TABLE] cleared {n} row(s), {marked} fully marked")

    # ── TIF LOADING & INIT ────────────────────────────────────────────────────
    def load_input_folder(self):
        """Input from a scene folder: pick the ITD/GTD tif, choose bands, COG it.

        The folder holds many rasters; only the one named *GTD_*_1.tif or *ITD_*_1.tif
        is the scene (asked which when both are there). The chosen bands are
        written to a COG beside it -- reused when one for the same bands is
        already there and newer than its source -- and that is what loads.
        """
        start = ""
        try:
            saved = self._settings().value("input_folder", "")
            if isinstance(saved, str) and os.path.isdir(saved):
                start = os.path.dirname(saved)
        except Exception:
            pass
        folder = QFileDialog.getExistingDirectory(
            self, "Select the input scene folder", start)
        if not folder:
            return
        try:
            self._settings().setValue("input_folder", folder)
        except Exception:
            pass
        found = pick_scene_tifs(os.listdir(folder))
        if not found:
            QMessageBox.warning(
                self, "Load Input",
                f"No *GTD_*_1.tif or *ITD_*_1.tif in\n{folder}")
            return
        name = found[0]
        if len(found) > 1:
            name, ok = QInputDialog.getItem(
                self, "Load Input", "Which scene raster?", found, 0, False)
            if not ok:
                return
        self._load_as_cog(os.path.join(folder, name), naming="folder")

    def _load_as_cog(self, src, naming):
        """Choose bands, build (or reuse) their COG beside src, and load it.

        Shared by Load Input Folder and Load Input TIF: the only difference
        between them is how src is found and what the exports are named after.
        A COG for the same bands that is newer than src is reused.
        """
        bands = self._ask_bands(src)
        if not bands:
            return
        cog = cog_path_for(src, bands, self._cog_folder())
        if os.path.exists(cog) and os.path.getmtime(cog) >= os.path.getmtime(src):
            print(f"[COG] reusing {os.path.basename(cog)}")
        elif not self._build_cog_with_progress(src, cog, bands):
            QMessageBox.critical(self, "Load Input",
                                 f"Could not build the COG for\n{src}\n"
                                 f"(see the Python console)")
            return
        try:
            with open(cog + ".source.txt", "w", encoding="utf-8") as f:
                f.write(src)
        except OSError:
            pass
        self.load_input_path(cog, source=src, naming=naming)

    def _ask_band_mode(self, src, n, saved):
        """('auto' | 'manual' | 'last', count) for this COG, or None if cancelled.

        'last' reuses the previous manual choice for this band count (offered
        only when there is one), with its own count.

        How many bands: 1 (a grey COG -- one band evaluated at a time) or 3
        (a colour composite). Automatic then takes the best 1 or 3 by band
        quality (detail above noise, sharpness, striping -- it cannot see
        misregistration between bands). Manual opens 1 or 3 drop-downs, each
        band listed with its quality, preselected with the best ones.
        """
        try:
            last_n = int(self._settings().value(COG_COUNT_KEY, 1) or 1)
        except Exception:
            last_n = 1
        dlg = QDialog(self)
        dlg.setWindowTitle("COG bands")
        lay = QVBoxLayout(dlg)
        last = (f"\nLast manual choice for {n}-band products: "
                f"{'-'.join(map(str, saved))}" if saved else "")
        lay.addWidget(QLabel(f"{os.path.basename(src)} has {n} bands.{last}"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Bands in the COG:"))
        count = QComboBox()
        count.addItems(["1 (grey, one band at a time)", "3 (colour composite)"])
        count.setCurrentIndex(1 if last_n == 3 else 0)
        row.addWidget(count)
        lay.addLayout(row)
        bb = QDialogButtonBox()
        b_auto = bb.addButton("Automatic (best by quality)", QDialogButtonBox.AcceptRole)
        b_man = bb.addButton("Manual...", QDialogButtonBox.AcceptRole)
        b_last = None
        if saved:
            # one click to reuse the previous manual choice; it carries its own
            # band count, so the 1-or-3 box does not apply to it
            b_last = bb.addButton(f"Last manual ({'-'.join(map(str, saved))})",
                                  QDialogButtonBox.AcceptRole)
        bb.addButton(QDialogButtonBox.Cancel)
        hit = {}
        bb.clicked.connect(lambda b: hit.setdefault("b", b))
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec_() != QDialog.Accepted:
            return None
        k = 3 if count.currentIndex() == 1 else 1
        try:
            self._settings().setValue(COG_COUNT_KEY, k)
        except Exception:
            pass
        if hit.get("b") is b_auto:
            return ("auto", k)
        if hit.get("b") is b_man:
            return ("manual", k)
        if b_last is not None and hit.get("b") is b_last:
            return ("last", len(saved))
        return None

    def _band_scores(self, src, n):
        """band_quality rows for src, or [] when it cannot be scored."""
        if not AUTO_PICK_BANDS or n < 2:
            return []
        try:
            use, sensor = usable_bands(n)
            if sensor:
                wl = band_wavelengths(n)
                print(f"[COG] {sensor}: {n} bands {wl[0]:.0f}-{wl[-1]:.0f} nm; "
                      f"{n - len(use)} in absorption / edge windows left out, "
                      f"{len(use)} scored")
            rows = band_quality(src, bands=use if sensor else None)
            if sensor:
                for r in rows:
                    r["wavelength_nm"] = round(wl[r["band"] - 1], 1)
            top = sorted(rows, key=lambda r: -r["score"])[:5]
            print("[COG] band quality, best first: " + ", ".join(
                f"{r['band']}" + (f" [{r['wavelength_nm']:.0f} nm]" if "wavelength_nm" in r else "")
                + f" ({r['score']:.1f}, {r['detail_db']:+.1f} dB, "
                f"banding {r.get('banding_pct', 0):.1f}%)"
                for r in top))
            return rows
        except Exception as e:
            print(f"[COG] band quality failed: {e}")
            return []

    def _ask_bands(self, src):
        """The bands for the COG, as 1-based scene bands, or None.

        One drop-down per channel, not a checkbox per band: a hyperspectral
        scene has 150+ bands, and ticking them all built a COG of the whole
        cube. With ALWAYS_ASK_BANDS a popup first asks Automatic or Manual and
        1 or 3 bands (_ask_band_mode).

        Remembered per product type -- keyed by the band count, which is what
        tells a 150-band hyperspectral product from a 4-band multispectral one.
        With ALWAYS_ASK_BANDS off it is reused without asking; Shift asks.
        """
        try:
            names = raster_band_names(src)
        except Exception as e:
            QMessageBox.critical(self, "Load Input", f"Cannot read\n{src}\n{e}")
            return None
        n = len(names)
        if n == 1:
            return [1]
        key = band_choice_key(n)
        saved = None
        try:
            saved = parse_band_choice(self._settings().value(key, ""), n)
        except Exception:
            pass
        shift = False
        try:
            shift = bool(QApplication.keyboardModifiers() & Qt.ShiftModifier)
        except Exception:
            pass
        k = 3
        scores = None
        if ALWAYS_ASK_BANDS:
            asked = self._ask_band_mode(src, n, saved)
            if asked is None:
                return None
            mode, k = asked
            if mode == "last" and saved:
                print(f"[COG] bands {saved}: the last manual choice for "
                      f"{n}-band products")
                return saved
            if mode == "auto":
                # quality is computed for Automatic only: Manual is a plain
                # choice and must open at once, even on a 256-band cube
                scores = self._band_scores(src, n)
                best = quality_pick(scores, k) or default_rgb(n)[:k]
                print(f"[COG] {k} band(s) {best} picked automatically from {n}")
                return best
            shift = True
            if saved and (len(saved) == 1) != (k == 1):
                saved = None     # a 3-band choice does not preselect a 1-band COG
        auto = None
        if not ALWAYS_ASK_BANDS and AUTO_PICK_BANDS and n > 3 and (shift or not saved):
            try:
                auto = auto_rgb(src)
            except Exception as e:
                print(f"[COG] automatic band pick failed: {e}")
        if auto and not shift:
            print(f"[COG] bands {auto} picked automatically (band quality, as "
                  f"the matcher) from {n}; Shift+Load Input Folder to choose")
            return auto
        if saved and not shift:
            print(f"[COG] bands {saved} remembered for {n}-band products "
                  f"(Shift+Load Input Folder to choose again)")
            return saved

        if ALWAYS_ASK_BANDS:
            default = saved or default_rgb(n)[:k]
        else:
            default = auto or saved or default_rgb(n)
        labels = quality_labels(names, scores)
        dlg = QDialog(self)
        dlg.setWindowTitle(f"COG bands -- {os.path.basename(src)} ({n} bands)")
        lay = QVBoxLayout(dlg)
        if scores:
            lay.addWidget(QLabel("Quality: score (0-100) and detail above noise "
                                 "(dB) -- higher is cleaner"))
        channels = ("Band",) if k == 1 else ("Red", "Green", "Blue")
        combos = []
        for ch, label in enumerate(channels):
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{label}:"))
            cb = QComboBox()
            if ch:
                cb.addItem("(none)")
            cb.addItems(labels)
            want = default[ch] if ch < len(default) else None
            cb.setCurrentIndex((want - 1 + (1 if ch else 0)) if want else 0)
            row.addWidget(cb)
            lay.addLayout(row)
            combos.append(cb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec_() != QDialog.Accepted:
            return None
        bands = [combos[0].currentIndex() + 1]
        for cb in combos[1:]:
            if cb.currentIndex() > 0:
                bands.append(cb.currentIndex())
        try:
            self._settings().setValue(key, ",".join(map(str, bands)))
        except Exception:
            pass
        return bands

    def _build_cog_with_progress(self, src, dst, bands):
        dlg = QProgressDialog(f"Building {os.path.basename(dst)}", "Cancel",
                              0, 100, self)
        dlg.setWindowTitle("COG")
        dlg.setMinimumDuration(0)

        def progress(frac):
            dlg.setValue(int(frac * 100))
            QApplication.processEvents()
            return not dlg.wasCanceled()

        print(f"[COG] {os.path.basename(src)} bands {bands} -> {os.path.basename(dst)}")
        ok = build_cog(src, dst, bands, progress)
        dlg.close()
        return ok

    def clear_input(self):
        """Unload the input raster, leaving RIVAL ready for a new one.

        Everything adopt_input_layer set from the scene goes with it -- layer,
        footprint, path, status-bar label -- and the reference dropdown is
        re-filtered without a footprint, so it no longer narrows to the old
        scene. The table is left alone: its rows are measurements, and losing
        them should take an explicit Clear Rows, not a side effect.
        """
        if self.input_tif_layer is not None:
            try:
                QgsProject.instance().removeMapLayer(self.input_tif_layer.id())
            except Exception as e:
                print(f"[INPUT] {e}")
        self.input_tif_layer = None
        self.input_ring = None
        self.input_path = None
        self.input_source = None
        self.input_naming = "folder"
        self.canvas_left.setLayers([])
        self.clear_markers()
        self.show_input_path(None)
        if self.ref_folder_path:
            self.filter_reference_tifs()
        print("[INPUT] cleared")

    def load_input_tif(self):
        """Load one chosen raster as the input, through a COG of its bands.

        The same band pick and COG build as Load Input Folder; the exports are
        named after this file rather than its folder, since a file picked by
        hand is usually named for what it is.
        """
        start = ""
        try:
            saved = self._settings().value("input_tif_dir", "")
            if isinstance(saved, str) and os.path.isdir(saved):
                start = saved
        except Exception:
            pass
        path, _ = QFileDialog.getOpenFileName(
            self, "Select the input TIF", start,
            "TIF (*.tif *.tiff *.TIF *.TIFF *.vrt)")
        if not path:
            return
        try:
            self._settings().setValue("input_tif_dir", os.path.dirname(path))
        except Exception:
            pass
        if os.path.splitext(path)[0].endswith(COG_SUFFIX):
            # already a COG this tool made: no COG of a COG
            # a COG opened directly: its scene (for meta, title, footprint)
            # is the one recorded when it was built
            self.load_input_path(path, source=cog_source_of(path), naming="file")
        else:
            self._load_as_cog(path, naming="file")

    def load_input_path(self, path, source=None, naming="folder"):
        """Load a raster as the input scene. source: the file it was made from."""
        lyr = QgsRasterLayer(path, "Input_TIF")
        if not lyr.isValid():
            QMessageBox.critical(self, "Load Input", f"QGIS cannot open\n{path}")
            return
        if self.input_tif_layer and self.input_tif_layer.isValid():
            QgsProject.instance().removeMapLayer(self.input_tif_layer.id())
        self.input_tif_layer = None
        QgsProject.instance().addMapLayer(lyr, False)
        self.adopt_input_layer(lyr, path, source=source, naming=naming)
        if self.ref_folder_path:
            self.filter_reference_tifs()

    def manual_load_tif(self, is_input):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select TIF", "", "TIF (*.tif *.tiff *.TIF *.TIFF *.vrt)"
        )
        if not path:
            return
        lyr = QgsRasterLayer(path, "Input_TIF" if is_input else "Reference_TIF")
        if not lyr.isValid():
            return
        if is_input:
            if self.input_tif_layer and self.input_tif_layer.isValid():
                QgsProject.instance().removeMapLayer(self.input_tif_layer.id())
            self.input_tif_layer = None
            QgsProject.instance().addMapLayer(lyr, False)
            self.adopt_input_layer(lyr, path)
            if self.ref_folder_path:
                self.filter_reference_tifs()
        else:
            self.cleanup_reference_layer()
            self._load_ref_layer(path)

    def show_input_path(self, path):
        """Name the input file in the status bar, bottom left, for the session.

        A permanent widget rather than showMessage, so a passing status message
        cannot wipe it -- the point is to always know which file is measured.
        """
        try:
            label = self.lbl_input_path
            if label is None:
                label = QLabel()
                label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                self.statusBar().addWidget(label, 1)
                self.lbl_input_path = label
            text = os.path.abspath(path) if path else "no input loaded"
            label.setText(f"Input: {text}")
            label.setToolTip(text)
        except Exception as e:
            print(f"[STATUS] {e}")

    def log_input_crs(self, layer):
        """Print the input's CRS as QGIS/GDAL read it -- PROJ string, datum,
        ellipsoid -- and warn about the case that shifts a scene by ~100 m
        with no error: a projected CRS (e.g. LCC) on a datum other than WGS84
        with no datum transformation (TOWGS84) given. ERDAS may apply its
        own shift there while QGIS applies none, or the other way round."""
        try:
            crs = layer.crs()
            proj = crs.toProj() if hasattr(crs, "toProj") else crs.toProj4()
            print(f"[CRS] input {crs.authid() or 'no EPSG code'}: {crs.description()}")
            print(f"[CRS]   proj: {proj}")
            low = proj.lower()
            wgs = ("+datum=wgs84" in low or "+ellps=wgs84" in low
                   or "+towgs84=0,0,0" in low)
            if not crs.isGeographic() and not wgs:
                print("[CRS]   WARNING: not on WGS84" + (
                    " and no +towgs84 -- the datum shift to the WGS84 reference is "
                    "unknown to QGIS; expect a constant offset of tens to hundreds "
                    "of metres (compare with ERDAS's datum setting)"
                    if "+towgs84" not in low else
                    f" -- datum shift applied from {proj[proj.lower().find('+towgs84'):].split()[0]}"))
        except Exception as e:
            print(f"[CRS] could not describe the input CRS: {e}")

    def adopt_input_layer(self, layer, path, source=None, naming="folder"):
        """Everything that has to happen once, however the input scene arrives.

        naming: what the exports are named after -- "file" for Load Input TIF,
        "folder" otherwise (see export_paths).

        The Load Input TIF button and the auto-connect of a layer already open
        in QGIS both end here, so the footprint cannot be read on one path and
        skipped on the other -- which is what made a scene loaded through the
        project fall back to its full extent, with no sign of it in the log.
        """
        self.show_input_path(path)
        self.log_input_crs(layer)
        try:
            self.input_projected = not layer.crs().isGeographic()
        except Exception:
            self.input_projected = False
        self.input_path = path
        self.input_source = source or path    # the scene a COG was made from
        self.input_naming = naming
        self.input_tif_layer = layer
        self.ensure_overviews(path)
        # the footprint sidecar sits beside the ORIGINAL scene and is named
        # for it; a COG made from it has another name
        self.input_ring = self._input_footprint_ring(source or path)
        if self.input_ring is None:
            print(f"[INPUT] no footprint for {os.path.basename(path)}; "
                  f"selecting references against its full extent")
        self.adopt_working_crs(self._working_crs_for(layer))
        self.canvas_left.setLayers([layer])
        self.canvas_left.setExtent(self._extent_in_input_canvas(layer))
        self.populate_band_picker(layer)
        self.canvas_left.refresh()

    def _working_crs_for(self, layer):
        """A metric CRS to measure this scene in.

        A projected input CRS is simply adopted. A geographic one cannot be --
        the error columns are metres -- and the old behaviour was to leave the
        working CRS at whatever it already was, which for a first load is the
        hard-coded WORKING_CRS_DEFAULT. A WGS84 scene over the Gulf was
        therefore measured, and both canvases drawn, in UTM 44N over India: the
        rasters were placed thousands of kilometres outside the zone and neither
        canvas rendered anything, with no error raised anywhere. The UTM zone
        over the scene's own centre is used instead.
        """
        crs = layer.crs()
        if crs is not None and crs.isValid() and not crs.isGeographic():
            return crs
        name = crs.authid() if crs is not None else "no CRS"
        try:
            ext = layer.extent()
            lon = (ext.xMinimum() + ext.xMaximum()) / 2.0
            lat = (ext.yMinimum() + ext.yMaximum()) / 2.0
            code = utm_epsg_for(lon, lat)
            if code is None:
                print(f"[CRS] input is geographic ({name}) and its centre "
                      f"({lon:.3f}, {lat:.3f}) is outside the UTM band; keeping "
                      f"{self.proj_crs.authid()}, which is unlikely to be right")
                return None
            picked = QgsCoordinateReferenceSystem(f"EPSG:{code}")
            if not picked.isValid():
                return None
            print(f"[CRS] input is geographic ({name}); measuring in EPSG:{code}, "
                  f"the UTM zone over its centre ({lon:.3f}, {lat:.3f})")
            span = ext.xMaximum() - ext.xMinimum()
            if span > UTM_ZONE_WIDTH_DEG:
                print(f"[CRS]   note: the scene spans {span:.1f} deg of longitude, "
                      f"wider than one {UTM_ZONE_WIDTH_DEG:.0f} deg zone, so its "
                      f"edges sit outside EPSG:{code}")
            return picked
        except Exception as e:
            print(f"[CRS] could not derive a working CRS from the input: {e}")
            return None

    def auto_connect_layers(self):
        layers = QgsProject.instance().mapLayers().values()
        in_l  = [l for l in layers if "input" in l.name().lower()]
        ref_l = [l for l in layers if "ref"   in l.name().lower()]
        if in_l:
            self.adopt_input_layer(in_l[0], in_l[0].source())
        if ref_l:
            self.ensure_overviews(ref_l[0].source())
            self.current_ref_layer = ref_l[0]
            self.canvas_right.setLayers([ref_l[0]])
            self.canvas_right.setExtent(ref_l[0].extent())
            self.reset_normalization(ref_l[0])
            self.canvas_right.refresh()

    def init_map_tools(self):
        """Build one set of map tools per canvas, then activate the current one."""
        self._apply_canvas_crs()
        self.map_tools = {
            TOOL_MARK: (DragMapTool(self.canvas_left, self, True),
                        DragMapTool(self.canvas_right, self, False)),
            TOOL_PAN: (QgsMapToolPan(self.canvas_left),
                       QgsMapToolPan(self.canvas_right)),
            TOOL_ZOOM_IN: (QgsMapToolZoom(self.canvas_left, False),
                           QgsMapToolZoom(self.canvas_right, False)),
            TOOL_ZOOM_OUT: (QgsMapToolZoom(self.canvas_left, True),
                            QgsMapToolZoom(self.canvas_right, True)),
        }
        # kept for the marking paths, which reach for these by name
        self.tool_left, self.tool_right = self.map_tools[TOOL_MARK]
        self.nudge_filters = (ArrowNudgeFilter(self, True),
                              ArrowNudgeFilter(self, False))
        self.canvas_left.installEventFilter(self.nudge_filters[0])
        self.canvas_right.installEventFilter(self.nudge_filters[1])
        self.apply_map_tool()

    # ── ARROW-KEY NUDGE ───────────────────────────────────────────────────────
    def _pixel_step(self, is_left_map, pt):
        """One source pixel, in working-CRS units, at a given point.

        The input raster is already in the working CRS, so its pixel size is
        used directly. A reference tile is usually WGS84, where a pixel is a
        fraction of a degree, so it is measured by stepping one pixel in the
        layer's own CRS and transforming both ends back.
        """
        layer = self.input_tif_layer if is_left_map else self.current_ref_layer
        if layer is None or not layer.isValid():
            return None
        try:
            px = abs(float(layer.rasterUnitsPerPixelX()))
            py = abs(float(layer.rasterUnitsPerPixelY()))
        except Exception:
            return None
        if px <= 0 or py <= 0:
            return None
        try:
            src = layer.crs()
            if src.authid() and src.authid() == self.proj_crs.authid():
                return (px, py)
            project = QgsProject.instance()
            to_layer = QgsCoordinateTransform(self.proj_crs, src, project)
            to_proj  = QgsCoordinateTransform(src, self.proj_crs, project)
            here = to_layer.transform(pt)
            over = to_proj.transform(QgsPointXY(here.x() + px, here.y() + py))
            step_x, step_y = abs(over.x() - pt.x()), abs(over.y() - pt.y())
            if step_x <= 0 or step_y <= 0:
                return None
            return (step_x, step_y)
        except Exception as e:
            print(f"[NUDGE] pixel size: {e}")
            return None

    def nudge_point(self, is_left_map, dx_px, dy_px):
        """Move the selected row's mark by whole pixels. True if it moved.

        Only the mark moves -- the view is left where it is, which is the whole
        point of taking the arrow keys off the canvas.
        """
        row = self.table.currentRow()
        if row < 0:
            return False
        col = 0 if is_left_map else 2
        try:
            x = float(self.table.item(row, col).text())
            y = float(self.table.item(row, col + 1).text())
        except (AttributeError, ValueError):
            return False
        if x == 0.0 and y == 0.0:
            return False        # nothing marked on this side yet

        point = QgsPointXY(x, y)
        step = self._pixel_step(is_left_map, point)
        if step is None:
            return False
        nx, ny = x + dx_px * step[0], y + dy_px * step[1]

        try:
            self.table.blockSignals(True)
            self.table.setItem(row, col,     QTableWidgetItem(f"{nx:.3f}"))
            self.table.setItem(row, col + 1, QTableWidgetItem(f"{ny:.3f}"))
        finally:
            self.table.blockSignals(False)

        moved = QgsPointXY(nx, ny)
        if is_left_map:
            self.draw_marker(moved, self.canvas_left, MARKER_COLOR_INPUT)
        else:
            self.draw_marker(self._to_ref_canvas(moved), self.canvas_right,
                             MARKER_COLOR_REF)
        self.calculate_error(row)
        return True

    def current_map_tool(self):
        for mode, button in self.tool_buttons.items():
            if button.isChecked():
                return mode
        return TOOL_MARK

    def set_map_tool(self, mode):
        """Select a tool by name, keeping the button row in step."""
        button = self.tool_buttons.get(mode)
        if button is None:
            return
        button.setChecked(True)
        self.apply_map_tool()

    def apply_map_tool(self, _checked=None):
        """Put the selected tool on BOTH canvases.

        One selection for both: the canvases are linked, so leaving one in
        marking mode while zooming the other only produces stray picks. The mode
        is read from the button row rather than a signal argument, which arrives
        differently depending on how the change was made.
        """
        mode = self.current_map_tool()
        tools = getattr(self, "map_tools", None)
        if not tools:
            return          # called before init_map_tools
        left, right = tools[mode]
        self.canvas_left.setMapTool(left)
        self.canvas_right.setMapTool(right)
        cursor = {TOOL_MARK: Qt.CrossCursor,
                  TOOL_PAN: Qt.OpenHandCursor}.get(mode, Qt.CrossCursor)
        for canvas in (self.canvas_left, self.canvas_right):
            try:
                canvas.setCursor(cursor)
            except Exception:
                pass
        print(f"[TOOL] {mode}")

    # ── INPUT BAND COMPOSITE ──────────────────────────────────────────────────
    def _band_labels(self, layer):
        """Human labels for a raster's bands, using the names it carries.

        cog_locate's --gtiff writes the polarization into each band description,
        so a NISAR chip lists 'HH' and 'HV' rather than 'Band 1'.

        A COG this tool built is labelled with the SCENE's band numbers: the
        first band of X_b2-4-5_cog.tif reads 'Band 2', not 'Band 1', so the
        canvas, the log and the export name (..._rival_band2) agree.
        """
        provider = layer.dataProvider()
        src = cog_source_bands(layer.source())
        labels = []
        for band in range(1, provider.bandCount() + 1):
            true = src[band - 1] if src and band <= len(src) else band
            name = ""
            try:
                name = (layer.bandName(band) or "").strip()
            except Exception:
                pass
            # QGIS synthesises 'Band 001' when a raster names nothing; a COG
            # may carry 'Band 1' copied from nothing -- both mean "unnamed"
            if not name or re.fullmatch(r"Band\s*0*\d+", name, re.IGNORECASE):
                name = f"Band {true}"
            elif not name.lower().startswith("band"):
                name = f"{true}: {name}"
            labels.append(name)
        return labels

    def clear_stretch_cache(self, source=None):
        """Drop cached stretch bounds, for one raster or all of them."""
        if source is None:
            self._stretch_cache = {}
        else:
            for key in [k for k in self._stretch_cache if k[0] == source]:
                del self._stretch_cache[key]

    def populate_band_picker(self, layer):
        """Fill the R/G/B combos from the input raster, then apply the default.

        Every slot offers every band and any band may be repeated -- NISAR
        carries two, and which pairing reads best is a judgement about the
        scene. The default puts band 1 in all three, which renders grey.
        """
        if layer is None or not layer.isValid():
            self.band_container.hide()
            return
        self.clear_stretch_cache(layer.source())
        self.norm_bounds["input"] = {}
        labels = self._band_labels(layer)
        count  = len(labels)
        if count < 1:
            self.band_container.hide()
            return
        try:
            for combo, default in zip(self.band_combos, RGB_DEFAULT_BANDS):
                combo.blockSignals(True)
                combo.clear()
                for label in labels:
                    combo.addItem(label)
                combo.setCurrentIndex(min(default - 1, count - 1))
        finally:
            for combo in self.band_combos:
                combo.blockSignals(False)
        # the picker is pointless with one band, but Normalize is not, so the
        # overlay stays up either way and only the combos come and go
        for combo in self.band_combos:
            combo.setVisible(count >= 2)
        self.band_container.show()
        self.band_container.raise_()
        print(f"[BANDS] input has {count}: {', '.join(labels)}")
        self.apply_input_bands()

    def evaluated_bands(self):
        """Scene band(s) on the input canvas now (evaluated_bands), or []."""
        try:
            if not self.input_path:
                return []
            return evaluated_bands(self.input_path, self._selected_bands())
        except Exception:
            return []

    def _selected_bands(self):
        """The chosen 1-based band per channel."""
        return [max(combo.currentIndex(), 0) + 1 for combo in self.band_combos]

    @staticmethod
    def sampled_cut(provider, band, low, high, extent=None):
        """cumulativeCut over a bounded sample, or (None, None).

        The sampled overload is tried first and the unsampled signature only as
        a fallback for older QGIS, because unsampled means a full-resolution
        pass over the whole raster. An extent narrows it to the visible ground.
        """
        try:
            return provider.cumulativeCut(band, low, high,
                                          extent if extent is not None
                                          else QgsRectangle(),
                                          RASTER_SAMPLE_SIZE)
        except TypeError:
            pass
        except Exception:
            return (None, None)
        try:
            return provider.cumulativeCut(band, low, high)
        except Exception:
            return (None, None)

    @staticmethod
    def sampled_stats(provider, band, extent=None):
        """bandStatistics over a bounded sample, or None. Same reasoning."""
        try:
            return provider.bandStatistics(
                band, QgsRasterBandStats.Min | QgsRasterBandStats.Max,
                extent if extent is not None else QgsRectangle(),
                RASTER_SAMPLE_SIZE)
        except TypeError:
            pass
        except Exception:
            return None
        try:
            return provider.bandStatistics(band)
        except Exception:
            return None

    def _stretch_for(self, layer, band):
        """Contrast enhancement for one input band.

        Bounds pinned by the Normalize tool win outright and are returned as
        they are, so panning and zooming cannot re-stretch under a measurement.
        Otherwise the band is clipped at its 2%-98% percentiles over the whole
        raster. Either way a plain min/max is avoided: on SAR it is set by a
        handful of bright scatterers.

        Bounds are cached per raster, band and stretch: re-picking the channel
        order is a common action and must not recompute statistics each time.
        """
        provider = layer.dataProvider()
        pinned = self.norm_bounds["input"].get(band)
        if pinned is not None:
            lo, hi = pinned          # set by Normalize; survives pan and zoom
            ce = QgsContrastEnhancement(provider.dataType(band))
            ce.setContrastEnhancementAlgorithm(
                QgsContrastEnhancement.StretchToMinimumMaximum)
            ce.setMinimumValue(lo)
            ce.setMaximumValue(hi)
            return ce

        key = (layer.source(), band, False)
        cached = self._stretch_cache.get(key)
        if cached is not None:
            lo, hi = cached
        else:
            lo = hi = None
            if lo is None or hi is None or hi <= lo:
                lo, hi = self.sampled_cut(provider, band,
                                          RGB_CLIP_LOW, RGB_CLIP_HIGH)
            if lo is None or hi is None or hi <= lo:
                stats = self.sampled_stats(provider, band)
                if stats is not None:
                    lo, hi = stats.minimumValue, stats.maximumValue
            if lo is None or hi is None or hi <= lo:
                lo, hi = 0.0, 1.0
            self._stretch_cache[key] = (lo, hi)
        ce = QgsContrastEnhancement(provider.dataType(band))
        ce.setContrastEnhancementAlgorithm(
            QgsContrastEnhancement.StretchToMinimumMaximum)
        ce.setMinimumValue(lo)
        ce.setMaximumValue(hi)
        return ce

    def apply_input_bands(self):
        """Render the input canvas from the picked bands."""
        layer = self.input_tif_layer
        if layer is None or not layer.isValid():
            return
        provider = layer.dataProvider()
        try:
            count = max(provider.bandCount(), 1)
            red, green, blue = [min(b, count) for b in self._selected_bands()]
            if count < 2:
                renderer = QgsSingleBandGrayRenderer(provider, 1)
                renderer.setContrastEnhancement(self._stretch_for(layer, 1))
                shown = f"grey band {evaluated_bands(layer.source(), [1])[0]}"
            else:
                renderer = QgsMultiBandColorRenderer(provider, red, green, blue)
                renderer.setRedContrastEnhancement(self._stretch_for(layer, red))
                renderer.setGreenContrastEnhancement(self._stretch_for(layer, green))
                renderer.setBlueContrastEnhancement(self._stretch_for(layer, blue))
                t = evaluated_bands(layer.source(), [red]) + \
                    evaluated_bands(layer.source(), [green]) + \
                    evaluated_bands(layer.source(), [blue])
                shown = (f"R={red} G={green} B={blue}" if t == [red, green, blue]
                         else f"scene bands R={t[0]} G={t[1]} B={t[2]} "
                              f"(COG bands {red}, {green}, {blue})")
            layer.setRenderer(renderer)
            layer.triggerRepaint()
            self.canvas_left.refresh()
            stretch = ("pinned" if self.norm_bounds["input"]
                       else f"{RGB_CLIP_LOW:.0%}-{RGB_CLIP_HIGH:.0%}")
            print(f"[BANDS] input rendered as {shown} ({stretch} stretch)")
        except Exception as e:
            print(f"[BANDS] {e}")


# ── ENTRY POINT ───────────────────────────────────────────────────────────────
app = QApplication.instance() or QApplication(sys.argv)
win = QCDashboard()
win.show()
