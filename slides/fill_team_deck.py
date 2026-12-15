"""Fill the team's final deck and return it as a pptx.

Input:  the team's Google Slides export (PDF, 720 x 405 pt pages) and Daniel's Experiment A deck (pptx, same template).
Output: Smooth_Operator_Final_Presentation_filled.pptx, built on Daniel's file so his 10 slides stay untouched as the
        backup section. Finished team slides go in as full-slide pictures of their PDF pages. Everything filled or added
        here is editable: cover patches over the template's placeholder text, then text, figures and cards on top.
        A PIL preview of every slide goes to PREVIEW for checking overflow without PowerPoint.

Run from slides:  .venv/bin/python fill_team_deck.py
"""
import io, os, subprocess, sys
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.oxml.ns import qn
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "depth", "out")
TRIM = os.path.join(HERE, "assets", "trim")
TEAM_PDF = "/Users/davinyin1/Downloads/Smooth Operator — Final Presentation Template (2).pdf"
DANIEL = "/Users/davinyin1/Downloads/experiment_A_v3.pptx"
FILE = os.path.join(HERE, "Smooth_Operator_Final_Presentation_filled.pptx")
SCRATCH = os.environ.get("DECK_SCRATCH", "/private/tmp/claude-503/s/765071059015/scratchpad/deck2")
PAGES, PREVIEW = os.path.join(SCRATCH, "hi"), os.path.join(SCRATCH, "preview")

SERIF, SANS, MONO = "EB Garamond", "IBM Plex Sans", "JetBrains Mono"
FONT_FILES = {SERIF: "EBGaramond[wght].ttf", SANS: "IBMPlexSans[wdth,wght].ttf", MONO: "JetBrainsMono[wght].ttf"}
ASC = {SERIF: 0.98, SANS: 1.0, MONO: 0.98}  # first baseline below the box top, in font sizes (as in build_deck.js)
C = dict(light="F6F4EE", card="FFFDF8", border="DCD7CA", dark="1B1F2A", ink="1B1F2A", body="4A4A45", muted="6B6A64",
         blue="2D5A8C", rust="A84A14", onDark="F6F4EE", onDark2="C9CDD6")

# ------------------------------------------------------------------------------------------------ slide specs
# Every position is in pt on the 720 x 405 page. Element kinds:
#   ("rect", x, y, w, h, fill, line)        line None = no outline
#   ("img", path, x, y, w, h, pad, alt)     picture fitted and centred in the box
#   ("text", text, opts)                    opts: x, base, size, font, color, bold, italic, w, ls, align, cs
def rect(x, y, w, h, fill, line=None): return ("rect", x, y, w, h, fill, line)
def img(path, x, y, w, h, pad=6, alt=""): return ("img", path, x, y, w, h, pad, alt)
def text(t, **o): return ("text", t, o)

def fig(name):
    p = os.path.join(TRIM, name)
    return p if os.path.exists(p) else os.path.join(OUT, name)

def card(x, y, w, h): return rect(x, y, w, h, C["card"], C["border"])

# geometry of the team's two content-slide families
G48 = dict(x=48, kick=57, title=93, foot=377)   # intro, theory, next steps
G55 = dict(x=55, kick=63, title=99, foot=383)   # toy, FashionMNIST and SD slides
BOX = (48, 116.5, 624, 201)                     # the template's plot box

NUM = "§N"  # replaced by the slide's final position when the deck is built

def header(g, label, title):
    return [text(label.upper(), x=g["x"], base=g["kick"], size=9, bold=True, color=C["rust"], cs=0.6, w=500),
            text(title, x=g["x"], base=g["title"], size=27, font=SERIF, w=617),
            text(f"Smooth Operator · {NUM}", x=g["x"], base=g["foot"], size=9, color=C["muted"], w=300)]

def caption(g, t, base=350):
    return text(t, x=g["x"], base=base, size=12, color=C["body"], w=672 - g["x"], ls=16)

def cover_caption(g, w=300):  # hide a bracketed caption placeholder
    return rect(g["x"] - 3, 336, w, 22, C["light"])

def cover_box():  # blank the inside of the template's plot box, keeping its outline
    return rect(49.4, 117.6, 621.2, 199, C["card"])

def retitle(g, old_right, new):
    return [rect(g["x"] - 3, g["title"] - 29, old_right - g["x"] + 10, 39, C["light"]),
            text(new, x=g["x"], base=g["title"], size=27, font=SERIF, w=617)]

def stat(x, base, number, label, w, size=20, color=None):
    return [text(number, x=x, base=base, size=size, font=MONO, color=color or C["rust"], w=w),
            text(label, x=x, base=base + 15, size=10, color=C["body"], w=w, ls=13)]


def page(n, overlays=(), notes=None, alt=None): return dict(kind="page", page=n, elems=list(overlays), notes=notes, alt=alt)
def new(elems, notes=None, bg=None): return dict(kind="new", elems=elems, notes=notes, bg=bg or C["light"])

S = []  # the deck in order

S += [page(1, alt="Title: Smooth Operator")]
S += [page(2, [
    rect(272, 188, 182, 76, C["card"]), rect(484, 188, 182, 76, C["card"]),
    text("Theory of when samples commit, three toy models, U-Nets trained on FashionMNIST and Stable Diffusion 1.5.",
         x=275, base=201, size=11, color=C["body"], w=170, ls=18.5),
    text("Smoothing makes the most new images when it starts at 1.22 times the noise level that decides the image.",
         x=487, base=201, size=11, color=C["body"], w=170, ls=18.5),
], notes="Approach and main finding filled in.\nThe noise level that decides the image is the fine window. The main finding holds at core width kappa = 0.5, on Gaussian hierarchies and FashionMNIST with the exact score.", alt="Project at a glance")]
S += [page(n) for n in range(3, 13)]

# 13. window law (new)
S += [new(header(G48, "Theory", "When each choice is decided") + [
    card(48, 116.5, 248, 201),
    text("Window law", x=62, base=143, size=17, font=SERIF, bold=True, w=220),
    text("r = h / √(ln K)", x=62, base=176, size=24, font=SERIF, color=C["blue"], w=220),
    text("h is half the distance to the nearest competing image and K the number of competitors. At r the sampler gives "
         "its own image half the weight. By 0.81 r it gives 99% (K = 6,000).", x=62, base=203, size=11, color=C["body"], w=222, ls=16),
    text("Proved for equally spaced competitors.", x=62, base=302, size=10, color=C["blue"], w=222),
    card(310, 116.5, 362, 201),
    img(fig("gate2_windows.png"), 310, 116.5, 362, 201, 6, "Measured critical windows against windows predicted from distances"),
    caption(G48, "Distances alone predict all 91 measured windows, with slope 1.03 and correlation 0.999."),
], notes="Who: Davin (Theorem 7).\nThe window is the noise level where the source image's average posterior weight falls halfway to chance. "
         "It uses only pairwise distances, with no sampling. Fine windows land within 7% of the prediction; all 91 windows at 0.87 to 1.33 times it.\n"
         "For unequal distances the law sum_j exp(-D_j^2 / 4r^2) = (1 - q) / q is measured, not proved: median ratio 1.03 at the fine level over 27 sets.\n"
         "50% at r, 90% by 0.89 r, 99% by 0.81 r, for K = 6,000.")]

# 14. headline result (new)
S += [new(header(G48, "Headline result", "The peak tracks the fine window") + [
    card(48, 116.5, 420, 201),
    img(fig("gate2_best_onset.png"), 48, 116.5, 420, 201, 6, "Onset with the most interpolation against each class's fine window"),
    card(482, 116.5, 190, 201),
    *stat(497, 160, "1.22", "fine windows: median interpolation peak at κ = 0.5", 165, size=30),
    *stat(497, 244, "48 of 54", "runs where the fine window alone lands within one grid step of the best onset", 165, size=20),
    caption(G48, "Over 202 classes the interpolation peak follows the class's own fine window, with slope 1.01."),
], notes="Who: Davin, on Emmanuel's FashionMNIST setup.\nEach dot is one class in one training set: Gaussian hierarchies (blue) and FashionMNIST with 100 to 6,000 images per class (orange). Exact empirical score above the onset, S-PL below.\n"
         "Within FashionMNIST the slope is 0.86. Under the 10% class-damage limit the best start is 1.24 fine windows in the hierarchies and 0.89 on FashionMNIST.")]

S += [page(13), page(14)]
# 17. exact-score baseline (team slide 15): their copy of fig1_schematic is low resolution, so redraw it from the source
# built as a native slide (no picture of the team page underneath), so the title and caption import as editable text
S += [new(header(G55, "Two-scale toy experiments", "Exact-Score Baseline") + [
    card(47.6, 115.5, 637.2, 227),
    img(fig("fig1_schematic.png"), 47.6, 115.5, 637.2, 227, 6, "Trajectories under the exact score and under the switched sampler"),
    caption(G55, "The exact score sends every trajectory to a training point. S-PL from noise 0.6a leaves 27% between them.", base=362),
], notes="Four training points at ±4a and ±6a. Each line is one sample, from high noise on the left to clean on the right.\n"
         "Left: exact score all the way, so every sample ends on a training point. Right: exact score down to r0 = 0.6a, then S-PL with kappa = 0.5; "
         "the blue paths end between the two points of a pair.")]
S += [page(16), page(17)]

# 20. sensitivity to scale separation (team slide 18, relabelled figure)
# built as a native slide (no picture of the team page underneath), so the title and caption import as editable text
S += [new(header(G55, "Two-scale toy experiments", "Sensitivity to Scale Separation") + [
    card(48, 116.5, 624, 216),
    img(fig("fig_story_toy_I.png"), 48, 116.5, 312, 216, 8, "Share between the two points of a pair against the onset"),
    img(fig("fig_story_toy_L.png"), 360, 116.5, 312, 216, 8, "Share leaving toward the other group against the onset"),
    caption(G55, "From A/a = 3 to 50 the peak stays at 0.59a to 0.63a. Smoothing every gap passes the 0.1 limit by 0.13a to 0.17a.", base=354),
], notes="Who: Davin (T1 to T3), on the team's four-point toy.\nLeft: S-PL on the nearest pair only. Right: S-PL on every gap, the coarse one included. "
         "The right panel counts runs that end past their pair's inner point, toward the other group. Its label used to read 'wrong group', which overstated it.\n"
         "So the scale ratio moves nothing. What matters is whether the coarse gap gets smoothed.")]

# 21. hierarchy (team slide 20): one three-level Gaussian hierarchy against the onset
S += [page(20, retitle(G55, 495, "Hierarchical features: one scale per level") + [
    cover_box(),
    img(fig("fig_hier_levels.png"), 49.4, 117.6, 621.2, 199, 6, "New images, class changes and group changes against the onset, with the three windows marked"),
    cover_caption(G55, 170),
    caption(G55, "At the peak, 81% of samples are new images and none change class or group. Over 30 hierarchies, onsets between the class and group windows move under 10% to another group.", base=342),
], notes="Who: Davin (three-level hierarchies).\nOne Gaussian hierarchy in 32 dimensions: 2 groups, 2 classes per group, 128 points per class, gaps 1 : 3 : 9, kappa = 0.5, exact score above the onset. "
         "The dashed lines are the measured windows: class at 11.3 and group at 27 fine windows.\n"
         "The peak is at 1.2 fine windows. Class changes start at 2.5 fine windows and level off near 7% (14% with 8 classes per group); group changes stay at or below 1%.\n"
         "Over 30 hierarchies, an onset between the class and group windows changes the group in at most 9.7% of samples at kappa = 0.5 (6.7% at kappa = 1), while 4% to 35% change class.\n"
         "Emmanuel's two-level 1D toy (E2) is in the backup. The next slide adds a fourth level. Kitty's successive-interpolation theorem covers any number of levels for 1D binary hierarchies.",
   alt="Hierarchical features")]

# 22. four-level hierarchy (new): 3 seeds, seed mean with min-max band
S += [new(header(G55, "Toy experiments", "Four levels: each coarser level changes less") + [
    card(*BOX),
    img(fig("fig_hier4_levels.png"), *BOX, 6, "New images, and class, group and supergroup changes against the onset, with the four windows marked"),
    caption(G55, "Over 3 seeds the peak stays at 1.15 to 1.19 fine windows with 84% new images. At most 6.4% of samples change class, 2.0% change group and 0.5% change supergroup.", base=342),
], notes="Who: Davin (H4).\nFour-level Gaussian hierarchies in 32 dimensions: 2 supergroups, 2 groups per supergroup, 2 classes per group, 128 points per class, gaps 1 : 3 : 9 : 27, kappa = 0.5, exact score above the onset. "
         "Lines are the mean over 3 seeds; the bands are the range.\n"
         "The dashed lines are the measured windows: class at 13, group at 30 and supergroup at 55 fine windows. They do not keep the 1 : 3 : 9 : 27 spacing of the gaps.\n"
         "At the peak no sample changes class, group or supergroup. Changes stay small at large onsets because 78% to 90% of samples there are copies of a training image, and a copy keeps every level.\n"
         "At kappa = 1 the peak is at 0.92 to 0.95 fine windows, as in the three-level runs.")]

# 23. depth (new): 4, 6 and 10 levels, 3 seeds each
S += [new(header(G55, "Toy experiments", "Ten levels: the peak stays put") + [
    card(*BOX),
    img(fig("fig_hierL_depth.png"), *BOX, 6, "New images against the onset for 4, 6 and 10 levels, and the most samples changed at each level"),
    caption(G55, "Over 3 seeds per depth the peak stays at 1.14 to 1.23 fine windows, with no changes at any level. "
                 "The most changes fall about 2.5 times per level, to none at the top two.", base=342),
], notes="Who: Davin (H10).\nBinary Gaussian hierarchies in 32 dimensions: 2 branches per level, 128 points per class, each gap 3 times the one below, kappa = 0.5, exact score above the onset, 512 samples per seed. "
         "Ten levels means 512 classes and 65,536 points. Distances are computed in 64-bit, since 32-bit rounds away the fine level at this depth.\n"
         "Left: lines are the mean over 3 seeds; the bands are the range. Right: for each level, the seed-mean share of samples that change it, at the onset where that share is largest.\n"
         "At 10 levels the most changes are 5.2% at the class level, then 2.0%, 0.9%, 0.3% and 0.1%. Level 6 changes in one sample per seed and level 7 in one sample of one seed. Levels 8 and 9 never change.\n"
         "The windows sit at 15, 46, 134, 413, 1,233 and 3,539 fine windows for the first six levels. The window law predicts each within 1% to 16%.\n"
         "Changes stay small at large onsets because 58% to 91% of samples there are copies of a training image, and a copy keeps every level.\n"
         "At kappa = 1 the peak is at 0.94 to 0.98 fine windows, as with 3 and 4 levels.")]

# 24. A ~ a (team slide 21)
S += [page(21, [
    cover_box(),
    img(fig("fig_close_scales.png"), 49.4, 117.6, 621.2, 199, 6, "Class damage and interpolation against class distance over within-class distance"),
    cover_caption(G55, 170),
    caption(G55, "Damage stays under the limit down to class distances 1.3 to 1.4 times the within-class distance."),
], notes="Who: Davin (T5).\nGaussian hierarchies in 32 dimensions: 2 groups, 2 or 8 classes per group, kappa = 0.5. The x-axis is the typical distance between classes over the typical distance within a class.\n"
         "Left: damage at the interpolation peak passes the 0.1 limit below 1.31 for 2 classes and below 1.41 for 8 classes. That matches the rule that the class window must sit about 1.6 fine windows up.\n"
         "Right: where the limit binds, the best interpolation under it is at most 0.09 below the peak.\nThe four-point toy cannot go this close: at A = a its two inner points coincide.",
   alt="Scale separation when A is close to a")]

# Daniel's Experiment A, five of his slides as the feature-selection block (they replace the team's slide 22 slot):
# step 1 the onset splits levels, step 2 a cluster cannot be split, step 3 the partner, step 4 the list runs out,
# step 6 feature by feature. His sparse-list, graded-cluster, trained-network and takeaway slides go to backup.
S += [dict(kind="daniel", slides=[2, 3, 4, 5, 8], label="Feature selection toy")]

S += [page(23)]
# 27. mixing index (team slide 24)
S += [page(24, [
    rect(476, 118, 80, 25, C["light"]),
    text("Effect size", x=479, base=137, size=17, font=SERIF, bold=True, w=190),
    rect(473.5, 141.6, 197.1, 172.8, C["card"]),
    *stat(489, 166, "0.021", "mixing index C without the cap", 170, size=18, color=C["ink"]),
    *stat(489, 208, "+0.022", "added by the cap at κ = 0.25", 170, size=18),
    *stat(489, 250, "+0.003", "added at κ = 2", 170, size=18),
    *stat(489, 292, "0", "settings that copy training images", 170, size=18, color=C["ink"]),
    cover_caption(G55, 300),
    caption(G55, "A stronger cap mixes more: at κ = 0.25 between-group mixing doubles, and the rise comes between onsets 1.5 and 6.", base=342),
], notes="Numbers from Emmanuel's cap_mixing.py README on main (s2c2, 8,192 seeds per cell, paired bootstrap against uncapped D_theta on the same seeds).\n"
         "Each endpoint scores c(x) = 4p(1-p) when it is not a near-copy, with p = P(shoe | x): 0 for a clean shoe, a clean top or a copy, 1 for a new 50/50 blend. C averages c over seeds.\n"
         "Matched-seed sample grids (cap_grid_seed*.png) are on the Modal volume, not in the repo; they could replace the Effect size card.",
   alt="Hyperparameter selection for end-state mixing")]
S += [page(25, [cover_caption(G55, 300), caption(G55, "Onsets from 1.5 to 6 are where the cap adds mixing. Below 1.5 the mixing index stays near the uncapped level.")],
           notes="From the mixing index over 8,192 seeds, not from this one seed. Emmanuel: check against the animation.", alt="Trajectory analysis, early onsets")]
S += [page(26, [cover_caption(G55, 300), caption(G55, "Above an onset of 6 the gain levels off: switching the cap on earlier adds no more mixing.")],
           notes="From the mixing index over 8,192 seeds, not from this one seed. Emmanuel: check against the animation.", alt="Trajectory analysis, late onsets")]
# 30. trained networks (new)
S += [new(header(G55, "Training with Fashion MNIST", "Where trained networks smooth") + [
    card(*BOX),
    img(fig("fig7_learned.png"), *BOX, 6, "Core width, interpolation and gain of trained networks against the exact score"),
    caption(G55, "22 trained U-Nets leave the exact score at 1.05 to 1.40 fine windows, around the interpolation peak."),
], notes="Who: Davin (D1 to D5, F1 to F9).\nThree initialisation seeds of the 100-per-class net switch at 1.32 to 1.33 fine windows.\nProposition 12 predicts 0.90 to 1.13 fine windows: the exact gain rises about 100-fold below the fine window, and a network's gain stays below 3.\n"
         "Using the U-Net below the onset lifts the best interpolation under the damage limit from 0.70 to 0.99.\n"
         "That this switch is where networks get new images is our reading; the switch point itself is measured.")]
# 31. Stable Diffusion overview (team slide 33, moved ahead of Ketan's slides)
S += [page(33, [
    cover_box(),
    img(fig("fig8_sd_commit.png"), 49.4, 117.6, 621.2, 199, 6, "Retention after a prompt switch and commit level by pair"),
    cover_caption(G55, 260),
    caption(G55, "Stable Diffusion commits coarse to fine: helicopter vs cat at r = 3.55, cat vs dog at 1.82, labrador vs poodle at 1.33. To blend a pair, smoothing must start above its level.", base=342),
], notes="Who: Emmanuel (prompt switching), Davin (8-seed intervals).\nSwitch prompts at noise level r and count how often the image still reads as the first prompt. The commit level is where that falls to one half.\n"
         "90% intervals: helicopter vs cat 3.19 to 3.99, dragon vs donkey 1.70 to 2.06, cat vs dog 1.65 to 2.01, labrador vs poodle 1.27 to 1.40. The team's 16-seed levels are 3.70, 2.12 and 1.59.\n"
         "In SD 1.5, r = 1.82 is about timestep 535 and r = 3.55 about timestep 716.", alt="Large scale modelling: Stable Diffusion 1.5")]
S += [page(n) for n in range(27, 33)]
# 38. next steps (team slide 34)
S += [page(34, [
    rect(198, 124, 474, 17, C["light"]), rect(198, 168, 474, 17, C["light"]), rect(198, 224, 474, 17, C["light"]),
    text("The window law is proved only for equal distances → prove the general law, and where the best onset sits.",
         x=201, base=137, size=11, color=C["body"], w=468, ls=15),
    text("Three levels at most, and no trained network on many features → deeper hierarchies, and a small U-Net on Experiment A's data.",
         x=201, base=181, size=11, color=C["body"], w=468, ls=15),
    text("Novelty is only distance from the training set, and Stable Diffusion has no best onset yet → score realism, and run the gain cap in Stable Diffusion.",
         x=201, base=237, size=11, color=C["body"], w=468, ls=15),
], notes="Theory: the general law sum_j exp(-D_j^2 / 4r^2) = (1 - q) / q fits 27 sets but is unproved; the coarse-loss conjecture holds in all 24 groups tested.\n"
         "Experiments: Daniel's run that would settle Experiment A trains a small network on the 16-feature, 4,000-example data and scores it with the same table.",
   alt="Next steps")]
# 39. closing (team slide 35)
S += [page(35, [
    rect(44, 140, 395, 52, C["dark"]), rect(44, 252, 250, 18, C["dark"]),
    text("Creativity has a critical window.", x=48, base=180, size=45, font=SERIF, color=C["onDark"], w=640),
    text("It opens once the class is decided and closes when the image is. Distances predict it, and trained networks smooth inside it.",
         x=48, base=265, size=12, color=C["onDark2"], w=600, ls=16),
], notes="Measured: trained networks stop following the exact score at 1.05 to 1.40 fine windows. Reading that switch as the source of their creativity is our interpretation, and the data are consistent with it.",
   alt="Closing")]
S += [page(36), page(37)]
# backup: Emmanuel's two-level toy, moved off slide 21
S += [new(header(G55, "Backup", "Two-level toy") + [
    card(*BOX),
    img(fig("fig_story_e2.png"), *BOX, 6, "Share ending mid-gap in the fine and coarse gaps against the onset"),
    caption(G55, "At 0.72 fine half-gaps 15% of samples fill the fine gap and 1% reach the coarse gap. The coarse curve is the fine curve moved right by the gap ratio of 3.", base=342),
], notes="Who: Emmanuel (E2).\nModes at -5, -3, 3, 5 (fine half-gap 1, coarse half-gap 3), every run starting at -3, kappa = 0.5, 20k particles. 'Mid-gap' is the middle half of each gap.\n"
         "Smoothing strength sets how much mass leaves a point; the onset sets how far it goes, relative to each gap. So each level fills at its own scale.")]
S += [dict(kind="daniel", slides=[6, 7, 9, 10], label="Feature selection · Backup", backup=True)]

# the team template's own footers carry stale numbers: cover them with the slide's place in this deck
TEAM_FOOT = {2: G48, 6: G48, 12: G48, 14: G48, 20: G55, 21: G55, 24: G55, 33: G55, 34: G48, 35: G48}
DARK_PAGES = {35}
for spec in S:
    if spec["kind"] == "page" and spec["page"] in TEAM_FOOT:
        g, dark = TEAM_FOOT[spec["page"]], spec["page"] in DARK_PAGES
        spec["elems"] += [rect(g["x"] - 3, g["foot"] - 10, 96, 14, C["dark"] if dark else C["light"]),
                          text(f"Smooth Operator · {NUM}", x=g["x"], base=g["foot"], size=9, color="A9ADB8" if dark else C["muted"], w=300)]

# ------------------------------------------------------------------------------------------------ build
def positions():
    """First final slide number of each spec."""
    out, n = [], 1
    for spec in S:
        out.append(n)
        n += len(spec["slides"]) if spec["kind"] == "daniel" else 1
    return out

def numbered(t, pos): return t.replace(NUM, f"{pos:02d}")

def ensure_pages():
    if os.path.exists(os.path.join(PAGES, "p_37.png")): return
    os.makedirs(PAGES, exist_ok=True)
    subprocess.run(["/opt/homebrew/bin/gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m", "-r192", "-dTextAlphaBits=4",
                    "-dGraphicsAlphaBits=4", f"-sOutputFile={PAGES}/p_%02d.png", TEAM_PDF], check=True)

def emu(pt): return Emu(int(round(pt * 12700)))

def fit(path, x, y, w, h, pad):
    pw, ph = Image.open(path).size
    k = min((w - 2 * pad) / pw, (h - 2 * pad) / ph)
    iw, ih = pw * k, ph * k
    return x + (w - iw) / 2, y + (h - ih) / 2, iw, ih

def add_rect(s, x, y, w, h, fill, line):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    st = sh._element.find(qn("p:style"))
    if st is not None: sh._element.remove(st)
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line: sh.line.color.rgb = RGBColor.from_string(line); sh.line.width = Pt(0.75)
    else: sh.line.fill.background()
    sh.text_frame.text = ""
    return sh

def add_text(s, t, o):
    font, size = o.get("font", SANS), o["size"]
    top = o["base"] - ASC[font] * size
    w = o.get("w", 672 - o["x"])
    lines = max(o.get("lines", 1), len(wrap(t, pil_font(font, size, bool(o.get("bold"))), w * K)))
    h = (o.get("ls") or size * 1.3) * lines + 4
    tb = s.shapes.add_textbox(emu(o["x"]), emu(top), emu(w), emu(h))
    tf = tb.text_frame
    tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE; tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[o.get("align", "left")]
    if o.get("ls"): p.line_spacing = Pt(o["ls"])
    r = p.add_run(); r.text = t
    f = r.font; f.name = font; f.size = Pt(size); f.bold = bool(o.get("bold")); f.italic = bool(o.get("italic"))
    f.color.rgb = RGBColor.from_string(o.get("color", C["ink"]))
    if o.get("cs"): r._r.get_or_add_rPr().set("spc", str(int(o["cs"] * 100)))
    return tb

def relabel(slide, label, footer):
    """Daniel's step kicker becomes the deck's section label, and his footer the slide's place in this deck."""
    for sh in slide.shapes:
        if not sh.has_text_frame: continue
        t, runs = sh.text_frame.text, [r for p in sh.text_frame.paragraphs for r in p.runs]
        if t.startswith("STEP ") or t == "TAKEAWAYS": runs[0].text = label.upper()
        elif t.startswith("Smooth Operator · "): runs[0].text = footer

def build():
    ensure_pages()
    prs = Presentation(DANIEL)  # built on Daniel's file, so his slides stay exactly as he made them
    lst = prs.slides._sldIdLst
    daniel_ids, daniel_slides = list(lst), list(prs.slides)
    blank = [l for l in prs.slide_layouts if l.name == "BLANK"][0]
    order = []
    for spec, pos in zip(S, positions()):
        if spec["kind"] == "daniel":
            for j, k in enumerate(spec["slides"]):
                relabel(daniel_slides[k - 1], spec["label"], "Smooth Operator · " + ("Backup" if spec.get("backup") else f"{pos + j:02d}"))
                order.append(daniel_ids[k - 1])
            continue
        s = prs.slides.add_slide(blank)
        order.append(list(lst)[-1])
        if spec["kind"] == "page":
            pic = s.shapes.add_picture(os.path.join(PAGES, f"p_{spec['page']:02d}.png"), 0, 0, prs.slide_width, prs.slide_height)
            pic._element.nvPicPr.cNvPr.set("descr", spec.get("alt") or f"Team slide {spec['page']}")
        else:
            s.background.fill.solid(); s.background.fill.fore_color.rgb = RGBColor.from_string(spec["bg"])
        for e in spec["elems"]:
            if e[0] == "rect": add_rect(s, *e[1:])
            elif e[0] == "img":
                _, path, x, y, w, h, pad, alt = e
                fx, fy, fw, fh = fit(path, x, y, w, h, pad)
                p = s.shapes.add_picture(path, emu(fx), emu(fy), emu(fw), emu(fh))
                p._element.nvPicPr.cNvPr.set("descr", alt)
            elif e[0] == "text": add_text(s, numbered(e[1], pos), e[2])
        if spec.get("notes"): s.notes_slide.notes_text_frame.text = spec["notes"]
    for el in list(lst): lst.remove(el)
    for el in order: lst.append(el)
    for el in daniel_ids:  # Daniel's slides not picked (his title slide) leave the package
        if el not in order: prs.part.drop_rel(el.get(qn("r:id")))
    prs.save(FILE)
    print("wrote", FILE, len(prs.slides), "slides")

# ------------------------------------------------------------------------------------------------ preview
K = 1920 / 720
_fonts = {}
def pil_font(font, size, bold):
    key = (font, size, bold)
    if key not in _fonts:
        p = os.path.expanduser("~/Library/Fonts/" + FONT_FILES[font])
        f = ImageFont.truetype(p, max(1, round(size * K)))
        f.set_variation_by_name("Bold" if bold else "Regular")
        _fonts[key] = f
    return _fonts[key]

def wrap(t, f, wpx):
    lines, cur = [], ""
    for word in t.split(" "):
        trial = (cur + " " + word).strip()
        if f.getlength(trial) <= wpx or not cur: cur = trial
        else: lines.append(cur); cur = word
    lines.append(cur)
    return lines

def preview():
    os.makedirs(PREVIEW, exist_ok=True)
    report = []
    for i, spec in zip(positions(), S):
        if spec["kind"] == "daniel": continue
        if spec["kind"] == "page": im = Image.open(os.path.join(PAGES, f"p_{spec['page']:02d}.png")).convert("RGB")
        else: im = Image.new("RGB", (1920, 1080), "#" + spec["bg"])
        d = ImageDraw.Draw(im)
        for e in spec["elems"]:
            if e[0] == "rect":
                _, x, y, w, h, fill, line = e
                d.rectangle([x * K, y * K, (x + w) * K, (y + h) * K], fill="#" + fill, outline=("#" + line) if line else None, width=2 if line else 0)
            elif e[0] == "img":
                _, path, x, y, w, h, pad, alt = e
                fx, fy, fw, fh = fit(path, x, y, w, h, pad)
                im.paste(Image.open(path).convert("RGB").resize((round(fw * K), round(fh * K))), (round(fx * K), round(fy * K)))
            elif e[0] == "text":
                t, o = numbered(e[1], i), e[2]
                font, size = o.get("font", SANS), o["size"]
                f = pil_font(font, size, bool(o.get("bold")))
                w = o.get("w", 672 - o["x"])
                lines = wrap(t, f, w * K)
                ls = o.get("ls") or size * 1.2
                for j, ln in enumerate(lines):
                    d.text((o["x"] * K, (o["base"] + j * ls) * K), ln, font=f, fill="#" + o.get("color", C["ink"]), anchor="ls")
                last = o["base"] + (len(lines) - 1) * ls
                widest = max(f.getlength(ln) for ln in lines) / K
                report.append((i, t[:48], len(lines), round(last, 1), round(o["x"] + widest, 1)))
        im.save(os.path.join(PREVIEW, f"s_{i:02d}.png"))
    for r in report: print("slide %2d  %-50s lines %d  last baseline %6.1f  right edge %6.1f" % r)

if __name__ == "__main__":
    build()
    preview()
