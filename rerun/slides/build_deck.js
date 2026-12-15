// Fills the team's Google Slides template ("Smooth Operator — Final Presentation Template") with our results.
// Geometry, fonts and colours are measured from the template PDF (720 x 405 pt pages), so every position below is in pt.
// Run from rerun/slides: node build_deck.js  ->  Smooth_Operator_Final.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const OUT = path.join(__dirname, "..", "out");
const ASSETS = path.join(__dirname, "assets");
const FILE = path.join(__dirname, "Smooth_Operator_Final.pptx");

const SERIF = "EB Garamond", SANS = "IBM Plex Sans", MONO = "JetBrains Mono";
const C = {
  dark: "1B1F2A", light: "F6F4EE", card: "FFFDF8", border: "DCD7CA", ink: "1B1F2A", body: "4A4A45", muted: "6B6A64",
  blue: "2D5A8C", rust: "A84A14", orangeLt: "E8955A", blueLt: "80A6D7", onDark: "F6F4EE", onDark2: "C9CDD6",
  darkLine: "495063", darkFoot: "8A8F9C", protocol: "ECE8DE", metrics: "E3E9F1",
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Smooth Operator: Final Presentation";
pres.theme = { headFontFace: SERIF, bodyFontFace: SANS };

const IN = (pt) => pt / 72;
const ASC = { [SERIF]: 0.98, [SANS]: 1.0, [MONO]: 0.98 };

// text placed by its first baseline, as measured in the template
function txt(s, text, o) {
  const font = o.font || SANS, size = o.size;
  const top = o.top !== undefined ? o.top : o.base - ASC[font] * size;
  const lines = o.lines || 1;
  const h = o.h !== undefined ? o.h : (o.ls ? o.ls * lines : size * 1.3 * lines) + 4;
  s.addText(text, {
    x: IN(o.x), y: IN(top), w: IN(o.w !== undefined ? o.w : 672 - o.x), h: IN(h),
    fontFace: font, fontSize: size, color: o.color || C.ink, bold: !!o.bold, italic: !!o.italic,
    align: o.align || "left", valign: "top", margin: 0, isTextBox: true, fit: "none",
    charSpacing: o.cs, lineSpacing: o.ls, paraSpaceAfter: o.psa, objectName: o.name,
  });
}

function box(s, x, y, w, h, o = {}) {
  s.addShape(o.round === false ? pres.shapes.RECTANGLE : pres.shapes.ROUNDED_RECTANGLE, {
    x: IN(x), y: IN(y), w: IN(w), h: IN(h), fill: { color: o.fill || C.card },
    line: o.line === null ? { type: "none" } : { color: o.line || C.border, width: 0.75 },
    rectRadius: o.round === false ? undefined : (o.r !== undefined ? o.r : 0.06), objectName: o.name,
  });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// picture fitted inside a box, centred, keeping its aspect ratio
function picture(s, file, x, y, w, h, pad = 8, alt = "") {
  const trimmed = path.join(ASSETS, "trim", path.basename(file));
  if (fs.existsSync(trimmed)) file = trimmed;
  const { w: pw, h: ph } = pngSize(file);
  const bw = w - 2 * pad, bh = h - 2 * pad, k = Math.min(bw / pw, bh / ph);
  const iw = pw * k, ih = ph * k;
  s.addImage({ path: file, x: IN(x + (w - iw) / 2), y: IN(y + (h - ih) / 2), w: IN(iw), h: IN(ih), altText: alt });
}

let n = 0;
function light(label, title) {
  const s = pres.addSlide();
  n += 1;
  s.background = { color: C.light };
  txt(s, label.toUpperCase(), { x: 48, base: 57, size: 9, bold: true, color: C.rust, cs: 0.6 });
  if (title) txt(s, title, { x: 48, base: 93, size: 27, font: SERIF });
  txt(s, `Smooth Operator · ${String(n).padStart(2, "0")}`, { x: 48, base: 377, size: 9, color: C.muted, w: 300 });
  return s;
}
function dark() {
  const s = pres.addSlide();
  n += 1;
  s.background = { color: C.dark };
  if (n > 1) txt(s, `Smooth Operator · ${String(n).padStart(2, "0")}`, { x: 48, base: 377, size: 9, color: C.darkFoot, w: 300 });
  return s;
}
const PY = 112, PH = 218;  // plot box, 16 pt taller than the template's so the charts read larger
const caption = (s, text) => txt(s, text, { x: 48, base: 350, size: 12, color: C.body, w: 624 });

function plotSlide(label, title, file, cap, notes, alt) {
  const s = light(label, title);
  box(s, 48, PY, 625, PH, { round: false });
  picture(s, file, 48, PY, 625, PH, 6, alt || title);
  caption(s, cap);
  s.addNotes(notes);
  return s;
}

function threeCards(s, y, h, items, o = {}) {
  const xs = [49, 261, 473];
  items.forEach((it, i) => {
    const x = xs[i];
    box(s, x, y, 198, h);
    let base = y + 31;
    if (it.num) { txt(s, it.num, { x: x + 14, base, size: 17, font: MONO, color: C.rust, w: 170 }); base += 31; }
    txt(s, it.head, { x: x + 14, base: o.headBase || base, size: 17, font: SERIF, bold: true, color: it.headColor || C.ink, w: 172 });
    txt(s, it.body, { x: x + 14, base: (o.headBase || base) + 21, size: 11, color: C.body, w: 172, ls: 18, lines: o.lines || 5 });
  });
}

// ------------------------------------------------------------------------------------------------ 1. title
{
  const s = dark();
  txt(s, "Smooth Operator", { x: 48, base: 217, size: 54, font: SERIF, color: C.onDark, w: 600 });
  txt(s, "Creativity from interpolating at the right time", { x: 48, base: 260, size: 21, font: SERIF, italic: true, color: C.onDark2, w: 600 });
  txt(s, "Kitty Wang, Emmanuel Rassou, Ketan Raghu, Davin Yin, Daniel Wang  ·  CS 2243", { x: 55, base: 305, size: 11, color: C.onDark2, w: 600 });
  s.addShape(pres.shapes.LINE, { x: IN(48), y: IN(338), w: IN(624), h: 0, line: { color: C.darkLine, width: 1.25 } });
  for (const [cx, col] of [[93, C.blueLt], [103, C.blueLt], [615, C.orangeLt], [625, C.orangeLt]])
    s.addShape(pres.shapes.OVAL, { x: IN(cx - 4), y: IN(334), w: IN(8), h: IN(8), fill: { color: col }, line: { type: "none" } });
  s.addNotes("Who: all five of us.\nOne line: a diffusion model that only copies can be made creative by smoothing its score, and the timing of that switch decides everything.");
}

// ------------------------------------------------------------------------------------------------ 2. at a glance
{
  const s = light("Intro", "Project at a glance");
  threeCards(s, 118, 175, [
    { num: "01", head: "Research aim", body: "When should a diffusion sampler start smoothing its score, so it makes new images without blending classes?" },
    { num: "02", head: "Approach", body: "Theory of decision moments, a two-scale toy, Gaussian hierarchies, FashionMNIST, trained U-Nets and Stable Diffusion." },
    { num: "03", head: "Main finding", body: "New images peak just above the fine window: 1.22 fine windows on hierarchies and FashionMNIST." },
  ]);
  s.addNotes("Fine window: the noise level at which the sampler decides which exact training image it is heading to.\nThe main finding holds at core width kappa = 0.5.");
}

// ------------------------------------------------------------------------------------------------ 3. motivation
{
  const s = light("Motivation");
  txt(s, "Realistic samples.", { x: 48, base: 165, size: 27, font: SERIF });
  txt(s, "New combinations.", { x: 48, base: 203, size: 27, font: SERIF, italic: true });
  txt(s, "When does novelty emerge?", { x: 48, base: 240, size: 27, font: SERIF });
  txt(s, "A perfectly trained diffusion model only copies its training set. Smoothing its score makes new samples, and the timing decides between new images and ghosts.",
    { x: 48, base: 316, size: 12, color: C.body, w: 600, ls: 19, lines: 2 });
  s.addNotes("The team pilot ran 1.6 million trials of the exact score and found zero new outputs.\nSmoothing too early blends classes; smoothing too late copies.");
}

// ------------------------------------------------------------------------------------------------ 4. prior work
{
  const s = light("Motivation and prior works", "Two lines of work, one open question");
  box(s, 49, 115, 304, 212);
  box(s, 367, 115, 304, 212);
  txt(s, "How novelty arises", { x: 63, base: 146, size: 17, font: SERIF, bold: true, color: C.blue, w: 280 });
  txt(s, "When features emerge", { x: 381, base: 146, size: 17, font: SERIF, bold: true, color: C.rust, w: 280 });
  const col = (x, items) => {
    let base = 169;
    for (const [head, body, lines] of items) {
      txt(s, head, { x, base, size: 11, bold: true, w: 276 });
      txt(s, body, { x, base: base + 17, size: 11, color: C.body, w: 276, ls: 17, lines });
      base += 17 + 17 * lines + 14;
    }
  };
  col(63, [["Kamb & Ganguli, 2024", "Locality and equivariance let an ideal denoiser make new images as patch mosaics.", 2],
           ["Chen, 2025", "Smoothing the empirical score interpolates between training points. We use his S-PL smoother and time its switch.", 3]]);
  col(381, [["Li & Chen, 2024; Biroli et al., 2024", "Features appear in narrow noise windows. Samples first commit to a class, then collapse onto training points.", 3],
            ["The gap", "Nobody has timed smoothing against these windows. Chen leaves the switch time open.", 2]]);
  s.addNotes("arXiv: Kamb & Ganguli 2412.20292; Chen 2502.19499; Li & Chen 2403.01633; Biroli et al. 2402.18491.\nOur literature check found the onset timing law for S-PL apparently new; Chen lists it as future work.");
}

// ------------------------------------------------------------------------------------------------ 5. research question
{
  const s = dark();
  txt(s, "RESEARCH QUESTION", { x: 48, base: 115, size: 9, bold: true, color: C.orangeLt, cs: 0.6 });
  txt(s, "Does creativity itself have a critical window?", { x: 48, base: 175, size: 40.5, font: SERIF, color: C.onDark, w: 600, ls: 54, lines: 2 });
  txt(s, "Hypothesis: smoothing makes new in-class samples only between the class decision and the image decision. Support: new images peak at an onset that tracks the fine window.",
    { x: 48, base: 265, size: 12, color: C.onDark2, w: 600, ls: 19, lines: 2 });
  s.addNotes("Critical window: the noise level at which the sampler commits to one value of a feature (Li & Chen).\nWe ask whether the moment to switch on smoothing is itself such a window.");
}

// ------------------------------------------------------------------------------------------------ 6. formulation
{
  const s = light("Theory", "Formulation and intuition");
  txt(s, "MODEL AND NOTATION", { x: 48, base: 123, size: 9, color: C.muted, cs: 0.6 });
  txt(s, [
    { text: "x = y + r·z,  z ~ N(0, I)", options: { breakLine: true } },
    { text: "D(x) = Σ_k w_k y_k,  w_k ∝ exp(−|x − y_k|² / 2r²)", options: { breakLine: true } },
    { text: "exact score above the onset r₀, S-PL below" },
  ], { x: 48, base: 141, size: 12, font: MONO, w: 400, ls: 18, lines: 3 });
  txt(s, "MAIN EQUATION", { x: 48, base: 206, size: 9, color: C.muted, cs: 0.6 });
  txt(s, [
    { text: "window      r_w = h / √(ln K)", options: { breakLine: true } },
    { text: "peak onset  r₀  ≈ 1.2 r_w" },
  ], { x: 48, base: 223, size: 12, font: MONO, w: 400, ls: 18, lines: 2 });
  box(s, 463, 115, 208, 182);
  txt(s, "Intuition", { x: 477, base: 146, size: 17, font: SERIF, bold: true, color: C.blue, w: 180 });
  txt(s, "An image is decided once its K look-alikes, each a half-gap h away, stop competing: K·exp(−h²/r²) = 1.",
    { x: 477, base: 166, size: 11, color: C.body, w: 182, ls: 17, lines: 4 });
  txt(s, "Equal spacing, a deterministic sampler, and a fixed nearest pair after the onset.",
    { x: 477, base: 246, size: 11, color: C.body, w: 182, ls: 17, lines: 3 });
  s.addNotes("r is the noise level. D is the exact denoiser, a posterior average of training images. S-PL is Chen's smoothed piecewise-linear score: around each image a copy zone of width kappa r, and a straight blend between them.\nh is half the distance to the nearest competing image and K the number of competitors. The window law is Theorem 7; the 1.2 is the measured interpolation peak.");
}

// ------------------------------------------------------------------------------------------------ 7. windows diagram
{
  const s = light("Theory", "Predicted critical windows");
  txt(s, "COARSE WINDOW", { x: 176, base: 126, size: 9, bold: true, color: C.blue, cs: 0.6, w: 150 });
  txt(s, "FINE WINDOW", { x: 401, base: 126, size: 9, bold: true, color: C.rust, cs: 0.6, w: 150 });
  box(s, 175, 133, 151, 61, { fill: C.blue, line: null, r: 0.05 });
  box(s, 400, 133, 151, 61, { fill: C.rust, line: null, r: 0.05 });
  txt(s, "Class · r ≈ 4.2", { x: 187, base: 168, size: 12, color: C.onDark, w: 130 });
  txt(s, "Image · r ≈ 2.1", { x: 412, base: 168, size: 12, color: C.onDark, w: 130 });
  s.addShape(pres.shapes.LINE, { x: IN(48), y: IN(206), w: IN(624), h: 0, line: { color: C.ink, width: 1, endArrowType: "triangle" } });
  txt(s, "t = T · pure noise", { x: 48, base: 222, size: 9, color: C.muted, w: 150 });
  txt(s, "reverse diffusion", { x: 285, base: 222, size: 9, color: C.muted, w: 150, align: "center" });
  txt(s, "t = 0 · sample", { x: 522, base: 222, size: 9, color: C.muted, w: 150, align: "right" });
  txt(s, [{ text: "New images peak between the two windows, at about 1.2 fine windows." }],
    { x: 48, base: 261, size: 11, color: C.body, w: 290, ls: 17, lines: 2 });
  txt(s, "This needs the class window at least 1.6 fine windows up. FashionMNIST has 2.0.",
    { x: 372, base: 261, size: 11, color: C.body, w: 290, ls: 17, lines: 2 });
  s.addNotes("Numbers are FashionMNIST (Sneaker, Sandal, Shirt, Coat; 6,000 per class): group window 9.19, class 4.22, image 2.10.\nBefore the class window the sampler has not chosen a class, so a blend can cross classes. After the image window it has chosen its image, so it copies.");
}

// ------------------------------------------------------------------------------------------------ 8. window law check
plotSlide("Theory", "Windows from distances", path.join(OUT, "gate2_windows.png"),
  "Distances alone predict all 91 measured windows, with slope 1.03 and correlation 0.999.",
  "Each window is measured as the noise level where the source's average posterior weight falls halfway to chance.\nThe prediction uses only pairwise distances, with no sampling. Fine windows land within 7%; all 91 at 0.87 to 1.33 times the prediction.");

// ------------------------------------------------------------------------------------------------ 9. what we prove
{
  const s = light("Theory", "What we prove");
  threeCards(s, 118, 175, [
    { num: "01", head: "Window law", body: "As competitors grow, the image decision becomes a sharp switch at h/√(ln K)." },
    { num: "02", head: "Safe band", body: "For any group structure, a band of onsets gives new samples and keeps the group." },
    { num: "03", head: "Best onset", body: [{ text: "For one gap the best onset is", options: { breakLine: true } }, { text: "r₀* = 2a/(κ + √(κ² + 2q)),", options: { breakLine: true } }, { text: "which is 0.60a at κ = 0.5." }] },
  ]);
  s.addNotes("01: Theorem 7 (Davin), proved for equally spaced competitors.\n02: Theorems 5.1 and 8.1 of Kitty's theory report, for the box smoother. No bound fails in 140 exact runs; the multilevel result already holds at level ratio 10, where the certificate asks for 94.\n03: Theorem 3 (Davin), where q depends only on the copy tolerance. The interpolation peak at 1.2 fine windows on real data is measured, not proved.");
}

// ------------------------------------------------------------------------------------------------ 10. toy dataset
{
  const s = light("Toy experiments", "A two-scale toy dataset");
  txt(s, "D = {−A−a, −A+a, A−a, A+a}", { x: 48, base: 124, size: 12, font: MONO, w: 400 });
  txt(s, "Group A", { x: 48, base: 157, size: 11, bold: true, color: C.blue, w: 100 });
  txt(s, "Group B", { x: 572, base: 157, size: 11, bold: true, color: C.rust, w: 100, align: "right" });
  s.addShape(pres.shapes.LINE, { x: IN(48), y: IN(182), w: IN(624), h: 0, line: { color: C.ink, width: 2 } });
  for (const [cx, col] of [[94, C.blue], [104, C.blue], [615, C.rust], [625, C.rust]])
    s.addShape(pres.shapes.OVAL, { x: IN(cx - 4.5), y: IN(177.5), w: IN(9), h: IN(9), fill: { color: col }, line: { type: "none" } });
  txt(s, "−A−a, −A+a  ·  fine gap = 2a", { x: 48, base: 201, size: 9, color: C.ink, w: 200 });
  txt(s, "A−a, A+a  ·  fine gap = 2a", { x: 472, base: 201, size: 9, color: C.ink, w: 200, align: "right" });
  s.addShape(pres.shapes.LINE, { x: IN(104), y: IN(225), w: IN(161), h: 0, line: { color: C.ink, width: 0.5, beginArrowType: "arrow" } });
  s.addShape(pres.shapes.LINE, { x: IN(455), y: IN(225), w: IN(160), h: 0, line: { color: C.ink, width: 0.5, endArrowType: "arrow" } });
  txt(s, "coarse separation ≈ 2A", { x: 285, base: 228, size: 9, color: C.ink, w: 150, align: "center" });
  box(s, 48, 256, 306, 73, { fill: C.protocol, line: null, r: 0.05 });
  box(s, 366, 256, 306, 73, { fill: C.metrics, line: null, r: 0.05 });
  txt(s, "Protocol", { x: 60, base: 282, size: 14, font: SERIF, bold: true, w: 280 });
  txt(s, "Metrics", { x: 378, base: 282, size: 14, font: SERIF, bold: true, w: 280 });
  txt(s, "A/a = 3 to 50. 8,000 trajectories at each of 40 onsets from 0.05a to 3A. κ = 0.25 to 2.",
    { x: 60, base: 298, size: 11, color: C.body, w: 284, ls: 16, lines: 2 });
  txt(s, "Novelty I: ends 0.05a or more from both points of a pair. Retention: ends in its own group.",
    { x: 378, base: 298, size: 11, color: C.body, w: 284, ls: 16, lines: 2 });
  s.addNotes("Exact score above the onset, S-PL below. Script plan_toy.py; closed forms in Theorem 3.\nStructure retention is 1 minus the coarse damage L.");
}

// ------------------------------------------------------------------------------------------------ 11-14. toy plots
plotSlide("Toy experiments", "Exact-score baseline", path.join(OUT, "fig1_schematic.png"),
  "The exact score sends every trajectory to a training point. S-PL from 0.6a leaves 27% between them.",
  "Left: the exact score throughout, 0% of trajectories end between two training points. Right: exact above r0 = 0.6a, S-PL with kappa = 0.5 below; 27% end between the two points of a pair.");

plotSlide("Toy experiments", "Smoothing onset and strength", path.join(OUT, "plan_toy_phase_A10_I_pair_005.png"),
  "The closed form r₀* = 2a/(κ + √(κ² + 2q)) gives the peak, 0.60a at κ = 0.5, within 5% of simulation.",
  "Colour: interpolation share, onset on x and core width kappa on y, at A/a = 10. Lines: the closed-form best onset and r0 = a/kappa, where the blend zone closes.\nLeft panel smooths inside pairs only; right panel smooths every gap, and the grey region marks coarse damage above 0.1.\nStarting at the best onset gives 28% in-between samples; smoothing from the very start gives at most 0.5%.");

{
  const s = light("Toy experiments", "Sensitivity to scale separation");
  box(s, 48, PY, 307, PH, { round: false });
  box(s, 366, PY, 307, PH, { round: false });
  picture(s, path.join(OUT, "fig_story_toy_I.png"), 48, PY, 307, PH, 6, "Interpolation against onset for A/a = 3, 10, 50");
  picture(s, path.join(OUT, "fig_story_toy_L.png"), 366, PY, 307, PH, 6, "Coarse damage against onset when every gap is smoothed");
  caption(s, "From A/a = 3 to 50 the peak stays at 0.57a to 0.63a. Smoothing every gap passes 10% damage by 0.17a.");
  s.addNotes("Left: the team's S-PL rule on the two nearest points; the curves for A/a = 3, 10 and 50 lie on top of each other. Its coarse damage stays below 0.08 at every onset.\nRight: S-PL applied to every gap, the central one included, damages 14% of samples at 0.5a at any separation (A5).\nSo the scale ratio moves nothing; what matters is whether the coarse gap gets smoothed.");
}

plotSlide("Toy experiments", "Scale separation when A ≈ a", path.join(OUT, "fig_close_scales.png"),
  "Damage stays under the limit down to class distances 1.3 to 1.4 times the within-class distance.",
  "Who: Davin (T5).\nGaussian hierarchies in 32 dimensions: 2 groups, 2 or 8 classes per group, kappa = 0.5. The x-axis is the typical distance between classes over the typical distance within a class, sqrt(1 + R^2) for separation ratio R.\nLeft: damage at the interpolation peak passes the 0.1 limit below 1.31 for 2 classes (0.104 at 1.22) and below 1.41 for 8 classes (0.104 at 1.31). That matches the rule that the class window must sit about 1.6 fine windows up.\nRight: where the limit binds, the best interpolation under it is at most 0.09 below the peak, 0.60 against 0.68 at 1.12 with 2 classes.\nThe four-point toy cannot go this close: at A = a its two inner points coincide.",
  "Class damage and interpolation against the class distance over the within-class distance, for 2 and 8 classes");

plotSlide("Toy experiments", "A hierarchy toy", path.join(OUT, "fig_story_e2.png"),
  "At 0.72 fine half-gaps 15% of samples fill the fine gap and only 1% reach the coarse gap.",
  "Who: Emmanuel (E1 to E3), on Chen's S-PL.\nHierarchy at plus or minus 4, plus or minus 1: fine half-gap 1, coarse half-gap 3, kappa = 0.5. The shaded band is the interpolation peak of 0.7 to 0.9 half-gaps found in every dimension.");

// ------------------------------------------------------------------------------------------------ 15. setup
{
  const s = light("Experiments", "Setup and evaluation");
  threeCards(s, 118, 161, [
    { head: "Model and data", headColor: C.blue, body: "Exact empirical score on 16 Gaussian hierarchies and FashionMNIST (4 classes, 100 to 6,000 per class). 22 trained U-Nets. Stable Diffusion 1.5." },
    { head: "Intervention", headColor: C.blue, body: "Exact score above the onset, S-PL below. Onsets on a grid of 27% to 30% steps, κ = 0.5 and 1. Prompt switching in Stable Diffusion." },
    { head: "Evaluation", headColor: C.blue, body: "Interpolation I and class damage L against the exact completion. Best onset: the most I with L ≤ 0.1. A blend detector for realism." },
  ], { headBase: 147, lines: 6 });
  s.addNotes("FashionMNIST classes: Sneaker, Sandal | Shirt, Coat (two groups). Damage on images: a classifier label that differs from the exact sampler's from the same start.\nThe team's sampling rule allows only the trained network at sampling time, so the exact-score runs are the theory layer.");
}

// ------------------------------------------------------------------------------------------------ 16. qualitative
{
  const s = light("Experiments", "Qualitative comparison");
  const heads = [["Exact score", C.blue], ["Peak onset", C.ink], ["Early onset", C.ink]];
  const files = ["exact", "best", "early"].map((k) => path.join(OUT, `fig_story_samples_${k}.png`));
  [48, 260, 472].forEach((x, i) => {
    txt(s, heads[i][0], { x, base: 133, size: 17, font: SERIF, bold: true, color: heads[i][1], w: 200 });
    box(s, x, 140, 201, 177, { round: false });
    picture(s, files[i], x, 140, 201, 177, 10, `Six matched-seed FashionMNIST samples, ${heads[i][0].toLowerCase()}`);
  });
  txt(s, "Orange frame: new image", { x: 472, base: 331, size: 9, color: C.muted, w: 201, align: "right" });
  caption(s, "From the same 24 noises: 0 new images, then 19 with no class change, then 17 with 6 class changes.");
  s.addNotes("Same six starting noises in every column (the first 6 of 24; counts are over all 24).\nPeak onset: S-PL from 1.22 fine windows (r = 2.56), the median interpolation peak over both data families. This set's own best onset under the damage limit is 0.89 fine windows (r = 1.87). Early onset: from 3 fine windows (r = 6.3), above the class window.\nNew image: farther than 2.5% of the gap from its nearest training image. Class change: the nearest training image is in a different class from the exact sampler's.");
}

// ------------------------------------------------------------------------------------------------ 17. quantitative table
{
  const s = light("Experiments", "Quantitative results");
  box(s, 48, PY, 625, PH, { round: false });
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.ink, fontSize: 10, fill: { color: C.light } } });
  const cell = (t, o = {}) => ({ text: t, options: Object.assign({ color: C.body, fontSize: 11 }, o) });
  const rows = [
    ["Setting", "Runs", "Window measured", "Window predicted", "Best onset measured", "Best onset predicted"].map(hdr),
    [cell("Four-point toy", { color: C.ink }), cell("5"), cell("1.02a to 1.08a"), cell("0.95a"), cell("0.57a to 0.63a"), cell("0.60a")],
    [cell("Gaussian hierarchies", { color: C.ink }), cell("16"), cell("0.30 to 0.32"), cell("0.28 to 0.30"), cell("0.33 to 0.43"), cell("0.33 to 0.41")],
    [cell("FashionMNIST", { color: C.ink }), cell("11"), cell("1.89 to 3.18"), cell("1.84 to 3.14"), cell("1.30 to 2.71"), cell("1.10 to 2.71")],
    [cell("Stable Diffusion", { color: C.ink }), cell("4 pairs"), cell("1.33 to 3.55"), cell("–"), cell("–"), cell("–")],
  ];
  const line = { type: "solid", pt: 0.75, color: C.border }, none = { type: "none" };
  rows.forEach((r, i) => r.forEach((c) => { c.options.border = [i === 0 ? none : none, none, line, none]; c.options.valign = "middle"; c.options.margin = [3, 6, 3, 6]; }));
  s.addTable(rows, { x: IN(62), y: IN(PY + 18), w: IN(597), colW: [140, 55, 100, 100, 101, 101].map(IN), rowH: IN(34), fontFace: SANS, autoPage: false });
  caption(s, "Predicted best onsets match in 51 of 54 runs. The fine window alone lands within one grid step in 48.");
  s.addNotes("kappa = 0.5. Windows in units of a for the toy and of noise level r elsewhere.\nBest onset predicted: the exact solution of the S-PL flow from the exact sampler's state at each onset. The three misses are one grid step each.\nStable Diffusion: commit levels from prompt switching, 8 seeds per pair (helicopter x cat 3.55, dragon x donkey 1.88, cat x dog 1.82, labrador x poodle 1.33). Its best-onset cells stay empty because the two-prompt gate mixes images with no smoothing.");
}

// ------------------------------------------------------------------------------------------------ 18-22. result plots
plotSlide("Experiments", "Interpolation peak by class", path.join(OUT, "gate2_best_onset.png"),
  "Each class's interpolation peak follows its own fine window. At κ = 0.5 it sits at 1.22 fine windows.",
  "Each dot is one class in one training set. Over 202 classes the interpolation peak follows the class's fine window with slope 1.01.\nWithin FashionMNIST the slope is 0.86. From 100 to 6,000 images per class the fine window falls from 3.18 to 2.10 and the peak moves with it.");

plotSlide("Experiments", "Class closeness", path.join(OUT, "fig3_selectivity.png"),
  "The peak stays at the fine window. The damage limit falls to 0.65 fine windows when classes touch.",
  "Damage limit: the latest onset with L at most 0.1. With 21% of nearest pairs across classes it sits at 0.65 fine windows; with 3% at 2.46.\nOne onset keeps the class and blends within it only if the class window sits at least 1.6 fine windows up.");

plotSlide("Experiments", "Many independent features", path.join(ASSETS, "figR3_partners.png"),
  "Whole-example blending needs same-pattern partners: 62 per pattern fill 20% of features with no invalid samples.",
  "Who: Daniel (Experiment A).\nWith 16 independent features a random list of 4,000 puts 38% of samples in gaps between modes. Blending whole examples works only when a sample's nearest examples share all its coarse features.");

plotSlide("Experiments", "Trained networks", path.join(OUT, "fig7_learned.png"),
  "22 trained U-Nets leave the exact score at 1.05 to 1.40 fine windows, around the interpolation peak.",
  "Who: Davin (D1 to D5, F1 to F9).\nThree initialisation seeds of the 100-per-class net switch at 1.32 to 1.33 fine windows.\nProposition 12 predicts 0.90 to 1.13 fine windows: the exact gain rises about 100-fold below the fine window, and a network's gain stays below 3.\nUsing the U-Net below the onset lifts the best interpolation under the damage limit from 0.70 to 0.99.\nThat this switch is where networks get new images is our reading; the switch point itself is measured.");

plotSlide("Experiments", "Stable Diffusion", path.join(OUT, "fig8_sd_commit.png"),
  "Commit levels run coarse to fine: helicopter vs cat 3.55, cat vs dog 1.82, labrador vs poodle 1.33.",
  "Who: Emmanuel (prompt switching, per-patch gate), Davin (8-seed intervals).\nOur 8-seed levels with 90% intervals: helicopter vs cat 3.55 (3.19 to 3.99), dragon vs donkey 1.88 (1.70 to 2.06), cat vs dog 1.82 (1.65 to 2.01), labrador vs poodle 1.33 (1.27 to 1.40).\nThe team's levels are first crossings of one half: 3.7, 2.12 and 1.59. The same crossing on our seeds gives 3.45, 1.99 and 1.31. Labrador vs poodle sits 18% below the team's value; we used 25 sampling steps, the team 50.\nOrder matters: cat then dog commits at 2.73, dog then cat at 1.21.\nDivided by each pair's commit level, three pairs fall on one retention curve within 0.12. Cat vs dog sits 0.33 off it because its order effect doubles the width of its transition.");

// ------------------------------------------------------------------------------------------------ 23. realism
{
  const s = light("Experiments", "Realism");
  box(s, 48, PY, 307, PH, { round: false });
  box(s, 366, PY, 307, PH, { round: false });
  picture(s, path.join(OUT, "fig_story_blends.png"), 48, PY, 307, PH, 6, "S-PL blends of nearest same-class FashionMNIST pairs");
  txt(s, "17%", { x: 386, base: 186, size: 54, font: SERIF, color: C.rust, w: 130 });
  txt(s, "of S-PL blends pass a blend detector", { x: 386, base: 208, size: 11, color: C.body, w: 270 });
  txt(s, "90%", { x: 386, base: 268, size: 54, font: SERIF, color: C.blue, w: 130 });
  txt(s, "of unseen real images pass", { x: 386, base: 290, size: 11, color: C.body, w: 270 });
  caption(s, "S-PL blends read as cross-fades. Midpoint blends pass 8 times as often with 3,000 images per class as with 30.");
  s.addNotes("C9 and T9. The detector is trained to tell real images from double exposures.\nS-PL explains when to smooth; trained networks show how to smooth well.");
}

// ------------------------------------------------------------------------------------------------ 24. future
{
  const s = light("Future extensions / directions", "Where we go next");
  for (const y of [113, 159, 212, 269]) s.addShape(pres.shapes.LINE, { x: IN(48), y: IN(y), w: IN(624), h: 0, line: { color: C.border, width: 0.75 } });
  const rows = [
    ["Theory", 143, "Coarse damage has no formula → prove the best onset lies between fixed multiples of the fine window."],
    ["Experiments", 189, "No best onset in Stable Diffusion yet → test Emmanuel's gain cap on trained networks and on Stable Diffusion."],
    ["Evaluation", 243, "Blends pass the detector 17% of the time → a realism measure beyond cross-fades, and more seeds per trained net."],
  ];
  for (const [head, base, body] of rows) {
    txt(s, head, { x: 48, base, size: 17, font: SERIF, bold: true, color: C.blue, w: 150 });
    txt(s, body, { x: 201, base: base - 6, size: 11, color: C.body, w: 470, ls: 17, lines: 2 });
  }
  s.addNotes("Theory: Conjecture 6 (coarse loss rises with the onset) holds in all 24 groups tested but is unproved; the case where the nearest pair changes during the flow is also open.\nGain cap: cap the network's push toward an image at S-PL's gain, so smoothing needs no training data at sampling time.");
}

// ------------------------------------------------------------------------------------------------ 25. closing
{
  const s = dark();
  txt(s, "CLOSING", { x: 48, base: 115, size: 9, bold: true, color: C.orangeLt, cs: 0.6 });
  txt(s, "Creativity has a critical window.", { x: 48, base: 180, size: 45, font: SERIF, color: C.onDark, w: 624 });
  txt(s, "It opens once the class is decided and closes when the image is. Distances predict it, and trained networks already smooth inside it.",
    { x: 48, base: 250, size: 12, color: C.onDark2, w: 560, ls: 19, lines: 2 });
  txt(s, "Questions", { x: 55, base: 333, size: 12, color: C.onDark2, w: 200 });
  s.addNotes("Measured: trained networks stop following the exact score at 1.05 to 1.40 fine windows. Reading that switch as the source of their creativity is our interpretation, and the data are consistent with it.");
}

pres.writeFile({ fileName: FILE }).then(() => {
  // folder entries in the zip break cloud imports such as Google Slides
  require("child_process").execSync(`zip -dq "${FILE}" '*/' || true`);
  console.log("wrote", FILE, n, "slides");
});
