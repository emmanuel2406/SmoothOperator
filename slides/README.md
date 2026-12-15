# Team slides

- `Smooth_Operator_Final_Presentation_filled.pptx`: the final presentation. The paper's Stable Diffusion paragraphs
  (§4.2) currently point to its slides 28–32.
- `Smooth_Operator_Final.pptx`: the deck built by `build_deck.js` (Node; `npm install` first) from the images in
  `assets/`. `prep_figs.py <png> ...` writes margin-trimmed copies to `assets/trim/`.
- `fill_team_deck.py`: fills the team template with numbers from `depth/out/`. It reads two input files from
  machine-specific paths set at its top: edit those before running it.
