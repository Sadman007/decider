---
version: 1
slug: "static-index-html"
primary_target: "static/index.html"
related_targets: []
---

# Surface Brief: EG2 Decision Workbench (`static/index.html`)

- **Scope & Mode:** Single-page local web workbench (`Operate` mode, code-led).
- **Audience & Job:** Local ML / ODML engineer interactively testing MediaPipe `DecisionMaker` on `embeddinggemma-2-text-270m.litertlm` across RTX 3060 GPU (WebGPU/Vulkan) and CPU (XNNPACK) delegates.
- **Constraints:** Genuinely simple and bloat-free; 100% local (`http://127.0.0.1:8000`); zero decorative clutter or nested cards; all 5 modes (`Choice`, `Boolean`, `Score`, `Schema`, `Few-Shot`) immediately usable with realistic one-click presets, real calibrated probabilities, live prewarm/eval latency, and GPU/CPU toggle.

## Direction contract

- **THESIS:** Treats an on-device single-pass ML decision engine like a tactile 1980s boxed-software reference manual rather than a dark SaaS AI playground or cliché green CRT terminal—every DecisionMaker primitive owns a crisp color-indexed fore-edge tab and calibrated mechanical readout with zero bloat.
- **OWN-WORLD:** Milk-acetate cardstock reading leaf (`#EBE8DF` ground, `#F5F3EC` input field, `#E3DFD3` secondary strip) framed over a full-strength active section board hue (`#E8C12E` chrome yellow for Choice, `#E66B24` oxide orange for Boolean, `#5B9B4C` grass for Score, `#1B8A7A` teal for Schema, `#2D5AA6` ultramarine for Few-Shot), `#1D1D1B` print ink with crisp 1.5px rules, `#D63321` vermilion errata slips for errors, `Archivo Narrow` bold condensed headings, `Source Serif 4` crisp body text, and `JetBrains Mono` tabular numerics. Every state transition uses a crisp 90ms `steps(2)` mechanical hinge—no slushy easing curves, no gradients, no drop shadows.
- **STORY:** The user immediately sees which delegate is live (GPU RTX 3060 vs CPU) and its real ms latency, flips between the five DecisionMaker modes via the stepped right-edge tab rail, edits a realistic preset or pastes their own input, hits Evaluate (or `Ctrl+Enter`), and reads exact calibrated probabilities, confidence, and timing in a single uncluttered glance.
- **FIRST VIEWPORT:** Full-viewport framed manual leaf (`max-width: 1280px` centered inside the active section-hue board margin) with the 5 stepped color-coded mode tabs extending down the right fore edge (collapsing to a clean top tab bar on narrow viewports). Inside the leaf: a single compact 56px top bar (title + GPU/CPU segmented delegate switch + live eval/prewarm ms readout), a balanced 2-column workspace (left: active mode heading, input textarea, compact editable criteria/rubric/examples rows, optional threshold/prior toggle, Prewarm + primary section-hued Evaluate action; right: large winning verdict/score readout, ranked probability bar rows with tabular values, and inline error slip if needed), and a 36px footer strip naming the loaded `.litertlm` model and active backend.
- **FORM:** Boxed-Software Reference Manual (`rw-manual-acetate-tab-board`, winning challenger), seed:49f097afb90c0658.
- **FINISH:** unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.
