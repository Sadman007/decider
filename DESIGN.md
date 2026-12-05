---
name: EG2 Decision Workbench
description: Tactile 1980s boxed-software reference manual for on-device MediaPipe DecisionMaker inference.
colors:
  choice: "#E8B923"
  boolean: "#C44D16"
  score: "#357336"
  schema: "#116E6B"
  fewshot: "#234B96"
  errata: "#BE2B1A"
  desk: "#2A2926"
  paper: "#EAE6DC"
  paper-top: "#EDEAE1"
  paper-bottom: "#E5E0D4"
  paper-field: "#F5F2EA"
  paper-band: "#E1DCD0"
  ink: "#1D1D1B"
  ink-muted: "#52504A"
  ink-inverse: "#FFFFFF"
  rule: "#B8B3A5"
  field-border: "#8D887C"
  bar-muted: "#4E4C44"
typography:
  display:
    fontFamily: "'Archivo Narrow', 'Arial Narrow', sans-serif"
    fontSize: "36px"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "0.01em"
  headline:
    fontFamily: "'Archivo Narrow', 'Arial Narrow', sans-serif"
    fontSize: "26px"
    fontWeight: 700
    lineHeight: 1
    letterSpacing: "0.02em"
  title:
    fontFamily: "'Archivo Narrow', 'Arial Narrow', sans-serif"
    fontSize: "24px"
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: "0.02em"
  action:
    fontFamily: "'Archivo Narrow', 'Arial Narrow', sans-serif"
    fontSize: "17px"
    fontWeight: 700
    letterSpacing: "0.05em"
  tab:
    fontFamily: "'Archivo Narrow', 'Arial Narrow', sans-serif"
    fontSize: "15px"
    fontWeight: 700
    letterSpacing: "0.09em"
  body:
    fontFamily: "'Source Serif 4', Georgia, serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.48
    letterSpacing: "0em"
  label:
    fontFamily: "'Archivo Narrow', 'Arial Narrow', sans-serif"
    fontSize: "13px"
    fontWeight: 700
    letterSpacing: "0.06em"
  metric:
    fontFamily: "'JetBrains Mono', ui-monospace, monospace"
    fontSize: "26px"
    fontWeight: 600
    fontFeature: "tnum"
  mono:
    fontFamily: "'JetBrains Mono', ui-monospace, monospace"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1.45
    fontFeature: "tnum"
  mono-sm:
    fontFamily: "'JetBrains Mono', ui-monospace, monospace"
    fontSize: "12px"
    fontWeight: 500
    fontFeature: "tnum"
rounded:
  xs: "3px"
  sm: "4px"
  md: "5px"
  lg: "6px"
  tab: "7px"
  full: "50%"
spacing:
  2xs: "4px"
  xs: "6px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
  gutter: "42px"
components:
  button-primary:
    backgroundColor: "{colors.choice}"
    textColor: "{colors.ink}"
    typography: "{typography.action}"
    rounded: "{rounded.md}"
    padding: "10px 18px"
  button-primary-hover:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
  button-secondary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    typography: "{typography.action}"
    rounded: "{rounded.md}"
    padding: "10px 18px"
  button-secondary-hover:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
  delegate-button:
    backgroundColor: "{colors.paper-field}"
    textColor: "{colors.ink}"
    typography: "{typography.mono-sm}"
    padding: "6px 12px"
  delegate-button-active:
    backgroundColor: "{colors.choice}"
    textColor: "{colors.ink}"
  preset-chip:
    backgroundColor: "{colors.paper-band}"
    textColor: "{colors.ink}"
    typography: "{typography.mono-sm}"
    rounded: "{rounded.xs}"
    padding: "4px 9px"
  preset-chip-active:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
  fore-edge-tab:
    backgroundColor: "{colors.choice}"
    textColor: "{colors.ink}"
    typography: "{typography.tab}"
    height: "92px"
  input-field:
    backgroundColor: "{colors.paper-field}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.sm}"
    padding: "9px 11px"
  verdict-box:
    backgroundColor: "{colors.paper-field}"
    textColor: "{colors.ink}"
    rounded: "{rounded.md}"
    padding: "15px 18px"
  verdict-chip:
    backgroundColor: "{colors.choice}"
    textColor: "{colors.ink}"
    typography: "{typography.metric}"
    rounded: "{rounded.sm}"
    padding: "6px 14px"
  verdict-chip-false:
    backgroundColor: "{colors.paper-band}"
    textColor: "{colors.ink}"
  probability-track:
    backgroundColor: "{colors.paper-band}"
    rounded: "{rounded.xs}"
    height: "18px"
  errata-slip:
    backgroundColor: "{colors.errata}"
    textColor: "{colors.ink-inverse}"
    typography: "{typography.mono}"
    rounded: "{rounded.sm}"
    padding: "10px 14px"
  icon-remove:
    textColor: "{colors.ink-muted}"
    rounded: "{rounded.sm}"
    width: "28px"
    height: "32px"
  icon-remove-hover:
    backgroundColor: "{colors.errata}"
    textColor: "{colors.ink-inverse}"
  tape-row:
    backgroundColor: "{colors.paper-band}"
    textColor: "{colors.ink}"
    typography: "{typography.mono-sm}"
    rounded: "{rounded.xs}"
    padding: "5px 8px"
---

# Design System: EG2 Decision Workbench

## Overview

**Creative North Star: "The Boxed-Software Reference Manual"**

EG2 Decision Workbench treats an on-device single-pass machine learning engine like a tactile 1980s boxed-software reference manual opened flat on a dark work desk. Instead of a dark SaaS playground or a glowing green CRT cliché, every MediaPipe `DecisionMaker` primitive owns a color-indexed fore-edge section tab, an uncoated milk-acetate reading leaf, crisp 1px and 1.5px print ink rules, and calibrated tabular readouts.

The shipped build grounds the reading leaf over a dark matte binder-cloth desk (`#2A2926`) rather than a full-bleed colored viewport frame as initially sketched, anchoring the active section hue along the leaf's 5px right spine edge and stepped fore-edge tab rail while framing the left edge with a 34px punched binder gutter. Every interaction is crisp and mechanical—a two-step `90ms steps(2, end)` snap with zero slushy easing, zero nested card stacks, and zero decorative clutter, honoring the product commitment to a genuinely simple, retro, bloat-free local workbench.

**Key Characteristics:**
- Tactile manual leaf resting on dark binder cloth with a left punched spine gutter and five color-coded right fore-edge tabs.
- Mode-indexed color system (`html[data-mode]`) where one active section hue governs primary actions, verdict badges, and winning meters at a time.
- Strict three-voice typography pairing condensed print headings (`Archivo Narrow`), readable book serif prose (`Source Serif 4`), and tabular monospace telemetry (`JetBrains Mono`).
- Flat interior UI surfaces separated exclusively by 1px and 1.5px ink rules and subtle cardstock tonal bands, reserving physical depth for the binder shell itself.
- Two-step mechanical motion (`90ms steps(2, end)`) across buttons, tabs, borders, and probability bars, disabled cleanly under reduced motion.

## Colors

Warm uncoated cardstock neutrals and deep print ink carry the entire reading surface, while five mode-indexed divider hues and a single vermilion errata red signal section context, winning verdicts, and errors.

### Primary
- **Chrome Yellow** (`choice`, `#E8B923`): Default active section hue for `Choice` mode (`--hue-choice` / `--section-bg`). Applied to the Choice fore-edge tab, right-edge leaf stripe, active delegate button, primary `Evaluate` button, winning verdict chip, winning probability bar fill, text selection, and focused input outline. Paired with Print Ink (`#1D1D1B`, 9.16:1 contrast).

### Secondary
- **Oxide Orange** (`boolean`, `#C44D16`): Active section hue for `Boolean` mode (`--hue-boolean`). Replaces `--section-bg` when `html[data-mode="boolean"]`. Paired with Paper White (`#FFFFFF`, 4.75:1 contrast).
- **Field Grass** (`score`, `#357336`): Active section hue for `Score` mode (`--hue-score`). Replaces `--section-bg` when `html[data-mode="score"]`. Paired with Paper White (`#FFFFFF`, 5.74:1 contrast).
- **Deep Teal** (`schema`, `#116E6B`): Active section hue for `Schema` mode (`--hue-schema`). Replaces `--section-bg` when `html[data-mode="schema"]`. Paired with Paper White (`#FFFFFF`, 6.06:1 contrast).
- **Binder Ultramarine** (`fewshot`, `#234B96`): Active section hue for `Few-Shot` mode (`--hue-fewshot`). Replaces `--section-bg` when `html[data-mode="fewshot"]`. Paired with Paper White (`#FFFFFF`, 8.34:1 contrast).

### Tertiary
- **Vermilion Errata** (`errata`, `#BE2B1A`): Reserved exclusively for inline errata error notices, destructive row-removal hover states, and inline text-link hover feedback (`--errata`). Paired with Paper White (`#FFFFFF`, 5.92:1 contrast).

### Neutral
- **Binder Cloth** (`desk`, `#2A2926`): Full-viewport outer desk ground (`--desk`) and the interior fill of the punched left-gutter binder holes.
- **Milk-Acetate Cardstock** (`paper`, `#EAE6DC`): Primary reading leaf ground (`--paper`), secondary button resting fill, and inverted hover text color on ink buttons.
- **Cardstock Crown** (`paper-top`, `#EDEAE1`) & **Cardstock Base** (`paper-bottom`, `#E5E0D4`): Top and bottom stops (`0%` and `100%`) of the subtle 180-degree uncoated paper gradient across the manual leaf.
- **Cream Field** (`paper-field`, `#F5F2EA`): Elevated-lightness paper tone for editable inputs, textareas, the verdict readout box, the resting delegate switch buttons, and the `270M` model tag.
- **Tonal Band** (`paper-band`, `#E1DCD0`): Recessed cardstock tone for the top header bar, footer strip, mobile inactive tabs, preset chips, monospace key inputs, rubric index badges, few-shot status bar, probability meter tracks, false verdict chips, and recent-run tape rows.
- **Print Ink** (`ink`, `#1D1D1B`): Primary body and display typography (`--ink`), primary structural borders (`--rule-strong`), active hover inversion ground for buttons and presets, Boolean threshold pin, focused field border, and `Choice` section ink (`--hue-choice-ink`). Achieves 13.55:1 contrast on Cardstock and 15.09:1 on Cream Field.
- **Graphite Ink** (`ink-muted`, `#52504A`): Secondary metadata (`--ink-muted`) including uppercase field labels, telemetry labels, verdict subtitles, empty-state prompts, remove icons at rest, tape output summaries, and footer copy (6.47:1 on Cardstock, 5.89:1 on Tonal Band).
- **Paper White** (`ink-inverse`, `#FFFFFF`): High-contrast inverse text token used for `--errata-ink` and the four dark section-ink bindings (`boolean`, `score`, `schema`, `fewshot`).
- **Hairline Rule** (`rule`, `#B8B3A5`): Secondary 1px dividers (`--rule`) separating the workspace columns, telemetry pairs, action bar, run tape, schema parts, footer strip, preset chips, and dashed empty readout border.
- **Warm Lead** (`field-border`, `#8D887C`): Resting stroke color for editable inputs, textareas, key badges, and numeric fields before darkening to Print Ink on focus.
- **Charcoal Bar** (`bar-muted`, `#4E4C44`): Non-winning probability bar fill inside Tonal Band tracks (6.29:1 non-text contrast against `#E1DCD0`), visually subordinated beneath the active section-hued winner bar.

### Named Rules
**The One Active Section Rule.** Exactly one mode hue governs the interior reading leaf at any moment via `html[data-mode]`, appearing only on the 5px right spine edge, active delegate segment, primary action button, winning verdict chip, winning probability bar fill, text selection, and focused input outline; all five hues appear simultaneously only on the fore-edge tab rail (and mobile top tab strip).

**The Contrast-Paired Ink Rule.** Every saturated section fill pairs strictly with its pre-verified ink token (`#1D1D1B` on Chrome Yellow at 9.16:1; `#FFFFFF` on Oxide Orange, Field Grass, Deep Teal, Binder Ultramarine, and Vermilion Errata at 4.75:1–8.34:1), and every light-hue fill is bounded by a 1.5px `#1D1D1B` print-ink rule so boundaries remain legible against cardstock.

## Typography

**Display Font:** Archivo Narrow (with `'Arial Narrow', sans-serif` fallback; self-hosted WOFF2 weights 600, 700)
**Body Font:** Source Serif 4 (with `Georgia, serif` fallback; self-hosted WOFF2 weights 400, 400 italic, 500, 600)
**Label/Mono Font:** JetBrains Mono (with `ui-monospace, monospace` fallback; self-hosted WOFF2 weights 400, 500, 600)

**Character:** Compact 1980s technical-manual authority meets effortless reading legibility—tall, tight condensed sans headings establish crisp mechanical landmarks, classic serif proportions carry natural-language inputs and rubric descriptions without fatigue, and tabular monospace locks every latency and probability figure into rigid vertical columns.

### Hierarchy
- **Display** (`700`, `36px`, `1`, `+0.01em`, uppercase): Winning decision verdict inside the readout verdict box (`billing`, `TRUE`, `2.87 / 3`).
- **Headline** (`700`, `26px` desktop / `22px` mobile, `1`, `+0.02em`, uppercase): Manual title in the top bar (`EG2 Decision`).
- **Title** (`700`, `24px`, `1.1`, `+0.02em`, uppercase): Primary pane headings (`Choice Routing`, `Boolean Check`, `Readout`).
- **Action** (`700`, `17px`, `+0.05em`, uppercase): Primary and secondary action buttons (`Evaluate`, `Prewarm`, `Fit Head`).
- **Tab** (`700`, `15px` desktop vertical / `13px` mobile horizontal, `+0.09em` desktop / `+0.04em` mobile, uppercase): Fore-edge and mobile section-divider tabs.
- **Body** (`400`, `16px` base / `15px` inputs / `14px` criteria descriptions, `1.48` base / `1.45` inputs / `1.38` descriptions): Human-authored input prompts, rubric levels, and empty-readout instructions.
- **Label** (`700`, `13px`, `+0.06em`, uppercase, Graphite Ink): Field group headings and readout section labels (`Input Text`, `Candidate Criteria`, `Recent Runs`).
- **Metric** (`600`, `26px`, `tabular-nums`, JetBrains Mono): Primary numeric badge inside the verdict chip (`94.2%`, `L3`).
- **Mono Readout** (`600` data / `400` multiline code, `13px`, `1.45`–`1.5`, `tabular-nums`, JetBrains Mono): Live telemetry values, ranked probability rows, schema headers, key-value keys, multiline schema/few-shot editors, and vermilion errata copy.
- **Mono Controls** (`500`–`600` interactive / `400` notes, `12px`, `11px` for telemetry labels and preset chips, `tabular-nums`, JetBrains Mono): Delegate switch, model tag, preset chips, inline threshold/temperature controls, text links, recent-run tape rows, and footer strip.

### Named Rules
**The Tabular Instrumentation Rule.** Every numeric telemetry value, latency readout, probability percentage, confidence score, threshold control, rubric index, and run-tape column sets `font-variant-numeric: tabular-nums` in JetBrains Mono so numbers never jitter across live GPU/CPU evaluations.

**The Three-Voice Separation Rule.** Archivo Narrow handles uppercase structural headings, tabs, field labels, and action buttons; Source Serif 4 handles human-authored text and criteria prose; JetBrains Mono handles all keys, parameters, telemetry, errata, and calibrated numbers—never swap these voices across roles.

## Layout

The entire workbench lives inside a single centered binder spread (`max-width: 1220px`) resting on the dark desk surround (`padding: 22px 20px`). On desktop, the outer binder frame pairs the reading leaf (`minmax(0, 1fr)`) with a fixed `52px` right fore-edge tab column. Inside the reading leaf, a three-row vertical grid (`auto 1fr auto`) stacks the compact top bar, the asymmetric two-column workspace (`minmax(0, 1.1fr)` configuration/input pane on the left, `minmax(0, 0.9fr)` calibrated readout pane on the right, separated by a `1px` hairline rule), and the bottom model/backend footer strip.

A decorative `34px` left binder gutter houses two recessed 16px punch holes and a rotated colophon; the top bar, input pane, and footer strip clear this spine with `42px` left padding (`24px` on the right). Vertical pane rhythm holds strictly to `16px` between major sections (`12px` between probability bars, `11px` within mode panels, `7px` between editable criteria rows, `4px`–`6px` within tightly coupled field labels and tape rows). Editable lists use fixed-anchor CSS grids so keys, numeric indices, and `28px` square remove buttons never shift: choice criteria rows use `98px minmax(0, 1fr) 28px`, ordered rubric rows use `28px minmax(0, 1fr) 28px`, few-shot class headers use `150px 1fr 28px`, and recent-run comparison tape rows use `44px 66px 72px minmax(0, 1fr)`.

At the single responsive breakpoint (`max-width: 900px`), the viewport switches to single-column flow (`8px` body padding), the binder gutter and right fore-edge rail hide, and a five-column horizontal tab strip (`repeat(5, 1fr)`) with `4px` mode-colored top accents appears directly beneath the top bar. The workspace stacks vertically with a `1.5px` ink divider between input and readout panes, choice criteria rows re-grid to place key and remove button above a full-width wrapping description, and secondary desktop hints (GPU hardware suffix, model load time, keyboard shortcut hint) hide to preserve compact mobile scanning.

## Elevation & Depth

This system pairs a tactile physical binder shell with strictly flat interior print surfaces. Outer depth exists solely to establish that the reading leaf and stepped index tabs are physical cardstock resting on a dark cloth desk; once inside the leaf border, all drop shadows, blurs, and gradients disappear completely, and hierarchy relies exclusively on 1px and 1.5px print rules plus three stepped cardstock tones (`paper-field` `#F5F2EA`, `paper` `#EAE6DC`, `paper-band` `#E1DCD0`).

### Shadow Vocabulary
- **Manual Leaf Frame** (`box-shadow: inset 0 1px 0 rgba(255, 253, 247, 0.72), inset 1px 0 0 rgba(255, 253, 247, 0.45), 0 3px 0 rgba(29, 29, 27, 0.45), 0 14px 32px rgba(0, 0, 0, 0.34)`): Combines top/left paper-bevel highlights, a 3px stacked-page edge, and soft ambient desk grounding around the outer reading leaf.
- **Recessed Punch Hole** (`box-shadow: inset 1px 2px 3px rgba(0, 0, 0, 0.58), 0 1px 0 rgba(255, 253, 247, 0.7)`): Gives the two 16px spine punch holes recessed paper-cut depth against the desk cloth beneath.
- **Resting Fore-Edge Tab** (`box-shadow: inset 5px 0 6px -4px rgba(0, 0, 0, 0.35), 2px 3px 6px rgba(0, 0, 0, 0.25)`): Tucks inactive tabs slightly beneath the reading leaf's right edge (`z-index: 1`).
- **Active Fore-Edge Tab** (`box-shadow: 3px 3px 8px rgba(0, 0, 0, 0.28)`): Lifts the selected section tab cleanly to `z-index: 4` flush with the 5px right spine stripe (`margin-left: -6px`).

### Named Rules
**The Flat-Interior Rule.** Shadows and cardstock gradients live exclusively on the physical binder shell (leaf edge, punch holes, stepped fore-edge tabs); every surface inside the reading leaf is completely flat, separated only by 1px or 1.5px ink rules and paper tonal shifts.

## Shapes

Every silhouette follows die-cut stationery geometry with tight, functional radii (`3px`–`7px`)—never soft 16px consumer cards and never stadium pills. Asymmetric corner cuts reinforce the physical manual metaphor: the reading leaf rounds its left spine (`6px 2px 2px 6px`, switching to uniform `6px` on mobile), while each fore-edge tab stays flush on its left binding edge and rounds its outer thumb edge (`0 7px 7px 0`).

Border weight encodes structural rank across every surface:
- **Strong Structural Ink (`1.5px solid #1D1D1B`):** Manual leaf frame, top bar base, delegate switch frame and inner divider, action buttons, verdict box, verdict chip, errata slip, fore-edge tabs, mobile workspace split, and the winning probability bar's leading right edge.
- **Active Section Spine (`5px solid var(--section-bg)`):** Right vertical edge of the reading leaf on desktop, visually fusing the active fore-edge tab into the active page (`4px` top edge per tab on mobile).
- **Hairline Divider (`1px solid #B8B3A5`):** Desktop workspace column rule, telemetry pair separators, action bar top rule, run tape top rule, footer top rule, schema part dividers, preset chips, and dashed empty-readout frame.
- **Resting Input Stroke (`1.5px solid #8D887C` / `1px solid #8D887C`):** Editable textareas, text inputs, and key fields at rest, snapping cleanly to Print Ink on focus.

Custom iconography is strictly geometric inline SVG with `stroke-linecap="square"` and `1.5`–`1.6px` stroke weights (16px forward arrow in the primary Evaluate button, 12px `×` mark in row removal buttons).

## Components

Interactive state changes throughout the workbench share one mechanical motion token: `90ms steps(2, end)` (`--snap`). Background inversions, text color flips, border darkens, tab nudges, and probability bar width updates snap cleanly in two discrete frames rather than gliding, and collapse instantly under `@media (prefers-reduced-motion: reduce)`. All interactive buttons carry a `2px solid #1D1D1B` `focus-visible` outline offset by `2px`.

### Buttons
Crisp, high-contrast mechanical triggers that invert to solid Print Ink on hover.
- **Shape:** Tight die-cut rectangle (`5px` radius, `1.5px solid #1D1D1B` border).
- **Primary:** Full-width flex button (`padding: 10px 18px`, `justify-content: space-between`) filled with the active section hue (`var(--section-bg)`) and paired ink (`var(--section-ink)`), carrying uppercase `17px` Archivo Narrow text and a `16px` square-capped right arrow SVG.
- **Hover / Focus / Disabled:** Hover snaps in `90ms steps(2, end)` to Print Ink (`#1D1D1B`) ground with Cardstock (`#EAE6DC`) text; disabled buttons drop to `0.55` opacity with `cursor: wait`.
- **Secondary:** Cardstock (`#EAE6DC`) ground with Print Ink text (`Prewarm`, `Fit Head`, `Reset`), inverting identically to `#1D1D1B` / `#EAE6DC` on hover.
- **Inline Link & Remove Icon:** Underlined `12px` bold JetBrains Mono link buttons (`+ Add class`, `Clear`) turn Vermilion Errata (`#BE2B1A`) on hover. Row removal buttons (`28px × 32px`, `4px` radius, `1px` rule border, `12px` square-stroke SVG cross) snap to solid Vermilion Errata (`#BE2B1A`) with white ink on hover.

### Chips
Compact monospace controls and identifiers with tight `3px` corners.
- **Preset Selector Chips:** Tonal Band (`#E1DCD0`) ground, `1px solid #B8B3A5` border, `4px 9px` padding, `11px` JetBrains Mono (`500`). Hover or active selection inverts immediately to Print Ink (`#1D1D1B`) with Cardstock (`#EAE6DC`) text.
- **Model Tag:** Inline Cream Field (`#F5F2EA`) badge (`2px 7px` padding, `1px solid #1D1D1B` border, `12px` bold monospace) marking `270M` beside the manual title.

### Cards / Containers
Flat bordered compartments rather than elevated nested cards.
- **Calibrated Verdict Box:** Cream Field (`#F5F2EA`) surface with `1.5px solid #1D1D1B` border, `5px` radius, and `15px 18px` padding. Left column stacks the `36px` uppercase Archivo Narrow winning verdict above a `12px` muted monospace confidence line; right side displays the verdict chip (`26px` tabular monospace, `6px 14px` padding, `4px` radius, `1.5px` ink border, filled with the active section hue or Tonal Band `#E1DCD0` for `FALSE` Boolean results).
- **Empty Readout & Few-Shot Meta Bar:** Empty readout uses a `1px dashed #B8B3A5` border (`4px` radius, `24px 16px` padding); the few-shot head status bar uses Tonal Band (`#E1DCD0`) with `1px` hairline border (`4px` radius, `8px 10px` padding).
- **Recent Runs Tape:** Anchored to the bottom of the readout pane beneath a `1px` top divider; each run renders a flat `4`-column Tonal Band row (`3px` radius, `5px 8px` padding, `12px` tabular monospace) showing delegate, mode, latency in ms, and truncated verdict summary.

### Inputs / Fields
Cream paper writing surfaces clearly differentiated from the surrounding cardstock ground.
- **Style:** Cream Field (`#F5F2EA`) ground, `1.5px solid #8D887C` border (`1px` on inline criteria and numeric inputs), `4px` radius (`3px` on compact numeric boxes and rubric indices), `9px 11px` padding. Prose inputs use `15px` Source Serif 4 (`14px` in auto-resizing criteria rows); multiline schema/few-shot editors and criteria keys use `13px` JetBrains Mono (criteria keys sit on Tonal Band `#E1DCD0` to separate label from description).
- **Focus:** Combines `border-color: #1D1D1B` with a `2px solid var(--section-bg)` outline (`1px` offset), giving both crisp ink contrast and live section-hue feedback.
- **Inline Controls:** Monospace `12px` checkbox (`15px`), range slider (`130px`), and number input (`66px`) using `accent-color: #1D1D1B`.

### Navigation
Physical manual indexing rather than generic navbars.
- **Fore-Edge Tab Rail (Desktop):** Five full-height vertical buttons (`min-height: 92px`, `writing-mode: vertical-rl`, `0 7px 7px 0` radius, `1.5px solid #1D1D1B` border without left edge, `15px` uppercase Archivo Narrow) colored permanently in their respective section hues. Hover slides inactive tabs `3px` right (`translateX(3px)`); the active tab overlaps the leaf spine (`margin-left: -6px`, `z-index: 4`) so it merges seamlessly into the 5px right stripe.
- **Mobile Top Tab Strip (`≤900px`):** Equal 5-column horizontal strip below the top bar; resting tabs sit on Tonal Band (`#E1DCD0`) topped by a `4px` stripe of each mode's hue, and the selected tab floods with `var(--section-bg)` and `var(--section-ink)`.
- **Delegate Segmented Switch:** Two-segment toggle (`GPU · RTX 3060` | `CPU`) inside a `1.5px solid #1D1D1B` frame (`4px` radius) with a `1.5px` internal divider. Inactive segment sits on Cream Field (`#F5F2EA`); active segment fills with the current section hue and paired ink.

### Probability Meter & Threshold Pin
Signature calibrated bar readout for Choice, Boolean, Score, Schema, and Few-Shot distributions.
- **Row Layout:** Stacks a `13px` tabular monospace header (optional `01 · ` rank prefix + truncated label on left, `94.2% (0.942)` on right) over an `18px` tall Tonal Band (`#E1DCD0`) track (`3px` radius, `1px solid #1D1D1B` border).
- **Bar States:** Runner-up bars fill in Charcoal Bar (`#4E4C44`); winning bars fill in the active section hue (`var(--section-bg)`) terminated by a `1.5px solid #1D1D1B` right edge. Width updates snap with `90ms steps(2, end)`.
- **Threshold Pin:** In Boolean evaluations, a `2px` wide vertical Print Ink (`#1D1D1B`) pin overlays the track at the exact threshold percentage (`z-index: 2`).

### Vermilion Errata Slip
Signature inline print-manual error notice mounted at the top of the readout pane (`role="alert"`).
- **Style:** Full-width solid Vermilion Errata (`#BE2B1A`) ground, Paper White (`#FFFFFF`) `13px` JetBrains Mono text (`1.45` line-height), `1.5px solid #1D1D1B` ink border, `4px` radius, `10px 14px` padding. Hidden via `[hidden]` unless an API, delegate, or validation fault occurs.

## Do's and Don'ts

### Do:
- **Do** bind every mode-specific accent through `html[data-mode]` (`--section-bg` and `--section-ink`) so only one section hue governs the interior reading leaf at a time.
- **Do** pair every numeric probability, latency millisecond, confidence score, and tape readout with JetBrains Mono and `font-variant-numeric: tabular-nums`.
- **Do** separate interior regions with crisp `1px` hairline (`#B8B3A5`) or `1.5px` print-ink (`#1D1D1B`) rules and stepped cardstock bands (`#F5F2EA`, `#EAE6DC`, `#E1DCD0`).
- **Do** keep all interactive transitions on the mechanical `90ms steps(2, end)` snap and disable transitions under `prefers-reduced-motion: reduce`.
- **Do** frame saturated fills (especially Chrome Yellow `#E8B923`) with a `1.5px solid #1D1D1B` ink rule and use pre-verified ink pairings (`#1D1D1B` on Choice; `#FFFFFF` on Boolean, Score, Schema, Few-Shot, and Errata).

### Don't:
- **Don't** add drop shadows, gradients, blur, or glassmorphism to components inside the reading leaf; physical depth belongs strictly to the outer binder shell, punch holes, and fore-edge tabs.
- **Don't** nest cards inside cards or add decorative badges, emojis, eyebrow kickers, or filler captions—every surface inside the leaf must earn its ink.
- **Don't** substitute smooth ease-in-out curves, spring physics, or ambient pulsing animations for the `90ms steps(2, end)` mechanical detent.
- **Don't** use Vermilion Errata (`#BE2B1A`) for neutral highlights or mode branding; reserve it strictly for errata slips and destructive remove interactions.
- **Don't** mix type voices across roles (never set body prose in condensed uppercase sans or live latency figures in proportional serif).
