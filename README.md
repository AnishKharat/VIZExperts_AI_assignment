# CAD vs Real: Part Presence & Placement Inspection

Given a photo of a physical assembly, its CAD render, a stencil mask of the CAD parts, and the
part list (JSON), this tool reports for **every part in the JSON** whether it is:

| Status | Meaning |
|---|---|
| `OK` | present, at the CAD position (within tolerance) |
| `MISSING` | not found where the CAD expects it |
| `MISPLACED` | found, but shifted beyond tolerance (verified, see below) |
| `UNCERTAIN` | evidence is borderline, so it needs human review |
| `NOT_VISIBLE_IN_CAD_VIEW` | the part is hidden in this viewpoint and can't be judged from this photo |

Outputs per photo: the annotated real photo, the annotated CAD render, a side-by-side summary
with a legend, and a CSV/JSON report.

![example](outputs/TestCase2/BG_00/summary.jpg)

## Run

```bash
pip install -r requirements.txt
# put the assignment data in ./data (FG_*.png = CAD render, Mask_*.bmp, *.json, BG_*.png = photos)
python inspect_parts.py                                  # all test cases -> ./outputs
python inspect_parts.py data BG_00_TestImage.png         # one photo
python -m pytest -q                                      # checks against the planted defects
```

On first run the DINOv2 weights (~350 MB) are downloaded through `timm`. A GPU is used if one is
available; otherwise it runs on CPU (slower).

## How it works

```
photo ──► 1. register to CAD view ──► 2. per-part regions from mask ──► 3. presence test ──► 4. location check ──► 5. report
```

1. **Registration.** The CAD render and the photo come from roughly the same viewpoint, but
   not exactly. I align them with OpenCV's ECC on *gradient-magnitude* images (edges look
   alike in a render and a photo; colours don't), restricted to the CAD silhouette so the
   background doesn't matter. It runs coarse-to-fine: affine, then homography, then a sharp
   homography.
2. **Part regions.** Each stencil value is cleaned with a morphological opening, and only the
   largest blob is kept. The masks have anti-aliasing noise along every edge. Parts with too
   few visible pixels are reported as not visible in this view instead of being guessed.
3. **Presence as a hypothesis test.** Comparing a silver real bolt to a black CAD bolt directly
   doesn't work, because the domain gap is bigger than the signal. Instead, for each part I make
   two CAD images: **with** the part, and **without** it (the part's footprint, plus anything
   mounted on it, painted with its parent's colour). DINOv2 (ViT-B/14 with registers) embeds
   the photo crop and both hypotheses. The score is how far the photo sits towards "with",
   normalised by how different the two hypotheses are, so low-contrast parts (a dark nut on a
   dark washer) aren't penalised. The domain gap affects both hypotheses equally and mostly
   cancels out.
4. **Location (PS2).** Most parts have identical siblings (5 nuts, 5 washers, 4 bolts). A
   confidently present sibling's *real photo crop* is used as a template (same domain, so plain
   NCC works) and matched around the expected position at several scales. This gives an offset
   (px and % of part size) and a scale. A part is only called `MISPLACED` if it **also passes
   the presence test at the new spot**. Without that check, false "moved" claims appeared in
   testing.

## Results on the provided data

| Photo | Planted defect | Result |
|---|---|---|
| `BG_00.png` | none (reference) | all 13 visible parts `OK` |
| `BG_00_TestImage.png` | top-right bolt + washer removed | washer 10 + nut 24 `MISSING`, rest `OK` |
| `BG_00_TestImage2.png` | top-right bolt swapped for a moved, rotated one | nut 24 `MISSING`, washer 10 `UNCERTAIN`, rest `OK` |
| `BG_00_TestImage3.png` | top-left nut replaced by a different object | nut 25 `MISSING`, rest `OK` |
| `TestCase2/BG_00.png` | top two plate bolts absent | bolts 30, 31 `MISSING`, rest `OK` |

Presence scores: present parts **+0.14 to +0.67**, absent parts **−0.39 to +0.01**. There are
no false alarms and no misses on this data. See `outputs/*/*/report.csv` and `outputs/run_log.txt`.

## Limitations (honest list)

- **Thresholds were picked on these 5 images.** That's enough to show the method separates the
  cases, not enough to call it calibrated. A real deployment needs a labelled set and
  per-part-type thresholds.
- **TestImage2's swapped bolt is flagged, not measured.** The replacement is rotated and a
  different size, so it fails the presence test even at its new position. The tool therefore
  says "not the CAD part at the CAD position" (`MISSING`/`UNCERTAIN`), not "moved by X px".
- **Position and size are in image pixels**, relative to the part's own size. True millimetres
  need camera calibration or a known scale (see [ARCHITECTURE.md](ARCHITECTURE.md)).
- **Parts with no sibling** (a unique bracket) get presence only, not a location measurement.
- **Single view.** Anything hidden in this viewpoint can't be verified.
- **Speed:** about 30 s per photo on a laptop GPU, mostly the DINOv2 passes (3 crops per part).
  Batching all parts into one forward pass would cut this a lot.

## Files

```
inspect_parts.py        the pipeline (single file, ~350 lines)
test_inspect_parts.py   pytest checks against the planted defects
ARCHITECTURE.md         PS2: production design for position / dimension verification
outputs/TestCase1|TestCase2/<photo>/ real_annotated.jpg, cad_annotated.jpg, summary.jpg, report.csv, report.json
```
