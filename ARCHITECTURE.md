# PS2: Architecture for position & dimension verification

**Goal:** for every CAD part, decide *present / absent*, and for present parts, whether it is at the
**correct location** and has the **correct dimensions**, in physical units, against the CAD.

The working prototype (`inspect_parts.py`) implements stages 2–5 below in 2D image space. This
document describes how to turn it into a metrically correct, production-grade system.

## Pipeline

```mermaid
flowchart TD
    A["Capture<br/>calibrated camera(s)<br/>+ optional depth"] --> B["Pose estimation<br/>photo ↔ CAD 6-DoF"]
    CAD[("CAD model<br/>STEP / mesh<br/>part tree + tolerances")] --> R["Renderer<br/>RGB + part-ID mask<br/>+ depth at estimated pose"]
    B --> R
    R --> C["Per-part presence<br/>hypothesis test<br/>with vs without part"]
    A --> C
    C -->|present| D["Per-part localisation<br/>segment + local pose refine"]
    D --> E["Measurement<br/>offset, rotation, scale<br/>in mm via calibration"]
    CAD --> E
    E --> F["Tolerance check<br/>per part, from CAD PMI"]
    C -->|absent| F
    F --> G["Report + overlays<br/>MES / QA dashboard"]
    G -. operator feedback .-> H[("Labelled data")]
    H -. retrain thresholds / heads .-> C
```

## Stages

| # | Stage | Approach | Output |
|---|---|---|---|
| 1 | **Capture** | Fixed station with an intrinsically calibrated camera. Add a fiducial board (ChArUco) in view, or an RGB-D sensor, to recover metric scale. Optionally 2–3 views to remove occlusions. | image(s), K, distortion, depth |
| 2 | **Global pose** | Coarse: fiducials, or learned keypoints (e.g. LightGlue on rendered views), or a foundation pose estimator (FoundationPose). Refine: render-and-compare on edges/silhouette (the prototype uses ECC on gradients, the 2D version of this). | 6-DoF pose of assembly |
| 3 | **Render at pose** | Render the CAD with the estimated pose: RGB, part-ID mask, **per-part depth**, and "part removed" variants. Visibility comes for free, and hidden parts are known in advance. | expected appearance per part |
| 4 | **Presence** | Hypothesis test per part: is the real crop closer to the render *with* or *without* the part, in a robust feature space (DINOv2)? This is the prototype's method; rendering the true "removed" geometry (exposed hole, thread) makes it sharper. | present / absent / uncertain + score |
| 5 | **Localisation** | For present parts: segment the real part (SAM prompted with the expected box), then refine its local 6-DoF pose against the part's own CAD mesh (ICP on depth, or edge-based 2D-3D alignment). Siblings can serve as real-domain templates, as in the prototype. | per-part pose in assembly frame |
| 6 | **Measurement** | Δposition = part pose − CAD nominal pose, in mm (pose and depth are metric). Δrotation in degrees. Dimensions: fit the part's measured silhouette/point cloud to its mesh with a free scale, or measure key features (hole Ø, edge lengths) directly. | Δx, Δy, Δz, Δθ, scale per part |
| 7 | **Tolerance check** | Compare against per-part tolerances taken from CAD PMI/GD&T, or a config table per part type. | OK / MISSING / MISPLACED / WRONG_SIZE |
| 8 | **Report & loop** | Overlays + structured report to MES. Operator confirmations feed a labelled set, used to calibrate thresholds and train light per-part-type heads. | auditable results, improving system |

## Why this design

- **Render-and-compare beats learning from scratch.** Every new product comes with a CAD model,
  but not with thousands of labelled photos. Comparing against renders needs almost no training
  data. A small labelled set is only needed for calibration.
- **Metric scale needs calibration, not ML.** Pixel offsets mix up distance-to-camera and true
  size. Intrinsics plus a fiducial or depth make "2 mm off" a real measurement.
- **Separate presence from localisation.** Presence is a robust semantic question. Measurement is
  a precise geometric one. Different tools are best for each, and failures stay easy to
  diagnose.
- **Explicit uncertainty.** An `UNCERTAIN` state that routes to a human is better on a QA line
  than a confident wrong answer.

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| Reflective metal parts confuse depth sensors and features | polarised / diffuse lighting at the station; rely on edges plus multi-view |
| Small parts (washers, nuts) only a few pixels wide | higher-resolution camera or a zoomed second camera on fastener regions |
| Occlusion by other parts or hands | multi-view capture; per-part visibility from the render |
| Pose error propagating into false "misplaced" flags | report the pose-fit residual; verify moved parts at their new location (prototype already does this) |
| Thresholds drift with lighting or new products | per-type calibration on the labelled set; monitor score distributions |
