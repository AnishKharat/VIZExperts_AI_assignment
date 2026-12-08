"""CAD-vs-real part inspection.

For every part listed in the CAD JSON, decide whether it is present in the real photo
(PS1) and, where possible, whether it sits at the right place / size (PS2).

Pipeline
  1. Register  : align the real photo to the CAD render (ECC on gradient images, coarse-to-fine).
  2. Parts     : clean each part's region out of the stencil mask (drop anti-aliasing noise).
  3. Presence  : hypothesis test with DINOv2 features. Is the photo crop closer to
                 "CAD with the part" or "CAD with the part removed"?
  4. Location  : match a confidently-present sibling part (same type) from the *photo*
                 around the expected position, giving offset and scale.
  5. Report    : overlays on the real photo and the CAD render, plus CSV/JSON.

Usage
  python inspect_parts.py                      # every test case under ./data
  python inspect_parts.py data BG_00_TestImage.png
"""
import argparse
import csv
import glob
import json
import os
import re

import cv2
import numpy as np
import timm
import torch

# ---- tuning knobs (picked on the provided test images, see README) ----
PRESENT_T = 0.10   # presence score >= this  -> part present
ABSENT_T = 0.03    # presence score <  this  -> part absent; in between -> uncertain
MIN_AREA = 600     # visible mask pixels below this are too small to judge
POS_TOL = 0.40     # offset tolerance, as a fraction of the part's size
MATCH_MIN = 0.45   # min NCC for a sibling match to count as a location measurement
VERIFY_T = 0.20    # a part claimed 'moved' must score at least this at its new position
MODEL = "vit_base_patch14_reg4_dinov2.lvd142m"
RES = 448          # DINOv2 input size (multiple of 14)

COLORS = {"OK": (0, 200, 0), "MISPLACED": (0, 140, 255), "MISSING": (0, 0, 255),
          "UNCERTAIN": (0, 230, 230)}


# --------------------------------------------------------------------------- loading
def load_case(case_dir):
    """Return CAD render (BGR), stencil mask (HxW uint8) and {stencil value: part name}."""
    cad = cv2.imread(glob.glob(os.path.join(case_dir, "FG_*.png"))[0])
    mask = cv2.imread(glob.glob(os.path.join(case_dir, "Mask_*.bmp"))[0])[:, :, 2]  # value lives in red
    with open(glob.glob(os.path.join(case_dir, "*.json"))[0]) as f:
        entries = next(iter(json.load(f).values()))  # one key: the mask file name
    return cad, mask, {e["StencilValue"]: e["Name"] for e in entries}


# --------------------------------------------------------------------------- 1. registration
def _grad(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return m / (m.max() + 1e-6)


def register(cad, photo, mask, s=0.25):
    """Homography H with photo_xy = H @ cad_xy. Gradient magnitude makes the CAD's flat
    colours and the photo's real texture comparable; the CAD silhouette ignores background."""
    c = cv2.resize(cad, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    p = cv2.resize(photo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sil = (cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    sil = cv2.dilate(sil * 255, np.ones((31, 31), np.uint8))
    T, I = _grad(c), _grad(p)
    W, cc = np.eye(3, dtype=np.float32), 0.0
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    try:  # coarse-to-fine: affine on a blurred view, then homography, then sharp homography
        for mode, blur in [(cv2.MOTION_AFFINE, 9), (cv2.MOTION_HOMOGRAPHY, 5), (cv2.MOTION_HOMOGRAPHY, 0)]:
            Tb = cv2.GaussianBlur(T, (0, 0), blur) if blur else T
            Ib = cv2.GaussianBlur(I, (0, 0), blur) if blur else I
            w = W[:2].copy() if mode == cv2.MOTION_AFFINE else W.copy()
            cc, w = cv2.findTransformECC(Tb, Ib, w, mode, crit, sil, 5)
            W = np.vstack([w, [0, 0, 1]]).astype(np.float32) if w.shape[0] == 2 else w
    except cv2.error:
        print("  ! registration did not converge, assuming photo and CAD are already aligned")
        W, cc = np.eye(3, dtype=np.float32), 0.0
    D = np.diag([s, s, 1]).astype(np.float32)
    return np.linalg.inv(D) @ W @ D, cc


# --------------------------------------------------------------------------- 2. parts
def part_type(name):
    """'hex nut style 1 gradeab_iso-7_BRep_1.019' -> 'hex nut style 1 gradeab_iso-7_brep'."""
    prev = None
    while prev != name:
        prev, name = name, re.sub(r"[\s._-]+\d+$", "", name)
    return name.lower()


def extract_parts(mask, names):
    """Largest clean blob per stencil value; tiny/absent ones are 'not visible in this view'."""
    parts, hidden = {}, []
    k = np.ones((5, 5), np.uint8)
    for v, name in names.items():
        b = cv2.morphologyEx((mask == v).astype(np.uint8), cv2.MORPH_OPEN, k)
        n, lab, st, _ = cv2.connectedComponentsWithStats(b)
        if n < 2 or st[1:, 4].max() < MIN_AREA:
            hidden.append(v)
            continue
        i = 1 + int(np.argmax(st[1:, 4]))
        blob = (lab == i).astype(np.uint8)
        pts = cv2.findNonZero(blob)
        hull = cv2.convexHull(pts)
        x, y, w, h = cv2.boundingRect(hull)
        parts[v] = dict(name=name, type=part_type(name), blob=blob, hull=hull, area=int(st[i, 4]),
                        bbox=(x, y, w, h), center=(x + w / 2, y + h / 2), size=max(w, h))
    # parts lying mostly inside another part's hull (nut on washer) are removed with it
    for v, p in parts.items():
        hm = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), p["hull"], 1)
        p["nested"] = [u for u, q in parts.items()
                       if u != v and q["area"] < p["area"] and (q["blob"] & hm).sum() > 0.6 * q["area"]]
    return parts, hidden


# --------------------------------------------------------------------------- 3. presence
class Embedder:
    def __init__(self):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=RES).eval().to(self.dev)
        self.mean, self.std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    @torch.no_grad()
    def __call__(self, crops):
        x = np.stack([(cv2.resize(c, (RES, RES))[:, :, ::-1] / 255.0 - self.mean) / self.std for c in crops])
        f = self.model.forward_features(torch.tensor(x.transpose(0, 3, 1, 2), dtype=torch.float32, device=self.dev))
        f = torch.nn.functional.normalize(f, dim=-1).cpu()
        return f[:, 0], f[:, self.model.num_prefix_tokens:]  # global token, patch tokens


def crop_box(p, shape, pad=0.3):
    x, y, w, h = p["bbox"]
    d = int(pad * max(w, h)) + 4
    return max(0, x - d), max(0, y - d), min(shape[1], x + w + d), min(shape[0], y + h + d)


def presence_score(emb, p, parts, cad, mask, photo_reg, shift=(0, 0)):
    """How far the photo sits from 'part absent' towards 'part present', in DINOv2 space.
    Normalised by how different the two hypotheses are, so low-contrast parts aren't penalised.
    ~0 or below: looks like the part is not there; clearly positive: part is there.
    `shift` moves only the photo crop, to test 'is the part there instead?'."""
    x0, y0, x1, y1 = crop_box(p, mask.shape)
    dx, dy = int(round(shift[0])), int(round(shift[1]))
    if not (0 <= x0 + dx and x1 + dx <= mask.shape[1] and 0 <= y0 + dy and y1 + dy <= mask.shape[0]):
        return -1.0
    # "absent" hypothesis: paint the part (and whatever sits on it) with its parent's colour
    foot = cv2.fillConvexPoly(np.zeros(mask.shape, np.uint8), p["hull"], 1)
    for u in p["nested"]:
        foot |= parts[u]["blob"]
    foot = cv2.dilate(foot, np.ones((5, 5), np.uint8))[y0:y1, x0:x1] > 0
    ring = (cv2.dilate(foot.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0) & ~foot
    m, c = mask[y0:y1, x0:x1], cad[y0:y1, x0:x1]
    labs = m[ring]
    parent = np.bincount(labs[labs != 0] if (labs != 0).any() else labs).argmax()
    src = c[ring & (m == parent)] if (ring & (m == parent)).sum() > 10 else c[ring]
    absent = c.copy()
    absent[foot] = np.median(src, 0)
    absent = np.where(foot[..., None], cv2.GaussianBlur(absent, (0, 0), 2), absent)

    (g_ph, g_pr, g_ab), (p_ph, p_pr, p_ab) = emb([photo_reg[y0 + dy:y1 + dy, x0 + dx:x1 + dx], c, absent])
    n = RES // 14
    fm = cv2.resize(foot.astype(np.uint8), (n, n), interpolation=cv2.INTER_AREA) > 0
    fm = torch.tensor(cv2.dilate(fm.astype(np.uint8), np.ones((3, 3), np.uint8)).reshape(-1) > 0)
    if not fm.any():
        fm[:] = True
    patch = ((p_ph * p_pr).sum(-1) - (p_ph * p_ab).sum(-1))[fm].mean() / (1 - (p_pr * p_ab).sum(-1)[fm].mean())
    glob_ = (g_ph @ g_pr - g_ph @ g_ab) / (1 - g_pr @ g_ab)
    return float((patch + glob_) / 2)


# --------------------------------------------------------------------------- 4. location
def locate(p, peers, gray, search):
    """Find p in the photo using a sibling's real appearance as the template (same domain, so
    plain NCC works). Returns (ncc, dx, dy, scale) relative to the expected CAD position."""
    best = (-1.0, 0.0, 0.0, 1.0)
    cx, cy = p["center"]
    for q in peers:
        qx, qy, qw, qh = q["bbox"]
        d = int(0.15 * max(qw, qh))
        T0 = gray[qy - d:qy + qh + d, qx - d:qx + qw + d]
        if T0.size == 0:
            continue
        for s in (0.85, 0.92, 1.0, 1.08, 1.17):
            tw = max(8, int(T0.shape[1] * p["bbox"][2] / qw * s))
            th = max(8, int(T0.shape[0] * p["bbox"][3] / qh * s))
            T = cv2.resize(T0, (tw, th))
            R = int(search * p["size"])
            sx0, sy0 = int(cx - tw / 2 - R), int(cy - th / 2 - R)
            sx1, sy1 = sx0 + tw + 2 * R, sy0 + th + 2 * R
            if sx0 < 0 or sy0 < 0 or sx1 > gray.shape[1] or sy1 > gray.shape[0]:
                continue
            r = cv2.matchTemplate(gray[sy0:sy1, sx0:sx1], T, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(r)
            if mx > best[0]:
                best = (mx, sx0 + loc[0] + tw / 2 - cx, sy0 + loc[1] + th / 2 - cy, s)
    return best


# --------------------------------------------------------------------------- main per photo
def inspect(case_dir, photo_name, emb, out_dir):
    cad, mask, names = load_case(case_dir)
    photo = cv2.imread(os.path.join(case_dir, photo_name))
    H, cc = register(cad, photo, mask)
    photo_reg = cv2.warpPerspective(photo, H, (cad.shape[1], cad.shape[0]),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)  # photo in CAD frame
    gray = cv2.GaussianBlur(cv2.cvtColor(photo_reg, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    parts, hidden = extract_parts(mask, names)

    for v, p in parts.items():
        p["score"] = presence_score(emb, p, parts, cad, mask, photo_reg)

    for v, p in parts.items():
        p.update(status=None, offset_px=None, offset_pct=None, scale=None, found=None)
        # siblings: same part type, similar visible size, confidently present
        peers = [q for u, q in parts.items() if u != v and q["type"] == p["type"]
                 and 0.5 < q["area"] / p["area"] < 2 and q["score"] >= PRESENT_T]
        present = p["score"] >= PRESENT_T
        # present: measure the small residual offset; not present: look further for a moved part
        loc = locate(p, peers, gray, 0.5 if present else 1.0) if peers else None
        if loc and loc[0] >= MATCH_MIN:
            ncc, dx, dy, s = loc
            off_pct = float(np.hypot(dx, dy) / p["size"] * 100)
            moved = off_pct > POS_TOL * 100
            # a moved part must convincingly pass the presence test at its new spot
            if present or (moved and presence_score(emb, p, parts, cad, mask, photo_reg, (dx, dy)) >= VERIFY_T):
                p.update(offset_px=round(float(np.hypot(dx, dy)), 1), offset_pct=round(off_pct, 1), scale=s,
                         found=(p["center"][0] + dx, p["center"][1] + dy))
        if p["offset_pct"] is not None and p["offset_pct"] > POS_TOL * 100:
            p["status"] = "MISPLACED"
        elif present:
            p["status"] = "OK"
        else:
            p["status"] = "MISSING" if p["score"] < ABSENT_T else "UNCERTAIN"

    os.makedirs(out_dir, exist_ok=True)
    rows = [dict(stencil=v, part=p["name"], status=p["status"], presence_score=round(p["score"], 3),
                 offset_px=p["offset_px"], offset_pct_of_size=p["offset_pct"], scale=p["scale"])
            for v, p in sorted(parts.items())]
    rows += [dict(stencil=v, part=names[v], status="NOT_VISIBLE_IN_CAD_VIEW", presence_score=None,
                  offset_px=None, offset_pct_of_size=None, scale=None) for v in sorted(hidden)]
    with open(os.path.join(out_dir, "report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(dict(case=case_dir, photo=photo_name, registration_ecc=round(float(cc), 3), parts=rows), f, indent=2)
    draw(photo, cad, parts, H, out_dir, f"{os.path.basename(case_dir)}/{photo_name}")
    return parts, hidden, cc


# --------------------------------------------------------------------------- 5. drawing
def draw(photo, cad, parts, H, out_dir, title):
    real, cadv = photo.copy(), cad.copy()
    fill_r, fill_c = real.copy(), cad.copy()
    t = max(2, photo.shape[1] // 800)
    order = sorted(parts.items(), key=lambda kv: -kv[1]["area"])  # big parts first, small on top
    for v, p in order:
        col = COLORS[p["status"]]
        cnts, _ = cv2.findContours(p["blob"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts_r = [cv2.perspectiveTransform(c.astype(np.float32), H).astype(np.int32) for c in cnts]
        big = p["area"] > 0.2 * sum(q["area"] for q in parts.values())
        if not big:  # tint small parts, outline everything
            cv2.drawContours(fill_r, cnts_r, -1, col, -1)
            cv2.drawContours(fill_c, cnts, -1, col, -1)
        cv2.drawContours(real, cnts_r, -1, col, t)
        cv2.drawContours(cadv, cnts, -1, col, t)
    real = cv2.addWeighted(fill_r, 0.35, real, 0.65, 0)
    cadv = cv2.addWeighted(fill_c, 0.35, cadv, 0.65, 0)
    placed = {id(real): [], id(cadv): []}  # label positions, so stacked parts (nut on washer) don't overprint
    for v, p in order:
        col = COLORS[p["status"]]
        c_cad = np.float32([[p["center"]]])
        c_real = cv2.perspectiveTransform(c_cad, H)[0, 0]
        if p["status"] == "MISPLACED" and p["found"]:
            f_real = cv2.perspectiveTransform(np.float32([[p["found"]]]), H)[0, 0]
            cv2.arrowedLine(real, tuple(map(int, c_real)), tuple(map(int, f_real)), col, t + 1, tipLength=0.3)
        for img, (x, y) in ((real, c_real), (cadv, c_cad[0, 0])):
            label = str(v)
            fs = 0.6 * t
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
            org = [int(x - tw / 2), int(y + th / 2)]
            while any(abs(org[0] - a) < tw + 10 and abs(org[1] - b) < th * 1.6 for a, b in placed[id(img)]):
                org[1] += int(th * 1.6)
            placed[id(img)].append(tuple(org))
            org = tuple(org)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t + 3)
            cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t)
    cv2.imwrite(os.path.join(out_dir, "real_annotated.jpg"), real, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(out_dir, "cad_annotated.jpg"), cadv, [cv2.IMWRITE_JPEG_QUALITY, 90])

    # side-by-side summary with legend
    h = 900
    side = np.hstack([cv2.resize(real, (int(real.shape[1] * h / real.shape[0]), h)),
                      cv2.resize(cadv, (int(cadv.shape[1] * h / cadv.shape[0]), h))])
    bar = np.full((70, side.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    x = 10
    for st, col in COLORS.items():
        n = sum(p["status"] == st for p in parts.values())
        cv2.rectangle(bar, (x, 40), (x + 22, 62), col, -1)
        cv2.putText(bar, f"{st} ({n})", (x + 28, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
        x += 230
    legend = np.full((h, 560, 3), 255, np.uint8)
    for i, (v, p) in enumerate(sorted(parts.items())):
        y = 30 + i * 26
        cv2.rectangle(legend, (10, y - 16), (28, y + 2), COLORS[p["status"]], -1)
        cv2.putText(legend, f"{v:>2} {p['status']:<9} {p['name'] if len(p['name']) <= 34 else '..' + p['name'][-32:]}", (36, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    side = np.hstack([side, legend])
    bar = np.hstack([bar, np.full((bar.shape[0], legend.shape[1], 3), 255, np.uint8)])
    cv2.imwrite(os.path.join(out_dir, "summary.jpg"), np.vstack([bar, side]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_dir", nargs="?", help="folder with FG_*.png, Mask_*.bmp, *.json and photos")
    ap.add_argument("photos", nargs="*", help="photo file names inside case_dir (default: all BG_*.png)")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    cases = [a.case_dir] if a.case_dir else sorted({os.path.dirname(f) for f in glob.glob("data/**/FG_*.png", recursive=True)})
    emb = Embedder()
    for case in cases:
        photos = a.photos or sorted(os.path.basename(f) for f in glob.glob(os.path.join(case, "BG_*.png")))
        for ph in photos:
            name = os.path.basename(os.path.normpath(case))
            name = "TestCase1" if name == "data" else name  # case 1 lives directly in ./data
            out = os.path.join(a.out, name, os.path.splitext(ph)[0])
            parts, hidden, cc = inspect(case, ph, emb, out)
            print(f"\n== {case}/{ph}   (registration ECC {cc:.2f})  -> {out}")
            for v, p in sorted(parts.items()):
                extra = f"  offset {p['offset_pct']:.0f}% of size" if p["offset_pct"] is not None else ""
                print(f"  [{v:2d}] {p['status']:9s} score {p['score']:+.2f}{extra}  {p['name']}")
            print(f"  not visible in CAD view (stencil ids): {sorted(hidden)}")


if __name__ == "__main__":
    main()
