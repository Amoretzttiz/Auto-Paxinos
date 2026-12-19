#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paxinos-atlas CLI — Enhanced stereotaxic lookup, measurement & coordinate verification
built on top of Auto-Paxinos (Paxinos & Franklin Mouse Brain Atlas, 5th Edition).

Capabilities:
  - Auto-skips Nissl/AChE photo plates in full 249-page Compact 5th Ed PDFs
    and works seamlessly on extracted 100-page pure-vector schematic PDFs.
  - `index`   : List coronal schematic pages (Figure, Bregma, Interaural).
  - `find`    : Find all coronal sections containing a target nucleus abbreviation.
  - `measure` : Measure a nucleus (white parenchyma OR cyan ventricle fill) by
                abbreviation + --bregma / --figure / --page, exporting JSON + PNG.
  - `check`   : Plot and verify stereotaxic target coordinates (AP, ML, DV),
                with automatic superior sagittal sinus (|ML| < 0.35 mm) warning,
                ventricle-cavity detection, nearest-label readout, and optional
                multi-point comparison (--compare).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import sys
from pathlib import Path

if hasattr(signal, "SIGPIPE"):
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))

import atlas_core as core
import atlas_nucleus as nuc

DEFAULT_PDF_CANDIDATES = [
    Path(os.environ["PAXINOS_ATLAS_PDF"]) if os.environ.get("PAXINOS_ATLAS_PDF") else None,
    Path.home() / ".local/share/paxinos-atlas/data/Paxinos_5th_Compact_VectorSchematics.pdf",
    Path("/lzcapp/document/50_知识库/学术/Paxinos_Mouse_Brain_Atlas_5th_VectorOnly.pdf"),
    Path("/lzcapp/document/50_知识库/学术/Paxinos_Mouse_Brain_Atlas_Compact_5th_2019.pdf"),
    core.DEFAULT_PDF,
]

CACHE_DIR = Path.home() / ".cache/paxinos-atlas"
INTERAURAL_BREGMA_OFFSET = 3.79  # Exact offset in Paxinos & Franklin 5th Ed (Interaural - 3.79 = Bregma)
INTERAURAL_DV_OFFSET_MM = 5.7990 # Verified across 96/96 Compact 5th Ed pages (YB0 - YR0 = 5.7990 * MM)
SSS_WARNING_ML_MM = 0.35         # Superior sagittal sinus danger zone (|ML| < 0.35 mm)
VENTRICLE_ABBRS = {"LV", "D3V", "3V", "4V", "Aq", "ILV", "SLV", "DLV"}


def resolve_pdf(user_pdf: Optional[str]) -> Path:
    if user_pdf:
        p = Path(user_pdf).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Atlas PDF not found: {p}")
        return p
    for cand in DEFAULT_PDF_CANDIDATES:
        if cand and cand.exists():
            return cand
    raise FileNotFoundError(
        "No Paxinos 5th Edition vector PDF found. Pass --pdf /path/to/atlas.pdf "
        "or set PAXINOS_ATLAS_PDF."
    )


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/gnu-free/FreeSansBold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _page_meta(page: pymupdf.Page, page_no: int) -> Optional[Dict[str, Any]]:
    """Return metadata if page is a coronal vector schematic; None for photo/text pages."""
    drw = len(page.get_drawings())
    if drw < 20:
        return None
    txt = page.get_text()
    m_i = re.search(r"Interaural\s*([+-]?\d+(?:\.\d+)?)\s*mm", txt)
    m_f = re.search(r"Figure\s+(\d+)", txt)
    if not (m_i and m_f):
        return None
    interaural = float(m_i.group(1))
    m_b = re.search(r"Bregma\s*([+-]?\d+(?:\.\d+)?)\s*mm", txt)
    bregma = float(m_b.group(1)) if m_b else round(interaural - INTERAURAL_BREGMA_OFFSET, 2)
    return {
        "page": page_no,
        "figure": int(m_f.group(1)),
        "bregma": bregma,
        "interaural": interaural,
        "drawings": drw,
    }


def get_schematic_index(pdf_path: Path) -> List[Dict[str, Any]]:
    """Build or load cached index of coronal vector schematic pages."""
    st = pdf_path.stat()
    key = hashlib.sha256(f"{pdf_path}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:16]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"index_{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    doc = pymupdf.open(str(pdf_path))
    entries = []
    for i, pg in enumerate(doc):
        meta = _page_meta(pg, i + 1)
        if meta:
            entries.append(meta)
    doc.close()
    cache_file.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries


def calibrate_safe(page: pymupdf.Page, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run upstream calibrate() with robust fallback for pages where red rulers are vector curves."""
    try:
        cal = core.calibrate(page)
    except RuntimeError:
        spans = core.page_spans(page)
        ticks = core.collect_ticks(page)
        # Try top ML digits, else black bottom ML digits (y0 ~ 435..460, font ~ 6..10 pt)
        top = core._digits_in_box(spans, (60, 18, 760, 44), size_range=(4.5, 11.5))
        if len(top) < 3:
            top = core._digits_in_box(spans, (60, 430, 760, 465), size_range=(4.5, 11.5))
        left = core._digits_in_box(spans, (20, 40, 50, 460), size_range=(4.5, 11.5))
        if len(left) < 3:
            left = core._digits_in_box(spans, (45, 65, 65, 430), size_range=(5.0, 11.5))
        if len(top) < 3 or len(left) < 3:
            raise
        zero = [d for d in top if d[0] == 0]
        x_zero = zero[0][1] if zero else (top[0][1] + top[-1][1]) / 2.0
        vals_top = [(d[0] if d[1] > x_zero else -d[0], d[1]) for d in top]
        a_x, b_x, r_x = core._linfit([v for v, _ in vals_top], [c for _, c in vals_top])
        a_l, b_l, r_l = core._linfit([d[0] for d in left], [d[2] for d in left])
        MM = float(np.median([abs(b_x), abs(b_l)]))
        X0, how_x = core._zero(a_x, ticks["bottom"] or ticks["top"], [c for _, c in vals_top], MM)
        YB0, how_b = core._zero(a_l, ticks["left"], [d[2] for d in left], MM)
        # Check if right red digits exist (e.g. p.48 has right digits at x~736)
        right = core._digits_in_box(spans, (725, 40, 760, 460), size_range=(4.5, 11.5))
        if len(right) >= 3:
            a_r, b_r, r_r = core._linfit([d[0] for d in right], [d[2] for d in right])
            YR0, how_r = core._zero(a_r, ticks["right"], [d[2] for d in right], MM)
        else:
            r_r = None
            YR0 = YB0 - INTERAURAL_DV_OFFSET_MM * MM
            how_r = f"derived(YB0-{INTERAURAL_DV_OFFSET_MM:.4f}*MM)"
        bregma, interaural = core.page_ap(page)
        cal = {
            "X0": X0, "YR0": YR0, "YB0": YB0, "MM": MM,
            "bregma": bregma, "interaural": interaural,
            "digit_residual_pt": {"top": r_x, "left": r_l, "right": r_r},
            "snap": {"X0": how_x, "YB0": how_b, "YR0": how_r},
        }
    if cal.get("bregma") is None:
        if meta and meta.get("bregma") is not None:
            cal["bregma"] = meta["bregma"]
        elif cal.get("interaural") is not None:
            cal["bregma"] = round(cal["interaural"] - INTERAURAL_BREGMA_OFFSET, 2)
    return cal


def _extract_anatomical_labels(page: pymupdf.Page, cal: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract all anatomical abbreviation labels inside the coronal schematic box."""
    X0, YR0, MM = cal["X0"], cal["YR0"], cal["MM"]
    skip_words = {
        "Bregma", "Interaural", "Figure", "mm", "Paxinos", "Franklin",
        "The", "Mouse", "Brain", "in", "Stereotaxic", "Coordinates,",
        "Fifth", "Edition", "Compact", "and",
    }
    labels = []
    for t, rect, color, size in core.page_spans(page):
        x0, y0, x1, y1 = rect
        # Exclude margins/rulers/inset/footer/abbreviation table
        if y0 < 45 or y0 > 445 or x0 < 52 or x1 > 730:
            continue
        if x0 < 175 and y0 < 135:  # top-left sagittal inset diagram
            continue
        if re.fullmatch(r"-?\d+(\.\d+)?", t):
            continue
        if t in skip_words or len(t) > 18:
            continue
        if size < 4.5 or size > 13.0:
            continue
        xc, yc = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        labels.append({
            "abbr": t,
            "x_pt": xc,
            "y_pt": yc,
            "ml": round((xc - X0) / MM, 3),
            "dv_bregma": round((yc - YR0) / MM, 3),
            "size": round(size, 2),
        })
    return labels


def _is_cyan_ventricle(rgb: np.ndarray) -> np.ndarray:
    """Detect Paxinos CSF ventricle fill: 5th Ed powder blue (~158,202,236) OR 4th Ed cyan (~0,174,239)."""
    r = rgb[:, :, 0].astype(int)
    g = rgb[:, :, 1].astype(int)
    b = rgb[:, :, 2].astype(int)
    ed5_blue = (np.abs(r - 158) <= 15) & (np.abs(g - 202) <= 15) & (np.abs(b - 236) <= 15)
    ed4_cyan = (b >= 190) & (g >= 140) & (r <= 80) & ((b - r) >= 120)
    return ed5_blue | ed4_cyan


def _measure_ventricle_region(
    page: pymupdf.Page,
    cal: Dict[str, Any],
    abbr: str,
    dpi: int = 450,
    out_dir: Optional[Path] = None,
    save: bool = True,
) -> Dict[str, Any]:
    """Measure cyan-filled CSF ventricle cavities (e.g., LV, D3V, 3V, 4V)."""
    X0, YR0, MM = cal["X0"], cal["YR0"], cal["MM"]
    arr, dpi = core.render_array(page, dpi=dpi)
    px = 72.0 / dpi
    mm_px = px / MM

    cyan = _is_cyan_ventricle(arr).astype(np.uint8)
    # Remove 1-2 px antialiased blue stroke edges before closing internal white label cutouts
    open_r = max(3, int(round(0.03 * MM / px)) | 1)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_r, open_r))
    solid = cv2.morphologyEx(cyan, cv2.MORPH_OPEN, open_k)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(round(0.24 * MM / px)) | 1,) * 2)
    filled = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, close_k)
    n, labmap, stats, cent = cv2.connectedComponentsWithStats(filled, 8)

    labels = nuc.find_labels(page, cal, abbr)
    if not labels:
        raise RuntimeError(f"Label {abbr!r} not found on page {page.number + 1}")

    results = []
    for lab in labels:
        cx = int(round(lab["x_pt"] / px))
        cy = int(round(lab["y_pt"] / px))
        r_px = int(round(0.35 * MM / px))
        near_ids = nuc._components_near(labmap, cx, cy, r_px)
        cands = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            # Exclude top-left sagittal inset
            if (x * px) < 175 and (y * px) < 135:
                continue
            area_mm = area * mm_px ** 2
            if area_mm < 0.01:
                continue
            cands.append({
                "id": i,
                "area_mm2": area_mm,
                "ml_lo": (x * px - X0) / MM,
                "ml_hi": ((x + w) * px - X0) / MM,
                "dv_lo": (y * px - YR0) / MM,
                "dv_hi": ((y + h) * px - YR0) / MM,
                "ml_c": (cent[i][0] * px - X0) / MM,
                "dv_c": (cent[i][1] * px - YR0) / MM,
            })
        hits = [c for c in cands if c["id"] in near_ids]
        pool = hits or cands
        if not pool:
            raise RuntimeError(f"No cyan ventricle cavity found near {abbr!r}")
        # Prefer the largest component touching/near the label (avoids tiny specks beating giant LV+D3V)
        chosen = max(hits, key=lambda c: c["area_mm2"]) if hits else min(
            cands, key=lambda c: (c["ml_c"] - lab["ml"]) ** 2 + (c["dv_c"] - lab["dvb"]) ** 2
        )
        comp_mask = (labmap == chosen["id"])
        # If LV connects across midline via IVF/D3V, isolate the hemisphere of the label (excluding midline D3V)
        if abbr == "LV" and chosen["ml_lo"] < -0.25 and chosen["ml_hi"] > 0.25:
            x_split = int(round((X0 + (0.35 if lab["ml"] >= 0 else -0.35) * MM) / px))
            hemi_mask = np.zeros_like(comp_mask)
            if lab["ml"] >= 0:
                hemi_mask[:, x_split:] = comp_mask[:, x_split:]
            else:
                hemi_mask[:, :x_split] = comp_mask[:, :x_split]
            if hemi_mask.any():
                comp_mask = hemi_mask
        ys_m, xs_m = np.where(comp_mask)
        area_mm2 = float(len(xs_m) * (mm_px ** 2))
        ml_lo = (float(xs_m.min()) * px - X0) / MM
        ml_hi = (float(xs_m.max()) * px - X0) / MM
        dv_lo = (float(ys_m.min()) * px - YR0) / MM
        dv_hi = (float(ys_m.max()) * px - YR0) / MM
        ml_c = (float(xs_m.mean()) * px - X0) / MM
        dv_c = (float(ys_m.mean()) * px - YR0) / MM

        side = "midline" if abs(ml_c) < 0.2 else ("left" if ml_c < 0 else "right")
        res: Dict[str, Any] = {
            "side": side,
            "mode": "ventricle_blue_fill",
            "label_ml": round(lab["ml"], 3),
            "label_dvb": round(lab["dvb"], 3),
            "area_mm2": round(area_mm2, 3),
            "ml_lo": round(ml_lo, 3),
            "ml_hi": round(ml_hi, 3),
            "dv_lo": round(dv_lo, 3),
            "dv_hi": round(dv_hi, 3),
            "ml_c": round(ml_c, 3),
            "dv_c": round(dv_c, 3),
            "coordinate": {
                "x_ML": round(ml_c, 2),
                "y_AP": cal["bregma"],
                "z_DV_bregma": round(dv_c, 2),
            },
        }
        surf = core.dorsal_dv(page, cal, ml_c)
        if surf is not None:
            res["brain_surface_dv_bregma"] = round(surf, 3)
            res["depth_from_surface"] = round(dv_c - surf, 3)

        if save and out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            pad_mm = 0.8
            clip = pymupdf.Rect(
                max(0, X0 + (ml_lo - pad_mm) * MM),
                max(0, YR0 + (dv_lo - pad_mm) * MM),
                min(page.rect.width, X0 + (ml_hi + pad_mm) * MM),
                min(page.rect.height, YR0 + (dv_hi + pad_mm) * MM),
            )
            x0p, y0p = int(round(clip.x0 / px)), int(round(clip.y0 / px))
            x1p, y1p = int(round(clip.x1 / px)), int(round(clip.y1 / px))
            crop_img = arr[y0p:y1p, x0p:x1p].copy()
            crop_mask = comp_mask[y0p:y1p, x0p:x1p]
            png = out_dir / f"measure_{abbr}_bregma{cal['bregma']:+.2f}_{side}.png"
            nuc._save_overlay(crop_img, crop_mask, cal, clip, dpi, png, abbr, res)
            res["overlay"] = str(png)
        results.append(res)

    return {
        "page": page.number + 1,
        "abbreviation": abbr,
        "calibration": cal,
        "sides": results,
    }


def _select_page_for_bregma(entries: List[Dict[str, Any]], target_ap: float) -> Dict[str, Any]:
    return min(entries, key=lambda e: (abs(e["bregma"] - target_ap), e["figure"]))


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_index(args: argparse.Namespace) -> int:
    pdf_path = resolve_pdf(args.pdf)
    entries = get_schematic_index(pdf_path)
    if args.bregma_min is not None:
        entries = [e for e in entries if e["bregma"] >= args.bregma_min]
    if args.bregma_max is not None:
        entries = [e for e in entries if e["bregma"] <= args.bregma_max]
    if args.json:
        print(json.dumps({"pdf": str(pdf_path), "count": len(entries), "pages": entries}, ensure_ascii=False, indent=2))
    else:
        print(f"PDF: {pdf_path} ({len(entries)} coronal vector schematics)")
        for e in entries:
            print(f"  Fig {e['figure']:3d} | p.{e['page']:3d} | Bregma {e['bregma']:+6.2f} mm | Interaural {e['interaural']:+6.2f} mm")
    return 0


def cmd_find(args: argparse.Namespace) -> int:
    pdf_path = resolve_pdf(args.pdf)
    entries = get_schematic_index(pdf_path)
    doc = pymupdf.open(str(pdf_path))
    query = args.abbr
    q_low = query.lower()
    hits = []
    for e in entries:
        pg = doc[e["page"] - 1]
        cal = calibrate_safe(pg, e)
        labels = _extract_anatomical_labels(pg, cal)
        matched = [
            lb for lb in labels
            if (q_low in lb["abbr"].lower() if args.fuzzy else lb["abbr"] == query)
        ]
        if matched:
            hits.append({
                "figure": e["figure"],
                "page": e["page"],
                "bregma": e["bregma"],
                "interaural": e["interaural"],
                "matches": matched,
            })
    doc.close()

    bregmas = [h["bregma"] for h in hits]
    summary = {
        "pdf": str(pdf_path),
        "query": query,
        "fuzzy": bool(args.fuzzy),
        "page_count": len(hits),
        "bregma_range": [max(bregmas), min(bregmas)] if bregmas else None,
        "hits": hits,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        if not hits:
            print(f"No coronal schematic matches for {query!r}. Try --fuzzy.")
            return 1
        print(f"Found {query!r} on {len(hits)} coronal schematics (Bregma {max(bregmas):+.2f} .. {min(bregmas):+.2f} mm):")
        for h in hits:
            pts = ", ".join(f"{m['abbr']}({m['ml']:+.2f}, {m['dv_bregma']:.2f})" for m in h["matches"][:4])
            print(f"  Fig {h['figure']:3d} | p.{h['page']:3d} | Bregma {h['bregma']:+6.2f} mm | {pts}")
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    pdf_path = resolve_pdf(args.pdf)
    entries = get_schematic_index(pdf_path)
    doc = pymupdf.open(str(pdf_path))

    chosen_meta = None
    if args.page is not None:
        chosen_meta = next((e for e in entries if e["page"] == args.page), {"page": args.page, "figure": None, "bregma": None})
    elif args.figure is not None:
        chosen_meta = next((e for e in entries if e["figure"] == args.figure), None)
        if not chosen_meta:
            raise RuntimeError(f"Figure {args.figure} not found in schematic index")
    elif args.bregma is not None:
        chosen_meta = _select_page_for_bregma(entries, args.bregma)
    else:
        # Auto-pick middle section where abbr appears
        cand = []
        for e in entries:
            pg = doc[e["page"] - 1]
            cal = calibrate_safe(pg, e)
            if nuc.find_labels(pg, cal, args.abbr):
                cand.append(e)
        if not cand:
            raise RuntimeError(f"Nucleus {args.abbr!r} not found in any coronal schematic")
        chosen_meta = cand[len(cand) // 2]

    page_no = chosen_meta["page"]
    page = doc[page_no - 1]
    cal = calibrate_safe(page, chosen_meta)
    out_dir = Path(args.out).expanduser().resolve() if not args.no_save else None

    # Use cyan ventricle detector for ventricle abbreviations or when label lies on cyan fill
    is_ventricle = args.abbr in VENTRICLE_ABBRS
    if not is_ventricle:
        labs = nuc.find_labels(page, cal, args.abbr)
        if labs:
            arr_chk, dpi_chk = core.render_array(page, dpi=150)
            px_chk = 72.0 / dpi_chk
            lx = min(arr_chk.shape[1] - 1, max(0, int(round(labs[0]["x_pt"] / px_chk))))
            ly = min(arr_chk.shape[0] - 1, max(0, int(round(labs[0]["y_pt"] / px_chk))))
            patch = arr_chk[max(0, ly - 6):ly + 7, max(0, lx - 6):lx + 7]
            if patch.size and _is_cyan_ventricle(patch).mean() > 0.25:
                is_ventricle = True

    if is_ventricle:
        res = _measure_ventricle_region(page, cal, args.abbr, dpi=min(args.dpi, 450), out_dir=out_dir, save=not args.no_save)
        res["pdf"] = str(pdf_path)
    else:
        # Auto-expand window if segmented region touches sampling clip border (e.g., large nuclei like CPu)
        window = args.window
        max_area = args.max_area
        res = None
        for win_try, area_try, dpi_try in [
            (window, max_area, args.dpi),
            (max(window, 1.8), max(max_area, 12.0), min(args.dpi, 600)),
            (max(window, 2.5), max(max_area, 18.0), min(args.dpi, 450)),
        ]:
            try:
                cand_res = nuc.measure(
                    pdf_path=str(pdf_path),
                    page_no=page_no,
                    abbr=args.abbr,
                    cal=cal,
                    dpi=dpi_try,
                    window=win_try,
                    min_area=args.min_area,
                    max_area=area_try,
                    out_dir=out_dir,
                    save=not args.no_save,
                )
            except RuntimeError:
                continue
            res = cand_res
            clipped = any(
                (abs(s["ml_lo"] - (s["label_ml"] - win_try)) < 0.08)
                or (abs(s["ml_hi"] - (s["label_ml"] + win_try)) < 0.08)
                or (abs(s["dv_lo"] - (s["label_dvb"] - win_try)) < 0.08)
                or (abs(s["dv_hi"] - (s["label_dvb"] + win_try)) < 0.08)
                for s in cand_res["sides"]
            )
            if not clipped:
                break
        if res is None:
            raise RuntimeError(f"Failed to segment nucleus {args.abbr!r} on page {page_no}")

    res["figure"] = chosen_meta.get("figure")
    slim = dict(res)
    slim["sides"] = [{k: v for k, v in s.items() if k != "candidates"} for s in res["sides"]]
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        jf = out_dir / f"measure_{args.abbr}_fig{chosen_meta.get('figure')}_p{page_no}.json"
        jf.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
        slim["json_path"] = str(jf)

    if args.json:
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    else:
        print(f"Nucleus: {args.abbr} | Fig {chosen_meta.get('figure')} (p.{page_no}) | Bregma {cal['bregma']:+.2f} mm")
        for s in slim["sides"]:
            c = s["coordinate"]
            print(
                f"  [{s['side']}] ML {s['ml_lo']:+.2f}..{s['ml_hi']:+.2f} mm | "
                f"DV_bregma {s['dv_lo']:.2f}..{s['dv_hi']:.2f} mm | area {s['area_mm2']:.3f} mm²"
            )
            print(f"        Target centroid (Bregma=0): AP {c['y_AP']:+.2f}, ML {c['x_ML']:+.2f}, DV -{c['z_DV_bregma']:.2f} mm")
            if "brain_surface_dv_bregma" in s:
                print(f"        Dorsal brain surface DV {s['brain_surface_dv_bregma']:.2f} mm -> depth below dura: {s['depth_from_surface']:.2f} mm")
            if s.get("overlay"):
                print(f"        Overlay PNG: {s['overlay']}")
    doc.close()
    return 0


def _evaluate_point(
    page: pymupdf.Page,
    cal: Dict[str, Any],
    arr: np.ndarray,
    dpi: int,
    labels: List[Dict[str, Any]],
    ap_req: float,
    ml_signed: float,
    dv_val: float,
    dv_ref: str,
    tag: str,
    color_rgb: Tuple[int, int, int],
) -> Dict[str, Any]:
    X0, YR0, MM = cal["X0"], cal["YR0"], cal["MM"]
    px = 72.0 / dpi
    surf = core.dorsal_dv(page, cal, ml_signed, dpi=dpi)
    dv_abs = abs(dv_val)
    if dv_ref == "dura":
        if surf is None:
            raise RuntimeError(f"Could not detect brain surface at ML={ml_signed:+.2f} mm")
        dv_bregma = surf + dv_abs
        dv_dura = dv_abs
    else:
        dv_bregma = dv_abs
        dv_dura = (dv_bregma - surf) if surf is not None else None

    x_pt = X0 + ml_signed * MM
    y_pt = YR0 + dv_bregma * MM
    xi = min(arr.shape[1] - 1, max(0, int(round(x_pt / px))))
    yi = min(arr.shape[0] - 1, max(0, int(round(y_pt / px))))

    # Sample local 7x7 patch for cyan ventricle detection
    patch = arr[max(0, yi - 3):yi + 4, max(0, xi - 3):xi + 4]
    in_ventricle = bool(patch.size and _is_cyan_ventricle(patch).mean() > 0.35)

    # Check ventral brain boundary at ml_signed
    outline_m = core._mask_of_color(arr, core.outline_rgb(page), tol=45)
    x0c = max(0, int(round((x_pt - 0.08 * MM) / px)))
    x1c = min(outline_m.shape[1] - 1, int(round((x_pt + 0.08 * MM) / px)))
    ys_out, _ = np.where(outline_m[:, x0c:x1c + 1])
    ventral_dv = float((ys_out.max() * px - YR0) / MM) if len(ys_out) else None

    warnings: List[str] = []
    if abs(ml_signed) < SSS_WARNING_ML_MM:
        warnings.append(
            f"SUPERIOR_SAGITTAL_SINUS_RISK: |ML|={abs(ml_signed):.2f} mm < {SSS_WARNING_ML_MM:.2f} mm "
            "(entry sits directly over/adjacent to midline superior sagittal sinus!)"
        )
    if surf is not None and dv_bregma < surf:
        warnings.append(f"OUTSIDE_BRAIN_DORSAL: DV_bregma={dv_bregma:.2f} mm is shallower than brain surface ({surf:.2f} mm)")
    if ventral_dv is not None and dv_bregma > ventral_dv:
        warnings.append(f"OUTSIDE_BRAIN_VENTRAL: DV_bregma={dv_bregma:.2f} mm exceeds ventral brain boundary ({ventral_dv:.2f} mm)")

    # Nearest anatomical labels (check same hemisphere first + mirrored absolute ML)
    def dist_same(lb: Dict[str, Any]) -> float:
        return math.hypot(lb["ml"] - ml_signed, lb["dv_bregma"] - dv_bregma)

    def dist_mirror(lb: Dict[str, Any]) -> float:
        return math.hypot(abs(lb["ml"]) - abs(ml_signed), lb["dv_bregma"] - dv_bregma)

    nearest_same = sorted(labels, key=dist_same)[:5]
    nearest_mirror = sorted(labels, key=dist_mirror)[:5]

    tissue_class = "VENTRICLE_CSF_CAVITY" if in_ventricle else (
        "OUTSIDE_BRAIN" if any(w.startswith("OUTSIDE_BRAIN") for w in warnings) else "BRAIN_PARENCHYMA"
    )

    return {
        "label": tag,
        "requested_ap": ap_req,
        "ap_delta_mm": round(ap_req - cal["bregma"], 3),
        "ml_mm": round(ml_signed, 3),
        "abs_ml_mm": round(abs(ml_signed), 3),
        "dv_ref_input": dv_ref,
        "dv_bregma_mm": round(dv_bregma, 3),
        "brain_surface_dv_bregma_mm": round(surf, 3) if surf is not None else None,
        "depth_below_brain_surface_mm": round(dv_dura, 3) if dv_dura is not None else None,
        "ventral_brain_dv_bregma_mm": round(ventral_dv, 3) if ventral_dv is not None else None,
        "in_cyan_ventricle": in_ventricle,
        "tissue_class": tissue_class,
        "warnings": warnings,
        "nearest_labels_exact_hemisphere": [
            {"abbr": lb["abbr"], "ml": lb["ml"], "dv_bregma": lb["dv_bregma"], "dist_mm": round(dist_same(lb), 3)}
            for lb in nearest_same
        ],
        "nearest_labels_bilateral_mirror": [
            {"abbr": lb["abbr"], "ml": lb["ml"], "dv_bregma": lb["dv_bregma"], "dist_mm": round(dist_mirror(lb), 3)}
            for lb in nearest_mirror
        ],
        "_x_pt": x_pt,
        "_y_pt": y_pt,
        "_color": color_rgb,
    }


def _render_check_plot(
    page: pymupdf.Page,
    cal: Dict[str, Any],
    fig_no: int,
    points: List[Dict[str, Any]],
    out_path: Path,
    dpi: int = 240,
) -> None:
    arr, dpi = core.render_array(page, dpi=dpi)
    px = 72.0 / dpi
    X0, YR0, MM = cal["X0"], cal["YR0"], cal["MM"]

    # Crop to schematic region (keep bottom ML ruler numbers fully visible, strip abbr footer)
    y_crop_pt = min(page.rect.height, 463.0)
    y_crop_px = int(round(y_crop_pt / px))
    crop = arr[:y_crop_px, :, :].copy()

    # Add crisp footer legend bar below schematic
    footer_h = 42 + 28 * len(points)
    canvas = np.full((crop.shape[0] + footer_h, crop.shape[1], 3), 250, dtype=np.uint8)
    canvas[:crop.shape[0], :, :] = crop

    im = Image.fromarray(canvas).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    # Subtle 1.0 mm / 0.5 mm grid over schematic box
    gx0 = int(round((X0 - 4.0 * MM) / px))
    gx1 = int(round((X0 + 4.0 * MM) / px))
    gy0 = int(round((YR0 + 0.0 * MM) / px))
    gy1 = int(round((YR0 + 6.0 * MM) / px))

    for step_i in range(-8, 9):
        ml_v = step_i * 0.5
        xp = int(round((X0 + ml_v * MM) / px))
        alpha = 65 if step_i % 2 == 0 else 28
        col = (120, 120, 140, alpha) if step_i != 0 else (90, 90, 120, 110)
        od.line([(xp, max(0, gy0)), (xp, min(crop.shape[0], gy1))], fill=col, width=1)
    for step_j in range(0, 13):
        dv_v = step_j * 0.5
        yp = int(round((YR0 + dv_v * MM) / px))
        if yp < crop.shape[0]:
            alpha = 65 if step_j % 2 == 0 else 28
            od.line([(max(0, gx0), yp), (min(crop.shape[1], gx1), yp)], fill=(120, 120, 140, alpha), width=1)

    # Highlight midline superior sagittal sinus danger zone if any point is near midline
    if any(p["abs_ml_mm"] < 0.60 for p in points):
        sx0 = int(round((X0 - SSS_WARNING_ML_MM * MM) / px))
        sx1 = int(round((X0 + SSS_WARNING_ML_MM * MM) / px))
        od.rectangle([(sx0, max(0, gy0)), (sx1, min(crop.shape[0], gy1))], fill=(220, 38, 38, 38))
        od.line([(sx0, max(0, gy0)), (sx0, min(crop.shape[0], gy1))], fill=(220, 38, 38, 140), width=1)
        od.line([(sx1, max(0, gy0)), (sx1, min(crop.shape[0], gy1))], fill=(220, 38, 38, 140), width=1)

    im = Image.alpha_composite(im, overlay).convert("RGB")
    dr = ImageDraw.Draw(im)
    f_lbl = _load_font(22)
    f_hdr = _load_font(22)
    f_row = _load_font(18)

    # Draw vertical needle trajectory + crisp crosshair for each point
    for idx, p in enumerate(points):
        xp = int(round(p["_x_pt"] / px))
        yp = int(round(p["_y_pt"] / px))
        col = p["_color"]
        surf = p["brain_surface_dv_bregma_mm"]
        y_top = int(round((YR0 + (surf if surf is not None else 0.0) * MM) / px))
        # Needle track line from skull/surface to target
        dr.line([(xp, max(gy0, int(round(YR0 / px)))), (xp, yp)], fill=col, width=3)
        # Outer white halo + target crosshair
        r = 14
        dr.ellipse([(xp - r - 2, yp - r - 2), (xp + r + 2, yp + r + 2)], outline=(255, 255, 255), width=5)
        dr.ellipse([(xp - r, yp - r), (xp + r, yp + r)], outline=col, width=3)
        dr.line([(xp - r - 10, yp), (xp + r + 10, yp)], fill=col, width=3)
        dr.line([(xp, yp - r - 10), (xp, yp + r + 10)], fill=col, width=3)
        # Callout badge (stagger vertical placement slightly to avoid collision when comparing multiple points)
        short_tag = f"{idx + 1}. {p['label']}"
        tb = dr.textbbox((0, 0), short_tag, font=f_lbl)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        if idx % 2 == 0:
            bx = xp + 22 if xp + 22 + tw + 16 < im.width - 40 else xp - tw - 38
            by = max(55, yp - th - 22)
        else:
            bx = xp + 22 if xp + 22 + tw + 16 < im.width - 40 else xp - tw - 38
            by = min(crop.shape[0] - th - 20, yp + 22)
        dr.rectangle([(bx - 6, by - 4), (bx + tw + 8, by + th + 6)], fill=(255, 255, 255), outline=col, width=2)
        dr.text((bx + 1, by), short_tag, fill=col, font=f_lbl)

    # Footer separator & summary rows
    fy = crop.shape[0]
    dr.line([(0, fy), (im.width, fy)], fill=(190, 195, 205), width=2)
    hdr = f"Paxinos 5th Ed (Compact) | Figure {fig_no} | Bregma {cal['bregma']:+.2f} mm (Interaural {cal['interaural']:+.2f} mm) | Scale {MM:.2f} pt/mm"
    dr.text((24, fy + 10), hdr, fill=(30, 41, 59), font=f_hdr)
    for idx, p in enumerate(points):
        row_y = fy + 42 + idx * 28
        col = p["_color"]
        near = ", ".join(x["abbr"] for x in p["nearest_labels_bilateral_mirror"][:3])
        warn_flag = " [WARNING: Midline/SSS Risk!]" if any("SINUS" in w for w in p["warnings"]) else ""
        dura_s = f"{p['depth_below_brain_surface_mm']:.2f}" if p["depth_below_brain_surface_mm"] is not None else "N/A"
        row_txt = (
            f"{idx + 1}. {p['label']}: AP {p['requested_ap']:+.2f} (plate {cal['bregma']:+.2f}), "
            f"ML {p['ml_mm']:+.2f}, DV -{p['dv_bregma_mm']:.2f} mm (below dura: {dura_s} mm) | "
            f"{p['tissue_class']} | Near: {near}{warn_flag}"
        )
        dr.ellipse([(24, row_y + 5), (36, row_y + 17)], fill=col)
        dr.text((46, row_y), row_txt, fill=(30, 41, 59), font=f_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def cmd_check(args: argparse.Namespace) -> int:
    pdf_path = resolve_pdf(args.pdf)
    entries = get_schematic_index(pdf_path)
    meta = _select_page_for_bregma(entries, args.ap)
    doc = pymupdf.open(str(pdf_path))
    page = doc[meta["page"] - 1]
    cal = calibrate_safe(page, meta)
    labels = _extract_anatomical_labels(page, cal)
    arr, dpi = core.render_array(page, dpi=300)

    def sign_ml(ml_v: float, side: str) -> float:
        if side == "left":
            return -abs(ml_v)
        if side == "right":
            return abs(ml_v)
        return ml_v

    palette = [
        (16, 133, 88),   # emerald green (primary safe / target 1)
        (214, 40, 40),   # crimson red (comparison / warning)
        (37, 99, 235),   # royal blue
        (180, 83, 9),    # amber
    ]

    ml_signed = sign_ml(args.ml, args.side)
    primary_color = (214, 40, 40) if abs(ml_signed) < SSS_WARNING_ML_MM else palette[0]
    primary_label = args.label or f"Target ({args.ap:+.2f}, {ml_signed:+.2f}, -{abs(args.dv):.2f})"

    points = [
        _evaluate_point(page, cal, arr, dpi, labels, args.ap, ml_signed, args.dv, args.dv_ref, primary_label, primary_color)
    ]

    for idx, spec in enumerate(args.compare or [], start=1):
        # Format: 'ML,DV,Label' OR 'AP,ML,DV,Label' (labels may contain commas)
        parts = [s.strip() for s in spec.split(",")]
        if len(parts) < 3:
            raise ValueError(f"Invalid --compare spec {spec!r}; use 'ML,DV,Label' or 'AP,ML,DV,Label'")
        try:
            _third_num = float(parts[2])
            is_four = len(parts) >= 4
        except ValueError:
            is_four = False
        if is_four:
            c_ap, c_ml, c_dv, c_lbl = float(parts[0]), float(parts[1]), _third_num, ",".join(parts[3:]).strip()
        else:
            c_ap, c_ml, c_dv, c_lbl = args.ap, float(parts[0]), float(parts[1]), ",".join(parts[2:]).strip()
        c_ml_s = sign_ml(c_ml, args.side) if (c_ml >= 0 and args.side in ("left", "right")) else c_ml
        c_col = (214, 40, 40) if abs(c_ml_s) < SSS_WARNING_ML_MM else palette[idx % len(palette)]
        if c_col == primary_color and len(palette) > 1:
            c_col = palette[(idx + 1) % len(palette)]
        points.append(_evaluate_point(page, cal, arr, dpi, labels, c_ap, c_ml_s, c_dv, args.dv_ref, c_lbl, c_col))

    out_png = None
    if not args.no_save:
        if args.out:
            out_png = Path(args.out).expanduser().resolve()
        else:
            out_dir = REPO_DIR / "output"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_png = out_dir / f"check_fig{meta['figure']}_ap{args.ap:+.2f}_ml{ml_signed:+.2f}_dv{abs(args.dv):.2f}.png"
        _render_check_plot(page, cal, meta["figure"], points, out_png, dpi=240)

    clean_points = [{k: v for k, v in p.items() if not k.startswith("_")} for p in points]
    payload = {
        "pdf": str(pdf_path),
        "matched_plate": {
            "figure": meta["figure"],
            "page": meta["page"],
            "bregma": cal["bregma"],
            "interaural": cal["interaural"],
            "scale_pt_per_mm": round(cal["MM"], 3),
        },
        "points": clean_points,
        "plot_png": str(out_png) if out_png else None,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        mp = payload["matched_plate"]
        print(f"Matched Plate: Figure {mp['figure']} (p.{mp['page']}) | Bregma {mp['bregma']:+.2f} mm | Interaural {mp['interaural']:+.2f} mm")
        for p in clean_points:
            print(f"  [{p['label']}]")
            print(f"    AP {p['requested_ap']:+.2f} mm (delta {p['ap_delta_mm']:+.2f} mm) | ML {p['ml_mm']:+.2f} mm | DV_bregma -{p['dv_bregma_mm']:.2f} mm")
            if p["brain_surface_dv_bregma_mm"] is not None:
                print(f"    Brain surface DV: {p['brain_surface_dv_bregma_mm']:.2f} mm | Depth below dura: {p['depth_below_brain_surface_mm']:.2f} mm")
            print(f"    Tissue class: {p['tissue_class']} (in_cyan_ventricle={p['in_cyan_ventricle']})")
            print("    Nearest labels (bilateral):", ", ".join(f"{x['abbr']} ({x['dist_mm']:.2f} mm)" for x in p["nearest_labels_bilateral_mirror"][:4]))
            for w in p["warnings"]:
                print(f"    [!] {w}")
        if out_png:
            print(f"Plot PNG: {out_png}")
    doc.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paxinos-atlas",
        description="Paxinos & Franklin Mouse Brain Atlas (5th Ed) stereotaxic CLI (index / find / measure / check).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # index
    sp_i = sub.add_parser("index", help="List coronal vector schematic pages (auto-skips photo plates)")
    sp_i.add_argument("--pdf", default=None)
    sp_i.add_argument("--bregma-min", type=float, default=None)
    sp_i.add_argument("--bregma-max", type=float, default=None)
    sp_i.add_argument("--json", action="store_true")
    sp_i.set_defaults(func=cmd_index)

    # find
    sp_f = sub.add_parser("find", help="Find all coronal sections containing a nucleus abbreviation")
    sp_f.add_argument("abbr", help="Nucleus abbreviation (e.g., LV, CPu, CA1, BLA)")
    sp_f.add_argument("--fuzzy", action="store_true", help="Case-insensitive substring search")
    sp_f.add_argument("--pdf", default=None)
    sp_f.add_argument("--json", action="store_true")
    sp_f.set_defaults(func=cmd_find)

    # measure
    sp_m = sub.add_parser("measure", help="Measure stereotaxic coordinates of a nucleus or ventricle")
    sp_m.add_argument("abbr", help="Nucleus/ventricle abbreviation (e.g., CPu, LV, CA1, AD)")
    sp_m.add_argument("--bregma", type=float, default=None, help="Target Bregma AP in mm (auto-matches closest Figure)")
    sp_m.add_argument("--figure", type=int, default=None, help="Exact atlas Figure number (1..100)")
    sp_m.add_argument("--page", type=int, default=None, help="Exact PDF page number (1-based)")
    sp_m.add_argument("--dpi", type=int, default=600)
    sp_m.add_argument("--window", type=float, default=1.0, help="Sampling window radius around label in mm")
    sp_m.add_argument("--min-area", type=float, default=0.01)
    sp_m.add_argument("--max-area", type=float, default=6.0)
    sp_m.add_argument("--out", default=str(REPO_DIR / "output"))
    sp_m.add_argument("--no-save", action="store_true")
    sp_m.add_argument("--pdf", default=None)
    sp_m.add_argument("--json", action="store_true")
    sp_m.set_defaults(func=cmd_measure)

    # check
    sp_c = sub.add_parser("check", help="Verify and plot (AP, ML, DV) stereotaxic coordinates with midline safety check")
    sp_c.add_argument("--ap", type=float, required=True, help="Anteroposterior from Bregma in mm (negative = posterior)")
    sp_c.add_argument("--ml", type=float, required=True, help="Mediolateral from midline in mm")
    sp_c.add_argument("--dv", type=float, required=True, help="Dorsoventral depth in mm (e.g., -2.50 or 2.50)")
    sp_c.add_argument("--side", choices=["left", "right", "signed"], default="right", help="Hemisphere sign convention")
    sp_c.add_argument("--dv-ref", choices=["bregma", "dura"], default="bregma", help="Zero reference for DV (skull at Bregma vs local brain surface)")
    sp_c.add_argument("--label", default=None, help="Display label for the primary point")
    sp_c.add_argument("--compare", action="append", default=[], help="Extra point to plot on same plate: 'ML,DV,Label' or 'AP,ML,DV,Label'")
    sp_c.add_argument("--out", default=None, help="Output PNG path")
    sp_c.add_argument("--no-save", action="store_true")
    sp_c.add_argument("--pdf", default=None)
    sp_c.add_argument("--json", action="store_true")
    sp_c.set_defaults(func=cmd_check)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
