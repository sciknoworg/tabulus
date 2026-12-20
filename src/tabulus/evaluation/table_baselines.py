"""Non-generative, crop-controlled PDF extraction and native MinerU alignment.

The image registration step locates the already supplied crop, without reading
any gold CSV. All text for the PDF baseline comes from the source PDF.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class CropRegion:
    bbox: tuple[float, float, float, float]  # coordinates in displayed page points
    correlation: float
    margin: float
    crop_rotation: int  # counterclockwise rotation applied to crop to match page


def _ink(pix):
    import numpy as np
    # Pixel dimensions must match their image metadata; discard alpha.
    if pix.n != 1:
        import pymupdf as fitz
        pix = fitz.Pixmap(fitz.csGRAY, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return 1.0 - arr[:, :, 0].astype(np.float32) / 255.0


def _half(a):
    h,w = a.shape
    a = a[:h-h%2, :w-w%2]
    return a.reshape(a.shape[0]//2, 2, a.shape[1]//2, 2).mean(axis=(1,3))


def _ncc(search, template):
    """Normalized cross-correlation with an integral-image denominator."""
    import numpy as np
    from scipy.signal import fftconvolve
    h,w = template.shape
    if h < 10 or w < 10 or h > search.shape[0] or w > search.shape[1]:
        return None
    t = template.astype(np.float64)
    t -= t.mean()
    tn = np.sum(t*t)
    if tn <= 1e-8:
        return None
    s = search.astype(np.float64)
    def window_sum(a):
        sat = np.pad(a.cumsum(0).cumsum(1), ((1,0),(1,0)))
        return sat[h:,w:] - sat[:-h,w:] - sat[h:,:-w] + sat[:-h,:-w]
    sums = window_sum(s)
    variance = np.maximum(window_sum(s*s)-sums*sums/(h*w), 1e-12)
    values = fftconvolve(s,t[::-1,::-1],mode="valid") / np.sqrt(variance*tn)
    y,x = np.unravel_index(values.argmax(),values.shape)
    best = float(values[y,x])
    # Require uniqueness except small pixel-level translations.
    exclusion = 8
    values[max(0,y-exclusion):y+exclusion+1, max(0,x-exclusion):x+exclusion+1] = -1
    second = float(values.max())
    return best, second, int(x), int(y)


def locate_crop(page, crop):
    """Locate a JVSTA 144-dpi image on the rendered source page.

    Registration is image-to-image, never gold-text matching. At 1 point per
    comparison pixel, the accuracy is approximately one PDF point. Reject
    weak or ambiguous matches rather than guessing a bounding box.
    """
    import numpy as np
    import pymupdf as fitz
    source = _half(_ink(page.get_pixmap(matrix=fitz.Matrix(2,2),colorspace=fitz.csGRAY,alpha=False)))
    crop_ink = _ink(fitz.Pixmap(str(crop)))
    target = _half(crop_ink)
    options = []
    for k in range(4):
        rotated = np.rot90(target,k)
        result = _ncc(source,rotated)
        if result is not None:
            best,second,x,y = result
            h,w = rotated.shape
            options.append((best,second,x,y,w,h,k))
    if not options:
        raise ValueError(f"No feasible 144-dpi registration for {crop}")
    options.sort(reverse=True)
    best,second,x,y,w,h,k = options[0]
    runner_up = max(second, options[1][0] if len(options)>1 else -1)
    if best < .80 or best-runner_up < .04:
        raise ValueError(f"Weak or ambiguous registration: {crop}, correlation={best:.4f}, margin={best-runner_up:.4f}")
    r=page.rect
    bbox=(r.x0+x,r.y0+y,min(r.x1,r.x0+x+w),min(r.y1,r.y0+y+h))
    return CropRegion(bbox,best,best-runner_up,k*90)


def extract_pdf_grid(page, region):
    """Fixed PyMuPDF text strategy, no OCR or gold-derived dimensions.

    Project the displayed crop back to PDF coordinates, then create an upright
    clipped vector PDF page. This preserves PDF text, including rotated pages.
    Select the largest detected table by area, irrespective of its cell values.
    """
    import pymupdf as fitz
    clip = fitz.Rect(region.bbox) * page.derotation_matrix
    # show_pdf_page's clip is in source page coordinates when rotation is zero.
    old_rotation = page.rotation
    source_doc = page.parent
    # The temporary page is upright in the same orientation as the supplied crop.
    angle = (-old_rotation - region.crop_rotation) % 360
    w,h = clip.width,clip.height
    if angle % 180:
        w,h = h,w
    with fitz.open() as cropped:
        dst = cropped.new_page(width=w,height=h)
        try:
            page.set_rotation(0)
            dst.show_pdf_page(dst.rect, source_doc, page.number, clip=clip, rotate=angle)
        finally:
            page.set_rotation(old_rotation)
        finder = dst.find_tables(strategy="text")
        if not finder.tables:
            return [], {"candidate_tables":0,"selected_bbox":None,"text_characters":len(dst.get_text())}
        selected=max(finder.tables,key=lambda t:fitz.Rect(t.bbox).get_area())
        raw=[[str(cell) if cell is not None else "" for cell in row] for row in selected.extract()]
        # PyMuPDF's text strategy may introduce wholly empty separator rows.
        # Remove only empty rows and wholly empty columns from its output.
        rows = [row for row in raw if any(cell.strip() for cell in row)]
        width = max((len(row) for row in rows), default=0)
        cols = [i for i in range(width) if any(i < len(r) and r[i].strip() for r in rows)]
        rows = [[r[i] if i < len(r) else "" for i in cols] for r in rows]
        return rows, {"candidate_tables":len(finder.tables),"selected_bbox":list(selected.bbox),
                      "text_characters":len(dst.get_text()),"raw_rows":len(raw),
                      "raw_columns":width,"retained_rows":len(rows),"retained_columns":len(cols)}


def iou(a,b):
    if len(a)!=4 or len(b)!=4 or not all(isfinite(float(x)) for x in (*a,*b)):
        return 0.0
    x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3])
    inter=max(0,x1-x0)*max(0,y1-y0)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(area_a+area_b-inter) if area_a+area_b>inter else 0.0


def mineru_bbox(raw, page_rect):
    """Decode MinerU content-list's normalized [0,1000] bbox."""
    if not isinstance(raw,(list,tuple)) or len(raw)!=4:
        return None
    try:
        x0,y0,x1,y1=map(float,raw)
    except (ValueError,TypeError):
        return None
    if not 0<=x0<x1<=1000 or not 0<=y0<y1<=1000:
        return None
    return (page_rect.x0+x0*page_rect.width/1000,page_rect.y0+y0*page_rect.height/1000,
            page_rect.x0+x1*page_rect.width/1000,page_rect.y0+y1*page_rect.height/1000)


def match_regions(gold_regions, native_regions, threshold=.50):
    """One-to-one maximum IoU matching on the same page; never use gold content.

    Only pairs that meet the threshold are eligible. Unmatched gold fragments
    are counted as failures. A native table is never reused for another fragment.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not gold_regions or not native_regions:
        return {}
    scores=np.array([[iou(a[1],b[1]) if a[0]==b[0] else 0
                      for b in native_regions] for a in gold_regions])
    n,m=scores.shape
    # Dummy columns allow all unmatched assignments. Prefer more eligible
    # matches, then higher IoU, without rewarding invalid links.
    reward=np.zeros((n,m+n))
    reward[:,:m]=np.where(scores>=threshold,1+scores/(min(n,m)+1),0)
    rows,cols=linear_sum_assignment(reward,maximize=True)
    return {int(i):(int(j),float(scores[i,j])) for i,j in zip(rows,cols) if j<m and scores[i,j]>=threshold}
