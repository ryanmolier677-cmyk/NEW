import cv2, numpy as np
U = "/root/.claude/uploads/01553a60-b9bb-5987-831c-34fef29ff3a6/"
fac = cv2.imread(U + "affeac56-image.jpg").astype(np.float32)
logo = cv2.imread(U + "31081ba7-image.png").astype(np.float32)
H, W = fac.shape[:2]
rng = np.random.default_rng(1)

# ---------- 1. shrink the wall sign ----------
def shrink_sign(img, scale=0.66):
    x0, y0, x1, y1 = 414, 392, 666, 772          # wall panel between window frame, door frame and stone
    mx0, my0, mx1, my1 = 424, 490, 664, 712       # sign + halo
    reg = img[y0:y1, x0:x1].copy()
    hh, ww = reg.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    u, v = xx / ww - 0.5, yy / hh - 0.5
    terms = [np.ones_like(u)]
    for i in range(5):
        for j in range(5 - i):
            if i + j: terms.append((u ** i) * (v ** j))
    A = np.stack([t.ravel() for t in terms], 1)
    inside = np.zeros((hh, ww), bool); inside[my0 - y0:my1 - y0, mx0 - x0:mx1 - x0] = True
    # exclude the spotlight fixture itself from the fit
    sel = (~inside).ravel()
    bg = np.zeros_like(reg)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A[sel], reg[..., c].ravel()[sel], rcond=None)
        bg[..., c] = (A @ coef).reshape(hh, ww)
    m = np.zeros((hh, ww), np.float32); m[inside] = 1
    m = cv2.GaussianBlur(m, (0, 0), 4)
    grain = rng.normal(0, 1.6, (hh, ww, 1)).astype(np.float32)
    clean = reg * (1 - m[..., None]) + (bg + grain) * m[..., None]
    diff = np.abs(reg - bg).max(axis=2)
    letters = ((diff > 40) & inside).astype(np.uint8)
    dist = cv2.distanceTransform((1 - letters).astype(np.uint8), cv2.DIST_L2, 5)
    w = np.exp(-dist / 9.0)
    tap = np.zeros((hh, ww), np.float32)
    tap[my0 - y0 + 12:my1 - y0 - 12, mx0 - x0 + 12:mx1 - x0 - 12] = 1
    tap = cv2.GaussianBlur(tap, (0, 0), 7)
    layer = (reg - bg) * (w * m * tap)[..., None]
    cxs, cys = (mx0 + mx1) / 2 - x0, (my0 + my1) / 2 - y0
    M = np.float32([[scale, 0, cxs * (1 - scale)], [0, scale, cys * (1 - scale) - 8]])
    layer_s = cv2.warpAffine(layer, M, (ww, hh), flags=cv2.INTER_AREA)
    out = img.copy()
    out[y0:y1, x0:x1] = clean + layer_s
    return out

# ---------- 2. logo artwork as alpha masks ----------
def alpha_from(crop, lo=45, hi=150):
    mx = crop.max(axis=2)
    a = np.clip((mx - lo) / (hi - lo), 0, 1)
    return cv2.GaussianBlur(a, (0, 0), 0.6)
emblem_a = alpha_from(logo[328:576, 598:847])
full_a = alpha_from(logo[328:632, 180:1252])
# replace the tagline with the web address
from PIL import Image, ImageDraw, ImageFont
full_a[250:, :] = 0
txt = "www.molierestates.com"
fnt = ImageFont.truetype("/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf", 46)
track = 4
widths = [fnt.getlength(ch) for ch in txt]
tw = int(sum(widths) + track * (len(txt) - 1))
canvas = Image.new("L", (full_a.shape[1], full_a.shape[0]), 0)
d = ImageDraw.Draw(canvas)
x = (full_a.shape[1] - tw) / 2 + 2
for ch, wch in zip(txt, widths):
    d.text((x, 252), ch, font=fnt, fill=255)
    x += wch + track
full_a = np.maximum(full_a, np.asarray(canvas, np.float32) / 255)

# ---------- 3. frosted (etched-glass) vinyl on the window ----------
def frosted(img, alpha, cx, cy, width):
    h0, w0 = alpha.shape
    s = width / w0
    a = cv2.resize(alpha, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
    hh, ww = a.shape
    x0, y0 = int(cx - ww / 2), int(cy - hh / 2)
    A = np.zeros((H, W), np.float32); A[y0:y0 + hh, x0:x0 + ww] = a
    behind = cv2.GaussianBlur(img, (0, 0), 18)
    film = behind * 0.55 + np.array([226, 234, 240], np.float32) * 0.45   # warm white, lit from inside
    film = film * 1.04 + 6
    # very soft inner shadow line for a vinyl edge
    edge = cv2.GaussianBlur(A, (0, 0), 1.2) - A
    out = img * (1 - 0.82 * A[..., None]) + film * (0.82 * A[..., None])
    out = out * (1 - 0.15 * np.clip(-edge, 0, 1)[..., None])
    return out

base = shrink_sign(fac)
v1 = frosted(base.copy(), emblem_a, cx=250, cy=845, width=118)
v2 = frosted(base.copy(), full_a, cx=250, cy=845, width=290)
for name, im in (("escaparate-emblema", v1), ("escaparate-logo-horizontal", v2)):
    out = np.clip(im, 0, 255).astype(np.uint8)
    cv2.imwrite(f"/home/user/NEW/floorplan/{name}.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 93])
    cv2.imwrite(f"{name}_zoom.png", out[340:1150, 60:700])
print("ok", emblem_a.shape, full_a.shape)
