import cv2, numpy as np
U = "/root/.claude/uploads/01553a60-b9bb-5987-831c-34fef29ff3a6/"
fac = cv2.imread(U + "affeac56-image.jpg").astype(np.float32)
logo = cv2.imread(U + "31081ba7-image.png").astype(np.float32)
H, W = fac.shape[:2]
rng = np.random.default_rng(1)
SIGN_SCALES = (0.35, 1.08)   # (MOLIER word, rest of the sign)
DRAWN_SIGN = False
SIGN_CENTER_Y = 534           # vertical centre of the wall sign (was ~602)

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
    # ---- re-layout: "MOLIER ESTATES" / "BOUTIQUE" / "—— X ——" / "ALFOMBRAS PEÑA" ----
    s2 = SIGN_SCALES[1]
    R = lambda ya, yb: (ya - y0, yb - y0)
    bands = {"MOL": R(503, 564), "EB": R(564, 599), "X": R(599, 643), "ALF": R(643, 702)}
    dark = (((bg - reg).mean(axis=2) > 45) & inside).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    def lbbox(xa, xb, ya, yb):
        sub = dark[ya:yb, xa:xb]
        ys, xs = np.where(sub > 0)
        return xa + xs.min(), xa + xs.max() + 1, ya + ys.min(), ya + ys.max() + 1
    ya, yb = bands["EB"]
    xa, xb = mx0 - x0, mx1 - x0
    colsum = dark[ya:yb, xa:xb].sum(axis=0)
    lx0, lx1, _, _ = lbbox(xa, xb, ya, yb)
    mid = (lx0 + lx1) // 2
    gaps = [x for x in range(mid - 40, mid + 40) if colsum[x - xa] == 0]
    # widest run of empty columns near the middle = the word space
    runs, cur = [], []
    for x in gaps:
        if cur and x != cur[-1] + 1: runs.append(cur); cur = []
        cur.append(x)
    if cur: runs.append(cur)
    space = max(runs, key=len); xsplit = (space[0] + space[-1]) // 2
    pieces = {"MOL": (xa, xb) + bands["MOL"], "EST": (xa, xsplit) + bands["EB"], "BOU": (xsplit, xb) + bands["EB"],
              "X": (xa, xb) + bands["X"], "ALF": (xa, xb) + bands["ALF"]}
    pad = 14
    def grab(key):
        pxa, pxb, pya, pyb = pieces[key]
        bx0, bx1, by0, by1 = lbbox(pxa, pxb, pya, pyb)
        wmask = np.zeros((hh, ww), np.float32)
        top_lim = pya if key in ("EST", "BOU") else 0
        wmask[max(by0 - pad, top_lim):by1 + pad, max(bx0 - pad, pxa if key == "BOU" else 0):(bx1 + pad if key != "EST" else pxb)] = 1
        wmask = cv2.GaussianBlur(wmask, (0, 0), 3)
        return layer * wmask[..., None], (bx0, bx1, by0, by1)
    parts = {k: grab(k) for k in pieces}
    cap = lambda k: parts[k][1][3] - parts[k][1][2]
    wid = lambda k: parts[k][1][1] - parts[k][1][0]
    s1 = s2 * cap("EST") / cap("MOL")           # MOLIER letters = same height as the rest
    cx_ = 544 - x0
    capH = cap("EST") * s2
    gap = capH * 1.0
    line1 = wid("MOL") * s1 + gap + wid("EST") * s2
    place = []                                    # (key, scale, target left, target letter-top)
    T0 = 0.0
    place.append(("MOL", s1, cx_ - line1 / 2, T0 + capH - cap("MOL") * s1))
    place.append(("EST", s2, cx_ - line1 / 2 + wid("MOL") * s1 + gap, T0))
    L2 = T0 + capH * 1.6
    place.append(("BOU", s2, cx_ - wid("BOU") * s2 / 2, L2))
    eb_top = parts["EST"][1][2]
    for k in ("X", "ALF"):
        place.append((k, s2, cx_ - wid(k) * s2 / 2, L2 + (parts[k][1][2] - eb_top) * s2))
    bottom = place[-1][3] + cap("ALF") * s2
    shift = (SIGN_CENTER_Y - y0) - bottom / 2       # centre the block vertically
    layer_s = np.zeros_like(layer)
    for k, sc, left, top in place:
        lay, (bx0, bx1, by0, by1) = parts[k]
        Mk = np.float32([[sc, 0, left - sc * bx0], [0, sc, top + shift - sc * by0]])
        layer_s += cv2.warpAffine(lay, Mk, (ww, hh), flags=cv2.INTER_AREA)
    out = img.copy()
    if DRAWN_SIGN:
        out[y0:y1, x0:x1] = clean
        return out
    # keep only the original dark letters, then rebuild one even backlight glow behind them
    dk = -np.minimum(layer_s, 0).mean(axis=2)
    a = np.clip((dk - 8) / 60, 0, 1)
    n_, lab_, st_, _ = cv2.connectedComponentsWithStats((a > 0.3).astype(np.uint8))
    keep = np.zeros(n_, bool); keep[1:] = (st_[1:, 4] >= 12) & ((st_[1:, 3] >= 4) | (st_[1:, 2] >= 30))
    a = a * cv2.dilate(keep[lab_].astype(np.uint8), np.ones((3, 3), np.uint8))
    sh = np.roll(a, 2, axis=0)
    halo = 0.9 * cv2.GaussianBlur(sh, (0, 0), 2.5) + 0.75 * cv2.GaussianBlur(sh, (0, 0), 7) + 0.35 * cv2.GaussianBlur(sh, (0, 0), 16)
    halo = np.clip(halo, 0, 1.4)[..., None]
    reg2 = clean + np.array([95, 185, 255], np.float32) * halo * 0.55
    reg2 = reg2 * (1 + 0.25 * halo)
    reg2 = reg2 * (1 - a[..., None]) + np.array([34, 38, 44], np.float32) * a[..., None]
    out[y0:y1, x0:x1] = reg2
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

# ---------- clean, perfectly aligned backlit sign ----------
def render_sign(img, cx=544, cy=SIGN_CENTER_Y, cap=12.5):
    from PIL import Image, ImageDraw, ImageFont
    S = 6
    rx0, ry0, rx1, ry1 = 414, 392, 666, 772
    cw, ch = (rx1 - rx0) * S, (ry1 - ry0) * S
    fp = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
    probe = ImageFont.truetype(fp, 100)
    capr = probe.getbbox("H")[3] - probe.getbbox("H")[1]
    fnt = ImageFont.truetype(fp, int(round(100 * cap * S / capr)))
    capS = cap * S
    track = capS * 0.11
    canvas = Image.new("L", (cw, ch), 0); d = ImageDraw.Draw(canvas)
    def width(t): return sum(fnt.getlength(c) for c in t) + track * (len(t) - 1)
    def line(t, ytop):
        x = cw / 2 - width(t) / 2 + (cx - (rx0 + rx1) / 2) * S
        top_off = fnt.getbbox("H")[1]
        for c in t:
            d.text((x, ytop - top_off), c, font=fnt, fill=255); x += fnt.getlength(c) + track
    lead = capS * 1.75
    ys = [0, lead, lead * 2.25, lead * 3.5]
    total = ys[-1] + capS
    top = (cy - ry0) * S - total / 2
    line("MOLIER ESTATES", top + ys[0])
    line("BOUTIQUE", top + ys[1])
    # —— X ——
    xw = fnt.getlength("X")
    line("X", top + ys[2])
    rule_w = width("ALFOMBRAS PEÑA") / 2 - xw / 2 - capS * 0.9
    ry = top + ys[2] + capS * 0.55; th = max(2, int(S * 0.9))
    mid = cw / 2 + (cx - (rx0 + rx1) / 2) * S
    d.rectangle([mid - xw / 2 - capS * 0.9 - rule_w, ry - th / 2, mid - xw / 2 - capS * 0.9, ry + th / 2], fill=255)
    d.rectangle([mid + xw / 2 + capS * 0.9, ry - th / 2, mid + xw / 2 + capS * 0.9 + rule_w, ry + th / 2], fill=255)
    line("ALFOMBRAS PEÑA", top + ys[3])
    a = cv2.resize(np.asarray(canvas, np.float32) / 255, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_AREA)
    # backlit halo: light spills on the wall around and slightly below the letters
    sh = np.roll(a, 2, axis=0)
    halo = 0.9 * cv2.GaussianBlur(sh, (0, 0), 2.5) + 0.75 * cv2.GaussianBlur(sh, (0, 0), 7) + 0.35 * cv2.GaussianBlur(sh, (0, 0), 16)
    halo = np.clip(halo, 0, 1.4)
    reg = img[ry0:ry1, rx0:rx1]
    warm = np.array([95, 185, 255], np.float32)
    reg = reg + warm * (halo[..., None] * 0.55)
    reg = reg * (1 + 0.25 * halo[..., None])
    letter = np.array([34, 38, 44], np.float32)
    reg = reg * (1 - a[..., None]) + letter * a[..., None]
    out = img.copy(); out[ry0:ry1, rx0:rx1] = np.clip(reg, 0, 255)
    return out

# base = render_sign(base)

# ---------- 4. LED property panels on steel wires ----------
ref = cv2.imread(U + "4d047cbe-image.png").astype(np.float32)
boxes = {"p2": (346, 1024, 516, 1256), "brandA": (2, 1392, 186, 1698), "p3": (690, 1016, 838, 1254),
         "p4": (336, 1396, 510, 1700), "p5": (690, 1380, 840, 1650), "p6": (332, 1762, 514, 2084),
         "p7": (676, 1742, 840, 2022), "brandB": (2, 1018, 188, 1256), "p9": (2, 1782, 184, 2098)}
grid = [["p4", "p2", "p3", "p6"],
        ["p5", "brandA", "p7", "p9"],
        ["p2", "p4", "p6", "p3"],
        ["p9", "p5", "brandB", "p7"],
        ["p6", "p3", "p4", "p2"]]
PW, PH = 54, 74            # panel outer size (~27 x 37 cm)
cols_x = [119, 189, 259, 329]
rows_y = [500, 594, 688, 782, 876]

def led_panels(img):
    # steel wires full height of the glass, one pair per column
    wires = np.zeros((H, W), np.float32)
    for x in cols_x:
        for wx in (x + 7, x + PW - 7):
            cv2.line(wires, (wx, 378), (wx, 1096), 1.0, 1, cv2.LINE_AA)
    img = img * (1 - 0.45 * wires[..., None]) + np.array([200, 200, 205], np.float32) * (0.45 * wires[..., None])
    glow = np.zeros((H, W), np.float32)
    for r, row in enumerate(grid):
        for c, key in enumerate(row):
            x0, y0 = cols_x[c], rows_y[r]
            glow[y0:y0 + PH, x0:x0 + PW] = 1
    glow = cv2.GaussianBlur(glow, (0, 0), 7)
    img = img + np.array([235, 240, 245], np.float32) * (0.22 * glow[..., None])
    for r, row in enumerate(grid):
        for c, key in enumerate(row):
            x0, y0 = cols_x[c], rows_y[r]
            bx0, by0, bx1, by1 = boxes[key]
            poster = ref[by0:by1, bx0:bx1]
            b = 4                                     # lit white border of the light panel
            poster = cv2.resize(poster, (PW - 2 * b, PH - 2 * b), interpolation=cv2.INTER_AREA)
            poster = np.clip((poster - 128) * 1.12 + 128 + 14, 0, 255)
            img[y0:y0 + PH, x0:x0 + PW] = np.array([248, 250, 252], np.float32)
            img[y0 + b:y0 + PH - b, x0 + b:x0 + PW - b] = poster
            # clear acrylic edge + chrome clamps on the wires
            cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + PW, y0 + PH), (205, 210, 214), 1, cv2.LINE_AA)
            for cx_ in (x0 + 7, x0 + PW - 7):
                for cy_ in (y0 + 1, y0 + PH - 2):
                    cv2.circle(img, (cx_, cy_), 2, (215, 215, 220), -1, cv2.LINE_AA)
    return img

v3 = led_panels(base.copy())
v3 = frosted(v3, full_a, cx=250, cy=1038, width=270)
# "× ALFOMBRAS PEÑA" frosted line above the logo
from PIL import Image, ImageDraw, ImageFont
def text_alpha(txt, font_path, size, track):
    f_ = ImageFont.truetype(font_path, size)
    ws = [f_.getlength(ch) for ch in txt]
    tw = int(sum(ws) + track * (len(txt) - 1)) + 20
    cv_ = Image.new("L", (tw, int(size * 1.6)), 0); d = ImageDraw.Draw(cv_)
    x = 10
    for ch, wch in zip(txt, ws):
        d.text((x, int(size * 0.2)), ch, font=f_, fill=255); x += wch + track
    a = np.asarray(cv_, np.float32) / 255
    ys, xs = np.where(a > 0.05)
    return a[ys.min() - 2:ys.max() + 3, xs.min() - 2:xs.max() + 3]
alf_a = text_alpha("× ALFOMBRAS PEÑA", "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 120, 14)
v3 = frosted(v3, alf_a, cx=250, cy=978, width=178)
v1 = frosted(base.copy(), emblem_a, cx=250, cy=845, width=118)
v2 = frosted(base.copy(), full_a, cx=250, cy=845, width=290)
for name, im in (("escaparate-emblema", v1), ("escaparate-logo-horizontal", v2), ("escaparate-led", v3)):
    out = np.clip(im, 0, 255).astype(np.uint8)
    cv2.imwrite(f"/home/user/NEW/floorplan/{name}.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 93])
    cv2.imwrite(f"{name}_zoom.png", out[340:1150, 60:700])
print("ok")
