import cv2, numpy as np, math
from PIL import Image, ImageDraw, ImageFont
U = '/root/.claude/uploads/01553a60-b9bb-5987-831c-34fef29ff3a6/'
base = cv2.imread(U + '150ccc7b-image.jpg').astype(np.float32)
H, W = base.shape[:2]
OUT = '/home/user/NEW/floorplan/'

GREENS = [(30, 60, 22), (38, 78, 30), (26, 52, 20), (44, 92, 40), (52, 104, 58)]
GOLD = (60, 165, 215); CHAMP = (150, 200, 228); WARM = np.array([150, 215, 255], np.float32)

def needles(canvas, alpha, cx, cy, r, n, rng, dens_col=GREENS):
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi); d = r * math.sqrt(rng.uniform(0, 1))
        x, y = cx + d * math.cos(a), cy + d * math.sin(a)
        ang = rng.uniform(0, math.pi); L = rng.uniform(r * 0.25, r * 0.55)
        dx, dy = math.cos(ang) * L / 2, math.sin(ang) * L / 2
        col = dens_col[rng.integers(len(dens_col))]
        p1 = (int(x - dx), int(y - dy)); p2 = (int(x + dx), int(y + dy))
        cv2.line(canvas, p1, p2, col, 2, cv2.LINE_AA); cv2.line(alpha, p1, p2, 1.0, 2, cv2.LINE_AA)

def glow_layer(points, r_core=2.5, spread=9):
    g = np.zeros((H, W), np.float32); core = np.zeros((H, W), np.float32)
    for x, y in points:
        cv2.circle(g, (int(x), int(y)), int(r_core * 2), 1.0, -1, cv2.LINE_AA)
        cv2.circle(core, (int(x), int(y)), int(r_core), 1.0, -1, cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), spread)
    return core, g

def apply_lights(img, points, strength=1.0, r_core=2.5, spread=9):
    core, g = glow_layer(points, r_core, spread)
    img = img + WARM[None, None, :] * (g * 1.4 * strength)[..., None]
    img = img * (1 - core[..., None]) + np.array([200, 245, 255], np.float32) * core[..., None]
    return img

def ornament(canvas, alpha, x, y, r, col):
    cv2.circle(canvas, (int(x), int(y)), int(r), col, -1, cv2.LINE_AA)
    cv2.circle(alpha, (int(x), int(y)), int(r), 1.0, -1, cv2.LINE_AA)
    hl = tuple(min(255, int(c * 1.6) + 40) for c in col)
    cv2.circle(canvas, (int(x - r * 0.35), int(y - r * 0.35)), max(1, int(r * 0.3)), hl, -1, cv2.LINE_AA)

def bow(canvas, alpha, x, y, s, col):
    for sgn in (-1, 1):
        pts = np.int32([[x, y], [x + sgn * s * 1.3, y - s * 0.8], [x + sgn * s * 1.3, y + s * 0.6]])
        cv2.fillConvexPoly(canvas, pts, col, cv2.LINE_AA); cv2.fillConvexPoly(alpha, pts, 1.0, cv2.LINE_AA)
        tail = np.int32([[x, y], [x + sgn * s * 0.5, y + s * 1.9], [x + sgn * s * 0.95, y + s * 1.7]])
        cv2.fillConvexPoly(canvas, tail, tuple(int(c * 0.85) for c in col), cv2.LINE_AA); cv2.fillConvexPoly(alpha, tail, 1.0, cv2.LINE_AA)
    cv2.circle(canvas, (int(x), int(y)), int(s * 0.35), tuple(int(c * 0.8) for c in col), -1, cv2.LINE_AA)

def comp(img, canvas, alpha, shadow=True):
    a = cv2.GaussianBlur(alpha, (0, 0), 0.6)
    if shadow:
        sh = cv2.GaussianBlur(np.roll(np.roll(a, 8, 0), 5, 1), (0, 0), 7) * (1 - a)
        img = img * (1 - 0.35 * sh[..., None])
    return img * (1 - a[..., None]) + canvas * a[..., None]

# ---------- elements ----------
def arch_garland(img, seed=1, bows=True):
    rng = np.random.default_rng(seed)
    canvas = np.zeros_like(img); alpha = np.zeros((H, W), np.float32)
    p0, p1 = np.array([548., 905.]), np.array([985., 960.])      # along the top of the doorway
    pts = []
    for t in np.linspace(0, 1, 70):
        x, y = p0 + (p1 - p0) * t
        y += 6 * math.sin(t * math.pi * 3)
        needles(canvas, alpha, x, y, 30, 40, rng); pts.append((x, y))
    # drape down the left steel pillar a little
    for t in np.linspace(0, 1, 25):
        x, y = 548 + 6 * math.sin(t * 6), 905 + 230 * t
        needles(canvas, alpha, x, y, 26 - 8 * t, 30, rng); pts.append((x, y))
    lights = []
    for i, (x, y) in enumerate(pts[::2]):
        lights.append((x + rng.uniform(-18, 18), y + rng.uniform(-14, 14)))
    for (x, y) in [pts[12], pts[30], pts[48], pts[78]]:
        ornament(canvas, alpha, x + rng.uniform(-8, 8), y + 14, 9, GOLD)
    if bows:
        bow(canvas, alpha, 548, 905, 22, CHAMP); bow(canvas, alpha, 985, 960, 22, CHAMP)
    img = comp(img, canvas, alpha)
    return img, lights

def side_garland_lights(seed=2):
    rng = np.random.default_rng(seed)
    pts = []
    for y in np.linspace(950, 1500, 55):
        x = 955 + 22 * math.sin(y / 38) + rng.uniform(-10, 10)
        pts.append((x, y))
    return pts

def gold_bows_on_side(img):
    canvas = np.zeros_like(img); alpha = np.zeros((H, W), np.float32)
    for (x, y) in [(975, 990), (955, 1170), (968, 1370)]:
        bow(canvas, alpha, x, y, 20, CHAMP)
    return comp(img, canvas, alpha)

def pine(img, cx, base_y, h, w, seed):
    rng = np.random.default_rng(seed)
    canvas = np.zeros_like(img); alpha = np.zeros((H, W), np.float32)
    # pot
    ph, pw = h * 0.26, w * 0.62
    pot = np.int32([[cx - pw / 2, base_y - ph], [cx + pw / 2, base_y - ph], [cx + pw * 0.4, base_y], [cx - pw * 0.4, base_y]])
    cv2.fillConvexPoly(canvas, pot, (28, 28, 30), cv2.LINE_AA); cv2.fillConvexPoly(alpha, pot, 1.0, cv2.LINE_AA)
    cv2.line(canvas, (int(cx - pw / 2), int(base_y - ph)), (int(cx + pw / 2), int(base_y - ph)), (70, 70, 74), 3, cv2.LINE_AA)
    # gold band
    cv2.line(canvas, (int(cx - pw * 0.47), int(base_y - ph * 0.8)), (int(cx + pw * 0.47), int(base_y - ph * 0.8)), GOLD, 3, cv2.LINE_AA)
    top = base_y - ph - h * 0.78
    lights = []
    layers = 9
    for i in range(layers):
        t = (i + 1) / layers
        y = top + (base_y - ph - top) * t * 0.95
        r = w / 2 * t
        for _ in range(int(14 + 30 * t)):
            x = cx + rng.uniform(-r, r)
            yy = y + rng.uniform(-h * 0.06, h * 0.02)
            needles(canvas, alpha, x, yy, h * 0.05, 8, rng)
        for _ in range(int(3 + 6 * t)):
            lights.append((cx + rng.uniform(-r * 0.9, r * 0.9), y + rng.uniform(-h * 0.05, h * 0.01)))
    # tiny gold star on top
    cv2.circle(canvas, (int(cx), int(top)), 4, GOLD, -1, cv2.LINE_AA); cv2.circle(alpha, (int(cx), int(top)), 4, 1.0, -1)
    return comp(img, canvas, alpha), lights

def vinyl_text(img):
    # gold vinyl text on the frosted band of the left window, following its perspective
    txt = "Felices Fiestas  ·  Season's Greetings"
    f = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf', 120)
    w = int(f.getlength(txt)) + 40; h = 170
    im = Image.new('L', (w, h), 0); ImageDraw.Draw(im).text((20, 15), txt, font=f, fill=255)
    a = np.asarray(im, np.float32) / 255
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[25, 1532], [495, 1497], [495, 1527], [25, 1566]])
    M = cv2.getPerspectiveTransform(src, dst)
    aw = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_AREA)
    gold = np.array([95, 175, 215], np.float32)
    return img * (1 - 0.92 * aw[..., None]) + gold * (0.92 * aw[..., None])

def stars(img, seed=4):
    rng = np.random.default_rng(seed)
    canvas = np.zeros_like(img); alpha = np.zeros((H, W), np.float32)
    spots = [(95, 1010), (265, 1000), (400, 1110), (175, 1300), (365, 1290), (470, 1240), (50, 1450), (245, 1460)]
    for i, (x, y) in enumerate(spots):
        cv2.line(canvas, (x, 830), (x, y - 14), (210, 210, 210), 1, cv2.LINE_AA); cv2.line(alpha, (x, 830), (x, y - 14), 0.35, 1, cv2.LINE_AA)
        r = 18 if i % 2 == 0 else 13
        ptsS = []
        for k in range(10):
            ang = -math.pi / 2 + k * math.pi / 5
            rr = r if k % 2 == 0 else r * 0.45
            ptsS.append([x + rr * math.cos(ang), y + rr * math.sin(ang)])
        col = (232, 238, 242) if i % 2 == 0 else GOLD
        cv2.fillPoly(canvas, [np.int32(ptsS)], col, cv2.LINE_AA); cv2.fillPoly(alpha, [np.int32(ptsS)], 1.0, cv2.LINE_AA)
    return comp(img, canvas, alpha, shadow=False)

def evening(img, k=0.82):
    # slightly darker street so the warm lights read like late afternoon
    return img * k

def label(img, title, sub):
    im = np.clip(img, 0, 255).astype(np.uint8)
    pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil, 'RGBA')
    d.rectangle([0, H - 170, W, H], fill=(20, 17, 15, 200))
    f1 = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf', 54)
    f2 = ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', 30)
    d.text((40, H - 150), title, font=f1, fill=(232, 205, 150))
    d.text((40, H - 75), sub, font=f2, fill=(240, 236, 230))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

# ---------- option 1: garland arch + warm lights + champagne bows ----------
o1 = evening(base.copy())
o1, l1 = arch_garland(o1)
o1 = gold_bows_on_side(o1)
o1 = apply_lights(o1, l1 + side_garland_lights())
cv2.imwrite(OUT + 'navidad-1-arco.jpg', label(o1, '1 · Arco de guirnalda con luces', 'Guirnalda sobre la puerta, microluces cálidas y lazos champán'), [cv2.IMWRITE_JPEG_QUALITY, 90])

# ---------- option 2: two potted pines at the entrance ----------
o2 = evening(base.copy())
o2, lA = pine(o2, 1050, 1560, 330, 190, 11)
o2, lB = pine(o2, 470, 1640, 360, 210, 12)
o2 = apply_lights(o2, lA + lB + side_garland_lights(), r_core=2.2, spread=7)
cv2.imwrite(OUT + 'navidad-2-pinos.jpg', label(o2, '2 · Dos pinos en maceta negra', 'A cada lado de la entrada, con luces cálidas'), [cv2.IMWRITE_JPEG_QUALITY, 90])

# ---------- option 3: window — gold vinyl + hanging stars ----------
o3 = base.copy()
o3 = stars(o3)
o3 = vinyl_text(o3)
cv2.imwrite(OUT + 'navidad-3-escaparate.jpg', label(o3, '3 · Escaparate', 'Vinilo dorado "Felices Fiestas" y estrellas colgando entre los anuncios'), [cv2.IMWRITE_JPEG_QUALITY, 90])

# ---------- option 4: everything together ----------
o4 = evening(base.copy())
o4 = stars(o4); o4 = vinyl_text(o4)
o4, l1 = arch_garland(o4); o4 = gold_bows_on_side(o4)
o4, lA = pine(o4, 1050, 1560, 330, 190, 11)
o4, lB = pine(o4, 470, 1640, 360, 210, 12)
o4 = apply_lights(o4, l1 + lA + lB + side_garland_lights(), r_core=2.3, spread=8)
cv2.imwrite(OUT + 'navidad-4-todo.jpg', label(o4, '4 · Todo junto', 'Arco + pinos + escaparate'), [cv2.IMWRITE_JPEG_QUALITY, 90])
for i, n in enumerate(['1-arco', '2-pinos', '3-escaparate', '4-todo']):
    im = cv2.imread(OUT + f'navidad-{n}.jpg'); cv2.imwrite(f'nv{i+1}.jpg', cv2.resize(im[700:, 0:1300], (650, 658)))
print('ok')
