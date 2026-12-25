import argparse
import math
import os
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RAMP = " .,:;i1tfLCG08@"
RAMP_ARR = np.array(list(RAMP))
BIRD_COLOR = np.array([246, 238, 220], dtype=np.float32)
CLOUD_BODY = (240, 210, 205)
CLOUD_DOT = (245, 205, 200)
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + 0.5) / 16.0
CENTER = (0.51, 0.43)
WINDOW_BG = (7, 6, 10)
TEXT_COLOR = (216, 207, 192)
PALETTES = [
    (
        np.array([72, 208, 255], dtype=np.float32),
        np.array([232, 250, 255], dtype=np.float32),
        np.array([22, 34, 64], dtype=np.float32),
    ),
    (
        np.array([255, 168, 42], dtype=np.float32),
        np.array([255, 248, 220], dtype=np.float32),
        np.array([46, 22, 14], dtype=np.float32),
    ),
    (
        np.array([255, 240, 120], dtype=np.float32),
        np.array([255, 255, 242], dtype=np.float32),
        np.array([50, 38, 18], dtype=np.float32),
    ),
    (
        np.array([255, 148, 212], dtype=np.float32),
        np.array([255, 240, 248], dtype=np.float32),
        np.array([58, 22, 44], dtype=np.float32),
    ),
]
FORE = [
    (0.04, -0.08), (0.18, -0.25), (0.42, -0.42), (0.68, -0.49),
    (0.88, -0.45), (0.97, -0.32), (0.94, -0.13), (0.81, 0.03),
    (0.60, 0.10), (0.35, 0.09), (0.14, 0.06), (0.04, 0.04),
]
HIND = [
    (0.05, 0.04), (0.34, 0.09), (0.60, 0.16), (0.72, 0.30),
    (0.68, 0.46), (0.52, 0.58), (0.32, 0.60), (0.16, 0.48),
    (0.08, 0.32), (0.04, 0.16),
]
FONTS = [
    "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf",
    "/System/Library/Fonts/Menlo.ttc", "/Library/Fonts/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "DejaVuSansMono.ttf", "consola.ttf", "cour.ttf",
]

def shrink(pts, cx, cy, scale):
    return [(cx + (x - cx) * scale, cy + (y - cy) * scale) for x, y in pts]
FORE_IN = shrink(FORE, 0.45, -0.17, 0.78)
HIND_IN = shrink(HIND, 0.34, 0.33, 0.77)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def fly_frames(cols, rows, count=16):
    S = 8
    W, H = cols * S, rows * 2 * S
    R = min(W, H) * 0.45
    cx, cy = W * 0.50, H * 0.56
    yaw, pitch, roll = 0.28, 0.50, -0.30
    cyaw, syaw = math.cos(yaw), math.sin(yaw)
    cpit, spit = math.cos(pitch), math.sin(pitch)
    crol, srol = math.cos(roll), math.sin(roll)

    def project(x3, y3, z3):
        x1 = x3 * cyaw - z3 * syaw
        z1 = x3 * syaw + z3 * cyaw
        sy = y3 * cpit - z1 * spit
        rx = x1 * crol - sy * srol
        ry = x1 * srol + sy * crol
        return (cx + rx * R, cy + ry * R)

    def wing(wx, wy, side, flap):
        flex = flap - 0.14 * (wx ** 1.5) * math.sin(flap)
        return project(side * wx * math.cos(flex), wy, wx * math.sin(flex))

    def oval(ox, oy, rx, ry, side, flap, steps=12):
        return [
            wing(ox + rx * math.cos(2.0 * math.pi * i / steps),
                 oy + ry * math.sin(2.0 * math.pi * i / steps),
                 side, flap)
            for i in range(steps)
        ]
    frames = []
    for k in range(count):
        u = k / count
        if u < 0.74:
            phase = 2.0 * math.pi * (u / 0.74)
            flap_near = 0.42 + 0.74 * math.sin(phase - 0.5 * math.pi)
            flap_far = 0.42 + 0.74 * math.sin(phase - 0.5 * math.pi - 0.14)
        else:
            glide = (u - 0.74) / 0.26
            flap_near = -0.18 + 0.08 * math.sin(math.pi * glide)
            flap_far = -0.16 + 0.08 * math.sin(math.pi * glide)
        layers = [Image.new("L", (W, H), 0) for _ in range(5)]
        da, dr, dw, dc, ds = [ImageDraw.Draw(im) for im in layers]
        def paint_wing(side, flap, light):
            lit = clamp(light * (0.76 + 0.28 * math.cos(flap)), 0.52, 1.0)
            shade = int(round(lit * 255))
            spot_shade = min(255, int(round(lit * 1.10 * 255)))
            for outer, inner in ((HIND, HIND_IN), (FORE, FORE_IN)):
                big = [wing(x, y, side, flap) for x, y in outer]
                small = [wing(x, y, side, flap) for x, y in inner]
                da.polygon(big, fill=255)
                dr.polygon(big, fill=255)
                dw.polygon(big, fill=0)
                dc.polygon(big, fill=0)
                ds.polygon(big, fill=shade)
                dr.polygon(small, fill=0)
                dw.polygon(small, fill=255)
                dc.polygon(small, fill=0)
                ds.polygon(small, fill=shade)
            for ox, oy, rx, ry in ((0.64, -0.26, 0.13, 0.09), (0.44, -0.10, 0.09, 0.07), (0.40, 0.34, 0.11, 0.09)):
                spot = oval(ox, oy, rx, ry, side, flap)
                dr.polygon(spot, fill=0)
                dw.polygon(spot, fill=0)
                dc.polygon(spot, fill=255)
                ds.polygon(spot, fill=spot_shade)
        def paint_body():
            body = [
                project(x, y, 0.04) for x, y in (
                    (0.0, -0.24), (0.055, -0.17), (0.065, -0.05),
                    (0.052, 0.10), (0.036, 0.28), (0.0, 0.38),
                    (-0.036, 0.28), (-0.052, 0.10), (-0.065, -0.05), (-0.055, -0.17),
                )
            ]
            da.polygon(body, fill=255)
            dr.polygon(body, fill=255)
            dw.polygon(body, fill=0)
            dc.polygon(body, fill=0)
            ds.polygon(body, fill=215)
            width = max(2, S // 3)
            for sgn in (-1.0, 1.0):
                antenna = [
                    project(sgn * 0.02, -0.22, 0.05),
                    project(sgn * 0.12, -0.37, 0.09),
                    project(sgn * 0.22, -0.45, 0.10),
                ]
                da.line(antenna, fill=235, width=width)
                dr.line(antenna, fill=235, width=width)
                ds.line(antenna, fill=210, width=width)
        paint_wing(-1.0, flap_far, 0.80)
        paint_body()
        paint_wing(1.0, flap_near, 1.00)
        alpha, rim, fill, accent, shade = [
            np.asarray(im.resize((cols, rows), Image.BOX), dtype=np.float32) / 255.0 for im in layers
        ]
        if rows >= 2 and cols >= 2:
            gy, gx = np.gradient(alpha)
            diag = gx * gy
        else:
            diag = np.zeros_like(alpha)
        frames.append((alpha, rim, fill, accent, shade, diag))
    return frames

def bird_frames(cols, rows, count=12):
    S = 8
    W, H = cols * S, rows * 2 * S
    frames = []
    for k in range(count):
        u = k / count
        if u < 0.72:
            theta = 2.0 * math.pi * (u / 0.72)
            flap_near = math.cos(theta)
            flap_far = math.cos(theta - 0.38)
        else:
            glide = (u - 0.72) / 0.28
            flap_near = 0.26 + 0.06 * math.cos(2.0 * math.pi * glide)
            flap_far = 0.22 + 0.06 * math.cos(2.0 * math.pi * glide)
        im = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(im)
        cx, cy = W * 0.48, H * 0.55
        def P(dx, dy):
            return (cx + dx * W, cy + dy * W)
        def draw_wing(root, flap, span, chord, shade):
            rx, ry = root
            wx = rx - span * 0.34
            wy = ry - flap * span * 0.42
            tx = wx - span * (0.66 + 0.08 * abs(flap))
            ty = wy - flap * span * 0.52
            lead_elbow = (wx + chord * 0.25, wy - chord * 0.12)
            trail_elbow = (wx - chord * 0.45, wy + chord * 0.55)
            trail_root = (rx - chord * 1.15, ry + chord * 0.32)
            lead_root = (rx + chord * 0.35, ry - chord * 0.15)
            d.polygon([P(*q) for q in (lead_root, lead_elbow, trail_elbow, trail_root)], fill=shade)
            d.polygon([P(*q) for q in (lead_elbow, (tx, ty), trail_elbow)], fill=shade)
        draw_wing((0.05, -0.02), flap_far, 0.36, 0.11, 185)
        d.ellipse([P(-0.18, -0.042), P(0.15, 0.052)], fill=255)
        d.ellipse([P(0.10, -0.062), P(0.23, 0.015)], fill=255)
        d.ellipse([P(0.17, -0.075), P(0.26, -0.012)], fill=255)
        d.polygon([P(0.25, -0.058), P(0.35, -0.038), P(0.25, -0.022)], fill=255)
        d.polygon([P(-0.15, -0.022), P(-0.36, -0.052), P(-0.32, 0.0),
                   P(-0.37, 0.042), P(-0.15, 0.032)], fill=245)
        draw_wing((0.02, 0.0), flap_near, 0.40, 0.13, 255)
        alpha = np.asarray(im.resize((cols, rows), Image.BOX), dtype=np.float32) / 255.0
        if rows >= 2 and cols >= 2:
            gy, gx = np.gradient(alpha)
            diag = gx * gy
        else:
            diag = np.zeros_like(alpha)
        frames.append((alpha, diag))
    return frames

class Scene:

    def __init__(self, a):
        self.a = a
        path = a.image
        if not os.path.isabs(path) and not os.path.exists(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        if not os.path.exists(path):
            sys.exit(f"Image not found: {a.image}\nPut your picture next to daisy_ascii.py and name it pic.jpg")
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            sys.exit(f"Failed to open image '{path}': {e}")
        self.cols = a.cols
        self.rows = max(8, int(a.cols * img.height / img.width * 0.5))
        self.Wo, self.Ho = self.cols * 4, self.rows * 8
        self.Ws, self.Hs = self.cols * 8, self.rows * 16
        self.base = np.asarray(img.resize((self.Ws, self.Hs), Image.LANCZOS))
        self.base = self.recolor_sky(self.base)
        self.ghost = self.find_ghost()
        self.gx = ((np.arange(self.Wo) + 0.5) / self.Wo - 0.5).astype(np.float32)[None, :]
        self.gy = ((np.arange(self.Ho) + 0.5) / self.Ho - 0.5).astype(np.float32)[:, None]
        self.cam = (1.08, 0.5, 0.5)
        self.setup()

    def recolor_sky(self, base):
        spec = self.a.sky_color
        if spec.lower() in ("keep", "none", ""):
            return base
        try:
            parts = [int(v.strip()) for v in spec.split(",")]
            if len(parts) != 3:
                raise ValueError("Expected 3 RGB values")
            target = np.array(parts, dtype=np.float32)
        except ValueError as e:
            sys.exit(f"Invalid --sky-color '{spec}': {e} (use R,G,B or 'keep')")
        f = base.astype(np.float32)
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        w = np.clip((r - np.maximum(g, b) - 40.0) / 80.0, 0.0, 1.0)[..., None]
        shade = (r / 175.0)[..., None]
        new = np.clip(target * shade, 0, 255)
        return np.clip(f * (1 - w) + new * w, 0, 255).astype(np.uint8)

    def find_ghost(self):
        a, base = self.a, self.base
        h, w, _ = base.shape
        gray = base.mean(axis=2)
        x0, y0, x1, y1 = a.ghost_box
        box = np.zeros((h, w), dtype=bool)
        box[int(h * y0):int(h * y1), int(w * x0):int(w * x1)] = True
        m = ((gray > a.ghost_thresh) & box).astype(np.uint8) * 255
        im = Image.fromarray(m).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(5))
        return np.asarray(im, dtype=np.float32) / 255.0

    def setup(self):
        a = self.a
        rng = np.random.default_rng(7)
        self.birds = []
        self.bird_sprites = {}
        if a.birds > 0:
            scale = max(0.75, self.cols / 90.0)
            sizes = {
                "near": (max(12, int(round(15 * scale))), max(4, int(round(5 * scale)))),
                "mid": (max(9, int(round(10 * scale))), max(3, int(round(4 * scale)))),
                "far": (max(5, int(round(6 * scale))), max(2, int(round(2 * scale)))),
            }
            for tier, (c, r) in sizes.items():
                self.bird_sprites[tier] = bird_frames(c, r)
        for i in range(a.birds):
            if i == 0:
                tier = "near"
                y = rng.uniform(0.28, 0.55)
                speed = rng.uniform(0.052, 0.068)
                rate = 1.15
            elif i == 1:
                tier = "mid"
                y = rng.uniform(0.15, 0.42)
                speed = rng.uniform(0.038, 0.050)
                rate = 1.45
            else:
                tier = "far"
                y = rng.uniform(0.08, 0.35)
                speed = rng.uniform(0.024, 0.036)
                rate = 1.85
            self.birds.append(dict(
                tier=tier,
                x0=rng.random(),
                y=y,
                speed=speed,
                dir=float(rng.choice([1, 1, 1, -1])),
                ph=rng.random(),
                rate=rate,
            ))
        self.waves = []
        for _ in range(10):
            k, th = rng.uniform(0.1, 0.28), rng.uniform(0, math.pi)
            self.waves.append((k * math.cos(th), k * math.sin(th), rng.uniform(0.02, 0.05),
                               rng.random() * 6.28, rng.uniform(0.5, 1.0)))
        n = a.petals
        self.petals = dict(
            x0=rng.random(n), y0=rng.random(n), vx=rng.uniform(0.04, 0.11, n),
            vy=rng.uniform(0.005, 0.03, n), amp=rng.uniform(0.01, 0.03, n),
            f=rng.uniform(1.0, 2.5, n), ph=rng.random(n) * 6.28,
            ch=rng.choice(list("*o.,"), n)
        )
        n = a.ash
        self.ash = dict(
            x0=rng.random(n), y0=rng.random(n), vx=rng.uniform(-0.01, 0.015, n),
            vy=rng.uniform(0.025, 0.07, n), amp=rng.uniform(0.003, 0.012, n),
            f=rng.uniform(0.8, 2.0, n), ph=rng.random(n) * 6.28,
            ch=rng.choice(list(".,'"), n)
        )
        n = a.stars
        self.stars = dict(
            x=rng.random(n), y=rng.random(n), tw=rng.uniform(1.5, 4.0, n),
            ph=rng.random(n) * 6.28
        )
        self.flies = []
        self.fly_sprites = {}
        if a.butterflies > 0:
            scale = max(0.80, self.cols / 90.0)
            sizes = {
                "near": (max(14, int(round(17 * scale))), max(6, int(round(8 * scale)))),
                "mid": (max(10, int(round(12 * scale))), max(5, int(round(6 * scale)))),
                "far": (max(7, int(round(8 * scale))), max(3, int(round(4 * scale)))),
            }
            for tier, (c, r) in sizes.items():
                self.fly_sprites[tier] = fly_frames(c, r)
        for i in range(max(0, a.butterflies)):
            if i == 0 or (i >= 5 and i % 3 == 0):
                tier = "near"
                y_base = rng.uniform(0.56, 0.80)
                vx = rng.uniform(0.036, 0.052)
                flap_hz = rng.uniform(1.05, 1.35)
                bob = rng.uniform(0.045, 0.075)
            elif i % 2 == 1:
                tier = "mid"
                y_base = rng.uniform(0.36, 0.66)
                vx = rng.uniform(0.025, 0.040)
                flap_hz = rng.uniform(1.30, 1.65)
                bob = rng.uniform(0.035, 0.060)
            else:
                tier = "far"
                y_base = rng.uniform(0.24, 0.52)
                vx = rng.uniform(0.016, 0.028)
                flap_hz = rng.uniform(1.55, 1.95)
                bob = rng.uniform(0.025, 0.045)
            self.flies.append(dict(
                tier=tier,
                x0=(i + 0.35 + 0.3 * rng.random()) / max(1, a.butterflies),
                y_base=y_base,
                dir=1.0 if i % 2 == 0 else -1.0,
                vx=vx,
                flap_hz=flap_hz,
                bob=bob,
                ph=rng.random() * 6.28,
                hover_f=rng.uniform(0.32, 0.62),
                meander_f=rng.uniform(0.65, 1.25),
                color=i % len(PALETTES),
            ))

    def beat(self, t):
        a = self.a
        if not a.bpm:
            return 0.0
        b = (t - a.beat_offset) * a.bpm / 60.0
        return math.exp(-7.0 * (b % 1.0)) if b >= 0 else 0.0

    def camera(self, t, pulse):
        a = self.a
        p = 0.5 - 0.5 * math.cos(2 * math.pi * t / a.loop)
        z = 1.08 + (a.zoom - 1.08) * p
        cx = 0.5 + (CENTER[0] - 0.5) * p
        cy = 0.5 + (CENTER[1] - 0.5) * p + a.pan * math.cos(2 * math.pi * t / a.loop)
        half = 0.5 / z
        cx, cy = clamp(cx, half, 1 - half), clamp(cy, half, 1 - half)
        sh = a.shake * pulse
        cx += (sh * math.sin(t * 61.0) + 0.15 * math.sin(t * 0.9)) / self.cols / z
        cy += (sh * math.cos(t * 73.0) + 0.15 * math.cos(t * 0.7)) / self.rows / z
        return z, cx, cy

    def warp(self, t, pulse):
        a, rows, cols = self.a, self.rows, self.cols
        Ws, Hs = self.Ws, self.Hs
        z, cx, cy = self.camera(t, pulse)
        self.cam = (z, cx, cy)
        sxn = cx + self.gx / z
        syn = cy + self.gy / z
        ix = np.clip((sxn * Ws).astype(np.int32), 0, Ws - 1)
        iy = np.clip((syn * Hs).astype(np.int32), 0, Hs - 1)
        ghost = self.ghost[iy, ix]
        depth = np.clip((syn - a.horizon + 0.02) / (1.0 - a.horizon + 0.02), 0, 1)
        strength = (depth ** 0.55) * (1 - ghost)
        phase = t * a.speed
        gust = (0.5 + 0.5 * np.sin(sxn * 4.2 + syn * 5.5 - phase * 1.15)) ** 1.6
        flutter = (
            np.sin(sxn * 11.0 + syn * 14.0 - phase * 1.8)
            + 0.45 * np.sin(sxn * 21.0 - syn * 9.0 + phase * 2.3)
        )
        unit = a.amp / cols * (1 + a.pulse * pulse)
        lean = (1.35 * gust - 0.25) + 0.35 * flutter
        dx = unit * strength * lean
        dy = unit * (Ws / Hs) * strength * (
            0.45 * gust + 0.22 * np.sin(sxn * 14.0 + syn * 9.0 - phase * 1.5)
        )
        px = np.clip(((sxn + dx) * Ws).astype(np.int32), 0, Ws - 1)
        py = np.clip(((syn + dy) * Hs).astype(np.int32), 0, Hs - 1)
        frame = self.base[py, px]
        rgb = frame.reshape(rows, 8, cols, 4, 3).mean(axis=(1, 3))
        gcell = ghost.reshape(rows, 8, cols, 4).mean(axis=(1, 3))
        wind = (gust * strength).reshape(rows, 8, cols, 4).mean(axis=(1, 3))
        horizon = (a.horizon - cy) * z + 0.5
        return rgb, gcell, horizon, wind

    def glow(self, rgb, gcell, t, pulse):
        im = Image.fromarray((np.clip(gcell, 0, 1) * 255).astype(np.uint8))
        g1 = np.asarray(im.filter(ImageFilter.GaussianBlur(2.5)), dtype=np.float32) / 255
        g2 = np.asarray(im.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32) / 255
        halo = np.clip(0.8 * g1 + 0.7 * g2, 0, 1)
        flick = 0.65 + 0.2 * math.sin(t * 9.1) * math.sin(t * 2.3) + 0.15 * math.sin(t * 23.0)
        add = halo[..., None] * (flick + 0.5 * pulse) * np.array([255, 225, 205]) * 0.5
        return np.clip(rgb + add, 0, 255)

    def shade(self, rgb, gcell, t):
        m = np.clip(gcell, 0.0, 1.0)
        filled = np.nonzero(m.max(axis=1) > 0.5)[0]
        if len(filled) < 3:
            return rgb
        top, bot = filled[0], filled[-1]
        im = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.0))
        core = np.asarray(im, dtype=np.float32) / 255.0
        r = np.arange(self.rows, dtype=np.float32)[:, None]
        c = np.arange(self.cols, dtype=np.float32)[None, :]
        v = np.clip((r - top) / max(1, bot - top), 0.0, 1.0)
        fade = 1.0 - 0.6 * v ** 1.4
        shimmer = 0.10 * np.sin(r * 0.9 - t * 2.6 + c * 0.35) + 0.05 * np.sin(r * 2.1 - t * 4.3)
        tone = np.clip((0.30 + 0.70 * core ** 1.5) * fade + shimmer, 0.12, 1.0)
        fig = (tone * 255.0)[..., None] * np.array([1.0, 0.97, 0.92], dtype=np.float32)
        return rgb * (1.0 - m[..., None]) + fig * m[..., None]

    def glitch(self, rgb, gcell, t):
        every = self.a.glitch_every
        dur = 0.35
        if not every or t < every or (t % every) > dur:
            return rgb
        k = 1 - (t % every) / dur
        rng = np.random.default_rng(int(t * 24))
        out = rgb.copy()
        for _ in range(int(3 + 6 * k)):
            r0 = int(rng.integers(0, self.rows - 1))
            h = int(rng.integers(1, 5))
            s = int(rng.integers(-12, 13) * k)
            out[r0:r0 + h] = np.roll(out[r0:r0 + h], s, axis=1)
        sp = max(1, int(round(2 * k)))
        out[..., 0] = np.roll(out[..., 0], sp, axis=1)
        out[..., 2] = np.roll(out[..., 2], -sp, axis=1)
        out = np.clip(out * (1 + 0.3 * k), 0, 255)
        keep = gcell > 0.5
        out[keep] = rgb[keep]
        return out

    def cells(self, rgb):
        lifted = np.power(np.clip(rgb / 255.0, 0.0, 1.0), 0.82) * 255.0
        lum = np.clip((lifted @ np.array([0.299, 0.587, 0.114])) / 255.0 * 1.22, 0, 1)
        idx = (lum * (len(RAMP) - 1)).astype(int)
        return RAMP_ARR[idx].copy(), np.clip(lifted * 1.35, 0, 255), np.clip(rgb * 0.34, 0, 255)

    def draw_stars(self, chars, fg, gcell, sky, t):
        S = self.stars
        if len(S["x"]) == 0 or sky < 5:
            return
        b = 0.5 + 0.5 * np.sin(S["tw"] * t + S["ph"])
        r = (S["y"] * (sky - 3)).astype(int)
        c = (S["x"] * self.cols).astype(int)
        ok = (b > 0.2) & (gcell[r, c] < 0.5)
        sym = np.where(b > 0.66, "*", np.where(b > 0.4, "+", "."))
        col = np.array([255, 225, 170]) * (0.5 + 0.5 * b)[:, None]
        chars[r[ok], c[ok]] = sym[ok]
        fg[r[ok], c[ok]] = col[ok]

    def draw_drift(self, chars, fg, gcell, D, t, color):
        if len(D["x0"]) == 0:
            return
        x = (D["x0"] + D["vx"] * t + D["amp"] * np.sin(D["f"] * t + D["ph"])) % 1.0
        y = (D["y0"] + D["vy"] * t + 0.01 * np.sin(D["f"] * 1.7 * t + D["ph"])) % 1.0
        c = np.clip((x * self.cols).astype(int), 0, self.cols - 1)
        r = np.clip((y * self.rows).astype(int), 0, self.rows - 1)
        ok = gcell[r, c] < 0.5
        chars[r[ok], c[ok]] = D["ch"][ok]
        fg[r[ok], c[ok]] = color

    def draw_clouds(self, chars, fg, bg, gcell, hs, t):
        a = self.a
        sky = int(hs * self.rows)
        if a.clouds <= 0 or sky < 6:
            return
        R, C = min(sky, self.rows), self.cols
        X = (np.arange(C) + 0.5)[None, :]
        Y = ((np.arange(R) + 0.5) * 2.0)[:, None]
        n = sum(amp * np.sin(kx * (X - v * t * C) + ky * Y + ph)
                for kx, ky, v, ph, amp in self.waves)
        n = 0.5 + 0.5 * n / sum(w[4] for w in self.waves)
        yy = ((np.arange(R) + 0.5) / sky)[:, None]
        wy = np.clip((yy - 0.12) / 0.5, 0, 1)
        thr = 0.54 - 0.05 * (a.clouds - 1.0)
        dens = np.clip((n - thr) / 0.12, 0, 1) * wy
        B = np.tile(BAYER, (R // 4 + 1, C // 4 + 1))[:R, :C]
        ok = gcell[:R] < 0.5
        solid = (dens > 0.55) & ok
        dots = (~solid) & (dens > 0.06) & (dens * 1.6 > B) & ok
        body = np.array(CLOUD_BODY, dtype=np.float32)
        mix = (0.45 + 0.5 * dens)[..., None]
        top = bg[:R]
        top[solid] = (top * (1 - mix) + body * mix)[solid]
        chars[:R][solid] = " "
        chars[:R][dots] = np.where(dens > 0.3, "o", np.where(dens > 0.15, ":", "."))[dots]
        fg[:R][dots] = CLOUD_DOT

    def draw_birds(self, chars, fg, bg, gcell, sky, t):
        limit = min(self.rows, int(sky))
        if limit < 4:
            return
        for b in self.birds:
            frames = self.bird_sprites[b["tier"]]
            ph = (t * b["rate"] + b["ph"]) % 1.0
            alpha, diag = frames[int(ph * len(frames)) % len(frames)]
            if b["dir"] < 0:
                alpha = alpha[:, ::-1]
                diag = -diag[:, ::-1]
            h, w = alpha.shape
            x = (b["x0"] + b["dir"] * b["speed"] * t) % 1.36 - 0.18
            cc = int(x * self.cols) - w // 2
            lift = -0.55 * math.sin(2.0 * math.pi * min(ph / 0.72, 1.0)) if ph < 0.72 else 0.15
            room = max(0, limit - h)
            rc = int(round(b["y"] * room + lift + 0.35 * math.sin(t * 1.1 + b["ph"] * 6.28)))
            rc = int(clamp(rc, 0, room))
            r0, r1 = max(0, rc), min(limit, rc + h)
            c0, c1 = max(0, cc), min(self.cols, cc + w)
            if r0 >= r1 or c0 >= c1:
                continue
            al = alpha[r0 - rc:r1 - rc, c0 - cc:c1 - cc]
            d = diag[r0 - rc:r1 - rc, c0 - cc:c1 - cc]
            m = (al > 0.14) & (gcell[r0:r1, c0:c1] < 0.5)
            if not np.any(m):
                continue
            glyph = np.full(al.shape, "~", dtype="<U1")
            glyph[al <= 0.32] = "."
            glyph[(al <= 0.32) & (d < -0.008)] = "/"
            glyph[(al <= 0.32) & (d > 0.008)] = "\\"
            mid = (al > 0.32) & (al <= 0.64)
            glyph[mid] = "v"
            glyph[mid & (d < -0.012)] = "/"
            glyph[mid & (d > 0.012)] = "\\"
            core = al > 0.64
            glyph[core] = "W"
            glyph[core & (d < -0.02)] = "V"
            glyph[core & (d > 0.02)] = "M"
            chars[r0:r1, c0:c1][m] = glyph[m]
            mix = np.clip(0.45 + 0.55 * al[m], 0.0, 1.0)[:, None]
            f = fg[r0:r1, c0:c1]
            f[m] = f[m] * (1.0 - mix) + BIRD_COLOR * mix
            g = bg[r0:r1, c0:c1]
            g[m] = g[m] * (1.0 - 0.38 * al[m])[:, None]

    def draw_flies(self, chars, fg, bg, gcell, t):
        if not self.flies:
            return
        z, cam_x, cam_y = self.cam
        bx0, by0, bx1, by1 = self.a.ghost_box
        fx = ((bx0 + bx1) / 2 - cam_x) * z + 0.5
        fy = ((by0 + by1) / 2 - cam_y) * z + 0.5
        half_w = (bx1 - bx0) * z * 0.5
        half_h = (by1 - by0) * z * 0.5
        orbit = {"near": 1.0, "mid": 1.45, "far": 1.9}
        ramp = np.array(list("coLCG8@"))
        for bf in self.flies:
            frames = self.fly_sprites[bf["tier"]]
            wing_col, accent_col, rim_col = PALETTES[bf["color"]]
            hover = 0.5 + 0.5 * math.sin(t * bf["hover_f"] + bf["ph"])
            ang = bf["ph"] + bf["dir"] * t * bf["vx"] * 9.0
            k = orbit[bf["tier"]]
            wob = 1.0 + 0.12 * math.sin(t * bf["meander_f"] + bf["ph"])
            rx = (half_w + 0.07) * k * wob
            ry = (half_h * 0.55 + 0.03) * k * wob
            depth = math.sin(ang)
            x = fx + rx * math.cos(ang)
            flap = (t * bf["flap_hz"] + 0.25 * hover + bf["ph"] / 6.28) % 1.0
            alpha, rim, fill, accent, shade, diag = frames[int(flap * len(frames)) % len(frames)]
            if depth * bf["dir"] > 0:
                alpha = alpha[:, ::-1]
                rim = rim[:, ::-1]
                fill = fill[:, ::-1]
                accent = accent[:, ::-1]
                shade = shade[:, ::-1]
                diag = -diag[:, ::-1]
            h, w = alpha.shape
            lift = -0.018 * math.sin(2.0 * math.pi * min(flap / 0.74, 1.0)) if flap < 0.74 else 0.004
            y = clamp(
                fy - 0.03 + 0.5 * ry * depth
                + 0.5 * bf["bob"] * math.sin(t * bf["meander_f"] + bf["ph"] * 1.5) + lift,
                0.05,
                0.95,
            )
            rc = int(round(y * self.rows)) - h // 2
            cc = int(round(x * self.cols)) - w // 2
            r0, r1 = max(0, rc), min(self.rows, rc + h)
            c0, c1 = max(0, cc), min(self.cols, cc + w)
            if r0 >= r1 or c0 >= c1:
                continue
            sr = slice(r0 - rc, r1 - rc)
            sc = slice(c0 - cc, c1 - cc)
            al = alpha[sr, sc]
            rm = rim[sr, sc]
            wf = fill[sr, sc]
            ac = accent[sr, sc]
            sh = shade[sr, sc]
            d = diag[sr, sc]
            m = al > 0.16
            if depth < 0:
                m = m & (gcell[r0:r1, c0:c1] < 0.5)
            if not np.any(m):
                continue
            glyph = np.full(al.shape, "o", dtype="<U1")
            edge = al <= 0.38
            glyph[edge] = "."
            glyph[edge & (d < -0.008)] = "/"
            glyph[edge & (d > 0.008)] = "\\"
            mid = (al > 0.38) & (al <= 0.68)
            glyph[mid] = "c"
            glyph[mid & (d < -0.012)] = "/"
            glyph[mid & (d > 0.012)] = "\\"
            core = al > 0.68
            idx = np.clip((sh * (len(ramp) - 1)).astype(int), 0, len(ramp) - 1)
            glyph[core] = ramp[idx][core]
            glyph[core & (rm > wf)] = "#"
            glyph[core & (ac > 0.25)] = "*"
            chars[r0:r1, c0:c1][m] = glyph[m]
            am = al[m]
            rmm = rm[m]
            wm = wf[m]
            acm = ac[m]
            total = np.maximum(rmm + wm + acm, 1e-4)[:, None]
            base = (rim_col * rmm[:, None] + wing_col * wm[:, None] + accent_col * acm[:, None]) / total
            lit = np.clip(sh[m] / np.maximum(am, 1e-4), 0.55, 1.08)[:, None]
            col = np.clip(base * lit, 0, 255)
            mix = np.clip(am * 1.15, 0.0, 1.0)[:, None]
            f = fg[r0:r1, c0:c1]
            g = bg[r0:r1, c0:c1]
            f[m] = f[m] * (1.0 - mix) + np.clip(col * 1.22, 0, 255) * mix
            g[m] = g[m] * (1.0 - mix) + np.clip(col * 0.44, 0, 255) * mix

    def scan(self, fg, bg, t):
        rows = self.rows
        r = np.arange(rows)
        f = np.where(r % 2 == 1, 0.72, 1.0)
        band = (t * 10) % (rows + 6) - 3
        f = f * (1 + 0.28 * np.exp(-(((r - band) / 2.0) ** 2)))
        return fg * f[:, None, None], bg * f[:, None, None]

    def frame(self, t):
        pulse = self.beat(t)
        rgb, gcell, hs, wind = self.warp(t, pulse)
        rgb = self.glow(rgb, gcell, t, pulse)
        shine = wind[..., None] * np.array([255, 240, 200], dtype=np.float32) * (0.24 + 0.14 * pulse)
        rgb = np.clip(rgb + shine, 0, 255)
        rgb = self.glitch(rgb, gcell, t)
        rgb = self.shade(rgb, gcell, t)
        chars, fg, bg = self.cells(rgb)
        sky = hs * self.rows
        self.draw_stars(chars, fg, gcell, sky, t)
        self.draw_clouds(chars, fg, bg, gcell, hs, t)
        self.draw_drift(chars, fg, gcell, self.ash, t, (185, 185, 185))
        self.draw_drift(chars, fg, gcell, self.petals, t, (255, 245, 225))
        self.draw_birds(chars, fg, bg, gcell, sky, t)
        self.draw_flies(chars, fg, bg, gcell, t)
        if not self.a.no_scanlines:
            fg, bg = self.scan(fg, bg, t)
        return chars, np.clip(fg, 0, 255).astype(np.uint8), np.clip(bg, 0, 255).astype(np.uint8)

def ansi(chars, fg, bg):
    rows, cols = chars.shape
    fl, bl, cl = fg.reshape(-1, 3).tolist(), bg.reshape(-1, 3).tolist(), chars.reshape(-1).tolist()
    cells = [
        f"\x1b[38;2;{f[0]};{f[1]};{f[2]}m\x1b[48;2;{b[0]};{b[1]};{b[2]}m{c}"
        for f, b, c in zip(fl, bl, cl)
    ]
    return "\n".join("".join(cells[r * cols:(r + 1) * cols]) + "\x1b[0m" for r in range(rows))

def load_font(size):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()

class Renderer:

    def __init__(self, rows, cols, max_w, max_h):
        self.rows, self.cols = rows, cols
        cw, ch, size = 8, 16, 12
        for size in range(28, 5, -1):
            font = load_font(size)
            cw = max(1, int(math.ceil(font.getlength("M"))))
            ch = max(1, sum(font.getmetrics()))
            if cw * cols <= max_w and ch * rows <= max_h:
                break
        self.cw, self.ch = cw, ch
        self.width, self.height = cw * cols, ch * rows
        big = load_font(size * 2)
        atlas = np.zeros((95, ch, cw), dtype=np.float32)
        for code in range(32, 127):
            im = Image.new("L", (cw * 2, ch * 2), 0)
            ImageDraw.Draw(im).text((0, 0), chr(code), font=big, fill=255)
            atlas[code - 32] = np.asarray(im.resize((cw, ch), Image.LANCZOS), dtype=np.float32) / 255.0
        self.atlas = atlas

    def compose(self, chars, fg, bg):
        rows, cols, cw, ch = self.rows, self.cols, self.cw, self.ch
        codes = np.ascontiguousarray(chars.astype("<U1")).view(np.uint32).reshape(rows, cols)
        m = self.atlas[np.clip(codes.astype(np.int32) - 32, 0, 94)]
        fgf = fg[:, :, None, None, :].astype(np.float32)
        bgf = bg[:, :, None, None, :].astype(np.float32)
        out = bgf + (fgf - bgf) * m[..., None]
        return out.transpose(0, 2, 1, 3, 4).reshape(rows * ch, cols * cw, 3)

class PostFX:

    def __init__(self, w, h, bloom=0.55, radius=6, scanlines=True, grain=5.0):
        self.w, self.h = w, h
        self.bloom, self.radius, self.grain = bloom, radius, grain
        y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
        vig = np.clip(1.08 - 0.4 * (x ** 2 + y ** 2), 0.5, 1.0)
        if scanlines:
            vig = vig * np.where(np.arange(h) % 2 == 1, 0.92, 1.0)[:, None]
        self.mask = vig[..., None].astype(np.float32)
        rng = np.random.default_rng(7)
        self.noise = [rng.normal(0, 1, (h // 2, w // 2, 1)).astype(np.float32) for _ in range(6)]
        self.n = 0

    def apply(self, arr, brightness=1.0, split=0):
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        small = img.resize((max(1, self.w // 4), max(1, self.h // 4)), Image.BILINEAR)
        glow = small.filter(ImageFilter.GaussianBlur(self.radius)).resize((self.w, self.h), Image.BILINEAR)
        out = arr + np.asarray(glow, dtype=np.float32) * self.bloom
        if split:
            out[..., 0] = np.roll(out[..., 0], -split, axis=1)
            out[..., 2] = np.roll(out[..., 2], split, axis=1)
        out *= self.mask
        if self.grain:
            self.n = (self.n + 1) % len(self.noise)
            g = np.repeat(np.repeat(self.noise[self.n], 2, 0), 2, 1)[: self.h, : self.w]
            if g.shape[:2] == out.shape[:2]:
                out += g * self.grain
        if brightness != 1.0:
            out *= brightness
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

p = argparse.ArgumentParser()
p.add_argument("image", nargs="?", default="pic.jpg", help="image file (default: pic.jpg next to this script)")
p.add_argument("--cols", type=int, default=90)
p.add_argument("--fps", type=int, default=20)
p.add_argument("--speed", type=float, default=1.6, help="wind speed")
p.add_argument("--amp", type=float, default=4.8, help="sway distance (character cells)")
p.add_argument("--bpm", type=float, default=120, help="song BPM for beat pulse / shake (0 = off)")
p.add_argument("--beat-offset", type=float, default=0.0)
p.add_argument("--pulse", type=float, default=0.8, help="how hard the beat hits the wind")
p.add_argument("--horizon", type=float, default=0.43)
p.add_argument("--ghost-box", type=float, nargs=4, default=[0.40, 0.24, 0.62, 0.60],
               metavar=("X0", "Y0", "X1", "Y1"))
p.add_argument("--ghost-thresh", type=float, default=215)
p.add_argument("--zoom", type=float, default=1.28, help="max zoom toward the figure")
p.add_argument("--pan", type=float, default=0.12, help="vertical pan (0-1)")
p.add_argument("--loop", type=float, default=24.0, help="seconds for one zoom in + out")
p.add_argument("--shake", type=float, default=1.2, help="bass shake (character cells)")
p.add_argument("--birds", type=int, default=0)
p.add_argument("--butterflies", type=int, default=5, help="number of butterflies (0 = off)")
p.add_argument("--clouds", type=float, default=0.0, help="cloud amount (0 = off, ~1.5 = lots)")
p.add_argument("--sky-color", default="205,85,12", help="R,G,B for the sky, or keep")
p.add_argument("--petals", type=int, default=36)
p.add_argument("--ash", type=int, default=24)
p.add_argument("--stars", type=int, default=28)
p.add_argument("--glitch-every", type=float, default=None, help="seconds; 0 = off")
p.add_argument("--no-scanlines", action="store_true")
p.add_argument("--mask", action="store_true", help="save mask.png and exit")
p.add_argument("--terminal", action="store_true", help="draw in the terminal instead of a window")
a = p.parse_args()
if a.glitch_every is None:
    a.glitch_every = (8 * 4 * 60.0 / a.bpm) if a.bpm else 8.0

scene = Scene(a)

if a.mask:
    g = scene.ghost
    ground = np.zeros_like(g)
    ground[int(a.horizon * scene.Hs):, :] = 1
    m = np.stack([g, ground * (1 - g), np.zeros_like(g)], axis=2)
    Image.fromarray((m * 255).astype(np.uint8)).save("mask.png")
    print("saved mask.png  (green = moves, red = frozen figure)")
    sys.exit()

if a.terminal:
    sys.stdout.write("\x1b[2J\x1b[?25l")
    start = time.time()
    try:
        while True:
            t0 = time.time()
            sys.stdout.write("\x1b[H" + ansi(*scene.frame(t0 - start)))
            sys.stdout.flush()
            time.sleep(max(0.0, 1.0 / a.fps - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
    sys.exit()

import tkinter as tk
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass
try:
    from PIL import ImageTk
except ImportError:
    ImageTk = None
bg_hex = "#%02x%02x%02x" % WINDOW_BG
text_hex = "#%02x%02x%02x" % TEXT_COLOR

root = tk.Tk()
root.title("daisy")
root.configure(bg=bg_hex)
rend = Renderer(scene.rows, scene.cols,
                int(root.winfo_screenwidth() * 0.96), int(root.winfo_screenheight() * 0.86))
fx = PostFX(rend.width, rend.height, scanlines=not a.no_scanlines)
a.no_scanlines = True
canvas = tk.Canvas(root, width=rend.width + 48, height=rend.height + 48,
                   bg=bg_hex, bd=0, highlightthickness=0, cursor="none")
canvas.pack(fill="both", expand=True)
picture = canvas.create_image(0, 0, anchor="center")
help_text = canvas.create_text(0, 0, anchor="sw", fill=text_hex, font=("Consolas", 10),
                               text="Space pause  ·  F fullscreen  ·  Esc quit")
fps_text = canvas.create_text(0, 0, anchor="se", fill=text_hex, font=("Consolas", 10))
pause_text = canvas.create_text(0, 0, anchor="center", fill=text_hex,
                                font=("Consolas", 28, "bold"), text="")
clock = 0.0
start = last = active = time.perf_counter()
paused = False
is_full = False
dim = 1.0
fps = 0.0

def place(e=None):
    w, h = canvas.winfo_width(), canvas.winfo_height()
    canvas.coords(picture, w // 2, h // 2)
    canvas.coords(help_text, 14, h - 10)
    canvas.coords(fps_text, w - 14, h - 10)
    canvas.coords(pause_text, w // 2, h // 2)

def wake(e=None):
    global active
    active = time.perf_counter()
    canvas.configure(cursor="")

def full(e=None):
    global is_full
    is_full = not is_full
    root.attributes("-fullscreen", is_full)
    wake()

def pause(e=None):
    global paused
    paused = not paused
    canvas.itemconfigure(pause_text, text="❚❚" if paused else "")
    wake()

def esc(e=None):
    if is_full:
        full()
    else:
        root.destroy()

def show(img):
    if ImageTk:
        photo = ImageTk.PhotoImage(img)
    else:
        photo = tk.PhotoImage(data=b"P6 %d %d 255\n" % img.size + img.tobytes(), format="PPM")
    canvas.itemconfigure(picture, image=photo)
    canvas.image = photo

def loop():
    global clock, last, dim, fps
    now = time.perf_counter()
    dt = now - last
    last = now
    if not paused:
        clock += dt
    fade_in = min(1.0, now - start)
    target = 0.6 if paused else 1.0
    dim += (target - dim) * min(1.0, dt * 6)
    split = 0
    if a.glitch_every:
        phase = clock % a.glitch_every
        if phase < 0.25 or a.glitch_every - phase < 0.05:
            split = 2
    arr = rend.compose(*scene.frame(clock))
    show(fx.apply(arr, brightness=dim * fade_in ** 2, split=split))
    idle = now - active
    alpha = 1.0 if idle < 3 else max(0.0, 1.0 - (idle - 3))
    color = "#%02x%02x%02x" % tuple(int(b + (f - b) * alpha) for f, b in zip(TEXT_COLOR, WINDOW_BG))
    canvas.itemconfigure(help_text, fill=color)
    canvas.itemconfigure(fps_text, fill=color)
    if alpha == 0.0:
        canvas.configure(cursor="none")
    if dt > 0:
        fps += (1.0 / dt - fps) * 0.1
    canvas.itemconfigure(fps_text, text="%4.0f fps" % fps)
    spent = (time.perf_counter() - now) * 1000.0
    root.after(max(1, int(1000.0 / a.fps - spent)), loop)

canvas.bind("<Configure>", place)
root.bind("<Motion>", wake)
root.bind("<Escape>", esc)
root.bind("<space>", pause)
root.bind("<f>", full)
root.bind("<F>", full)
root.bind("<F11>", full)
root.update_idletasks()

place()

loop()
root.mainloop()