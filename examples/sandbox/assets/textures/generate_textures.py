#!/usr/bin/env python3
"""Procedural RGBA PNG texture generator for examples/sandbox/assets/textures/.

Uses ONLY Python 3 standard library (`zlib`, `struct`, `math`, `os`).
"""

import math
import os
import struct
import zlib

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _clamp_u8(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(v + 0.5)


def _clamp01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _mix(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _mix_rgba(c1, c2, t: float):
    t = _clamp01(t)
    return (
        _clamp_u8(_mix(c1[0], c2[0], t)),
        _clamp_u8(_mix(c1[1], c2[1], t)),
        _clamp_u8(_mix(c1[2], c2[2], t)),
        _clamp_u8(_mix(c1[3], c2[3], t)),
    )


def _hash2(x: int, y: int, seed: int = 0) -> float:
    n = (x * 374761393 + y * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = n ^ (n >> 16)
    return (n & 0xFFFFFF) / float(0x1000000)


def _value_noise(x: float, y: float, seed: int = 0) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    v00 = _hash2(ix, iy, seed)
    v10 = _hash2(ix + 1, iy, seed)
    v01 = _hash2(ix, iy + 1, seed)
    v11 = _hash2(ix + 1, iy + 1, seed)
    return _mix(_mix(v00, v10, ux), _mix(v01, v11, ux), uy)


def _fbm(x: float, y: float, seed: int = 0, octaves: int = 4) -> float:
    total = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for i in range(octaves):
        total += _value_noise(x * freq, y * freq, seed + i * 31) * amp
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / max(norm, 1e-6)


class Canvas:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.buf = bytearray(width * height * 4)

    def set_px(self, x: int, y: int, rgba) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            idx = (y * self.w + x) * 4
            self.buf[idx] = _clamp_u8(rgba[0])
            self.buf[idx + 1] = _clamp_u8(rgba[1])
            self.buf[idx + 2] = _clamp_u8(rgba[2])
            self.buf[idx + 3] = _clamp_u8(rgba[3])

    def blend_px(self, x: int, y: int, rgba) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            sa = rgba[3] / 255.0
            if sa <= 0.0:
                return
            idx = (y * self.w + x) * 4
            if sa >= 0.999:
                self.buf[idx] = _clamp_u8(rgba[0])
                self.buf[idx + 1] = _clamp_u8(rgba[1])
                self.buf[idx + 2] = _clamp_u8(rgba[2])
                self.buf[idx + 3] = 255
                return
            da = self.buf[idx + 3] / 255.0
            out_a = sa + da * (1.0 - sa)
            if out_a <= 1e-6:
                return
            for c in range(3):
                src = rgba[c]
                dst = self.buf[idx + c]
                out_c = (src * sa + dst * da * (1.0 - sa)) / out_a
                self.buf[idx + c] = _clamp_u8(out_c)
            self.buf[idx + 3] = _clamp_u8(out_a * 255.0)

    def fill_rect(self, x0: int, y0: int, w: int, h: int, rgba, blend: bool = False) -> None:
        fn = self.blend_px if blend else self.set_px
        for y in range(y0, y0 + h):
            for x in range(x0, x0 + w):
                fn(x, y, rgba)

    def stroke_rect(self, x0: int, y0: int, w: int, h: int, t: int, rgba, blend: bool = False) -> None:
        self.fill_rect(x0, y0, w, t, rgba, blend)
        self.fill_rect(x0, y0 + h - t, w, t, rgba, blend)
        self.fill_rect(x0, y0, t, h, rgba, blend)
        self.fill_rect(x0 + w - t, y0, t, h, rgba, blend)

    def fill_circle(self, cx: float, cy: float, r: float, rgba, blend: bool = True) -> None:
        fn = self.blend_px if blend else self.set_px
        x0 = max(0, int(math.floor(cx - r - 1)))
        x1 = min(self.w - 1, int(math.ceil(cx + r + 1)))
        y0 = max(0, int(math.floor(cy - r - 1)))
        y1 = min(self.h - 1, int(math.ceil(cy + r + 1)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                d = math.hypot(x + 0.5 - cx, y + 0.5 - cy)
                if d <= r:
                    fn(x, y, rgba)

    def fill_ellipse(self, cx: float, cy: float, rx: float, ry: float, rgba, blend: bool = True) -> None:
        fn = self.blend_px if blend else self.set_px
        x0 = max(0, int(math.floor(cx - rx - 1)))
        x1 = min(self.w - 1, int(math.ceil(cx + rx + 1)))
        y0 = max(0, int(math.floor(cy - ry - 1)))
        y1 = min(self.h - 1, int(math.ceil(cy + ry + 1)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                nx = (x + 0.5 - cx) / max(rx, 1e-5)
                ny = (y + 0.5 - cy) / max(ry, 1e-5)
                if nx * nx + ny * ny <= 1.0:
                    fn(x, y, rgba)

    def draw_line(self, x0: int, y0: int, x1: int, y1: int, rgba, thickness: int = 1, blend: bool = True) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            t = i / float(steps)
            px = int(round(_mix(x0, x1, t)))
            py = int(round(_mix(y0, y1, t)))
            if thickness <= 1:
                (self.blend_px if blend else self.set_px)(px, py, rgba)
            else:
                self.fill_circle(px + 0.5, py + 0.5, thickness * 0.5, rgba, blend)

    def fill_poly(self, pts, rgba, blend: bool = True) -> None:
        ys = [p[1] for p in pts]
        xs = [p[0] for p in pts]
        y_min = max(0, int(math.floor(min(ys))))
        y_max = min(self.h - 1, int(math.ceil(max(ys))))
        x_min = max(0, int(math.floor(min(xs))))
        x_max = min(self.w - 1, int(math.ceil(max(xs))))
        n = len(pts)
        fn = self.blend_px if blend else self.set_px
        for y in range(y_min, y_max + 1):
            py = y + 0.5
            for x in range(x_min, x_max + 1):
                px = x + 0.5
                inside = False
                j = n - 1
                for i in range(n):
                    xi, yi = pts[i]
                    xj, yj = pts[j]
                    if ((yi > py) != (yj > py)) and (
                        px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-9 else 1e-9) + xi
                    ):
                        inside = not inside
                    j = i
                if inside:
                    fn(x, y, rgba)

    def encode_png(self) -> bytes:
        raw = bytearray()
        stride = self.w * 4
        for y in range(self.h):
            raw.append(0)
            start = y * stride
            raw.extend(self.buf[start : start + stride])
        ihdr = struct.pack("!IIBBBBB", self.w, self.h, 8, 6, 0, 0, 0)
        idat = zlib.compress(bytes(raw), level=6)
        return PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + ctype + data + struct.pack("!I", crc)


def _save_png(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


# ----------------------------------------------------------------------------
# 1-3: Breakout / Brick Atlases (128x128, 2x2 cells of 64x64)
# ----------------------------------------------------------------------------
def _draw_brick_atlas(palette) -> bytes:
    c = Canvas(128, 128)
    bg, hi, sh, core, armor_bg, crack, paddle_c, orb_c, gem = palette

    # [0,0] Neon/Standard Brick
    c.fill_rect(2, 12, 60, 40, bg)
    c.stroke_rect(2, 12, 60, 40, 3, hi)
    c.fill_rect(5, 46, 54, 4, sh)
    c.fill_rect(48, 15, 11, 34, sh)
    c.fill_rect(10, 20, 44, 20, core)
    c.fill_rect(12, 22, 40, 5, hi)
    c.fill_rect(26, 26, 12, 8, gem)

    # [1,0] Cracked Armored Brick
    ox = 64
    c.fill_rect(ox + 2, 12, 60, 40, armor_bg)
    c.stroke_rect(ox + 2, 12, 60, 40, 3, hi)
    c.fill_rect(ox + 5, 45, 54, 5, (20, 22, 32, 255))
    # Rivets
    for rx, ry in [(8, 18), (52, 18), (8, 42), (52, 42)]:
        c.fill_rect(ox + rx, ry, 4, 4, hi)
    # Jagged crack
    c.draw_line(ox + 22, 14, ox + 30, 26, crack, 2)
    c.draw_line(ox + 30, 26, ox + 25, 36, crack, 2)
    c.draw_line(ox + 25, 36, ox + 36, 49, crack, 2)
    c.draw_line(ox + 30, 26, ox + 42, 31, crack, 1)

    # [0,1] Energy Paddle
    oy = 64
    c.fill_rect(4, oy + 20, 56, 24, (20, 24, 38, 255))
    c.fill_rect(2, oy + 22, 8, 20, hi)
    c.fill_rect(54, oy + 22, 8, 20, hi)
    c.fill_rect(10, oy + 22, 44, 20, paddle_c)
    c.fill_rect(12, oy + 24, 40, 5, (240, 252, 255, 255))
    c.fill_rect(16, oy + 31, 32, 5, gem)

    # [1,1] Glowing Orb / Powerup
    cx, cy = 96.0, 96.0
    for y in range(64, 128):
        for x in range(64, 128):
            d = math.hypot(x + 0.5 - cx, y + 0.5 - cy)
            if d <= 26.0:
                t = _clamp01(1.0 - d / 26.0)
                glow = _mix_rgba((orb_c[0], orb_c[1], orb_c[2], 30), (255, 255, 255, 255), t * t)
                if d > 17.0:
                    a = int(220 * _clamp01((26.0 - d) / 9.0) * 0.45)
                    c.set_px(x, y, (orb_c[0], orb_c[1], orb_c[2], a))
                else:
                    col = _mix_rgba(orb_c, (255, 255, 255, 255), _clamp01((17.0 - d) / 14.0) ** 1.4)
                    c.set_px(x, y, (col[0], col[1], col[2], 255))
    c.fill_circle(91.0, 90.0, 4.0, (255, 255, 255, 230))
    return c.encode_png()


def gen_brk_neon() -> bytes:
    return _draw_brick_atlas((
        (16, 42, 74, 255),
        (55, 235, 255, 255),
        (12, 20, 46, 255),
        (24, 115, 195, 255),
        (58, 66, 94, 255),
        (255, 65, 195, 255),
        (35, 200, 255, 255),
        (60, 230, 255, 255),
        (255, 80, 210, 255),
    ))


def gen_brk_retro() -> bytes:
    return _draw_brick_atlas((
        (185, 52, 28, 255),
        (255, 178, 72, 255),
        (96, 22, 16, 255),
        (225, 92, 42, 255),
        (96, 86, 82, 255),
        (255, 230, 90, 255),
        (210, 58, 44, 255),
        (255, 140, 45, 255),
        (255, 230, 90, 255),
    ))


def gen_brk_gold() -> bytes:
    return _draw_brick_atlas((
        (175, 128, 24, 255),
        (255, 232, 118, 255),
        (94, 62, 10, 255),
        (225, 178, 48, 255),
        (42, 46, 52, 255),
        (60, 245, 155, 255),
        (235, 190, 55, 255),
        (48, 238, 150, 255),
        (64, 245, 160, 255),
    ))


# ----------------------------------------------------------------------------
# 4-5: Snake Atlases (128x128, 2x2 cells of 64x64)
# ----------------------------------------------------------------------------
def _draw_snake_atlas(cyber: bool) -> bytes:
    c = Canvas(128, 128)
    if cyber:
        head_dark = (14, 52, 74, 255)
        head_main = (28, 185, 215, 255)
        head_hi = (130, 248, 255, 255)
        eye_c = (255, 235, 80, 255)
        seg_main = (22, 148, 185, 255)
        seg_stripe = (70, 245, 255, 255)
        apple_main = (255, 45, 105, 255)
        apple_hi = (255, 185, 215, 255)
        leaf_c = (70, 255, 165, 255)
        drone_main = (210, 35, 65, 255)
        drone_eye = (255, 225, 85, 255)
    else:
        head_dark = (16, 62, 34, 255)
        head_main = (42, 175, 98, 255)
        head_hi = (248, 212, 88, 255)
        eye_c = (255, 140, 40, 255)
        seg_main = (34, 145, 82, 255)
        seg_stripe = (242, 200, 75, 255)
        apple_main = (255, 192, 42, 255)
        apple_hi = (255, 248, 175, 255)
        leaf_c = (85, 235, 125, 255)
        drone_main = (138, 48, 185, 255)
        drone_eye = (255, 95, 120, 255)

    # [0,0] Snake Head (facing up)
    c.fill_poly([(32, 4), (54, 20), (50, 56), (14, 56), (10, 20)], head_dark)
    c.fill_poly([(32, 8), (50, 22), (46, 52), (18, 52), (14, 22)], head_main)
    c.fill_rect(26, 14, 12, 30, head_hi)
    c.fill_rect(16, 20, 8, 8, eye_c)
    c.fill_rect(40, 20, 8, 8, eye_c)
    c.fill_rect(19, 22, 3, 4, (20, 20, 30, 255))
    c.fill_rect(42, 22, 3, 4, (20, 20, 30, 255))
    # Forked cyber tongue
    c.fill_rect(30, 2, 4, 5, (255, 70, 120, 255))

    # [1,0] Body Segment
    ox = 64
    c.fill_rect(ox + 10, 8, 44, 48, head_dark)
    c.fill_rect(ox + 14, 12, 36, 40, seg_main)
    c.fill_rect(ox + 24, 12, 16, 40, seg_stripe)
    c.fill_rect(ox + 14, 28, 36, 6, head_hi)

    # [0,1] Glowing Energy Apple
    oy = 64
    c.fill_circle(32.0, oy + 35.0, 18.0, (apple_main[0], apple_main[1], apple_main[2], 90))
    c.fill_circle(32.0, oy + 36.0, 14.0, apple_main)
    c.fill_circle(27.0, oy + 31.0, 5.0, apple_hi)
    c.fill_rect(30, oy + 14, 4, 9, (180, 130, 75, 255))
    c.fill_poly([(33, oy + 18), (46, oy + 12), (43, oy + 22)], leaf_c)

    # [1,1] Hunter Drone
    cx, cy = 96, 96
    c.fill_poly([(cx, cy - 24), (cx + 24, cy), (cx, cy + 24), (cx - 24, cy)], (40, 16, 28, 255))
    c.fill_poly([(cx, cy - 18), (cx + 18, cy), (cx, cy + 18), (cx - 18, cy)], drone_main)
    # Corner blades
    for dx, dy in [(-18, -18), (18, -18), (-18, 18), (18, 18)]:
        c.draw_line(cx, cy, cx + dx, cy + dy, head_hi, 2)
    c.fill_circle(float(cx), float(cy), 7.0, (25, 10, 20, 255))
    c.fill_circle(float(cx), float(cy), 4.5, drone_eye)

    return c.encode_png()


# ----------------------------------------------------------------------------
# 6-7: Asteroids Atlases (128x128, 2x2 cells of 64x64)
# ----------------------------------------------------------------------------
def _draw_ast_atlas(alt: bool) -> bytes:
    c = Canvas(128, 128)
    if not alt:
        hull_dark = (22, 65, 96, 255)
        hull_main = (65, 218, 255, 255)
        cockpit = (230, 252, 255, 255)
        flame = (255, 175, 55, 255)
        rock_base = (118, 124, 140, 255)
        rock_hi = (168, 175, 192, 255)
        rock_sh = (62, 66, 82, 255)
        bolt_c = (80, 245, 255, 255)
        shield_c = (65, 232, 255, 255)
    else:
        hull_dark = (88, 18, 30, 255)
        hull_main = (245, 62, 88, 255)
        cockpit = (255, 232, 140, 255)
        flame = (120, 235, 255, 255)
        rock_base = (108, 52, 148, 255)
        rock_hi = (210, 125, 255, 255)
        rock_sh = (54, 24, 82, 255)
        bolt_c = (255, 115, 65, 255)
        shield_c = (255, 130, 65, 255)

    # [0,0] Delta Starfighter (pointing up)
    c.fill_poly([(32, 6), (56, 50), (40, 44), (32, 52), (24, 44), (8, 50)], hull_dark)
    c.fill_poly([(32, 10), (50, 46), (38, 41), (32, 47), (26, 41), (14, 46)], hull_main)
    c.fill_poly([(32, 18), (37, 32), (32, 37), (27, 32)], cockpit)
    c.fill_rect(25, 48, 5, 8, flame)
    c.fill_rect(34, 48, 5, 8, flame)

    # [1,0] Cratered / Crystal Asteroid
    ox = 64
    pts = []
    for i in range(12):
        ang = (i / 12.0) * math.tau
        rad = 22.0 + 4.5 * math.sin(i * 2.7 + (1.2 if alt else 0.0))
        pts.append((ox + 32.0 + math.cos(ang) * rad, 32.0 + math.sin(ang) * rad))
    c.fill_poly(pts, rock_base)
    # 3D shading + craters
    for y in range(6, 58):
        for x in range(ox + 6, ox + 58):
            idx = (y * c.w + x) * 4
            if c.buf[idx + 3] > 0:
                nx = (x - (ox + 32)) / 24.0
                ny = (y - 32) / 24.0
                lit = _clamp01(0.55 - nx * 0.35 - ny * 0.45)
                col = _mix_rgba(rock_sh, rock_hi, lit)
                c.set_px(x, y, col)
    c.fill_circle(ox + 25.0, 24.0, 5.5, rock_sh)
    c.fill_circle(ox + 40.0, 36.0, 4.5, rock_sh)
    c.fill_circle(ox + 27.0, 41.0, 3.0, rock_sh)

    # [0,1] Laser Bolt
    oy = 64
    for y in range(oy + 10, oy + 54):
        for x in range(24, 40):
            dx = abs(x + 0.5 - 32.0) / 8.0
            dy = abs(y + 0.5 - (oy + 32.0)) / 22.0
            d = math.hypot(dx, dy)
            if d < 1.0:
                t = (1.0 - d) ** 1.4
                col = _mix_rgba((bolt_c[0], bolt_c[1], bolt_c[2], 0), (255, 255, 255, 255), t)
                c.set_px(x, y, (col[0], col[1], col[2], _clamp_u8(t * 255.0)))
    c.fill_rect(30, oy + 16, 4, 32, (255, 255, 255, 255))

    # [1,1] Energy Shield Ring
    cx, cy = 96.0, 96.0
    for y in range(64, 128):
        for x in range(64, 128):
            d = math.hypot(x + 0.5 - cx, y + 0.5 - cy)
            ring_d = abs(d - 22.0)
            if ring_d < 5.5:
                t = _clamp01(1.0 - ring_d / 5.5)
                col = _mix_rgba(shield_c, (255, 255, 255, 255), t * 0.7)
                c.set_px(x, y, (col[0], col[1], col[2], _clamp_u8(t * 245.0)))

    return c.encode_png()


# ----------------------------------------------------------------------------
# 8-9: Dungeon Tactics 4x2 Atlas (256x128, 64x64 cells)
# ----------------------------------------------------------------------------
def _draw_dungeon_atlas(ice: bool) -> bytes:
    c = Canvas(256, 128)
    if not ice:
        fl_a = (46, 52, 66, 255)
        fl_b = (36, 40, 52, 255)
        fl_grout = (22, 24, 32, 255)
        wl_base = (78, 84, 102, 255)
        wl_hi = (118, 126, 148, 255)
        wl_sh = (34, 38, 48, 255)
        knight_armor = (195, 208, 224, 255)
        knight_trim = (55, 155, 245, 255)
        goblin_skin = (78, 188, 72, 255)
        sentinel_c = (115, 122, 138, 255)
        sentinel_core = (255, 135, 35, 255)
        pot_c = (235, 42, 68, 255)
        relic_c = (255, 208, 52, 255)
        stair_glow = (55, 235, 210, 255)
    else:
        fl_a = (64, 96, 128, 255)
        fl_b = (48, 76, 106, 255)
        fl_grout = (26, 44, 68, 255)
        wl_base = (108, 162, 210, 255)
        wl_hi = (192, 234, 255, 255)
        wl_sh = (42, 74, 112, 255)
        knight_armor = (210, 236, 255, 255)
        knight_trim = (75, 235, 255, 255)
        goblin_skin = (102, 208, 218, 255)
        sentinel_c = (132, 178, 214, 255)
        sentinel_core = (95, 245, 255, 255)
        pot_c = (52, 142, 255, 255)
        relic_c = (205, 245, 255, 255)
        stair_glow = (145, 245, 255, 255)

    # [0,0] Stone Floor
    c.fill_rect(0, 0, 64, 64, fl_grout)
    for row in range(2):
        for col in range(2):
            fx = col * 32 + 2
            fy = row * 32 + 2
            c.fill_rect(fx, fy, 28, 28, fl_a if (row + col) % 2 == 0 else fl_b)
            c.fill_rect(fx + 2, fy + 2, 24, 3, (fl_a[0] + 12, fl_a[1] + 12, fl_a[2] + 12, 255))

    # [1,0] Brick Wall
    ox = 64
    c.fill_rect(ox, 0, 64, 64, wl_sh)
    for r in range(3):
        y = r * 21 + 2
        offset = 16 if r % 2 == 1 else 0
        for b in range(-1, 3):
            x = ox + b * 32 + offset + 2
            x0 = max(ox + 1, x)
            x1 = min(ox + 63, x + 28)
            if x1 > x0:
                c.fill_rect(x0, y, x1 - x0, 17, wl_base)
                c.fill_rect(x0, y, x1 - x0, 3, wl_hi)

    # [2,0] Knight Hero
    ox = 128
    c.fill_rect(ox + 26, 6, 12, 8, knight_trim)  # plume
    c.fill_rect(ox + 20, 12, 24, 18, knight_armor)  # helm
    c.fill_rect(ox + 24, 18, 16, 4, (24, 30, 42, 255))  # visor
    c.fill_rect(ox + 18, 30, 28, 20, knight_armor)  # torso
    c.fill_rect(ox + 10, 28, 10, 18, knight_trim)  # shield
    c.fill_rect(ox + 48, 16, 4, 28, (235, 242, 255, 255))  # sword blade
    c.fill_rect(ox + 45, 42, 10, 4, (235, 190, 65, 255))  # hilt
    c.fill_rect(ox + 20, 50, 10, 10, (90, 96, 112, 255))  # boots
    c.fill_rect(ox + 34, 50, 10, 10, (90, 96, 112, 255))

    # [3,0] Green Goblin
    ox = 192
    c.fill_poly([(ox + 14, 16), (ox + 22, 20), (ox + 18, 25)], goblin_skin)  # left ear
    c.fill_poly([(ox + 50, 16), (ox + 42, 20), (ox + 46, 25)], goblin_skin)  # right ear
    c.fill_circle(ox + 32.0, 22.0, 11.0, goblin_skin)  # head
    c.fill_rect(ox + 25, 19, 4, 4, (255, 55, 45, 255))  # eyes
    c.fill_rect(ox + 35, 19, 4, 4, (255, 55, 45, 255))
    c.fill_rect(ox + 22, 33, 20, 18, (112, 72, 42, 255))  # tunic
    c.fill_rect(ox + 24, 51, 6, 8, goblin_skin)
    c.fill_rect(ox + 34, 51, 6, 8, goblin_skin)
    c.fill_rect(ox + 44, 30, 4, 16, (205, 212, 224, 255))  # dagger

    # [0,1] Iron Sentinel
    oy = 64
    c.fill_rect(14, oy + 10, 36, 14, sentinel_c)  # shoulders
    c.fill_rect(22, oy + 14, 20, 14, (74, 80, 92, 255))  # head
    c.fill_rect(26, oy + 19, 12, 4, sentinel_core)  # visor eye
    c.fill_rect(16, oy + 24, 32, 24, sentinel_c)  # chest
    c.fill_circle(32.0, oy + 36.0, 6.0, sentinel_core)  # core
    c.fill_rect(18, oy + 48, 11, 12, (62, 68, 80, 255))
    c.fill_rect(35, oy + 48, 11, 12, (62, 68, 80, 255))

    # [1,1] Ruby / Mana Potion
    ox = 64
    c.fill_rect(ox + 27, oy + 10, 10, 6, (175, 130, 82, 255))  # cork
    c.fill_rect(ox + 25, oy + 16, 14, 8, (185, 220, 238, 255))  # neck
    c.fill_circle(ox + 32.0, oy + 39.0, 16.0, (195, 228, 246, 255))  # glass
    c.fill_circle(ox + 32.0, oy + 40.0, 13.0, pot_c)  # liquid
    c.fill_circle(ox + 26.0, oy + 34.0, 3.5, (255, 240, 245, 220))  # glint

    # [2,1] Gold Relic
    ox = 128
    c.fill_poly([(ox + 32, oy + 10), (ox + 48, oy + 26), (ox + 42, oy + 48), (ox + 22, oy + 48), (ox + 16, oy + 26)], relic_c)
    c.fill_rect(ox + 20, oy + 48, 24, 6, (175, 120, 20, 255))
    c.fill_circle(ox + 32.0, oy + 30.0, 6.0, (255, 255, 255, 240))
    c.fill_circle(ox + 32.0, oy + 30.0, 4.0, stair_glow)

    # [3,1] Glowing Exit Stairs
    ox = 192
    c.fill_rect(ox + 4, oy + 4, 56, 56, (18, 22, 32, 255))
    for s in range(5):
        sy = oy + 8 + s * 10
        sx = ox + 8 + s * 3
        sw = 48 - s * 6
        step_col = _mix_rgba(wl_base, stair_glow, s / 4.0)
        c.fill_rect(sx, sy, sw, 8, step_col)
    c.stroke_rect(ox + 4, oy + 4, 56, 56, 3, stair_glow)

    return c.encode_png()


# ----------------------------------------------------------------------------
# 10-13: 64x64 Metallic Panels & Turret Plating
# ----------------------------------------------------------------------------
def gen_hop_hull(alt: bool) -> bytes:
    c = Canvas(64, 64)
    if not alt:
        base = (28, 36, 54, 255)
        seam = (14, 18, 28, 255)
        trim = (55, 232, 255, 255)
        hi = (88, 108, 145, 255)
        c.fill_rect(0, 0, 64, 64, base)
        c.stroke_rect(0, 0, 64, 64, 2, seam)
        c.stroke_rect(4, 4, 56, 56, 2, trim)
        c.fill_rect(6, 30, 52, 4, seam)
        c.fill_rect(30, 6, 4, 52, seam)
        c.fill_rect(12, 12, 16, 12, hi)
        c.fill_rect(36, 12, 16, 12, hi)
        # Thruster vents
        for vy in [40, 46, 52]:
            c.fill_rect(14, vy, 36, 3, trim)
    else:
        base = (24, 22, 30, 255)
        gold = (245, 192, 48, 255)
        hi = (52, 48, 64, 255)
        c.fill_rect(0, 0, 64, 64, base)
        # Hazard stripes along top/bottom edge
        for y in range(64):
            for x in range(64):
                if y < 10 or y >= 54:
                    if ((x + y) // 8) % 2 == 0:
                        c.set_px(x, y, gold)
        c.fill_rect(10, 14, 44, 36, hi)
        c.stroke_rect(10, 14, 44, 36, 2, gold)
        c.fill_rect(26, 22, 12, 20, gold)
    return c.encode_png()


def gen_twd_plating(gold_tier: bool) -> bytes:
    c = Canvas(64, 64)
    if not gold_tier:
        base = (52, 60, 74, 255)
        hi = (108, 124, 146, 255)
        sh = (24, 28, 36, 255)
        led = (55, 232, 255, 255)
    else:
        base = (158, 118, 28, 255)
        hi = (252, 222, 108, 255)
        sh = (72, 48, 12, 255)
        led = (65, 245, 160, 255)
    c.fill_rect(0, 0, 64, 64, base)
    c.stroke_rect(0, 0, 64, 64, 3, sh)
    c.stroke_rect(3, 3, 58, 58, 2, hi)
    # Circular turret ring seam
    for y in range(64):
        for x in range(64):
            d = math.hypot(x + 0.5 - 32.0, y + 0.5 - 32.0)
            if 19.0 <= d <= 22.0:
                c.set_px(x, y, sh)
            elif 17.0 <= d < 19.0:
                c.set_px(x, y, hi)
    c.fill_circle(32.0, 32.0, 9.0, sh)
    c.fill_circle(32.0, 32.0, 5.0, led)
    for bx, by in [(9, 9), (51, 9), (9, 51), (51, 51)]:
        c.fill_rect(bx, by, 4, 4, led)
    return c.encode_png()


# ----------------------------------------------------------------------------
# 14-15: 64x64 Swirled Marbles
# ----------------------------------------------------------------------------
def gen_mrb_chrome() -> bytes:
    c = Canvas(64, 64)
    for y in range(64):
        for x in range(64):
            nx = x / 16.0
            ny = y / 16.0
            warp = _fbm(nx, ny, seed=11, octaves=4) * 3.8
            band = 0.5 + 0.5 * math.sin((nx + ny) * 2.4 + warp)
            streak = band ** 2.2
            col = _mix_rgba((26, 48, 72, 255), (145, 228, 245, 255), band)
            col = _mix_rgba(col, (245, 252, 255, 255), streak * 0.85)
            c.set_px(x, y, col)
    return c.encode_png()


def gen_mrb_magma() -> bytes:
    c = Canvas(64, 64)
    for y in range(64):
        for x in range(64):
            nx = x / 14.0
            ny = y / 14.0
            n1 = _fbm(nx, ny, seed=29, octaves=4)
            n2 = _fbm(nx + 4.3, ny - 2.1, seed=47, octaves=3)
            ridge = 1.0 - abs(n1 - 0.5) * 4.6 - abs(n2 - 0.5) * 1.4
            lava = _clamp01(ridge)
            basalt = _mix_rgba((24, 18, 22, 255), (56, 38, 36, 255), n2)
            glow = _mix_rgba((255, 72, 12, 255), (255, 232, 85, 255), lava)
            col = _mix_rgba(basalt, glow, lava ** 0.75)
            c.set_px(x, y, col)
    return c.encode_png()


# ----------------------------------------------------------------------------
# 16-18: 128x128 Rune Carapaces (Aether, Solar, Void)
# ----------------------------------------------------------------------------
def _gen_rune_carapace(variant: str) -> bytes:
    c = Canvas(128, 128)
    if variant == "aether":
        base_a = (16, 28, 48, 255)
        base_b = (28, 48, 78, 255)
        rune = (65, 238, 255, 255)
        rune_core = (225, 252, 255, 255)
    elif variant == "solar":
        base_a = (42, 20, 14, 255)
        base_b = (84, 42, 18, 255)
        rune = (255, 138, 28, 255)
        rune_core = (255, 240, 145, 255)
    else:  # void
        base_a = (24, 14, 42, 255)
        base_b = (52, 24, 86, 255)
        rune = (205, 85, 255, 255)
        rune_core = (250, 210, 255, 255)

    for y in range(128):
        for x in range(128):
            n = _fbm(x / 20.0, y / 20.0, seed=77, octaves=3)
            c.set_px(x, y, _mix_rgba(base_a, base_b, n))

    c.stroke_rect(4, 4, 120, 120, 3, rune)
    c.stroke_rect(12, 12, 104, 104, 2, (rune[0], rune[1], rune[2], 140))

    cx, cy = 64.0, 64.0
    for y in range(128):
        for x in range(128):
            dx = x + 0.5 - cx
            dy = y + 0.5 - cy
            d = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)
            # Outer arcane circle + inner rune ring
            ring1 = abs(d - 42.0) < 2.2
            ring2 = abs(d - 24.0) < 2.0
            diamond = abs(abs(dx) + abs(dy) - 46.0) < 2.2
            spoke = (16.0 <= d <= 44.0) and (abs(math.sin(ang * 4.0)) < 0.08)
            if variant == "solar":
                spoke = (14.0 <= d <= 48.0) and (abs(math.sin(ang * 6.0)) < 0.12)
            elif variant == "void":
                diamond = abs(max(abs(dx) * 0.866 + abs(dy) * 0.5, abs(dy)) - 38.0) < 2.2
            if ring1 or ring2 or diamond or spoke:
                c.set_px(x, y, rune)

    # Central sigil core
    c.fill_circle(cx, cy, 10.0, rune)
    c.fill_circle(cx, cy, 5.0, rune_core)
    # Corner rune glyphs
    for gx, gy in [(22, 22), (106, 22), (22, 106), (106, 106)]:
        c.fill_circle(float(gx), float(gy), 4.5, rune)
        c.fill_circle(float(gx), float(gy), 2.0, rune_core)
    return c.encode_png()


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))

    aether_bytes = _gen_rune_carapace("aether")
    solar_bytes = _gen_rune_carapace("solar")
    void_bytes = _gen_rune_carapace("void")

    outputs = {
        "brk_neon.png": gen_brk_neon(),
        "brk_retro.png": gen_brk_retro(),
        "brk_gold.png": gen_brk_gold(),
        "snk_cyber.png": _draw_snake_atlas(cyber=True),
        "snk_jade.png": _draw_snake_atlas(cyber=False),
        "ast_sheet.png": _draw_ast_atlas(alt=False),
        "ast_sheet_alt.png": _draw_ast_atlas(alt=True),
        "dng_tiles.png": _draw_dungeon_atlas(ice=False),
        "dng_tiles_ice.png": _draw_dungeon_atlas(ice=True),
        "hop_hull.png": gen_hop_hull(alt=False),
        "hop_hull_alt.png": gen_hop_hull(alt=True),
        "twd_metal.png": gen_twd_plating(gold_tier=False),
        "twd_gold.png": gen_twd_plating(gold_tier=True),
        "mrb_chrome.png": gen_mrb_chrome(),
        "mrb_magma.png": gen_mrb_magma(),
        "clm_aether.png": aether_bytes,
        "clm_solar.png": solar_bytes,
        "clm_void.png": void_bytes,
        "skins/clm_aether_orig.png": aether_bytes,
        "skins/clm_solar_skin.png": solar_bytes,
        "skins/clm_void_skin.png": void_bytes,
    }

    for rel_path, png_bytes in outputs.items():
        full_path = os.path.join(out_dir, rel_path)
        _save_png(full_path, png_bytes)
        print(f"wrote {rel_path} ({len(png_bytes)} bytes)")


if __name__ == "__main__":
    main()
