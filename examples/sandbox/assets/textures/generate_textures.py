#!/usr/bin/env python3
"""High-craft procedural RGBA PNG texture generator for examples/sandbox/assets/textures/.

Uses ONLY Python 3 standard library (`zlib`, `struct`, `math`, `os`).
Generates crisp 256x256 anti-aliased SDF textures, PBR surface maps, and 2D sprite atlases.
"""

import math
import os
import struct
import zlib

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _clamp_u8(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(v + 0.5)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp01((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def _mix(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _mix_rgb(c1, c2, t: float):
    t = _clamp01(t)
    return (
        c1[0] + (c2[0] - c1[0]) * t,
        c1[1] + (c2[1] - c1[1]) * t,
        c1[2] + (c2[2] - c1[2]) * t,
    )


def _mix_rgba(c1, c2, t: float):
    t = _clamp01(t)
    return (
        _clamp_u8(c1[0] + (c2[0] - c1[0]) * t),
        _clamp_u8(c1[1] + (c2[1] - c1[1]) * t),
        _clamp_u8(c1[2] + (c2[2] - c1[2]) * t),
        _clamp_u8(c1[3] + (c2[3] - c1[3]) * t),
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


def _sd_round_box(px: float, py: float, bx: float, by: float, r: float) -> float:
    qx = abs(px) - bx + r
    qy = abs(py) - by + r
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


def _sd_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    pax, pay = px - ax, py - ay
    bax, bay = bx - ax, by - ay
    h = _clamp01((pax * bax + pay * bay) / max(bax * bax + bay * bay, 1e-9))
    return math.hypot(pax - bax * h, pay - bay * h)


def _sd_hex(px: float, py: float, r: float) -> float:
    kx, ky, kz = -0.866025404, 0.5, 0.577350269
    px, py = abs(px), abs(py)
    dot_k = 2.0 * min(kx * px + ky * py, 0.0)
    px -= dot_k * kx
    py -= dot_k * ky
    px -= max(-kz * r, min(kz * r, px))
    py -= r
    return math.hypot(px, py) * (1.0 if py > 0.0 else -1.0)


def _chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + ctype + data + struct.pack("!I", crc)


def _save_png(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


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
                self.buf[idx + c] = _clamp_u8((src * sa + dst * da * (1.0 - sa)) / out_a)
            self.buf[idx + 3] = _clamp_u8(out_a * 255.0)

    def add_glow_px(self, x: int, y: int, rgb, intensity: float) -> None:
        if intensity <= 0.001 or not (0 <= x < self.w and 0 <= y < self.h):
            return
        idx = (y * self.w + x) * 4
        self.buf[idx] = _clamp_u8(self.buf[idx] + rgb[0] * intensity)
        self.buf[idx + 1] = _clamp_u8(self.buf[idx + 1] + rgb[1] * intensity)
        self.buf[idx + 2] = _clamp_u8(self.buf[idx + 2] + rgb[2] * intensity)
        self.buf[idx + 3] = _clamp_u8(max(self.buf[idx + 3], intensity * 255.0))

    def fill_rect(self, x0: int, y0: int, w: int, h: int, rgba, blend: bool = False) -> None:
        fn = self.blend_px if blend else self.set_px
        for y in range(y0, y0 + h):
            for x in range(x0, x0 + w):
                fn(x, y, rgba)

    def fill_circle(self, cx: float, cy: float, r: float, rgba, blend: bool = True) -> None:
        fn = self.blend_px if blend else self.set_px
        x0 = max(0, int(math.floor(cx - r - 2)))
        x1 = min(self.w - 1, int(math.ceil(cx + r + 2)))
        y0 = max(0, int(math.floor(cy - r - 2)))
        y1 = min(self.h - 1, int(math.ceil(cy + r + 2)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                d = math.hypot(x + 0.5 - cx, y + 0.5 - cy) - r
                if d < 1.0:
                    cov = _smoothstep(1.0, -0.5, d)
                    fn(x, y, (rgba[0], rgba[1], rgba[2], rgba[3] * cov))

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


# ============================================================================
# 1. High-Craft 256x256 Cyber/Arcane PBR Carapaces (Aether, Solar, Void)
# ============================================================================
def _gen_rune_carapace(variant: str) -> bytes:
    sz = 256
    c = Canvas(sz, sz)
    if variant == "aether":
        base_dark = (14.0, 22.0, 38.0)
        base_lit = (34.0, 56.0, 88.0)
        metal_hi = (95.0, 140.0, 185.0)
        glow_main = (45.0, 228.0, 255.0)
        glow_core = (220.0, 252.0, 255.0)
        seed = 71
    elif variant == "solar":
        base_dark = (32.0, 16.0, 12.0)
        base_lit = (78.0, 38.0, 20.0)
        metal_hi = (195.0, 140.0, 68.0)
        glow_main = (255.0, 138.0, 28.0)
        glow_core = (255.0, 242.0, 165.0)
        seed = 109
    else:
        base_dark = (18.0, 12.0, 34.0)
        base_lit = (48.0, 26.0, 78.0)
        metal_hi = (130.0, 92.0, 185.0)
        glow_main = (198.0, 78.0, 255.0)
        glow_core = (120.0, 252.0, 225.0)
        seed = 149

    half = sz * 0.5
    for y in range(sz):
        dy = (y + 0.5 - half) / half
        for x in range(sz):
            dx = (x + 0.5 - half) / half
            # Brushed metallic micro-grain + subtle FBM patina
            grain = _value_noise(x * 0.35, y * 0.06, seed) * 0.14
            patina = _fbm(x / 36.0, y / 36.0, seed + 5, octaves=3)
            r = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)

            # Beveled outer frame & inner recessed tech panel
            d_outer = abs(_sd_round_box(dx, dy, 0.88, 0.88, 0.12))
            d_inner = abs(_sd_round_box(dx, dy, 0.76, 0.76, 0.08))
            panel_bevel = _smoothstep(0.06, 0.0, d_outer) * 0.45

            col = _mix_rgb(base_dark, base_lit, patina * 0.85 + grain)
            col = _mix_rgb(col, metal_hi, panel_bevel * (0.6 - dy * 0.4))

            # Subtle tiled hex micro-grid in background
            hx = abs(((dx * 7.0) % 1.0) - 0.5)
            hy = abs(((dy * 7.0) % 1.0) - 0.5)
            hex_seam = _smoothstep(0.04, 0.0, min(hx, hy)) * 0.18
            col = _mix_rgb(col, (6.0, 8.0, 14.0), hex_seam)

            # Luminous geometric energy rings & filigree
            ring1 = abs(r - 0.58)
            ring2 = abs(r - 0.34)
            if variant == "aether":
                geom = abs(_sd_hex(dx, dy, 0.48))
                spokes = abs(math.sin(ang * 4.0)) * r
            elif variant == "solar":
                geom = abs(abs(dx) + abs(dy) - 0.64)
                spokes = abs(math.sin(ang * 6.0)) * r
            else:
                geom = abs(_sd_hex(dy, dx, 0.50))
                spokes = abs(math.sin(ang * 3.0 + r * 3.5)) * r

            line_d = min(d_inner, ring1, ring2, geom)
            if 0.20 <= r <= 0.68:
                line_d = min(line_d, spokes * 0.65)

            # Soft bloom halo + razor-sharp glowing core
            halo = math.exp(-line_d * 26.0) * 0.72
            core = _smoothstep(0.022, 0.004, line_d)

            # Center reactor jewel + 4 corner nodes
            center_halo = math.exp(-r * 6.5) * 0.95
            center_core = _smoothstep(0.11, 0.04, r)
            node_d = min(
                math.hypot(abs(dx) - 0.64, abs(dy) - 0.64),
                math.hypot(abs(dx) - 0.0, abs(dy) - 0.58),
                math.hypot(abs(dx) - 0.58, abs(dy) - 0.0),
            )
            node_glow = math.exp(-node_d * 22.0) * 0.65 + _smoothstep(0.045, 0.015, node_d)

            tot_glow = _clamp01(halo + center_halo * 0.55 + node_glow * 0.45)
            tot_core = _clamp01(core + center_core + _smoothstep(0.032, 0.01, node_d))

            col = _mix_rgb(col, glow_main, tot_glow)
            col = _mix_rgb(col, glow_core, tot_core * 0.88)
            c.set_px(x, y, (col[0], col[1], col[2], 255))

    return c.encode_png()


# ============================================================================
# 2. High-Craft 256x256 Liquid Chrome & Molten Magma PBR Textures
# ============================================================================
def gen_mrb_chrome() -> bytes:
    sz = 256
    c = Canvas(sz, sz)
    for y in range(sz):
        for x in range(sz):
            nx, ny = x / 48.0, y / 48.0
            w1 = _fbm(nx, ny, seed=11, octaves=4) * 3.4
            w2 = _fbm(nx + w1 * 0.45, ny - w1 * 0.35, seed=23, octaves=3) * 2.2
            band = 0.5 + 0.5 * math.sin((nx * 1.4 + ny * 1.1) * 2.8 + w1 + w2)
            spec = band ** 3.2
            irid = 0.5 + 0.5 * math.sin(w2 * 2.6 + nx * 2.0)
            col = _mix_rgb((18.0, 32.0, 56.0), (118.0, 212.0, 245.0), band)
            col = _mix_rgb(col, (165.0, 128.0, 248.0), irid * 0.25 * (1.0 - spec))
            col = _mix_rgb(col, (246.0, 252.0, 255.0), spec * 0.92)
            c.set_px(x, y, (col[0], col[1], col[2], 255))
    return c.encode_png()


def gen_mrb_magma() -> bytes:
    sz = 256
    c = Canvas(sz, sz)
    for y in range(sz):
        for x in range(sz):
            nx, ny = x / 42.0, y / 42.0
            n1 = _fbm(nx, ny, seed=29, octaves=4)
            n2 = _fbm(nx + n1 * 1.3, ny - n1 * 1.1, seed=47, octaves=3)
            ridge = 1.0 - abs(n1 - 0.5) * 5.2 - abs(n2 - 0.5) * 1.5
            lava = _clamp01(ridge)
            basalt = _mix_rgb((18.0, 16.0, 22.0), (52.0, 42.0, 46.0), n2)
            ember = _mix_rgb((255.0, 48.0, 8.0), (255.0, 198.0, 42.0), lava ** 0.7)
            white_hot = _mix_rgb(ember, (255.0, 252.0, 215.0), _smoothstep(0.65, 0.95, lava))
            col = _mix_rgb(basalt, white_hot, lava ** 0.75)
            c.set_px(x, y, (col[0], col[1], col[2], 255))
    return c.encode_png()


# ============================================================================
# 3. 256x256 (2x2 of 128x128) Sleek Sci-Fi Space Shooter Sprite Atlas
# ============================================================================
def _draw_ast_atlas(alt: bool) -> bytes:
    c = Canvas(256, 256)
    if not alt:
        hull_dark = (18.0, 44.0, 74.0)
        hull_mid = (52.0, 188.0, 245.0)
        hull_hi = (210.0, 248.0, 255.0)
        cockpit = (255.0, 210.0, 90.0)
        flame = (255.0, 145.0, 40.0)
        drone_a = (158.0, 42.0, 108.0)
        drone_b = (255.0, 78.0, 168.0)
        bolt_c = (75.0, 242.0, 255.0)
        shield_c = (58.0, 228.0, 255.0)
    else:
        hull_dark = (74.0, 16.0, 32.0)
        hull_mid = (242.0, 62.0, 96.0)
        hull_hi = (255.0, 222.0, 165.0)
        cockpit = (72.0, 242.0, 255.0)
        flame = (85.0, 232.0, 255.0)
        drone_a = (82.0, 38.0, 138.0)
        drone_b = (205.0, 118.0, 255.0)
        bolt_c = (255.0, 130.0, 55.0)
        shield_c = (255.0, 145.0, 62.0)

    # [0,0] Sleek Vector-Shaded Interceptor Starfighter (128x128)
    for y in range(128):
        ny = (y + 0.5 - 64.0) / 56.0
        for x in range(128):
            nx = (x + 0.5 - 64.0) / 56.0
            ax = abs(nx)
            # Outer swept delta fuselage + wingtips
            in_wing = (ny >= -0.82) and (ny <= 0.62) and (ax <= 0.14 + (ny + 0.82) * 0.56)
            cutout = (ny > 0.36) and (ax > 0.24) and (ny > 0.54 - (ax - 0.24) * 0.45)
            in_hull = in_wing and not cutout
            if in_hull:
                bevel = _clamp01(1.0 - ax * 1.05 - ny * 0.22)
                col = _mix_rgb(hull_dark, hull_mid, bevel)
                # Specular ridge down center spine
                spine = math.exp(-ax * 14.0) * _smoothstep(0.5, -0.7, ny)
                col = _mix_rgb(col, hull_hi, spine * 0.78)
                # Luminous cockpit canopy
                d_canopy = math.hypot(ax / 0.13, (ny + 0.12) / 0.26)
                if d_canopy < 1.0:
                    can_t = _clamp01(1.0 - d_canopy)
                    col = _mix_rgb(hull_dark, cockpit, can_t ** 0.7)
                    col = _mix_rgb(col, (255.0, 255.0, 255.0), _smoothstep(0.6, 0.95, can_t))
                # Glowing wing edge stripe
                wing_edge = abs(ax - (0.12 + (ny + 0.82) * 0.54))
                if wing_edge < 0.045:
                    col = _mix_rgb(col, hull_hi, 0.75)
                c.set_px(x, y, (col[0], col[1], col[2], 255))
            # Twin afterburner plumes
            for ex in (-0.17, 0.17):
                dx_e = (nx - ex) / 0.09
                dy_e = (ny - 0.66) / 0.28
                if ny > 0.46 and dx_e * dx_e + dy_e * dy_e < 1.35:
                    plume = _clamp01(1.0 - math.hypot(dx_e, dy_e)) ** 1.3
                    if plume > 0.02:
                        fc = _mix_rgb(flame, (255.0, 255.0, 235.0), plume ** 1.5)
                        c.blend_px(x, y, (fc[0], fc[1], fc[2], plume * 255.0))

    # [1,0] Armored Neon Hex Drone Enemy (128x128)
    for y in range(128):
        ny = (y + 0.5 - 64.0) / 52.0
        for x in range(128, 256):
            nx = (x - 128 + 0.5 - 64.0) / 52.0
            d_hex = _sd_hex(nx, ny, 0.74)
            r = math.hypot(nx, ny)
            if d_hex < 0.08:
                cov = _smoothstep(0.08, -0.02, d_hex)
                lit = _clamp01(0.65 - nx * 0.35 - ny * 0.45)
                col = _mix_rgb(drone_a, drone_b, lit)
                rim = _smoothstep(0.14, 0.0, abs(d_hex))
                col = _mix_rgb(col, (255.0, 220.0, 245.0), rim * 0.75)
                # Glowing visor core
                core_t = _smoothstep(0.32, 0.08, r)
                col = _mix_rgb(col, (255.0, 245.0, 140.0), core_t)
                c.set_px(x, y, (col[0], col[1], col[2], cov * 255.0))
            elif d_hex < 0.26:
                aura = math.exp(-d_hex * 10.0) * 0.55
                c.blend_px(x, y, (drone_b[0], drone_b[1], drone_b[2], aura * 255.0))

    # [0,1] Glowing Plasma Laser Bolt (128x128)
    for y in range(128, 256):
        ny = (y - 128 + 0.5 - 64.0) / 54.0
        for x in range(128):
            nx = (x + 0.5 - 64.0) / 54.0
            d = _sd_segment(nx, ny, 0.0, -0.58, 0.0, 0.58)
            glow = math.exp(-d * 6.5)
            core = _smoothstep(0.14, 0.02, d)
            if glow > 0.02:
                col = _mix_rgb(bolt_c, (255.0, 255.0, 255.0), core)
                c.set_px(x, y, (col[0], col[1], col[2], _clamp01(glow * 1.15) * 255.0))

    # [1,1] Energy Shield / Explosion Ring (128x128)
    for y in range(128, 256):
        ny = (y - 128 + 0.5 - 64.0) / 54.0
        for x in range(128, 256):
            nx = (x - 128 + 0.5 - 64.0) / 54.0
            r = math.hypot(nx, ny)
            ang = math.atan2(ny, nx)
            ring_d = abs(r - 0.72)
            arc = 0.78 + 0.22 * math.sin(ang * 6.0)
            glow = math.exp(-ring_d * 10.5) * arc
            core = _smoothstep(0.08, 0.015, ring_d) * arc
            if glow > 0.02:
                col = _mix_rgb(shield_c, (255.0, 255.0, 255.0), core * 0.85)
                c.set_px(x, y, (col[0], col[1], col[2], _clamp01(glow * 1.1) * 255.0))

    return c.encode_png()


# ============================================================================
# 4. 256x256 (2x2 of 128x128) Neon Sci-Fi Brick & Orb Atlas
# ============================================================================
def _draw_brick_atlas(palette) -> bytes:
    c = Canvas(256, 256)
    bg, hi, core, accent = palette

    for cell_r in range(2):
        for cell_c in range(2):
            ox, oy = cell_c * 128, cell_r * 128
            for y in range(128):
                ny = (y + 0.5 - 64.0) / 56.0
                for x in range(128):
                    nx = (x + 0.5 - 64.0) / 56.0
                    if cell_r == 1 and cell_c == 1:
                        # [1,1] Glowing Energy Orb
                        r = math.hypot(nx, ny)
                        if r < 0.95:
                            glow = math.exp(-max(r - 0.45, 0.0) * 6.5)
                            sphere_t = _smoothstep(0.65, 0.1, r)
                            col = _mix_rgb(core, (255.0, 255.0, 255.0), sphere_t ** 1.6)
                            spec = _smoothstep(0.24, 0.02, math.hypot(nx + 0.2, ny + 0.2))
                            col = _mix_rgb(col, (255.0, 255.0, 255.0), spec * 0.85)
                            c.set_px(ox + x, oy + y, (col[0], col[1], col[2], glow * 255.0))
                    else:
                        # Rounded beveled neon energy modules
                        by = 0.52 if (cell_r == 0) else 0.34
                        bx = 0.86
                        d = _sd_round_box(nx, ny, bx, by, 0.16)
                        if d < 0.14:
                            inside = _smoothstep(0.03, -0.02, d)
                            rim = math.exp(-abs(d) * 18.0)
                            grad = _clamp01(0.65 - ny * 0.55)
                            col = _mix_rgb(bg, core, grad)
                            if cell_r == 0 and cell_c == 1:
                                # Diagonal energy chevron stripes
                                stripe = 0.5 + 0.5 * math.sin((nx + ny) * 14.0)
                                col = _mix_rgb(col, accent, _smoothstep(0.6, 0.9, stripe) * 0.55)
                            else:
                                center_bar = _smoothstep(0.16, 0.03, abs(ny)) * _smoothstep(0.68, 0.55, abs(nx))
                                col = _mix_rgb(col, accent, center_bar * 0.65)
                            col = _mix_rgb(col, hi, rim * 0.9)
                            alpha = max(inside, rim * 0.72)
                            c.set_px(ox + x, oy + y, (col[0], col[1], col[2], alpha * 255.0))
    return c.encode_png()


# ============================================================================
# 5. Clean Metallic Plating, Hull & Tile Atlases (128x128 / 256x128)
# ============================================================================
def _gen_panel_plate(base, trim, accent, hazard: bool = False) -> bytes:
    sz = 128
    c = Canvas(sz, sz)
    for y in range(sz):
        ny = (y + 0.5 - 64.0) / 64.0
        for x in range(sz):
            nx = (x + 0.5 - 64.0) / 64.0
            grain = _value_noise(x * 0.35, y * 0.08, 17) * 0.12
            d_frame = abs(_sd_round_box(nx, ny, 0.86, 0.86, 0.10))
            col = _mix_rgb(base, trim, grain + _smoothstep(0.06, 0.0, d_frame) * 0.65)
            if hazard and (abs(ny) > 0.74):
                stripe = ((x + y) // 10) % 2
                if stripe == 0:
                    col = accent
            ring = math.exp(-abs(math.hypot(nx, ny) - 0.42) * 24.0)
            core = _smoothstep(0.16, 0.04, math.hypot(nx, ny))
            col = _mix_rgb(col, accent, _clamp01(ring * 0.7 + core * 0.9))
            c.set_px(x, y, (col[0], col[1], col[2], 255))
    return c.encode_png()


def _draw_simple_atlas(w: int, h: int, c1, c2, c3) -> bytes:
    c = Canvas(w, h)
    for y in range(h):
        for x in range(w):
            lx = ((x % 64) - 32.0) / 28.0
            ly = ((y % 64) - 32.0) / 28.0
            d = _sd_round_box(lx, ly, 0.84, 0.84, 0.18)
            if d < 0.08:
                t = _clamp01(0.6 - ly * 0.45)
                col = _mix_rgb(c1, c2, t)
                col = _mix_rgb(col, c3, math.exp(-abs(d) * 14.0) * 0.85)
                c.set_px(x, y, (col[0], col[1], col[2], _smoothstep(0.08, -0.02, d) * 255.0))
    return c.encode_png()


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))

    aether_bytes = _gen_rune_carapace("aether")
    solar_bytes = _gen_rune_carapace("solar")
    void_bytes = _gen_rune_carapace("void")

    outputs = {
        "brk_neon.png": _draw_brick_atlas(((16.0, 32.0, 62.0), (85.0, 238.0, 255.0), (28.0, 128.0, 210.0), (255.0, 72.0, 198.0))),
        "brk_retro.png": _draw_brick_atlas(((88.0, 24.0, 18.0), (255.0, 188.0, 78.0), (218.0, 76.0, 38.0), (255.0, 232.0, 96.0))),
        "brk_gold.png": _draw_brick_atlas(((64.0, 46.0, 14.0), (255.0, 236.0, 128.0), (214.0, 162.0, 42.0), (62.0, 245.0, 168.0))),
        "snk_cyber.png": _draw_simple_atlas(128, 128, (14.0, 48.0, 74.0), (32.0, 192.0, 224.0), (145.0, 250.0, 255.0)),
        "snk_jade.png": _draw_simple_atlas(128, 128, (16.0, 58.0, 34.0), (42.0, 188.0, 108.0), (248.0, 214.0, 88.0)),
        "ast_sheet.png": _draw_ast_atlas(alt=False),
        "ast_sheet_alt.png": _draw_ast_atlas(alt=True),
        "dng_tiles.png": _draw_simple_atlas(256, 128, (32.0, 38.0, 52.0), (76.0, 88.0, 114.0), (72.0, 228.0, 255.0)),
        "dng_tiles_ice.png": _draw_simple_atlas(256, 128, (34.0, 62.0, 96.0), (108.0, 178.0, 226.0), (195.0, 245.0, 255.0)),
        "hop_hull.png": _gen_panel_plate((22.0, 30.0, 48.0), (78.0, 106.0, 148.0), (55.0, 235.0, 255.0), hazard=False),
        "hop_hull_alt.png": _gen_panel_plate((24.0, 22.0, 30.0), (64.0, 58.0, 76.0), (248.0, 196.0, 48.0), hazard=True),
        "twd_metal.png": _gen_panel_plate((38.0, 46.0, 60.0), (112.0, 130.0, 158.0), (65.0, 238.0, 255.0), hazard=False),
        "twd_gold.png": _gen_panel_plate((96.0, 68.0, 18.0), (246.0, 212.0, 102.0), (68.0, 245.0, 168.0), hazard=False),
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
        print(f"wrote {rel_path} ({len(png_bytes):,} bytes)")


if __name__ == "__main__":
    main()
