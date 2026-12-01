#!/usr/bin/env python3
"""Procedural glTF 2.0 (.glb) 3D model generator for examples/sandbox/assets/models/.

Uses ONLY Python 3 standard library (`json`, `math`, `os`, `struct`).
Produces meter-scale, multi-material PBR + emissive stylized 3D models suitable for
Bevy 0.20.1 (`SceneSource` and `MeshSource` asset loading).
"""

import json
import math
import os
import struct
from typing import List, Tuple

Vec3 = Tuple[float, float, float]
Vec2 = Tuple[float, float]


def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_norm(a: Vec3) -> Vec3:
    l = v_len(a)
    if l < 1e-8:
        return (0.0, 1.0, 0.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def rot_x(p: Vec3, a: float) -> Vec3:
    c, s = math.cos(a), math.sin(a)
    return (p[0], p[1] * c - p[2] * s, p[1] * s + p[2] * c)


def rot_y(p: Vec3, a: float) -> Vec3:
    c, s = math.cos(a), math.sin(a)
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)


def rot_z(p: Vec3, a: float) -> Vec3:
    c, s = math.cos(a), math.sin(a)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c, p[2])


def xform_pt(p: Vec3, pos: Vec3 = (0, 0, 0), rot: Vec3 = (0, 0, 0), scl: Vec3 = (1, 1, 1)) -> Vec3:
    q = (p[0] * scl[0], p[1] * scl[1], p[2] * scl[2])
    if rot[0]:
        q = rot_x(q, rot[0])
    if rot[1]:
        q = rot_y(q, rot[1])
    if rot[2]:
        q = rot_z(q, rot[2])
    return v_add(q, pos)


def xform_nrm(n: Vec3, rot: Vec3 = (0, 0, 0), scl: Vec3 = (1, 1, 1)) -> Vec3:
    q = (
        n[0] / (scl[0] if abs(scl[0]) > 1e-6 else 1.0),
        n[1] / (scl[1] if abs(scl[1]) > 1e-6 else 1.0),
        n[2] / (scl[2] if abs(scl[2]) > 1e-6 else 1.0),
    )
    if rot[0]:
        q = rot_x(q, rot[0])
    if rot[1]:
        q = rot_y(q, rot[1])
    if rot[2]:
        q = rot_z(q, rot[2])
    return v_norm(q)


class PrimitiveBuilder:
    """Accumulates triangles for a single PBR material."""

    def __init__(self, material_idx: int):
        self.material_idx = material_idx
        self.positions: List[Vec3] = []
        self.normals: List[Vec3] = []
        self.uvs: List[Vec2] = []
        self.indices: List[int] = []

    def add_vertex(self, p: Vec3, n: Vec3, uv: Vec2) -> int:
        idx = len(self.positions)
        self.positions.append(p)
        self.normals.append(v_norm(n))
        self.uvs.append(uv)
        return idx

    def add_tri(self, p0: Vec3, p1: Vec3, p2: Vec3, n0: Vec3 = None, n1: Vec3 = None, n2: Vec3 = None,
                uv0: Vec2 = (0, 0), uv1: Vec2 = (1, 0), uv2: Vec2 = (0.5, 1)) -> None:
        if n0 is None or n1 is None or n2 is None:
            fn = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)))
            n0 = n1 = n2 = fn
        i0 = self.add_vertex(p0, n0, uv0)
        i1 = self.add_vertex(p1, n1, uv1)
        i2 = self.add_vertex(p2, n2, uv2)
        self.indices.extend((i0, i1, i2))

    def add_quad(self, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, n: Vec3 = None,
                 uv_scale: Vec2 = (1.0, 1.0)) -> None:
        if n is None:
            n = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)))
        u, v = uv_scale
        i0 = self.add_vertex(p0, n, (0.0, 0.0))
        i1 = self.add_vertex(p1, n, (u, 0.0))
        i2 = self.add_vertex(p2, n, (u, v))
        i3 = self.add_vertex(p3, n, (0.0, v))
        self.indices.extend((i0, i1, i2, i0, i2, i3))

    def add_box(self, size: Vec3, pos: Vec3 = (0, 0, 0), rot: Vec3 = (0, 0, 0)) -> None:
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        faces = [
            # +Z front
            ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (0, 0, 1)),
            # -Z back
            ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (0, 0, -1)),
            # +X right
            ((hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (1, 0, 0)),
            # -X left
            ((-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-1, 0, 0)),
            # +Y top
            ((-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz), (0, 1, 0)),
            # -Y bottom
            ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), (0, -1, 0)),
        ]
        for a, b, c, d, n in faces:
            self.add_quad(
                xform_pt(a, pos, rot),
                xform_pt(b, pos, rot),
                xform_pt(c, pos, rot),
                xform_pt(d, pos, rot),
                xform_nrm(n, rot),
            )

    def add_frustum(self, r_bot: float, r_top: float, height: float, sides: int = 8,
                    pos: Vec3 = (0, 0, 0), rot: Vec3 = (0, 0, 0),
                    smooth: bool = False, cap_top: bool = True, cap_bot: bool = True,
                    angle_offset: float = 0.0) -> None:
        hy = height * 0.5
        slope_y = (r_bot - r_top) / max(height, 1e-5)
        for i in range(sides):
            a0 = angle_offset + (i / sides) * math.tau
            a1 = angle_offset + ((i + 1) / sides) * math.tau
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            b0 = xform_pt((c0 * r_bot, -hy, s0 * r_bot), pos, rot)
            b1 = xform_pt((c1 * r_bot, -hy, s1 * r_bot), pos, rot)
            t1 = xform_pt((c1 * r_top, hy, s1 * r_top), pos, rot)
            t0 = xform_pt((c0 * r_top, hy, s0 * r_top), pos, rot)
            u0, u1 = i / sides, (i + 1) / sides
            if smooth:
                n0 = xform_nrm(v_norm((c0, slope_y, s0)), rot)
                n1 = xform_nrm(v_norm((c1, slope_y, s1)), rot)
                i0 = self.add_vertex(b0, n0, (u0, 0.0))
                i1 = self.add_vertex(b1, n1, (u1, 0.0))
                i2 = self.add_vertex(t1, n1, (u1, 1.0))
                i3 = self.add_vertex(t0, n0, (u0, 1.0))
                self.indices.extend((i0, i2, i1, i0, i3, i2))
            else:
                fn = v_norm(v_cross(v_sub(t0, b0), v_sub(b1, b0)))
                i0 = self.add_vertex(b0, fn, (u0, 0.0))
                i1 = self.add_vertex(b1, fn, (u1, 0.0))
                i2 = self.add_vertex(t1, fn, (u1, 1.0))
                i3 = self.add_vertex(t0, fn, (u0, 1.0))
                self.indices.extend((i0, i2, i1, i0, i3, i2))
            if cap_top and r_top > 1e-5:
                ct = xform_pt((0.0, hy, 0.0), pos, rot)
                nt = xform_nrm((0.0, 1.0, 0.0), rot)
                self.add_tri(ct, t1, t0, nt, nt, nt, (0.5, 0.5), (0.5 + c1 * 0.5, 0.5 + s1 * 0.5), (0.5 + c0 * 0.5, 0.5 + s0 * 0.5))
            if cap_bot and r_bot > 1e-5:
                cb = xform_pt((0.0, -hy, 0.0), pos, rot)
                nb = xform_nrm((0.0, -1.0, 0.0), rot)
                self.add_tri(cb, b0, b1, nb, nb, nb, (0.5, 0.5), (0.5 + c0 * 0.5, 0.5 + s0 * 0.5), (0.5 + c1 * 0.5, 0.5 + s1 * 0.5))

    def add_sphere(self, radius: float, segs: int = 24, rings: int = 16,
                   pos: Vec3 = (0, 0, 0), rot: Vec3 = (0, 0, 0), scl: Vec3 = (1, 1, 1),
                   smooth: bool = True) -> None:
        base = len(self.positions)
        if smooth:
            for r in range(rings + 1):
                v = r / rings
                phi = v * math.pi
                sp, cp = math.sin(phi), math.cos(phi)
                for s in range(segs + 1):
                    u = s / segs
                    theta = u * math.tau
                    ct, st = math.cos(theta), math.sin(theta)
                    nx, ny, nz = sp * ct, cp, sp * st
                    p = xform_pt((nx * radius, ny * radius, nz * radius), pos, rot, scl)
                    n = xform_nrm((nx, ny, nz), rot, scl)
                    self.add_vertex(p, n, (u, v))
            stride = segs + 1
            for r in range(rings):
                for s in range(segs):
                    i0 = base + r * stride + s
                    i1 = i0 + 1
                    i2 = i0 + stride
                    i3 = i2 + 1
                    self.indices.extend((i0, i1, i2, i1, i3, i2))
        else:
            for r in range(rings):
                phi0 = (r / rings) * math.pi
                phi1 = ((r + 1) / rings) * math.pi
                for s in range(segs):
                    t0 = (s / segs) * math.tau
                    t1 = ((s + 1) / segs) * math.tau
                    pts = []
                    for phi, th in [(phi0, t0), (phi0, t1), (phi1, t1), (phi1, t0)]:
                        pts.append(xform_pt((
                            math.sin(phi) * math.cos(th) * radius,
                            math.cos(phi) * radius,
                            math.sin(phi) * math.sin(th) * radius,
                        ), pos, rot, scl))
                    if r > 0:
                        self.add_tri(pts[0], pts[1], pts[3])
                    if r < rings - 1:
                        self.add_tri(pts[1], pts[2], pts[3])

    def add_torus(self, major_r: float, minor_r: float, major_segs: int = 40, minor_segs: int = 12,
                  pos: Vec3 = (0, 0, 0), rot: Vec3 = (0, 0, 0), smooth: bool = True) -> None:
        base = len(self.positions)
        for i in range(major_segs + 1):
            u = i / major_segs
            theta = u * math.tau
            ct, st = math.cos(theta), math.sin(theta)
            for j in range(minor_segs + 1):
                v = j / minor_segs
                phi = v * math.tau
                cp, sp = math.cos(phi), math.sin(phi)
                rr = major_r + minor_r * cp
                p_loc = (rr * ct, minor_r * sp, rr * st)
                n_loc = (cp * ct, sp, cp * st)
                self.add_vertex(xform_pt(p_loc, pos, rot), xform_nrm(n_loc, rot), (u * 4.0, v))
        stride = minor_segs + 1
        for i in range(major_segs):
            for j in range(minor_segs):
                i0 = base + i * stride + j
                i1 = i0 + stride
                i2 = i1 + 1
                i3 = i0 + 1
                self.indices.extend((i0, i2, i1, i0, i3, i2))

    def add_bipyramid(self, radius: float, top_h: float, bot_h: float, sides: int = 6,
                      pos: Vec3 = (0, 0, 0), rot: Vec3 = (0, 0, 0)) -> None:
        apex_t = xform_pt((0.0, top_h, 0.0), pos, rot)
        apex_b = xform_pt((0.0, -bot_h, 0.0), pos, rot)
        ring = []
        for i in range(sides):
            a = (i / sides) * math.tau
            ring.append(xform_pt((math.cos(a) * radius, 0.0, math.sin(a) * radius), pos, rot))
        for i in range(sides):
            p0 = ring[i]
            p1 = ring[(i + 1) % sides]
            self.add_tri(apex_t, p1, p0)
            self.add_tri(apex_b, p0, p1)

    def add_trefoil_knot(self, scale: float = 0.28, tube_r: float = 0.17,
                         u_segs: int = 160, v_segs: int = 24) -> None:
        """High-resolution smooth mathematical trefoil torus knot manifold."""
        def knot_pt(t: float) -> Vec3:
            x = (math.sin(t) + 2.0 * math.sin(2.0 * t)) * scale
            y = (math.cos(t) - 2.0 * math.cos(2.0 * t)) * scale
            z = (-math.sin(3.0 * t)) * scale * 1.15
            return (x, y, z)

        base = len(self.positions)
        eps = 1e-4
        for i in range(u_segs + 1):
            u = i / u_segs
            t = u * math.tau
            c = knot_pt(t)
            t_vec = v_norm(v_sub(knot_pt(t + eps), knot_pt(t - eps)))
            up_ref = (0.0, 0.0, 1.0) if abs(t_vec[2]) < 0.9 else (0.0, 1.0, 0.0)
            b_vec = v_norm(v_cross(t_vec, up_ref))
            n_vec = v_norm(v_cross(b_vec, t_vec))
            # Subtle fluted radius modulation for sculptural specular ribs
            for j in range(v_segs + 1):
                v = j / v_segs
                phi = v * math.tau
                flute = 1.0 + 0.08 * math.cos(phi * 6.0 + t * 3.0)
                r_eff = tube_r * flute
                cp, sp = math.cos(phi), math.sin(phi)
                radial = v_add(v_scale(n_vec, cp), v_scale(b_vec, sp))
                p = v_add(c, v_scale(radial, r_eff))
                self.add_vertex(p, radial, (u * 6.0, v * 2.0))

        stride = v_segs + 1
        for i in range(u_segs):
            for j in range(v_segs):
                i0 = base + i * stride + j
                i1 = i0 + stride
                i2 = i1 + 1
                i3 = i0 + 1
                self.indices.extend((i0, i1, i2, i0, i2, i3))


class GlbModel:
    """Minimal zero-dependency glTF 2.0 binary (.glb) packager."""

    def __init__(self, name: str):
        self.name = name
        self.materials: List[dict] = []
        self.builders: List[PrimitiveBuilder] = []

    def add_material(self, name: str, base_color: Tuple[float, float, float, float],
                     metallic: float = 0.0, roughness: float = 0.5,
                     emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                     alpha_mode: str = "OPAQUE", double_sided: bool = False) -> PrimitiveBuilder:
        idx = len(self.materials)
        mat = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": list(base_color),
                "metallicFactor": metallic,
                "roughnessFactor": roughness,
            },
            "doubleSided": double_sided,
        }
        if emissive != (0.0, 0.0, 0.0):
            # Support HDR emissive via KHR_materials_emissive_strength when > 1.0
            peak = max(emissive)
            if peak > 1.0:
                mat["emissiveFactor"] = [emissive[0] / peak, emissive[1] / peak, emissive[2] / peak]
                mat["extensions"] = {
                    "KHR_materials_emissive_strength": {"emissiveStrength": peak}
                }
            else:
                mat["emissiveFactor"] = list(emissive)
        if alpha_mode != "OPAQUE":
            mat["alphaMode"] = alpha_mode
        self.materials.append(mat)
        pb = PrimitiveBuilder(idx)
        self.builders.append(pb)
        return pb

    def encode_glb(self) -> bytes:
        bin_buf = bytearray()
        buffer_views = []
        accessors = []
        primitives = []
        uses_emissive_ext = any(
            "extensions" in m and "KHR_materials_emissive_strength" in m["extensions"]
            for m in self.materials
        )

        def append_view(data: bytes, target: int) -> int:
            while len(bin_buf) % 4 != 0:
                bin_buf.append(0)
            offset = len(bin_buf)
            bin_buf.extend(data)
            bv_idx = len(buffer_views)
            buffer_views.append({
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(data),
                "target": target,
            })
            return bv_idx

        for pb in self.builders:
            if not pb.indices:
                continue
            pos_bytes = bytearray()
            nrm_bytes = bytearray()
            uv_bytes = bytearray()
            min_p = [1e9, 1e9, 1e9]
            max_p = [-1e9, -1e9, -1e9]
            for p, n, uv in zip(pb.positions, pb.normals, pb.uvs):
                pos_bytes.extend(struct.pack("<3f", p[0], p[1], p[2]))
                nrm_bytes.extend(struct.pack("<3f", n[0], n[1], n[2]))
                uv_bytes.extend(struct.pack("<2f", uv[0], uv[1]))
                for k in range(3):
                    if p[k] < min_p[k]:
                        min_p[k] = p[k]
                    if p[k] > max_p[k]:
                        max_p[k] = p[k]

            idx_bytes = bytearray()
            use_u32 = len(pb.positions) > 65535
            for idx in pb.indices:
                idx_bytes.extend(struct.pack("<I" if use_u32 else "<H", idx))

            pos_bv = append_view(bytes(pos_bytes), 34962)
            nrm_bv = append_view(bytes(nrm_bytes), 34962)
            uv_bv = append_view(bytes(uv_bytes), 34962)
            idx_bv = append_view(bytes(idx_bytes), 34963)

            pos_acc = len(accessors)
            accessors.append({
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": len(pb.positions),
                "type": "VEC3",
                "min": min_p,
                "max": max_p,
            })
            nrm_acc = len(accessors)
            accessors.append({
                "bufferView": nrm_bv,
                "componentType": 5126,
                "count": len(pb.normals),
                "type": "VEC3",
            })
            uv_acc = len(accessors)
            accessors.append({
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": len(pb.uvs),
                "type": "VEC2",
            })
            idx_acc = len(accessors)
            accessors.append({
                "bufferView": idx_bv,
                "componentType": 5125 if use_u32 else 5123,
                "count": len(pb.indices),
                "type": "SCALAR",
            })

            primitives.append({
                "attributes": {
                    "POSITION": pos_acc,
                    "NORMAL": nrm_acc,
                    "TEXCOORD_0": uv_acc,
                },
                "indices": idx_acc,
                "material": pb.material_idx,
            })

        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)

        gltf = {
            "asset": {"version": "2.0", "generator": "Kalpa Procedural 3D Asset Studio"},
            "scene": 0,
            "scenes": [{"name": self.name, "nodes": [0]}],
            "nodes": [{"name": self.name, "mesh": 0}],
            "meshes": [{"name": f"{self.name}_mesh", "primitives": primitives}],
            "materials": self.materials,
            "buffers": [{"byteLength": len(bin_buf)}],
            "bufferViews": buffer_views,
            "accessors": accessors,
        }
        if uses_emissive_ext:
            gltf["extensionsUsed"] = ["KHR_materials_emissive_strength"]

        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(json_bytes) % 4 != 0:
            json_bytes += b" "

        total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
        header = struct.pack("<4sII", b"glTF", 2, total_len)
        json_chunk = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
        bin_chunk = struct.pack("<I4s", len(bin_buf), b"BIN\x00") + bytes(bin_buf)
        return header + json_chunk + bin_chunk


# ============================================================================
# 1. cyber_crate.glb — Beveled Sci-Fi Reinforced Cargo Pod (0.9m cube bounds)
# ============================================================================
def build_cyber_crate() -> bytes:
    m = GlbModel("cyber_crate")
    hull = m.add_material("obsidian_hull", (0.11, 0.14, 0.20, 1.0), metallic=0.72, roughness=0.34)
    armor = m.add_material("titanium_frame", (0.38, 0.44, 0.54, 1.0), metallic=0.88, roughness=0.24)
    gold = m.add_material("anodized_gold", (0.85, 0.64, 0.24, 1.0), metallic=0.92, roughness=0.22)
    glow = m.add_material("cyan_conduit", (0.15, 0.88, 1.0, 1.0), metallic=0.1, roughness=0.2,
                          emissive=(0.45, 2.4, 3.2))

    # Recessed inner core block
    hull.add_box((0.76, 0.76, 0.76))

    # 8 corner armored bumpers
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                armor.add_box((0.24, 0.24, 0.24), (sx * 0.34, sy * 0.34, sz * 0.34))

    # 12 edge frame struts
    for sy in (-1, 1):
        for sz in (-1, 1):
            armor.add_box((0.52, 0.10, 0.10), (0.0, sy * 0.39, sz * 0.39))
    for sx in (-1, 1):
        for sz in (-1, 1):
            armor.add_box((0.10, 0.52, 0.10), (sx * 0.39, 0.0, sz * 0.39))
    for sx in (-1, 1):
        for sy in (-1, 1):
            armor.add_box((0.10, 0.10, 0.52), (sx * 0.39, sy * 0.39, 0.0))

    # Side tech plates + glowing energy ribs on all 6 faces
    for axis in range(3):
        for sign in (-1, 1):
            if axis == 0:
                pos = (sign * 0.40, 0.0, 0.0)
                rot = (0.0, 0.0, math.pi * 0.5)
            elif axis == 1:
                pos = (0.0, sign * 0.40, 0.0)
                rot = (0.0, 0.0, 0.0)
            else:
                pos = (0.0, 0.0, sign * 0.40)
                rot = (math.pi * 0.5, 0.0, 0.0)
            gold.add_frustum(0.18, 0.15, 0.06, sides=8, pos=pos, rot=rot)
            glow.add_frustum(0.11, 0.11, 0.07, sides=8, pos=pos, rot=rot)
            glow.add_box((0.46, 0.04, 0.04), pos, rot)
            glow.add_box((0.04, 0.04, 0.46), pos, rot)

    return m.encode_glb()


# ============================================================================
# 2. sentinel_drone.glb — Hovering Sci-Fi Recon Sentinel & Halo
# ============================================================================
def build_sentinel_drone() -> bytes:
    m = GlbModel("sentinel_drone")
    hull = m.add_material("ceramic_white", (0.78, 0.83, 0.90, 1.0), metallic=0.35, roughness=0.22)
    dark = m.add_material("carbon_chassis", (0.08, 0.10, 0.14, 1.0), metallic=0.80, roughness=0.32)
    gold = m.add_material("champagne_trim", (0.90, 0.68, 0.28, 1.0), metallic=0.92, roughness=0.20)
    cyan = m.add_material("optic_cyan", (0.15, 0.92, 1.0, 1.0), metallic=0.1, roughness=0.12,
                          emissive=(0.45, 2.8, 3.6))
    amber = m.add_material("thruster_amber", (1.0, 0.45, 0.12, 1.0), metallic=0.1, roughness=0.15,
                           emissive=(3.2, 1.2, 0.25))

    # Central armored core sphere + beveled collar
    dark.add_sphere(0.42, segs=24, rings=16)
    hull.add_frustum(0.48, 0.34, 0.24, sides=8, pos=(0.0, 0.18, 0.0), angle_offset=math.pi / 8)
    hull.add_frustum(0.32, 0.46, 0.20, sides=8, pos=(0.0, -0.18, 0.0), angle_offset=math.pi / 8)
    gold.add_torus(0.46, 0.035, 36, 10, pos=(0.0, 0.0, 0.0))

    # Front optical visor dome & armored brow
    dark.add_frustum(0.24, 0.21, 0.16, sides=16, pos=(0.0, 0.02, 0.36), rot=(math.pi * 0.5, 0, 0), smooth=True)
    cyan.add_sphere(0.16, segs=20, rings=12, pos=(0.0, 0.02, 0.41), scl=(1.0, 1.0, 0.65))
    hull.add_box((0.46, 0.08, 0.24), pos=(0.0, 0.22, 0.30), rot=(0.22, 0, 0))

    # Swept twin wing pods with gold ribs and glowing cyan wingtip fins
    for sx in (-1, 1):
        dark.add_box((0.42, 0.10, 0.22), pos=(sx * 0.56, 0.04, -0.05), rot=(0.0, -sx * 0.22, -sx * 0.18))
        hull.add_box((0.56, 0.08, 0.36), pos=(sx * 0.88, -0.04, -0.14), rot=(0.08, -sx * 0.32, -sx * 0.28))
        gold.add_box((0.50, 0.04, 0.07), pos=(sx * 0.86, 0.02, -0.06), rot=(0.08, -sx * 0.32, -sx * 0.28))
        cyan.add_box((0.05, 0.26, 0.42), pos=(sx * 1.15, -0.10, -0.18), rot=(0.0, 0.0, -sx * 0.20))
        # Twin rear thruster cones
        dark.add_frustum(0.11, 0.08, 0.22, sides=12, pos=(sx * 0.30, -0.08, -0.44), rot=(math.pi * 0.5, 0, 0), smooth=True)
        amber.add_sphere(0.085, segs=14, rings=10, pos=(sx * 0.30, -0.08, -0.54))

    # Outer stabilizer gimbal halo behind the chassis
    dark.add_torus(0.76, 0.032, 48, 10, pos=(0.0, 0.04, -0.22), rot=(math.pi * 0.5, 0.0, 0.0))
    cyan.add_torus(0.70, 0.016, 48, 8, pos=(0.0, 0.04, -0.22), rot=(math.pi * 0.5, 0.0, 0.0))

    return m.encode_glb()


# ============================================================================
# 3. tactical_mech.glb — Stylized Angular Recon Mech (feet at y = 0.0)
# ============================================================================
def build_tactical_mech() -> bytes:
    m = GlbModel("tactical_mech")
    armor = m.add_material("tactical_steel", (0.24, 0.32, 0.44, 1.0), metallic=0.76, roughness=0.28)
    frame = m.add_material("gunmetal_joint", (0.10, 0.12, 0.16, 1.0), metallic=0.85, roughness=0.38)
    accent = m.add_material("cobalt_plate", (0.16, 0.58, 0.88, 1.0), metallic=0.55, roughness=0.24)
    visor = m.add_material("visor_glow", (0.20, 0.94, 1.0, 1.0), metallic=0.1, roughness=0.15,
                           emissive=(0.45, 2.8, 3.6))

    # Feet & articulated legs (resting on y = 0)
    for sx in (-1, 1):
        frame.add_box((0.24, 0.09, 0.40), (sx * 0.28, 0.045, 0.04))
        armor.add_box((0.18, 0.42, 0.20), (sx * 0.28, 0.28, -0.02), rot=(0.14, 0, 0))
        frame.add_frustum(0.11, 0.11, 0.18, sides=10, pos=(sx * 0.28, 0.48, 0.04), rot=(0, 0, math.pi * 0.5))
        armor.add_box((0.20, 0.36, 0.22), (sx * 0.26, 0.66, -0.02), rot=(-0.18, 0, 0))

    # Pelvis & waist actuator
    frame.add_box((0.54, 0.18, 0.34), (0.0, 0.82, 0.0))
    frame.add_frustum(0.18, 0.22, 0.20, sides=8, pos=(0.0, 0.96, 0.0))

    # Broad angled torso chassis
    armor.add_box((0.72, 0.44, 0.52), (0.0, 1.22, 0.02))
    accent.add_box((0.58, 0.28, 0.12), (0.0, 1.24, 0.28), rot=(-0.16, 0, 0))
    visor.add_box((0.36, 0.07, 0.06), (0.0, 1.29, 0.34))

    # Head sensor pod
    armor.add_frustum(0.20, 0.14, 0.18, sides=6, pos=(0.0, 1.52, 0.04))
    visor.add_box((0.24, 0.055, 0.12), (0.0, 1.52, 0.13))

    # Heavy shoulder pauldrons & twin railgun pods
    for sx in (-1, 1):
        accent.add_box((0.28, 0.30, 0.42), (sx * 0.50, 1.32, 0.0), rot=(0, 0, -sx * 0.20))
        frame.add_frustum(0.065, 0.055, 0.72, sides=12, pos=(sx * 0.54, 1.22, 0.34), rot=(math.pi * 0.5, 0, 0), smooth=True)
        visor.add_box((0.03, 0.03, 0.48), (sx * 0.54, 1.26, 0.36))

    # Rear thruster pack
    frame.add_box((0.46, 0.36, 0.24), (0.0, 1.22, -0.34))
    for sx in (-1, 1):
        visor.add_frustum(0.07, 0.09, 0.12, sides=12, pos=(sx * 0.14, 1.06, -0.38), rot=(0.25, 0, 0), smooth=True)

    return m.encode_glb()


# ============================================================================
# 4. relic_crystal.glb — Faceted Energy Monolith + Dual Gyro Rings
# ============================================================================
def build_relic_crystal() -> bytes:
    m = GlbModel("relic_crystal")
    crystal = m.add_material("aether_crystal", (0.28, 0.88, 1.0, 1.0), metallic=0.15, roughness=0.08,
                             emissive=(0.45, 2.2, 3.2))
    gold = m.add_material("astrolabe_gold", (0.94, 0.74, 0.32, 1.0), metallic=0.95, roughness=0.18)
    obsidian = m.add_material("obsidian_ring", (0.09, 0.11, 0.16, 1.0), metallic=0.85, roughness=0.26)
    core = m.add_material("magenta_spark", (1.0, 0.35, 0.85, 1.0), metallic=0.1, roughness=0.1,
                          emissive=(3.0, 0.65, 2.2))

    # Central faceted bi-pyramid crystal monolith
    crystal.add_bipyramid(0.36, 0.88, 0.72, sides=6)

    # Inner & outer angled gimbal rings
    gold.add_torus(0.68, 0.036, 48, 12, rot=(0.55, 0.25, 0.35))
    obsidian.add_torus(0.84, 0.042, 48, 12, rot=(-0.48, 0.65, -0.32))
    gold.add_torus(0.84, 0.018, 48, 8, pos=(0.0, 0.03, 0.0), rot=(-0.48, 0.65, -0.32))

    # 4 floating resonant micro-shards around the crystal waist
    for i in range(4):
        a = (i / 4.0) * math.tau + math.pi * 0.25
        pos = (math.cos(a) * 0.56, 0.08 * math.sin(a * 2.0), math.sin(a) * 0.56)
        core.add_bipyramid(0.08, 0.22, 0.18, sides=5, pos=pos, rot=(0.2, a, 0.15))

    return m.encode_glb()


# ============================================================================
# 5. nexus_pedestal.glb — Tiered Architectural Studio Showcase Plinth (top y=0)
# ============================================================================
def build_nexus_pedestal() -> bytes:
    m = GlbModel("nexus_pedestal")
    stone = m.add_material("dark_obsidian_deck", (0.07, 0.09, 0.13, 1.0), metallic=0.55, roughness=0.32)
    alloy = m.add_material("satin_alloy_trim", (0.34, 0.40, 0.50, 1.0), metallic=0.88, roughness=0.22)
    gold = m.add_material("accent_brass", (0.86, 0.66, 0.28, 1.0), metallic=0.92, roughness=0.22)
    glow = m.add_material("deck_light_ring", (0.16, 0.86, 1.0, 1.0), metallic=0.1, roughness=0.2,
                          emissive=(0.45, 2.5, 3.4))

    # Lower foundation tier (y: -0.52 .. -0.24)
    stone.add_frustum(2.95, 2.75, 0.28, sides=8, pos=(0.0, -0.38, 0.0), angle_offset=math.pi / 8)
    # Recessed luminous conduit ring (y: -0.24 .. -0.16)
    glow.add_frustum(2.58, 2.58, 0.08, sides=16, pos=(0.0, -0.20, 0.0), smooth=True)
    # Top display deck (y: -0.16 .. 0.00)
    stone.add_frustum(2.65, 2.48, 0.16, sides=8, pos=(0.0, -0.08, 0.0), angle_offset=math.pi / 8)
    # Recessed metallic compass inlays flush on top
    alloy.add_torus(1.95, 0.032, 48, 10, pos=(0.0, -0.01, 0.0))
    gold.add_torus(1.15, 0.022, 48, 8, pos=(0.0, -0.005, 0.0))
    glow.add_torus(1.55, 0.015, 48, 8, pos=(0.0, -0.004, 0.0))

    # 4 corner emitter pylons angling cleanly inward
    for i in range(4):
        a = (i / 4.0) * math.tau + math.pi * 0.25
        px, pz = math.cos(a) * 2.55, math.sin(a) * 2.55
        alloy.add_box((0.22, 0.62, 0.28), (px, 0.12, pz), rot=(0.0, -a + math.pi * 0.5, 0.0))
        gold.add_box((0.14, 0.08, 0.30), (px, 0.44, pz), rot=(0.0, -a + math.pi * 0.5, 0.0))
        glow.add_box((0.08, 0.34, 0.08), (math.cos(a) * 2.38, 0.18, math.sin(a) * 2.38), rot=(0.0, -a, 0.0))

    return m.encode_glb()


# ============================================================================
# 6. shader_sculpt.glb — High-Res Sculpted Trefoil Torus Knot Manifold
# ============================================================================
def build_shader_sculpt() -> bytes:
    m = GlbModel("shader_sculpt")
    chrome = m.add_material("sculpt_chrome", (0.86, 0.90, 0.96, 1.0), metallic=0.92, roughness=0.14)
    chrome.add_trefoil_knot(scale=0.27, tube_r=0.16, u_segs=144, v_segs=24)
    return m.encode_glb()


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    models = {
        "cyber_crate.glb": build_cyber_crate(),
        "sentinel_drone.glb": build_sentinel_drone(),
        "tactical_mech.glb": build_tactical_mech(),
        "relic_crystal.glb": build_relic_crystal(),
        "nexus_pedestal.glb": build_nexus_pedestal(),
        "shader_sculpt.glb": build_shader_sculpt(),
    }
    for fname, data in models.items():
        path = os.path.join(out_dir, fname)
        with open(path, "wb") as f:
            f.write(data)
        print(f"wrote {fname} ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
