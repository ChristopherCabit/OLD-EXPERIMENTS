//! CPU geometry: primitives, model import (GLB / glTF / OBJ), section splitting.

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// One imported part (glTF primitive / OBJ material group). Each part becomes
/// its own section in the editor with its own physics settings.
#[derive(Clone, Debug)]
pub struct ImportedPart {
    pub name: String,
    pub mesh: MeshData,
    /// Offset from the model origin (bottom center) to the part center.
    pub offset: Vec3,
    pub color: [f32; 4],
}

impl MeshData {
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        for p in &self.positions {
            let v = Vec3::from_array(*p);
            min = min.min(v);
            max = max.max(v);
        }
        if self.positions.is_empty() {
            (Vec3::ZERO, Vec3::ZERO)
        } else {
            (min, max)
        }
    }

    pub fn half_extents(&self) -> Vec3 {
        let (mn, mx) = self.bounds();
        (mx - mn) * 0.5
    }

    pub fn radius(&self) -> f32 {
        let (mn, mx) = self.bounds();
        ((mx - mn) * 0.5).length().max(0.01)
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn center(&mut self) -> Vec3 {
        let (mn, mx) = self.bounds();
        let c = (mn + mx) * 0.5;
        for p in &mut self.positions {
            p[0] -= c.x;
            p[1] -= c.y;
            p[2] -= c.z;
        }
        c
    }

    pub fn scale_by(&mut self, s: f32) {
        for p in &mut self.positions {
            p[0] *= s;
            p[1] *= s;
            p[2] *= s;
        }
    }

    pub fn transform(&mut self, m: Mat4) {
        let nm = Mat4::from_mat3(glam::Mat3::from_mat4(m).inverse().transpose());
        for p in &mut self.positions {
            *p = m.transform_point3(Vec3::from_array(*p)).to_array();
        }
        for n in &mut self.normals {
            let v = (glam::Mat3::from_mat4(nm) * Vec3::from_array(*n)).normalize_or_zero();
            *n = v.to_array();
        }
        if m.determinant() < 0.0 {
            for tri in self.indices.chunks_exact_mut(3) {
                tri.swap(1, 2);
            }
        }
    }

    /// Append another mesh transformed by `m` (used to build trees, fans and
    /// other compound props from simple primitives).
    pub fn append_transformed(&mut self, other: &MeshData, m: Mat4) {
        let base = self.positions.len() as u32;
        let nm = Mat4::from_mat3(glam::Mat3::from_mat4(m).inverse().transpose());
        for (i, p) in other.positions.iter().enumerate() {
            let wp = m.transform_point3(Vec3::from_array(*p));
            self.positions.push(wp.to_array());
            let n = other.normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
            let wn = (glam::Mat3::from_mat4(nm) * Vec3::from_array(n)).normalize_or_zero();
            self.normals.push(wn.to_array());
            self.uvs.push(*other.uvs.get(i).unwrap_or(&[0.0, 0.0]));
        }
        for idx in &other.indices {
            self.indices.push(base + *idx);
        }
    }

    /// Make sure normals, UVs and indices all exist and line up.
    pub fn fixup(&mut self) {
        if self.normals.len() != self.positions.len() {
            self.compute_normals();
        }
        if self.uvs.len() != self.positions.len() {
            self.uvs = generate_box_uvs(&self.positions, &self.normals);
        }
        if self.indices.is_empty() {
            self.indices = (0..self.positions.len() as u32).collect();
        }
    }

    pub fn compute_normals(&mut self) {
        let mut acc = vec![Vec3::ZERO; self.positions.len()];
        let idx = if self.indices.is_empty() {
            (0..self.positions.len() as u32).collect::<Vec<_>>()
        } else {
            self.indices.clone()
        };
        for tri in idx.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a >= self.positions.len() || b >= self.positions.len() || c >= self.positions.len() {
                continue;
            }
            let pa = Vec3::from_array(self.positions[a]);
            let pb = Vec3::from_array(self.positions[b]);
            let pc = Vec3::from_array(self.positions[c]);
            let n = (pb - pa).cross(pc - pa);
            acc[a] += n;
            acc[b] += n;
            acc[c] += n;
        }
        self.normals = acc
            .iter()
            .map(|n| n.normalize_or_zero().to_array())
            .collect();
    }

    /// Blender-like "Separate by loose parts": connected mesh islands.
    /// Returns one mesh per island. When there are more islands than
    /// `max_parts`, the largest are kept and the rest are merged.
    pub fn split_loose_parts(&self, max_parts: usize) -> Vec<MeshData> {
        let n = self.positions.len();
        if n == 0 || self.indices.len() < 6 {
            return vec![self.clone()];
        }
        // Weld vertices by quantized position.
        let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let mut welded = vec![0usize; n];
        for (i, pos) in self.positions.iter().enumerate() {
            let key = (
                (pos[0] * 10000.0).round() as i64,
                (pos[1] * 10000.0).round() as i64,
                (pos[2] * 10000.0).round() as i64,
            );
            let rep = *weld.entry(key).or_insert(i);
            welded[i] = rep;
        }
        for tri in self.indices.chunks_exact(3) {
            let a = find(&mut parent, welded[tri[0] as usize]);
            let b = find(&mut parent, welded[tri[1] as usize]);
            let c = find(&mut parent, welded[tri[2] as usize]);
            if a != b {
                parent[b] = a;
            }
            let a = find(&mut parent, a);
            let c = find(&mut parent, c);
            if a != c {
                parent[c] = a;
            }
        }
        let mut groups: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut tri_roots: Vec<usize> = Vec::with_capacity(self.indices.len() / 3);
        for tri in self.indices.chunks_exact(3) {
            let r = find(&mut parent, welded[tri[0] as usize]);
            tri_roots.push(r);
        }
        for (ti, r) in tri_roots.iter().enumerate() {
            groups
                .entry(*r)
                .or_default()
                .push(ti as u32);
        }
        if groups.len() <= 1 {
            return vec![self.clone()];
        }
        let mut sorted: Vec<Vec<u32>> = groups.into_values().collect();
        sorted.sort_by(|a, b| b.len().cmp(&a.len()));
        let mut out = Vec::new();
        let keep = if sorted.len() > max_parts {
            max_parts.saturating_sub(1).max(1)
        } else {
            sorted.len()
        };
        for tris in sorted.iter().take(keep) {
            out.push(self.extract_triangles(tris));
        }
        if sorted.len() > keep {
            let rest: Vec<u32> = sorted.iter().skip(keep).flatten().copied().collect();
            out.push(self.extract_triangles(&rest));
        }
        out
    }

    fn extract_triangles(&self, tris: &[u32]) -> MeshData {
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::with_capacity(tris.len() * 3);
        for &ti in tris {
            for k in 0..3 {
                let old = self.indices[ti as usize * 3 + k];
                let new = *remap.entry(old).or_insert_with(|| {
                    let id = positions.len() as u32;
                    positions.push(self.positions[old as usize]);
                    normals.push(*self.normals.get(old as usize).unwrap_or(&[0.0, 1.0, 0.0]));
                    uvs.push(*self.uvs.get(old as usize).unwrap_or(&[0.0, 0.0]));
                    id
                });
                indices.push(new);
            }
        }
        let mut m = MeshData {
            positions,
            normals,
            uvs,
            indices,
        };
        m.fixup();
        m
    }
}

fn generate_box_uvs(positions: &[[f32; 3]], normals: &[[f32; 3]]) -> Vec<[f32; 2]> {
    positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let n = Vec3::from_array(*normals.get(i).unwrap_or(&[0.0, 1.0, 0.0]));
            let a = n.abs();
            let uv = if a.y >= a.x && a.y >= a.z {
                [p[0], p[2]]
            } else if a.x >= a.z {
                [p[2], p[1]]
            } else {
                [p[0], p[1]]
            };
            uv
        })
        .collect()
}

/// Axis-aligned box centred on the origin. UVs are in metres.
pub fn new_box(sx: f32, sy: f32, sz: f32) -> MeshData {
    let (hx, hy, hz) = (sx * 0.5, sy * 0.5, sz * 0.5);
    // (normal, u axis, v axis, half sizes)
    let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [hx, hy, hz]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [hx, hy, hz]),
        ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [hx, hy, hz]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [hx, hy, hz]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [hx, hy, hz]),
        ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [hx, hy, hz]),
    ];
    let mut m = MeshData {
        positions: Vec::with_capacity(24),
        normals: Vec::with_capacity(24),
        uvs: Vec::with_capacity(24),
        indices: Vec::with_capacity(36),
    };
    for (n, u, v, h) in faces {
        let n = Vec3::from_array(n);
        let u = Vec3::from_array(u);
        let v = Vec3::from_array(v);
        let half_u = u.abs().dot(Vec3::from_array(h));
        let half_v = v.abs().dot(Vec3::from_array(h));
        let base = m.positions.len() as u32;
        for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let pos = n * Vec3::from_array(h).dot(n.abs())
                + u * (su * half_u)
                + v * (sv * half_v);
            m.positions.push(pos.to_array());
            m.normals.push(n.to_array());
            m.uvs.push([su * half_u, sv * half_v]);
        }
        m.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    m
}

/// Subdivided box: needed where a vertex shader must bend the surface (jello).
pub fn new_subdivided_box(sx: f32, sy: f32, sz: f32, seg: usize) -> MeshData {
    let seg = seg.clamp(1, 24);
    let (hx, hy, hz) = (sx * 0.5, sy * 0.5, sz * 0.5);
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    // (normal, u axis, v axis, half u, half v, normal offset)
    let faces: [(Vec3, Vec3, Vec3, f32, f32, f32); 6] = [
        (Vec3::X, Vec3::NEG_Z, Vec3::Y, hz, hy, hx),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y, hz, hy, hx),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z, hx, hz, hy),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z, hx, hz, hy),
        (Vec3::Z, Vec3::X, Vec3::Y, hx, hy, hz),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y, hx, hy, hz),
    ];
    for (n, u, v, hu, hv, hn) in faces {
        let base = m.positions.len() as u32;
        let w = seg + 1;
        for iv in 0..w {
            for iu in 0..w {
                let fu = iu as f32 / seg as f32 * 2.0 - 1.0;
                let fv = iv as f32 / seg as f32 * 2.0 - 1.0;
                let p = n * hn + u * (fu * hu) + v * (fv * hv);
                m.positions.push(p.to_array());
                m.normals.push(n.to_array());
                m.uvs.push([fu * hu, fv * hv]);
            }
        }
        for iv in 0..seg as u32 {
            for iu in 0..seg as u32 {
                let a = base + iv * w as u32 + iu;
                let b = a + 1;
                let c = a + w as u32;
                let d = c + 1;
                // Winding chosen so the face points along n.
                let n_check = (Vec3::from_array(m.positions[b as usize])
                    - Vec3::from_array(m.positions[a as usize]))
                .cross(
                    Vec3::from_array(m.positions[c as usize])
                        - Vec3::from_array(m.positions[a as usize]),
                );
                if n_check.dot(n) >= 0.0 {
                    m.indices.extend_from_slice(&[a, b, c, b, d, c]);
                } else {
                    m.indices.extend_from_slice(&[a, c, b, b, c, d]);
                }
            }
        }
    }
    m
}

/// Tapered cylinder along Y, centred at the origin, with top and bottom caps.
/// `r_top` and `r_bottom` differ for cones, lamp shades and vases.
pub fn new_cylinder(r_top: f32, r_bottom: f32, height: f32, seg: usize) -> MeshData {
    let seg = seg.max(6);
    let hh = height * 0.5;
    let r_top = r_top.max(0.0);
    let r_bottom = r_bottom.max(0.0);
    let slope = (r_bottom - r_top) / height.max(0.001);
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    // Side wall (seam vertices are duplicated for clean UVs).
    for i in 0..=seg {
        let a = i as f32 / seg as f32 * std::f32::consts::TAU;
        let (s, c) = a.sin_cos();
        let n = Vec3::new(c, -slope, s).normalize_or_zero();
        let u = i as f32 / seg as f32;
        m.positions.push([r_bottom * c, -hh, r_bottom * s]);
        m.normals.push(n.to_array());
        m.uvs.push([u, 0.0]);
        m.positions.push([r_top * c, hh, r_top * s]);
        m.normals.push(n.to_array());
        m.uvs.push([u, 1.0]);
    }
    for i in 0..seg {
        let b0 = (i * 2) as u32;
        let t0 = b0 + 1;
        let b1 = b0 + 2;
        let t1 = b0 + 3;
        m.indices.extend_from_slice(&[b0, t0, b1, b1, t0, t1]);
    }
    // Caps with flat normals: (radius, y, normal, faces up, first index).
    let n = 1 + seg as u32;
    let caps = [
        (r_top, hh, [0.0, 1.0, 0.0], true, 0u32),
        (r_bottom, -hh, [0.0, -1.0, 0.0], false, n),
    ];
    for (r, y, cn, up, base) in caps {
        m.positions.push([0.0, y, 0.0]);
        m.normals.push(cn);
        m.uvs.push([0.5, 0.5]);
        for i in 0..seg {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            m.positions.push([r * c, y, r * s]);
            m.normals.push(cn);
            m.uvs.push([0.5 + 0.5 * c, 0.5 + 0.5 * s]);
        }
        for i in 0..seg {
            let a = base + 1 + i as u32;
            let b = base + 1 + ((i + 1) % seg) as u32;
            if up {
                m.indices.extend_from_slice(&[base, b, a]);
            } else {
                m.indices.extend_from_slice(&[base, a, b]);
            }
        }
    }
    m
}

/// A single leaf: lies in the XZ plane, stem at -Z, tip at +Z, normal +Y.
/// It has a V fold along the midrib and a drooping tip, so it reads as a leaf
/// from every angle (the shader draws the midrib and side veins from the UVs).
pub fn new_leaf(length: f32, width: f32) -> MeshData {
    let stations = 7usize;
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    for i in 0..stations {
        let t = i as f32 / (stations - 1) as f32;
        let z = (t - 0.5) * length;
        // Outline: narrow at the stem, widest around 40 %, pointed tip.
        let w = width * 0.5 * (std::f32::consts::PI * t.powf(0.85)).sin().max(0.0);
        let fold = 0.020 * (1.0 - t * 0.4);
        let droop = -0.050 * (t - 0.35) * (t - 0.35);
        for j in 0..3 {
            let u = j as f32 / 2.0;
            let x = (u - 0.5) * 2.0 * w;
            let y = fold * (u - 0.5).abs() * 2.0 + droop;
            m.positions.push([x, y, z]);
            m.uvs.push([u, t]);
        }
    }
    for i in 0..(stations - 1) as u32 {
        for j in 0..2u32 {
            let a = i * 3 + j;
            let b = a + 1;
            let c = a + 3;
            let d = c + 1;
            m.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    m.compute_normals();
    m
}

/// Lighter leaf for dense GPU canopies: same outline as `new_leaf`, three
/// stations instead of seven (8 triangles, 9 vertices), so 100k+ leaves stay
/// cheap. Leaf count is unchanged; only the per-leaf mesh is simpler.
pub fn new_leaf_lod(length: f32, width: f32) -> MeshData {
    let stations = 3usize;
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    for i in 0..stations {
        let t = i as f32 / (stations - 1) as f32;
        let z = (t - 0.5) * length;
        // Pointed oval outline: narrow stem, widest near 40 %, long tip.
        let w = width * 0.5 * (std::f32::consts::PI * t.powf(0.80)).sin().powf(0.9).max(0.0);
        // Deep V fold and drooping tip: gives the leaf real 3D shape so it
        // catches light as it turns in the wind.
        let fold = 0.085 * (1.0 - t * 0.35);
        let droop = -0.13 * (t - 0.30) * (t - 0.30);
        for j in 0..3 {
            let u = j as f32 / 2.0;
            let x = (u - 0.5) * 2.0 * w;
            let y = fold * (u - 0.5).abs() * 2.0 + droop;
            m.positions.push([x, y, z]);
            m.uvs.push([u, t]);
        }
    }
    for i in 0..(stations - 1) as u32 {
        for j in 0..2u32 {
            let a = i * 3 + j;
            let b = a + 1;
            let c = a + 3;
            let d = c + 1;
            m.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    m.compute_normals();
    m
}

/// One grass blade for physics objects: unit height (centred on Y), 6 cm wide,
/// gently curved. The dense GPU field uses its own blade mesh in the shader.
pub fn new_grass_blade_mesh() -> MeshData {
    let stations = 3usize;
    let width = 0.06f32;
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    for i in 0..stations {
        let s = i as f32 / (stations - 1) as f32;
        let w = width * 0.5 * (1.0 - 0.6 * s);
        let y = s - 0.5;
        let z = 0.05 * s * s - 0.02;
        for j in 0..2 {
            let x = if j == 0 { -w } else { w };
            m.positions.push([x, y, z]);
            m.uvs.push([j as f32, s]);
        }
    }
    for i in 0..(stations - 1) as u32 {
        let a = i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = c + 1;
        m.indices.extend_from_slice(&[a, c, b, b, c, d]);
    }
    m.compute_normals();
    m
}

/// A clump of ten curved grass blades, about 0.22 m tall.
pub fn new_grass_tuft() -> MeshData {
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    let blades = 10usize;
    for b in 0..blades {
        let ang = b as f32 / blades as f32 * std::f32::consts::TAU + 0.37 * b as f32;
        let (s, c) = ang.sin_cos();
        let lean = 0.06 + 0.07 * ((b * 37) % 5) as f32 / 5.0;
        let h = 0.13 + 0.09 * ((b * 53) % 7) as f32 / 7.0;
        let w = 0.030;
        let base = m.positions.len() as u32;
        let dir = Vec3::new(c, 0.0, s);
        let side = Vec3::new(-s, 0.0, c) * w;
        let stations = 4usize;
        for k in 0..stations {
            let t = k as f32 / (stations - 1) as f32;
            let center = dir * (lean * t * t) + Vec3::new(0.0, h * t, 0.0);
            let half = side * (1.0 - t * 0.94);
            m.positions.push((center - half).to_array());
            m.positions.push((center + half).to_array());
            m.uvs.push([0.0, t]);
            m.uvs.push([1.0, t]);
        }
        for k in 0..(stations - 1) as u32 {
            let a = base + k * 2;
            let b2 = a + 1;
            let c2 = a + 2;
            let d2 = a + 3;
            m.indices.extend_from_slice(&[a, c2, b2, b2, c2, d2]);
        }
    }
    m.compute_normals();
    // Bias normals upward so the blades catch the sky light softly.
    for n in &mut m.normals {
        let v = (Vec3::from_array(*n) * 0.35 + Vec3::Y * 0.65).normalize_or_zero();
        *n = v.to_array();
    }
    m
}

/// Front wire guard of the industrial fan: concentric rings, radial spokes and
/// a centre badge. Lies in the XY plane facing +Z.
pub fn new_fan_guard(radius: f32) -> MeshData {
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    for (ri, frac) in [1.0f32, 0.80, 0.60, 0.40, 0.20].iter().enumerate() {
        let r = radius * frac;
        let seg = ((r * 90.0) as usize).clamp(10, 40);
        let thick = if ri == 0 { 0.030 } else { 0.018 };
        for i in 0..seg {
            let a = i as f32 / seg as f32 * std::f32::consts::TAU;
            let seg_len = 2.0 * r * (std::f32::consts::PI / seg as f32) * 1.10;
            let bar = new_box(seg_len, thick, thick);
            let tr = Mat4::from_rotation_z(a)
                * Mat4::from_translation(Vec3::new(r, 0.0, 0.0))
                * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
            m.append_transformed(&bar, tr);
        }
    }
    for i in 0..16 {
        let a = i as f32 / 16.0 * std::f32::consts::TAU;
        let spoke = new_box(radius * 0.92, 0.016, 0.016);
        let tr = Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(radius * 0.54, 0.0, 0.0));
        m.append_transformed(&spoke, tr);
    }
    let badge = new_cylinder(0.11, 0.11, 0.035, 18);
    m.append_transformed(&badge, Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2));
    m
}

/// Heavy drum housing for the industrial fan: a thick shroud ring, a back
/// plate, a ribbed motor can and a rear guard. Centred on the origin, axis +Z.
pub fn new_fan_drum(radius: f32, depth: f32) -> MeshData {
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    // Shroud ring: thick tangent plates around the circle.
    let seg = 36usize;
    for i in 0..seg {
        let a = i as f32 / seg as f32 * std::f32::consts::TAU;
        let seg_len = 2.0 * radius * (std::f32::consts::PI / seg as f32) * 1.10;
        let plate = new_box(seg_len, 0.07, depth);
        let tr = Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(radius, 0.0, 0.0))
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        m.append_transformed(&plate, tr);
    }
    // Back plate.
    let back = new_cylinder(radius * 0.94, radius * 0.94, 0.05, 30);
    m.append_transformed(
        &back,
        Mat4::from_translation(Vec3::new(0.0, 0.0, -depth * 0.5))
            * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
    );
    // Motor can behind the back plate, with cooling ribs.
    let motor = new_cylinder(0.24, 0.27, 0.34, 20);
    m.append_transformed(
        &motor,
        Mat4::from_translation(Vec3::new(0.0, 0.0, -depth * 0.5 - 0.20))
            * Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
    );
    for i in 0..10 {
        let a = i as f32 / 10.0 * std::f32::consts::TAU;
        let rib = new_box(0.03, 0.05, 0.26);
        let tr = Mat4::from_translation(Vec3::new(0.0, 0.0, -depth * 0.5 - 0.20))
            * Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(0.265, 0.0, 0.0));
        m.append_transformed(&rib, tr);
    }
    // Rear guard: two rings and spokes.
    for frac in [0.92f32, 0.55] {
        let r = radius * frac;
        let s2 = ((r * 70.0) as usize).clamp(10, 32);
        for i in 0..s2 {
            let a = i as f32 / s2 as f32 * std::f32::consts::TAU;
            let seg_len = 2.0 * r * (std::f32::consts::PI / s2 as f32) * 1.10;
            let bar = new_box(seg_len, 0.02, 0.02);
            let tr = Mat4::from_translation(Vec3::new(0.0, 0.0, -depth * 0.5 - 0.03))
                * Mat4::from_rotation_z(a)
                * Mat4::from_translation(Vec3::new(r, 0.0, 0.0))
                * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
            m.append_transformed(&bar, tr);
        }
    }
    for i in 0..8 {
        let a = i as f32 / 8.0 * std::f32::consts::TAU;
        let spoke = new_box(radius * 0.9, 0.018, 0.018);
        let tr = Mat4::from_translation(Vec3::new(0.0, 0.0, -depth * 0.5 - 0.03))
            * Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(radius * 0.5, 0.0, 0.0));
        m.append_transformed(&spoke, tr);
    }
    m
}

/// Six big pitched fan blades plus a hub, in the XY plane facing +Z.
pub fn new_fan_blades() -> MeshData {
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    for i in 0..6 {
        let a = i as f32 / 6.0 * std::f32::consts::TAU;
        // Two plates per blade: a wide inner paddle and a narrower tip.
        let inner = new_box(0.34, 0.26, 0.018);
        let tr = Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(0.33, 0.0, 0.0))
            * Mat4::from_rotation_x(0.62);
        m.append_transformed(&inner, tr);
        let tip = new_box(0.30, 0.20, 0.016);
        let tr2 = Mat4::from_rotation_z(a)
            * Mat4::from_translation(Vec3::new(0.62, 0.0, 0.0))
            * Mat4::from_rotation_x(0.50);
        m.append_transformed(&tip, tr2);
    }
    let hub = new_cylinder(0.15, 0.17, 0.12, 20);
    m.append_transformed(&hub, Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2));
    m
}

/// A rough rock: a squashed, jittered sphere with a flat bottom.
pub fn new_rock(seed: u32, radius: f32) -> MeshData {
    let mut m = new_sphere(radius, 12, 8);
    let mut rnd = seed.wrapping_mul(2246822519).wrapping_add(3266489917);
    let mut next = || {
        rnd ^= rnd << 13;
        rnd ^= rnd >> 17;
        rnd ^= rnd << 5;
        (rnd & 0xffff) as f32 / 65535.0
    };
    for p in &mut m.positions {
        let k = 0.78 + 0.42 * next();
        p[0] *= k;
        p[1] = (p[1] * 0.62 * (0.85 + 0.3 * next())).max(-radius * 0.34);
        p[2] *= k;
    }
    m.compute_normals();
    m
}

/// A detailed tree: curved trunk with root flare, main branches, secondary
/// branches, twigs, and the leaf anchor points (position, outward direction)
/// along the twigs and crown. Four levels of branching.
#[allow(dead_code)]
pub fn new_tree(
    seed: u32,
    trunk_h: f32,
    branch_len: f32,
    branches: usize,
) -> (MeshData, Vec<(Vec3, Vec3)>) {
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    let mut anchors: Vec<(Vec3, Vec3)> = Vec::new();
    let mut rnd = seed.wrapping_mul(2654435761).wrapping_add(12345);
    let mut next = || {
        rnd ^= rnd << 13;
        rnd ^= rnd >> 17;
        rnd ^= rnd << 5;
        (rnd & 0xffff) as f32 / 65535.0
    };
    // Trunk: stacked tapered segments along a gentle S-curve.
    let lean_x = (next() - 0.5) * 0.5;
    let lean_z = (next() - 0.5) * 0.5;
    let curve = |t: f32| {
        Vec3::new(
            lean_x * t * t + 0.07 * (t * 4.5 + seed as f32 * 0.7).sin() * t,
            trunk_h * t,
            lean_z * t * t + 0.07 * (t * 3.7 + seed as f32 * 1.3).cos() * t,
        )
    };
    let segs = 9usize;
    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let a = curve(t0);
        let b = curve(t1);
        let r0 = 0.27 * (1.0 - t0 * 0.80);
        let r1 = 0.27 * (1.0 - t1 * 0.80);
        let seg = new_cylinder(r1, r0, (b - a).length(), 12);
        let dir = (b - a).normalize();
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        m.append_transformed(&seg, Mat4::from_rotation_translation(rot, (a + b) * 0.5));
    }
    // Root flare: six short buttress roots around the base.
    for k in 0..6 {
        let a = k as f32 / 6.0 * std::f32::consts::TAU + next() * 0.5;
        let dir = Vec3::new(a.cos(), -0.30, a.sin()).normalize();
        let root = new_cylinder(0.035, 0.10, 0.50, 8);
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        let base = Vec3::new(a.cos() * 0.12, 0.18, a.sin() * 0.12);
        m.append_transformed(&root, Mat4::from_rotation_translation(rot, base + dir * 0.18));
    }
    // A few short broken stubs on the lower trunk for character.
    for k in 0..2 {
        let t = 0.28 + 0.14 * k as f32 + next() * 0.06;
        let a = next() * std::f32::consts::TAU;
        let dir = Vec3::new(a.cos() * 0.9, 0.35, a.sin() * 0.9).normalize();
        let stub = new_cylinder(0.02, 0.05, 0.22 + 0.1 * next(), 7);
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        let base = curve(t);
        m.append_transformed(&stub, Mat4::from_rotation_translation(rot, base + dir * 0.10));
    }
    // Main branches from the trunk, each with secondary branches and twigs.
    for b in 0..branches {
        let t = 0.34 + 0.60 * (b as f32 / (branches.max(2) - 1) as f32);
        let yaw = b as f32 * 2.399963 + next() * 0.8;
        let tilt = 0.55 + 0.50 * next();
        let dir = Vec3::new(tilt.sin() * yaw.cos(), tilt.cos(), tilt.sin() * yaw.sin()).normalize();
        let len = branch_len * (0.70 + 0.55 * next()) * (1.25 - 0.45 * t);
        let base = curve(t);
        let br = new_cylinder(0.020, 0.078, len, 8);
        let rot = Quat::from_rotation_arc(Vec3::Y, dir);
        m.append_transformed(&br, Mat4::from_rotation_translation(rot, base + dir * (len * 0.5)));
        let perp = dir.cross(Vec3::Y).normalize_or_zero();
        // Leaves along the outer part of the main branch.
        for k in 0..3usize {
            let f = 0.48 + 0.44 * (k as f32 / 2.0);
            let p = base + dir * (len * f);
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let off = perp * (side * (0.10 + 0.08 * next()))
                + Vec3::new(0.0, 0.06 * (next() - 0.3), 0.0);
            let out = (dir + perp * (side * 0.6) + Vec3::new(0.0, -0.18, 0.0)).normalize();
            anchors.push((p + off, out));
        }
        // Main branch tip cluster.
        let tip = base + dir * len;
        for k in 0..2 {
            let a = k as f32 * 2.6 + next() * 1.6;
            let out = (dir + Vec3::new(a.cos() * 0.55, -0.1, a.sin() * 0.55)).normalize();
            anchors.push((tip + out * 0.08, out));
        }
        // Secondary branches.
        for w in 0..2 {
            let f = 0.40 + 0.28 * w as f32 + next() * 0.06;
            let sbase = base + dir * (len * f);
            let side = if w == 0 { 1.0 } else { -1.0 };
            let sdir = (dir * 0.68
                + perp * (side * (0.62 + 0.28 * next()))
                + Vec3::new(0.0, 0.20 + 0.32 * next(), 0.0))
                .normalize();
            let slen = len * (0.46 + 0.22 * next());
            let sec = new_cylinder(0.010, 0.036, slen, 7);
            let srot = Quat::from_rotation_arc(Vec3::Y, sdir);
            m.append_transformed(
                &sec,
                Mat4::from_rotation_translation(srot, sbase + sdir * (slen * 0.5)),
            );
            let sperp = sdir.cross(Vec3::Y).normalize_or_zero();
            // Leaves along the secondary branch.
            for k in 0..3usize {
                let f2 = 0.34 + 0.46 * (k as f32 / 2.0);
                let p = sbase + sdir * (slen * f2);
                let s2 = if k % 2 == 0 { 1.0 } else { -1.0 };
                let off = sperp * (s2 * (0.08 + 0.06 * next()))
                    + Vec3::new(0.0, 0.05 * (next() - 0.3), 0.0);
                let out = (sdir + sperp * (s2 * 0.6) + Vec3::new(0.0, -0.2, 0.0)).normalize();
                anchors.push((p + off, out));
            }
            // Twigs on the secondary branch.
            for k in 0..2 {
                let f3 = 0.46 + 0.30 * k as f32 + next() * 0.06;
                let tbase = sbase + sdir * (slen * f3);
                let tside = if k == 0 { 1.0 } else { -1.0 };
                let tdir = (sdir * 0.66
                    + sperp * (tside * (0.60 + 0.30 * next()))
                    + Vec3::new(0.0, 0.16 + 0.30 * next(), 0.0))
                    .normalize();
                let tlen = slen * (0.46 + 0.22 * next());
                let twig = new_cylinder(0.006, 0.018, tlen, 6);
                let trot = Quat::from_rotation_arc(Vec3::Y, tdir);
                m.append_transformed(
                    &twig,
                    Mat4::from_rotation_translation(trot, tbase + tdir * (tlen * 0.5)),
                );
                let tperp = tdir.cross(Vec3::Y).normalize_or_zero();
                // Leaves along the twig.
                for j in 0..4usize {
                    let f4 = 0.26 + 0.58 * (j as f32 / 3.0);
                    let p = tbase + tdir * (tlen * f4);
                    let s3 = if j % 2 == 0 { 1.0 } else { -1.0 };
                    let off = tperp * (s3 * (0.07 + 0.06 * next()))
                        + Vec3::new(0.0, 0.05 * (next() - 0.3), 0.0);
                    let out = (tdir + tperp * (s3 * 0.6) + Vec3::new(0.0, -0.22, 0.0)).normalize();
                    anchors.push((p + off, out));
                }
                // Twig tip cluster.
                let ttip = tbase + tdir * tlen;
                for j in 0..2 {
                    let a = j as f32 * 2.4 + next() * 1.8;
                    let out = (tdir + Vec3::new(a.cos() * 0.55, -0.12, a.sin() * 0.55)).normalize();
                    anchors.push((ttip + out * 0.07, out));
                }
            }
        }
    }
    // Crown leaves around the trunk top.
    let top = curve(1.0);
    for k in 0..10 {
        let a = k as f32 * 0.63 + next();
        let out = Vec3::new(a.cos() * 0.7, 0.26, a.sin() * 0.7).normalize();
        anchors.push((top + out * (0.14 + 0.06 * next()), out));
    }
    (m, anchors)
}

pub fn new_sphere(radius: f32, lon: usize, lat: usize) -> MeshData {
    let lon = lon.max(6);
    let lat = lat.max(4);
    let mut m = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    for iy in 0..=lat {
        let v = iy as f32 / lat as f32;
        let theta = v * std::f32::consts::PI;
        for ix in 0..=lon {
            let u = ix as f32 / lon as f32;
            let phi = u * std::f32::consts::TAU;
            let n = Vec3::new(
                phi.sin() * theta.sin(),
                theta.cos(),
                phi.cos() * theta.sin(),
            );
            m.positions.push((n * radius).to_array());
            m.normals.push(n.to_array());
            m.uvs.push([u, 1.0 - v]);
        }
    }
    let w = (lon + 1) as u32;
    for iy in 0..lat as u32 {
        for ix in 0..lon as u32 {
            let a = iy * w + ix;
            let b = a + 1;
            let c = a + w;
            let d = c + 1;
            // Counter-clockwise seen from outside, so front faces are outside.
            m.indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    m
}

// ---------------------------------------------------------------------------
// Model import
// ---------------------------------------------------------------------------

/// Import any supported model. Uses the file extension when known, otherwise
/// sniffs the content (GLB magic, glTF JSON, or OBJ text).
pub fn import_model(filename: &str, bytes: &[u8]) -> Result<Vec<ImportedPart>, String> {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".glb") || lower.ends_with(".gltf") || bytes.starts_with(b"glTF") {
        return import_gltf(bytes);
    }
    if lower.ends_with(".obj") || std::str::from_utf8(&bytes[..bytes.len().min(64)]).is_ok() {
        if let Ok(text) = std::str::from_utf8(bytes) {
            if text.contains("v ") && (text.contains("f ") || text.lines().count() > 2) {
                return import_obj(text);
            }
        }
    }
    if lower.ends_with(".obj") {
        return import_obj(std::str::from_utf8(bytes).map_err(|_| "OBJ file is not valid text".to_string())?);
    }
    Err(format!("Unsupported model format: {filename}. Use .glb, .gltf or .obj."))
}

fn palette_color(i: usize) -> [f32; 4] {
    const PALETTE: [[f32; 4]; 6] = [
        [0.85, 0.45, 0.25, 1.0],
        [0.30, 0.60, 0.85, 1.0],
        [0.45, 0.75, 0.42, 1.0],
        [0.88, 0.72, 0.30, 1.0],
        [0.70, 0.45, 0.80, 1.0],
        [0.80, 0.35, 0.40, 1.0],
    ];
    PALETTE[i % PALETTE.len()]
}

pub fn import_gltf(bytes: &[u8]) -> Result<Vec<ImportedPart>, String> {
    let (doc, buffers, _images) =
        gltf::import_slice(bytes).map_err(|e| format!("glTF import failed: {e}"))?;
    struct Raw {
        name: String,
        positions: Vec<[f32; 3]>,
        normals: Option<Vec<[f32; 3]>>,
        uvs: Option<Vec<[f32; 2]>>,
        indices: Vec<u32>,
        color: Option<[f32; 4]>,
    }
    fn walk(
        node: &gltf::Node,
        parent: Mat4,
        buffers: &[gltf::buffer::Data],
        out: &mut Vec<Raw>,
    ) {
        let local = Mat4::from_cols_array_2d(&node.transform().matrix());
        let world = parent * local;
        if let Some(mesh) = node.mesh() {
            for (pi, prim) in mesh.primitives().enumerate() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let reader = prim.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
                let Some(pos_iter) = reader.read_positions() else {
                    continue;
                };
                let raw_pos: Vec<[f32; 3]> = pos_iter.collect();
                if raw_pos.is_empty() {
                    continue;
                }
                let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|n| n.collect());
                let uvs: Option<Vec<[f32; 2]>> =
                    reader.read_tex_coords(0).map(|t| t.into_f32().collect());
                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|i| i.into_u32().collect())
                    .unwrap_or_else(|| (0..raw_pos.len() as u32).collect());
                // Bake the node hierarchy transform so sections are in world space.
                let nm = glam::Mat3::from_mat4(world).inverse().transpose();
                let positions: Vec<[f32; 3]> = raw_pos
                    .iter()
                    .map(|p| world.transform_point3(Vec3::from_array(*p)).to_array())
                    .collect();
                let normals = normals.map(|ns| {
                    ns.iter()
                        .map(|n| (nm * Vec3::from_array(*n)).normalize_or_zero().to_array())
                        .collect()
                });
                let pbr = prim.material().pbr_metallic_roughness();
                let bc = pbr.base_color_factor();
                let color = if bc[3] > 0.05 { Some(bc) } else { None };
                let mesh_name = mesh.name().map(|s| s.to_string());
                let node_name = node.name().map(|s| s.to_string());
                let name = node_name
                    .or(mesh_name)
                    .unwrap_or_else(|| format!("part_{}", out.len()));
                let name = if mesh.primitives().len() > 1 {
                    format!("{name} #{}", pi + 1)
                } else {
                    name
                };
                out.push(Raw {
                    name,
                    positions,
                    normals,
                    uvs,
                    indices,
                    color,
                });
            }
        }
        for child in node.children() {
            walk(&child, world, buffers, out);
        }
    }
    let mut raws = Vec::new();
    let scene = doc.default_scene().or_else(|| doc.scenes().next());
    match scene {
        Some(s) => {
            for node in s.nodes() {
                walk(&node, Mat4::IDENTITY, &buffers, &mut raws);
            }
        }
        None => {
            for node in doc.nodes() {
                walk(&node, Mat4::IDENTITY, &buffers, &mut raws);
            }
        }
    }
    if raws.is_empty() {
        return Err("The glTF file has no triangle meshes".into());
    }
    let raw_parts: Vec<RawPart> = raws
        .into_iter()
        .enumerate()
        .map(|(i, r)| RawPart {
            name: r.name,
            positions: r.positions,
            normals: r.normals,
            uvs: r.uvs,
            indices: r.indices,
            color: r.color.unwrap_or_else(|| palette_color(i)),
        })
        .collect();
    Ok(finish_parts(raw_parts))
}

pub fn import_obj(text: &str) -> Result<Vec<ImportedPart>, String> {
    let (models, _mats) = tobj::load_obj_buf(
        &mut std::io::Cursor::new(text.as_bytes()),
        &tobj::LoadOptions {
            single_index: false,
            triangulate: true,
            ignore_points: true,
            ignore_lines: true,
        },
        |_| Ok((Vec::new(), Default::default())),
    )
    .map_err(|e| format!("OBJ import failed: {e}"))?;
    let mut raw = Vec::new();
    for (i, model) in models.into_iter().enumerate() {
        let mesh = model.mesh;
        if mesh.positions.is_empty() {
            continue;
        }
        let n_verts = mesh.positions.len() / 3;
        let positions: Vec<[f32; 3]> = (0..n_verts)
            .map(|v| [mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2]])
            .collect();
        let indices: Vec<u32> = if mesh.indices.is_empty() {
            (0..n_verts as u32).collect()
        } else {
            mesh.indices.clone()
        };
        // tobj with single_index=false gives per-vertex normals/uvs only when
        // they align with positions; otherwise recompute.
        let normals = if mesh.normals.len() == mesh.positions.len() {
            Some(
                (0..n_verts)
                    .map(|v| [mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2]])
                    .collect(),
            )
        } else {
            None
        };
        let uvs = if mesh.texcoords.len() == n_verts * 2 {
            Some(
                (0..n_verts)
                    .map(|v| [mesh.texcoords[v * 2], 1.0 - mesh.texcoords[v * 2 + 1]])
                    .collect(),
            )
        } else {
            None
        };
        let name = if model.name.is_empty() {
            format!("part_{i}")
        } else {
            model.name
        };
        raw.push(RawPart {
            name,
            positions,
            normals,
            uvs,
            indices,
            color: palette_color(i),
        });
    }
    if raw.is_empty() {
        return Err("The OBJ file has no faces".into());
    }
    Ok(finish_parts(raw))
}

struct RawPart {
    name: String,
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Option<Vec<[f32; 2]>>,
    indices: Vec<u32>,
    color: [f32; 4],
}

/// Recenter each part on its own bounds, then fit the whole model so it sits
/// on y=0 (bottom centre) and is a sensible size for the room.
fn finish_parts(raw: Vec<RawPart>) -> Vec<ImportedPart> {
    let mut parts = Vec::new();
    let mut gmin = Vec3::splat(f32::INFINITY);
    let mut gmax = Vec3::splat(f32::NEG_INFINITY);
    for r in raw {
        let mut mesh = MeshData {
            positions: r.positions,
            normals: r.normals.unwrap_or_default(),
            uvs: r.uvs.unwrap_or_default(),
            indices: r.indices,
        };
        mesh.fixup();
        // Drop degenerate parts.
        if mesh.positions.is_empty() || mesh.indices.len() < 3 {
            continue;
        }
        let c = mesh.center();
        mesh.fixup();
        let (mn, mx) = mesh.bounds();
        gmin = gmin.min(c + mn);
        gmax = gmax.max(c + mx);
        parts.push(ImportedPart {
            name: r.name,
            mesh,
            offset: c,
            color: r.color,
        });
    }
    if parts.is_empty() {
        return parts;
    }
    let size = gmax - gmin;
    let max_dim = size.x.max(size.y).max(size.z).max(1e-4);
    // Fit models that are tiny or huge into a 2.2 m box.
    let scale = if max_dim > 3.0 || max_dim < 0.15 {
        2.2 / max_dim
    } else {
        1.0
    };
    let shift = Vec3::new(-(gmin.x + gmax.x) * 0.5, -gmin.y, -(gmin.z + gmax.z) * 0.5);
    for p in &mut parts {
        p.mesh.scale_by(scale);
        p.offset = p.offset * scale + shift;
    }
    parts
}

/// Ray vs axis aligned box. Returns entry distance if hit.
pub fn ray_aabb(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for i in 0..3 {
        let o = origin[i];
        let d = dir[i];
        if d.abs() < 1e-8 {
            if o < min[i] || o > max[i] {
                return None;
            }
        } else {
            let mut t1 = (min[i] - o) / d;
            let mut t2 = (max[i] - o) / d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

/// Ray vs sphere, returns distance or None.
pub fn ray_sphere(origin: Vec3, dir: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let oc = origin - center;
    let b = oc.dot(dir);
    let c = oc.dot(oc) - radius * radius;
    let h = b * b - c;
    if h < 0.0 {
        return None;
    }
    let t = -b - h.sqrt();
    if t >= 0.0 {
        Some(t)
    } else {
        let t2 = -b + h.sqrt();
        if t2 >= 0.0 {
            Some(0.0)
        } else {
            None
        }
    }
}
