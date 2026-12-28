//! Procedural tree algorithm.
//!
//! Grows a branching skeleton recursively: trunk -> limbs -> branches ->
//! twigs -> shoots -> twiglets. Every branch is a chain of tapered, gently
//! curved cylinders with overlapping caps, so the wood is one closed mesh.
//! After the skeleton is built, the fine twigs are covered with leaves placed
//! in a golden-angle spiral (phyllotaxis), spaced so the tree gets the
//! requested leaf count (tens of thousands per tree). The leaves are returned
//! as records for the GPU foliage pipeline, in world space.

use crate::geometry::{self, MeshData};
use crate::scene::{FoliageLeaf, FoliageTree};
use glam::{Mat4, Quat, Vec3};
use std::f32::consts::TAU;

/// Small deterministic xorshift random generator.
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed.wrapping_mul(2654435761).wrapping_add(0x9e3779b9) | 1)
    }
    fn next(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x & 0x00ff_ffff) as f32 / 16_777_215.0
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

fn any_perp(d: Vec3) -> Vec3 {
    let a = if d.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    d.cross(a).normalize_or_zero()
}

/// One leaf-bearing branch (twig, shoot or twiglet): polyline points plus the
/// spiral start angle and a shade factor.
struct Chain {
    pts: Vec<Vec3>,
    az0: f32,
    shade: f32,
}

/// Point and tangent at fraction `t` (0..1) along a polyline.
fn sample(pts: &[Vec3], t: f32) -> (Vec3, Vec3) {
    let n = pts.len() - 1;
    let f = (t.clamp(0.0, 1.0) * n as f32).min(n as f32 - 0.001);
    let i = f.floor() as usize;
    let k = f - i as f32;
    let a = pts[i];
    let b = pts[i + 1];
    (a.lerp(b, k), (b - a).normalize_or_zero())
}

/// Grow one branch and all of its children.
#[allow(clippy::too_many_arguments)]
fn grow(
    mesh: &mut MeshData,
    chains: &mut Vec<Chain>,
    rng: &mut Rng,
    base: Vec3,
    mut dir: Vec3,
    len: f32,
    r0: f32,
    depth: u32,
    low: bool,
) -> (Vec3, Vec3) {
    const MAX_DEPTH: u32 = 5;
    let (segs, rad): (usize, usize) = if low {
        // Streamed meadow trees: fewer segments and sides, and no wood mesh
        // for twigs that are hidden inside the leaves.
        match depth {
            0 => (5, 7),
            1 => (3, 5),
            2 => (2, 4),
            _ => (1, 0),
        }
    } else {
        let segs = match depth {
            0 => 10,
            1 => 5,
            2 => 3,
            3 => 2,
            4 => 2,
            _ => 1,
        };
        let rad = match depth {
            0 => 12,
            1 => 9,
            2 => 7,
            _ => 6,
        };
        (segs, rad)
    };
    let r_end = match depth {
        0 => r0 * 0.52,
        1 => r0 * 0.42,
        2 => r0 * 0.42,
        _ => r0 * 0.42,
    };
    let bend = match depth {
        0 => 0.035,
        1 => 0.085,
        2 => 0.11,
        3 => 0.13,
        _ => 0.12,
    };
    let up_pull = match depth {
        0 => 0.045,
        1 => 0.040,
        2 => 0.022,
        3 => 0.008,
        4 => -0.008,
        _ => -0.02,
    };
    dir = dir.normalize_or_zero();
    if dir.length_squared() < 0.5 {
        dir = Vec3::Y;
    }
    let seg_len = len / segs as f32;
    let mut cur = base;
    let mut pts = Vec::with_capacity(segs + 1);
    pts.push(cur);
    for i in 0..segs {
        let side = any_perp(dir);
        let side2 = dir.cross(side);
        let axis = (side * rng.range(-1.0, 1.0) + side2 * rng.range(-1.0, 1.0)).normalize_or_zero();
        if axis.length_squared() > 0.5 {
            dir = Quat::from_axis_angle(axis, rng.range(-bend, bend)) * dir;
        }
        dir = (dir
            + Vec3::Y * up_pull
            + Vec3::new(rng.range(-0.02, 0.02), 0.0, rng.range(-0.02, 0.02)))
        .normalize_or_zero();
        let nxt = cur + dir * seg_len;
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let ra = r0 + (r_end - r0) * t0;
        let rb = r0 + (r_end - r0) * t1;
        if !(low && depth >= 3) {
            let cyl = geometry::new_cylinder(rb.max(0.003), ra.max(0.003), seg_len * 1.05, rad);
            let q = Quat::from_rotation_arc(Vec3::Y, dir);
            mesh.append_transformed(&cyl, Mat4::from_rotation_translation(q, (cur + nxt) * 0.5));
        }
        cur = nxt;
        pts.push(cur);
    }

    if depth >= 3 {
        chains.push(Chain {
            pts: pts.clone(),
            az0: rng.next() * TAU,
            shade: if depth == 3 { 0.6 } else { 0.85 },
        });
    }

    if depth >= MAX_DEPTH {
        return (cur, dir);
    }

    let base_yaw = rng.next() * TAU;
    match depth {
        0 => {
            // Trunk: limbs along the upper part, plus an apex leader.
            let n = 6usize;
            for k in 0..n {
                let t = (0.40 + 0.56 * (k as f32 / (n - 1) as f32) + rng.range(-0.03, 0.03))
                    .clamp(0.3, 0.98);
                let (p, bdir) = sample(&pts, t);
                let ra = r0 + (r_end - r0) * t;
                let yaw = base_yaw + k as f32 * 2.399963 + rng.range(-0.35, 0.35);
                let elev = rng.range(0.52, 0.92);
                let side = any_perp(bdir);
                let side2 = bdir.cross(side);
                let out = side * yaw.cos() + side2 * yaw.sin();
                let ldir = (bdir * elev.cos() + out * elev.sin()).normalize_or_zero();
                let llen = len * rng.range(0.60, 0.78) * (1.15 - 0.42 * t);
                grow(mesh, chains, rng, p, ldir, llen, (ra * 0.58).max(0.03), 1, low);
            }
            let tip = (dir
                + Vec3::new(rng.range(-0.18, 0.18), 0.16, rng.range(-0.18, 0.18)))
            .normalize_or_zero();
            grow(mesh, chains, rng, cur, tip, len * 0.55, (r_end * 0.85).max(0.028), 1, low);
        }
        1 => {
            // Limb: branches on the outer part, plus a continuing tip.
            let n = 3usize;
            for k in 0..n {
                let t = (0.32 + 0.62 * (k as f32 / (n - 1) as f32) + rng.range(-0.05, 0.05))
                    .clamp(0.15, 0.97);
                let (p, bdir) = sample(&pts, t);
                let ra = r0 + (r_end - r0) * t;
                let az = base_yaw + k as f32 * 2.6 + rng.range(-0.45, 0.45);
                let side = any_perp(bdir);
                let side2 = bdir.cross(side);
                let out = side * az.cos() + side2 * az.sin();
                let elev = rng.range(0.30, 0.75);
                let cdir = (bdir * elev.cos() + out * elev.sin() + Vec3::Y * 0.16).normalize_or_zero();
                let clen = len * rng.range(0.44, 0.60);
                grow(mesh, chains, rng, p, cdir, clen, (ra * 0.56).max(0.018), 2, low);
            }
            let tip = (dir + Vec3::Y * 0.08).normalize_or_zero();
            grow(mesh, chains, rng, cur, tip, len * 0.46, (r_end * 0.8).max(0.015), 2, low);
        }
        2 => {
            // Branch: twigs.
            let n = 3usize;
            for k in 0..n {
                let t = (0.26 + 0.70 * (k as f32 / (n - 1) as f32) + rng.range(-0.05, 0.05))
                    .clamp(0.12, 0.97);
                let (p, bdir) = sample(&pts, t);
                let ra = r0 + (r_end - r0) * t;
                let az = base_yaw + k as f32 * 2.5 + rng.range(-0.5, 0.5);
                let side = any_perp(bdir);
                let side2 = bdir.cross(side);
                let out = side * az.cos() + side2 * az.sin();
                let cdir = (bdir * 0.46 + out * 0.84 + Vec3::Y * 0.12).normalize_or_zero();
                let clen = len * rng.range(0.46, 0.64);
                grow(mesh, chains, rng, p, cdir, clen, (ra * 0.55).max(0.009), 3, low);
            }
            grow(mesh, chains, rng, cur, dir, len * 0.44, (r_end * 0.8).max(0.008), 3, low);
        }
        3 => {
            // Twig: shoots.
            let n = 3usize;
            for k in 0..n {
                let t = (0.20 + 0.74 * (k as f32 / (n - 1) as f32) + rng.range(-0.05, 0.05))
                    .clamp(0.10, 0.97);
                let (p, bdir) = sample(&pts, t);
                let ra = r0 + (r_end - r0) * t;
                let az = base_yaw + k as f32 * 2.7 + rng.range(-0.5, 0.5);
                let side = any_perp(bdir);
                let side2 = bdir.cross(side);
                let out = side * az.cos() + side2 * az.sin();
                let cdir = (bdir * 0.50 + out * 0.82 + Vec3::Y * 0.10).normalize_or_zero();
                let clen = len * rng.range(0.42, 0.60);
                grow(mesh, chains, rng, p, cdir, clen, (ra * 0.60).max(0.005), 4, low);
            }
            grow(mesh, chains, rng, cur, dir, len * 0.46, (r_end * 0.8).max(0.0045), 4, low);
        }
        _ => {
            // Shoot (depth 4): a couple of small sub-shoots and a tip.
            let n = 2usize;
            for k in 0..n {
                let t = 0.30 + 0.48 * k as f32 + rng.range(-0.05, 0.05);
                let (p, bdir) = sample(&pts, t.clamp(0.1, 0.95));
                let az = base_yaw + k as f32 * 2.9 + rng.range(-0.6, 0.6);
                let side = any_perp(bdir);
                let side2 = bdir.cross(side);
                let out = side * az.cos() + side2 * az.sin();
                let cdir = (bdir * 0.50 + out * 0.80 + Vec3::Y * 0.08).normalize_or_zero();
                let clen = len * rng.range(0.44, 0.58);
                grow(mesh, chains, rng, p, cdir, clen, (r0 * 0.62).max(0.004), depth + 1, low);
            }
            grow(mesh, chains, rng, cur, dir, len * 0.46, (r_end * 0.8).max(0.0035), depth + 1, low);
        }
    }
    (cur, dir)
}

fn place_leaves(
    chains: &[Chain],
    rng: &mut Rng,
    pos: Vec3,
    rot: Quat,
    target: usize,
    canopy_r: f32,
) -> FoliageTree {
    let mut total_len = 0.0f32;
    for c in chains {
        for w in c.pts.windows(2) {
            total_len += (w[1] - w[0]).length();
        }
    }
    let spacing = (total_len / target.max(1) as f32).max(0.012);
    let greens: [[f32; 4]; 6] = [
        [0.10, 0.27, 0.07, 1.0],
        [0.13, 0.32, 0.08, 1.0],
        [0.16, 0.38, 0.09, 1.0],
        [0.20, 0.43, 0.11, 1.0],
        [0.25, 0.49, 0.13, 1.0],
        [0.14, 0.34, 0.08, 1.0],
    ];
    let autumns: [[f32; 4]; 3] = [
        [0.82, 0.58, 0.14, 1.0],
        [0.80, 0.36, 0.12, 1.0],
        [0.72, 0.22, 0.10, 1.0],
    ];
    let mut leaves = Vec::with_capacity(target + 256);
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for c in chains {
        let mut carry = rng.next() * spacing;
        let mut leaf_i = 0u32;
        for w in c.pts.windows(2) {
            let a = w[0];
            let b = w[1];
            let seg = b - a;
            let sl = seg.length();
            if sl < 1e-5 {
                continue;
            }
            let tdir = seg / sl;
            let mut d = carry;
            while d < sl {
                let p = a + tdir * d;
                let az = c.az0 + leaf_i as f32 * 2.399963;
                leaf_i += 1;
                let side = any_perp(tdir);
                let side2 = tdir.cross(side);
                let out = side * az.cos() + side2 * az.sin();
                // Leaves fan out sideways, some tilted up, some drooping.
                let elev = rng.range(-0.22, 0.40);
                let ldir = (out * 0.92 + Vec3::Y * elev + tdir * 0.24).normalize_or_zero();
                let local_anchor = p + ldir * 0.022;
                let world_anchor = pos + rot * local_anchor;
                let dir = (rot * ldir).normalize_or_zero();
                let scale = rng.range(0.14, 0.26) * (0.92 + 0.16 * c.shade);
                let roll = rng.range(-1.1, 1.1);
                let tilt = rng.range(-0.55, 0.55);
                let lrot = Quat::from_rotation_arc(Vec3::Z, dir)
                    * Quat::from_rotation_z(roll)
                    * Quat::from_rotation_x(tilt);
                let rr = rng.next();
                let mut col = if rr < 0.028 {
                    autumns[(rng.next() * 3.0) as usize % 3]
                } else if rr < 0.075 {
                    [0.36, 0.52, 0.14, 1.0]
                } else {
                    greens[(rng.next() * 6.0) as usize % 6]
                };
                // Interior leaves sit in shade; outer crown leaves catch more light.
                let radial = ((p.x * p.x + p.z * p.z).sqrt() / canopy_r.max(0.5)).clamp(0.0, 1.0);
                let bright = (0.58 + 0.46 * radial) * rng.range(0.86, 1.14);
                for k in 0..3 {
                    col[k] = (col[k] * bright).clamp(0.0, 1.0);
                }
                let phase = rng.next() * TAU;
                leaves.push(FoliageLeaf {
                    anchor: world_anchor,
                    rot: lrot,
                    scale,
                    color: col,
                    phase,
                    alive: true,
                });
                mn = mn.min(world_anchor);
                mx = mx.max(world_anchor);
                d += spacing;
            }
            carry = d - sl;
        }
    }
    let pad = Vec3::splat(0.45);
    FoliageTree {
        leaves,
        aabb_min: mn - pad,
        aabb_max: mx + pad,
    }
}

/// Build one procedural tree: a wood mesh in tree-local space and a dense
/// canopy of leaves in world space (placed at `pos` with rotation `rot`).
/// `target_leaves` controls the leaf count (about that many are placed).
pub fn build_tree(
    seed: u32,
    trunk_h: f32,
    target_leaves: usize,
    pos: Vec3,
    rot: Quat,
) -> (MeshData, FoliageTree) {
    build_tree_impl(seed, trunk_h, target_leaves, pos, rot, false)
}

/// Low-poly tree for the streamed endless meadow: the same trunk, limbs,
/// leaf chains and canopy, but far fewer wood triangles (no twig meshes,
/// lower cylinder detail), so 18 streamed trees stay light for phone GPUs.
pub fn build_meadow_tree(
    seed: u32,
    trunk_h: f32,
    target_leaves: usize,
    pos: Vec3,
    rot: Quat,
) -> (MeshData, FoliageTree) {
    build_tree_impl(seed, trunk_h, target_leaves, pos, rot, true)
}

fn build_tree_impl(
    seed: u32,
    trunk_h: f32,
    target_leaves: usize,
    pos: Vec3,
    rot: Quat,
    low: bool,
) -> (MeshData, FoliageTree) {
    let mut rng = Rng::new(seed);
    let mut mesh = MeshData {
        positions: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        indices: Vec::new(),
    };
    let mut chains = Vec::with_capacity(1400);
    let r0 = (trunk_h * 0.085).max(0.16);

    // Root flare: short buttress roots around the base.
    for k in 0..if low { 0 } else { 5 } {
        let a = k as f32 / 5.0 * TAU + rng.range(-0.28, 0.28);
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let rdir = (out * 0.9 - Vec3::Y * 0.55).normalize_or_zero();
        let start = Vec3::new(out.x * r0 * 0.35, 0.22, out.z * r0 * 0.35);
        let rlen = rng.range(0.44, 0.66);
        let q = Quat::from_rotation_arc(Vec3::Y, rdir);
        let cyl = geometry::new_cylinder(0.035, 0.14, rlen, 7);
        mesh.append_transformed(&cyl, Mat4::from_rotation_translation(q, start + rdir * (rlen * 0.5)));
    }

    // Trunk with a slight lean; the recursion grows everything from here.
    let lean = Vec3::new(rng.range(-0.05, 0.05), 1.0, rng.range(-0.05, 0.05)).normalize_or_zero();
    grow(&mut mesh, &mut chains, &mut rng, Vec3::ZERO, lean, trunk_h, r0, 0, low);

    let foliage = place_leaves(&chains, &mut rng, pos, rot, target_leaves, trunk_h * 0.85);
    (mesh, foliage)
}
