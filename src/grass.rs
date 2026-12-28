//! Procedural grass field: millions of individual blades described by a grid
//! of cells. Every blade (position, size, yaw, lean, colour) is derived from
//! its index by a hash, so no per-blade data is stored in memory. The grass
//! shader (`shaders/grass.wgsl`) repeats the same hash, so what the GPU draws
//! and what the CPU picks under the finger are the same blades.
//!
//! Each blade can be yanked out of the field into a real physics object; a
//! bitset marks removed blades so the shader stops drawing them.

use glam::Vec3;
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug)]
pub struct GrassField {
    pub origin_x: f32,
    pub origin_z: f32,
    pub cells_x: u32,
    pub cells_z: u32,
    pub per_cell: u32,
    pub cell: f32,
    /// When true the blade hashes use world cell coordinates, so a moving
    /// window over an endless meadow keeps every blade at the same world spot.
    pub world_stable: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct GrassBlade {
    pub base: Vec3,
    pub height: f32,
    pub width: f32,
    pub yaw: f32,
    pub lean: f32,
    pub color: [f32; 4],
}

/// Same palette as in `shaders/grass.wgsl`.
pub const GRASS_COLORS: [[f32; 4]; 6] = [
    [0.11, 0.29, 0.07, 1.0],
    [0.14, 0.35, 0.08, 1.0],
    [0.18, 0.41, 0.10, 1.0],
    [0.22, 0.47, 0.12, 1.0],
    [0.27, 0.52, 0.14, 1.0],
    [0.15, 0.36, 0.09, 1.0],
];

/// Integer hash (must match `hash_u32` in `shaders/grass.wgsl`).
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Hash to 0..1 (must match `h01` in `shaders/grass.wgsl`).
pub fn h01(x: u32) -> f32 {
    (hash_u32(x) >> 8) as f32 / 16_777_216.0
}

impl GrassField {
    /// Cover the forest room floor: 320 x 320 cells of 4.8 cm, 16 blades each
    /// -> 1,638,400 individual blades.
    pub fn forest() -> Self {
        let cell = 0.048f32;
        let cells = 320u32;
        let half = cells as f32 * cell * 0.5;
        Self {
            origin_x: -half,
            origin_z: -half,
            cells_x: cells,
            cells_z: cells,
            per_cell: 16,
            cell,
            world_stable: false,
        }
    }

    /// Endless-meadow grass window: 160 x 160 cells of 25 cm with 16 blades
    /// each -> 409,600 visible blades around the camera, world-stable. The
    /// window covers 40 m so thick grass reaches far into the fog.
    pub fn infinite(center_x: f32, center_z: f32) -> Self {
        let cell = 0.25f32;
        let cells = 160u32;
        let half = cells as f32 * cell * 0.5;
        // Align the window origin to whole world cells.
        let ox = ((center_x - half) / cell).ceil() * cell;
        let oz = ((center_z - half) / cell).ceil() * cell;
        Self {
            origin_x: ox,
            origin_z: oz,
            cells_x: cells,
            cells_z: cells,
            per_cell: 16,
            cell,
            world_stable: true,
        }
    }

    /// Blade hash: `h01(s * mul + add)` for a fixed field, or a hash of the
    /// world cell + blade slot for a world-stable streaming window.
    pub fn hf(&self, s: u32, mul: u32, add: u32) -> f32 {
        if self.world_stable {
            let per = self.per_cell.max(1);
            let id = s / per;
            let k = s % per;
            let cx = id % self.cells_x.max(1);
            let cz = id / self.cells_x.max(1);
            let wx = ((self.origin_x / self.cell).round() as i64 + cx as i64) as i32 as u32;
            let wz = ((self.origin_z / self.cell).round() as i64 + cz as i64) as i32 as u32;
            let seed = wx
                .wrapping_mul(0x9E37_79B1)
                ^ wz.wrapping_mul(0x85EB_CA77)
                ^ k.wrapping_mul(0xC2B2_AE3D);
            h01(hash_u32(
                seed ^ mul.wrapping_mul(0x27D4_EB2F) ^ add.wrapping_mul(0x1656_67B1),
            ))
        } else {
            h01(s.wrapping_mul(mul).wrapping_add(add))
        }
    }

    pub fn blade_count(&self) -> u32 {
        self.cells_x * self.cells_z * self.per_cell
    }

    /// Describe one blade from its index. Mirrors the vertex shader.
    pub fn blade(&self, index: u32) -> Option<GrassBlade> {
        if index >= self.blade_count() {
            return None;
        }
        let per = self.per_cell;
        let id = index / per;
        let cx = id % self.cells_x;
        let cz = id / self.cells_x;
        let s = index;
        let jx = self.hf(s, 3, 1);
        let jz = self.hf(s, 5, 2);
        let base = Vec3::new(
            self.origin_x + (cx as f32 + jx) * self.cell,
            0.0,
            self.origin_z + (cz as f32 + jz) * self.cell,
        );
        let height = 0.07 + 0.26 * self.hf(s, 7, 3);
        let width = 0.008 + 0.012 * self.hf(s, 11, 4);
        let yaw = self.hf(s, 13, 5) * TAU;
        let lean = self.hf(s, 17, 6) * 2.0 - 1.0;
        let tone = self.hf(s, 19, 7);
        let ci = ((tone * 5.999) as usize).min(5);
        Some(GrassBlade {
            base,
            height,
            width,
            yaw,
            lean,
            color: GRASS_COLORS[ci],
        })
    }
}
