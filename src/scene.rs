//! Scene data model and editing helpers. Serialisable for project save/load.

use crate::geometry::{self, ImportedPart, MeshData};
use crate::grass::GrassField;
use crate::soft::Jiggle;
use crate::tree;
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const ROOM_HX: f32 = 3.0;
pub const ROOM_HZ: f32 = 3.0;
pub const ROOM_H: f32 = 3.2;
pub const WALL_T: f32 = 0.24;
/// Size of the big forest room (half extents on X/Z, wall height).
pub const FOREST_HX: f32 = 8.0;
pub const FOREST_HZ: f32 = 8.0;
pub const FOREST_H: f32 = 6.4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhysicsKind {
    None,
    Static,
    Dynamic,
    Jello,
    Parallax,
}

impl PhysicsKind {
    pub fn label(self) -> &'static str {
        match self {
            PhysicsKind::None => "None",
            PhysicsKind::Static => "Static",
            PhysicsKind::Dynamic => "Dynamic",
            PhysicsKind::Jello => "Jello",
            PhysicsKind::Parallax => "Parallax",
        }
    }
    pub fn all() -> [PhysicsKind; 5] {
        [
            PhysicsKind::None,
            PhysicsKind::Static,
            PhysicsKind::Dynamic,
            PhysicsKind::Jello,
            PhysicsKind::Parallax,
        ]
    }
    pub fn hint(self) -> &'static str {
        match self {
            PhysicsKind::None => "Visual only. No collider. Balls pass through.",
            PhysicsKind::Static => "Fixed collider. Balls and players bounce off it. Good for floors and walls.",
            PhysicsKind::Dynamic => "Rigid body. Falls, collides and can be grabbed and thrown.",
            PhysicsKind::Jello => "Wobbly soft look with a solid box collider. Tap it or hit it with a ball.",
            PhysicsKind::Parallax => "Distant proxy: shows the parallax shader beyond the switch distance. A hidden box collider still blocks balls.",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColliderKind {
    Auto,
    Box,
    Sphere,
    Convex,
    Trimesh,
}

impl ColliderKind {
    pub fn label(self) -> &'static str {
        match self {
            ColliderKind::Auto => "Auto",
            ColliderKind::Box => "Box",
            ColliderKind::Sphere => "Sphere",
            ColliderKind::Convex => "Convex Hull",
            ColliderKind::Trimesh => "Triangle Mesh (static)",
        }
    }
    pub fn all() -> [ColliderKind; 5] {
        [
            ColliderKind::Auto,
            ColliderKind::Box,
            ColliderKind::Sphere,
            ColliderKind::Convex,
            ColliderKind::Trimesh,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeformKind {
    None,
    Ball,
    Jelly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObjKind {
    Primitive,
    Imported,
    Section,
    Room,
    Ball,
    Jello,
}

impl ObjKind {
    pub fn badge(self) -> Option<&'static str> {
        match self {
            ObjKind::Imported => Some("import"),
            ObjKind::Section => Some("section"),
            ObjKind::Room => Some("room"),
            ObjKind::Ball => Some("ball"),
            ObjKind::Jello => Some("jello"),
            ObjKind::Primitive => None,
        }
    }
}

/// Procedural surface kit for the solid shader. Keeps the mobile renderer
/// texture-free: detail comes from a few lines of math in the fragment shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SurfaceKind {
    #[default]
    Flat,
    Plaster,
    Wood,
    Rug,
    Brass,
    Ceramic,
    Glow,
    Grass,
    Leaf,
    GrassBlade,
    Bark,
    Metal,
    Rock,
}

impl SurfaceKind {
    pub fn label(self) -> &'static str {
        match self {
            SurfaceKind::Flat => "Flat",
            SurfaceKind::Plaster => "Plaster",
            SurfaceKind::Wood => "Wood planks",
            SurfaceKind::Rug => "Rug weave",
            SurfaceKind::Brass => "Brushed brass",
            SurfaceKind::Ceramic => "Glossy ceramic",
            SurfaceKind::Glow => "Warm glow",
            SurfaceKind::Grass => "Grass ground",
            SurfaceKind::Leaf => "Leaf (veins)",
            SurfaceKind::GrassBlade => "Grass blade",
            SurfaceKind::Bark => "Tree bark",
            SurfaceKind::Metal => "Painted metal",
            SurfaceKind::Rock => "Mossy rock",
        }
    }
    pub fn all() -> [SurfaceKind; 13] {
        [
            SurfaceKind::Flat,
            SurfaceKind::Plaster,
            SurfaceKind::Wood,
            SurfaceKind::Rug,
            SurfaceKind::Brass,
            SurfaceKind::Ceramic,
            SurfaceKind::Glow,
            SurfaceKind::Grass,
            SurfaceKind::Leaf,
            SurfaceKind::GrassBlade,
            SurfaceKind::Bark,
            SurfaceKind::Metal,
            SurfaceKind::Rock,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParallaxMode {
    Surface,
    Interior,
    Frame,
}

impl ParallaxMode {
    pub fn label(self) -> &'static str {
        match self {
            ParallaxMode::Surface => "Surface (POM)",
            ParallaxMode::Interior => "Windows (rooms)",
            ParallaxMode::Frame => "Frame (moulding)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParallaxPattern {
    Brick,
    Cobble,
    Ripples,
    Tiles,
    Hex,
    Planks,
}

impl ParallaxPattern {
    pub fn label(self) -> &'static str {
        match self {
            ParallaxPattern::Brick => "Brick",
            ParallaxPattern::Cobble => "Cobble",
            ParallaxPattern::Ripples => "Ripples",
            ParallaxPattern::Tiles => "Tiles",
            ParallaxPattern::Hex => "Hex",
            ParallaxPattern::Planks => "Planks",
        }
    }
    pub fn all() -> [ParallaxPattern; 6] {
        [
            ParallaxPattern::Brick,
            ParallaxPattern::Cobble,
            ParallaxPattern::Ripples,
            ParallaxPattern::Tiles,
            ParallaxPattern::Hex,
            ParallaxPattern::Planks,
        ]
    }
    pub fn color_a(self) -> [f32; 4] {
        match self {
            ParallaxPattern::Brick => [0.44, 0.25, 0.19, 1.0],
            ParallaxPattern::Cobble => [0.42, 0.44, 0.48, 1.0],
            ParallaxPattern::Ripples => [0.20, 0.45, 0.62, 1.0],
            ParallaxPattern::Tiles => [0.70, 0.68, 0.62, 1.0],
            ParallaxPattern::Hex => [0.25, 0.48, 0.40, 1.0],
            ParallaxPattern::Planks => [0.55, 0.36, 0.20, 1.0],
        }
    }
    pub fn color_b(self) -> [f32; 4] {
        match self {
            ParallaxPattern::Brick => [0.21, 0.14, 0.12, 1.0],
            ParallaxPattern::Cobble => [0.20, 0.21, 0.24, 1.0],
            ParallaxPattern::Ripples => [0.05, 0.15, 0.28, 1.0],
            ParallaxPattern::Tiles => [0.25, 0.28, 0.32, 1.0],
            ParallaxPattern::Hex => [0.08, 0.18, 0.16, 1.0],
            ParallaxPattern::Planks => [0.22, 0.13, 0.07, 1.0],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParallaxSettings {
    pub mode: ParallaxMode,
    pub pattern: ParallaxPattern,
    pub depth: f32,
    pub tile: f32,
    pub steps: u32,
    pub rooms: f32,
    /// Distance in metres. Inside this radius the real material is shown.
    pub distance: f32,
}

impl Default for ParallaxSettings {
    fn default() -> Self {
        Self {
            mode: ParallaxMode::Surface,
            pattern: ParallaxPattern::Brick,
            depth: 0.38,
            tile: 0.85,
            steps: 24,
            rooms: 2.0,
            distance: 1.1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JelloSettings {
    pub stiffness: f32,
    pub damping: f32,
}

impl Default for JelloSettings {
    fn default() -> Self {
        Self {
            stiffness: 280.0,
            damping: 8.0,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Object {
    pub id: u32,
    pub name: String,
    pub kind: ObjKind,
    pub mesh: Arc<MeshData>,
    pub color: [f32; 4],
    pub color2: [f32; 4],
    pub pos: Vec3,
    pub rot: Quat,
    pub scale: Vec3,
    pub physics: PhysicsKind,
    pub collider: ColliderKind,
    pub deform: DeformKind,
    pub mass: f32,
    pub restitution: f32,
    pub friction: f32,
    #[serde(default)]
    pub surface: SurfaceKind,
    pub parallax: ParallaxSettings,
    pub jello: JelloSettings,
    pub visible: bool,
    /// Never casts a sun shadow (huge ground planes and sky helpers).
    #[serde(default)]
    pub no_shadow: bool,
    /// Leaf state: `anchored` is the design (a leaf on a stem), `attached` is
    /// the live state during a simulation (false once the leaf is yanked).
    #[serde(default)]
    pub foliage: Foliage,
    /// Spin speed around the local Z axis in rad/s (fan blades).
    #[serde(default)]
    pub spin: f32,
    /// Marks a wind source. `fan_power` is the outlet wind speed in m/s.
    #[serde(default)]
    pub fan: bool,
    #[serde(default)]
    pub fan_power: f32,
    /// Radius in metres of a warm point light emitted by this object (0 = none).
    #[serde(default)]
    pub light: f32,
    #[serde(skip)]
    pub jiggle: Jiggle,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Foliage {
    /// Design flag: this leaf hangs on a stem (a kinematic sway body).
    pub anchored: bool,
    pub anchor: Vec3,
    pub base_rot: Quat,
    pub phase: f32,
}

impl Default for Foliage {
    fn default() -> Self {
        Self {
            anchored: false,
            anchor: Vec3::ZERO,
            base_rot: Quat::IDENTITY,
            phase: 0.0,
        }
    }
}

impl Default for Object {
    fn default() -> Self {
        Self {
            id: 0,
            name: "Object".into(),
            kind: ObjKind::Primitive,
            mesh: Arc::new(geometry::new_box(0.5, 0.5, 0.5)),
            color: [0.7, 0.7, 0.72, 1.0],
            color2: [0.25, 0.25, 0.28, 1.0],
            pos: Vec3::ZERO,
            rot: Quat::IDENTITY,
            scale: Vec3::ONE,
            physics: PhysicsKind::Static,
            collider: ColliderKind::Auto,
            deform: DeformKind::None,
            mass: 1.0,
            restitution: 0.4,
            friction: 0.5,
            surface: SurfaceKind::Flat,
            parallax: ParallaxSettings::default(),
            jello: JelloSettings::default(),
            visible: true,
            no_shadow: false,
            foliage: Foliage::default(),
            spin: 0.0,
            fan: false,
            fan_power: 0.0,
            light: 0.0,
            jiggle: Jiggle::new(),
        }
    }
}

impl Object {
    pub fn model(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rot, self.pos)
    }

    pub fn scaled_half_extents(&self) -> Vec3 {
        let h = self.mesh.half_extents();
        (h * self.scale).abs()
    }

    /// Approximate world AABB (uses the rotated box extents).
    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let h = self.mesh.half_extents() * self.scale.abs();
        let m = Mat4::from_mat3(glam::Mat3::from_quat(self.rot));
        let ex = (m.x_axis.truncate().abs() * h.x
            + m.y_axis.truncate().abs() * h.y
            + m.z_axis.truncate().abs() * h.z);
        (self.pos - ex, self.pos + ex)
    }

    /// World radius of the bounding sphere (used for balls and picking).
    pub fn world_radius(&self) -> f32 {
        let h = self.mesh.half_extents() * self.scale.abs();
        h.length()
    }
}

/// One leaf in a GPU-animated canopy. Rendered through the foliage pipeline
/// (wind sway and rustle in the vertex shader) and yanked into a real physics
/// body when the player grabs it.
#[derive(Clone, Copy, Debug)]
pub struct FoliageLeaf {
    /// World position of the leaf centre (also the sway anchor).
    pub anchor: Vec3,
    /// Base orientation (leaf mesh +Z is the tip, +Y the normal).
    pub rot: Quat,
    /// Leaf length in metres (mesh is 1 m long).
    pub scale: f32,
    /// Base colour (sRGB-like, the shader linearises it).
    pub color: [f32; 4],
    /// Wind phase offset so leaves never move in lockstep.
    pub phase: f32,
    /// False once the leaf has been yanked off the tree.
    pub alive: bool,
}

/// Dense canopy of one tree. Leaves live in world space.
#[derive(Clone, Debug, Default)]
pub struct FoliageTree {
    pub leaves: Vec<FoliageLeaf>,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
}

/// One streamed tree of the endless meadow, with its cached branch mesh.
#[derive(Clone)]
pub struct InfiniteTree {
    pub mesh: Arc<MeshData>,
    pub pos: Vec3,
    pub rot: Quat,
    pub canopy: FoliageTree,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Scene {
    pub objects: Vec<Object>,
    pub next_id: u32,
    /// Dense GPU-animated leaf canopies (not saved in project files).
    #[serde(skip)]
    pub foliage: Arc<Vec<FoliageTree>>,
    /// Bumped whenever a leaf is yanked out, so the renderer re-uploads.
    #[serde(skip)]
    pub foliage_rev: u64,
    /// Mesh used for leaves that are yanked out into physics objects.
    #[serde(skip, default = "default_leaf_mesh")]
    pub leaf_mesh: Arc<MeshData>,
    /// Procedural grass field (millions of blades, not saved in projects).
    #[serde(skip)]
    pub grass: Option<Arc<GrassField>>,
    /// Bitset of yanked grass blades (1 = removed from the GPU field).
    #[serde(skip)]
    pub grass_removed: Arc<Vec<u32>>,
    /// Bumped whenever a blade is yanked.
    #[serde(skip)]
    pub grass_rev: u64,
    /// Mesh used for grass blades that are yanked out into physics objects.
    #[serde(skip, default = "default_blade_mesh")]
    pub blade_mesh: Arc<MeshData>,
    /// True for the endless procedural meadow (streamed around the camera).
    #[serde(skip)]
    pub infinite: bool,
    /// Cached tree chunks of the endless meadow keyed by (chunk_x, chunk_z).
    #[serde(skip)]
    pub infinite_chunks: Arc<std::collections::HashMap<(i32, i32), Vec<InfiniteTree>>>,
}

fn default_leaf_mesh() -> Arc<MeshData> {
    Arc::new(geometry::new_leaf(0.30, 0.18))
}

fn default_blade_mesh() -> Arc<MeshData> {
    Arc::new(geometry::new_grass_blade_mesh())
}

impl Scene {
    pub fn new_empty() -> Self {
        Self {
            objects: Vec::new(),
            next_id: 1,
            foliage: Arc::new(Vec::new()),
            foliage_rev: 0,
            leaf_mesh: default_leaf_mesh(),
            grass: None,
            grass_removed: Arc::new(Vec::new()),
            grass_rev: 0,
            blade_mesh: default_blade_mesh(),
            infinite: false,
            infinite_chunks: Arc::new(std::collections::HashMap::new()),
        }
    }

    /// Endless generated meadow: flat grass ground that follows the camera,
    /// a 102,400-blade grass window and deterministic trees streamed per
    /// 14 m chunk around the player. The editor streams chunks as you walk.
    pub fn infinite_world() -> Self {
        let mut s = Scene::new_empty();
        s.infinite = true;
        let mut ground = Object {
            name: "Meadow Ground".into(),
            mesh: Arc::new(geometry::new_box(600.0, 0.4, 600.0)),
            pos: Vec3::new(0.0, -0.2, 0.0),
            // Static box collider: dropped balls land and bounce on the meadow.
            physics: PhysicsKind::Static,
            collider: ColliderKind::Box,
            friction: 0.65,
            restitution: 0.35,
            surface: SurfaceKind::Grass,
            color: [0.20, 0.42, 0.14, 1.0],
            color2: [0.10, 0.24, 0.07, 1.0],
            no_shadow: true,
            ..Default::default()
        };
        ground.id = s.next_id;
        s.next_id += 1;
        s.objects.push(ground);
        let grass = GrassField::infinite(1.7, 4.7);
        let words = (grass.blade_count() as usize + 31) / 32;
        s.grass = Some(Arc::new(grass));
        s.grass_removed = Arc::new(vec![0u32; words]);
        s.grass_rev = 1;
        s
    }

    /// Stream the endless meadow around the camera: move the grass ground,
    /// rebase the 102,400-blade grass window, and load or drop 14 m tree chunks
    /// in a 3 x 3 block around `eye`. Everything is deterministic from the
    /// world cell / chunk coordinates, so the same spot always looks the same.
    pub fn stream_infinite(&mut self, eye: Vec3) {
        if !self.infinite {
            return;
        }
        const CHUNK: f32 = 14.0;
        const LEAVES: usize = 4400;
        let ih = |cx: i32, cz: i32, i: u32, salt: u32| -> u32 {
            (cx as u32).wrapping_mul(0x9E37_79B1)
                ^ (cz as u32).wrapping_mul(0x85EB_CA77)
                ^ i.wrapping_mul(0xC2B2_AE3D)
                ^ salt.wrapping_mul(0x27D4_EB2F)
        };
        let rnd = |cx: i32, cz: i32, i: u32, salt: u32| crate::grass::h01(ih(cx, cz, i, salt));
        // The 600 m ground slab only hops forward when the player is 180 m
        // from its center, so a resting ball keeps its floor under it.
        if let Some(g) = self.objects.iter_mut().find(|o| o.name == "Meadow Ground") {
            if (g.pos.x - eye.x).abs() > 180.0 || (g.pos.z - eye.z).abs() > 180.0 {
                g.pos.x = (eye.x / 160.0).round() * 160.0;
                g.pos.z = (eye.z / 160.0).round() * 160.0;
            }
        }
        // Grass window: rebase when the camera leaves the middle of the window.
        let rebase = match &self.grass {
            Some(g) => {
                let cx = g.origin_x + g.cells_x as f32 * g.cell * 0.5;
                let cz = g.origin_z + g.cells_z as f32 * g.cell * 0.5;
                (eye.x - cx).hypot(eye.z - cz) > 12.0
            }
            None => true,
        };
        if rebase {
            let grass = crate::grass::GrassField::infinite(eye.x, eye.z);
            let words = (grass.blade_count() as usize + 31) / 32;
            self.grass = Some(Arc::new(grass));
            self.grass_removed = Arc::new(vec![0u32; words]);
            self.grass_rev = self.grass_rev.wrapping_add(1);
        }
        // Tree chunks: 3 x 3 around the player's chunk, two trees in each.
        let ccx = (eye.x / CHUNK).floor() as i32;
        let ccz = (eye.z / CHUNK).floor() as i32;
        let mut desired: Vec<(i32, i32)> = Vec::with_capacity(9);
        for dz in -1..=1 {
            for dx in -1..=1 {
                desired.push((ccx + dx, ccz + dz));
            }
        }
        let need = {
            let map = &self.infinite_chunks;
            map.len() != desired.len() || desired.iter().any(|k| !map.contains_key(k))
        };
        if !need {
            return;
        }
        {
            let map = Arc::make_mut(&mut self.infinite_chunks);
            map.retain(|k, _| desired.contains(k));
            for &(cx, cz) in &desired {
                if map.contains_key(&(cx, cz)) {
                    continue;
                }
                let mut trees = Vec::with_capacity(2);
                for i in 0..2u32 {
                    let x = cx as f32 * CHUNK
                        + (0.15 + 0.45 * i as f32 + 0.35 * rnd(cx, cz, i, 1)) * CHUNK;
                    let z = cz as f32 * CHUNK + (0.15 + 0.7 * rnd(cx, cz, i, 2)) * CHUNK;
                    let pos = Vec3::new(x, 0.0, z);
                    let trunk_h = 2.7 + 0.9 * rnd(cx, cz, i, 3);
                    let rot = Quat::from_rotation_y(rnd(cx, cz, i, 4) * std::f32::consts::TAU);
                    let seed = ih(cx, cz, i, 99).max(1);
                    let (mesh, canopy) =
                        crate::tree::build_meadow_tree(seed, trunk_h, LEAVES, pos, rot);
                    trees.push(InfiniteTree {
                        mesh: Arc::new(mesh),
                        pos,
                        rot,
                        canopy,
                    });
                }
                map.insert((cx, cz), trees);
            }
        }
        self.objects.retain(|o| o.name != "Tree");
        let mut fol: Vec<FoliageTree> = Vec::new();
        let mut next_id = self.next_id;
        for &(cx, cz) in &desired {
            if let Some(trees) = self.infinite_chunks.get(&(cx, cz)) {
                for t in trees {
                    let o = Object {
                        id: next_id,
                        name: "Tree".into(),
                        mesh: t.mesh.clone(),
                        kind: ObjKind::Primitive,
                        pos: t.pos,
                        rot: t.rot,
                        physics: PhysicsKind::None,
                        color: [0.38, 0.27, 0.18, 1.0],
                        color2: [0.18, 0.12, 0.08, 1.0],
                        surface: SurfaceKind::Bark,
                        ..Default::default()
                    };
                    next_id += 1;
                    self.objects.push(o);
                    fol.push(t.canopy.clone());
                }
            }
        }
        self.next_id = next_id;
        self.foliage = Arc::new(fol);
        self.foliage_rev = self.foliage_rev.wrapping_add(1);
    }

    /// Total blades in the procedural grass field (0 when there is none).
    pub fn grass_total(&self) -> u32 {
        self.grass.as_ref().map(|g| g.blade_count()).unwrap_or(0)
    }

    /// True when the blade at `index` has been yanked out of the field.
    pub fn blade_removed(&self, index: u32) -> bool {
        let w = (index / 32) as usize;
        self.grass_removed
            .get(w)
            .map(|v| (v >> (index % 32)) & 1 != 0)
            .unwrap_or(false)
    }

    /// Blades still standing (field size minus yanked blades).
    pub fn grass_blade_count(&self) -> usize {
        let total = self.grass_total() as usize;
        let removed: usize = self.grass_removed.iter().map(|w| w.count_ones() as usize).sum();
        total.saturating_sub(removed)
    }

    /// Yank one blade from the grass field into its own dynamic physics body.
    pub fn yank_blade(&mut self, index: u32) -> Option<u32> {
        let field = (*self.grass.clone()?);
        let b = field.blade(index)?;
        let w = (index / 32) as usize;
        let bit = 1u32 << (index % 32);
        let words = Arc::make_mut(&mut self.grass_removed);
        if words.len() <= w {
            words.resize(w + 1, 0);
        }
        if words[w] & bit != 0 {
            return None;
        }
        words[w] |= bit;
        self.grass_rev = self.grass_rev.wrapping_add(1);
        let name = self.unique_name("Grass Blade");
        let rot = Quat::from_rotation_y(b.yaw) * Quat::from_rotation_x(b.lean * 0.45);
        let obj = Object {
            name,
            mesh: self.blade_mesh.clone(),
            kind: ObjKind::Primitive,
            pos: b.base + Vec3::Y * (b.height * 0.5),
            rot,
            scale: Vec3::splat(b.height),
            physics: PhysicsKind::Dynamic,
            collider: ColliderKind::Box,
            deform: DeformKind::None,
            mass: 0.004,
            restitution: 0.02,
            friction: 0.6,
            color: b.color,
            color2: [0.08, 0.14, 0.04, 1.0],
            surface: SurfaceKind::GrassBlade,
            ..Default::default()
        };
        Some(self.add(obj))
    }

    /// Number of leaves still hanging in all canopies.
    pub fn foliage_leaf_count(&self) -> usize {
        self.foliage
            .iter()
            .map(|t| t.leaves.iter().filter(|l| l.alive).count())
            .sum()
    }

    /// Find the nearest live canopy leaf to a picking ray. Returns
    /// (tree index, leaf index, leaf position).
    pub fn pick_foliage(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<(usize, usize, Vec3)> {
        let mut best: Option<(usize, usize, f32, Vec3)> = None;
        for (ti, tree) in self.foliage.iter().enumerate() {
            // Quick reject: the ray must pass near the canopy box.
            let c = (tree.aabb_min + tree.aabb_max) * 0.5;
            let r = (tree.aabb_max - tree.aabb_min).length() * 0.5;
            let vc = c - origin;
            let tc = vc.dot(dir);
            let dc = (vc - dir * tc).length();
            if dc > r + 0.5 && tc > 0.0 {
                continue;
            }
            if vc.length() - r > max_dist {
                continue;
            }
            for (li, leaf) in tree.leaves.iter().enumerate() {
                if !leaf.alive {
                    continue;
                }
                let v = leaf.anchor - origin;
                let t = v.dot(dir);
                if t < 0.05 || t > max_dist {
                    continue;
                }
                let d = (v - dir * t).length();
                let reach = 0.12 + 0.45 * leaf.scale;
                if d < reach {
                    let score = d + t * 0.04;
                    if best.map(|b| score < b.2).unwrap_or(true) {
                        best = Some((ti, li, score, leaf.anchor));
                    }
                }
            }
        }
        best.map(|(ti, li, _, p)| (ti, li, p))
    }

    /// Yank a live canopy leaf off its tree. The leaf leaves the GPU canopy and
    /// becomes a free, physics-driven leaf object at the same spot. Returns the
    /// new object id.
    pub fn yank_leaf(&mut self, tree: usize, leaf: usize) -> Option<u32> {
        let trees = Arc::make_mut(&mut self.foliage);
        let l = trees.get_mut(tree)?.leaves.get_mut(leaf)?;
        if !l.alive {
            return None;
        }
        l.alive = false;
        let anchor = l.anchor;
        let rot = l.rot;
        let color = l.color;
        let phase = l.phase;
        let scale = l.scale;
        self.foliage_rev = self.foliage_rev.wrapping_add(1);
        let name = self.unique_name("Leaf");
        // The physics leaf mesh is 0.30 m long; scale it to the canopy leaf size.
        let obj = Object {
            name,
            mesh: self.leaf_mesh.clone(),
            kind: ObjKind::Primitive,
            pos: anchor,
            rot,
            scale: Vec3::splat(scale / 0.30),
            physics: PhysicsKind::Dynamic,
            collider: ColliderKind::Box,
            deform: DeformKind::None,
            mass: 0.012,
            restitution: 0.05,
            friction: 0.55,
            color,
            color2: [0.10, 0.16, 0.05, 1.0],
            surface: SurfaceKind::Leaf,
            foliage: Foliage {
                anchored: false,
                anchor,
                base_rot: rot,
                phase,
            },
            ..Default::default()
        };
        Some(self.add(obj))
    }

    pub fn add(&mut self, mut obj: Object) -> u32 {
        obj.id = self.next_id;
        self.next_id += 1;
        let id = obj.id;
        self.objects.push(obj);
        id
    }

    pub fn remove(&mut self, id: u32) {
        self.objects.retain(|o| o.id != id);
    }

    pub fn find(&self, id: u32) -> Option<&Object> {
        self.objects.iter().find(|o| o.id == id)
    }

    pub fn find_mut(&mut self, id: u32) -> Option<&mut Object> {
        self.objects.iter_mut().find(|o| o.id == id)
    }

    pub fn index_of(&self, id: u32) -> Option<usize> {
        self.objects.iter().position(|o| o.id == id)
    }

    pub fn unique_name(&self, base: &str) -> String {
        if !self.objects.iter().any(|o| o.name == base) {
            return base.to_string();
        }
        for i in 1..10000 {
            let n = format!("{base}.{i:03}");
            if !self.objects.iter().any(|o| o.name == n) {
                return n;
            }
        }
        base.to_string()
    }

    /// Add a parallax-mode frame behind a panel (same switch distance as the
    /// panel, so frame and picture always use the same renderer).
    #[allow(clippy::too_many_arguments)]
    fn parallax_frame(
        s: &mut Scene,
        name: &str,
        mesh: MeshData,
        pos: Vec3,
        color: [f32; 4],
        color2: [f32; 4],
        surface: SurfaceKind,
        rot: Quat,
    ) -> u32 {
        let o = Object {
            name: s.unique_name(name),
            mesh: Arc::new(mesh),
            kind: ObjKind::Primitive,
            pos,
            rot,
            physics: PhysicsKind::Parallax,
            collider: ColliderKind::Box,
            color,
            color2,
            surface,
            parallax: ParallaxSettings {
                mode: ParallaxMode::Frame,
                pattern: ParallaxPattern::Planks,
                depth: 0.06,
                tile: 1.0,
                steps: 20,
                rooms: 1.0,
                distance: 1.1,
            },
            ..Default::default()
        };
        s.add(o)
    }

    /// Fill a floor tray with layers of small dynamic balls in a hex grid.
    /// All balls share one mesh, so the renderer draws them in one instanced
    /// call and the physics only needs cheap sphere colliders.
    #[allow(clippy::too_many_arguments)]
    fn add_pit_balls(
        s: &mut Scene,
        mesh: &Arc<MeshData>,
        x0: f32,
        x1: f32,
        z0: f32,
        z1: f32,
        r: f32,
        layers: usize,
        palette: &[[f32; 4]],
    ) -> usize {
        let spacing = r * 2.0 + 0.004;
        let mut count = 0usize;
        for layer in 0..layers {
            let off_x = if layer % 2 == 0 { 0.0 } else { spacing * 0.5 };
            let off_z = if layer % 3 == 0 { 0.0 } else { spacing * 0.35 };
            let y = r + 0.004 + layer as f32 * (spacing * 0.866 + 0.002);
            let mut iz = 0i32;
            let mut z = z0 + r + 0.004 + off_z;
            while z <= z1 - r - 0.004 {
                let mut ix = 0i32;
                let mut x = x0 + r + 0.004 + off_x;
                while x <= x1 - r - 0.004 {
                    let h = ix.wrapping_mul(73856093) ^ iz.wrapping_mul(19349663)
                        ^ ((layer as i32 + 1).wrapping_mul(83492791));
                    let jx = (((h & 0xff) as f32) / 255.0 - 0.5) * 0.005;
                    let jz = ((((h >> 8) & 0xff) as f32) / 255.0 - 0.5) * 0.005;
                    let color = palette[(ix as usize + iz as usize * 3 + layer * 2) % palette.len()];
                    let o = Object {
                        name: s.unique_name("Pit Ball"),
                        kind: ObjKind::Primitive,
                        mesh: mesh.clone(),
                        pos: Vec3::new(x + jx, y, z + jz),
                        rot: Quat::IDENTITY,
                        physics: PhysicsKind::Dynamic,
                        collider: ColliderKind::Sphere,
                        color,
                        color2: [0.08, 0.08, 0.10, 1.0],
                        surface: SurfaceKind::Ceramic,
                        mass: 0.06,
                        restitution: 0.25,
                        friction: 0.45,
                        ..Default::default()
                    };
                    s.add(o);
                    count += 1;
                    ix += 1;
                    x += spacing;
                }
                iz += 1;
                z += spacing;
            }
        }
        count
    }

    /// The box-room demo scene: a decorated box room with framed parallax
    /// panels, a glowing pendant lamp, a console table, plus hundreds of
    /// simulated objects (two ball pits, a block pyramid, crates, jello, ball).
    pub fn bounce_room() -> Self {
        #[allow(clippy::too_many_arguments)]
        fn decor(
            s: &mut Scene,
            name: &str,
            mesh: MeshData,
            pos: Vec3,
            color: [f32; 4],
            color2: [f32; 4],
            surface: SurfaceKind,
            rot: Quat,
        ) -> u32 {
            let o = Object {
                name: s.unique_name(name),
                mesh: Arc::new(mesh),
                kind: ObjKind::Primitive,
                pos,
                rot,
                physics: PhysicsKind::None,
                color,
                color2,
                surface,
                ..Default::default()
            };
            s.add(o)
        }
        // Wooden tray walls: solid colliders so the balls stay inside.
        fn tray_wall(
            s: &mut Scene,
            name: &str,
            mesh: MeshData,
            pos: Vec3,
            color: [f32; 4],
            color2: [f32; 4],
        ) -> u32 {
            let o = Object {
                name: s.unique_name(name),
                mesh: Arc::new(mesh),
                kind: ObjKind::Primitive,
                pos,
                physics: PhysicsKind::Static,
                collider: ColliderKind::Box,
                color,
                color2,
                surface: SurfaceKind::Wood,
                ..Default::default()
            };
            s.add(o)
        }
        let wall_z = -ROOM_HZ;
        let mut s = Scene::new_empty();
        s.add_room(Vec3::ZERO);

        // ---- Room dressing (visual only, no colliders) ---------------------
        let walnut = [0.30, 0.18, 0.10, 1.0];
        let dark_walnut = [0.20, 0.12, 0.07, 1.0];
        // Kilim rug in the middle of the floor (red field, gold motifs).
        decor(
            &mut s,
            "Rug",
            geometry::new_box(2.75, 0.012, 1.95),
            Vec3::new(0.05, 0.006, 0.55),
            [0.44, 0.13, 0.12, 1.0],
            [0.82, 0.62, 0.36, 1.0],
            SurfaceKind::Rug,
            Quat::IDENTITY,
        );
        // Skirting boards along all four walls.
        decor(&mut s, "Skirting Back", geometry::new_box(5.74, 0.13, 0.04), Vec3::new(0.0, 0.065, wall_z + 0.02), walnut, walnut, SurfaceKind::Wood, Quat::IDENTITY);
        decor(&mut s, "Skirting Front", geometry::new_box(5.74, 0.13, 0.04), Vec3::new(0.0, 0.065, -wall_z - 0.02), walnut, walnut, SurfaceKind::Wood, Quat::IDENTITY);
        decor(&mut s, "Skirting Left", geometry::new_box(0.04, 0.13, 5.74), Vec3::new(-ROOM_HX + 0.02, 0.065, 0.0), walnut, walnut, SurfaceKind::Wood, Quat::IDENTITY);
        decor(&mut s, "Skirting Right", geometry::new_box(0.04, 0.13, 5.74), Vec3::new(ROOM_HX - 0.02, 0.065, 0.0), walnut, walnut, SurfaceKind::Wood, Quat::IDENTITY);

        // Framed brick POM panel on the back wall (parallax brass frame).
        Scene::parallax_frame(&mut s, "Brick Frame", geometry::new_box(2.08, 1.68, 0.05), Vec3::new(-1.05, 1.5, wall_z + 0.035), [0.88, 0.68, 0.34, 1.0], [0.34, 0.22, 0.09, 1.0], SurfaceKind::Brass, Quat::IDENTITY);
        s.add_parallax_panel(
            Vec3::new(-1.05, 1.5, wall_z + 0.075),
            0.0,
            ParallaxMode::Surface,
            ParallaxPattern::Brick,
            1.9,
            1.5,
        );

        // Interior-mapping window panel on the back wall (parallax walnut frame).
        Scene::parallax_frame(&mut s, "Window Frame", geometry::new_box(1.70, 1.70, 0.05), Vec3::new(1.0, 1.5, wall_z + 0.035), [0.54, 0.33, 0.17, 1.0], [0.24, 0.13, 0.07, 1.0], SurfaceKind::Wood, Quat::IDENTITY);
        let mut win = Object {
            name: "Window Parallax".into(),
            mesh: Arc::new(geometry::new_box(1.5, 1.5, 0.12)),
            pos: Vec3::new(1.0, 1.5, wall_z + 0.075),
            kind: ObjKind::Primitive,
            physics: PhysicsKind::Parallax,
            color: [0.55, 0.6, 0.68, 1.0],
            color2: [0.18, 0.2, 0.26, 1.0],
            parallax: ParallaxSettings {
                mode: ParallaxMode::Interior,
                pattern: ParallaxPattern::Tiles,
                depth: 0.6,
                tile: 1.0,
                steps: 16,
                rooms: 2.0,
                distance: 1.1,
            },
            ..Default::default()
        };
        win.name = s.unique_name("Window Parallax");
        s.add(win);

        // Hex-tile POM panel as framed wall art on the left wall.
        Scene::parallax_frame(&mut s, "Hex Frame", geometry::new_box(1.86, 1.41, 0.05), Vec3::new(-ROOM_HX + 0.035, 1.65, -0.55), [0.54, 0.33, 0.17, 1.0], [0.24, 0.13, 0.07, 1.0], SurfaceKind::Wood, Quat::from_rotation_y(std::f32::consts::FRAC_PI_2));
        s.add_parallax_panel(
            Vec3::new(-ROOM_HX + 0.075, 1.65, -0.55),
            std::f32::consts::FRAC_PI_2,
            ParallaxMode::Surface,
            ParallaxPattern::Hex,
            1.7,
            1.25,
        );

        // Cobble POM panel as framed wall art on the right wall.
        let neg_half = -std::f32::consts::FRAC_PI_2;
        Scene::parallax_frame(&mut s, "Cobble Frame", geometry::new_box(1.30, 1.60, 0.05), Vec3::new(ROOM_HX - 0.035, 1.65, -1.35), [0.54, 0.33, 0.17, 1.0], [0.24, 0.13, 0.07, 1.0], SurfaceKind::Wood, Quat::from_rotation_y(neg_half));
        s.add_parallax_panel(
            Vec3::new(ROOM_HX - 0.075, 1.65, -1.35),
            neg_half,
            ParallaxMode::Surface,
            ParallaxPattern::Cobble,
            1.14,
            1.44,
        );

        // Console table under the window, with a glossy vase and a book stack.
        decor(&mut s, "Console Top", geometry::new_box(1.52, 0.055, 0.44), Vec3::new(1.0, 0.802, -2.68), [0.40, 0.25, 0.14, 1.0], walnut, SurfaceKind::Wood, Quat::IDENTITY);
        decor(&mut s, "Console Apron", geometry::new_box(1.40, 0.08, 0.36), Vec3::new(1.0, 0.735, -2.68), dark_walnut, dark_walnut, SurfaceKind::Wood, Quat::IDENTITY);
        for (lx, lz) in [(0.33, -2.86), (1.67, -2.86), (0.33, -2.50), (1.67, -2.50)] {
            decor(&mut s, "Console Leg", geometry::new_box(0.058, 0.73, 0.058), Vec3::new(lx, 0.365, lz), walnut, dark_walnut, SurfaceKind::Wood, Quat::IDENTITY);
        }
        decor(&mut s, "Vase", geometry::new_cylinder(0.050, 0.088, 0.32, 20), Vec3::new(0.43, 0.99, -2.70), [0.12, 0.50, 0.56, 1.0], [0.05, 0.20, 0.24, 1.0], SurfaceKind::Ceramic, Quat::IDENTITY);
        decor(&mut s, "Book Red", geometry::new_box(0.32, 0.042, 0.22), Vec3::new(1.44, 0.851, -2.69), [0.66, 0.16, 0.12, 1.0], [0.2, 0.05, 0.04, 1.0], SurfaceKind::Flat, Quat::from_rotation_y(0.14));
        decor(&mut s, "Book Cream", geometry::new_box(0.28, 0.036, 0.20), Vec3::new(1.43, 0.890, -2.69), [0.86, 0.80, 0.64, 1.0], [0.3, 0.26, 0.18, 1.0], SurfaceKind::Flat, Quat::from_rotation_y(-0.10));
        decor(&mut s, "Book Navy", geometry::new_box(0.25, 0.036, 0.18), Vec3::new(1.45, 0.926, -2.69), [0.14, 0.22, 0.46, 1.0], [0.04, 0.07, 0.16, 1.0], SurfaceKind::Flat, Quat::from_rotation_y(0.24));

        // Pendant lamp: a dark cord and a warm glowing shade.
        decor(&mut s, "Lamp Cord", geometry::new_cylinder(0.012, 0.012, 0.40, 10), Vec3::new(-0.10, ROOM_H - 0.20, 0.0), [0.07, 0.07, 0.08, 1.0], [0.02, 0.02, 0.02, 1.0], SurfaceKind::Flat, Quat::IDENTITY);
        decor(&mut s, "Lamp Shade", geometry::new_cylinder(0.075, 0.235, 0.22, 24), Vec3::new(-0.10, ROOM_H - 0.50, 0.0), [1.0, 0.80, 0.52, 1.0], [0.4, 0.25, 0.12, 1.0], SurfaceKind::Glow, Quat::IDENTITY);

        // ---- Interactive objects -------------------------------------------
        s.add_jello(Vec3::new(1.25, 0.375, 0.95), 0.75);
        // Dynamic crate (glazed teal).
        let mut crate_obj = Object {
            name: "Crate".into(),
            mesh: Arc::new(geometry::new_box(0.62, 0.62, 0.62)),
            pos: Vec3::new(-1.35, 0.31, 1.05),
            kind: ObjKind::Primitive,
            physics: PhysicsKind::Dynamic,
            color: [0.16, 0.50, 0.60, 1.0],
            color2: [0.05, 0.16, 0.20, 1.0],
            restitution: 0.35,
            friction: 0.6,
            mass: 2.0,
            surface: SurfaceKind::Ceramic,
            ..Default::default()
        };
        crate_obj.name = s.unique_name("Crate");
        s.add(crate_obj);
        // Small terracotta crate beside it.
        let mut crate2 = Object {
            name: "Crate Small".into(),
            mesh: Arc::new(geometry::new_box(0.46, 0.46, 0.46)),
            pos: Vec3::new(-1.86, 0.23, 1.42),
            kind: ObjKind::Primitive,
            physics: PhysicsKind::Dynamic,
            color: [0.78, 0.40, 0.20, 1.0],
            color2: [0.25, 0.10, 0.05, 1.0],
            rot: Quat::from_rotation_y(0.35),
            restitution: 0.3,
            friction: 0.65,
            mass: 1.2,
            ..Default::default()
        };
        crate2.name = s.unique_name("Crate Small");
        s.add(crate2);
        // ---- Mass simulation: ball pits + block pyramid -------------------
        // Two wooden trays full of glossy balls (hundreds of bodies, but only
        // one mesh and one instanced draw call for all of them).
        let tray_wood = [0.38, 0.23, 0.12, 1.0];
        let tray_dark = [0.22, 0.13, 0.07, 1.0];
        // Right tray.
        tray_wall(&mut s, "Pit Tray L", geometry::new_box(0.06, 0.34, 1.46), Vec3::new(2.04, 0.17, -0.11), tray_wood, tray_dark);
        tray_wall(&mut s, "Pit Tray R", geometry::new_box(0.06, 0.34, 1.46), Vec3::new(2.90, 0.17, -0.11), tray_wood, tray_dark);
        tray_wall(&mut s, "Pit Tray B", geometry::new_box(0.92, 0.34, 0.06), Vec3::new(2.47, 0.17, -0.81), tray_wood, tray_dark);
        tray_wall(&mut s, "Pit Tray F", geometry::new_box(0.92, 0.34, 0.06), Vec3::new(2.47, 0.17, 0.59), tray_wood, tray_dark);
        // Left tray.
        tray_wall(&mut s, "Pit Tray L2", geometry::new_box(0.06, 0.34, 1.46), Vec3::new(-2.89, 0.17, 0.02), tray_wood, tray_dark);
        tray_wall(&mut s, "Pit Tray R2", geometry::new_box(0.06, 0.34, 1.46), Vec3::new(-2.17, 0.17, 0.02), tray_wood, tray_dark);
        tray_wall(&mut s, "Pit Tray B2", geometry::new_box(0.78, 0.34, 0.06), Vec3::new(-2.53, 0.17, -0.68), tray_wood, tray_dark);
        tray_wall(&mut s, "Pit Tray F2", geometry::new_box(0.78, 0.34, 0.06), Vec3::new(-2.53, 0.17, 0.72), tray_wood, tray_dark);
        let pit_mesh = Arc::new(geometry::new_sphere(0.07, 14, 9));
        let palette: [[f32; 4]; 8] = [
            [0.10, 0.55, 0.62, 1.0],
            [0.90, 0.32, 0.24, 1.0],
            [0.92, 0.70, 0.26, 1.0],
            [0.90, 0.84, 0.70, 1.0],
            [0.14, 0.24, 0.52, 1.0],
            [0.24, 0.62, 0.38, 1.0],
            [0.88, 0.42, 0.58, 1.0],
            [0.92, 0.92, 0.90, 1.0],
        ];
        Scene::add_pit_balls(&mut s, &pit_mesh, 2.07, 2.87, -0.78, 0.56, 0.07, 3, &palette);
        Scene::add_pit_balls(&mut s, &pit_mesh, -2.86, -2.20, -0.62, 0.66, 0.07, 3, &palette);

        // Painted block pyramid in front of the window (shared cube mesh).
        let block_mesh = Arc::new(geometry::new_box(0.13, 0.13, 0.13));
        let block_cols: [[f32; 4]; 6] = [
            [0.14, 0.52, 0.60, 1.0],
            [0.90, 0.86, 0.72, 1.0],
            [0.86, 0.34, 0.24, 1.0],
            [0.92, 0.70, 0.26, 1.0],
            [0.16, 0.26, 0.54, 1.0],
            [0.30, 0.62, 0.40, 1.0],
        ];
        for level in 0..7usize {
            let n = 7 - level;
            for i in 0..n {
                let x = 0.95 + (i as f32 - (n as f32 - 1.0) * 0.5) * 0.134;
                let y = 0.065 + level as f32 * 0.132;
                let c = block_cols[(i + level * 2) % block_cols.len()];
                let o = Object {
                    name: s.unique_name("Build Block"),
                    kind: ObjKind::Primitive,
                    mesh: block_mesh.clone(),
                    pos: Vec3::new(x, y, -2.06),
                    rot: Quat::IDENTITY,
                    physics: PhysicsKind::Dynamic,
                    collider: ColliderKind::Box,
                    color: c,
                    color2: [0.1, 0.1, 0.1, 1.0],
                    surface: SurfaceKind::Flat,
                    mass: 0.12,
                    friction: 0.75,
                    restitution: 0.05,
                    ..Default::default()
                };
                s.add(o);
            }
        }

        // Rubber ball: the hero of the bounce test.
        s.add_ball(Vec3::new(0.05, 2.05, 0.55));
        // The pendant lamp also lights the room with a real point light.
        for o in &mut s.objects {
            if o.surface == SurfaceKind::Glow && o.name.to_lowercase().contains("lamp") {
                o.light = 5.5;
            }
        }
        s
    }

    /// The showcase scene: a small forest inside a big room. A lamp post
    /// stands in the grass at the centre, every tree leaf is its own simulated
    /// body, and a big fan blows a gentle wind across the room.
    pub fn forest_room() -> Self {
        let hx = FOREST_HX;
        let hz = FOREST_HZ;
        let h = FOREST_H;
        let mut s = Scene::new_empty();
        s.add_room_sized(
            Vec3::ZERO,
            hx,
            hz,
            h,
            ([0.20, 0.42, 0.14, 1.0], SurfaceKind::Grass),
            ([0.42, 0.48, 0.44, 1.0], SurfaceKind::Plaster),
            ([0.36, 0.42, 0.39, 1.0], SurfaceKind::Plaster),
            ([0.86, 0.86, 0.82, 1.0], SurfaceKind::Plaster),
        );

        let mut rnd = 0x9e3779b9u32;
        let mut next = || {
            rnd ^= rnd << 13;
            rnd ^= rnd >> 17;
            rnd ^= rnd << 5;
            (rnd & 0xffffff) as f32 / 16777215.0
        };

        // ---- Lamp post in the middle of the grass --------------------------
        let iron = [0.10, 0.11, 0.13, 1.0];
        let lamp_part = |s: &mut Scene,
                             name: &str,
                             mesh: MeshData,
                             pos: Vec3,
                             color: [f32; 4],
                             surface: SurfaceKind,
                             physics: PhysicsKind|
         -> u32 {
            let o = Object {
                name: s.unique_name(name),
                mesh: Arc::new(mesh),
                kind: ObjKind::Primitive,
                pos,
                physics,
                collider: ColliderKind::Box,
                color,
                color2: [0.03, 0.03, 0.04, 1.0],
                surface,
                ..Default::default()
            };
            s.add(o)
        };
        lamp_part(&mut s, "Lamp Base", geometry::new_cylinder(0.26, 0.34, 0.22, 18), Vec3::new(0.0, 0.11, 0.0), iron, SurfaceKind::Flat, PhysicsKind::Static);
        lamp_part(&mut s, "Lamp Step", geometry::new_cylinder(0.15, 0.22, 0.18, 16), Vec3::new(0.0, 0.31, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        lamp_part(&mut s, "Lamp Pole", geometry::new_cylinder(0.050, 0.085, 3.05, 14), Vec3::new(0.0, 1.925, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        lamp_part(&mut s, "Lamp Collar Low", geometry::new_cylinder(0.10, 0.10, 0.07, 14), Vec3::new(0.0, 1.25, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        lamp_part(&mut s, "Lamp Collar High", geometry::new_cylinder(0.085, 0.085, 0.07, 14), Vec3::new(0.0, 2.75, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        lamp_part(&mut s, "Lamp Cup", geometry::new_cylinder(0.21, 0.07, 0.20, 18), Vec3::new(0.0, 3.55, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        let lantern = lamp_part(&mut s, "Lamp Lantern", geometry::new_box(0.30, 0.44, 0.30), Vec3::new(0.0, 3.87, 0.0), [1.0, 0.80, 0.48, 1.0], SurfaceKind::Glow, PhysicsKind::None);
        if let Some(o) = s.find_mut(lantern) {
            o.light = 9.5;
        }
        for (i, (dx, dz)) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].iter().enumerate() {
            lamp_part(&mut s, &format!("Lamp Bar {}", i + 1), geometry::new_box(0.04, 0.48, 0.04), Vec3::new(dx * 0.17, 3.87, dz * 0.17), iron, SurfaceKind::Flat, PhysicsKind::None);
        }
        lamp_part(&mut s, "Lamp Rim Low", geometry::new_box(0.38, 0.04, 0.38), Vec3::new(0.0, 3.64, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        lamp_part(&mut s, "Lamp Rim High", geometry::new_box(0.38, 0.04, 0.38), Vec3::new(0.0, 4.10, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        lamp_part(&mut s, "Lamp Roof", geometry::new_cylinder(0.02, 0.30, 0.22, 18), Vec3::new(0.0, 4.23, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);
        lamp_part(&mut s, "Lamp Finial", geometry::new_cylinder(0.035, 0.035, 0.10, 10), Vec3::new(0.0, 4.38, 0.0), iron, SurfaceKind::Flat, PhysicsKind::None);

        // ---- Procedural trees with dense canopies --------------------------
        // Each tree is grown by `tree::build_tree`: six branching levels and
        // 18,000 leaves placed along the twigs. All 108,000 leaves animate in
        // the foliage shader; any leaf can be yanked off into a physics body.
        let bark = [0.36, 0.25, 0.17, 1.0];
        let trees: [(f32, f32, f32, u32); 6] = [
            (-4.8, -3.4, 3.0, 11),
            (-1.2, -5.0, 3.3, 23),
            (2.8, -4.4, 3.1, 37),
            (5.1, -1.8, 2.9, 41),
            (-5.4, 0.4, 3.2, 53),
            (4.9, 2.4, 3.0, 67),
        ];
        const LEAVES_PER_TREE: usize = 18_000;
        let mut canopies: Vec<FoliageTree> = Vec::with_capacity(trees.len());
        for (tx, tz, trunk_h, seed) in trees {
            let tree_rot = Quat::from_rotation_y(next() * std::f32::consts::TAU);
            let tree_pos = Vec3::new(tx, 0.0, tz);
            let (mesh, canopy) = tree::build_tree(seed, trunk_h, LEAVES_PER_TREE, tree_pos, tree_rot);
            let tree = Object {
                name: s.unique_name("Tree"),
                mesh: Arc::new(mesh),
                kind: ObjKind::Primitive,
                pos: tree_pos,
                rot: tree_rot,
                physics: PhysicsKind::None,
                color: bark,
                color2: [0.18, 0.12, 0.08, 1.0],
                surface: SurfaceKind::Bark,
                ..Default::default()
            };
            s.add(tree);
            canopies.push(canopy);
        }
        s.foliage = Arc::new(canopies);
        s.foliage_rev = 1;

        // ---- Millions of procedural grass blades ---------------------------
        // Every blade is a separate blade in the GPU field and can be yanked
        // out into its own physics object. No per-blade objects are stored.
        let grass = GrassField::forest();
        let words = (grass.blade_count() as usize + 31) / 32;
        s.grass = Some(Arc::new(grass));
        s.grass_removed = Arc::new(vec![0u32; words]);
        s.grass_rev = 1;

        // ---- Heavy duty industrial fan: the wind source ---------------------
        let fan_pos = Vec3::new(-5.7, 0.0, 3.0);
        let fan_dir = Vec3::new(-0.5 - fan_pos.x, 0.0, -3.5 - fan_pos.z).normalize();
        // Tilt the head slightly upward so the air stream reaches the canopies.
        let fan_rot = Quat::from_rotation_y(fan_dir.x.atan2(fan_dir.z)) * Quat::from_rotation_x(-0.12);
        let head_pos = Vec3::new(fan_pos.x, 1.95, fan_pos.z);
        let drum_r = 0.80f32;
        let drum_d = 0.46f32;
        // Base: heavy cast disc with four bolts.
        let mut base = geometry::new_cylinder(0.50, 0.58, 0.12, 26);
        for i in 0..4 {
            let a = i as f32 / 4.0 * std::f32::consts::TAU + 0.6;
            base.append_transformed(
                &geometry::new_cylinder(0.045, 0.045, 0.06, 10),
                glam::Mat4::from_translation(Vec3::new(a.cos() * 0.43, 0.08, a.sin() * 0.43)),
            );
        }
        let base_obj = Object {
            name: s.unique_name("Fan Base"),
            mesh: Arc::new(base),
            kind: ObjKind::Primitive,
            pos: fan_pos,
            physics: PhysicsKind::Static,
            collider: ColliderKind::Box,
            color: [0.80, 0.56, 0.08, 1.0],
            color2: [0.06, 0.06, 0.07, 1.0],
            surface: SurfaceKind::Metal,
            ..Default::default()
        };
        s.add(base_obj);
        // Hazard band on the base.
        let band = Object {
            name: s.unique_name("Fan Band"),
            mesh: Arc::new(geometry::new_cylinder(0.585, 0.585, 0.045, 26)),
            kind: ObjKind::Primitive,
            pos: fan_pos + Vec3::new(0.0, 0.085, 0.0),
            physics: PhysicsKind::None,
            color: [0.07, 0.07, 0.08, 1.0],
            color2: [0.05, 0.05, 0.06, 1.0],
            surface: SurfaceKind::Metal,
            ..Default::default()
        };
        s.add(band);
        // Stand: thick pole plus a tilt bracket under the drum.
        let mut stand = geometry::new_cylinder(0.075, 0.105, 1.62, 16);
        stand.append_transformed(
            &geometry::new_box(0.34, 0.26, 0.30),
            glam::Mat4::from_translation(Vec3::new(0.0, 1.72, 0.0)),
        );
        stand.append_transformed(
            &geometry::new_cylinder(0.13, 0.13, 0.06, 16),
            glam::Mat4::from_translation(Vec3::new(0.0, 1.50, 0.0)),
        );
        let stand_obj = Object {
            name: s.unique_name("Fan Stand"),
            mesh: Arc::new(stand),
            kind: ObjKind::Primitive,
            pos: fan_pos + Vec3::new(0.0, 0.81, 0.0),
            physics: PhysicsKind::None,
            color: [0.80, 0.56, 0.08, 1.0],
            color2: [0.06, 0.06, 0.07, 1.0],
            surface: SurfaceKind::Metal,
            ..Default::default()
        };
        s.add(stand_obj);
        // Drum housing (yellow shroud, back plate, ribbed motor, rear guard).
        let drum_obj = Object {
            name: s.unique_name("Fan Drum"),
            mesh: Arc::new(geometry::new_fan_drum(drum_r, drum_d)),
            kind: ObjKind::Primitive,
            pos: head_pos,
            rot: fan_rot,
            physics: PhysicsKind::None,
            color: [0.82, 0.58, 0.09, 1.0],
            color2: [0.06, 0.06, 0.07, 1.0],
            surface: SurfaceKind::Metal,
            ..Default::default()
        };
        s.add(drum_obj);
        // Front wire guard.
        let guard_obj = Object {
            name: s.unique_name("Fan Guard"),
            mesh: Arc::new(geometry::new_fan_guard(drum_r * 0.96)),
            kind: ObjKind::Primitive,
            pos: head_pos + fan_rot * Vec3::new(0.0, 0.0, drum_d * 0.5 + 0.03),
            rot: fan_rot,
            physics: PhysicsKind::None,
            color: [0.15, 0.16, 0.18, 1.0],
            color2: [0.05, 0.05, 0.06, 1.0],
            surface: SurfaceKind::Metal,
            ..Default::default()
        };
        s.add(guard_obj);
        // Blades: six big steel blades, spinning, and the wind source.
        let blades_obj = Object {
            name: s.unique_name("Fan Blades"),
            mesh: Arc::new(geometry::new_fan_blades()),
            kind: ObjKind::Primitive,
            pos: head_pos + fan_rot * Vec3::new(0.0, 0.0, 0.02),
            rot: fan_rot,
            physics: PhysicsKind::None,
            color: [0.62, 0.64, 0.68, 1.0],
            color2: [0.05, 0.05, 0.06, 1.0],
            surface: SurfaceKind::Metal,
            spin: 8.5,
            fan: true,
            fan_power: 8.0,
            ..Default::default()
        };
        s.add(blades_obj);

        // ---- Mossy rocks ---------------------------------------------------
        let rocks: [(f32, f32, f32, u32); 5] = [
            (-3.3, 1.9, 0.36, 3),
            (3.7, -1.3, 0.44, 7),
            (-2.3, -2.5, 0.30, 11),
            (2.1, 3.5, 0.34, 17),
            (6.1, 0.5, 0.40, 23),
        ];
        for (rx, rz, rr, seed) in rocks {
            let rock = Object {
                name: s.unique_name("Rock"),
                mesh: Arc::new(geometry::new_rock(seed, rr)),
                kind: ObjKind::Primitive,
                pos: Vec3::new(rx, rr * 0.30, rz),
                rot: Quat::from_rotation_y(seed as f32 * 1.7),
                physics: PhysicsKind::Static,
                collider: ColliderKind::Box,
                color: [0.42, 0.43, 0.44, 1.0],
                color2: [0.20, 0.21, 0.22, 1.0],
                surface: SurfaceKind::Rock,
                ..Default::default()
            };
            s.add(rock);
        }

        // A rubber ball and a jello to play with, plus the leaves.
        s.add_ball(Vec3::new(1.9, 1.1, 1.9));
        s.add_jello(Vec3::new(-1.9, 0.375, 1.6), 0.75);
        s
    }

    /// World-space bounds of the room walls (min, max), if the scene has a room.
    pub fn room_bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for o in &self.objects {
            if o.kind == ObjKind::Room {
                let (a, b) = o.world_aabb();
                mn = mn.min(a);
                mx = mx.max(b);
                any = true;
            }
        }
        any.then_some((mn, mx))
    }

    /// Add a 6-wall box room. Each wall is its own section so it can be
    /// styled or toggled separately.
    pub fn add_room(&mut self, center: Vec3) -> Vec<u32> {
        self.add_room_sized(
            center,
            ROOM_HX,
            ROOM_HZ,
            ROOM_H,
            ([0.62, 0.43, 0.27, 1.0], SurfaceKind::Wood),
            ([0.78, 0.71, 0.60, 1.0], SurfaceKind::Plaster),
            ([0.22, 0.33, 0.38, 1.0], SurfaceKind::Plaster),
            ([0.88, 0.86, 0.81, 1.0], SurfaceKind::Plaster),
        )
    }

    /// Add a 6-wall box room with explicit size and colours.
    #[allow(clippy::too_many_arguments)]
    pub fn add_room_sized(
        &mut self,
        center: Vec3,
        hx: f32,
        hz: f32,
        h: f32,
        floor: ([f32; 4], SurfaceKind),
        side: ([f32; 4], SurfaceKind),
        end: ([f32; 4], SurfaceKind),
        ceiling: ([f32; 4], SurfaceKind),
    ) -> Vec<u32> {
        let t = WALL_T;
        let mut ids = Vec::new();
        let mut add_wall =
            |s: &mut Scene, name: &str, pos: Vec3, size: Vec3, color: [f32; 4], surface: SurfaceKind| {
                let o = Object {
                    name: s.unique_name(name),
                    mesh: Arc::new(geometry::new_box(size.x, size.y, size.z)),
                    kind: ObjKind::Room,
                    pos: center + pos,
                    physics: PhysicsKind::Static,
                    collider: ColliderKind::Box,
                    color,
                    surface,
                    restitution: 0.55,
                    friction: 0.55,
                    ..Default::default()
                };
                ids.push(s.add(o));
            };
        add_wall(
            self,
            "Floor",
            Vec3::new(0.0, -t * 0.5, 0.0),
            Vec3::new(hx * 2.0 + t * 2.0, t, hz * 2.0 + t * 2.0),
            floor.0,
            floor.1,
        );
        add_wall(
            self,
            "Ceiling",
            Vec3::new(0.0, h + t * 0.5, 0.0),
            Vec3::new(hx * 2.0 + t * 2.0, t, hz * 2.0 + t * 2.0),
            ceiling.0,
            ceiling.1,
        );
        add_wall(
            self,
            "Wall Left",
            Vec3::new(-hx - t * 0.5, h * 0.5, 0.0),
            Vec3::new(t, h + t * 2.0, hz * 2.0),
            side.0,
            side.1,
        );
        add_wall(
            self,
            "Wall Right",
            Vec3::new(hx + t * 0.5, h * 0.5, 0.0),
            Vec3::new(t, h + t * 2.0, hz * 2.0),
            side.0,
            side.1,
        );
        add_wall(
            self,
            "Wall Back",
            Vec3::new(0.0, h * 0.5, -hz - t * 0.5),
            Vec3::new(hx * 2.0, h + t * 2.0, t),
            end.0,
            end.1,
        );
        add_wall(
            self,
            "Wall Front",
            Vec3::new(0.0, h * 0.5, hz + t * 0.5),
            Vec3::new(hx * 2.0, h + t * 2.0, t),
            end.0,
            end.1,
        );
        ids
    }

    pub fn add_jello(&mut self, pos: Vec3, size: f32) -> u32 {
        let mut o = Object {
            name: self.unique_name("Jello"),
            mesh: Arc::new(geometry::new_subdivided_box(size, size, size, 10)),
            kind: ObjKind::Jello,
            pos,
            physics: PhysicsKind::Jello,
            collider: ColliderKind::Box,
            deform: DeformKind::Jelly,
            color: [0.20, 0.68, 0.44, 1.0],
            color2: [0.05, 0.25, 0.16, 1.0],
            restitution: 0.25,
            friction: 0.7,
            mass: 2.5,
            jello: JelloSettings {
                stiffness: 260.0,
                damping: 7.5,
            },
            ..Default::default()
        };
        o.jiggle = Jiggle::new();
        // Keep the mesh assembled after naming.
        o.mesh = Arc::new(geometry::new_subdivided_box(size, size, size, 10));
        let id = self.add(o);
        id
    }

    pub fn add_ball(&mut self, pos: Vec3) -> u32 {
        let r = 0.28;
        let mut o = Object {
            name: self.unique_name("Rubber Ball"),
            mesh: Arc::new(geometry::new_sphere(r, 36, 24)),
            kind: ObjKind::Ball,
            pos,
            physics: PhysicsKind::Dynamic,
            collider: ColliderKind::Sphere,
            deform: DeformKind::Ball,
            color: [0.90, 0.34, 0.07, 1.0],
            color2: [0.30, 0.08, 0.02, 1.0],
            mass: 1.0,
            restitution: 0.84,
            friction: 0.35,
            jello: JelloSettings {
                stiffness: 320.0,
                damping: 8.5,
            },
            ..Default::default()
        };
        o.jiggle = Jiggle::new();
        self.add(o)
    }

    pub fn add_parallax_panel(
        &mut self,
        pos: Vec3,
        rot_y: f32,
        mode: ParallaxMode,
        pattern: ParallaxPattern,
        w: f32,
        h: f32,
    ) -> u32 {
        let name = match mode {
            ParallaxMode::Surface => "Parallax Panel",
            ParallaxMode::Interior => "Window Parallax",
            ParallaxMode::Frame => "Parallax Frame",
        };
        let mut o = Object {
            name: self.unique_name(name),
            mesh: Arc::new(geometry::new_box(w, h, 0.12)),
            kind: ObjKind::Primitive,
            pos,
            rot: Quat::from_rotation_y(rot_y),
            physics: PhysicsKind::Parallax,
            collider: ColliderKind::Box,
            color: pattern.color_a(),
            color2: pattern.color_b(),
            parallax: ParallaxSettings {
                mode,
                pattern,
                ..Default::default()
            },
            ..Default::default()
        };
        o.jiggle = Jiggle::new();
        self.add(o)
    }

    pub fn add_box(&mut self, pos: Vec3, size: Vec3, dynamic: bool) -> u32 {
        let o = Object {
            name: self.unique_name("Cube"),
            mesh: Arc::new(geometry::new_box(size.x, size.y, size.z)),
            kind: ObjKind::Primitive,
            pos,
            physics: if dynamic {
                PhysicsKind::Dynamic
            } else {
                PhysicsKind::Static
            },
            color: [0.72, 0.60, 0.38, 1.0],
            ..Default::default()
        };
        self.add(o)
    }

    pub fn add_sphere(&mut self, pos: Vec3, r: f32, dynamic: bool) -> u32 {
        let o = Object {
            name: self.unique_name("Sphere"),
            mesh: Arc::new(geometry::new_sphere(r, 32, 20)),
            kind: ObjKind::Primitive,
            pos,
            physics: if dynamic {
                PhysicsKind::Dynamic
            } else {
                PhysicsKind::Static
            },
            collider: ColliderKind::Sphere,
            color: [0.70, 0.72, 0.78, 1.0],
            ..Default::default()
        };
        self.add(o)
    }

    /// Add imported model parts as separate sections. Every section starts as
    /// Static so balls bounce off the model, and each can be changed in the
    /// inspector (Dynamic, Jello, Parallax...).
    pub fn add_imported(&mut self, parts: &[ImportedPart], origin: Vec3) -> Vec<u32> {
        let mut ids = Vec::new();
        let base = parts
            .first()
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "Model".into());
        for (i, part) in parts.iter().enumerate() {
            let name = if parts.len() > 1 {
                self.unique_name(&format!("{base} · {}", part.name))
            } else {
                self.unique_name(&part.name)
            };
            let o = Object {
                name,
                kind: ObjKind::Imported,
                mesh: Arc::new(part.mesh.clone()),
                color: part.color,
                pos: origin + part.offset,
                physics: PhysicsKind::Static,
                collider: ColliderKind::Auto,
                restitution: 0.45,
                friction: 0.6,
                ..Default::default()
            };
            let _ = i;
            let mut o = o;
            o.jiggle = Jiggle::new();
            ids.push(self.add(o));
        }
        ids
    }

    pub fn duplicate(&mut self, id: u32) -> Option<u32> {
        let src = self.find(id)?.clone();
        let mut o = src;
        o.name = self.unique_name(&format!("{} copy", o.name));
        o.pos += Vec3::new(0.35, 0.0, 0.0);
        o.jiggle = Jiggle::new();
        Some(self.add(o))
    }

    /// Blender-like "Separate by loose parts" for the selected section.
    pub fn split_loose(&mut self, id: u32, max_parts: usize) -> Result<Vec<u32>, String> {
        let obj = self.find(id).cloned().ok_or("Object not found")?;
        let parts = obj.mesh.split_loose_parts(max_parts);
        if parts.len() <= 1 {
            return Err("This mesh is one connected part. Nothing to split.".into());
        }
        let mut ids = Vec::new();
        let base_name = obj.name.clone();
        self.objects.retain(|o| o.id != id);
        for (i, mut part) in parts.into_iter().enumerate() {
            let center = part.center();
            part.fixup();
            let world_center = obj.pos + obj.rot * (center * obj.scale);
            let mut o = obj.clone();
            o.id = 0;
            o.name = self.unique_name(&format!("{base_name}.{:03}", i + 1));
            o.kind = ObjKind::Section;
            o.mesh = Arc::new(part);
            o.pos = world_center;
            o.deform = DeformKind::None;
            o.jiggle = Jiggle::new();
            if o.physics == PhysicsKind::Jello {
                o.physics = PhysicsKind::Static;
            }
            let new_id = self.add(o);
            ids.push(new_id);
        }
        Ok(ids)
    }
}
