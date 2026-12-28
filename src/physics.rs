//! Rapier physics wrapper. Physics is decoupled from rendering: colliders use
//! simple shapes (box / sphere / convex hull) even when the visual is a
//! parallax shader, and soft-ball / jello deformation is driven from impact
//! events detected here.

use crate::scene::{ColliderKind, DeformKind, Object, PhysicsKind, Scene, SurfaceKind};
use glam::{Quat, Vec3};
use rapier3d::prelude::*;
use std::collections::{HashMap, HashSet};

const FIXED_DT: f32 = 1.0 / 120.0;
const MAX_BALLS: usize = 32;

/// A wind source (the big fan): outlet position, blow direction and speed.
#[derive(Clone, Copy)]
pub struct FanSource {
    pub pos: Vec3,
    pub dir: Vec3,
    pub power: f32,
}

/// Spin fan blades and other spinning props around their local Z axis.
pub fn animate_scene(scene: &mut Scene, dt: f32) {
    for o in &mut scene.objects {
        if o.spin.abs() > 1e-3 {
            o.rot = (o.rot * Quat::from_rotation_z(o.spin * dt)).normalize();
        }
    }
}

pub struct HeldBody {
    pub id: u32,
    handle: RigidBodyHandle,
    target: Vector,
    prev_target: Vector,
    pub vel: Vector,
    grab_offset: Vector,
    pub grab_depth: f32,
}

pub struct Sim {
    world: PhysicsWorld,
    bodies: HashMap<u32, RigidBodyHandle>,
    prev_vel: HashMap<u32, Vector>,
    pub held: Option<HeldBody>,
    accum: f32,
    pub time: f32,
    jello_cd: HashMap<u32, f32>,
    pub last_impact_speed: f32,
    pub bounce_count: u32,
    pub spawn_count: u32,
    fans: Vec<FanSource>,
    /// Leaves still hanging on their stems (kinematic sway bodies).
    attached: HashSet<u32>,
    /// All leaf object ids (kept so the wind loop skips grass and props).
    leaves: Vec<u32>,
}

/// Light objects that catch the wind and drift: tree leaves and grass blades.
pub fn is_light(surface: SurfaceKind) -> bool {
    matches!(surface, SurfaceKind::Leaf | SurfaceKind::GrassBlade)
}

fn axis_angle(q: Quat) -> Vector {
    let (axis, angle) = q.to_axis_angle();
    if angle.abs() < 1e-6 || axis.length_squared() < 0.5 {
        Vector::ZERO
    } else {
        axis * angle
    }
}

fn collider_for(obj: &Object) -> ColliderBuilder {
    let s = obj.scale.abs();
    let h = obj.mesh.half_extents() * s;
    let kind = match obj.physics {
        PhysicsKind::Jello => ColliderKind::Box,
        PhysicsKind::Parallax => ColliderKind::Box,
        _ => obj.collider,
    };
    match kind {
        ColliderKind::Sphere => {
            let r = (h.x.max(h.y).max(h.z)).max(0.02);
            ColliderBuilder::ball(r)
        }
        ColliderKind::Box => ColliderBuilder::cuboid(h.x.max(0.01), h.y.max(0.01), h.z.max(0.01)),
        ColliderKind::Trimesh => {
            let verts: Vec<Vector> = obj
                .mesh
                .positions
                .iter()
                .map(|p| Vector::new(p[0] * s.x, p[1] * s.y, p[2] * s.z))
                .collect();
            let tris: Vec<[u32; 3]> = obj
                .mesh
                .indices
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]])
                .collect();
            match ColliderBuilder::trimesh(verts, tris) {
                Ok(b) => b,
                Err(_) => ColliderBuilder::cuboid(h.x.max(0.01), h.y.max(0.01), h.z.max(0.01)),
            }
        }
        ColliderKind::Convex | ColliderKind::Auto => {
            // Rubber balls use a sphere, imported shapes use a convex hull.
            let is_ball = obj.deform == DeformKind::Ball;
            if is_ball {
                let r = (h.x.max(h.y).max(h.z)).max(0.02);
                return ColliderBuilder::ball(r);
            }
            let n = obj.mesh.positions.len();
            let stride = (n / 1500).max(1);
            let pts: Vec<Vector> = obj
                .mesh
                .positions
                .iter()
                .step_by(stride)
                .map(|p| Vector::new(p[0] * s.x, p[1] * s.y, p[2] * s.z))
                .collect();
            match ColliderBuilder::convex_hull(&pts) {
                Some(b) => b,
                None => ColliderBuilder::cuboid(h.x.max(0.01), h.y.max(0.01), h.z.max(0.01)),
            }
        }
    }
}

impl Sim {
    pub fn start(scene: &Scene) -> Self {
        let mut world = PhysicsWorld::new();
        world.gravity = Vector::new(0.0, -9.81, 0.0);
        let mut sim = Sim {
            world,
            bodies: HashMap::new(),
            prev_vel: HashMap::new(),
            held: None,
            accum: 0.0,
            time: 0.0,
            jello_cd: HashMap::new(),
            last_impact_speed: 0.0,
            bounce_count: 0,
            spawn_count: 0,
            fans: Vec::new(),
            attached: HashSet::new(),
            leaves: Vec::new(),
        };
        for obj in &scene.objects {
            if !obj.visible {
                continue;
            }
            if obj.fan && obj.fan_power > 0.0 {
                sim.fans.push(FanSource {
                    pos: obj.pos,
                    dir: (obj.rot * Vec3::Z).normalize_or_zero(),
                    power: obj.fan_power,
                });
            }
            if obj.physics == PhysicsKind::Dynamic && is_light(obj.surface) {
                sim.leaves.push(obj.id);
            }
            let pos = Vector::from_array(obj.pos.to_array());
            let rot = axis_angle(obj.rot);
            match obj.physics {
                PhysicsKind::None => {}
                PhysicsKind::Static | PhysicsKind::Jello | PhysicsKind::Parallax => {
                    let body = RigidBodyBuilder::fixed().translation(pos).rotation(rot);
                    let col = collider_for(obj)
                        .friction(obj.friction)
                        .restitution(obj.restitution);
                    let (h, _c) = sim.world.insert(body, col);
                    sim.bodies.insert(obj.id, h);
                }
                PhysicsKind::Dynamic => {
                    if obj.foliage.anchored {
                        // A leaf on its stem: kinematic, swayed by the wind. It has
                        // no collider until it is yanked off, which keeps the
                        // broadphase light with hundreds of hanging leaves.
                        let body = RigidBodyBuilder::kinematic_position_based()
                            .translation(pos)
                            .rotation(rot);
                        let h = sim.world.bodies.insert(body);
                        sim.bodies.insert(obj.id, h);
                        sim.prev_vel.insert(obj.id, Vector::ZERO);
                        sim.attached.insert(obj.id);
                        continue;
                    }
                    let is_leaf = is_light(obj.surface);
                    let is_blade = obj.surface == SurfaceKind::GrassBlade;
                    let body = RigidBodyBuilder::dynamic()
                        .translation(pos)
                        .rotation(rot)
                        .linear_damping(if is_blade { 0.5 } else if is_leaf { 1.1 } else { 0.06 })
                        .angular_damping(if is_blade { 1.4 } else if is_leaf { 2.4 } else { 0.25 })
                        // Leaves are light: they drift down slowly and glide.
                        .gravity_scale(if is_blade { 0.8 } else if is_leaf { 0.42 } else { 1.0 })
                        .ccd_enabled(true)
                        // Small props may sleep when they rest, so big piles cost
                        // almost nothing. The rubber ball always stays awake.
                        .can_sleep(obj.deform != DeformKind::Ball);
                    let col = collider_for(obj)
                        .mass(obj.mass.max(if is_leaf { 0.005 } else { 0.05 }))
                        .restitution(obj.restitution.clamp(0.0, 1.0))
                        .friction(obj.friction.clamp(0.0, 2.0));
                    let (h, _c) = sim.world.insert(body, col);
                    sim.bodies.insert(obj.id, h);
                    sim.prev_vel.insert(obj.id, Vector::ZERO);
                }
            }
        }
        sim
    }

    pub fn is_attached(&self, id: u32) -> bool {
        self.attached.contains(&id)
    }

    pub fn attached_count(&self) -> usize {
        self.attached.len()
    }

    pub fn fan_count(&self) -> usize {
        self.fans.len()
    }

    /// Wind velocity at a world point: a gentle room breeze plus the cone of
    /// moving air in front of each fan.
    pub fn wind_at(fans: &[FanSource], p: Vec3, t: f32) -> Vec3 {
        let mut w = Vec3::new(
            0.34 + 0.20 * (t * 0.45).sin(),
            0.05 * (t * 0.9 + p.x * 0.2).sin(),
            0.14 + 0.14 * (t * 0.37).cos(),
        );
        let gust = 0.72 + 0.34 * (p.x * 0.35 + t * 0.7).sin() * (p.z * 0.30 - t * 0.55).cos();
        w *= gust.clamp(0.3, 1.2);
        for f in fans {
            let v = p - f.pos;
            let along = v.dot(f.dir);
            if along > -0.4 && along < 16.0 {
                let perp = v - f.dir * along;
                let r = 0.70 + along.max(0.0) * 0.60;
                let pl = perp.length();
                let mut cone = (1.0 - pl / r).clamp(0.0, 1.0);
                cone = cone * cone * (3.0 - 2.0 * cone);
                let fall = 1.0 - (along / 16.0).clamp(0.0, 1.0);
                let swirl = 0.24 * (along * 1.6 + t * 4.5 + perp.x * 2.0 + perp.z * 2.0).sin();
                let side = f.dir.cross(Vec3::Y);
                let turb = side * (0.20 * (t * 3.1 + along * 2.3 + perp.x).sin())
                    + Vec3::Y * (0.06 * (t * 3.7 + along * 1.9 + perp.z).sin());
                w += (f.dir + turb) * (f.power * cone * fall * (1.0 + swirl * 0.18));
            }
        }
        w
    }

    pub fn body_count(&self) -> usize {
        self.world.bodies.len()
    }

    pub fn body_pos(&self, id: u32) -> Option<Vec3> {
        let h = *self.bodies.get(&id)?;
        self.world.bodies.get(h).map(|b| b.translation())
    }

    /// Advance the simulation by `dt` (fixed 120 Hz substeps).
    pub fn step(&mut self, scene: &mut Scene, dt: f32) {
        animate_scene(scene, dt.clamp(0.0, 0.05));
        // Fast thrown bodies tear leaves off the canopy as they fly through it.
        self.knock_leaves(scene);
        self.accum += dt.clamp(0.0, 0.05);
        let mut guard = 0;
        while self.accum >= FIXED_DT && guard < 12 {
            self.accum -= FIXED_DT;
            guard += 1;
            self.substep(scene);
        }
    }

    /// Fast dynamic bodies (thrown balls and other props) that pass through a
    /// canopy knock leaves off the trees. Each knocked leaf leaves the GPU
    /// canopy and becomes a light free leaf body that carries some of the
    /// impact momentum and flutters down. A few leaves per body per frame, up
    /// to a cap, so even twenty balls stay cheap.
    fn knock_leaves(&mut self, scene: &mut Scene) {
        if scene.foliage.is_empty() {
            return;
        }
        // Loose leaf count, to keep the physics body count bounded.
        let loose = scene
            .objects
            .iter()
            .filter(|o| o.surface == SurfaceKind::Leaf && o.physics == PhysicsKind::Dynamic)
            .count();
        if loose >= 200 {
            return;
        }
        let mut fast: Vec<(Vec3, Vec3, f32)> = Vec::new(); // pos, vel, radius
        for obj in &scene.objects {
            if obj.physics != PhysicsKind::Dynamic || is_light(obj.surface) || !obj.visible {
                continue;
            }
            let Some(&handle) = self.bodies.get(&obj.id) else { continue };
            let Some(body) = self.world.bodies.get(handle) else { continue };
            let vel: Vec3 = body.linvel();
            let speed = vel.length();
            if speed < 2.0 {
                continue;
            }
            let pos: Vec3 = body.translation();
            let r = obj.world_radius().clamp(0.08, 0.8);
            fast.push((pos, vel, r));
            if fast.len() >= 16 {
                break;
            }
        }
        if fast.is_empty() {
            return;
        }
        let mut budget = 24usize;
        for (bp, vel, br) in fast {
            if budget == 0 {
                break;
            }
            // Only the canopy nearest to the body can lose leaves.
            let mut best_tree: Option<(usize, f32)> = None;
            for (ti, tree) in scene.foliage.iter().enumerate() {
                let c = (tree.aabb_min + tree.aabb_max) * 0.5;
                let d = (bp - c).length();
                if best_tree.map(|b| d < b.1).unwrap_or(true) {
                    best_tree = Some((ti, d));
                }
            }
            let Some((ti, _)) = best_tree else { continue };
            let reach = br + 0.35;
            let mut hits: Vec<(f32, usize)> = Vec::new();
            for (li, leaf) in scene.foliage[ti].leaves.iter().enumerate() {
                if !leaf.alive {
                    continue;
                }
                let d = (leaf.anchor - bp).length();
                if d < reach {
                    hits.push((d, li));
                }
            }
            if hits.is_empty() {
                continue;
            }
            hits.sort_by(|a, b| a.0.total_cmp(&b.0));
            hits.truncate(6.min(budget));
            for (d, li) in hits {
                let Some(id) = scene.yank_leaf(ti, li) else { continue };
                if !self.spawn_leaf(scene, id) {
                    continue;
                }
                let Some(&handle) = self.bodies.get(&id) else { continue };
                if let Some(body) = self.world.bodies.get_mut(handle) {
                    let out = (scene.find(id).map(|o| o.pos).unwrap_or(bp) - bp).normalize_or_zero();
                    let v = vel * 0.55 + out * 0.9 + Vec3::Y * 0.35;
                    body.set_linvel(v.clamp_length_max(14.0), true);
                    body.set_angvel(Vec3::new(2.5, 1.5, 2.0) + vel * 0.25, true);
                }
                budget -= 1;
                let _ = d;
                if budget == 0 {
                    break;
                }
            }
        }
    }

    fn substep(&mut self, scene: &mut Scene) {
        self.time += FIXED_DT;
        // Object id -> index, so per-body sync stays O(1) with thousands of leaves.
        let index: HashMap<u32, usize> = scene
            .objects
            .iter()
            .enumerate()
            .map(|(i, o)| (o.id, i))
            .collect();

        // Drive the held body towards the pointer/hand target.
        if let Some(h) = &mut self.held {
            if let Some(body) = self.world.bodies.get_mut(h.handle) {
                let inst = (h.target - h.prev_target) / FIXED_DT;
                h.vel = h.vel.lerp(inst, 0.55);
                h.prev_target = h.target;
                body.set_next_kinematic_translation(h.target);
            }
        }

        // Wind: sway attached leaves on their stems, and push free leaves
        // with aerodynamic drag, lift and flutter torque.
        let held_id = self.held.as_ref().map(|h| h.id);
        let t = self.time;
        for li in 0..self.leaves.len() {
            let id = self.leaves[li];
            let Some(&oi) = index.get(&id) else { continue };
            let obj = &scene.objects[oi];
            if Some(id) == held_id {
                continue;
            }
            let Some(&handle) = self.bodies.get(&id) else { continue };
            if self.attached.contains(&id) {
                let w = Self::wind_at(&self.fans, obj.foliage.anchor, t);
                let wl = obj.foliage.base_rot.inverse() * w;
                let speed = w.length();
                // Stronger wind means a bigger lean and a faster, sharper rustle.
                let amp = (0.05 + 0.06 * speed).min(0.50);
                let ph = obj.foliage.phase;
                let f1 = 2.2 + speed * 0.9;
                let f2 = 1.8 + speed * 0.75;
                let rustle = 0.28 * amp * (t * (11.0 + speed * 2.2) + ph * 3.1).sin();
                let ax = amp * (wl.z * 0.5 + 0.75 * (t * f1 + ph).sin()) + rustle;
                let az = amp * (-wl.x * 0.5 + 0.75 * (t * f2 + ph * 1.7).cos()) + rustle * 0.8;
                let q = obj.foliage.base_rot * Quat::from_rotation_x(ax) * Quat::from_rotation_z(az);
                if let Some(body) = self.world.bodies.get_mut(handle) {
                    body.set_next_kinematic_translation(Vector::from_array(
                        obj.foliage.anchor.to_array(),
                    ));
                    body.set_next_kinematic_rotation(q);
                }
            } else {
                let Some(body) = self.world.bodies.get_mut(handle) else { continue };
                if body.is_sleeping() {
                    continue;
                }
                let pos: Vec3 = body.translation();
                let rot: Quat = *body.rotation();
                let vel: Vec3 = body.linvel();
                let w = Self::wind_at(&self.fans, pos, t);
                let rel = w - vel;
                let n = (rot * Vec3::Y).normalize_or_zero();
                let along = rel.dot(n);
                // Drag plus lift across the leaf face: light leaves glide and
                // flutter instead of dropping like stones.
                let mut acc = rel * 3.0 + n * (along * 4.0);
                let side = w.cross(n);
                let flutter = (obj.foliage.phase + t * (5.0 + w.length() * 1.7)).sin();
                acc += side * (flutter * 2.0);
                let m = obj.mass.max(0.004);
                body.apply_impulse(acc * m * FIXED_DT, true);
                // Tumbling torque from the wind and the flutter cycle.
                let ang: Vec3 = body.angvel();
                let torque = w.cross(n) * 1.2
                    + side * (flutter * 1.4)
                    + n * (0.25 * (t * 2.3 + obj.foliage.phase).sin())
                    - ang * 0.35;
                body.apply_torque_impulse(torque * m * FIXED_DT * 0.35, true);
                let ang2: Vec3 = body.angvel();
                if ang2.length() > 16.0 {
                    body.set_angvel(ang2.clamp_length_max(16.0), false);
                }
            }
        }

        self.world.step();

        // Sync transforms and detect bounces (velocity reversal along motion).
        let ids: Vec<u32> = self.bodies.keys().copied().collect();
        let mut impacts: Vec<(u32, Vector, f32)> = Vec::new();
        for id in &ids {
            let Some(&oi) = index.get(id) else { continue };
            if scene.objects[oi].physics != PhysicsKind::Dynamic {
                continue;
            }
            let Some(&handle) = self.bodies.get(id) else { continue };
            let Some(body) = self.world.bodies.get(handle) else { continue };
            let pos: Vec3 = body.translation();
            let rot: Quat = *body.rotation();
            let vel: Vector = body.linvel();
            scene.objects[oi].pos = pos;
            scene.objects[oi].rot = rot.normalize();
            if Some(*id) == held_id {
                // Grabbing a leaf that still hangs on its stem yanks it off.
                self.attached.remove(id);
                self.prev_vel.insert(*id, vel);
                continue;
            }
            let old = self.prev_vel.get(id).copied().unwrap_or(Vector::ZERO);
            let old_speed = old.length();
            if old_speed > 1.0 {
                let dir = old / old_speed;
                let along = (old - vel).dot(dir);
                if along > 1.0 {
                    let normal = -dir;
                    impacts.push((*id, normal, along));
                }
            }
            self.prev_vel.insert(*id, vel);
        }
        for (id, normal, speed) in impacts {
            if let Some(&oi) = index.get(&id) {
                let obj = &mut scene.objects[oi];
                obj.jiggle.kick_impact(normal, obj.rot, speed);
                if obj.deform == DeformKind::Ball {
                    self.last_impact_speed = speed;
                    self.bounce_count += 1;
                }
            }
        }

        // A fast body brushing a hanging leaf knocks it off the stem.
        if !self.attached.is_empty() {
            let mut fast: Vec<(Vec3, f32)> = Vec::new();
            for obj in &scene.objects {
                if obj.physics != PhysicsKind::Dynamic || obj.surface == SurfaceKind::Leaf {
                    continue;
                }
                if Some(obj.id) == held_id {
                    continue;
                }
                let Some(&handle) = self.bodies.get(&obj.id) else { continue };
                let Some(body) = self.world.bodies.get(handle) else { continue };
                let speed = body.linvel().length();
                if speed > 1.6 {
                    fast.push((body.translation(), speed));
                }
            }
            if !fast.is_empty() {
                let mut knocked: Vec<(u32, Vec3, f32)> = Vec::new();
                for id in &ids {
                    if !self.attached.contains(id) {
                        continue;
                    }
                    let Some(&oi) = index.get(id) else { continue };
                    let p = scene.objects[oi].pos;
                    for (fp, fs) in &fast {
                        if (p - *fp).length() < 0.42 {
                            knocked.push((*id, (p - *fp).normalize_or_zero(), *fs));
                            break;
                        }
                    }
                }
                for (id, dir, speed) in knocked {
                    self.detach_leaf(scene, id, dir, speed);
                }
            }
        }

        // Jello hits: a fast dynamic body overlapping a jello box pokes it.
        let jello_ids: Vec<u32> = scene
            .objects
            .iter()
            .filter(|o| o.physics == PhysicsKind::Jello && o.visible)
            .map(|o| o.id)
            .collect();
        if jello_ids.is_empty() {
            return;
        }
        let mut pokes: Vec<(u32, Vec3, Vec3, f32)> = Vec::new();
        for id in &ids {
            if Some(*id) == held_id {
                continue;
            }
            let Some(&handle) = self.bodies.get(id) else { continue };
            let Some(body) = self.world.bodies.get(handle) else { continue };
            let vel: Vector = body.linvel();
            let speed = vel.length();
            if speed < 1.2 {
                continue;
            }
            let pos: Vec3 = body.translation();
            for jid in &jello_ids {
                let Some(j) = scene.find(*jid) else { continue };
                let half = j.scaled_half_extents() + Vec3::splat(0.22);
                let d = pos - j.pos;
                if d.x.abs() < half.x && d.y.abs() < half.y && d.z.abs() < half.z {
                    let local: Vec3 = j.rot.inverse().mul_vec3(d / j.scale.max(Vec3::splat(1e-4)));
                    pokes.push((*jid, local, vel / speed, speed));
                }
            }
        }
        for (jid, local, dir, speed) in pokes {
            let cd = self.jello_cd.get(&jid).copied().unwrap_or(0.0);
            if cd > 0.0 {
                continue;
            }
            if let Some(j) = scene.find_mut(jid) {
                j.jiggle.kick_poke(local, dir, j.rot, speed * 0.55);
            }
            self.jello_cd.insert(jid, 0.12);
            self.last_impact_speed = speed;
        }
        for (_, cd) in self.jello_cd.iter_mut() {
            *cd = (*cd - FIXED_DT).max(0.0);
        }
    }

    /// Give a leaf its thin box collider the first time it leaves the stem.
    fn ensure_leaf_collider(&mut self, scene: &Scene, id: u32) {
        let Some(&handle) = self.bodies.get(&id) else { return };
        let Some(obj) = scene.find(id) else { return };
        if self.world.colliders.iter().any(|(_, c)| c.parent() == Some(handle)) {
            return;
        }
        let col = collider_for(obj)
            .mass(obj.mass.max(0.005))
            .restitution(obj.restitution.clamp(0.0, 1.0))
            .friction(obj.friction.clamp(0.0, 2.0));
        self.world
            .colliders
            .insert_with_parent(col, handle, &mut self.world.bodies);
    }

    /// Turn a hanging leaf into a free, light leaf body.
    fn detach_leaf(&mut self, scene: &mut Scene, id: u32, dir: Vec3, speed: f32) {
        if !self.attached.remove(&id) {
            return;
        }
        let Some(&handle) = self.bodies.get(&id) else { return };
        let Some(obj) = scene.find(id) else { return };
        let m = obj.mass.max(0.004);
        let base_rot = obj.foliage.base_rot;
        let Some(body) = self.world.bodies.get_mut(handle) else { return };
        body.set_body_type(RigidBodyType::Dynamic, true);
        body.set_gravity_scale(0.42, true);
        body.set_linear_damping(1.1);
        body.set_angular_damping(2.4);
        let imp = (dir * (speed * 0.55) + Vec3::new(0.0, 0.9, 0.0)) * m;
        body.apply_impulse(imp, true);
        let spin = Vec3::new(speed * 0.9, speed * 0.5, speed * 0.7) + base_rot * Vec3::new(0.0, 0.0, 4.0);
        body.set_angvel(spin.clamp_length_max(14.0), true);
        self.prev_vel.insert(id, Vector::ZERO);
        self.ensure_leaf_collider(scene, id);
    }

    /// Pick up a dynamic object. `hit_point` is the world point under the tap.
    pub fn grab(&mut self, scene: &Scene, id: u32, hit_point: Vec3) -> bool {
        if self.held.is_some() {
            return false;
        }
        let Some(obj) = scene.find(id) else { return false };
        if obj.physics != PhysicsKind::Dynamic {
            return false;
        }
        let Some(&handle) = self.bodies.get(&id) else { return false };
        let Some(body) = self.world.bodies.get_mut(handle) else { return false };
        body.set_body_type(RigidBodyType::KinematicPositionBased, true);
        let p: Vector = body.translation();
        let dir = (p - hit_point).normalize_or_zero();
        self.held = Some(HeldBody {
            id,
            handle,
            target: p,
            prev_target: p,
            vel: Vector::ZERO,
            grab_offset: p - hit_point,
            grab_depth: (p - hit_point).dot(dir).abs().max(0.2),
        });
        self.prev_vel.insert(id, Vector::ZERO);
        // Grabbing a hanging leaf yanks it off its stem at once.
        if self.attached.remove(&id) {
            self.ensure_leaf_collider(scene, id);
        }
        true
    }

    /// Move the held object to a new world point (pointer/world ray hit).
    pub fn drag_held(&mut self, world_point: Vec3) {
        if let Some(h) = &mut self.held {
            h.target = world_point + h.grab_offset;
        }
    }

    /// Drag on a camera-facing plane through the grabbed point.
    pub fn drag_held_on_plane(&mut self, ray_origin: Vec3, ray_dir: Vec3, plane_point: Vec3, plane_normal: Vec3) {
        let denom = ray_dir.dot(plane_normal);
        if denom.abs() < 1e-4 {
            return;
        }
        let t = (plane_point - ray_origin).dot(plane_normal) / denom;
        if t > 0.0 {
            let p = ray_origin + ray_dir * t;
            self.drag_held(p);
        }
    }

    pub fn held_id(&self) -> Option<u32> {
        self.held.as_ref().map(|h| h.id)
    }

    /// Let go. The hand velocity carries over, plus a forward push from the
    /// camera direction so even a short tap tosses the ball forward.
    pub fn release(&mut self, scene: &mut Scene, forward: Vec3, extra_forward: f32) {
        let Some(h) = self.held.take() else { return };
        let is_leaf = scene
            .find(h.id)
            .map(|o| is_light(o.surface))
            .unwrap_or(false);
        let mut new_vel = Vector::ZERO;
        if let Some(body) = self.world.bodies.get_mut(h.handle) {
            body.set_body_type(RigidBodyType::Dynamic, true);
            let hand = h.vel.clamp_length_max(14.0);
            let mut v = hand * 1.15 + forward.normalize_or_zero() * extra_forward;
            v = v.clamp_length_max(24.0);
            let mut spin = Vector::new(-forward.z, 0.2, forward.x) * 2.5 + h.vel.cross(Vector::Y) * 0.4;
            if is_leaf {
                let is_blade = scene
                    .find(h.id)
                    .map(|o| o.surface == SurfaceKind::GrassBlade)
                    .unwrap_or(false);
                // A thrown leaf stays light: low gravity, air drag, flutter.
                body.set_gravity_scale(if is_blade { 0.8 } else { 0.42 }, true);
                body.set_linear_damping(if is_blade { 0.5 } else { 1.1 });
                body.set_angular_damping(if is_blade { 1.4 } else { 2.4 });
                v = v.clamp_length_max(15.0);
                spin = spin.clamp_length_max(10.0);
            }
            body.set_linvel(v, true);
            body.set_angvel(spin, true);
            new_vel = v;
        }
        self.prev_vel.insert(h.id, new_vel);
        if let Some(obj) = scene.find_mut(h.id) {
            if obj.deform == DeformKind::Ball {
                obj.jiggle.squash_vel += 1.2;
                obj.jiggle.axis = obj.rot.inverse() * forward.normalize_or_zero();
            }
        }
    }

    /// Apply an impulse to a dynamic body at a world point.
    pub fn impulse(&mut self, id: u32, impulse: Vec3, point: Vec3) {
        let Some(&handle) = self.bodies.get(&id) else { return };
        let Some(body) = self.world.bodies.get_mut(handle) else { return };
        if body.is_dynamic() {
            body.apply_impulse_at_point(impulse, point, true);
        }
    }

    /// Attach a freshly yanked canopy leaf (already added to the scene as a
    /// dynamic leaf object) to the live simulation as a free, light leaf body.
    pub fn spawn_leaf(&mut self, scene: &Scene, id: u32) -> bool {
        let Some(obj) = scene.find(id) else { return false };
        let pos = Vector::from_array(obj.pos.to_array());
        let rot = axis_angle(obj.rot);
        let body = RigidBodyBuilder::dynamic()
            .translation(pos)
            .rotation(rot)
            .linear_damping(1.1)
            .angular_damping(2.4)
            .gravity_scale(0.42)
            .ccd_enabled(true)
            .can_sleep(true);
        let col = collider_for(obj)
            .mass(obj.mass.max(0.005))
            .restitution(obj.restitution.clamp(0.0, 1.0))
            .friction(obj.friction.clamp(0.0, 2.0));
        let (h, _c) = self.world.insert(body, col);
        self.bodies.insert(id, h);
        self.prev_vel.insert(id, Vector::ZERO);
        self.leaves.push(id);
        true
    }

    /// Attach a freshly yanked grass blade (already added to the scene as a
    /// dynamic blade object) to the live simulation as a free, light body.
    pub fn spawn_blade(&mut self, scene: &Scene, id: u32) -> bool {
        let Some(obj) = scene.find(id) else { return false };
        let pos = Vector::from_array(obj.pos.to_array());
        let rot = axis_angle(obj.rot);
        let body = RigidBodyBuilder::dynamic()
            .translation(pos)
            .rotation(rot)
            .linear_damping(0.5)
            .angular_damping(1.4)
            .gravity_scale(0.8)
            .ccd_enabled(true)
            .can_sleep(true);
        let col = collider_for(obj)
            .mass(obj.mass.max(0.003))
            .restitution(obj.restitution.clamp(0.0, 1.0))
            .friction(obj.friction.clamp(0.0, 2.0));
        let (h, _c) = self.world.insert(body, col);
        self.bodies.insert(id, h);
        self.prev_vel.insert(id, Vector::ZERO);
        self.leaves.push(id);
        true
    }

    /// Attach a freshly spawned rubber ball (already added to the scene) to the
    /// live simulation.
    pub fn attach_ball(&mut self, scene: &mut Scene, id: u32, pos: Vec3) {
        if self.spawn_count as usize >= MAX_BALLS {
            return;
        }
        let Some(obj) = scene.find(id).cloned() else { return };
        let body = RigidBodyBuilder::dynamic()
            .translation(Vector::from_array(pos.to_array()))
            .linear_damping(0.06)
            .angular_damping(0.25)
            .ccd_enabled(true)
            .can_sleep(false);
        let r = (obj.mesh.half_extents().x.max(obj.mesh.half_extents().y).max(obj.mesh.half_extents().z))
            * obj.scale.x.max(obj.scale.y).max(obj.scale.z);
        let col = ColliderBuilder::ball(r.max(0.05))
            .mass(obj.mass)
            .restitution(obj.restitution)
            .friction(obj.friction);
        let (h, _c) = self.world.insert(body, col);
        self.bodies.insert(id, h);
        self.prev_vel.insert(id, Vector::ZERO);
        self.spawn_count += 1;
    }
}
