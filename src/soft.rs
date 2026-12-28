//! Soft-body look: spring driven squash, wobble and poke dents.
//! These values are fractions of the object's radius, so the shader can apply
//! them at any object size. Physics stays rigid (Rapier); the soft look is
//! layered on top from impact events. This mirrors the "decouple physics from
//! rendering" idea from the parallax discussion.

use glam::{Quat, Vec3};

#[derive(Clone, Debug)]
pub struct Jiggle {
    /// Shear offset (fraction of radius).
    pub offset: Vec3,
    pub offset_vel: Vec3,
    /// Contact flatten amount (fraction of radius, 0..0.6).
    pub squash: f32,
    pub squash_vel: f32,
    /// Local-space direction of the flattening axis.
    pub axis: Vec3,
    /// Local-space point being poked / hit.
    pub poke: Vec3,
    pub poke_amp: f32,
    pub poke_vel: f32,
    /// Small extra squeeze while a ball is held.
    pub hold_squeeze: f32,
    pub cooldown: f32,
}

impl Default for Jiggle {
    fn default() -> Self {
        Self {
            offset: Vec3::ZERO,
            offset_vel: Vec3::ZERO,
            squash: 0.0,
            squash_vel: 0.0,
            axis: Vec3::Y,
            poke: Vec3::ZERO,
            poke_amp: 0.0,
            poke_vel: 0.0,
            hold_squeeze: 0.0,
            cooldown: 0.0,
        }
    }
}

impl Jiggle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_active(&self) -> bool {
        self.offset.length_squared() > 1e-6
            || self.squash.abs() > 1e-4
            || self.offset_vel.length_squared() > 1e-6
            || self.squash_vel.abs() > 1e-4
            || self.poke_amp.abs() > 1e-4
    }

    /// A hard bounce: flatten along `world_normal` (direction the surface pushes).
    pub fn kick_impact(&mut self, world_normal: Vec3, world_rot: Quat, speed: f32) {
        if self.cooldown > 0.0 {
            return;
        }
        let n = world_rot.inverse() * world_normal;
        if n.length_squared() > 0.25 {
            self.axis = n.normalize();
        }
        // Tuned so a ~6 m/s drop gives about 0.2 radius flattening with the
        // default stiffness (260), then springs back in a few frames.
        let impulse = (speed * 0.55).clamp(0.6, 5.5);
        self.squash_vel += impulse;
        self.cooldown = 0.05;
    }

    /// Jello object bumped by a ball or a tap. `local_point` is in mesh space.
    pub fn kick_poke(&mut self, local_point: Vec3, world_dir: Vec3, world_rot: Quat, power: f32) {
        self.poke = local_point;
        self.poke_vel += power.clamp(0.4, 8.0) * 0.9;
        self.offset_vel += (world_rot.inverse() * world_dir) * power.clamp(0.2, 6.0) * 0.18;
    }

    pub fn update(&mut self, dt: f32, stiffness: f32, damping: f32) {
        self.cooldown = (self.cooldown - dt).max(0.0);
        let steps = ((dt / 0.004).ceil() as i32).clamp(1, 8);
        let h = dt / steps as f32;
        let k = stiffness.max(10.0);
        let c = damping.max(0.1);
        for _ in 0..steps {
            self.offset_vel += (-self.offset * k - self.offset_vel * c) * h;
            self.offset += self.offset_vel * h;
            self.squash_vel += (-self.squash * k - self.squash_vel * c) * h;
            self.squash += self.squash_vel * h;
            self.poke_vel += (-self.poke_amp * k * 1.4 - self.poke_vel * c) * h;
            self.poke_amp += self.poke_vel * h;
            self.hold_squeeze += (-self.hold_squeeze * 30.0) * h;
        }
        self.offset = self.offset.clamp_length_max(0.45);
        self.squash = self.squash.clamp(-0.25, 0.55);
        self.poke_amp = self.poke_amp.clamp(-0.2, 0.65);
        if self.squash.abs() < 1e-4 && self.squash_vel.abs() < 1e-3 {
            self.squash = 0.0;
            self.squash_vel = 0.0;
        }
    }
}
