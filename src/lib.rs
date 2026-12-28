//! Mirage engine: shared core for the Android app and the desktop / PC VR app.

pub mod app;
pub mod geometry;
pub mod grass;
pub mod physics;
pub mod platform;
pub mod render;
pub mod scene;
pub mod selftest;
pub mod soft;
pub mod tree;
pub mod ui;
#[cfg(feature = "vr")]
pub mod vr;

pub fn engine_version() -> &'static str {
    "0.1.0"
}
