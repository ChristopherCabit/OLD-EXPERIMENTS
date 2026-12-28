//! Editor state, egui UI, touch/mouse camera controls, picking and simulation controls.

use crate::geometry::{self, import_model, ray_aabb, ray_sphere};
use crate::physics::Sim;
use crate::render::{Camera, RenderOptions};
use crate::scene::*;
use egui::{Align2, Color32, Pos2, Rect, RichText, Sense};
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

pub const ACCENT: Color32 = Color32::from_rgb(255, 162, 62);
pub const ACCENT2: Color32 = Color32::from_rgb(86, 214, 198);
pub const SUBTEXT: Color32 = Color32::from_rgb(152, 160, 176);
const PANEL_BG: Color32 = Color32::from_rgb(16, 18, 24);
const WARN: Color32 = Color32::from_rgb(255, 110, 100);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Build,
    Simulate,
}

#[derive(Clone, Copy)]
struct Pick {
    id: u32,
    point: Vec3,
    dir: Vec3,
}

enum PressState {
    Idle,
    Pending { pos: Pos2, hit: Option<Pick>, aspect: f32 },
    Orbit,
    Pan,
    Gizmo {
        obj_id: u32,
        axis: usize,
        start_pos: Vec3,
        axis_px_per_world: Vec2,
    },
    Grab {
        plane_point: Vec3,
        plane_normal: Vec3,
        moved: bool,
    },
}

/// Touch gesture state for the 3D view. Fingers are tracked from raw touch
/// events, so one finger orbits, one finger on a ball drags it, and two
/// fingers pinch to zoom and slide to pan.
enum TouchState {
    None,
    Down {
        id: u64,
        start: Pos2,
        time: Instant,
        hit: Option<Pick>,
    },
    Orbit {
        id: u64,
        last: Pos2,
    },
    Grab {
        id: u64,
        plane_point: Vec3,
        plane_normal: Vec3,
        start: Pos2,
        dragged: f32,
    },
    Gizmo {
        id: u64,
        obj_id: u32,
        axis: usize,
        start_pos: Vec3,
        axis_px_per_world: Vec2,
        start: Pos2,
        rect: Rect,
        aspect: f32,
    },
    Pinch {
        ids: [u64; 2],
        prev_mid: Pos2,
        prev_dist: f32,
    },
    Consumed,
}

enum InspectorAction {
    Delete,
    Duplicate,
    Split,
    Focus,
}

pub struct Editor {
    pub scene: Scene,
    pub camera: Camera,
    pub selected: Option<u32>,
    pub mode: Mode,
    pub paused: bool,
    pub sim: Option<Sim>,
    pub spawn: HashMap<u32, (Vec3, Quat)>,
    pub undo: Vec<Scene>,
    pub redo: Vec<Scene>,
    scene_before: Option<Scene>,
    ui_edit_active: bool,
    ui_changed: bool,
    pub inspector_open: bool,
    pub menu_open: bool,
    pub import_open: bool,
    pub help_open: bool,
    pub file_dir: String,
    pub file_list: Vec<(String, PathBuf)>,
    pub toasts: Vec<(String, f32)>,
    pub show_colliders: bool,
    pub light_volumes: bool,
    pub old_lighting: bool,
    pub shape_path: bool,
    pub time: f32,
    pub fps: f32,
    last_frame: Option<Instant>,
    press: PressState,
    /// Screen area of the 3D view (points), updated every UI frame.
    pub viewport_rect: Rect,
    using_touch: bool,
    /// On-screen joysticks (touch only): left moves, right looks around.
    joy_move_id: Option<u64>,
    joy_move: Vec2,
    joy_move_cur: Vec2,
    joy_look_id: Option<u64>,
    joy_look: Vec2,
    joy_look_cur: Vec2,
    touches: Vec<(u64, Pos2)>,
    touch: TouchState,
    last_tap: Option<(Pos2, Instant)>,
    pub mobile: bool,
    pub pending_pick: Option<std::sync::mpsc::Receiver<Result<(String, Vec<u8>), String>>>,
    pub held_pick_result: Option<Result<(String, Vec<u8>), String>>,
    pub demo_asset: &'static [u8],
    pub demo_asset_name: &'static str,
    /// Touch / grab radius on screen (points). What sits inside this circle
    /// under the finger is what gets grabbed; smaller fingers pick less.
    pub finger_px: f32,
    /// true = dragging grabs objects (leaves, grass, balls); false = Looking
    /// mode, where dragging always moves the camera.
    pub grab_tool: bool,
}

impl Editor {
    pub fn new(ctx: &egui::Context) -> Self {
        setup_style(ctx);
        // Start simple: the Bounce Room (boxes, balls, jello). The Forest Room
        // with its full grass field is the final showcase, picked from the menu.
        let scene = Scene::bounce_room();
        let mut camera = Camera {
            target: Vec3::new(0.0, 1.05, -0.15),
            yaw: 0.72,
            pitch: 0.29,
            dist: 3.55,
            ..Camera::default()
        };
        camera.fit_room(&scene);
        let mut ed = Self {
            scene,
            camera,
            selected: None,
            mode: Mode::Build,
            paused: false,
            sim: None,
            spawn: HashMap::new(),
            undo: Vec::new(),
            redo: Vec::new(),
            scene_before: None,
            ui_edit_active: false,
            ui_changed: false,
            inspector_open: false,
            menu_open: false,
            import_open: false,
            help_open: false,
            file_dir: String::new(),
            file_list: Vec::new(),
            toasts: Vec::new(),
            show_colliders: false,
            light_volumes: true,
            old_lighting: true,
            shape_path: false,
            time: 0.0,
            fps: 60.0,
            last_frame: None,
            press: PressState::Idle,
            viewport_rect: Rect::from_min_size(Pos2::ZERO, egui::vec2(1.0, 1.0)),
            using_touch: cfg!(target_os = "android"),
            joy_move_id: None,
            joy_move: Vec2::ZERO,
            joy_move_cur: Vec2::ZERO,
            joy_look_id: None,
            joy_look: Vec2::ZERO,
            joy_look_cur: Vec2::ZERO,
            touches: Vec::new(),
            touch: TouchState::None,
            last_tap: None,
            mobile: false,
            pending_pick: None,
            held_pick_result: None,
            demo_asset: DEMO_ASSET,
            demo_asset_name: DEMO_ASSET_NAME,
            finger_px: 14.0,
            grab_tool: true,
        };
        ed.file_dir = crate::platform::default_models_dir().to_string_lossy().to_string();
        ed.refresh_files();
        // Start directly in the first test: the ball falls, bounces, and you can
        // grab it at once. Build mode is one tap away in the top bar.
        ed.request_mode(Mode::Simulate);
        ed.toast("Forest Room ready. Yank a leaf from its stem, or grab the ball, then let go to throw it.");
        ed
    }

    pub fn toast(&mut self, msg: &str) {
        self.toasts.push((msg.to_string(), 4.0));
        if self.toasts.len() > 4 {
            self.toasts.remove(0);
        }
    }

    pub fn push_undo(&mut self) {
        let snap = self.scene_before.take().unwrap_or_else(|| self.scene.clone());
        self.undo.push(snap);
        if self.undo.len() > 40 {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.scene_before = Some(self.scene.clone());
        self.ui_changed = false;
    }

    fn undo(&mut self) {
        if let Some(prev) = self.undo.pop() {
            let cur = self.scene.clone();
            self.redo.push(cur);
            self.scene = prev;
            if let Some(id) = self.selected {
                if self.scene.find(id).is_none() {
                    self.selected = None;
                }
            }
            self.ui_changed = false;
        }
    }

    fn redo(&mut self) {
        if let Some(next) = self.redo.pop() {
            self.undo.push(self.scene.clone());
            self.scene = next;
            self.ui_changed = false;
        }
    }

    pub fn refresh_files(&mut self) {
        self.file_list.clear();
        let dir = PathBuf::from(&self.file_dir);
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if !p.is_file() {
                    continue;
                }
                let ext = p
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if ext == "glb" || ext == "gltf" || ext == "obj" {
                    if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                        self.file_list.push((name.to_string(), p.clone()));
                    }
                }
            }
        }
        self.file_list.sort_by(|a, b| a.0.cmp(&b.0));
    }

    // ------------------------------------------------------------------
    // Modes and simulation
    // ------------------------------------------------------------------

    pub fn request_mode(&mut self, new_mode: Mode) {
        if new_mode == self.mode {
            return;
        }
        self.press = PressState::Idle;
        self.touch = TouchState::None;
        self.touches.clear();
        self.last_tap = None;
        match new_mode {
            Mode::Simulate => {
                self.spawn.clear();
                for o in &self.scene.objects {
                    self.spawn.insert(o.id, (o.pos, o.rot));
                }
                for o in &mut self.scene.objects {
                    o.jiggle = Default::default();
                }
                self.sim = Some(Sim::start(&self.scene));
                self.mode = Mode::Simulate;
                self.paused = false;
                self.toast("Simulating. Hold the ball to grab it, move, then let go to throw.");
            }
            Mode::Build => {
                self.stop_sim();
            }
        }
    }

    fn stop_sim(&mut self) {
        self.mode = Mode::Build;
        self.sim = None;
        self.paused = false;
        let ids: Vec<u32> = self.spawn.keys().copied().collect();
        for id in ids {
            if let (Some(o), Some((p, r))) = (self.scene.find_mut(id), self.spawn.get(&id).copied()) {
                o.pos = p;
                o.rot = r;
                o.jiggle = Default::default();
            }
        }
        self.spawn.clear();
    }

    fn reset_sim(&mut self) {
        let ids: Vec<u32> = self.spawn.keys().copied().collect();
        for id in ids {
            if let (Some(o), Some((p, r))) = (self.scene.find_mut(id), self.spawn.get(&id).copied()) {
                o.pos = p;
                o.rot = r;
                o.jiggle = Default::default();
            }
        }
        self.sim = Some(Sim::start(&self.scene));
        self.paused = false;
    }

    fn spawn_ball(&mut self) {
        let fwd = self.camera.forward();
        let mut pos = self.camera.eye() + fwd * 0.9;
        let bx = (self.camera.room_half[0] - 0.7).max(0.5);
        let bz = (self.camera.room_half[1] - 0.7).max(0.5);
        pos.x = pos.x.clamp(-bx, bx);
        pos.y = pos.y.clamp(0.6, (self.camera.room_h - 0.6).max(1.0));
        pos.z = pos.z.clamp(-bz, bz);
        // Add to scene, then to the running sim.
        let id = self.scene.add_ball(pos);
        if let Some(o) = self.scene.find(id) {
            self.spawn.insert(id, (o.pos, o.rot));
        }
        if let Some(sim) = self.sim.as_mut() {
            sim.attach_ball(&mut self.scene, id, pos);
        }
        self.selected = Some(id);
        self.toast("Rubber ball spawned.");
    }

    // ------------------------------------------------------------------
    // Picking + pokes
    // ------------------------------------------------------------------

    fn pick(&self, origin: Vec3, dir: Vec3) -> Option<Pick> {
        let mut best: Option<(u32, Vec3, f32)> = None;
        for o in &self.scene.objects {
            if !o.visible {
                continue;
            }
            let hit = if o.deform == DeformKind::Ball {
                ray_sphere(origin, dir, o.pos, o.world_radius()).map(|t| (origin + dir * t, t))
            } else {
                let (mn, mx) = o.world_aabb();
                ray_aabb(origin, dir, mn, mx).map(|t| (origin + dir * t, t))
            };
            if let Some((p, t)) = hit {
                if t > 0.01 && best.map(|b| t < b.2).unwrap_or(true) {
                    best = Some((o.id, p, t));
                }
            }
        }
        best.map(|(id, point, _)| Pick { id, point, dir })
    }

    fn poke_object(&mut self, pick: Pick) {
        let mut msg: Option<String> = None;
        let Some(obj) = self.scene.find_mut(pick.id) else { return };
        match obj.physics {
            PhysicsKind::Jello => {
                let local = obj.rot.inverse() * ((pick.point - obj.pos) / obj.scale.max(Vec3::splat(1e-4)));
                obj.jiggle.kick_poke(local, pick.dir, obj.rot, 3.4);
                msg = Some("Jello poked!".into());
            }
            PhysicsKind::Dynamic => {
                let impulse = pick.dir * obj.mass.max(0.1) * 2.2;
                if let Some(sim) = self.sim.as_mut() {
                    sim.impulse(pick.id, impulse, pick.point);
                }
            }
            PhysicsKind::Parallax => msg = Some("Parallax panel: fake visuals, real box collider.".into()),
            _ => {}
        }
        if let Some(m) = msg {
            self.toast(&m);
        }
    }

    fn import_origin(&self) -> Vec3 {
        if self.scene.objects.iter().any(|o| o.kind == ObjKind::Room) {
            Vec3::new(0.0, 0.0, -0.9)
        } else {
            Vec3::ZERO
        }
    }

    fn do_import(&mut self, name: &str, bytes: &[u8]) {
        if self.mode == Mode::Simulate {
            self.stop_sim();
        }
        match import_model(name, bytes) {
            Ok(parts) => {
                self.push_undo();
                let origin = self.import_origin();
                let ids = self.scene.add_imported(&parts, origin);
                self.selected = ids.first().copied();
                self.inspector_open = true;
                self.import_open = false;
                let msg = format!(
                    "Imported {name}: {} section(s). Each section has its own physics.",
                    ids.len()
                );
                self.toast(&msg);
            }
            Err(e) => self.toast(&format!("Import failed: {e}")),
        }
    }

    // ------------------------------------------------------------------
    // Per-frame update from the app
    // ------------------------------------------------------------------

    pub fn tick(&mut self, dt: f32) {
        self.time += dt;
        // Pick result from Android file chooser.
        if let Some(rx) = &self.pending_pick {
            if let Ok(res) = rx.try_recv() {
                self.pending_pick = None;
                match res {
                    Ok((name, bytes)) => self.do_import(&name, &bytes),
                    Err(e) => self.toast(&format!("File pick failed: {e}")),
                }
            }
        }
        self.camera.fit_room(&self.scene);
        if self.mode == Mode::Simulate && !self.paused {
            if let Some(sim) = self.sim.as_mut() {
                sim.step(&mut self.scene, dt);
            }
        }
        for o in &mut self.scene.objects {
            let (k, c) = (o.jello.stiffness, o.jello.damping);
            o.jiggle.update(dt, k, c);
        }
        for t in &mut self.toasts {
            t.1 -= dt;
        }
        self.toasts.retain(|t| t.1 > 0.0);
        // Keep the camera inside the room (bounds come from the room walls).
        if self.camera.inside_room {
            let hx = self.camera.room_half[0];
            let hz = self.camera.room_half[1];
            let tx = (hx - 0.8).max(0.5);
            let tz = (hz - 0.8).max(0.5);
            self.camera.target.x = self.camera.target.x.clamp(-tx, tx);
            self.camera.target.y = self.camera.target.y.clamp(0.15, (self.camera.room_h - 0.7).max(0.3));
            self.camera.target.z = self.camera.target.z.clamp(-tz, tz);
            let max_dist = ((hx * hx + hz * hz).sqrt() * 0.85).max(5.6);
            self.camera.dist = self.camera.dist.clamp(0.85, max_dist);
            self.camera.pitch = self.camera.pitch.clamp(-0.85, 1.25);
        }
    }

    pub fn render_options(&self) -> RenderOptions {
        RenderOptions {
            selected: self.selected,
            held_id: self.sim.as_ref().and_then(|s| s.held_id()),
            show_grid: true,
            show_colliders: self.show_colliders,
            light_volumes: self.light_volumes,
            old_lighting: self.old_lighting,
            shape_path: self.shape_path,
            time: self.time,
        }
    }

    // ------------------------------------------------------------------
    // UI
    // ------------------------------------------------------------------

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let now = Instant::now();
        // Raw frame time for the FPS meter (not clamped to 50 ms, so slow
        // frames show their real rate), separate from the clamped step time.
        let raw_dt = self
            .last_frame
            .map(|t| (now - t).as_secs_f32())
            .unwrap_or(1.0 / 60.0);
        let dt = raw_dt.clamp(0.0, 0.05);
        self.last_frame = Some(now);
        if raw_dt > 0.0001 {
            let inst = 1.0 / raw_dt.min(4.0);
            self.fps = self.fps * 0.88 + inst * 0.12;
        }
        self.mobile = ctx.content_rect().width() < 760.0;

        // Undo baseline: snapshot while no edit is in progress.
        if !self.ui_edit_active {
            self.scene_before = Some(self.scene.clone());
            self.ui_changed = false;
        }

        self.ui_topbar(ui);
        self.ui_dock(ui);
        self.ui_inspector(ui);
        self.ui_viewport(ui);
        self.update_joysticks(dt);
        self.scene.stream_infinite(self.camera.eye());
        self.ui_windows(&ctx);
        self.ui_toasts(&ctx);

        // One undo entry per edit gesture (drag or focus).
        if self.ui_changed && !self.ui_edit_active {
            if let Some(before) = self.scene_before.take() {
                self.undo.push(before);
                if self.undo.len() > 40 {
                    self.undo.remove(0);
                }
                self.redo.clear();
            }
            self.ui_edit_active = true;
        }
        let steady = ctx.input(|i| !i.pointer.any_down()) && ctx.memory(|m| m.focused().is_none());
        if steady {
            self.ui_edit_active = false;
            self.ui_changed = false;
        }
    }

    fn ui_topbar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("topbar")
            .exact_size(46.0)
            .frame(egui::Frame::NONE.fill(PANEL_BG).inner_margin(egui::Margin::symmetric(10, 4)))
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new("◆ MIRAGE").strong().size(16.0).color(ACCENT));
                    ui.add_space(4.0);
                    let mut new_mode = self.mode;
                    if ui
                        .selectable_label(self.mode == Mode::Build, RichText::new("Build").strong())
                        .clicked()
                    {
                        new_mode = Mode::Build;
                    }
                    if ui
                        .selectable_label(self.mode == Mode::Simulate, RichText::new("▶ Simulate").strong())
                        .clicked()
                    {
                        new_mode = Mode::Simulate;
                    }
                    if new_mode != self.mode {
                        self.request_mode(new_mode);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let label = if self.inspector_open { "✕" } else { "☰" };
                        if ui
                            .button(RichText::new(label).size(17.0))
                            .on_hover_text("Inspector & scene list")
                            .clicked()
                        {
                            self.inspector_open = !self.inspector_open;
                        }
                        // Always-visible FPS meter (green good, yellow ok, red slow).
                        let fps_col = if self.fps >= 50.0 {
                            Color32::from_rgb(110, 225, 110)
                        } else if self.fps >= 28.0 {
                            Color32::from_rgb(250, 205, 90)
                        } else {
                            Color32::from_rgb(245, 95, 85)
                        };
                        ui.label(
                            RichText::new(format!("{:.0} FPS", self.fps))
                                .strong()
                                .color(fps_col),
                        )
                        .on_hover_text(format!(
                            "Frames per second (smoothed) · {:.1} ms per frame",
                            1000.0 / self.fps.max(0.1)
                        ));
                        if ui
                            .add_enabled(!self.redo.is_empty(), egui::Button::new("↷"))
                            .on_hover_text("Redo")
                            .clicked()
                        {
                            self.redo();
                        }
                        if ui
                            .add_enabled(!self.undo.is_empty(), egui::Button::new("↶"))
                            .on_hover_text("Undo")
                            .clicked()
                        {
                            self.undo();
                        }
                    });
                });
            });
    }

    fn ui_dock(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("dock")
            .frame(egui::Frame::NONE.fill(PANEL_BG).inner_margin(egui::Margin::symmetric(10, 6)))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    let mut pick: Option<u8> = None;
                    ui.menu_button("🗂 Scene ▾", |ui| {
                        if ui.button("🏀 Bounce Room").clicked() {
                            pick = Some(0);
                            ui.close();
                        }
                        if ui.button("🌲 Forest Room").clicked() {
                            pick = Some(1);
                            ui.close();
                        }
                        if ui.button("🌍 Infinite Meadow").clicked() {
                            pick = Some(3);
                            ui.close();
                        }
                        if ui.button("Empty scene").clicked() {
                            pick = Some(2);
                            ui.close();
                        }
                    });
                    if let Some(p) = pick {
                        self.load_preset(p);
                    }
                    if self.mode == Mode::Build {
                        if ui.button("📂 Import").clicked() {
                            self.import_open = true;
                            self.refresh_files();
                        }
                        if ui.button("🗂 File & Add").clicked() {
                            self.menu_open = true;
                        }
                    } else {
                        let pause_label = if self.paused { "▶ Resume" } else { "⏸ Pause" };
                        if ui.button(pause_label).clicked() {
                            self.paused = !self.paused;
                        }
                        if ui.button("⟲ Reset").clicked() {
                            self.reset_sim();
                        }
                        if ui.button("● Spawn Ball").clicked() {
                            self.spawn_ball();
                        }
                    }
                    if ui.button("−").on_hover_text("Zoom out").clicked() {
                        self.camera.zoom(1.12);
                    }
                    if ui.button("＋").on_hover_text("Zoom in").clicked() {
                        self.camera.zoom(1.0 / 1.12);
                    }
                    if ui.button("⌂").on_hover_text("Reset view").clicked() {
                        let sel = self.selected.and_then(|id| self.scene.find(id));
                        if let Some(o) = sel {
                            self.camera.target = o.pos;
                            if self.camera.target.y < 0.2 {
                                self.camera.target.y = 0.5;
                            }
                        } else {
                            self.camera = Camera { inside_room: self.camera.inside_room, ..Camera::default() };
                        }
                    }
                    ui.toggle_value(&mut self.show_colliders, "⬚ Colliders");
                    ui.toggle_value(&mut self.light_volumes, "✨ Raster Light")
                        .on_hover_text("Rasterizer light volumes: sun shafts, lamp halo and pool. With Old Light off, these light the scene alone.");
                    ui.toggle_value(&mut self.old_lighting, "☀ Old Light")
                        .on_hover_text("Old shader lighting: sun, ambient, lamp and shadow map inside the surface shaders. Turn off for raster-only lighting.");
                    ui.toggle_value(&mut self.shape_path, "△ Shape Path")
                        .on_hover_text("Triangle-free prototype: a compute shader rasterizes analytic shapes into the image. Works in every scene. Grass uses tuft quads with procedural blade cutouts near you and procedural grass ground beyond; trees use trunk boxes, core spheres and leaf-cluster quads with procedural leaf cutouts. Skips the old scene pass and the light volumes.");
                    ui.separator();
                    if ui
                        .selectable_label(!self.grab_tool, "👁 Look")
                        .on_hover_text("Drag always moves the camera. Nothing is grabbed.")
                        .clicked()
                        && self.grab_tool
                    {
                        self.grab_tool = false;
                        self.toast("Look mode: drag to look around.");
                    }
                    if ui
                        .selectable_label(self.grab_tool, "✋ Grab")
                        .on_hover_text("Drag grabs what is under the finger: leaves, grass, balls.")
                        .clicked()
                        && !self.grab_tool
                    {
                        self.grab_tool = true;
                        self.toast("Grab mode: press and hold leaves, grass or balls.");
                    }
                    if ui.button("?").on_hover_text("Help").clicked() {
                        self.help_open = true;
                    }
                    if self.mode == Mode::Simulate {
                        if let Some(sim) = &self.sim {
                            ui.separator();
                            ui.label(
                                RichText::new(format!(
                                    "bounces {} · last hit {:.1} m/s · FPS {:.0}",
                                    sim.bounce_count, sim.last_impact_speed, self.fps
                                ))
                                .small()
                                .color(ACCENT2),
                            );
                        }
                    }
                });
                if self.mode == Mode::Simulate {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new("Grab mode: press and hold leaves, grass or balls, move, then let go to throw. Look mode: drag always moves the camera. On a touch screen: left stick MOVE, right stick LOOK, both together; two fingers on the view still pan and pinch to zoom. Zoom in for one leaf or blade.")
                                .small()
                                .color(SUBTEXT),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Finger size").small().color(SUBTEXT));
                        ui.add(egui::Slider::new(&mut self.finger_px, 4.0..=40.0).show_value(false));
                        ui.label(
                            RichText::new(format!(
                                "{:.0} pt · smaller finger grabs fewer leaves",
                                self.finger_px
                            ))
                            .small()
                            .color(SUBTEXT),
                        );
                    });
                } else {
                    ui.label(
                        RichText::new("Drag: look around · Two fingers: pan and pinch to zoom · Tap: select · Double-tap the jello cube to poke it · Touch: sticks MOVE and LOOK")
                            .small()
                            .color(SUBTEXT),
                    );
                }
            });
    }

    fn ui_viewport(&mut self, ui: &mut egui::Ui) {
        {
                let rect = ui.available_rect_before_wrap();
                if rect.width() < 10.0 || rect.height() < 10.0 {
                    return;
                }
                let aspect = rect.width() / rect.height().max(1.0);
                let _resp = ui.allocate_rect(rect, Sense::click_and_drag());
                self.viewport_rect = rect;

                // Touch devices use their own gesture handler. The pointer events
                // that egui-winit fakes for touch only follow one finger and have
                // no pinch or two-finger pan, so they are ignored here.
                let events = ui.input(|i| i.events.clone());
                for ev in &events {
                    if let egui::Event::Touch { phase, .. } = ev {
                        if matches!(phase, egui::TouchPhase::Start) {
                            self.using_touch = true;
                        }
                    }
                }
                if self.using_touch {
                    self.touch_viewport(rect, aspect, &events);
                    if self.mode == Mode::Build {
                        self.draw_gizmo(ui, rect, aspect);
                    }
                    self.draw_joysticks(ui, rect);
                    return;
                }

                let (pointer_pos, pressed, released, delta, shift, zoom_delta, scroll_y) = ui.input(|i| {
                    (
                        i.pointer.interact_pos(),
                        i.pointer.any_pressed(),
                        i.pointer.any_released(),
                        i.pointer.delta(),
                        i.modifiers.shift,
                        i.zoom_delta(),
                        i.smooth_scroll_delta.y,
                    )
                });
                let inside = pointer_pos.map(|p| rect.contains(p)).unwrap_or(false);

                if inside && (zoom_delta - 1.0).abs() > 1e-3 {
                    self.camera.zoom(1.0 / zoom_delta);
                }
                if inside && scroll_y.abs() > 0.01 && !shift {
                    self.camera.zoom((-scroll_y * 0.0022).exp());
                }

                // Press
                if pressed && inside && self.press_is_idle() {
                    if let Some(pos) = pointer_pos {
                        let ndc = to_ndc(pos, rect);
                        let (ro, rd) = self.camera.ray(ndc, aspect);
                        let hit = self.pick(ro, rd);
                        match self.mode {
                            Mode::Simulate => {
                                let mut grabbed = false;
                                if self.grab_tool {
                                    // Canopy first: any leaf in the dense canopy can be
                                    // yanked off into a physics body.
                                    if let Some((_lid, leaf_pos)) = self.grab_canopy_leaf(ro, rd, pos, rect, aspect) {
                                        self.press = PressState::Grab {
                                            plane_point: leaf_pos,
                                            plane_normal: self.camera.forward(),
                                            moved: false,
                                        };
                                        grabbed = true;
                                    }
                                    // Generous pick: balls are small on screen, so accept
                                    // a press near the ball as a grab attempt.
                                    if !grabbed {
                                        if let Some(pk) = self.pick_for_grab(ro, rd, pos, rect, aspect) {
                                            let obj_pos = self.scene.find(pk.id).map(|o| o.pos).unwrap_or(pk.point);
                                            let ok = self.sim.as_mut().map(|s| s.grab(&self.scene, pk.id, pk.point)).unwrap_or(false);
                                            if ok {
                                                self.selected = Some(pk.id);
                                                self.press = PressState::Grab {
                                                    plane_point: obj_pos,
                                                    plane_normal: self.camera.forward(),
                                                    moved: false,
                                                };
                                                grabbed = true;
                                            }
                                        }
                                    }
                                    // Finally the grass under the finger.
                                    if !grabbed {
                                        if let Some((_bid, blade_pos)) = self.grab_grass(ro, rd, pos, rect, aspect) {
                                            self.press = PressState::Grab {
                                                plane_point: blade_pos,
                                                plane_normal: self.camera.forward(),
                                                moved: false,
                                            };
                                            grabbed = true;
                                        }
                                    }
                                }
                                if !grabbed {
                                    self.press = PressState::Pending { pos, hit, aspect };
                                }
                            }
                            Mode::Build => {
                                if let Some((obj_id, axis, axis_px_per_world)) = self.hit_gizmo(pos, rect, aspect) {
                                    let start_pos = self.scene.find(obj_id).map(|o| o.pos).unwrap_or(Vec3::ZERO);
                                    self.push_undo();
                                    self.press = PressState::Gizmo {
                                        obj_id,
                                        axis,
                                        start_pos,
                                        axis_px_per_world,
                                    };
                                    self.selected = Some(obj_id);
                                } else {
                                    self.press = PressState::Pending { pos, hit, aspect };
                                }
                            }
                        }
                    }
                }

                // Drag
                let d = Vec2::new(delta.x, delta.y);
                let mut next_press: Option<PressState> = None;
                match &mut self.press {
                    PressState::Pending { pos, .. } => {
                        if let Some(p) = pointer_pos {
                            if d.length() > 0.0 && (p - *pos).length() > 5.0 {
                                next_press = Some(if shift { PressState::Pan } else { PressState::Orbit });
                                if shift {
                                    self.camera.pan(d.x, d.y);
                                } else {
                                    self.camera.orbit(d.x, d.y);
                                }
                            }
                        }
                    }
                    PressState::Orbit => {
                        self.camera.orbit(d.x, d.y);
                    }
                    PressState::Pan => {
                        self.camera.pan(d.x, d.y);
                    }
                    PressState::Gizmo {
                        obj_id,
                        axis,
                        start_pos,
                        axis_px_per_world,
                    } => {
                        let l2 = axis_px_per_world.length_squared().max(1e-3);
                        let wdelta = d.dot(*axis_px_per_world) / l2;
                        let av = axis_vec(*axis);
                        let mut new_pos = *start_pos + av * wdelta;
                        if self.camera.inside_room {
                            new_pos.x = new_pos.x.clamp(-2.7, 2.7);
                            new_pos.y = new_pos.y.clamp(0.05, 3.0);
                            new_pos.z = new_pos.z.clamp(-2.7, 2.7);
                        }
                        if let Some(o) = self.scene.find_mut(*obj_id) {
                            o.pos = new_pos;
                        }
                    }
                    PressState::Grab {
                        plane_point,
                        plane_normal,
                        moved,
                    } => {
                        if d.length() > 0.0 {
                            *moved = true;
                        }
                        if let Some(pos) = pointer_pos {
                            let ndc = to_ndc(pos, rect);
                            let (ro, rd) = self.camera.ray(ndc, aspect);
                            if let Some(sim) = self.sim.as_mut() {
                                sim.drag_held_on_plane(ro, rd, *plane_point, *plane_normal);
                            }
                        }
                    }
                    PressState::Idle => {}
                }
                if let Some(np) = next_press {
                    self.press = np;
                }

                // Release
                if released && !matches!(self.press, PressState::Idle) {
                    let old = std::mem::replace(&mut self.press, PressState::Idle);
                    match old {
                        PressState::Pending { hit, aspect, .. } => {
                            if let Some(mut pk) = hit {
                                // Recompute ray from current camera for a clean poke direction.
                                if let Some(pos) = pointer_pos {
                                    let (ro, rd) = self.camera.ray(to_ndc(pos, rect), aspect);
                                    let _ = ro;
                                    if rd.length_squared() > 0.5 {
                                        pk.dir = rd;
                                    }
                                }
                                self.selected = Some(pk.id);
                                self.inspector_open = true;
                                self.poke_object(pk);
                            } else if self.mode == Mode::Build {
                                self.selected = None;
                            }
                        }
                        PressState::Grab { moved, .. } => {
                            let fwd = self.camera.forward();
                            // A simple click lets go gently; only a real drag throws.
                            let extra = if moved { 2.2 } else { 0.0 };
                            if let Some(sim) = self.sim.as_mut() {
                                sim.release(&mut self.scene, fwd, extra);
                            }
                            self.toast(if moved { "Thrown forward!" } else { "Let go." });
                        }
                        _ => {}
                    }
                }

                // Gizmo overlay (Build mode, selected object).
                if self.mode == Mode::Build {
                    self.draw_gizmo(ui, rect, aspect);
                }
        }
    }

    /// In Simulate mode, grab the canopy leaves that sit under the finger on
    /// screen: every live leaf whose projected position falls inside a circle
    /// of radius `finger_px` around the touch point (plus half the leaf size)
    /// and close to the depth of the leaf hit by the pick ray. Zoomed in close,
    /// only the leaf under the finger fits inside the circle, so one leaf is
    /// yanked; far away a whole clump is yanked. A smaller finger size picks
    /// fewer leaves. Returns (held leaf id, held leaf position).
    fn grab_canopy_leaf(&mut self, ro: Vec3, rd: Vec3, pos: Pos2, rect: Rect, aspect: f32) -> Option<(u32, Vec3)> {
        let (ti, li, point) = self.scene.pick_foliage(ro, rd, 60.0)?;
        let eye = self.camera.eye();
        let hit_t = (point - eye).dot(rd).max(0.05);
        let vp = self.camera.view_proj(aspect);
        let finger = self.finger_px.max(1.0);
        // World radius of the finger circle at the hit depth, for a fast reject.
        let world_per_pt = 2.0 * (self.camera.fov * 0.5).tan() * hit_t / rect.height().max(1.0);
        let finger_world = finger * world_per_pt;
        let depth_win = 0.18 + 0.06 * hit_t;
        let cam_right = self.camera.right();
        // (screen distance, depth difference, tree index, leaf index)
        let mut cands: Vec<(f32, f32, usize, usize)> = Vec::new();
        for (t_i, tree) in self.scene.foliage.iter().enumerate() {
            for (l_i, leaf) in tree.leaves.iter().enumerate() {
                if !leaf.alive {
                    continue;
                }
                let vd = leaf.anchor - eye;
                let t = vd.dot(rd);
                if t < 0.05 {
                    continue;
                }
                let dd = (t - hit_t).abs();
                if dd > depth_win {
                    continue;
                }
                let ray_d = (vd - rd * t).length();
                if ray_d > finger_world * 1.6 + leaf.scale {
                    continue;
                }
                let Some(sp) = Self::project(leaf.anchor, vp, rect) else { continue };
                let to_finger = (sp - pos).length();
                let leaf_r = Self::project(leaf.anchor + cam_right * (leaf.scale * 0.5), vp, rect)
                    .map(|e| (e - sp).length())
                    .unwrap_or(0.0);
                if to_finger <= finger + leaf_r * 0.7 {
                    cands.push((to_finger, dd, t_i, l_i));
                }
            }
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        cands.truncate(24);
        let targets: Vec<(usize, usize)> = if cands.is_empty() {
            vec![(ti, li)]
        } else {
            cands.iter().map(|c| (c.2, c.3)).collect()
        };
        let sim = self.sim.as_mut()?;
        let mut yanked: Vec<(u32, Vec3, Vec3)> = Vec::new();
        for (n, &(t, l)) in targets.iter().enumerate() {
            let Some(id) = self.scene.yank_leaf(t, l) else { continue };
            if !sim.spawn_leaf(&self.scene, id) {
                continue;
            }
            let lp = self.scene.find(id).map(|o| o.pos).unwrap_or(point);
            // Small spread push for the extra leaves in the clump.
            let a = n as f32 * 2.399963 + 0.7;
            let push = Vec3::new(a.cos() * 0.45, 0.28, a.sin() * 0.45);
            yanked.push((id, lp, push));
        }
        let &(held_id, held_pos, _) = yanked.first()?;
        if !sim.grab(&self.scene, held_id, held_pos) {
            return None;
        }
        for &(id, lp, push) in yanked.iter().skip(1) {
            if let Some(o) = self.scene.find(id) {
                sim.impulse(id, push * o.mass.max(0.005), lp);
            }
        }
        self.selected = Some(held_id);
        if yanked.len() > 1 {
            self.toast(&format!("Yanked {} leaves off the tree!", yanked.len()));
        } else {
            self.toast("Leaf yanked off the tree!");
        }
        Some((held_id, held_pos))
    }

    /// Grab the grass blades under the finger on screen. Same screen-space
    /// finger circle as leaves: every live blade whose projected middle falls
    /// inside the circle (near the ground hit of the pick ray) is yanked, up
    /// to 16; the nearest one is held and the rest pop up and flutter down.
    /// Zoomed in close the circle is tiny, so one blade is grabbed. Returns
    /// (held blade id, blade position).
    fn grab_grass(&mut self, ro: Vec3, rd: Vec3, pos: Pos2, rect: Rect, aspect: f32) -> Option<(u32, Vec3)> {
        let field = (*self.scene.grass.clone()?);
        let eye = self.camera.eye();
        if rd.y > -0.02 {
            return None;
        }
        let t = (0.10 - eye.y) / rd.y;
        if t < 0.15 || t > 55.0 {
            return None;
        }
        let hit = eye + rd * t;
        let vp = self.camera.view_proj(aspect);
        let finger = self.finger_px.max(1.0);
        let world_per_pt = 2.0 * (self.camera.fov * 0.5).tan() * t / rect.height().max(1.0);
        let radius = finger * world_per_pt * 1.20 + 0.06;
        let c0x = ((hit.x - radius - field.origin_x) / field.cell).floor() as i32;
        let c1x = ((hit.x + radius - field.origin_x) / field.cell).ceil() as i32;
        let c0z = ((hit.z - radius - field.origin_z) / field.cell).floor() as i32;
        let c1z = ((hit.z + radius - field.origin_z) / field.cell).ceil() as i32;
        let cam_right = self.camera.right();
        // (screen distance, depth difference, blade index)
        let mut cands: Vec<(f32, f32, u32)> = Vec::new();
        for cz in c0z.max(0)..=c1z.min(field.cells_z as i32 - 1) {
            for cx in c0x.max(0)..=c1x.min(field.cells_x as i32 - 1) {
                let cell_id = cz as u32 * field.cells_x + cx as u32;
                let first = cell_id * field.per_cell;
                for k in 0..field.per_cell {
                    let idx = first + k;
                    if self.scene.blade_removed(idx) {
                        continue;
                    }
                    let Some(b) = field.blade(idx) else { continue };
                    let mid = b.base + Vec3::Y * (b.height * 0.45);
                    let vd = mid - eye;
                    let tt = vd.dot(rd);
                    if tt < 0.1 || (tt - t).abs() > 0.8 + 0.09 * t {
                        continue;
                    }
                    let Some(sp) = Self::project(mid, vp, rect) else { continue };
                    let d = (sp - pos).length();
                    let br = Self::project(mid + cam_right * (b.width * 0.5), vp, rect)
                        .map(|e| (e - sp).length())
                        .unwrap_or(0.0);
                    if d <= finger + br * 0.8 + 0.5 {
                        cands.push((d, (tt - t).abs(), idx));
                    }
                }
            }
        }
        if cands.is_empty() {
            return None;
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        cands.truncate(16);
        let sim = self.sim.as_mut()?;
        let mut yanked: Vec<(u32, Vec3, Vec3)> = Vec::new();
        for (n, &(_, _, idx)) in cands.iter().enumerate() {
            let Some(id) = self.scene.yank_blade(idx) else { continue };
            if !sim.spawn_blade(&self.scene, id) {
                continue;
            }
            let lp = self.scene.find(id).map(|o| o.pos).unwrap_or(hit);
            let a = n as f32 * 2.399963 + 0.4;
            let push = Vec3::new(a.cos() * 0.35, 0.45, a.sin() * 0.35);
            yanked.push((id, lp, push));
        }
        let &(held_id, held_pos, _) = yanked.first()?;
        if !sim.grab(&self.scene, held_id, held_pos) {
            return None;
        }
        for &(id, lp, push) in yanked.iter().skip(1) {
            if let Some(o) = self.scene.find(id) {
                sim.impulse(id, push * o.mass.max(0.003), lp);
            }
        }
        self.selected = Some(held_id);
        if yanked.len() > 1 {
            self.toast(&format!("Yanked {} blades of grass!", yanked.len()));
        } else {
            self.toast("Grass blade yanked!");
        }
        Some((held_id, held_pos))
    }

    /// Pick a dynamic object with some extra reach, so a finger can catch a ball.
    #[allow(clippy::too_many_arguments)]
    fn pick_for_grab(&self, origin: Vec3, dir: Vec3, pos: Pos2, rect: Rect, aspect: f32) -> Option<Pick> {
        if let Some(pk) = self.pick(origin, dir) {
            let is_dyn = self
                .scene
                .find(pk.id)
                .map(|o| o.physics == PhysicsKind::Dynamic)
                .unwrap_or(false);
            if is_dyn {
                return Some(pk);
            }
        }
        let mut best: Option<(u32, Vec3, f32)> = None;
        for o in &self.scene.objects {
            if !o.visible || o.physics != PhysicsKind::Dynamic {
                continue;
            }
            let hit = if o.deform == DeformKind::Ball {
                ray_sphere(origin, dir, o.pos, o.world_radius() + 0.22)
                    .map(|t| (origin + dir * t, t))
            } else {
                let (mn, mx) = o.world_aabb();
                ray_aabb(origin, dir, mn - Vec3::splat(0.12), mx + Vec3::splat(0.12))
                    .map(|t| (origin + dir * t, t))
            };
            if let Some((p, t)) = hit {
                if t > 0.01 && best.map(|b| t < b.2).unwrap_or(true) {
                    best = Some((o.id, p, t));
                }
            }
        }
        if let Some((id, point, _)) = best {
            return Some(Pick { id, point, dir });
        }
        // 3. Screen-space fallback: the nearest dynamic object whose projected
        //    center is close to the finger, with a touch-friendly radius. This
        //    makes the ball easy to catch even on a small phone view.
        let vp = self.camera.view_proj(aspect);
        let cam_right = self.camera.right();
        let mut nearest: Option<(u32, f32)> = None;
        for o in &self.scene.objects {
            if !o.visible || o.physics != PhysicsKind::Dynamic {
                continue;
            }
            let Some(sp) = Self::project(o.pos, vp, rect) else { continue };
            let d = (sp - pos).length();
            let r_screen = Self::project(o.pos + cam_right * o.world_radius(), vp, rect)
                .map(|e| (e - sp).length())
                .unwrap_or(20.0)
                .clamp(24.0, 96.0);
            let reach = r_screen + 28.0;
            if d < reach && nearest.map(|b| d < b.1).unwrap_or(true) {
                nearest = Some((o.id, d));
            }
        }
        let (id, _) = nearest?;
        let o = self.scene.find(id)?;
        let t = (o.pos - origin).dot(dir).max(0.05);
        Some(Pick { id, point: origin + dir * t, dir })
    }

    /// One-finger look: the scene follows the finger.
    fn touch_orbit(&mut self, dx: f32, dy: f32) {
        // Same first-person look as mouse drag and the LOOK stick:
        // drag right -> look right, drag down -> look down.
        self.camera.orbit(dx, dy);
    }

    /// A short tap only selects. A quick second tap on the jello cube pokes it.
    /// Tapping never throws or launches the ball.
    fn touch_tap(&mut self, rect: Rect, aspect: f32, pos: Pos2, hit: Option<Pick>) {
        let now = Instant::now();
        let is_double = self
            .last_tap
            .map(|(p, t)| now.duration_since(t).as_secs_f32() < 0.4 && (p - pos).length() < 48.0)
            .unwrap_or(false);
        if is_double {
            self.last_tap = None;
            if let Some(mut pk) = hit {
                if let Some(o) = self.scene.find(pk.id) {
                    if o.physics == PhysicsKind::Jello {
                        let (_, rd) = self.camera.ray(to_ndc(pos, rect), aspect);
                        if rd.length_squared() > 0.5 {
                            pk.dir = rd;
                        }
                        self.poke_object(pk);
                    }
                }
            }
            return;
        }
        self.last_tap = Some((pos, now));
        match hit {
            Some(pk) => self.selected = Some(pk.id),
            None => {
                if self.mode == Mode::Build {
                    self.selected = None;
                }
            }
        }
    }

    /// If a two-finger gesture starts while a ball is held, let go gently.
    fn cancel_touch_action(&mut self) {
        if let TouchState::Grab { .. } = self.touch {
            let fwd = self.camera.forward();
            if let Some(sim) = self.sim.as_mut() {
                sim.release(&mut self.scene, fwd, 0.0);
            }
        }
        self.touch = TouchState::None;
    }

    /// Apply the on-screen joysticks every frame: left stick walks (forward /
    /// back / strafe on the floor), right stick looks around (yaw / pitch).
    fn update_joysticks(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        // Short smooth ramp so the sticks feel steady and stop softly.
        let k = (dt * 16.0).clamp(0.0, 1.0);
        self.joy_move_cur += (self.joy_move - self.joy_move_cur) * k;
        self.joy_look_cur += (self.joy_look - self.joy_look_cur) * k;
        let dead = 0.06f32;
        if self.joy_move_cur.length() > dead {
            let v = self.joy_move_cur;
            // Screen up (negative y) is forward.
            self.camera.walk(v.x, -v.y, dt);
        }
        if self.joy_look_cur.length() > dead {
            let v = self.joy_look_cur;
            // First-person look: push right to look right, up to look up.
            self.camera.orbit(v.x * 280.0 * dt, v.y * 200.0 * dt);
        }
    }

    /// Draw the two touch joysticks over the 3D view.
    fn draw_joysticks(&self, ui: &mut egui::Ui, rect: Rect) {
        if !self.using_touch {
            return;
        }
        let (move_c, look_c, jr) = joystick_layout(rect);
        let painter = ui.painter_at(rect);
        let mut draw = |c: Pos2, v: Vec2, label: &str, active: bool| {
            let ring = if active { ACCENT } else { Color32::from_rgba_unmultiplied(255, 255, 255, 95) };
            painter.circle_filled(c, jr, Color32::from_black_alpha(78));
            painter.circle_stroke(c, jr, egui::Stroke::new(2.0, ring));
            let knob = Pos2::new(c.x + v.x * jr * 0.62, c.y + v.y * jr * 0.62);
            let knob_col = Color32::from_rgba_unmultiplied(255, 162, 62, if active { 225 } else { 135 });
            painter.circle_filled(knob, jr * 0.42, knob_col);
            painter.circle_stroke(
                knob,
                jr * 0.42,
                egui::Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 255, 255, 170)),
            );
            painter.text(
                Pos2::new(c.x, c.y + jr + 11.0),
                Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(11.0),
                Color32::from_rgba_unmultiplied(255, 255, 255, 175),
            );
        };
        draw(move_c, self.joy_move_cur, "MOVE", self.joy_move_id.is_some());
        draw(look_c, self.joy_look_cur, "LOOK", self.joy_look_id.is_some());
    }

    /// Touch gestures for the 3D view:
    /// - one finger on a joystick: move (left) or look (right)
    /// - one finger: tap (select), drag on empty space (look), drag a ball (hold it)
    /// - two fingers: pinch to zoom, slide both fingers to pan
    /// - drag a gizmo arrow in Build mode
    fn touch_viewport(&mut self, rect: Rect, aspect: f32, events: &[egui::Event]) {
        let (move_c, look_c, jr) = joystick_layout(rect);
        let stick_vec = |c: Pos2, p: Pos2| -> Vec2 {
            let mut v = Vec2::new((p.x - c.x) / jr, (p.y - c.y) / jr);
            if v.length() > 1.0 {
                v = v.normalize();
            }
            v
        };
        // 1. Update the fingers that started inside the 3D view.
        for ev in events {
            if let egui::Event::Touch { id, phase, pos, .. } = ev {
                let id = id.0;
                match phase {
                    egui::TouchPhase::Start => {
                        if rect.contains(*pos) {
                            // Fingers landing on a joystick belong to that stick
                            // and are not counted as camera gesture fingers, so
                            // two free fingers still pan and pinch as before.
                            if (pos.x - move_c.x).powi(2) + (pos.y - move_c.y).powi(2) <= (jr * 1.35).powi(2) {
                                self.touches.retain(|(i, _)| *i != id);
                                self.joy_move_id = Some(id);
                                self.joy_move = stick_vec(move_c, *pos);
                                continue;
                            }
                            if (pos.x - look_c.x).powi(2) + (pos.y - look_c.y).powi(2) <= (jr * 1.35).powi(2) {
                                self.touches.retain(|(i, _)| *i != id);
                                self.joy_look_id = Some(id);
                                self.joy_look = stick_vec(look_c, *pos);
                                continue;
                            }
                            self.touches.retain(|(i, _)| *i != id);
                            self.touches.push((id, *pos));
                            self.touches.sort_by_key(|(i, _)| *i);
                            // Android often delivers touch down + move (or up) in
                            // the same frame. Start the gesture right here so those
                            // events are not lost.
                            if self.touches.len() == 1
                                && matches!(self.touch, TouchState::None | TouchState::Consumed)
                            {
                                let (ro, rd) = self.camera.ray(to_ndc(*pos, rect), aspect);
                                let hit = self.pick(ro, rd);
                                self.touch = TouchState::Down {
                                    id,
                                    start: *pos,
                                    time: Instant::now(),
                                    hit,
                                };
                            }
                        }
                    }
                    egui::TouchPhase::Move => {
                        if self.joy_move_id == Some(id) {
                            self.joy_move = stick_vec(move_c, *pos);
                            continue;
                        }
                        if self.joy_look_id == Some(id) {
                            self.joy_look = stick_vec(look_c, *pos);
                            continue;
                        }
                        if let Some(t) = self.touches.iter_mut().find(|(i, _)| *i == id) {
                            t.1 = *pos;
                        }
                    }
                    egui::TouchPhase::End | egui::TouchPhase::Cancel => {
                        if self.joy_move_id == Some(id) {
                            self.joy_move_id = None;
                            self.joy_move = Vec2::ZERO;
                            continue;
                        }
                        if self.joy_look_id == Some(id) {
                            self.joy_look_id = None;
                            self.joy_look = Vec2::ZERO;
                            continue;
                        }
                        self.touches.retain(|(i, _)| *i != id);
                    }
                }
            }
        }
        self.touches.sort_by_key(|(i, _)| *i);
        let n = self.touches.len();

        // 2. Two or more fingers: pinch zoom + two-finger pan. The reference
        //    midpoint and distance reset when the finger pair changes, so the
        //    view never jumps.
        if n >= 2 {
            let (a_id, a) = self.touches[0];
            let (b_id, b) = self.touches[1];
            let mid = Pos2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
            let dist = (a - b).length().max(8.0);
            let same_pair = matches!(&self.touch, TouchState::Pinch { ids, .. } if *ids == [a_id, b_id]);
            if same_pair {
                if let TouchState::Pinch { prev_mid, prev_dist, .. } = &mut self.touch {
                    // Fingers apart -> dist grows -> zoom factor < 1 -> camera moves closer.
                    let zoom = (*prev_dist / dist).clamp(0.82, 1.22);
                    if (zoom - 1.0).abs() > 0.002 {
                        self.camera.zoom(zoom);
                    }
                    let d = mid - *prev_mid;
                    if d.length() > 0.01 {
                        self.camera.pan(d.x, d.y);
                    }
                    *prev_mid = mid;
                    *prev_dist = dist;
                }
            } else {
                self.cancel_touch_action();
                self.touch = TouchState::Pinch {
                    ids: [a_id, b_id],
                    prev_mid: mid,
                    prev_dist: dist,
                };
            }
            return;
        }

        // 3. No fingers left.
        if n == 0 {
            let old = std::mem::replace(&mut self.touch, TouchState::None);
            match old {
                TouchState::Down { start, time, hit, .. } => {
                    // A short, still touch is a tap. Long presses do nothing.
                    if time.elapsed().as_secs_f32() < 0.7 {
                        self.touch_tap(rect, aspect, start, hit);
                    }
                }
                TouchState::Grab { dragged, .. } => {
                    let fwd = self.camera.forward();
                    // A short grab with no real drag lets go gently; a drag throws.
                    let extra = if dragged > 14.0 { 2.0 } else { 0.0 };
                    if let Some(sim) = self.sim.as_mut() {
                        sim.release(&mut self.scene, fwd, extra);
                    }
                    self.toast(if extra > 0.0 { "Thrown forward!" } else { "Let go." });
                }
                _ => {}
            }
            return;
        }

        // 4. Exactly one finger is down.
        let (id, pos) = self.touches[0];
        let old = std::mem::replace(&mut self.touch, TouchState::None);
        match old {
            TouchState::Down { id: did, start, time, hit } => {
                if did != id {
                    return;
                }
                let moved = (pos - start).length();
                if moved < 10.0 {
                    // Wait for the finger to lift (tap) or move (drag).
                    self.touch = TouchState::Down { id, start, time, hit };
                    return;
                }
                let (ro, rd) = self.camera.ray(to_ndc(pos, rect), aspect);
                match self.mode {
                    Mode::Simulate => {
                        let mut grabbed = false;
                        if self.grab_tool {
                            if let Some((_lid, leaf_pos)) = self.grab_canopy_leaf(ro, rd, pos, rect, aspect) {
                                let plane_normal = self.camera.forward();
                                if let Some(sim) = self.sim.as_mut() {
                                    sim.drag_held_on_plane(ro, rd, leaf_pos, plane_normal);
                                }
                                self.touch = TouchState::Grab {
                                    id,
                                    plane_point: leaf_pos,
                                    plane_normal,
                                    start,
                                    dragged: moved,
                                };
                                return;
                            }
                            if let Some(pk) = self.pick_for_grab(ro, rd, pos, rect, aspect) {
                                let obj_pos = self.scene.find(pk.id).map(|o| o.pos).unwrap_or(pk.point);
                                let ok = self
                                    .sim
                                    .as_mut()
                                    .map(|s| s.grab(&self.scene, pk.id, pk.point))
                                    .unwrap_or(false);
                                if ok {
                                    self.selected = Some(pk.id);
                                    let plane_normal = self.camera.forward();
                                    if let Some(sim) = self.sim.as_mut() {
                                        sim.drag_held_on_plane(ro, rd, obj_pos, plane_normal);
                                    }
                                    self.touch = TouchState::Grab {
                                        id,
                                        plane_point: obj_pos,
                                        plane_normal,
                                        start,
                                        dragged: moved,
                                    };
                                    return;
                                }
                            }
                            if let Some((_bid, blade_pos)) = self.grab_grass(ro, rd, pos, rect, aspect) {
                                let plane_normal = self.camera.forward();
                                if let Some(sim) = self.sim.as_mut() {
                                    sim.drag_held_on_plane(ro, rd, blade_pos, plane_normal);
                                }
                                self.touch = TouchState::Grab {
                                    id,
                                    plane_point: blade_pos,
                                    plane_normal,
                                    start,
                                    dragged: moved,
                                };
                                return;
                            }
                        }
                        let _ = grabbed;
                        grabbed = false;
                        // Empty space: start looking around from this point.
                        let d = pos - start;
                        self.touch_orbit(d.x, d.y);
                        self.touch = TouchState::Orbit { id, last: pos };
                    }
                    Mode::Build => {
                        if let Some((obj_id, axis, px)) = self.hit_gizmo(start, rect, aspect) {
                            let start_pos = self.scene.find(obj_id).map(|o| o.pos).unwrap_or(Vec3::ZERO);
                            self.push_undo();
                            self.selected = Some(obj_id);
                            self.touch = TouchState::Gizmo {
                                id,
                                obj_id,
                                axis,
                                start_pos,
                                axis_px_per_world: px,
                                start,
                                rect,
                                aspect,
                            };
                        } else {
                            let d = pos - start;
                            self.touch_orbit(d.x, d.y);
                            self.touch = TouchState::Orbit { id, last: pos };
                        }
                    }
                }
            }
            TouchState::Orbit { id: oid, last } => {
                if oid == id {
                    let d = pos - last;
                    if d.length() > 0.01 {
                        self.touch_orbit(d.x, d.y);
                    }
                    self.touch = TouchState::Orbit { id, last: pos };
                }
            }
            TouchState::Grab { id: gid, plane_point, plane_normal, start, dragged } => {
                if gid == id {
                    let (ro, rd) = self.camera.ray(to_ndc(pos, rect), aspect);
                    if let Some(sim) = self.sim.as_mut() {
                        sim.drag_held_on_plane(ro, rd, plane_point, plane_normal);
                    }
                    self.touch = TouchState::Grab {
                        id,
                        plane_point,
                        plane_normal,
                        start,
                        dragged: dragged.max((pos - start).length()),
                    };
                }
            }
            TouchState::Gizmo { id: gid, obj_id, axis, start_pos, axis_px_per_world, start, rect: grect, aspect: gaspect } => {
                if gid == id {
                    let l2 = axis_px_per_world.length_squared().max(1e-3);
                    let d = pos - start;
                    let wdelta = (d.x * axis_px_per_world.x + d.y * axis_px_per_world.y) / l2;
                    let av = axis_vec(axis);
                    let mut new_pos = start_pos + av * wdelta;
                    if self.camera.inside_room {
                        new_pos.x = new_pos.x.clamp(-2.7, 2.7);
                        new_pos.y = new_pos.y.clamp(0.05, 3.0);
                        new_pos.z = new_pos.z.clamp(-2.7, 2.7);
                    }
                    if let Some(o) = self.scene.find_mut(obj_id) {
                        o.pos = new_pos;
                    }
                    self.touch = TouchState::Gizmo {
                        id,
                        obj_id,
                        axis,
                        start_pos,
                        axis_px_per_world,
                        start,
                        rect: grect,
                        aspect: gaspect,
                    };
                }
            }
            TouchState::Pinch { .. } => {
                // One finger lifted from a pinch: wait until all fingers are up.
                self.touch = TouchState::Consumed;
            }
            TouchState::Consumed | TouchState::None => {
                self.touch = TouchState::Consumed;
            }
        }
    }

    fn press_is_idle(&self) -> bool {
        matches!(self.press, PressState::Idle)
    }

    fn project(world: Vec3, vp: Mat4, rect: Rect) -> Option<Pos2> {
        let clip = vp * glam::Vec4::new(world.x, world.y, world.z, 1.0);
        if clip.w <= 0.001 {
            return None;
        }
        let x = clip.x / clip.w;
        let y = clip.y / clip.w;
        Some(Pos2::new(
            rect.left() + (x * 0.5 + 0.5) * rect.width(),
            rect.top() + (1.0 - (y * 0.5 + 0.5)) * rect.height(),
        ))
    }

    fn gizmo_info(&self, rect: Rect, aspect: f32) -> Option<(u32, Vec3, Vec3, [Option<(Pos2, Pos2)>; 3])> {
        let id = self.selected?;
        let obj = self.scene.find(id)?;
        if !obj.visible {
            return None;
        }
        let vp = self.camera.view_proj(aspect);
        let center = obj.pos;
        let len = (self.camera.eye() - center).length().clamp(0.6, 8.0) * 0.17;
        let cpx = Self::project(center, vp, rect)?;
        let mut handles: [Option<(Pos2, Pos2)>; 3] = [None, None, None];
        for (i, ax) in [Vec3::X, Vec3::Y, Vec3::Z].iter().enumerate() {
            if let Some(epx) = Self::project(center + *ax * len, vp, rect) {
                handles[i] = Some((cpx, epx));
            }
        }
        Some((id, center, Vec3::splat(len), handles))
    }

    fn hit_gizmo(&self, pos: Pos2, rect: Rect, aspect: f32) -> Option<(u32, usize, Vec2)> {
        let (id, _center, lens, handles) = self.gizmo_info(rect, aspect)?;
        let len = lens.x;
        let mut best: Option<(usize, f32)> = None;
        for (i, h) in handles.iter().enumerate() {
            if let Some((_c, e)) = h {
                let dd = (pos - *e).length();
                if dd < 26.0 && best.map(|b| dd < b.1).unwrap_or(true) {
                    best = Some((i, dd));
                }
            }
        }
        let (axis, _) = best?;
        let (c, e) = handles[axis]?;
        let px = Vec2::new(e.x - c.x, e.y - c.y) / len.max(1e-4);
        Some((id, axis, px))
    }

    fn draw_gizmo(&self, ui: &mut egui::Ui, rect: Rect, aspect: f32) {
        let Some((_id, _center, _len, handles)) = self.gizmo_info(rect, aspect) else { return };
        let painter = ui.painter_at(rect);
        let colors = [
            Color32::from_rgb(245, 90, 80),
            Color32::from_rgb(110, 225, 110),
            Color32::from_rgb(90, 150, 250),
        ];
        let hover = ui.input(|i| i.pointer.hover_pos());
        for (i, h) in handles.iter().enumerate() {
            let Some((c, e)) = h else { continue };
            let active = matches!(&self.press, PressState::Gizmo { axis, .. } if *axis == i)
                || hover.map(|p| (p - *e).length() < 16.0).unwrap_or(false);
            let w = if active { 5.0 } else { 3.5 };
            painter.line_segment([*c, *e], egui::Stroke::new(w, colors[i]));
            painter.circle_filled(*e, if active { 12.0 } else { 9.0 }, colors[i]);
            painter.circle_filled(*e, 4.0, Color32::from_black_alpha(120));
        }
    }

    fn ui_inspector(&mut self, ui: &mut egui::Ui) {
        let open = self.inspector_open;
        if !open {
            return;
        }
        let screen_w = ui.ctx().content_rect().width();
        let panel_w = if self.mobile { (screen_w * 0.86).min(380.0) } else { 340.0 };
        egui::Panel::right("inspector")
            .resizable(false)
            .exact_size(panel_w)
            .frame(egui::Frame::NONE.fill(PANEL_BG).inner_margin(egui::Margin::same(10)))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("inspector_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        self.inspector_contents(ui);
                    });
            });
    }

    fn inspector_contents(&mut self, ui: &mut egui::Ui) {
        // ---- Outliner ----
        let mut toggle_vis: Option<u32> = None;
        let mut select: Option<Option<u32>> = None;
        egui::CollapsingHeader::new(RichText::new(format!("Scene · {} objects", self.scene.objects.len())).strong())
            .default_open(true)
            .show(ui, |ui| {
                {
                    for o in &self.scene.objects {
                        let is_sel = self.selected == Some(o.id);
                        ui.horizontal(|ui| {
                            let eye = if o.visible { "◉" } else { "○" };
                            if ui.add(egui::Button::new(eye).frame(false)).on_hover_text("Show / hide").clicked() {
                                toggle_vis = Some(o.id);
                            }
                            let bad = match o.physics {
                                PhysicsKind::None => Color32::from_gray(120),
                                PhysicsKind::Static => Color32::from_rgb(150, 170, 200),
                                PhysicsKind::Dynamic => ACCENT,
                                PhysicsKind::Jello => ACCENT2,
                                PhysicsKind::Parallax => Color32::from_rgb(240, 120, 220),
                            };
                            let mut text = RichText::new(&o.name);
                            if !o.visible {
                                text = text.color(Color32::from_gray(110));
                            }
                            if ui.selectable_label(is_sel, text).clicked() {
                                select = Some(Some(o.id));
                            }
                            ui.label(RichText::new(o.physics.label()).small().color(bad));
                        });
                    }
                    if ui.selectable_label(self.selected.is_none(), RichText::new("(nothing selected)").small().color(SUBTEXT)).clicked() {
                        select = Some(None);
                    }
                }
            });
        if let Some(id) = toggle_vis {
            if let Some(o) = self.scene.find_mut(id) {
                o.visible = !o.visible;
            }
            self.ui_changed = true;
            if self.mode == Mode::Simulate {
                self.toast("Visibility changes apply when simulation restarts.");
            }
        }
        if let Some(s) = select {
            self.selected = s;
        }
        ui.separator();

        let Some(id) = self.selected else {
            ui.label(RichText::new("Tap an object in the viewport or pick one from the scene list.").color(SUBTEXT));
            ui.add_space(10.0);
            ui.label(RichText::new("Tips").strong().color(ACCENT));
            ui.label(RichText::new("• Simulate: hold the rubber ball, move, and let go to throw it.\n• Jello: tap a jello cube to poke it, or bounce the ball off it.\n• Parallax: set any section to Parallax to see POM or fake window rooms.\n• Import GLB / glTF / OBJ: every part becomes a section with its own physics.").color(SUBTEXT).small());
            return;
        };
        if self.scene.find(id).is_none() {
            self.selected = None;
            return;
        }

        let mut changed = false;
        let mut action: Option<InspectorAction> = None;
        let mut new_toast: Option<String> = None;

        {
            let obj = self.scene.find_mut(id).unwrap();
            let sim_on = self.mode == Mode::Simulate;

            ui.horizontal(|ui| {
                ui.label(RichText::new("Name").color(SUBTEXT));
                changed |= ui.add_enabled(!sim_on, egui::TextEdit::singleline(&mut obj.name).desired_width(180.0)).changed();
            });
            if let Some(b) = obj.kind.badge() {
                ui.label(RichText::new(format!("type: {b} · {} triangles", obj.mesh.triangle_count())).small().color(SUBTEXT));
            }

            // ---- Transform ----
            ui.add_space(4.0);
            ui.label(RichText::new("TRANSFORM").small().strong().color(ACCENT));
            egui::Grid::new("transform_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                ui.label("Position");
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!sim_on, |ui| {
                        changed |= ui.add(egui::DragValue::new(&mut obj.pos.x).speed(0.01).prefix("x ")).changed();
                        changed |= ui.add(egui::DragValue::new(&mut obj.pos.y).speed(0.01).prefix("y ")).changed();
                        changed |= ui.add(egui::DragValue::new(&mut obj.pos.z).speed(0.01).prefix("z ")).changed();
                    });
                });
                ui.end_row();
                ui.label("Rotate °");
                let (ry, rx, rz) = obj.rot.to_euler(EulerRot::YXZ);
                let (mut yd, mut xd, mut zd) = (ry.to_degrees(), rx.to_degrees(), rz.to_degrees());
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(!sim_on, |ui| {
                        let c = ui.add(egui::DragValue::new(&mut yd).speed(0.4).prefix("y ")).changed()
                            | ui.add(egui::DragValue::new(&mut xd).speed(0.4).prefix("x ")).changed()
                            | ui.add(egui::DragValue::new(&mut zd).speed(0.4).prefix("z ")).changed();
                        if c {
                            obj.rot = Quat::from_euler(EulerRot::YXZ, yd.to_radians(), xd.to_radians(), zd.to_radians());
                            changed = true;
                        }
                    });
                });
                ui.end_row();
                ui.label("Scale");
                let mut sc = obj.scale.x;
                ui.add_enabled_ui(!sim_on, |ui| {
                    if ui.add(egui::DragValue::new(&mut sc).speed(0.01).range(0.05..=6.0)).changed() {
                        obj.scale = Vec3::splat(sc);
                        changed = true;
                    }
                });
                ui.end_row();
            });

            // ---- Colour ----
            if obj.physics != PhysicsKind::Parallax {
                ui.horizontal(|ui| {
                    ui.label("Colour");
                    let mut rgb = [obj.color[0], obj.color[1], obj.color[2]];
                    if ui.color_edit_button_rgb(&mut rgb).changed() {
                        obj.color = [rgb[0], rgb[1], rgb[2], 1.0];
                        changed = true;
                    }
                });
            }

            // ---- Physics kind ----
            ui.add_space(6.0);
            ui.label(RichText::new("PHYSICS").small().strong().color(ACCENT));
            ui.add_enabled_ui(!sim_on, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for kind in PhysicsKind::all() {
                        if ui.selectable_label(obj.physics == kind, kind.label()).clicked() && obj.physics != kind {
                            obj.physics = kind;
                            changed = true;
                            match kind {
                                PhysicsKind::Jello => {
                                    obj.deform = DeformKind::Jelly;
                                    obj.collider = ColliderKind::Box;
                                    if obj.mesh.positions.len() < 200 {
                                        let h = obj.mesh.half_extents();
                                        obj.mesh = std::sync::Arc::new(geometry::new_subdivided_box(
                                            (h.x * 2.0).max(0.25),
                                            (h.y * 2.0).max(0.25),
                                            (h.z * 2.0).max(0.25),
                                            10,
                                        ));
                                        obj.jiggle = Default::default();
                                    }
                                }
                                PhysicsKind::Parallax => {
                                    obj.deform = DeformKind::None;
                                    obj.collider = ColliderKind::Box;
                                    obj.jiggle = Default::default();
                                }
                                PhysicsKind::Dynamic => {
                                    if obj.deform == DeformKind::Jelly {
                                        obj.deform = DeformKind::None;
                                    }
                                }
                                PhysicsKind::Static | PhysicsKind::None => {}
                            }
                        }
                    }
                });
                ui.label(RichText::new(obj.physics.hint()).small().color(SUBTEXT));
            });

            // ---- Physics parameters ----
            match obj.physics {
                PhysicsKind::Static | PhysicsKind::Dynamic => {
                    egui::ComboBox::from_label("Collider")
                        .selected_text(obj.collider.label())
                        .show_ui(ui, |ui| {
                            for c in ColliderKind::all() {
                                if ui.selectable_value(&mut obj.collider, c, c.label()).changed() {
                                    changed = true;
                                }
                            }
                        });
                }
                _ => {}
            }
            if obj.physics == PhysicsKind::Dynamic {
                changed |= ui.add(egui::Slider::new(&mut obj.mass, 0.1..=15.0).text("Mass")).changed();
                changed |= ui.add(egui::Slider::new(&mut obj.restitution, 0.0..=1.0).text("Bounce")).changed();
                changed |= ui.add(egui::Slider::new(&mut obj.friction, 0.0..=1.5).text("Friction")).changed();
            }
            if obj.physics == PhysicsKind::Jello || obj.deform != DeformKind::None {
                changed |= ui.add(egui::Slider::new(&mut obj.jello.stiffness, 60.0..=600.0).text("Stiffness")).changed();
                changed |= ui.add(egui::Slider::new(&mut obj.jello.damping, 1.5..=30.0).text("Damping")).changed();
            }
            if obj.physics == PhysicsKind::Parallax {
                ui.add_space(4.0);
                ui.label(RichText::new("PARALLAX").small().strong().color(ACCENT2));
                ui.horizontal(|ui| {
                    for m in [ParallaxMode::Surface, ParallaxMode::Interior, ParallaxMode::Frame] {
                        if ui.selectable_label(obj.parallax.mode == m, m.label()).clicked() && obj.parallax.mode != m {
                            obj.parallax.mode = m;
                            changed = true;
                        }
                    }
                });
                if obj.parallax.mode == ParallaxMode::Surface {
                    egui::ComboBox::from_label("Pattern")
                        .selected_text(obj.parallax.pattern.label())
                        .show_ui(ui, |ui| {
                            for p in ParallaxPattern::all() {
                                if ui.selectable_value(&mut obj.parallax.pattern, p, p.label()).changed() {
                                    obj.color = p.color_a();
                                    obj.color2 = p.color_b();
                                    changed = true;
                                }
                            }
                        });
                    changed |= ui.add(egui::Slider::new(&mut obj.parallax.depth, 0.05..=1.0).text("Depth")).changed();
                    changed |= ui.add(egui::Slider::new(&mut obj.parallax.tile, 0.2..=2.5).text("Tile size")).changed();
                    let mut steps = obj.parallax.steps as f32;
                    if ui.add(egui::Slider::new(&mut steps, 4.0..=48.0).step_by(1.0).text("Ray steps")).changed() {
                        obj.parallax.steps = steps.round() as u32;
                        changed = true;
                    }
                } else {
                    changed |= ui.add(egui::Slider::new(&mut obj.parallax.depth, 0.1..=1.2).text("Room depth")).changed();
                    changed |= ui.add(egui::Slider::new(&mut obj.parallax.rooms, 1.0..=4.0).step_by(1.0).text("Rooms across")).changed();
                }
                changed |= ui.add(egui::Slider::new(&mut obj.parallax.distance, 0.5..=7.0).text("Switch distance (m)")).changed();
                ui.label(RichText::new("Real mesh inside this distance. Parallax shader beyond it. A hidden box collider still blocks balls.").small().color(SUBTEXT));
            }

            // ---- Actions ----
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Duplicate").clicked() {
                    action = Some(InspectorAction::Duplicate);
                }
                if ui.add_enabled(!sim_on, egui::Button::new("Split parts")).on_hover_text("Separate by loose parts (connected mesh islands)").clicked() {
                    action = Some(InspectorAction::Split);
                }
                if ui.button("Focus").clicked() {
                    action = Some(InspectorAction::Focus);
                }
                if ui.add_enabled(!sim_on, egui::Button::new(RichText::new("Delete").color(WARN))).clicked() {
                    action = Some(InspectorAction::Delete);
                }
            });
        }

        if changed {
            self.ui_changed = true;
        }
        match action {
            Some(InspectorAction::Delete) => {
                self.push_undo();
                self.scene.remove(id);
                self.selected = None;
                if self.mode == Mode::Simulate {
                    self.sim = Some(Sim::start(&self.scene));
                }
            }
            Some(InspectorAction::Duplicate) => {
                self.push_undo();
                if let Some(nid) = self.scene.duplicate(id) {
                    self.selected = Some(nid);
                }
            }
            Some(InspectorAction::Split) => {
                let max_parts = 64;
                let res = self.scene.split_loose(id, max_parts);
                match res {
                    Ok(ids) => {
                        // split_loose already mutated the scene: put undo snapshot back properly.
                        if let Some(before) = self.undo.last().cloned() {
                            let _ = before;
                        }
                        self.selected = ids.first().copied();
                        new_toast = Some(format!("Split into {} sections.", ids.len()));
                    }
                    Err(e) => new_toast = Some(e),
                }
            }
            Some(InspectorAction::Focus) => {
                if let Some(o) = self.scene.find(id) {
                    let r = o.world_radius();
                    self.camera.target = o.pos;
                    if self.camera.inside_room {
                        self.camera.target.x = self.camera.target.x.clamp(-2.2, 2.2);
                        self.camera.target.y = self.camera.target.y.clamp(0.25, 2.5);
                        self.camera.target.z = self.camera.target.z.clamp(-2.2, 2.2);
                    }
                    self.camera.dist = (r * 3.0 + 0.9).clamp(1.0, 4.5);
                }
            }
            None => {}
        }
        if let Some(m) = new_toast {
            self.toast(&m);
        }
    }

    /// Load a scene preset: 0 Bounce Room, 1 Forest Room, 2 empty scene,
    /// 3 endless generated meadow.
    fn load_preset(&mut self, preset: u8) {
        self.stop_sim();
        self.push_undo();
        self.scene = match preset {
            0 => Scene::bounce_room(),
            1 => Scene::forest_room(),
            3 => Scene::infinite_world(),
            _ => Scene::new_empty(),
        };
        if preset < 2 {
            self.camera = Camera::default();
            self.camera.fit_room(&self.scene);
        } else if preset == 3 {
            self.camera = Camera::meadow();
            self.scene.stream_infinite(self.camera.eye());
        }
        self.selected = None;
        self.menu_open = false;
        let msg = match preset {
            0 => "Bounce Room loaded.",
            1 => "Forest Room loaded.",
            3 => "Infinite Meadow loaded. Walk with MOVE or WASD; grass and trees stream as you go.",
            _ => "Scene cleared.",
        };
        self.toast(msg);
    }

    fn ui_windows(&mut self, ctx: &egui::Context) {
        // ---- File & Add ----
        if self.menu_open {
            let mut open = true;
            egui::Window::new("File & Add")
                .open(&mut open)
                .resizable(false)
                .collapsible(false)
                .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("file_add_scroll")
                        .max_height((ctx.content_rect().height() - 150.0).max(180.0))
                        .show(ui, |ui| {
                    ui.label(RichText::new("SCENE").small().strong().color(ACCENT));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("New Forest Room demo").clicked() {
                            self.load_preset(1);
                        }
                        if ui.button("New Bounce Room demo").clicked() {
                            self.load_preset(0);
                        }
                        if ui.button("New Infinite Meadow demo").clicked() {
                            self.load_preset(3);
                        }
                        if ui.button("Clear scene").clicked() {
                            self.load_preset(2);
                        }
                        if ui.button("Add box room").clicked() {
                            self.stop_sim();
                            self.push_undo();
                            self.scene.add_room(Vec3::ZERO);
                            self.menu_open = false;
                        }
                    });
                    ui.separator();
                    ui.label(RichText::new("ADD AT VIEW TARGET").small().strong().color(ACCENT));
                    let spawn = {
                        let mut p = self.camera.target;
                        if self.camera.inside_room {
                            p.x = p.x.clamp(-2.2, 2.2);
                            p.z = p.z.clamp(-2.2, 2.2);
                            p.y = 0.0;
                        }
                        p
                    };
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Cube").clicked() {
                            self.stop_sim();
                            self.push_undo();
                            let id = self.scene.add_box(spawn + Vec3::new(0.0, 0.3, 0.0), Vec3::splat(0.6), false);
                            self.selected = Some(id);
                            self.menu_open = false;
                        }
                        if ui.button("Sphere").clicked() {
                            self.stop_sim();
                            self.push_undo();
                            let id = self.scene.add_sphere(spawn + Vec3::new(0.0, 0.35, 0.0), 0.35, false);
                            self.selected = Some(id);
                            self.menu_open = false;
                        }
                        if ui.button("Jello cube").clicked() {
                            self.stop_sim();
                            self.push_undo();
                            let id = self.scene.add_jello(spawn + Vec3::new(0.0, 0.4, 0.0), 0.75);
                            self.selected = Some(id);
                            self.menu_open = false;
                        }
                        if ui.button("Rubber ball").clicked() {
                            self.stop_sim();
                            self.push_undo();
                            let id = self.scene.add_ball(spawn + Vec3::new(0.0, 1.6, 0.0));
                            self.selected = Some(id);
                            self.menu_open = false;
                        }
                        if ui.button("Parallax bricks").clicked() {
                            self.stop_sim();
                            self.push_undo();
                            let mut p = spawn + Vec3::new(0.0, 1.25, 0.0);
                            p.y = 1.25;
                            let id = self.scene.add_parallax_panel(p, 0.0, ParallaxMode::Surface, ParallaxPattern::Brick, 1.8, 1.3);
                            self.selected = Some(id);
                            self.menu_open = false;
                        }
                        if ui.button("Parallax windows").clicked() {
                            self.stop_sim();
                            self.push_undo();
                            let mut p = spawn + Vec3::new(0.0, 1.25, 0.0);
                            p.y = 1.25;
                            let id = self.scene.add_parallax_panel(p, 0.0, ParallaxMode::Interior, ParallaxPattern::Tiles, 1.5, 1.3);
                            self.selected = Some(id);
                            self.menu_open = false;
                        }
                    });
                    ui.separator();
                    ui.label(RichText::new("PROJECT").small().strong().color(ACCENT));
                    let path = PathBuf::from(&self.file_dir).join("project.mirage.json");
                    ui.label(RichText::new(path.to_string_lossy()).small().color(SUBTEXT));
                    ui.horizontal(|ui| {
                        if ui.button("Save project").clicked() {
                            match serde_json::to_string(&self.scene) {
                                Ok(s) => match std::fs::write(&path, s) {
                                    Ok(_) => self.toast(&format!("Saved to {}", path.display())),
                                    Err(e) => self.toast(&format!("Save failed: {e}")),
                                },
                                Err(e) => self.toast(&format!("Save failed: {e}")),
                            }
                        }
                        if ui.button("Load project").clicked() {
                            match std::fs::read_to_string(&path) {
                                Ok(s) => match serde_json::from_str::<Scene>(&s) {
                                    Ok(mut sc) => {
                                        for o in &mut sc.objects {
                                            o.jiggle = Default::default();
                                        }
                                        self.stop_sim();
                                        self.push_undo();
                                        self.scene = sc;
                                        self.selected = None;
                                        self.menu_open = false;
                                        self.toast("Project loaded.");
                                    }
                                    Err(e) => self.toast(&format!("Bad project file: {e}")),
                                },
                                Err(e) => self.toast(&format!("No saved project: {e}")),
                            }
                        }
                    });
                    ui.label(RichText::new("Note: textures are not saved; only geometry, colours and settings.").small().color(SUBTEXT));
                    });
                });
            self.menu_open = open && self.menu_open;
        }

        // ---- Import ----
        if self.import_open {
            let mut open = true;
            egui::Window::new("Import 3D model")
                .open(&mut open)
                .resizable(false)
                .collapsible(false)
                .anchor(Align2::CENTER_CENTER, [0.0, -10.0])
                .show(ctx, |ui| {
                    ui.label(RichText::new("GLB, glTF or OBJ. Every part / material becomes a section with its own physics.").small().color(SUBTEXT));
                    ui.add_space(4.0);
                    #[cfg(target_os = "android")]
                    {
                        if ui.button("📱 Pick a model file from this phone…").clicked() {
                            match crate::platform::pick_file() {
                                Ok(rx) => {
                                    self.pending_pick = Some(rx);
                                    self.toast("Choose a .glb, .gltf or .obj file.");
                                }
                                Err(e) => self.toast(&format!("File picker failed: {e}")),
                            }
                        }
                        ui.label(RichText::new("Or drop files into the Mirage folder (listed below) using a file manager or USB.").small().color(SUBTEXT));
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Load bundled sample").clicked() {
                            let name = self.demo_asset_name.to_string();
                            let bytes = self.demo_asset.to_vec();
                            self.do_import(&name, &bytes);
                        }
                    });
                    ui.separator();
                    ui.label(RichText::new("FOLDER").small().strong().color(ACCENT));
                    ui.horizontal(|ui| {
                        if ui.button("Up").clicked() {
                            let p = PathBuf::from(&self.file_dir);
                            if let Some(parent) = p.parent() {
                                self.file_dir = parent.to_string_lossy().to_string();
                                self.refresh_files();
                            }
                        }
                        if ui.button("Refresh").clicked() {
                            self.refresh_files();
                        }
                        if ui.add(egui::TextEdit::singleline(&mut self.file_dir).desired_width(200.0)).changed() {
                            // refreshed below when Enter is pressed or on refresh button
                        }
                    });
                    ui.label(RichText::new("Tap a file to import it:").small().color(SUBTEXT));
                    egui::ScrollArea::vertical().max_height(170.0).show(ui, |ui| {
                        let mut chosen: Option<PathBuf> = None;
                        if self.file_list.is_empty() {
                            ui.label(RichText::new("No .glb / .gltf / .obj files in this folder.").color(SUBTEXT));
                        }
                        for (name, path) in &self.file_list {
                            if ui.button(format!("📦 {name}")).clicked() {
                                chosen = Some(path.clone());
                            }
                        }
                        if let Some(p) = chosen {
                            match std::fs::read(&p) {
                                Ok(bytes) => {
                                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string();
                                    self.do_import(&name, &bytes);
                                }
                                Err(e) => self.toast(&format!("Could not read file: {e}")),
                            }
                        }
                    });
                });
            self.import_open = open && self.import_open;
        }

        // ---- Help ----
        if self.help_open {
            let mut open = true;
            egui::Window::new("How Mirage works")
                .open(&mut open)
                .resizable(false)
                .collapsible(false)
                .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(RichText::new("CONTROLS").strong().color(ACCENT));
                    ui.label(
                        RichText::new(
                            "Build: drag = orbit, Shift + drag = pan, pinch/wheel = zoom, tap = select, drag coloured arrows = move.\n\
                             Simulate: ▶ starts physics. Hold the rubber ball to pick it up, move it, let go to throw it forward. Drag empty space to orbit.\n\
                             Tap a jello cube to poke it, or bounce the ball off it.",
                        )
                        .small(),
                    );
                    ui.separator();
                    ui.label(RichText::new("CONCEPTS").strong().color(ACCENT));
                    ui.label(
                        RichText::new(
                            "• Sections: imported parts / loose mesh islands become separate objects. Each section picks its own physics: None, Static, Dynamic, Jello, Parallax.\n\
                             • Soft deformation is decoupled from physics: Rapier rigid bodies bounce; impact events drive squash-and-stretch in the vertex shader.\n\
                             • Parallax: beyond the switch distance a section renders with POM (raymarched height) or interior mapping (fake rooms). A hidden box collider still blocks balls.\n\
                             • Rubber ball: velocity-reversal bounce detection kicks a spring that flattens and bulges the ball along the impact normal.\n\
                             • Jello: triggert on taps or fast ball hits, driven by the same spring system with a vertex dent.\n\
                             • Engine: Rust + wgpu with the Vulkan backend on Android and PC. PC VR mode uses OpenXR (SteamVR / PimaxXR).",
                        )
                        .small(),
                    );
                });
            self.help_open = open && self.help_open;
        }
    }

    fn ui_toasts(&self, ctx: &egui::Context) {
        if self.toasts.is_empty() {
            return;
        }
        egui::Area::new(egui::Id::new("toasts"))
            .order(egui::Order::Foreground)
            .interactable(false)
            .anchor(Align2::CENTER_BOTTOM, [0.0, -92.0])
            .show(ctx, |ui| {
                for (msg, ttl) in &self.toasts {
                    let alpha = (ttl / 0.6).clamp(0.0, 1.0);
                    let col = Color32::from_rgba_unmultiplied(24, 28, 38, (235.0 * alpha) as u8);
                    egui::Frame::NONE
                        .fill(col)
                        .corner_radius(10)
                        .inner_margin(egui::Margin::symmetric(12, 7))
                        .show(ui, |ui| {
                            ui.label(RichText::new(msg).color(Color32::from_rgba_unmultiplied(240, 242, 248, (255.0 * alpha) as u8)));
                        });
                }
            });
    }
}

/// Layout of the two touch joysticks: left = move, right = look. Radius
/// scales with the view height so it fits small phones, with a fixed limit.
fn joystick_layout(rect: Rect) -> (Pos2, Pos2, f32) {
    let r = (rect.height() * 0.17).clamp(34.0, 60.0);
    let margin = (r * 0.35).max(8.0);
    (
        Pos2::new(rect.left() + r + margin, rect.bottom() - r - margin - 14.0),
        Pos2::new(rect.right() - r - margin, rect.bottom() - r - margin - 14.0),
        r,
    )
}

fn to_ndc(pos: Pos2, rect: Rect) -> Vec2 {
    Vec2::new(
        ((pos.x - rect.left()) / rect.width()) * 2.0 - 1.0,
        1.0 - ((pos.y - rect.top()) / rect.height()) * 2.0,
    )
}

fn axis_vec(axis: usize) -> Vec3 {
    match axis {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    }
}

fn setup_style(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| {
        style.visuals = egui::Visuals::dark();
        style.visuals.panel_fill = PANEL_BG;
        style.visuals.window_fill = Color32::from_rgb(22, 25, 34);
        style.visuals.extreme_bg_color = Color32::from_rgb(9, 11, 15);
        style.visuals.faint_bg_color = Color32::from_rgb(28, 31, 41);
        style.visuals.selection.bg_fill = Color32::from_rgb(190, 108, 34);
        style.visuals.selection.stroke = egui::Stroke::new(1.0, Color32::WHITE);
        style.visuals.widgets.inactive.bg_fill = Color32::from_rgb(36, 40, 53);
        style.visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(30, 34, 45);
        style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(52, 58, 76);
        style.visuals.widgets.active.bg_fill = Color32::from_rgb(205, 118, 38);
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 6.0);
        style.spacing.interact_size.y = 32.0;
        style.text_styles.insert(
            egui::TextStyle::Body,
            egui::FontId::new(15.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Button,
            egui::FontId::new(15.0, egui::FontFamily::Proportional),
        );
        style.text_styles.insert(
            egui::TextStyle::Heading,
            egui::FontId::new(20.0, egui::FontFamily::Proportional),
        );
    });
    ctx.set_visuals(egui::Visuals::dark());
}

// Bundled sample model (generated by scripts/make_sample_glb.py).
const DEMO_ASSET: &[u8] = include_bytes!("../assets/models/sample_robot.glb");
const DEMO_ASSET_NAME: &str = "sample_robot.glb";
