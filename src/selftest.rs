//! Headless logic tests: import, split, ball bounce + deformation, grab/throw.

use crate::geometry::import_model;
use crate::physics::Sim;
use crate::scene::{DeformKind, PhysicsKind, Scene};
use glam::Vec3;

pub fn run() -> Result<(), String> {
    import_test()?;
    split_test()?;
    bounce_test()?;
    grab_throw_test()?;
    jello_test()?;
    leaf_test()?;
    grass_test()?;
    Ok(())
}

fn import_test() -> Result<(), String> {
    let bytes = include_bytes!("../assets/models/sample_robot.glb");
    let parts = import_model("sample_robot.glb", bytes)?;
    if parts.len() < 2 {
        return Err(format!("sample GLB: expected several sections, got {}", parts.len()));
    }
    let mut tris = 0usize;
    for p in &parts {
        if p.mesh.positions.is_empty() || p.mesh.indices.len() < 3 {
            return Err(format!("part {} is empty", p.name));
        }
        if p.mesh.indices.iter().any(|&i| i as usize >= p.mesh.positions.len()) {
            return Err(format!("part {} has an out-of-range index", p.name));
        }
        for v in &p.mesh.positions {
            if !v.iter().all(|f| f.is_finite()) {
                return Err(format!("part {} has a non-finite vertex", p.name));
            }
        }
        for n in &p.mesh.normals {
            if !n.iter().all(|f| f.is_finite()) {
                return Err(format!("part {} has a non-finite normal", p.name));
            }
        }
        tris += p.mesh.triangle_count();
    }
    println!("[ok] import: sample_robot.glb -> {} sections, {} triangles", parts.len(), tris);
    Ok(())
}

fn split_test() -> Result<(), String> {
    // Two disconnected triangles in one OBJ -> separate by loose parts -> 2.
    let obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 5 0 0\nv 6 0 0\nv 5 1 0\nf 1 2 3\nf 4 5 6\n";
    let parts = import_model("two_tris.obj", obj.as_bytes())?;
    if parts.len() != 1 {
        return Err(format!("OBJ import: expected 1 part, got {}", parts.len()));
    }
    let split = parts[0].mesh.split_loose_parts(16);
    if split.len() != 2 {
        return Err(format!("split loose parts: expected 2, got {}", split.len()));
    }
    let mut scene = Scene::new_empty();
    let ids = scene.add_imported(&parts, Vec3::ZERO);
    let out = scene.split_loose(ids[0], 16)?;
    if out.len() != 2 || scene.objects.len() != 2 {
        return Err(format!("scene.split_loose: expected 2 sections, got {}", scene.objects.len()));
    }
    println!("[ok] sections: OBJ import + split loose parts -> 2 sections");
    Ok(())
}

fn bounce_test() -> Result<(), String> {
    let mut scene = Scene::bounce_room();
    let ball_id = scene
        .objects
        .iter()
        .find(|o| o.deform == DeformKind::Ball)
        .map(|o| o.id)
        .ok_or("no rubber ball in demo scene")?;
    let mut sim = Sim::start(&scene);
    let dt = 1.0 / 60.0;
    let mut max_squash: f32 = 0.0;
    let mut peak_bounce_speed: f32 = 0.0;
    let mut squash_after_peak_dropped = false;
    let mut prev_bounce = 0u32;
    let mut highest_after_bounce: f32 = 0.0;
    let mut seen_bounce = false;
    let mut returned_low = false;
    for _ in 0..(60 * 5) {
        sim.step(&mut scene, dt);
        for o in &mut scene.objects {
            let (k, c) = (o.jello.stiffness, o.jello.damping);
            o.jiggle.update(dt, k, c);
        }
        let ball = scene.find(ball_id).cloned().ok_or("ball missing")?;
        if sim.bounce_count > prev_bounce {
            prev_bounce = sim.bounce_count;
            peak_bounce_speed = peak_bounce_speed.max(sim.last_impact_speed);
            seen_bounce = true;
        }
        if seen_bounce {
            highest_after_bounce = highest_after_bounce.max(ball.pos.y);
        }
        if ball.jiggle.squash > max_squash {
            max_squash = ball.jiggle.squash;
        } else if max_squash > 0.05 && ball.jiggle.squash < max_squash * 0.25 {
            returned_low = true;
        }
        squash_after_peak_dropped |= returned_low;
        if ball.pos.x.abs() > 3.02 || ball.pos.z.abs() > 3.02 || ball.pos.y < 0.2 || ball.pos.y > 3.3 {
            return Err(format!("ball escaped the room: {:?}", ball.pos));
        }
    }
    if !seen_bounce || sim.bounce_count < 3 {
        return Err(format!("expected several bounces, got {}", sim.bounce_count));
    }
    if highest_after_bounce < 0.8 {
        return Err(format!("ball did not bounce back up (max y {:.2})", highest_after_bounce));
    }
    if !(0.08..0.55).contains(&max_squash) {
        return Err(format!("ball squash out of range: {:.3}", max_squash));
    }
    if !squash_after_peak_dropped {
        return Err("ball squash did not spring back".into());
    }
    println!(
        "[ok] bounce: {} bounces in 5 s, last hit {:.1} m/s, peak squash {:.2}, highest bounce y {:.2}",
        sim.bounce_count, peak_bounce_speed, max_squash, highest_after_bounce
    );
    Ok(())
}

fn grab_throw_test() -> Result<(), String> {
    let mut scene = Scene::bounce_room();
    let ball_id = scene
        .objects
        .iter()
        .find(|o| o.deform == DeformKind::Ball)
        .map(|o| o.id)
        .ok_or("no ball")?;
    let mut sim = Sim::start(&scene);
    let dt = 1.0 / 60.0;
    for _ in 0..18 {
        sim.step(&mut scene, dt);
    }
    for o in &mut scene.objects {
        let (k, c) = (o.jello.stiffness, o.jello.damping);
        o.jiggle.update(dt, k, c);
    }
    let ball_pos = scene.find(ball_id).map(|o| o.pos).ok_or("ball missing")?;
    if !sim.grab(&scene, ball_id, ball_pos) {
        return Err("could not grab the ball".into());
    }
    // Drag the held ball up and to the left, then let go with a forward push.
    let plane_point = ball_pos;
    let plane_normal = Vec3::new(0.3, 0.0, -1.0).normalize();
    let mut release_pos = ball_pos;
    for i in 1..=24 {
        let t = i as f32 / 24.0;
        let target = ball_pos + Vec3::new(-0.8 * t, 0.35 * t, -0.4 * t);
        // Hand velocity is tracked by the sim during substeps.
        for _ in 0..1 {
            let _ = (plane_point, plane_normal);
            sim.drag_held(target);
            sim.step(&mut scene, dt);
        }
        release_pos = scene.find(ball_id).map(|o| o.pos).unwrap_or(target);
    }
    let forward = Vec3::new(0.3, 0.1, -0.95).normalize();
    sim.release(&mut scene, forward, 2.8);
    for _ in 0..40 {
        sim.step(&mut scene, dt);
    }
    let after = scene.find(ball_id).map(|o| o.pos).ok_or("ball missing after throw")?;
    let delta = after - release_pos;
    let forward_travel = delta.dot(forward);
    if forward_travel < 0.6 {
        return Err(format!(
            "released ball did not travel forward (travel {:.2} m, delta {:?})",
            forward_travel, delta
        ));
    }
    if after.x.abs() > 3.02 || after.z.abs() > 3.02 || after.y < 0.2 || after.y > 3.3 {
        return Err(format!("thrown ball escaped the room: {:?}", after));
    }
    // Keep it bouncing around for a while.
    for _ in 0..(60 * 4) {
        sim.step(&mut scene, dt);
        let p = scene.find(ball_id).map(|o| o.pos).unwrap_or(Vec3::ZERO);
        if p.x.abs() > 3.05 || p.z.abs() > 3.05 || p.y < 0.2 || p.y > 3.3 {
            return Err(format!("ball escaped while bouncing around: {:?}", p));
        }
    }
    println!(
        "[ok] grab/throw: held, moved, released -> travelled {:.2} m forward, stayed in room",
        forward_travel
    );
    Ok(())
}

fn leaf_test() -> Result<(), String> {
    use crate::physics::FanSource;
    let mut scene = Scene::forest_room();
    let n_leaves = scene.foliage_leaf_count();
    if n_leaves < 100_000 {
        return Err(format!(
            "forest: expected 100k+ canopy leaves, got {}",
            n_leaves
        ));
    }
    if scene.foliage.len() != 6 {
        return Err(format!("forest: expected 6 tree canopies, got {}", scene.foliage.len()));
    }
    let mut sim = Sim::start(&scene);
    if sim.fan_count() == 0 {
        return Err("forest: no fan wind source".into());
    }
    // Fan cone: strong wind a few metres in front of the fan.
    let fan = FanSource {
        pos: Vec3::new(-5.7, 1.95, 3.0),
        dir: Vec3::new(0.7, 0.12, -0.7).normalize(),
        power: 8.0,
    };
    let w = Sim::wind_at(&[fan], fan.pos + fan.dir * 3.0, 0.5);
    if w.length() < 2.0 {
        return Err(format!("fan wind too weak: {:.2} m/s", w.length()));
    }
    let dt = 1.0 / 60.0;
    for _ in 0..30 {
        sim.step(&mut scene, dt);
    }
    // 1) Pick a canopy leaf with a ray, yank it off the tree, carry it up and
    //    throw it.
    let eye = Vec3::new(0.0, 3.4, 6.0);
    let target = Vec3::new(-4.8, 2.8, -3.4);
    let (ti, li, hit) = scene
        .pick_foliage(eye, (target - eye).normalize(), 60.0)
        .ok_or("no canopy leaf on the pick ray")?;
    let before = scene.foliage_leaf_count();
    let leaf_id = scene.yank_leaf(ti, li).ok_or("yank_leaf failed")?;
    if scene.foliage_leaf_count() + 1 != before {
        return Err("yanked leaf still counted in the canopy".into());
    }
    if !sim.spawn_leaf(&scene, leaf_id) {
        return Err("could not add the yanked leaf to the simulation".into());
    }
    let start = scene.find(leaf_id).map(|o| o.pos).ok_or("leaf missing")?;
    if !sim.grab(&scene, leaf_id, hit) {
        return Err("could not grab the yanked leaf".into());
    }
    let hold = Vec3::new(0.0, 3.2, 0.0);
    for i in 1..=30 {
        let t = i as f32 / 30.0;
        sim.drag_held(start.lerp(hold, t));
        sim.step(&mut scene, dt);
    }
    if sim.is_attached(leaf_id) {
        return Err("grabbed leaf is still attached to its stem".into());
    }
    sim.release(&mut scene, Vec3::new(0.6, 0.2, -0.7).normalize(), 2.0);
    let rel = scene.find(leaf_id).map(|o| o.pos).unwrap_or(hold);
    for _ in 0..90 {
        sim.step(&mut scene, dt);
        let p = scene.find(leaf_id).map(|o| o.pos).unwrap_or(rel);
        if p.x.abs() > 8.2 || p.z.abs() > 8.2 || p.y < -0.2 || p.y > 6.6 {
            return Err(format!("thrown leaf escaped the room: {:?}", p));
        }
    }
    let end = scene.find(leaf_id).map(|o| o.pos).ok_or("leaf missing after throw")?;
    let travel = (end - rel).length();
    if travel < 0.8 {
        return Err(format!("thrown leaf barely moved: {:.2} m", travel));
    }
    // 2) A second canopy leaf, released from rest: it must fall slowly and drift.
    let eye2 = Vec3::new(2.8, 3.0, 2.0);
    let target2 = Vec3::new(2.8, 2.7, -4.4);
    let (t2, l2, _hit2) = scene
        .pick_foliage(eye2, (target2 - eye2).normalize(), 60.0)
        .ok_or("no second canopy leaf on the pick ray")?;
    let leaf2 = scene.yank_leaf(t2, l2).ok_or("second yank failed")?;
    if !sim.spawn_leaf(&scene, leaf2) {
        return Err("could not add the second yanked leaf to the simulation".into());
    }
    let start2 = scene.find(leaf2).map(|o| o.pos).ok_or("leaf missing")?;
    if !sim.grab(&scene, leaf2, start2) {
        return Err("could not grab the second leaf".into());
    }
    let hold2 = Vec3::new(0.0, 3.6, 0.0);
    for i in 1..=40 {
        let t = i as f32 / 40.0;
        sim.drag_held(start2.lerp(hold2, t));
        sim.step(&mut scene, dt);
    }
    // Hold still for a few frames so the hand velocity is zero.
    for _ in 0..8 {
        sim.drag_held(hold2);
        sim.step(&mut scene, dt);
    }
    sim.release(&mut scene, Vec3::ZERO, 0.0);
    let rel2 = scene.find(leaf2).map(|o| o.pos).unwrap_or(hold2);
    for _ in 0..36 {
        sim.step(&mut scene, dt);
    }
    let end2 = scene.find(leaf2).map(|o| o.pos).ok_or("leaf missing")?;
    let drop = rel2.y - end2.y;
    let drift = Vec3::new(end2.x - rel2.x, 0.0, end2.z - rel2.z).length();
    // Free fall for 0.6 s would be 1.77 m; a leaf must be much slower.
    if drop > 1.4 {
        return Err(format!("leaf fell too fast: {:.2} m in 0.6 s", drop));
    }
    if drift < 0.02 {
        return Err(format!("leaf did not drift in the wind: {:.2} m", drift));
    }
    println!(
        "[ok] leaves: {} canopy leaves in {} trees, yank+throw travelled {:.2} m, released leaf drifted {:.2} m and fell {:.2} m in 0.6 s",
        n_leaves,
        scene.foliage.len(),
        travel,
        drift,
        drop
    );
    Ok(())
}

fn jello_test() -> Result<(), String> {
    let mut scene = Scene::bounce_room();
    let jid = scene
        .objects
        .iter()
        .find(|o| o.physics == PhysicsKind::Jello)
        .map(|o| o.id)
        .ok_or("no jello object")?;
    let dt = 1.0 / 60.0;
    let mut peak = 0.0f32;
    {
        let j = scene.find_mut(jid).ok_or("jello missing")?;
        j.jiggle.kick_poke(Vec3::new(0.1, 0.2, 0.3), Vec3::new(0.0, -0.5, 0.5).normalize(), j.rot, 3.4);
    }
    for _ in 0..(60 * 2) {
        for o in &mut scene.objects {
            let (k, c) = (o.jello.stiffness, o.jello.damping);
            o.jiggle.update(dt, k, c);
        }
        let amp = scene.find(jid).map(|o| o.jiggle.poke_amp).unwrap_or(0.0);
        peak = peak.max(amp);
    }
    if peak < 0.08 {
        return Err(format!("jello poke amplitude too small: {:.3}", peak));
    }
    let end = scene.find(jid).map(|o| o.jiggle.poke_amp).unwrap_or(1.0);
    if end.abs() > 0.08 {
        return Err(format!("jello did not settle: {:.3}", end));
    }
    println!("[ok] jello: poke peak {:.2}, settles back to {:.3}", peak, end);
    Ok(())
}

fn grass_test() -> Result<(), String> {
    let mut scene = Scene::forest_room();
    let total = scene.grass_total();
    if total < 1_500_000 {
        return Err(format!("grass: expected 1.5M+ blades, got {}", total));
    }
    let alive0 = scene.grass_blade_count();
    if alive0 != total as usize {
        return Err("grass: blades missing at start".into());
    }
    let field = (*scene.grass.clone().ok_or("no grass field")?);
    // A blade in the middle of the room.
    let idx = (field.cells_z / 2 * field.cells_x + field.cells_x / 2) * field.per_cell + 3;
    if scene.blade_removed(idx) {
        return Err("grass: fresh blade marked removed".into());
    }
    let mut sim = Sim::start(&scene);
    // Yank one blade into a physics object and throw it.
    let id = scene.yank_blade(idx).ok_or("yank_blade failed")?;
    if scene.grass_blade_count() + 1 != alive0 {
        return Err("grass: yanked blade still counted".into());
    }
    if !scene.blade_removed(idx) {
        return Err("grass: yanked blade not marked removed".into());
    }
    if scene.yank_blade(idx).is_some() {
        return Err("grass: same blade yanked twice".into());
    }
    if !sim.spawn_blade(&scene, id) {
        return Err("grass: spawn_blade failed".into());
    }
    let start = scene.find(id).map(|o| o.pos).ok_or("blade missing")?;
    if !sim.grab(&scene, id, start) {
        return Err("grass: could not grab blade".into());
    }
    let hold = Vec3::new(0.4, 2.4, 0.4);
    let dt = 1.0 / 60.0;
    for i in 1..=30 {
        let t = i as f32 / 30.0;
        sim.drag_held(start.lerp(hold, t));
        sim.step(&mut scene, dt);
    }
    sim.release(&mut scene, Vec3::new(0.5, 0.1, 0.4).normalize(), 2.0);
    let rel = scene.find(id).map(|o| o.pos).unwrap_or(hold);
    for _ in 0..80 {
        sim.step(&mut scene, dt);
    }
    let end = scene.find(id).map(|o| o.pos).ok_or("blade missing after throw")?;
    let travel = (end - rel).length();
    if travel < 0.4 {
        return Err(format!("grass: thrown blade barely moved: {:.2} m", travel));
    }
    // A ball thrown through a canopy knocks leaves off the tree.
    let before_leaves = scene.foliage_leaf_count();
    let ball = scene
        .objects
        .iter()
        .find(|o| o.deform == DeformKind::Ball)
        .map(|o| o.id)
        .ok_or("no rubber ball in forest")?;
    let bp = scene.find(ball).map(|o| o.pos).unwrap_or(Vec3::ZERO);
    if !sim.grab(&scene, ball, bp) {
        return Err("could not grab the ball for the canopy test".into());
    }
    let launch = Vec3::new(-2.0, 3.1, -1.2);
    for i in 1..=24 {
        let t = i as f32 / 24.0;
        sim.drag_held(bp.lerp(launch, t));
        sim.step(&mut scene, dt);
    }
    sim.release(&mut scene, Vec3::new(-0.62, 0.06, -0.78).normalize(), 3.0);
    for _ in 0..40 {
        sim.step(&mut scene, dt);
    }
    let after_leaves = scene.foliage_leaf_count();
    let knocked = before_leaves.saturating_sub(after_leaves);
    if knocked == 0 {
        return Err("ball through the canopy knocked no leaves off".into());
    }
    // Twenty balls at once (the disturber buffer holds 32).
    let mut added = 0;
    for i in 0..20 {
        let p = Vec3::new(-3.0 + (i as f32) * 0.3, 1.2 + (i as f32) * 0.05, 1.5);
        let bid = scene.add_ball(p);
        sim.attach_ball(&mut scene, bid, p);
        added += 1;
    }
    for _ in 0..4 {
        sim.step(&mut scene, dt);
    }
    println!(
        "[ok] grass: {} blades ({} total), yanked one, thrown blade travelled {:.2} m; ball through canopy knocked {} leaves; {} extra balls live",
        alive0, total, travel, knocked, added
    );
    Ok(())
}
