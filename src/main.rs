use mirage::render::{capture_png, Camera, RenderOptions};
use mirage::scene::Scene;

fn parse_f32(args: &[String], flag: &str, default: f32) -> f32 {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(default)
}

fn main() {
    #[cfg(not(target_os = "android"))]
    {
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    }
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--vr") {
        #[cfg(feature = "vr")]
        {
            match mirage::vr::probe() {
                Ok(()) => return,
                Err(e) => {
                    eprintln!("VR: {e}");
                    std::process::exit(1);
                }
            }
        }
        #[cfg(not(feature = "vr"))]
        {
            eprintln!("This build has no VR support. Build it with: cargo run --features vr -- --vr");
            std::process::exit(1);
        }
    }

    if args.iter().any(|a| a == "--selftest") {
        match mirage::selftest::run() {
            Ok(()) => {
                println!("SELFTEST OK");
                return;
            }
            Err(e) => {
                eprintln!("SELFTEST FAILED: {e}");
                std::process::exit(1);
            }
        }
    }

    if let Some(i) = args.iter().position(|a| a == "--capture") {
        let out = args
            .get(i + 1)
            .cloned()
            .unwrap_or_else(|| "capture.png".to_string());
        let width = parse_f32(&args, "--width", 1280.0) as u32;
        let height = parse_f32(&args, "--height", 720.0) as u32;
        let sim_secs = parse_f32(&args, "--sim", 0.0);
        // Default capture is the simple Bounce Room. `--forest` selects the
        // Forest Room showcase (the final boss); `--box` is kept as an alias
        // for the default.
        let use_forest = args.iter().any(|a| a == "--forest");
        let use_meadow = args.iter().any(|a| a == "--meadow");
        let mut scene = if use_meadow {
            let mut s = Scene::infinite_world();
            s.stream_infinite(Camera::meadow().eye());
            s
        } else if use_forest {
            Scene::forest_room()
        } else {
            Scene::bounce_room()
        };
        let base = if use_meadow {
            Camera::meadow()
        } else if use_forest {
            Camera::default()
        } else {
            Camera {
                target: glam::Vec3::new(0.0, 1.05, -0.15),
                yaw: 0.72,
                pitch: 0.29,
                dist: 3.55,
                ..Camera::default()
            }
        };
        let mut cam = base;
        cam.fit_room(&scene);
        cam.yaw = parse_f32(&args, "--yaw", base.yaw);
        cam.pitch = parse_f32(&args, "--pitch", base.pitch);
        cam.dist = parse_f32(&args, "--dist", base.dist);
        cam.target = glam::Vec3::new(
            parse_f32(&args, "--tx", base.target.x),
            parse_f32(&args, "--ty", base.target.y),
            parse_f32(&args, "--tz", base.target.z),
        );
        if use_meadow {
            scene.stream_infinite(cam.eye());
        }
        if sim_secs > 0.0 {
            let mut sim = mirage::physics::Sim::start(&scene);
            let dt = 1.0 / 60.0;
            let steps = (sim_secs / dt).ceil() as usize;
            for _ in 0..steps {
                sim.step(&mut scene, dt);
                for o in &mut scene.objects {
                    let (k, c) = (o.jello.stiffness, o.jello.damping);
                    o.jiggle.update(dt, k, c);
                }
            }
            println!(
                "simulated {:.2}s: {} bounces, last hit {:.1} m/s, {} canopy leaves, {} grass blades, {} fans",
                sim_secs, sim.bounce_count, sim.last_impact_speed, scene.foliage_leaf_count(), scene.grass_blade_count(), sim.fan_count()
            );
        }
        let opts = RenderOptions {
            selected: args.iter().any(|a| a == "--selected").then_some(0),
            held_id: None,
            show_grid: true,
            show_colliders: args.iter().any(|a| a == "--colliders"),
            time: 1.0,
            light_volumes: !args.iter().any(|a| a == "--no-beams"),
            old_lighting: !args.iter().any(|a| a == "--raster-only"),
            shape_path: args.iter().any(|a| a == "--shapes"),
        };
        match capture_png(&out, &scene, &cam, width, height, &opts) {
            Ok(info) => println!("captured {out} ({width}x{height}) with {info}"),
            Err(e) => {
                eprintln!("capture failed: {e}");
                std::process::exit(1);
            }
        }
        return;
    }

    #[cfg(not(target_os = "android"))]
    {
        if let Err(e) = mirage::app::run_desktop() {
            eprintln!("Mirage failed: {e}");
            std::process::exit(1);
        }
    }
}
