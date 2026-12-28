# Mirage Engine

A small 3D engine and editor written in Rust on **Vulkan only** (wgpu, WGSL shaders).
One code base: a desktop editor (Windows/Linux) and an **Android APK**.

First test: **the ball in a box room**. Import a 3D model, split it into sections,
give each section its own physics. In the box room a rubber ball drops, bounces on
the floor, squashes on each hit, and springs back. Pick it up with a tap-and-drag
and let go; it is thrown forward and bounces around the room. The jello cube wobbles
and dents when hit or poked.

## What is in the editor

- **Build mode**: on-screen gizmo (X/Y/Z arrows), move objects, import models
  (`.glb`, `.gltf`, `.obj`), split a model into loose sections, duplicate, delete,
  undo/redo, save/load the scene to a JSON file.
- **Simulate mode**: rigid-body physics with Rapier 3D at 120 Hz substeps.
  Tap the ball and drag to hold it. Let go to throw it forward.
- **Per-section physics**: each imported part is its own object with its own
  collider (box, sphere, convex hull), mass, friction, restitution, and a physics
  type (none / static / dynamic / jello / parallax).
- **Soft bodies**: rubber ball and jello use a spring "jiggle" state driven by
  impact events (vertex shader squash, bulge, shear, poke dent). Physics stays
  rigid; the soft look is layered on top.
- **Parallax rendering**:
  - POM (parallax occlusion mapping) panels with procedural patterns (brick,
    cobble, ripples, tiles, hex, planks). Height is traced per pixel in the
    fragment shader.
  - Interior mapping panel: a fake room behind the wall (rooms, shelves, lamps)
    computed from the view ray. No extra geometry.
- **Mobile UI**: touch controls, large buttons, inspector becomes a side sheet.
- **Android import**: bundled sample robot, inbox folder, and the system file
  picker (`models/` folder = `/storage/emulated/0/Android/data/com.mirage.engine/files/Mirage`).

## Graphics pipeline

- **HDR scene target** (`Rgba16Float`): scene shaders output linear light, not display colours.
- **Post chain** (`shaders/post_bright_blur.wgsl`, `shaders/post_composite.wgsl`):
  quarter-res bright extract + two separable Gaussian bloom rounds, ACES tone
  mapping, small saturation lift, soft vignette and a spatial edge-directed
  anti-alias filter.
- **No TAA**: no frame history, no temporal accumulation. Each frame is complete
  on its own, so there is no ghosting or motion smear.
- **Sun shadow map** (`shaders/shadow.wgsl`): depth-only pass seen from a fixed sun
  direction (1024² on Android, 2048² on desktop), 3×3 PCF in the solid, jello and
  parallax shaders. Room walls and floor do not cast shadows.
- **Linear PBR-lite lighting**: cool sky / warm floor hemisphere ambient + sun diffuse
  + specular + rim.
- **Procedural surface kit** (no texture files): plaster, wood planks (grain, knots,
  seams), woven rug, brushed brass, glossy ceramic, warm emissive glow, grass ground
  (patches, clumps, blade streaks, soil), leaf (midrib, side veins, stem and tip
  shading), grass blade, tree bark (vertical ridges, moss near the base), painted
  metal (sheen, scratches, grime, worn edges) and mossy rock. Each object has a
  `surface` kind (`SurfaceKind` in `scene.rs`) that picks the pattern, roughness and
  metalness. Wood, bark, leaf, metal and rock also get procedural bump mapping: the
  normal is perturbed from screen-space derivatives of a height function, so relief
  shows without any texture files.
- **Warm point light**: one lamp per scene (the lamp post or the pendant lamp) adds a
  radius-limited warm point light in the solid, instanced, jello and parallax shaders.
- **Rasterizer light volumes** (`shaders/lightvol.wgsl`): a new additive pass that
  makes the fixed rasterizer do the light spreading. Light is drawn as geometry and
  the rasterizer covers it, interpolates world position and uv, rejects pixels hidden
  by the depth buffer, and adds the volumes with additive blending. The shader only
  shapes each volume: 24 thin beams parallel to the sun cut by the sun shadow map
  (dappled shafts in the forest), two camera-facing warm lamp glow volumes, a pool
  of lamp light on the floor, and (in raster-only lighting) a sunlight card over the
  floor cut by the sun shadow map. No baked data, no frame history, no ray tracing;
  all volumes go in one draw call and rebuild each frame from the sun and the visible
  lamp. Top bar toggles: **✨ Raster Light** (the light volumes, `--no-beams` turns
  them off for captures) and **☀ Old Light** (the old shader lighting: sun, ambient,
  lamp and shadow map inside the surface shaders; `--raster-only` turns it off for
  captures). With **☀ Old Light** off the surface shaders output bare material
  colour only, so every bit of light comes from the rasterizer volumes; the default
  keeps both on (old lighting plus the light volumes), which looked best so far.
  Raster-only is the swap in progress: flat materials, a sunlit floor card, and a
  **shadow-light pass** (`shaders/shadowlight.wgsl`): one fullscreen triangle drawn
  by the rasterizer copies the scene depth, rebuilds world positions and multiplies
  pixels down to a cool 20-30% where the sun shadow map says they are blocked, so
  trees, balls and boxes throw dark cast shadows onto objects, walls and ground.
- **Lamp-only small rooms**: in a small room with a lamp (the Bounce Room) every bit
  of light comes from the visible lamp: no sun, no ambient sky, no fog. In old
  lighting mode the sun and ambient intensities are zeroed and only the lamp point
  light stays. In raster-only mode a fullscreen `lamplight` pass
  (`shaders/lamplight.wgsl`) rebuilds world positions and normals from the depth
  copy and multiplies each pixel by warm lamp light (distance falloff, facing, a
  soft wrap and a small warm bounce from the lamp itself), so sides turned away
  stay dim instead of pure black and darkness fades smoothly toward the corners.
  Old lighting uses the same wrap and bounce. The shadow map in a small lamp room is
  rendered from the lamp looking straight down, so crates, balls and cubes cast real
  dark lamp shadows on the floor and walls in both modes (3×3 soft lookup, dim warm
  bounce only). In place of the old camera-facing halo and floor pool cards (which
  looked like random light beams there), small lamp rooms draw a real 3D **lamp light
  cone** in the light-volume pass: two nested cone shells hanging from the pendant
  lamp down to the floor (56 segments, soft drifting dust streaks). It is depth-tested
  against the scene and its brightness is cut by the lamp shadow map, so the rays sit
  under the visible lamp and fade where cubes and balls block the light. The forest
  room (big room) keeps sun, beams, halo, pool and shadows.
- **Instanced solids** (`shaders/instanced.wgsl`): all solid objects that share one mesh
  are drawn in a single instanced draw call in the world pass and in the shadow pass,
  with no per-object bind group. The demo's 221 pit balls take 1 draw call and the 28
  blocks take 1 draw call.
- **Parallax frames**: frames use `ParallaxMode::Frame`, a carved bead-and-rail
  moulding traced with the same POM march as the panels. POM rays are no longer
  clamped flat at grazing angles: the step count grows with the ray shift and a
  binary search sharpens the hit, so bricks and frames stay solid from the side.
  The solid fallback now only starts inside 1.1 m.
- **Start scene (Bounce Room)** and **final showcase (Forest Room)**: the editor and
  `--capture` start in the simple Bounce Room (a wooden box room with a rubber ball,
  jello cube, crates, trays of balls and parallax panels). The Forest Room with its
  full grass field is the final boss, chosen from the File & Add menu (or `--forest`
  for captures).
- **Forest Room details**: a small forest in a big 16 × 16 × 6.4 m room.
  A lamp post stands in the grass at the centre and lights the room with a real point
  light. Six trees are grown by a procedural algorithm (`src/tree.rs`): a recursive
  branching skeleton (trunk, limbs, branches, twigs, shoots, twiglets) built from
  tapered curved cylinders, then leaves placed along the fine twigs in a golden-angle
  spiral, about 18,000 leaves per tree: **108,000 leaves in total**. Leaves render
  through the GPU foliage pipeline: one leaf mesh, one 64-byte instance per leaf, one
  draw call for the whole forest (two with the sun shadow pass). The vertex shader
  computes the wind at each leaf (changing breeze plus fan cone) and sways, rustles
  and bends it, so every leaf moves every frame with no per-leaf physics body. The
  fragment shader draws the midrib, veins, sun shadow, lamp light and backlit
  translucency. Grabbing takes every leaf inside a circle under the finger on screen (size set
  by the "Finger size" slider, so a small finger grabs fewer): a clump when far away,
  one single leaf when zoomed in close. Yanked leaves leave the GPU canopy and become
  light free physics bodies (low gravity, air drag, flutter torque), then are dragged
  and thrown. The top bar has a **Look / Grab** switch: in Look mode dragging always
  moves the camera, in Grab mode dragging grabs whatever is under the finger (leaves,
  grass, balls, jello). The floor is a procedural grass field of **1,638,400 blades**
  (`src/grass.rs`): every blade is derived from its index by a hash in the grass
  shader (one draw call, no per-blade memory), bends in the breeze and fan cone, and
  can be yanked into its own physics blade like leaves. Thrown balls and other moving
  bodies shove grass and canopy leaves aside in the shaders (up to 32 spheres per
  frame), and a fast body flying through a canopy tears leaves off the tree; the
  scene supports up to 32 rubber balls at once. A heavy duty industrial fan
  (yellow drum housing, ribbed motor, front and rear wire guards, six steel blades,
  cast base with bolts) tilts slightly up and blows a wide cone of moving air across
  the trees, so leaves in the stream sway hard. About 1700 instanced grass tufts take
  one draw call, and five mossy rocks sit in the grass. A rubber ball and a jello cube
  sit near the lamp. The sun comes from the back-left, so shadows fall forward-right
  and never point at the lamp; the dense canopy casts dappled leaf shadows.
- **Box Room demo** (still available in the Scene menu and with `--capture --box`):
  oak plank floor, kilim rug, skirting boards, four framed parallax walls (brick,
  interior window, hex, cobble), a console table with a ceramic vase and books, a
  glowing pendant lamp, two crates, and about 250 simulated rigid bodies: two wooden
  trays with 221 glossy balls, a 28-block pyramid in front of the window, the jello
  cube and the rubber ball. Resting props can sleep, so the pile costs almost no CPU
  after it settles.
- Mobile-first kept: one extra depth pass, quarter-res bloom targets, no texture
  uploads and no extra light passes.

## Endless meadow (infinite world)

Pick **🌍 Infinite Meadow** in the bottom `🗂 Scene ▾` menu (or File & Add) to
enter an endless generated meadow built with the same grass shader and the same
tree builder as the Forest Room.

- The world is flat grass ground, with no walls or edge. The ground, grass and
  trees follow the camera as you walk with **MOVE**, the **LOOK** stick, mouse
  drag or WASD.
- Grass is one moving window of **409,600 blades** around you (160 x 160 cells of
  25 cm, 16 blades per cell, a 40 m window). The window is world-stable: each
  blade stays at its own world spot when the window moves.
- Meadow blades are thin tapered triangles a few cm wide, not 1-pixel lines, so
  close grass looks thick and full and far grass keeps the same look.
- Trees are streamed per 14 m chunk in a 3 x 3 block around you (18 trees,
  4,400 leaves each). Each chunk is generated from its coordinates, so the same
  place always has the same trees when you walk back. Meadow trees use a
  low-poly wood mesh (about 2,000 triangles instead of 63,000, twigs are left
  out), and their canopies skip the sun shadow pass for phone speed.
- The ground slab has a static box collider, so balls and other physics objects
  land and bounce on it.
- Far grass and trees fade into blue distance fog under a clear sky. The sun
  shadow map stays centered on the player.
- `--meadow` captures this scene from the command line (`--tx/--tz` move the
  camera before streaming).
- **△ Shape Path** works here too: sunlit shapes with fog and sky. Grass is
  drawn as analytic camera-facing tuft quads with a procedural blade cutout
  near the camera (7.5 m) and as procedural grass shading on the ground beyond;
  trees use a trunk box, a core sphere and ~80 leaf-cluster quads with
  procedural leaf cutouts. No triangle meshes are drawn on the shape path.

## Controls

| Action | Mouse / keyboard | Touch |
| --- | --- | --- |
| Look around | left drag (mouse orbit) | one-finger drag on empty space (scene follows finger) |
| Select | click | tap (selects only, never throws) |
| Move (Build) | drag the colored gizmo arrows | drag the gizmo arrows |
| Grab the ball (Simulate) | press on the ball and drag, release to throw | finger on the ball (with a little extra reach), drag, lift to throw |
| Poke jello | click | double-tap the jello cube |
| Pan | Shift + drag, or right drag | two-finger drag |
| Zoom | mouse wheel | two-finger pinch |
| Move (walk) | orbit target walk (no stick on desktop) | left stick **MOVE** (left-bottom of view) |
| Look around (first person) | drag | right stick **LOOK** (right-bottom) or one-finger drag |
| Delete | Delete key | button in Inspector |

On touch screens two joysticks sit at the bottom corners of the 3D view: the left
**MOVE** stick walks forward, back and sideways on the floor (it stays inside the
room); the right **LOOK** stick turns and tilts the view in place, like a typical
first-person game. Dragging on the view (mouse or one finger) also looks in place,
and drag right turns right. Panning with two fingers and pinch zoom work as before;
both sticks ramp in and out smoothly. Both sticks work at the same time. Fingers placed on a stick are not counted
as camera fingers, so two free fingers still pan and pinch to zoom as before.
Modes are switched with the **Build** / **Simulate** buttons in the top bar.
The top bar shows a live **FPS** meter (green 50+, yellow 28+, red below); hover it for ms per frame.
Switch scenes with the **🗂 Scene ▾** menu in the bottom bar (Bounce Room, Forest Room,
empty scene); the same presets are in **🗂 File & Add**. The inspector panel now scrolls
as one list (drag or wheel), so the object list and the fields below it stay reachable
on a phone.
**✨ Raster Light** switches the additive rasterizer light volumes; **☀ Old Light**
switches the old shader lighting. Turn **☀ Old Light** off to see the raster-only path.
**△ Shape Path** starts the other half of the swap: a compute shader rasterizes
the scene as analytic shapes into the image with no triangles. Second slice, Bounce
Room only: the room is one analytic box with six face colours, balls are spheres built
from their local mesh radius and position (rotation and camera independent), all other
objects are oriented boxes from their local mesh bounds and transform. The CPU projects
each shape to a screen bound and bins it into 24x24 pixel tiles; a pixel tests only the
shapes in its tile. The old scene pass and the light volumes are skipped, so flat
colours, no textures and no cone are added on top; the lamp, its 4-tap lamp shadow and
the post tone-map still apply. On the software Vulkan driver the Bounce Room shape path
timed faster than the triangle path (`MIRAGE_FRAMES=20` prints ms/frame for
`--capture`), but it is not yet checked on a phone.

### Forest Room performance

The Forest Room still has the same 1,638,400 grass blades and 108,000 canopy
leaves. Speed comes from cheaper drawing, not from fewer blades or leaves:

- Grass blades are drawn as one line each (base and tip vertex) instead of a
  four-triangle strip, with static per-blade data (position, height, width, yaw,
  lean, tone) built once on the CPU and read as instance data. The shader no
  longer repeats seven hashes per vertex.
- Grass cells (16 blades each) are culled on the CPU against the view, and each
  visible blade also has a cheap view test in the shader. Blades stay in the
  field and in picking; only off-screen cells skip drawing.
- Wind time terms are computed once per frame on the CPU; the grass shader uses
  a cheap smooth sine approximation for sway (no trig instructions) and the
  grass fragment shader uses 4 shadow taps instead of 9.
- Leaves use a lighter 8-triangle leaf mesh (9 vertices instead of 18) and a
  2-triangle shadow-only leaf mesh, so all 108,000 leaves still cast canopy
  shadows. Leaves clearly outside the view skip their animation.
- Measured on the software Vulkan driver (llvmpipe), 960x540: about 2.7 s per
  frame before, about 1.25 s after (2.2x). Not yet timed on a phone.

## Desktop build

Needs Rust 1.75+ (tested with 1.100), a Vulkan driver. On Linux: `libx11`, `libxkbcommon`, `wayland` dev packages for winit.

```bash
cargo build --release
./target/release/mirage                 # editor (needs a display)
./target/release/mirage --selftest      # headless logic tests
./target/release/mirage --capture out.png --sim 0.6   # headless Vulkan render
```

`--capture` options: `--width`, `--height`, `--sim <seconds>`, `--yaw`, `--pitch`,
`--dist`, `--tx/--ty/--tz`, `--colliders`, `--no-beams` (no light volumes),
`--raster-only` (old shader lighting off, light volumes only), `--shapes`
(triangle-free compute shape path, all scenes), `--forest` (capture
the Forest Room showcase; the default is the simple Bounce Room). `--box` is still
accepted and means the default Bounce Room.

On Windows the same commands work with MSVC Rust and the Vulkan SDK/driver.

## Android APK

Ready APK: [`dist/mirage-debug.apk`](dist/mirage-debug.apk) (arm64-v8a, min Android 9 / API 28, Vulkan 1.1, debug key).

Rebuild without Gradle:

```bash
export ANDROID_HOME=~/Android/Sdk
export ANDROID_NDK_HOME=~/Android/Sdk/ndk/27.2.12479018
export JAVA_HOME=/path/to/jdk-17
rustup target add aarch64-linux-android
bash scripts/build_android.sh
```

The script runs `cargo build --release --lib --no-default-features --target aarch64-linux-android`,
compiles `android/java/com/mirage/engine/MainActivity.java` (a `NativeActivity` that
also serves the file picker over JNI) with `javac` + `d8`, links the manifest and
assets with `aapt2`, stores `classes.dex` and `libmirage.so` uncompressed, aligns
with `zipalign -P 16` (16 KB pages) and signs with `apksigner` (debug keystore).

Install on a phone:

```bash
adb install -r dist/mirage-debug.apk
adb shell am start -n com.mirage.engine/.MainActivity
```

The app starts in the box room in Simulate mode. To import a model: **File & Add → Import model…**
uses the Android file picker, or copy a `.glb` into the Mirage inbox folder and pick it there.

## PC VR (Pimax Crystal)

Feature-gated OpenXR module: `src/vr.rs`, Cargo feature `vr`.

```bash
cargo run --release --features vr -- --vr
```

It loads the active OpenXR runtime (`openxr_loader.dll` on Windows), prints the
runtime, the headset name, per-eye view resolution, and checks the Vulkan binding
extensions. **Status: probe only, compiled but never run against a headset.**
The stereo HMD renderer is not finished: it needs a raw Vulkan copy layer to
write wgpu output into the OpenXR swapchain images (wgpu 30 cannot wrap an
external `VkImage`). For the Crystal, the runtime is Pimax Play + PimaxXR (or
SteamVR with the Pimax OpenXR runtime set to default).

## Verify

```bash
cargo run -- --selftest
```

Tests: GLB import (8 sections), OBJ import + split loose parts, ball drop with
5 bounces and squash 0.21 that springs back, grab/drag/release throwing the ball
2.3 m forward while it stays in the room, jello poke that settles.
