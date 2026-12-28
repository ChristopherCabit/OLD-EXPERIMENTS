// Rasterizer lamp-light pass for small lamp-lit rooms (Bounce Room). One
// fullscreen triangle drawn by the fixed rasterizer with MULTIPLY blending:
// the fragment shader rebuilds each pixel's world position from the scene
// depth copy, derives the surface normal from it, and outputs warm light from
// the visible lamp only (distance falloff and facing). The result is
// material * lamp light, so every lit pixel comes from the lamp and pixels
// outside its reach go black. No sun, no ambient, no invisible source, no
// frame history.
struct Globals {
  view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,
  light_dir: vec4<f32>,
  light_col: vec4<f32>,
  fog: vec4<f32>,
  viewport: vec4<f32>,
  light_vp: mat4x4<f32>,
  shadow: vec4<f32>,
  lamp_pos: vec4<f32>,
  lamp_col: vec4<f32>,
  fan_pos: vec4<f32>,
  fan_dir: vec4<f32>,
  light_mode: vec4<f32>,
  inv_view_proj: mat4x4<f32>,
  view_rect: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(1) @binding(0) var scene_depth: texture_depth_2d;

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_lamplight(@builtin(vertex_index) vi: u32) -> VOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var out: VOut;
  let xy = pts[vi];
  out.clip = vec4<f32>(xy, 0.0, 1.0);
  out.uv = vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5);
  return out;
}

// Lamp shadow lookup: in a lamp room the shadow map is rendered from the lamp.
fn lamp_vis(world: vec3<f32>, n: vec3<f32>) -> f32 {
  if (g.light_mode.y < 0.5 || g.shadow.w < 0.01) {
    return 1.0;
  }
  let wp = world + n * 0.035;
  let sp = g.light_vp * vec4<f32>(wp, 1.0);
  let ndc = sp.xyz / sp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inside = select(0.0, 1.0, uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z <= 1.0 && sp.w > 0.0);
  let uv_c = clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996));
  let z = ndc.z - g.shadow.y - 0.0015;
  let r = g.shadow.x * g.shadow.z;
  var sum = 0.0;
  for (var y = -1; y <= 1; y += 1) {
    for (var x = -1; x <= 1; x += 1) {
      sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(f32(x), f32(y)) * r, z);
    }
  }
  let lit = mix(1.0, sum / 9.0, inside);
  return mix(1.0, lit, g.shadow.w);
}

@fragment
fn fs_lamplight(in: VOut) -> @location(0) vec4<f32> {
  let one = vec4<f32>(1.0, 1.0, 1.0, 1.0); // multiply by 1 = leave the pixel alone
  // Rebuild world positions first so the screen derivatives see a continuous
  // field across the whole triangle (normal = cross of the two derivatives).
  let vr = g.view_rect;
  let vuv = (in.clip.xy - vr.xy) / vr.zw;
  let d = textureLoad(scene_depth, vec2<i32>(in.clip.xy), 0);
  let ndc = vec3<f32>(vuv.x * 2.0 - 1.0, 1.0 - vuv.y * 2.0, d);
  let wp = g.inv_view_proj * vec4<f32>(ndc, 1.0);
  let world = wp.xyz / max(wp.w, 1e-5);
  var n = normalize(cross(dpdx(world), dpdy(world)));
  let vdir = normalize(g.cam_pos.xyz - world);
  if (dot(n, vdir) < 0.0) {
    n = -n;
  }

  let inside = select(0.0, 1.0, in.clip.x >= vr.x && in.clip.y >= vr.y && in.clip.x < vr.x + vr.z && in.clip.y < vr.y + vr.w);
  if (inside < 0.5 || d >= 0.99999 || g.lamp_pos.w < 0.01 || g.lamp_col.w < 0.01) {
    return one;
  }

  // Light from the visible lamp only.
  let lv = g.lamp_pos.xyz - world;
  let ld = max(length(lv), 0.001);
  let lr = max(g.lamp_pos.w, 0.01);
  let att = clamp(1.0 - ld / lr, 0.0, 1.0);
  let ldir = lv / ld;
  let nl = max(dot(n, ldir), 0.0);
  // Wrap on the terminator plus a small warm bounce from the lamp itself, so
  // dark sides stay dim instead of pure black and the falloff stays smooth.
  let wrap = clamp((dot(n, ldir) + 0.30) / 1.30, 0.0, 1.0);
  let lvis = lamp_vis(world, n);
  // Shadowed points keep only a dim warm bounce, so cubes and balls throw dark
  // lamp shadows on the floor and walls.
  let diff = ((nl * 0.45 + wrap * 0.55) * lvis + 0.18 * (0.30 + 0.70 * lvis)) * att * att * g.lamp_col.w;
  // Multiply blend: material colour * (lamp colour * lamp amount).
  return vec4<f32>(g.lamp_col.rgb * diff, 1.0);
}
