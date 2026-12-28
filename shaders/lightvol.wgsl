// Rasterizer light volumes. The fixed rasterizer does the light spreading:
// it covers the screen area of each volume, interpolates world position and
// uv across it, rejects hidden pixels with the depth buffer, and adds the
// volumes together with additive blending. The fragment shader only shapes
// each light: sun shafts cut by the sun shadow map, a warm lamp halo, and a
// pool of lamp light on the floor. No baked data, no frame history.
struct Globals {
  view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,   // xyz eye, w time
  light_dir: vec4<f32>, // xyz direction to light, w intensity
  light_col: vec4<f32>, // rgb tint, w ambient
  fog: vec4<f32>,       // rgb, w density
  viewport: vec4<f32>,  // w, h, 1/w, 1/h
  light_vp: mat4x4<f32>,
  shadow: vec4<f32>,    // x texel size, y depth bias, z radius, w strength
  lamp_pos: vec4<f32>,  // xyz position, w radius (0 = off)
  lamp_col: vec4<f32>,  // rgb colour, w intensity
  fan_pos: vec4<f32>,
  fan_dir: vec4<f32>,
  light_mode: vec4<f32>, // x 1 = old shader lighting, 0 = rasterizer light volumes only
  inv_view_proj: mat4x4<f32>,
  view_rect: vec4<f32>, // x, y, w, h of the 3D viewport in target pixels
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) p0: vec4<f32>, // x mode (0 shaft, 1 halo, 2 pool), y strength
  @location(3) color: vec4<f32>,
};

struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) p0: vec4<f32>,
  @location(3) color: vec4<f32>,
};

@vertex
fn vs_lightvol(in: VIn) -> VOut {
  var out: VOut;
  out.world = in.pos;
  out.uv = in.uv;
  out.p0 = in.p0;
  out.color = in.color;
  out.clip = g.view_proj * vec4<f32>(in.pos, 1.0);
  return out;
}

// Soft sun visibility at a world point (5x5 PCF). Used to carve the shafts.
fn sun_vis_pcf(world: vec3<f32>) -> f32 {
  if (g.shadow.w < 0.01) {
    return 1.0;
  }
  let sp = g.light_vp * vec4<f32>(world, 1.0);
  let ndc = sp.xyz / sp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inside = select(0.0, 1.0, uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z <= 1.0);
  let uv_c = clamp(uv, vec2<f32>(0.004), vec2<f32>(0.996));
  let z = ndc.z - g.shadow.y - 0.001;
  let r = g.shadow.x * 2.4;
  var sum = 0.0;
  for (var y = -1; y <= 1; y += 1) {
    for (var x = -1; x <= 1; x += 1) {
      sum += textureSampleCompare(shadow_map, shadow_samp, uv_c + vec2<f32>(f32(x), f32(y)) * r, z);
    }
  }
  let lit = mix(1.0, sum / 9.0, inside);
  return mix(1.0, lit, g.shadow.w);
}

fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(127.1, 311.7));
  q += dot(q, q + 34.5);
  return fract(q.x * q.y);
}

@fragment
fn fs_lightvol(in: VOut) -> @location(0) vec4<f32> {
  let mode = in.p0.x;
  let t = g.cam_pos.w;
  var c = vec3<f32>(0.0);
  if (mode < 0.5) {
    // Sheet parallel to the sun: glows only where sunlight reaches it, so
    // the canopy pattern cuts dappled shafts through the dusty air.
    let vis = sun_vis_pcf(in.world);
    // Thin beam: soft across its width (uv.x), fading at both ends (uv.y).
    let edge_u = smoothstep(0.0, 0.46, in.uv.x) * smoothstep(1.0, 0.54, in.uv.x);
    let edge_v = smoothstep(0.0, 0.20, in.uv.y) * smoothstep(1.0, 0.50, in.uv.y);
    let lane = 0.70 + 0.30 * sin(in.uv.y * 9.0 + in.uv.x * 4.0 + sin(in.uv.y * 3.0 + t * 0.25) * 1.4 + t * 0.12);
    let fine = 0.82 + 0.18 * hash21(floor(vec2<f32>(in.uv.x * 40.0, in.uv.y * 130.0 + t * 0.6)));
    let dust = lane * fine;
    let lift = 0.40 + 0.60 * in.uv.y;
    // Fade beams right next to the camera so a passing sheet never fills the
    // view with a flat wedge.
    let near = smoothstep(2.5, 9.5, distance(in.world, g.cam_pos.xyz));
    c = in.color.rgb * (vis * vis * edge_u * edge_v * dust * lift * near * in.p0.y * in.color.a);
  } else if (mode < 1.5) {
    // Warm lamp halo: two camera-facing additive volumes, cut by nearby
    // leaves and the lamp frame through the depth buffer.
    let r = length((in.uv - vec2<f32>(0.5)) * 2.0);
    if (r > 1.0) {
      discard;
    }
    let core = exp(-r * r * 16.0);
    let halo = pow(max(1.0 - r, 0.0), 3.0) * 0.42;
    let pulse = 1.0 + 0.045 * sin(t * 2.1 + r * 11.0) + 0.02 * sin(t * 5.3);
    c = in.color.rgb * ((core + halo) * pulse * in.p0.y * in.color.a);
  } else if (mode < 2.5) {
    // Pool of warm lamp light on the floor: grass blades and rocks in front
    // of it stay dark, so the pool breaks up around them for free.
    let r = length((in.uv - vec2<f32>(0.5)) * 2.0);
    let fall = pow(clamp(1.0 - r, 0.0, 1.0), 2.0);
    let weave = 0.84 + 0.16 * sin(in.uv.x * 53.0 + t * 0.42) * sin(in.uv.y * 47.0 - in.uv.x * 9.0 + t * 0.31);
    c = in.color.rgb * (fall * weave * in.p0.y * in.color.a);
  } else if (mode < 3.5) {
    // Sunlight card: warm sun over the floor/lawn. The sun shadow map cuts
    // canopy and object shadows straight into the light.
    let vis = sun_vis_pcf(in.world);
    let edge = smoothstep(0.0, 0.16, in.uv.x) * smoothstep(1.0, 0.84, in.uv.x) * smoothstep(0.0, 0.16, in.uv.y) * smoothstep(1.0, 0.84, in.uv.y);
    let vary = 0.88 + 0.12 * sin(in.uv.x * 41.0 + in.uv.y * 31.0);
    c = in.color.rgb * (vis * edge * vary * in.p0.y * in.color.a);
  } else {
    // Lamp light cone: a real 3D volume hanging from the visible lamp down to
    // the floor (properly placed under the lamp, not a camera-facing card).
    // Depth-tested against the scene; the lamp shadow map cuts cube and ball
    // shadows into it, so rays stop where the light is blocked.
    let v = in.uv.y;
    let vis = sun_vis_pcf(in.world);
    let edge = smoothstep(0.0, 0.24, v) * smoothstep(1.0, 0.62, v);
    // Soft smooth streaks around the cone (no per-facet hash, so the cone
    // reads as glowing air, not as flat glass triangles).
    let lane = 0.70 + 0.30 * sin(in.uv.x * 12.566 + sin(v * 4.0 + t * 0.25) * 1.6 + t * 0.08);
    let lane2 = 0.78 + 0.22 * sin(in.uv.x * 31.416 - v * 3.0 + t * 0.14);
    let dust = lane * lane2;
    let fall = 1.0 - 0.60 * v;
    c = in.color.rgb * (vis * vis * edge * dust * fall * in.p0.y * in.color.a);
  }
  return vec4<f32>(c, 0.0);
}
