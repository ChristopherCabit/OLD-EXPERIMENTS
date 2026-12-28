// Rasterizer shadow-light pass. One fullscreen triangle is drawn by the fixed
// rasterizer. The fragment shader rebuilds each pixel's world position from a
// copy of the scene depth buffer, asks the sun shadow map how much sun reaches
// that point, and MULTIPLIES the colour down where it is in shadow. With the
// old shader lighting off this pass makes the dark cast shadows. No frame
// history, no ray tracing, no baked data.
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
fn vs_shadowlight(@builtin(vertex_index) vi: u32) -> VOut {
  // Fullscreen triangle: covers the whole target with uv 0..1.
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

@fragment
fn fs_shadowlight(in: VOut) -> @location(0) vec4<f32> {
  let one = vec4<f32>(1.0, 1.0, 1.0, 1.0); // multiply by 1 = leave the pixel alone
  // Only touch the 3D view rectangle; panel and UI areas stay unchanged.
  let vr = g.view_rect;
  if (in.clip.x < vr.x || in.clip.y < vr.y || in.clip.x >= vr.x + vr.z || in.clip.y >= vr.y + vr.w) {
    return one;
  }
  if (g.shadow.w < 0.01) {
    return one;
  }
  let vuv = (in.clip.xy - vr.xy) / vr.zw;
  let d = textureLoad(scene_depth, vec2<i32>(in.clip.xy), 0);
  if (d >= 0.99999) {
    return one; // background
  }
  let ndc = vec3<f32>(vuv.x * 2.0 - 1.0, 1.0 - vuv.y * 2.0, d);
  let wp = g.inv_view_proj * vec4<f32>(ndc, 1.0);
  let world = wp.xyz / wp.w;

  // Soft sun visibility at the surface point (3x3 PCF, small bias).
  let sp = g.light_vp * vec4<f32>(world, 1.0);
  let sndc = sp.xyz / sp.w;
  let suv = vec2<f32>(sndc.x * 0.5 + 0.5, 0.5 - sndc.y * 0.5);
  let inside = select(0.0, 1.0, suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0 && sndc.z <= 1.0);
  let suv_c = clamp(suv, vec2<f32>(0.004), vec2<f32>(0.996));
  let z = sndc.z - g.shadow.y - 0.0012;
  let r = g.shadow.x * g.shadow.z;
  var sum = 0.0;
  for (var y = -1; y <= 1; y += 1) {
    for (var x = -1; x <= 1; x += 1) {
      sum += textureSampleCompare(shadow_map, shadow_samp, suv_c + vec2<f32>(f32(x), f32(y)) * r, z);
    }
  }
  let lit = mix(1.0, sum / 9.0, inside);

  // Multiply blend: shadowed pixels drop to a cool 20-30% of their colour.
  let shade = mix(vec3<f32>(0.20, 0.235, 0.33), vec3<f32>(1.0), lit);
  return vec4<f32>(shade, 1.0);
}
