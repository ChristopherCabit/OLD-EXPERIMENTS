// Coloured debug lines: grid, axes, collider wireframes.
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
  fan_pos: vec4<f32>, // xyz position, w power (0 = off)
  fan_dir: vec4<f32>, // xyz direction, w range
  light_mode: vec4<f32>, // x 1 = old shader lighting, 0 = rasterizer light volumes only
  inv_view_proj: mat4x4<f32>,
  view_rect: vec4<f32>, // x, y, w, h of the 3D viewport in target pixels
};

@group(0) @binding(0) var<uniform> g: Globals;

struct LineIn {
  @location(0) pos: vec3<f32>,
  @location(1) col: vec4<f32>,
};

struct LineOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) col: vec4<f32>,
  @location(1) world: vec3<f32>,
};

@vertex
fn vs_line(in: LineIn) -> LineOut {
  var out: LineOut;
  out.clip = g.view_proj * vec4<f32>(in.pos, 1.0);
  out.col = vec4<f32>(pow(max(in.col.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), in.col.a);
  out.world = in.pos;
  return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
  let dist = length(g.cam_pos.xyz - in.world);
  let fogf = 1.0 - exp(-dist * g.fog.w);
  let rgb = mix(in.col.rgb, g.fog.rgb, clamp(fogf, 0.0, 1.0));
  return vec4<f32>(rgb, in.col.a);
}
