// Sun shadow map pass: depth only, seen from the sun.
struct Globals {
  view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,
  light_dir: vec4<f32>,
  light_col: vec4<f32>,
  fog: vec4<f32>,
  viewport: vec4<f32>,
  light_vp: mat4x4<f32>,
  shadow: vec4<f32>, // x texel size, y depth bias, z radius, w strength
  lamp_pos: vec4<f32>,
  lamp_col: vec4<f32>,
  fan_pos: vec4<f32>, // xyz position, w power (0 = off)
  fan_dir: vec4<f32>, // xyz direction, w range
  light_mode: vec4<f32>, // x 1 = old shader lighting, 0 = rasterizer light volumes only
  inv_view_proj: mat4x4<f32>,
  view_rect: vec4<f32>, // x, y, w, h of the 3D viewport in target pixels
};

struct Obj {
  model: mat4x4<f32>,
  color: vec4<f32>,
  color2: vec4<f32>,
  p0: vec4<f32>,
  p1: vec4<f32>,
  size: vec4<f32>,
  jig: vec4<f32>,
  axis: vec4<f32>,
  poke: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var<uniform> o: Obj;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
};

@vertex
fn vs_shadow(in: VIn) -> @builtin(position) vec4<f32> {
  let wp = o.model * vec4<f32>(in.pos, 1.0);
  return g.light_vp * wp;
}
