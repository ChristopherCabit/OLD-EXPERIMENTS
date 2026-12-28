//! wgpu renderer. All rendering goes through the Vulkan backend.
//! Pipeline selection per object:
//!   * soft objects (rubber balls, jello)  -> jelly pipeline (vertex deformation)
//!   * Parallax objects beyond switch dist -> parallax pipeline (POM / interior)
//!   * everything else                     -> solid pipeline
//! Debug lines (grid, collider bounds)     -> line pipeline

use crate::geometry::{self, MeshData};
use crate::scene::{DeformKind, ObjKind, ParallaxMode, PhysicsKind, Scene, SurfaceKind, Object};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3};
use std::collections::{HashMap, HashSet};
use wgpu::util::DeviceExt;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Scene rendering target: linear half-float HDR. The post pass tone maps it.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Globals {
    pub view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub light_dir: [f32; 4],
    pub light_col: [f32; 4],
    pub fog: [f32; 4],
    pub viewport: [f32; 4],
    pub light_vp: [[f32; 4]; 4],
    /// x texel size, y depth bias, z pcf radius, w strength (0 disables shadows)
    pub shadow: [f32; 4],
    /// xyz position, w radius (0 = off)
    pub lamp_pos: [f32; 4],
    /// rgb colour, w intensity
    pub lamp_col: [f32; 4],
    /// xyz position, w power (0 = off)
    pub fan_pos: [f32; 4],
    /// xyz direction, w range
    pub fan_dir: [f32; 4],
    /// x = 1: old shader lighting on; x = 0: rasterizer light volumes only.
    pub light_mode: [f32; 4],
    /// Inverse of view_proj, for the rasterizer shadow-light pass.
    pub inv_view_proj: [[f32; 4]; 4],
    /// x, y, width, height of the 3D viewport in target pixels.
    pub view_rect: [f32; 4],
}

/// Uniforms for the post chain (bloom, tone mapping, anti-aliasing).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PostParams {
    pub exposure: f32,
    pub bloom_strength: f32,
    pub threshold: f32,
    pub vignette: f32,
    pub bloom_texel: [f32; 2],
    pub hdr_texel: [f32; 2],
    pub pad: [f32; 2],
    pub pad2: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ObjUniform {
    pub model: [[f32; 4]; 4],
    pub color: [f32; 4],
    pub color2: [f32; 4],
    pub p0: [f32; 4],
    pub p1: [f32; 4],
    pub size: [f32; 4],
    pub jig: [f32; 4],
    pub axis: [f32; 4],
    pub poke: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

/// Per-instance data for the instanced solid pipeline (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstData {
    model: [[f32; 4]; 4],
    color: [f32; 4],
    color2: [f32; 4],
    p0: [f32; 4],
    size: [f32; 4],
}

const INST_STRIDE: u64 = std::mem::size_of::<InstData>() as u64;

/// Per-leaf instance for the dense GPU foliage pipeline (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoliageInst {
    anchor: [f32; 4], // xyz anchor, w scale
    rot: [f32; 4],    // base orientation quaternion
    color: [f32; 4],
    misc: [f32; 4], // x phase
}

const MAX_DISTURBERS: usize = 32;

/// Moving bodies sent to the foliage and grass shaders every frame: up to 32
/// spheres (xyz centre, w radius) plus the grass grid description. Bodies near
/// grass blades or canopy leaves push them aside.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Disturbers {
    grid: [f32; 4],  // origin_x, origin_z, cell size, blades per cell
    dims: [f32; 4],  // cells_x, cells_z, blade count, 0
    count: [u32; 4], // x = active items
    items: [[f32; 4]; MAX_DISTURBERS],
}

const REMOVED_BUF_SIZE: u64 = 512 * 1024;

const FOLIAGE_STRIDE: u64 = std::mem::size_of::<FoliageInst>() as u64;
const FOLIAGE_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4];
const FOLIAGE_BUF_INITIAL: u64 = 256 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    col: [f32; 4],
}

/// Additive light-volume vertex: world position, uv inside the volume,
/// p0 = [mode, strength, index, 0] and the light colour.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LightVolVertex {
    pos: [f32; 3],
    uv: [f32; 2],
    p0: [f32; 4],
    color: [f32; 4],
}

const VERTEX_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];
const INST_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
    3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4,
    7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4
];
const INST_BUF_INITIAL: u64 = 512 * 1024; // 4096 instances
const LINE_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
const LV_ATTRS: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x4, 3 => Float32x4];

const GRASS_INST_ATTRS: [wgpu::VertexAttribute; 3] =
    wgpu::vertex_attr_array![3 => Float32x2, 4 => Uint32, 5 => Uint32];
const GRASS_ATTR_STRIDE: u64 = 16;
const MAX_OBJ_UNIFORM: u64 = 192; // rounded up in buffer size below
const LINE_BUF_INITIAL: u64 = 64 * 1024;
const LV_BUF_INITIAL: u64 = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PipeKind {
    Solid,
    Jelly,
    Parallax,
}

/// Room shell for the shape path: inward box and six face colours.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RoomBox {
    c: [f32; 4],
    h: [f32; 4],
    cols: [[f32; 4]; 6],
}

const ROOM_BYTES: u64 = 128;

/// One analytic shape for the compute shape rasterizer. Mirrors `Shape` in
/// shaders/shapes.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShapeInst {
    pos: [f32; 4],
    ext: [f32; 4],
    ax0: [f32; 4],
    ax1: [f32; 4],
    ax2: [f32; 4],
    col: [f32; 4],
}

const SHAPE_BUF_INITIAL: u64 = 4 * 1024 * 1024;
/// Screen tile size in pixels for the compute shape rasterizer.
const SHAPE_TILE: u32 = 24;
/// Maximum tile count and tile-item entries in the binning buffers.
const TILE_OFF_MAX: usize = 16384;
const TILE_ITEMS_MAX: usize = 524288;
const TILE_OFF_BYTES: u64 = (TILE_OFF_MAX as u64 + 1) * 4;
const TILE_ITEMS_BYTES: u64 = TILE_ITEMS_MAX as u64 * 4;

pub struct RenderOptions {
    pub selected: Option<u32>,
    pub held_id: Option<u32>,
    pub show_grid: bool,
    pub show_colliders: bool,
    pub time: f32,
    /// Rasterizer light volumes: sun shafts, lamp halo and lamp floor pool.
    pub light_volumes: bool,
    /// Old shader lighting (sun, ambient, lamp, shadows inside the surface shaders).
    /// Turn off for raster-only lighting.
    pub old_lighting: bool,
    /// Triangle-free shape path: a compute shader rasterizes analytic shapes
    /// straight into the HDR target (Bounce Room only for now).
    pub shape_path: bool,
}

struct GpuObject {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    ubuf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    mesh_ptr: usize,
}

/// GPU mesh shared by every instance of one instanced batch.
struct InstMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
    vertex_count: usize,
}

struct RenderTargets {
    width: u32,
    height: u32,
    hdr_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    /// Copy of the depth buffer, sampled by the fullscreen shadow-light pass.
    depth_copy_tex: wgpu::Texture,
    depth_copy_view: wgpu::TextureView,
    shadowlight_bg: wgpu::BindGroup,
    bloom_a: wgpu::TextureView,
    bloom_b: wgpu::TextureView,
    bloom_size: (u32, u32),
    bright_bg: wgpu::BindGroup,
    /// Blur passes: reads bloom_a, writes bloom_b.
    blur_a_bg: wgpu::BindGroup,
    /// Reads bloom_b, writes bloom_a.
    blur_b_bg: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,
    /// Bind group for the compute shape rasterizer: shapes, HDR storage view, params.
    shape_bg: wgpu::BindGroup,
}

pub struct Renderer {
    pub format: wgpu::TextureFormat,
    globals_buf: wgpu::Buffer,
    globals_bg: wgpu::BindGroup,
    /// Globals without the shadow map binding, for use inside the shadow pass.
    shadow_globals_bg: wgpu::BindGroup,
    obj_layout: wgpu::BindGroupLayout,
    solid: wgpu::RenderPipeline,
    jelly: wgpu::RenderPipeline,
    parallax: wgpu::RenderPipeline,
    line: wgpu::RenderPipeline,
    lightvol: wgpu::RenderPipeline,
    lightvol_buf: wgpu::Buffer,
    lightvol_cap_bytes: u64,
    lightvol_count: u32,
    /// Compute shape rasterizer (triangle-free first slice).
    shape_pipe: wgpu::ComputePipeline,
    shape_bg_layout: wgpu::BindGroupLayout,
    shapes_buf: wgpu::Buffer,
    shape_cap_bytes: u64,
    shape_params_buf: wgpu::Buffer,
    tile_off_buf: wgpu::Buffer,
    tile_items_buf: wgpu::Buffer,
    room_buf: wgpu::Buffer,
    /// Fullscreen multiply-blend pass that darkens sun-shadowed pixels in
    /// raster-only lighting (old shader lighting off).
    shadowlight: wgpu::RenderPipeline,
    /// Fullscreen additive pass that lights small rooms from the visible lamp.
    lamplight: wgpu::RenderPipeline,
    gl_depth_layout: wgpu::BindGroupLayout,
    shadow: wgpu::RenderPipeline,
    objects: HashMap<u32, GpuObject>,
    line_buf: wgpu::Buffer,
    line_cap_bytes: u64,
    line_count: u32,
    // Sun shadow map.
    shadow_view: wgpu::TextureView,
    shadow_sampler: wgpu::Sampler,
    shadow_texel: f32,
    // HDR target + bloom chain (recreated on resize).
    targets: Option<RenderTargets>,
    post_params_buf: wgpu::Buffer,
    post_sampler: wgpu::Sampler,
    blur_layout: wgpu::BindGroupLayout,
    composite_layout: wgpu::BindGroupLayout,
    bright: wgpu::RenderPipeline,
    blur_h: wgpu::RenderPipeline,
    blur_v: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    // Instanced solid pipeline: one draw call per shared mesh.
    instanced: wgpu::RenderPipeline,
    shadow_inst: wgpu::RenderPipeline,
    inst_meshes: HashMap<usize, InstMesh>,
    inst_buf: wgpu::Buffer,
    inst_cap_bytes: u64,
    // Dense GPU-animated foliage canopy: leaf mesh + one instance per leaf.
    foliage: wgpu::RenderPipeline,
    foliage_shadow: wgpu::RenderPipeline,
    /// Simple two-triangle leaf mesh used only for the sun shadow pass.
    foliage_shadow_mesh: InstMesh,
    foliage_mesh: InstMesh,
    foliage_buf: wgpu::Buffer,
    foliage_cap: u64,
    foliage_count: u32,
    foliage_rev_seen: u64,
    foliage_ptr_seen: usize,
    foliage_total_seen: usize,
    foliage_built: bool,
    // Procedural grass field: one indexed draw, removed-blade bitset, disturbers.
    grass: wgpu::RenderPipeline,
    grass_quad: wgpu::RenderPipeline,
    grass_mesh: InstMesh,
    grass_bg: wgpu::BindGroup,
    removed_buf: wgpu::Buffer,
    dist_buf: wgpu::Buffer,
    grass_rev_seen: u64,
    grass_ptr_seen: usize,
    grass_removed_ptr_seen: usize,
    grass_built: bool,
    /// Pre-built static per-blade data for the grass shader (16 bytes per blade).
    grass_attr_buf: wgpu::Buffer,
    grass_attr_ptr: usize,
    grass_attr_count: u32,
}

fn make_globals_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("globals-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            // Moving bodies for foliage and grass (shoved aside by thrown balls).
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

/// Layout for per-object uniforms (one uniform buffer at binding 0).
fn make_obj_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("obj-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

/// Layout for the bright extract and blur passes: params, source texture, sampler.
fn make_blur_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("post-blur-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

/// Layout for the composite pass: params, HDR scene, bloom, sampler.
fn make_composite_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("post-composite-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

impl Renderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let globals_layout = make_globals_layout(device);
        let obj_layout = make_obj_layout(device);

        // Sun shadow map (fixed size, exists once).
        let shadow_dim: u32 = if cfg!(target_os = "android") { 1024 } else { 2048 };
        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sun-shadow"),
            size: wgpu::Extent3d {
                width: shadow_dim,
                height: shadow_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_texel = 1.0 / shadow_dim as f32;

        let globals_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("disturbers"),
            size: std::mem::size_of::<Disturbers>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals-bg"),
            layout: &globals_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: dist_buf.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world-pipeline-layout"),
            bind_group_layouts: &[Some(&globals_layout), Some(&obj_layout)],
            immediate_size: 0,
        });
        let line_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("line-pipeline-layout"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });

        let solid_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("solid"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/solid.wgsl").into()),
        });
        let jelly_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jelly"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/jelly.wgsl").into()),
        });
        let parallax_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("parallax"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/parallax.wgsl").into()),
        });
        let line_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("line"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/line.wgsl").into()),
        });
        let shadow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/shadow.wgsl").into()),
        });
        let post_bb_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post-bright-blur"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/post_bright_blur.wgsl").into()),
        });
        let post_comp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post-composite"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/post_composite.wgsl").into()),
        });
        let instanced_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("instanced"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/instanced.wgsl").into()),
        });

        let mesh_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_ATTRS,
        };
        let depth_state = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let shadow_globals_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow-globals-bg"),
            layout: &obj_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buf.as_entire_binding(),
            }],
        });

        let mk = |label: &str,
                  module: &wgpu::ShaderModule,
                  vs: &str,
                  fs: &str,
                  layout: &wgpu::PipelineLayout|
         -> wgpu::RenderPipeline {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(mesh_layout.clone())],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Less),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let _ = depth_state;

        let solid = mk("solid", &solid_mod, "vs_solid", "fs_solid", &pipeline_layout);
        let jelly = mk("jelly", &jelly_mod, "vs_jelly", "fs_jelly", &pipeline_layout);
        let parallax = mk("parallax", &parallax_mod, "vs_parallax", "fs_parallax", &pipeline_layout);

        let line = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("line"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &line_mod,
                entry_point: Some("vs_line"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LINE_ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &line_mod,
                entry_point: Some("fs_line"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Depth-only sun shadow pipeline. Its globals group has no shadow map
        // binding (binding the map while writing it would conflict).
        // Light volumes: additive, depth-tested against the scene, no depth writes.
        let lv_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lightvol"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/lightvol.wgsl").into()),
        });
        let lightvol = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lightvol"),
            layout: Some(&line_layout),
            vertex: wgpu::VertexState {
                module: &lv_mod,
                entry_point: Some("vs_lightvol"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LightVolVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &LV_ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &lv_mod,
                entry_point: Some("fs_lightvol"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Shadow-light pass layout: globals group + the copied scene depth.
        let gl_depth_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gl-depth-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let shadowlight_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadowlight-pipeline-layout"),
            bind_group_layouts: &[Some(&globals_layout), Some(&gl_depth_layout)],
            immediate_size: 0,
        });
        let shadowlight_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadowlight"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/shadowlight.wgsl").into()),
        });
        let shadowlight = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadowlight"),
            layout: Some(&shadowlight_pl),
            vertex: wgpu::VertexState {
                module: &shadowlight_mod,
                entry_point: Some("vs_shadowlight"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shadowlight_mod,
                entry_point: Some("fs_shadowlight"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    // Multiply blend: dst = dst * src.
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Dst,
                            dst_factor: wgpu::BlendFactor::Zero,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let lamplight_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lamplight"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/lamplight.wgsl").into()),
        });
        let lamplight = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lamplight"),
            layout: Some(&shadowlight_pl),
            vertex: wgpu::VertexState {
                module: &lamplight_mod,
                entry_point: Some("vs_lamplight"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &lamplight_mod,
                entry_point: Some("fs_lamplight"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    // Multiply blend: dst = material * lamp light.
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Dst,
                            dst_factor: wgpu::BlendFactor::Zero,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::Zero,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let shape_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shape-bg-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: HDR_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let shape_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shape-pipeline-layout"),
            bind_group_layouts: &[Some(&globals_layout), Some(&shape_bg_layout)],
            immediate_size: 0,
        });
        let shape_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shapes"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/shapes.wgsl").into()),
        });
        let shape_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shape-pipe"),
            layout: Some(&shape_pl),
            module: &shape_shader,
            entry_point: Some("cs_shapes"),
            compilation_options: Default::default(),
            cache: None,
        });

        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-pipeline-layout"),
            bind_group_layouts: &[Some(&obj_layout), Some(&obj_layout)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_mod,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(mesh_layout.clone())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        // Post chain: bloom (bright + blur) then tone map / anti-alias.
        let post_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("post-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let post_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post-params"),
            size: std::mem::size_of::<PostParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blur_layout = make_blur_layout(device);
        let composite_layout = make_composite_layout(device);
        let post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post-blur-pipeline-layout"),
            bind_group_layouts: &[Some(&blur_layout)],
            immediate_size: 0,
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post-composite-pipeline-layout"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
        let mk_post = |label: &str,
                       module: &wgpu::ShaderModule,
                       fs: &str,
                       layout: &wgpu::PipelineLayout,
                       target: wgpu::TextureFormat|
         -> wgpu::RenderPipeline {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_full"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let bright = mk_post("post-bright", &post_bb_mod, "fs_bright", &post_pl, HDR_FORMAT);
        let blur_h = mk_post("post-blur-h", &post_bb_mod, "fs_blur_h", &post_pl, HDR_FORMAT);
        let blur_v = mk_post("post-blur-v", &post_bb_mod, "fs_blur_v", &post_pl, HDR_FORMAT);
        let composite = mk_post("post-composite", &post_comp_mod, "fs_composite", &comp_pl, format);

        // Instanced solid pipeline: mesh vertex buffer + a 128-byte instance buffer.
        let inst_layout = wgpu::VertexBufferLayout {
            array_stride: INST_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &INST_ATTRS,
        };
        let inst_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("instanced-pipeline-layout"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let inst_shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("instanced-shadow-pipeline-layout"),
            bind_group_layouts: &[Some(&obj_layout)],
            immediate_size: 0,
        });
        let inst_prim = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        };
        let instanced_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("instanced"),
            layout: Some(&inst_pl),
            vertex: wgpu::VertexState {
                module: &instanced_mod,
                entry_point: Some("vs_inst"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(mesh_layout.clone()), Some(inst_layout.clone())],
            },
            primitive: inst_prim,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &instanced_mod,
                entry_point: Some("fs_inst"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let shadow_inst_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow-instanced"),
            layout: Some(&inst_shadow_pl),
            vertex: wgpu::VertexState {
                module: &instanced_mod,
                entry_point: Some("vs_shadow_inst"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(mesh_layout.clone()), Some(inst_layout)],
            },
            primitive: inst_prim,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: INST_BUF_INITIAL,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Dense foliage pipeline: one leaf mesh + a 64-byte instance per leaf.
        let leaf_inst_layout = wgpu::VertexBufferLayout {
            array_stride: FOLIAGE_STRIDE,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &FOLIAGE_ATTRS,
        };
        let foliage_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("foliage"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/foliage.wgsl").into()),
        });
        let foliage_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("foliage"),
            layout: Some(&inst_pl),
            vertex: wgpu::VertexState {
                module: &foliage_mod,
                entry_point: Some("vs_foliage"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(mesh_layout.clone()), Some(leaf_inst_layout.clone())],
            },
            primitive: inst_prim,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &foliage_mod,
                entry_point: Some("fs_foliage"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let foliage_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("foliage-shadow"),
            layout: Some(&inst_shadow_pl),
            vertex: wgpu::VertexState {
                module: &foliage_mod,
                entry_point: Some("vs_shadow_leaf"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(mesh_layout.clone()), Some(leaf_inst_layout)],
            },
            primitive: inst_prim,
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 3,
                    slope_scale: 3.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let leaf_mesh_data = geometry::new_leaf_lod(1.0, 0.56);
        let leaf_verts: Vec<Vertex> = (0..leaf_mesh_data.positions.len())
            .map(|i| Vertex {
                pos: leaf_mesh_data.positions[i],
                normal: *leaf_mesh_data.normals.get(i).unwrap_or(&[0.0, 1.0, 0.0]),
                uv: *leaf_mesh_data.uvs.get(i).unwrap_or(&[0.0, 0.0]),
            })
            .collect();
        let leaf_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("foliage-leaf-vb"),
            contents: bytemuck::cast_slice(&leaf_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let leaf_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("foliage-leaf-ib"),
            contents: bytemuck::cast_slice(&leaf_mesh_data.indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let foliage_mesh = InstMesh {
            vb: leaf_vb,
            ib: leaf_ib,
            index_count: leaf_mesh_data.indices.len() as u32,
            vertex_count: leaf_verts.len(),
        };
        // Shadow-only leaf: 4 vertices, 2 triangles, same vertex layout and
        // instance data, so all 108k leaves still cast canopy shadows cheaply.
        let leaf_shadow_verts: Vec<Vertex> = vec![
            Vertex { pos: [-0.26, 0.0, -0.48], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0] },
            Vertex { pos: [0.26, 0.0, -0.48], normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0] },
            Vertex { pos: [-0.18, 0.0, 0.48], normal: [0.0, 1.0, 0.0], uv: [0.0, 1.0] },
            Vertex { pos: [0.18, 0.0, 0.48], normal: [0.0, 1.0, 0.0], uv: [1.0, 1.0] },
        ];
        let leaf_shadow_idx: [u32; 6] = [0, 2, 1, 1, 2, 3];
        let leaf_shadow_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("foliage-shadow-vb"),
            contents: bytemuck::cast_slice(&leaf_shadow_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let leaf_shadow_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("foliage-shadow-ib"),
            contents: bytemuck::cast_slice(&leaf_shadow_idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let foliage_shadow_mesh = InstMesh {
            vb: leaf_shadow_vb,
            ib: leaf_shadow_ib,
            index_count: leaf_shadow_idx.len() as u32,
            vertex_count: leaf_shadow_verts.len(),
        };
        let foliage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("foliage-instances"),
            size: FOLIAGE_BUF_INITIAL,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Procedural grass pipeline: the blade mesh is the only vertex buffer;
        // every blade is derived from its instance index in the shader.
        let grass_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grass"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/grass.wgsl").into()),
        });
        let grass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass-layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let grass_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grass-pipeline-layout"),
            bind_group_layouts: &[Some(&globals_layout), Some(&grass_bgl)],
            immediate_size: 0,
        });
        let grass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("grass"),
            layout: Some(&grass_pl),
            vertex: wgpu::VertexState {
                module: &grass_mod,
                entry_point: Some("vs_grass"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: GRASS_ATTR_STRIDE,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &GRASS_INST_ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &grass_mod,
                entry_point: Some("fs_grass"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // Endless-meadow grass: the same blades drawn as thin tapered
        // triangles (3 vertices each) so every blade is a few cm wide.
        let grass_quad_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("grass-quad"),
            layout: Some(&grass_pl),
            vertex: wgpu::VertexState {
                module: &grass_mod,
                entry_point: Some("vs_grass_quad"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: GRASS_ATTR_STRIDE,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &GRASS_INST_ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &grass_mod,
                entry_point: Some("fs_grass"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // One blade: one triangle (2 base corners + tip, y = 0..1 up). Same
        // blade count; a third of the vertices and a quarter of the triangles.
        let blade_verts: Vec<Vertex> = vec![
            Vertex { pos: [-0.5, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, 0.0] },
            Vertex { pos: [0.5, 0.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 0.0] },
            Vertex { pos: [0.0, 1.0, 0.10], normal: [0.0, 0.0, 1.0], uv: [0.5, 1.0] },
        ];
        let blade_idx: Vec<u32> = vec![0, 2, 1];
        let grass_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grass-blade-vb"),
            contents: bytemuck::cast_slice(&blade_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let grass_ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("grass-blade-ib"),
            contents: bytemuck::cast_slice(&blade_idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        let grass_mesh = InstMesh {
            vb: grass_vb,
            ib: grass_ib,
            index_count: blade_idx.len() as u32,
            vertex_count: blade_verts.len(),
        };
        let grass_attr_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grass-attrs"),
            size: 16,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let removed_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grass-removed"),
            size: REMOVED_BUF_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("grass-bg"),
            layout: &grass_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: removed_buf.as_entire_binding(),
            }],
        });

        let line_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lines"),
            size: LINE_BUF_INITIAL,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lightvol_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lightvol"),
            size: LV_BUF_INITIAL,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shapes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shapes"),
            size: SHAPE_BUF_INITIAL,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shape_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shape-params"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_off_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shape-tile-offsets"),
            size: TILE_OFF_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tile_items_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shape-tile-items"),
            size: TILE_ITEMS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let room_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shape-room"),
            size: ROOM_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            format,
            globals_buf,
            globals_bg,
            shadow_globals_bg,
            obj_layout,
            solid,
            jelly,
            parallax,
            line,
            lightvol,
            lightvol_buf,
            lightvol_cap_bytes: LV_BUF_INITIAL,
            lightvol_count: 0,
            shape_pipe,
            shape_bg_layout,
            shapes_buf,
            shape_cap_bytes: SHAPE_BUF_INITIAL,
            shape_params_buf,
            tile_off_buf,
            tile_items_buf,
            room_buf,
            shadowlight,
            lamplight,
            gl_depth_layout,
            shadow: shadow_pipeline,
            objects: HashMap::new(),
            line_buf,
            line_cap_bytes: LINE_BUF_INITIAL,
            line_count: 0,
            shadow_view,
            shadow_sampler,
            shadow_texel,
            targets: None,
            post_params_buf,
            post_sampler,
            blur_layout,
            composite_layout,
            bright,
            blur_h,
            blur_v,
            composite,
            instanced: instanced_pipeline,
            shadow_inst: shadow_inst_pipeline,
            inst_meshes: HashMap::new(),
            inst_buf,
            inst_cap_bytes: INST_BUF_INITIAL,
            foliage: foliage_pipeline,
            foliage_shadow: foliage_shadow_pipeline,
            foliage_mesh,
            foliage_shadow_mesh,
            foliage_buf,
            foliage_cap: FOLIAGE_BUF_INITIAL,
            foliage_count: 0,
            foliage_rev_seen: 0,
            foliage_ptr_seen: 0,
            foliage_total_seen: 0,
            foliage_built: false,
            grass: grass_pipeline,
            grass_quad: grass_quad_pipeline,
            grass_mesh,
            grass_bg,
            removed_buf,
            dist_buf,
            grass_rev_seen: 0,
            grass_ptr_seen: 0,
            grass_removed_ptr_seen: 0,
            grass_built: false,
            grass_attr_buf,
            grass_attr_ptr: 0,
            grass_attr_count: 0,
        }
    }

    /// Create the shared GPU mesh for an instanced batch if it does not exist.
    fn ensure_inst_mesh(&mut self, device: &wgpu::Device, ptr: usize, mesh: &MeshData) {
        let vcount = mesh.positions.len();
        let icount = mesh.indices.len().max(3);
        if let Some(m) = self.inst_meshes.get(&ptr) {
            if m.vertex_count == vcount && m.index_count as usize == icount {
                return;
            }
        }
        let verts: Vec<Vertex> = (0..vcount)
            .map(|i| Vertex {
                pos: mesh.positions[i],
                normal: *mesh.normals.get(i).unwrap_or(&[0.0, 1.0, 0.0]),
                uv: *mesh.uvs.get(i).unwrap_or(&[0.0, 0.0]),
            })
            .collect();
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inst-mesh-vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = if mesh.indices.is_empty() {
            vec![0u32, 0, 0]
        } else {
            mesh.indices.clone()
        };
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inst-mesh-ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        self.inst_meshes.insert(
            ptr,
            InstMesh {
                vb,
                ib,
                index_count: indices.len() as u32,
                vertex_count: vcount,
            },
        );
    }

    /// Create the HDR scene target, depth buffer, quarter-res bloom chain and
    /// their bind groups. Called again when the window size changes.
    fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if let Some(t) = &self.targets {
            if t.width == width && t.height == height {
                return;
            }
        }
        let mk_tex = |label: &str, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let hdr_view = mk_tex(
            "hdr-scene",
            width,
            height,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING,
        );
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene-depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_copy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("scene-depth-copy"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_copy_view = depth_copy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let shadowlight_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadowlight-bg"),
            layout: &self.gl_depth_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth_copy_view),
            }],
        });
        let bw = (width / 4).max(1);
        let bh = (height / 4).max(1);
        let bloom_usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let bloom_a = mk_tex("bloom-a", bw, bh, HDR_FORMAT, bloom_usage);
        let bloom_b = mk_tex("bloom-b", bw, bh, HDR_FORMAT, bloom_usage);

        let params_binding = self.post_params_buf.as_entire_binding();
        let bright_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post-bright-bg"),
            layout: &self.blur_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.post_sampler) },
            ],
        });
        let mk_blur_bg = |label: &str, src: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.blur_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_binding.clone() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.post_sampler) },
                ],
            })
        };
        let blur_a_bg = mk_blur_bg("post-blur-a-bg", &bloom_a);
        let blur_b_bg = mk_blur_bg("post-blur-b-bg", &bloom_b);
        let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post-composite-bg"),
            layout: &self.composite_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_binding },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bloom_a) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.post_sampler) },
            ],
        });
        let shape_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shape-bg"),
            layout: &self.shape_bg_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.shapes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.shape_params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.tile_off_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.tile_items_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.room_buf.as_entire_binding(),
                },
            ],
        });
        self.targets = Some(RenderTargets {
            width,
            height,
            hdr_view,
            depth_tex,
            depth_view,
            depth_copy_tex,
            depth_copy_view,
            shadowlight_bg,
            bloom_a,
            bloom_b,
            bloom_size: (bw, bh),
            bright_bg,
            blur_a_bg,
            blur_b_bg,
            composite_bg,
            shape_bg,
        });
    }

    fn ensure_gpu_object(&mut self, device: &wgpu::Device, obj: &Object) {
        let ptr = std::sync::Arc::as_ptr(&obj.mesh) as usize;
        if let Some(g) = self.objects.get(&obj.id) {
            if g.mesh_ptr == ptr {
                return;
            }
        }
        let n = obj.mesh.positions.len();
        let verts: Vec<Vertex> = (0..n)
            .map(|i| Vertex {
                pos: obj.mesh.positions[i],
                normal: *obj.mesh.normals.get(i).unwrap_or(&[0.0, 1.0, 0.0]),
                uv: *obj.mesh.uvs.get(i).unwrap_or(&[0.0, 0.0]),
            })
            .collect();
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = if obj.mesh.indices.is_empty() {
            vec![0u32, 0, 0]
        } else {
            obj.mesh.indices.clone()
        };
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh-ib"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("obj-ubo"),
            size: 192,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("obj-bg"),
            layout: &self.obj_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            }],
        });
        let _ = MAX_OBJ_UNIFORM;
        self.objects.insert(
            obj.id,
            GpuObject {
                vb,
                ib,
                index_count: indices.len() as u32,
                ubuf,
                bg,
                mesh_ptr: ptr,
            },
        );
    }

    fn make_uniform(
        &self,
        obj: &Object,
        eye: Vec3,
        opts: &RenderOptions,
    ) -> (PipeKind, ObjUniform) {
        let selected = if opts.selected == Some(obj.id) { 1.0 } else { 0.0 };
        let model = obj.model();
        let half = obj.mesh.half_extents() * obj.scale.abs();
        let dist = (eye - obj.pos).length();

        let mut u = ObjUniform {
            model: model.to_cols_array_2d(),
            color: obj.color,
            color2: obj.color2,
            p0: [0.6, 0.0, selected, 0.0],
            p1: [0.0, 0.0, dist, 0.0],
            size: [half.x, half.y, half.z, 0.0],
            jig: [0.0, 0.0, 0.0, 0.0],
            axis: [0.0, 1.0, 0.0, 0.0],
            poke: [0.0, 0.0, 0.0, 0.1],
        };

        if obj.deform != DeformKind::None {
            let is_ball = obj.deform == DeformKind::Ball;
            let radius = if is_ball {
                let h = obj.mesh.half_extents();
                (h.x.max(h.y).max(h.z)) * obj.scale.abs().x.max(obj.scale.y).max(obj.scale.z)
            } else {
                (obj.mesh.half_extents().y * obj.scale.y.abs()).max(0.05)
            };
            let radius = radius.max(0.02);
            let hold = if opts.held_id == Some(obj.id) { 0.10 } else { 0.0 };
            let j = &obj.jiggle;
            let ax = j.axis.normalize_or_zero();
            u.p0 = [
                if is_ball { 0.0 } else { 1.0 },
                radius,
                obj.jello.stiffness,
                hold,
            ];
            u.p1 = [selected, 0.0, dist, 0.0];
            u.size = [half.x, half.y, half.z, radius];
            u.jig = [j.offset.x, j.offset.y, j.offset.z, j.squash];
            u.axis = [
                if ax.length_squared() > 0.1 { ax.x } else { 0.0 },
                if ax.length_squared() > 0.1 { ax.y } else { 1.0 },
                if ax.length_squared() > 0.1 { ax.z } else { 0.0 },
                j.poke_amp,
            ];
            u.poke = [j.poke.x, j.poke.y, j.poke.z, radius * 0.62];
            return (PipeKind::Jelly, u);
        }

        if obj.physics == PhysicsKind::Parallax && dist > obj.parallax.distance {
            let p = &obj.parallax;
            let pat = match p.pattern {
                crate::scene::ParallaxPattern::Brick => 0.0,
                crate::scene::ParallaxPattern::Cobble => 1.0,
                crate::scene::ParallaxPattern::Ripples => 2.0,
                crate::scene::ParallaxPattern::Tiles => 3.0,
                crate::scene::ParallaxPattern::Hex => 4.0,
                crate::scene::ParallaxPattern::Planks => 5.0,
            };
            // Surface and interior panels take their colours from the pattern.
            // Frames keep their own colours (light wood/brass and groove tone).
            if p.mode != ParallaxMode::Frame {
                u.color = p.pattern.color_a();
                u.color2 = p.pattern.color_b();
            }
            let mode_id = match p.mode {
                ParallaxMode::Surface => 0.0,
                ParallaxMode::Interior => 1.0,
                ParallaxMode::Frame => 2.0,
            };
            u.p0 = [
                mode_id,
                pat,
                p.depth.clamp(0.02, 1.5),
                p.tile.clamp(0.05, 4.0),
            ];
            u.p1 = [
                p.steps.clamp(4, 64) as f32,
                p.rooms.clamp(0.5, 5.0),
                p.distance,
                selected,
            ];
            return (PipeKind::Parallax, u);
        }

        // Solid material: roughness, metallic, selected, pattern id.
        let (rough, metal, pat) = match obj.surface {
            SurfaceKind::Flat => {
                if obj.kind == ObjKind::Room {
                    (0.45, 0.05, 0.0)
                } else {
                    (0.62, 0.0, 0.0)
                }
            }
            SurfaceKind::Plaster => (0.92, 0.0, 1.0),
            SurfaceKind::Wood => (0.50, 0.0, 2.0),
            SurfaceKind::Rug => (0.98, 0.0, 3.0),
            SurfaceKind::Brass => (0.30, 0.55, 4.0),
            SurfaceKind::Ceramic => (0.15, 0.0, 0.0),
            SurfaceKind::Glow => (0.50, 0.0, 5.0),
            SurfaceKind::Grass => (0.92, 0.0, 7.0),
            SurfaceKind::Leaf => (0.58, 0.0, 6.0),
            SurfaceKind::GrassBlade => (0.85, 0.0, 8.0),
            SurfaceKind::Bark => (0.86, 0.0, 9.0),
            SurfaceKind::Metal => (0.42, 0.35, 10.0),
            SurfaceKind::Rock => (0.88, 0.0, 11.0),
        };
        u.p0 = [rough, metal, selected, pat];
        u.p1 = [0.0, 0.0, dist, 0.0];
        (PipeKind::Solid, u)
    }

    fn build_lines(&self, scene: &Scene, opts: &RenderOptions) -> Vec<LineVertex> {
        let mut out: Vec<LineVertex> = Vec::new();
        let mut push = |a: Vec3, b: Vec3, c: [f32; 4]| {
            out.push(LineVertex {
                pos: a.to_array(),
                col: c,
            });
            out.push(LineVertex {
                pos: b.to_array(),
                col: c,
            });
        };
        if opts.show_grid && !scene.infinite {
            let ext = 8.0f32;
            let y = 0.004f32;
            for i in -8..=8 {
                let f = i as f32;
                let major = i % 4 == 0;
                let c = if major {
                    [0.46, 0.54, 0.68, 0.55]
                } else {
                    [0.32, 0.38, 0.50, 0.30]
                };
                push(Vec3::new(f, y, -ext), Vec3::new(f, y, ext), c);
                let cx = if i == 0 {
                    [0.95, 0.35, 0.30, 0.9]
                } else if major {
                    [0.46, 0.54, 0.68, 0.55]
                } else {
                    [0.32, 0.38, 0.50, 0.30]
                };
                let cz = if i == 0 {
                    [0.32, 0.52, 0.98, 0.9]
                } else if major {
                    [0.46, 0.54, 0.68, 0.55]
                } else {
                    [0.32, 0.38, 0.50, 0.30]
                };
                push(Vec3::new(-ext, y, f), Vec3::new(ext, y, f), cx);
                let _ = cz;
            }
        }
        if opts.show_colliders {
            for obj in &scene.objects {
                if !obj.visible || obj.physics == PhysicsKind::None {
                    continue;
                }
                let (mn, mx) = obj.world_aabb();
                let c = match obj.physics {
                    PhysicsKind::Static => [0.82, 0.85, 0.92, 0.55],
                    PhysicsKind::Dynamic => [1.0, 0.70, 0.22, 0.85],
                    PhysicsKind::Jello => [0.40, 1.0, 0.55, 0.85],
                    PhysicsKind::Parallax => [1.0, 0.35, 0.90, 0.95],
                    PhysicsKind::None => [0.5, 0.5, 0.5, 0.4],
                };
                let p = |x: f32, y: f32, z: f32| {
                    Vec3::new(
                        if x > 0.5 { mx.x } else { mn.x },
                        if y > 0.5 { mx.y } else { mn.y },
                        if z > 0.5 { mx.z } else { mn.z },
                    )
                };
                for (a, b) in [
                    (p(0.0, 0.0, 0.0), p(1.0, 0.0, 0.0)),
                    (p(0.0, 0.0, 1.0), p(1.0, 0.0, 1.0)),
                    (p(0.0, 1.0, 0.0), p(1.0, 1.0, 0.0)),
                    (p(0.0, 1.0, 1.0), p(1.0, 1.0, 1.0)),
                    (p(0.0, 0.0, 0.0), p(0.0, 1.0, 0.0)),
                    (p(1.0, 0.0, 0.0), p(1.0, 1.0, 0.0)),
                    (p(0.0, 0.0, 1.0), p(0.0, 1.0, 1.0)),
                    (p(1.0, 0.0, 1.0), p(1.0, 1.0, 1.0)),
                    (p(0.0, 0.0, 0.0), p(0.0, 0.0, 1.0)),
                    (p(1.0, 0.0, 0.0), p(1.0, 0.0, 1.0)),
                    (p(0.0, 1.0, 0.0), p(0.0, 1.0, 1.0)),
                    (p(1.0, 1.0, 0.0), p(1.0, 1.0, 1.0)),
                ] {
                    push(a, b, c);
                }
            }
        }
        out
    }

    /// Sun light view-projection and shadow parameters for this frame.
    /// `center` and `extent` come from the room bounds so big rooms get a big
    /// enough shadow box.
    fn sun_light(&self, center: Vec3, extent: f32) -> (Mat4, [f32; 4]) {
        // Sun from the back-left: shadows fall forward-right, away from the lamp.
        let l = Vec3::new(-0.52, 0.78, 0.34).normalize();
        let dist = extent * 1.8 + 8.0;
        let eye = center + l * dist;
        let view = Mat4::look_at_rh(eye, center, Vec3::Y);
        let proj = Mat4::orthographic_rh(
            -extent,
            extent,
            -extent,
            extent,
            0.5,
            dist + extent * 2.0 + 4.0,
        );
        let light_vp = proj * view;
        // x texel size, y depth bias, z pcf radius in texels, w strength
        (light_vp, [self.shadow_texel, 0.0018, 1.5, 1.0])
    }

    /// Point-lamp shadow view-projection: a wide perspective looking straight
    /// down from the lamp, covering the floor and lower walls of a small room.
    fn lamp_shadow(&self, lamp_pos: &[f32; 4]) -> (Mat4, [f32; 4]) {
        let lp = Vec3::new(lamp_pos[0], lamp_pos[1], lamp_pos[2]);
        let view = Mat4::look_at_rh(lp, lp - Vec3::Y * 3.0, Vec3::Z);
        let proj = Mat4::perspective_rh(112f32.to_radians(), 1.0, 0.06, 9.0);
        (proj * view, [self.shadow_texel, 0.0025, 1.3, 1.0])
    }

    /// Render the 3D scene into the internal HDR target. Runs the sun shadow
    /// pass first, then the world pass inside `viewport_px` (pixels of the
    /// whole target: x, y, width, height from the top-left corner).
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        cam: &Camera,
        width: u32,
        height: u32,
        // Sub-rectangle of the target used by the 3D view: x, y, width, height
        // in pixels (top-left origin). The editor passes the free area between
        // its panels here, so picking and drawing use the same projection.
        viewport_px: [f32; 4],
        opts: &RenderOptions,
    ) {
        self.ensure_targets(device, width, height);
        let wf = width.max(1) as f32;
        let hf = height.max(1) as f32;
        let vx = viewport_px[0].clamp(0.0, wf - 1.0).floor() as u32;
        let vy = viewport_px[1].clamp(0.0, hf - 1.0).floor() as u32;
        let vw = (viewport_px[2].min(wf - vx as f32).max(1.0)).floor().max(1.0) as u32;
        let vh = (viewport_px[3].min(hf - vy as f32).max(1.0)).floor().max(1.0) as u32;
        let aspect = vw as f32 / vh as f32;
        let eye = cam.eye();
        let view_proj = cam.view_proj(aspect);
        let inv_view_proj = view_proj.inverse();
        // Fit the sun shadow box to the room, if the scene has one.
        let mut rmin = Vec3::splat(f32::INFINITY);
        let mut rmax = Vec3::splat(f32::NEG_INFINITY);
        let mut has_room = false;
        for o in &scene.objects {
            if o.kind == ObjKind::Room && o.visible {
                let (a, b) = o.world_aabb();
                rmin = rmin.min(a);
                rmax = rmax.max(b);
                has_room = true;
            }
        }
        let infinite = scene.infinite;
        let (sc, se) = if has_room {
            let c = (rmin + rmax) * 0.5;
            let e = ((rmax.x - rmin.x).max(rmax.z - rmin.z) * 0.5 + 1.4).max(5.6);
            (c, e)
        } else if infinite {
            // Endless meadow: keep the sun shadow map centered on the player.
            (Vec3::new(eye.x, 1.0, eye.z), 15.0)
        } else {
            (Vec3::new(0.0, 1.1, 0.0), 5.6)
        };
        // The first visible object with a light radius is the warm point light.
        let (lamp_pos, lamp_col) = match scene.objects.iter().find(|o| o.visible && o.light > 0.0) {
            Some(o) => ([o.pos.x, o.pos.y, o.pos.z, o.light], [1.0, 0.74, 0.44, 2.6]),
            None => ([0.0, -100.0, 0.0, 0.01], [0.0, 0.0, 0.0, 0.0]),
        };
        // Small lamp-lit rooms (Bounce Room) take all light from the visible
        // lamp: no sun, no ambient sky, no fog. Big rooms (forest) keep the sun.
        let lamp_room = has_room && (rmax.x - rmin.x) <= 8.0 && lamp_pos[3] > 0.1;
        // Triangle-free shape path (first slice): compute shader rasterizes
        // analytic shapes into the HDR target; Bounce Room only for now.
        let shape_active = opts.shape_path;
        // In a lamp room the shadow map is rendered from the lamp looking down,
        // so the lamp itself casts real shadows; big rooms keep the sun map.
        let (light_vp, shadow) = if lamp_room {
            self.lamp_shadow(&lamp_pos)
        } else {
            self.sun_light(sc, se)
        };
        // The first visible fan is the wind source for the foliage shader.
        let (fan_pos, fan_dir) = match scene
            .objects
            .iter()
            .find(|o| o.visible && o.fan && o.fan_power > 0.0)
        {
            Some(o) => {
                let d = (o.rot * Vec3::Z).normalize_or_zero();
                let p = o.pos + d * 0.15;
                ([p.x, p.y, p.z, o.fan_power], [d.x, d.y, d.z, 16.0])
            }
            None => ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 16.0]),
        };

        // ---- Rasterizer light volumes: additive meshes that let the fixed
        // rasterizer spread the light (coverage, interpolation, depth rejection
        // against the scene, additive blend), while the shader only shapes each
        // beam. Built fresh every frame from the sun and the visible lamp.
        let mut vols: Vec<LightVolVertex> = Vec::new();
        if opts.light_volumes {
            let quad = |out: &mut Vec<LightVolVertex>,
                        c: Vec3,
                        ax: Vec3,
                        ay: Vec3,
                        hx: f32,
                        hy: f32,
                        p0: [f32; 4],
                        col: [f32; 4]| {
                let pts = [
                    (c - ax * hx - ay * hy, [0.0f32, 0.0f32]),
                    (c + ax * hx - ay * hy, [1.0f32, 0.0f32]),
                    (c + ax * hx + ay * hy, [1.0f32, 1.0f32]),
                    (c - ax * hx + ay * hy, [0.0f32, 1.0f32]),
                ];
                for (pos, uv) in pts {
                    out.push(LightVolVertex {
                        pos: pos.to_array(),
                        uv,
                        p0,
                        color: col,
                    });
                }
            };
            // Sun shafts: four sheets parallel to the sun, lit only where the
            // sun shadow map says sunlight reaches them. Big rooms only.
            if has_room && (rmax.x - rmin.x) > 8.0 {
                let l = Vec3::new(-0.52, 0.78, 0.34).normalize();
                let side = l.cross(Vec3::Y).normalize_or_zero();
                let nrm = side.cross(l).normalize_or_zero();
                let center = (rmin + rmax) * 0.5 - Vec3::Y * 0.3;
                let span = ((rmax.x - rmin.x).max(rmax.z - rmin.z) * 0.5).min(8.0);
                // A fan of thin beams parallel to the sun. The sun shadow map
                // cuts each beam, so only gaps in the canopy glow: dappled
                // shafts crossing the dusty air in different places.
                let rows = 4usize;
                let cols = 6usize;
                let mut idx = 0usize;
                for r in 0..rows {
                    let fr = (r as f32 + 0.5) / rows as f32 - 0.5;
                    for k in 0..cols {
                        let fk = (k as f32 + 0.5) / cols as f32 - 0.5;
                        let jit = (((r * 31 + k * 17) % 7) as f32 / 7.0 - 0.5) * 0.9;
                        let p = center + nrm * (fr * 7.2) + side * (fk * span * 1.60 + jit);
                        let w = 0.38 + 0.12 * ((r + k) % 3) as f32;
                        let strength = 0.050 + 0.032 * ((r * 3 + k) % 4) as f32 / 3.0;
                        quad(
                            &mut vols,
                            p,
                            side,
                            l,
                            w,
                            5.6,
                            [0.0, strength, idx as f32, 0.0],
                            [1.0, 0.82, 0.56, 1.0],
                        );
                        idx += 1;
                    }
                }
            }
            // Lamp glow + floor pool for big rooms (forest). Small lamp rooms
            // skip them: the lamp light is already computed per surface, and
            // camera-facing glow cards there looked like stray light beams.
            if !lamp_room && lamp_pos[3] > 0.1 && lamp_col[3] > 0.01 {
                let lp = Vec3::new(lamp_pos[0], lamp_pos[1], lamp_pos[2]);
                let radius = lamp_pos[3];
                let vd = (eye - lp).normalize_or_zero();
                let right = vd.cross(Vec3::Y).normalize_or_zero();
                let up = right.cross(vd).normalize_or_zero();
                let base = lp + vd * 0.32;
                // Keep the glow below the ceiling: a lamp hung near the roof
                // gets a small tight halo, so the depth buffer never cuts it.
                let headroom = if has_room { (rmax.y - lp.y).max(0.2) + 0.15 } else { 12.0 };
                let s1 = (radius * 0.20).clamp(0.6, 1.8).min(headroom * 0.55);
                quad(
                    &mut vols,
                    base,
                    right,
                    up,
                    s1,
                    s1,
                    [1.0, 0.66, 0.0, 0.0],
                    [1.0, 0.64, 0.32, 1.0],
                );
                quad(
                    &mut vols,
                    base,
                    right,
                    up,
                    (s1 * 2.6).min(headroom),
                    (s1 * 2.6).min(headroom),
                    [1.0, 0.07, 0.0, 0.0],
                    [1.0, 0.60, 0.30, 1.0],
                );
                let ph = (radius * 0.42).clamp(1.6, 4.2);
                // Slightly above the grass tips so the pool tints the lawn;
                // balls, rocks and the lamp base still cut it via depth.
                let pc = Vec3::new(lp.x, 0.42, lp.z);
                quad(
                    &mut vols,
                    pc,
                    Vec3::X,
                    Vec3::Z,
                    ph,
                    ph,
                    [2.0, 0.13, 0.0, 0.0],
                    [1.0, 0.56, 0.24, 1.0],
                );
            }
            // Lamp light cone for small lamp rooms: real 3D cone volumes hanging
            // from the visible lamp down to the floor. Depth-tested and cut by
            // the lamp shadow map, so the rays sit under the lamp and stop at
            // cubes and balls instead of appearing in random places.
            if lamp_room && lamp_pos[3] > 0.1 && lamp_col[3] > 0.01 {
                let lp = Vec3::new(lamp_pos[0], lamp_pos[1], lamp_pos[2]);
                let radius = lamp_pos[3];
                let apex = Vec3::new(lp.x, (lp.y - 0.16).max(0.3), lp.z);
                let ground = 0.05f32;
                let rim = (radius * 0.30).clamp(1.3, 2.8);
                let segs = 56usize;
                let tau = std::f32::consts::TAU;
                // Two nested shells: a soft inner core and a wider fringe, kept
                // gentle so the cone reads as light in the air, not a white veil.
                for (f, strength) in [(1.0f32, 0.065f32), (0.62, 0.045)] {
                    let r = rim * f;
                    for i in 0..segs {
                        let a0 = (i as f32 / segs as f32) * tau;
                        let a1 = ((i + 1) as f32 / segs as f32) * tau;
                        let u0 = i as f32 / segs as f32;
                        let u1 = (i + 1) as f32 / segs as f32;
                        let rim0 = Vec3::new(apex.x + a0.cos() * r, ground, apex.z + a0.sin() * r);
                        let rim1 = Vec3::new(apex.x + a1.cos() * r, ground, apex.z + a1.sin() * r);
                        let col = [1.0, 0.72, 0.40, 1.0];
                        let p0 = [4.0, strength, 0.0, 0.0];
                        for (pos, u, v) in [
                            (apex, (u0 + u1) * 0.5, 0.0f32),
                            (rim1, u1, 1.0f32),
                            (rim0, u0, 1.0f32),
                        ] {
                            vols.push(LightVolVertex {
                                pos: pos.to_array(),
                                uv: [u, v],
                                p0,
                                color: col,
                            });
                        }
                    }
                }
            }
            // Sunlight card over the whole floor: the rasterizer paints warm
            // sun onto the floor and lawn, cut by the sun shadow map (so canopy
            // and ball shadows land on the ground without shader lighting).
            // Only in raster-only lighting outside lamp rooms: with the old
            // lighting on, or in a lamp-only room, there is no sun card.
            if has_room && !opts.old_lighting && !lamp_room {
                let c = (rmin + rmax) * 0.5;
                let fx = ((rmax.x - rmin.x) * 0.5 - 0.20).max(0.5);
                let fz = ((rmax.z - rmin.z) * 0.5 - 0.20).max(0.5);
                let big = (rmax.x - rmin.x) > 8.0;
                let strength = if big { 0.20 } else { 0.13 };
                quad(
                    &mut vols,
                    Vec3::new(c.x, 0.43, c.z),
                    Vec3::X,
                    Vec3::Z,
                    fx,
                    fz,
                    [3.0, strength, 0.0, 0.0],
                    [1.0, 0.82, 0.55, 1.0],
                );
            }
        }
        self.lightvol_count = vols.len() as u32;
        if !vols.is_empty() {
            let bytes = bytemuck::cast_slice(&vols);
            let needed = bytes.len() as u64;
            if needed > self.lightvol_cap_bytes {
                let cap = needed.next_power_of_two();
                self.lightvol_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("lightvol"),
                    size: cap,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.lightvol_cap_bytes = cap;
            }
            queue.write_buffer(&self.lightvol_buf, 0, bytes);
        }
        let globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, opts.time],
            // Sun: strong warm key light, so lit surfaces reach into HDR and bloom.
            light_dir: [-0.52, 0.78, 0.34, if lamp_room { 0.0 } else { 1.35 }],
            light_col: [1.0, 0.97, 0.92, if lamp_room { 0.0 } else { 0.36 }],
            fog: if infinite {
                [0.26, 0.44, 0.86, 0.048]
            } else {
                [0.020, 0.028, 0.050, if lamp_room { 0.0 } else { 0.022 }]
            },
            viewport: [
                vw as f32,
                vh as f32,
                1.0 / vw as f32,
                1.0 / vh as f32,
            ],
            light_vp: light_vp.to_cols_array_2d(),
            shadow,
            lamp_pos,
            lamp_col,
            fan_pos,
            fan_dir,
            light_mode: [
                if opts.old_lighting { 1.0 } else { 0.0 },
                if lamp_room { 1.0 } else { 0.0 },
                if infinite { 1.0 } else { 0.0 },
                0.0,
            ],
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            view_rect: [vx as f32, vy as f32, vw as f32, vh as f32],
        };
        queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));

        // Moving bodies that push foliage and grass aside (up to 32 spheres).
        let mut dist = Disturbers {
            grid: [0.0; 4],
            dims: [0.0; 4],
            count: [0; 4],
            items: [[0.0; 4]; MAX_DISTURBERS],
        };
        // Time terms for the grass wind, computed once per frame instead of
        // once per blade vertex. The grass shader reads them from `grid`.
        let wt = opts.time;
        dist.grid = [(wt * 0.45).sin(), (wt * 0.9).sin(), (wt * 0.37).cos(), 0.0];
        let mut nd = 0usize;
        for o in &scene.objects {
            if !o.visible || !matches!(o.physics, PhysicsKind::Dynamic | PhysicsKind::Jello) {
                continue;
            }
            // Loose leaves and grass blades are tiny; still let them nudge grass.
            if o.surface == SurfaceKind::Leaf {
                continue;
            }
            if nd >= MAX_DISTURBERS {
                break;
            }
            let r = o.world_radius().clamp(0.05, 0.9) + 0.30;
            dist.items[nd] = [o.pos.x, o.pos.y, o.pos.z, r];
            nd += 1;
        }
        dist.count[0] = nd as u32;
        queue.write_buffer(&self.dist_buf, 0, bytemuck::bytes_of(&dist));

        // Upload the removed-blade bitset when a blade was yanked.
        let gptr = scene
            .grass
            .as_ref()
            .map(|g| std::sync::Arc::as_ptr(g) as usize)
            .unwrap_or(0);
        let rptr = std::sync::Arc::as_ptr(&scene.grass_removed) as usize;
        if !self.grass_built
            || self.grass_rev_seen != scene.grass_rev
            || self.grass_ptr_seen != gptr
            || self.grass_removed_ptr_seen != rptr
        {
            let words: &[u32] = &scene.grass_removed;
            let bytes: &[u8] = bytemuck::cast_slice(words);
            let n = bytes.len().min(REMOVED_BUF_SIZE as usize);
            if n > 0 {
                queue.write_buffer(&self.removed_buf, 0, &bytes[..n]);
            }
            self.grass_rev_seen = scene.grass_rev;
            self.grass_ptr_seen = gptr;
            self.grass_removed_ptr_seen = rptr;
            self.grass_built = true;
        }
        // Build the static per-blade buffer once per grass field (1.6M blades).
        if let Some(g) = &scene.grass {
            let count = g.blade_count();
            if count > 0
                && (self.grass_attr_ptr != gptr || self.grass_attr_count != count)
            {
                let data = build_grass_attrs(g);
                self.grass_attr_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("grass-attrs-data"),
                    contents: &data,
                    usage: wgpu::BufferUsages::VERTEX,
                });
                self.grass_attr_ptr = gptr;
                self.grass_attr_count = count;
            }
        }

        // Upload / update GPU objects. Solid objects are collected into
        // instanced batches keyed by their shared mesh pointer; jelly and
        // parallax objects keep one uniform buffer each.
        let mut alive: HashSet<u32> = HashSet::new();
        let mut draws: Vec<(PipeKind, u32)> = Vec::new();
        // (mesh ptr, world instances, shadow-caster instances)
        let mut batches: Vec<(usize, Vec<InstData>, Vec<InstData>)> = Vec::new();
        let mut batch_idx: HashMap<usize, usize> = HashMap::new();
        for obj in &scene.objects {
            if !obj.visible {
                continue;
            }
            let ptr = std::sync::Arc::as_ptr(&obj.mesh) as usize;
            let (kind, u) = self.make_uniform(obj, eye, opts);
            if kind == PipeKind::Solid {
                let bi = match batch_idx.get(&ptr) {
                    Some(&i) => i,
                    None => {
                        self.ensure_inst_mesh(device, ptr, &obj.mesh);
                        let i = batches.len();
                        batch_idx.insert(ptr, i);
                        batches.push((ptr, Vec::new(), Vec::new()));
                        i
                    }
                };
                let inst = InstData {
                    model: u.model,
                    color: u.color,
                    color2: u.color2,
                    p0: u.p0,
                    size: u.size,
                };
                batches[bi].1.push(inst);
                // Room shells, glowing/rug decor and grass blades do not cast sun shadows.
                // Endless meadow: only trees near the player cast sun shadows
                // (the shadow map covers 15 m around the player).
                let near_shadow = !infinite || {
                    let dx = obj.pos.x - sc.x;
                    let dz = obj.pos.z - sc.z;
                    dx * dx + dz * dz <= (se + 2.0) * (se + 2.0)
                };
                let casts = obj.kind != ObjKind::Room
                    && !obj.no_shadow
                    && near_shadow
                    && !matches!(
                        obj.surface,
                        SurfaceKind::Glow | SurfaceKind::Rug | SurfaceKind::GrassBlade
                    );
                if casts {
                    batches[bi].2.push(inst);
                }
            } else {
                if self.objects.get(&obj.id).map(|g| g.mesh_ptr) != Some(ptr) {
                    self.ensure_gpu_object(device, obj);
                }
                alive.insert(obj.id);
                if let Some(g) = self.objects.get(&obj.id) {
                    queue.write_buffer(&g.ubuf, 0, bytemuck::bytes_of(&u));
                }
                draws.push((kind, obj.id));
            }
        }
        self.objects.retain(|id, _| alive.contains(id));
        self.inst_meshes.retain(|ptr, _| batch_idx.contains_key(ptr));

        // Pack all instance data into one vertex buffer: world batches first,
        // then shadow-caster batches.
        let mut all_inst: Vec<InstData> = Vec::new();
        let mut inst_groups: Vec<(usize, u32, u32)> = Vec::new();
        let mut sh_groups: Vec<(usize, u32, u32)> = Vec::new();
        for (ptr, world, shadow) in &batches {
            if !world.is_empty() {
                let first = all_inst.len() as u32;
                all_inst.extend_from_slice(world);
                inst_groups.push((*ptr, first, world.len() as u32));
            }
            if !shadow.is_empty() {
                let first = all_inst.len() as u32;
                all_inst.extend_from_slice(shadow);
                sh_groups.push((*ptr, first, shadow.len() as u32));
            }
        }
        if !all_inst.is_empty() {
            let bytes = bytemuck::cast_slice(&all_inst);
            let needed = bytes.len() as u64;
            if needed > self.inst_cap_bytes {
                let cap = needed.next_power_of_two();
                self.inst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("instances"),
                    size: cap,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.inst_cap_bytes = cap;
            }
            queue.write_buffer(&self.inst_buf, 0, bytes);
        }

        // Dense foliage: upload all live canopy leaves when the canopy changed.
        let fptr = std::sync::Arc::as_ptr(&scene.foliage) as usize;
        let ftotal: usize = scene.foliage.iter().map(|t| t.leaves.len()).sum();
        if !self.foliage_built
            || self.foliage_rev_seen != scene.foliage_rev
            || self.foliage_ptr_seen != fptr
            || self.foliage_total_seen != ftotal
        {
            let mut insts: Vec<FoliageInst> = Vec::with_capacity(ftotal);
            for tree in scene.foliage.iter() {
                for l in &tree.leaves {
                    if !l.alive {
                        continue;
                    }
                    insts.push(FoliageInst {
                        anchor: [l.anchor.x, l.anchor.y, l.anchor.z, l.scale],
                        rot: [l.rot.x, l.rot.y, l.rot.z, l.rot.w],
                        color: l.color,
                        misc: [l.phase, 0.0, 0.0, 0.0],
                    });
                }
            }
            self.foliage_count = insts.len() as u32;
            if !insts.is_empty() {
                let bytes = bytemuck::cast_slice(&insts);
                let needed = bytes.len() as u64;
                if needed > self.foliage_cap {
                    let cap = needed.next_power_of_two();
                    self.foliage_buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("foliage-instances"),
                        size: cap,
                        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    self.foliage_cap = cap;
                }
                queue.write_buffer(&self.foliage_buf, 0, bytes);
            }
            self.foliage_rev_seen = scene.foliage_rev;
            self.foliage_ptr_seen = fptr;
            self.foliage_total_seen = ftotal;
            self.foliage_built = true;
        }

        // Lines.
        let lines = self.build_lines(scene, opts);
        self.line_count = lines.len() as u32;
        if !lines.is_empty() {
            let bytes = bytemuck::cast_slice(&lines);
            let needed = bytes.len() as u64;
            if needed > self.line_cap_bytes {
                let cap = needed.next_power_of_two();
                self.line_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("lines"),
                    size: cap,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.line_cap_bytes = cap;
            }
            queue.write_buffer(&self.line_buf, 0, bytes);
        }

        // ---- Sun shadow pass (depth only). Room walls and floor are skipped:
        // the sun sits outside the room, so they must not block it.
        {
            let mut spass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sun-shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            spass.set_pipeline(&self.shadow);
            spass.set_bind_group(0, &self.shadow_globals_bg, &[]);
            for (_kind, id) in &draws {
                let Some(g) = self.objects.get(id) else { continue };
                let Some(obj) = scene.find(*id) else { continue };
                // Room shells, glowing/rug decor and grass blades do not cast sun shadows.
                if obj.kind == ObjKind::Room
                    || matches!(
                        obj.surface,
                        SurfaceKind::Glow | SurfaceKind::Rug | SurfaceKind::GrassBlade
                    )
                {
                    continue;
                }
                spass.set_bind_group(1, &g.bg, &[]);
                spass.set_vertex_buffer(0, g.vb.slice(..));
                spass.set_index_buffer(g.ib.slice(..), wgpu::IndexFormat::Uint32);
                spass.draw_indexed(0..g.index_count, 0, 0..1);
            }
            if !sh_groups.is_empty() {
                spass.set_pipeline(&self.shadow_inst);
                spass.set_bind_group(0, &self.shadow_globals_bg, &[]);
                for (ptr, first, count) in &sh_groups {
                    let Some(m) = self.inst_meshes.get(ptr) else { continue };
                    let a = *first as u64 * INST_STRIDE;
                    let b = a + *count as u64 * INST_STRIDE;
                    spass.set_vertex_buffer(0, m.vb.slice(..));
                    spass.set_vertex_buffer(1, self.inst_buf.slice(a..b));
                    spass.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
                    spass.draw_indexed(0..m.index_count, 0, 0..*count);
                }
            }
            // Endless meadow: tree canopies skip the sun shadow pass (twigs
            // still cast trunk/limb shadows); this saves about 80k shadow
            // leaves per frame on phones.
            if self.foliage_count > 0 && !infinite {
                spass.set_pipeline(&self.foliage_shadow);
                spass.set_bind_group(0, &self.shadow_globals_bg, &[]);
                spass.set_vertex_buffer(0, self.foliage_shadow_mesh.vb.slice(..));
                spass.set_vertex_buffer(
                    1,
                    self.foliage_buf
                        .slice(..self.foliage_count as u64 * FOLIAGE_STRIDE),
                );
                spass.set_index_buffer(self.foliage_shadow_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                spass.draw_indexed(0..self.foliage_shadow_mesh.index_count, 0, 0..self.foliage_count);
            }
        }

        // Grass cell culling on the CPU: blades are stored cell by cell, so
        // whole cells outside the view are skipped with no vertex work. Runs
        // of visible cells in a row become one draw range over the same
        // blade buffer; every blade is still in the field and in picking.
        let mut grass_runs: Vec<(u32, u32)> = Vec::new();
        if let Some(g) = &scene.grass {
                let blades = g.blade_count();
                if blades > 0 {
                    let planes = frustum_planes(view_proj);
                    let per = g.per_cell.max(1);
                    let rad = 0.55f32;
                    for cz in 0..g.cells_z {
                        let mut cur: Option<(u32, u32)> = None;
                        for cx in 0..g.cells_x {
                            let bx = g.origin_x + (cx as f32 + 0.5) * g.cell;
                            let bz = g.origin_z + (cz as f32 + 0.5) * g.cell;
                            let mut vis = true;
                            for pl in &planes {
                                if pl.x * bx + pl.y * 0.15 + pl.z * bz + pl.w < -rad {
                                    vis = false;
                                    break;
                                }
                            }
                            if vis {
                                let a = (cz * g.cells_x + cx) * per;
                                let b = (a + per).min(blades);
                                if a < b {
                                    match &mut cur {
                                        Some((_, e)) => *e = b,
                                        None => cur = Some((a, b)),
                                    }
                                }
                            } else if let Some(r) = cur.take() {
                                grass_runs.push(r);
                            }
                        }
                        if let Some(r) = cur.take() {
                            grass_runs.push(r);
                        }
                    }
                    if grass_runs.len() > 4000 {
                        grass_runs.clear();
                        grass_runs.push((0, blades));
                    }
                }
        }

        if shape_active {
            // ---- Triangle-free shape path (tiled). Build sphere / box /
            // quad shapes, project each to a screen bound and bin it into
            // 24x24 pixel tiles on the CPU, then one compute shader rasterizes
            // the analytic shapes straight into the HDR target.
            let vr = [vx as f32, vy as f32, vw as f32, vh as f32];
            let proj_scale = view_proj.y_axis.y * 0.5 * vr[3];
            let tiles_x = ((vw + SHAPE_TILE - 1) / SHAPE_TILE).max(1) as usize;
            let tiles_y = ((vh + SHAPE_TILE - 1) / SHAPE_TILE).max(1) as usize;
            let ntiles = (tiles_x * tiles_y).min(TILE_OFF_MAX);
            let mut tile_lists: Vec<Vec<u32>> = vec![Vec::new(); ntiles];
            let mut shapes: Vec<ShapeInst> = Vec::with_capacity(512);
            let mut total_items: usize = 0;
            let max_shapes = (self.shape_cap_bytes as usize) / std::mem::size_of::<ShapeInst>();
            let lin = |c: [f32; 4]| -> [f32; 3] {
                [
                    c[0].max(0.0).powf(2.2),
                    c[1].max(0.0).powf(2.2),
                    c[2].max(0.0).powf(2.2),
                ]
            };
            let tile_f = SHAPE_TILE as f32;
            let mut add = |pos: Vec3, kind: f32, ext: Vec3, ax: [Vec3; 3], col: [f32; 3], emis: f32| {
                if shapes.len() >= max_shapes || ntiles == 0 {
                    return;
                }
                // Screen-space bound in pixels (conservative; full view if any
                // corner is behind the camera plane).
                let (mut x0, mut y0, mut x1, mut y1) =
                    (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
                let mut full = false;
                if kind < 0.5 {
                    let clip = view_proj * glam::Vec4::new(pos.x, pos.y, pos.z, 1.0);
                    let r = ext.x;
                    if clip.w - r <= 0.06 {
                        full = true;
                    } else {
                        let sx = vr[0] + (clip.x / clip.w * 0.5 + 0.5) * vr[2];
                        let sy = vr[1] + (0.5 - clip.y / clip.w * 0.5) * vr[3];
                        let rpx = r * proj_scale / (clip.w - r).max(0.05) + 2.0;
                        x0 = sx - rpx;
                        x1 = sx + rpx;
                        y0 = sy - rpx;
                        y1 = sy + rpx;
                    }
                } else {
                    let ncorner = if kind < 1.5 { 8 } else { 4 };
                    for ci in 0..ncorner {
                        let cc = if kind < 1.5 {
                            let sx = if ci & 1 == 0 { -1.0 } else { 1.0 };
                            let sy = if ci & 2 == 0 { -1.0 } else { 1.0 };
                            let sz = if ci & 4 == 0 { -1.0 } else { 1.0 };
                            pos + ax[0] * (sx * ext.x) + ax[1] * (sy * ext.y) + ax[2] * (sz * ext.z)
                        } else {
                            let su = if ci & 1 == 0 { -1.0 } else { 1.0 };
                            let sv = if ci & 2 == 0 { -1.0 } else { 1.0 };
                            pos + ax[0] * (su * ext.x) + ax[1] * (sv * ext.y)
                        };
                        let clip = view_proj * glam::Vec4::new(cc.x, cc.y, cc.z, 1.0);
                        if clip.w <= 0.06 {
                            // Quads (grass tufts, leaf clusters) near or across
                            // the camera plane are skipped: binning them into
                            // every tile would flood the tile lists.
                            if kind >= 1.5 {
                                return;
                            }
                            full = true;
                            break;
                        }
                        let sx = vr[0] + (clip.x / clip.w * 0.5 + 0.5) * vr[2];
                        let sy = vr[1] + (0.5 - clip.y / clip.w * 0.5) * vr[3];
                        x0 = x0.min(sx);
                        x1 = x1.max(sx);
                        y0 = y0.min(sy);
                        y1 = y1.max(sy);
                    }
                }
                if full {
                    x0 = vr[0];
                    y0 = vr[1];
                    x1 = vr[0] + vr[2];
                    y1 = vr[1] + vr[3];
                }
                // Clamp to the view rect and cull shapes that are off screen.
                x0 = x0.max(vr[0]);
                y0 = y0.max(vr[1]);
                x1 = x1.min(vr[0] + vr[2]);
                y1 = y1.min(vr[1] + vr[3]);
                if x1 <= x0 || y1 <= y0 {
                    return;
                }
                let idx = shapes.len() as u32;
                shapes.push(ShapeInst {
                    pos: [pos.x, pos.y, pos.z, kind],
                    ext: [ext.x, ext.y, ext.z, 0.0],
                    ax0: [ax[0].x, ax[0].y, ax[0].z, 0.0],
                    ax1: [ax[1].x, ax[1].y, ax[1].z, 0.0],
                    ax2: [ax[2].x, ax[2].y, ax[2].z, 0.0],
                    col: [col[0], col[1], col[2], emis],
                });
                let tx0 = (((x0 - vr[0]) / tile_f).floor() as i64).clamp(0, tiles_x as i64 - 1) as usize;
                let ty0 = (((y0 - vr[1]) / tile_f).floor() as i64).clamp(0, tiles_y as i64 - 1) as usize;
                let tx1 = (((x1 - vr[0]) / tile_f).floor() as i64).clamp(0, tiles_x as i64 - 1) as usize;
                let ty1 = (((y1 - vr[1]) / tile_f).floor() as i64).clamp(0, tiles_y as i64 - 1) as usize;
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let ti = ty * tiles_x + tx;
                        if ti < ntiles && total_items < TILE_ITEMS_MAX {
                            tile_lists[ti].push(idx);
                            total_items += 1;
                        }
                    }
                }
            };
            // Room shell: collect the six inner faces from the thin room slabs
            // into one box plus one colour per face (+X, -X, +Y, -Y, +Z, -Z).
            let rcenter = (rmin + rmax) * 0.5;
            let mut rbx = RoomBox {
                c: [0.0; 4],
                h: [0.0; 4],
                cols: [[0.05, 0.05, 0.05, 1.0]; 6],
            };
            if has_room {
            let (mut fx0, mut fx1) = (rmin.x, rmax.x);
            let (mut fy0, mut fy1) = (rmin.y, rmax.y);
            let (mut fz0, mut fz1) = (rmin.z, rmax.z);
            for o in &scene.objects {
                if !o.visible || o.kind != ObjKind::Room {
                    continue;
                }
                let (mn, mx) = o.world_aabb();
                let c = (mn + mx) * 0.5;
                let e = mx - mn;
                let col = lin(o.color);
                if e.y <= e.x && e.y <= e.z {
                    if c.y < rcenter.y {
                        fy0 = mx.y;
                        rbx.cols[2] = [col[0], col[1], col[2], 1.0];
                    } else {
                        fy1 = mn.y;
                        rbx.cols[3] = [col[0], col[1], col[2], 1.0];
                    }
                } else if e.x <= e.z {
                    if c.x < rcenter.x {
                        fx0 = mx.x;
                        rbx.cols[0] = [col[0], col[1], col[2], 1.0];
                    } else {
                        fx1 = mn.x;
                        rbx.cols[1] = [col[0], col[1], col[2], 1.0];
                    }
                } else {
                    if c.z < rcenter.z {
                        fz0 = mx.z;
                        rbx.cols[4] = [col[0], col[1], col[2], 1.0];
                    } else {
                        fz1 = mn.z;
                        rbx.cols[5] = [col[0], col[1], col[2], 1.0];
                    }
                }
            }
            rbx.c = [
                (fx0 + fx1) * 0.5,
                (fy0 + fy1) * 0.5,
                (fz0 + fz1) * 0.5,
                0.0,
            ];
            rbx.h = [
                ((fx1 - fx0) * 0.5).max(1e-3),
                ((fy1 - fy0) * 0.5).max(1e-3),
                ((fz1 - fz0) * 0.5).max(1e-3),
                0.0,
            ];
            } else {
                // No room (endless meadow): park a tiny box far below so the
                // room test never hits and the sky shows through.
                rbx.c = [0.0, -6000.0, 0.0, 0.0];
                rbx.h = [0.001, 0.001, 0.001, 0.0];
            }
            queue.write_buffer(&self.room_buf, 0, bytemuck::cast_slice(&[rbx]));
            // Objects: spheres (balls) use the local mesh radius and the
            // object position, so their shape does not change with rotation or
            // camera angle. Everything else is an oriented box from its local
            // mesh bounds and transform.
            for o in &scene.objects {
                if !o.visible || o.kind == ObjKind::Room || o.mesh.positions.is_empty() {
                    continue;
                }
                let col = lin(o.color);
                let lname = o.name.to_lowercase();
                let emis = if o.surface == crate::scene::SurfaceKind::Glow {
                    1.0
                } else if o.surface == crate::scene::SurfaceKind::Grass && lname.contains("meadow") {
                    // Shape-path flag: procedural grass shading on this ground.
                    2.0
                } else {
                    0.0
                };
                let mut lmn = Vec3::splat(f32::INFINITY);
                let mut lmx = Vec3::splat(f32::NEG_INFINITY);
                for p in &o.mesh.positions {
                    let v = Vec3::from(*p);
                    lmn = lmn.min(v);
                    lmx = lmx.max(v);
                }
                let lc = (lmn + lmx) * 0.5;
                let lh = (lmx - lmn) * 0.5;
                let sc = o.scale.abs();
                let is_tree = o.surface == crate::scene::SurfaceKind::Bark
                    && o.kind == ObjKind::Primitive
                    && lname.contains("tree");
                if is_tree {
                    // A tree is a trunk box plus three canopy spheres, so the
                    // shape path shows a real tree instead of one giant box.
                    let top = lmx.y.max(0.6) * sc.y;
                    let hr = lmn.x
                        .abs()
                        .max(lmx.x.abs())
                        .max(lmn.z.abs())
                        .max(lmx.z.abs())
                        * sc.x;
                    let tw = (hr * 0.11).clamp(0.10, 0.45);
                    let ax = [o.rot * Vec3::X, o.rot * Vec3::Y, o.rot * Vec3::Z];
                    let bark = lin([0.34, 0.24, 0.15, 1.0]);
                    let leaf = lin([0.19, 0.42, 0.12, 1.0]);
                    add(
                        o.pos + o.rot * Vec3::new(0.0, top * 0.32, 0.0),
                        1.0,
                        Vec3::new(tw, top * 0.32, tw),
                        ax,
                        bark,
                        0.0,
                    );
                    // Dark core sphere fills the canopy; leaf-cluster quads
                    // (procedural leaf cutouts in the compute shader) give the
                    // airy leafy outline.
                    add(
                        o.pos + o.rot * Vec3::new(0.0, top * 0.68, 0.0),
                        0.0,
                        Vec3::new(hr * 0.50, 0.0, 0.0),
                        [Vec3::X, Vec3::Y, Vec3::Z],
                        [leaf[0] * 0.6, leaf[1] * 0.6, leaf[2] * 0.6],
                        0.0,
                    );
                    let tseed = o.pos.x.to_bits().wrapping_mul(0x9E37_79B1)
                        ^ o.pos.z.to_bits().wrapping_mul(0x85EB_CA77)
                        ^ o.pos.y.to_bits().wrapping_mul(0xC2B2_AE3D)
                        | 1;
                    let tr = |i: u32, k: u32| -> f32 {
                        crate::grass::h01(
                            tseed.wrapping_add(i.wrapping_mul(0x9E37_79B1))
                                ^ k.wrapping_mul(0x85EB_CA77),
                        )
                    };
                    let ccen = o.pos + o.rot * Vec3::new(0.0, top * 0.68, 0.0);
                    for i in 0..80u32 {
                        let zz = 2.0 * tr(i, 1) - 1.0;
                        let phi = tr(i, 2) * std::f32::consts::TAU;
                        let rr = (1.0 - zz * zz).max(0.0).sqrt();
                        let dx = rr * phi.cos();
                        let dy = zz;
                        let dz = rr * phi.sin();
                        let reach = 0.30 + 0.70 * tr(i, 3).cbrt();
                        let local = Vec3::new(
                            dx * hr * 0.82 * reach,
                            top * 0.68 + dy * top * 0.25 * reach,
                            dz * hr * 0.82 * reach,
                        );
                        let center = o.pos + o.rot * local;
                        let outward = Vec3::new(dx, dy * 0.7, dz).normalize_or_zero();
                        let rv = Vec3::new(
                            2.0 * tr(i, 4) - 1.0,
                            2.0 * tr(i, 5) - 1.0,
                            2.0 * tr(i, 6) - 1.0,
                        );
                        let mut nv = outward * 0.55 + rv * 0.75 + Vec3::Y * 0.08;
                        if nv.length_squared() < 1e-4 {
                            nv = Vec3::Y;
                        }
                        let nv = nv.normalize();
                        let helper = if nv.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                        let a0 = nv.cross(helper).normalize_or_zero();
                        let a1 = nv.cross(a0);
                        let size = 0.62 + 0.46 * tr(i, 7);
                        let tone = tr(i, 8);
                        let lc = [
                            0.022 + 0.040 * tone,
                            0.090 + 0.085 * tone,
                            0.012 + 0.020 * tone,
                        ];
                        add(
                            center,
                            2.0,
                            Vec3::new(size * 0.5, size * 0.5, tr(i, 9)),
                            [o.rot * a0, o.rot * a1, o.rot * nv],
                            lc,
                            3.0,
                        );
                    }
                    continue;
                }
                let is_sphere = o.kind == ObjKind::Ball
                    || o.collider == crate::scene::ColliderKind::Sphere
                    || lname.contains("ball");
                if is_sphere {
                    let r = (lh.max_element() * sc.max_element()).max(0.01);
                    add(
                        o.pos + o.rot * (lc * sc),
                        0.0,
                        Vec3::new(r, 0.0, 0.0),
                        [Vec3::X, Vec3::Y, Vec3::Z],
                        col,
                        emis,
                    );
                } else {
                    let center = o.pos + o.rot * (lc * sc);
                    let half = lh * sc;
                    if half.min_element() > 0.0005 {
                        let ax = [o.rot * Vec3::X, o.rot * Vec3::Y, o.rot * Vec3::Z];
                        add(center, 1.0, half, ax, col, emis);
                    }
                }
            }
            // Grass tufts: camera-facing vertical quads on a 28 cm world
            // grid within 13 m of the camera, drawn with a procedural blade
            // cutout in the compute shader. Far grass is shaded procedurally
            // on the ground shape, so the field reads as grass everywhere.
            if let Some(g) = &scene.grass {
                let step = 0.52f32;
                let rad = 7.5f32;
                let gx0 = ((eye.x - rad) / step).floor() as i32;
                let gx1 = ((eye.x + rad) / step).ceil() as i32;
                let gz0 = ((eye.z - rad) / step).floor() as i32;
                let gz1 = ((eye.z + rad) / step).ceil() as i32;
                let ex = g.origin_x + g.cells_x as f32 * g.cell;
                let ez = g.origin_z + g.cells_z as f32 * g.cell;
                let gh = |a: i32, b: i32, k: u32| -> f32 {
                    crate::grass::h01(
                        (a as u32)
                            .wrapping_mul(0x9E37_79B1)
                            .wrapping_add((b as u32).wrapping_mul(0x85EB_CA77))
                            ^ k.wrapping_mul(0xC2B2_AE3D),
                    )
                };
                for gz in gz0..=gz1 {
                    for gx in gx0..=gx1 {
                        let jx = gh(gx, gz, 1) - 0.5;
                        let jz = gh(gx, gz, 2) - 0.5;
                        let wx = (gx as f32 + 0.5 + jx * 0.8) * step;
                        let wz = (gz as f32 + 0.5 + jz * 0.8) * step;
                        let ddx = wx - eye.x;
                        let ddz = wz - eye.z;
                        let d2 = ddx * ddx + ddz * ddz;
                        if d2 > rad * rad || d2 < 0.8 {
                            continue;
                        }
                        if wx < g.origin_x || wx > ex || wz < g.origin_z || wz > ez {
                            continue;
                        }
                        // Skip tufts behind or almost on the camera plane: a
                        // quad with a corner behind the camera would be binned
                        // into every tile of the screen.
                        let clip_c = view_proj * glam::Vec4::new(wx, 0.2, wz, 1.0);
                        if clip_c.w < 0.75 {
                            continue;
                        }
                        // Camera-facing billboard at the tuft position.
                        let dl = d2.sqrt().max(0.001);
                        let normal = Vec3::new(ddx / dl, 0.0, ddz / dl);
                        let side = Vec3::new(normal.z, 0.0, -normal.x);
                        let hgt = 0.30 + 0.18 * gh(gx, gz, 3);
                        let wid = 0.60 + 0.22 * gh(gx, gz, 4);
                        let tone = gh(gx, gz, 5);
                        let lc = [
                            0.018 + 0.040 * tone,
                            0.075 + 0.085 * tone,
                            0.008 + 0.022 * tone,
                        ];
                        add(
                            Vec3::new(wx, hgt * 0.5, wz),
                            2.0,
                            Vec3::new(wid * 0.5, hgt * 0.5, gh(gx, gz, 6)),
                            [side, Vec3::Y, normal],
                            lc,
                            4.0,
                        );
                    }
                }
            }
            queue.write_buffer(&self.shapes_buf, 0, bytemuck::cast_slice(&shapes));
            // Flatten the tile lists into offsets + item indices.
            let mut offs: Vec<u32> = Vec::with_capacity(ntiles + 1);
            let mut items: Vec<u32> = Vec::with_capacity(total_items);
            offs.push(0);
            for list in &tile_lists {
                items.extend_from_slice(list);
                offs.push(items.len() as u32);
            }
            queue.write_buffer(&self.tile_off_buf, 0, bytemuck::cast_slice(&offs));
            if !items.is_empty() {
                queue.write_buffer(&self.tile_items_buf, 0, bytemuck::cast_slice(&items));
            }
            let params: [f32; 4] = [tiles_x as f32, tiles_y as f32, width as f32, height as f32];
            queue.write_buffer(&self.shape_params_buf, 0, bytemuck::cast_slice(&params));
            let targets = self.targets.as_ref().expect("render targets were prepared");
            let mut cp = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("shapes"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.shape_pipe);
            cp.set_bind_group(0, &self.globals_bg, &[]);
            cp.set_bind_group(1, &targets.shape_bg, &[]);
            cp.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
        }

        if !shape_active {
        let targets = self.targets.as_ref().expect("render targets were prepared");
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("world"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.hdr_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(if infinite {
                        wgpu::Color {
                            r: 0.26,
                            g: 0.44,
                            b: 0.86,
                            a: 1.0,
                        }
                    } else {
                        wgpu::Color {
                            r: 0.010,
                            g: 0.013,
                            b: 0.024,
                            a: 1.0,
                        }
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &targets.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
        pass.set_scissor_rect(vx, vy, vw, vh);
        pass.set_bind_group(0, &self.globals_bg, &[]);
        let mut current: Option<PipeKind> = None;
        for (kind, id) in &draws {
            let Some(g) = self.objects.get(id) else { continue };
            if current != Some(*kind) {
                pass.set_pipeline(match kind {
                    PipeKind::Solid => &self.solid,
                    PipeKind::Jelly => &self.jelly,
                    PipeKind::Parallax => &self.parallax,
                });
                current = Some(*kind);
            }
            pass.set_bind_group(1, &g.bg, &[]);
            pass.set_vertex_buffer(0, g.vb.slice(..));
            pass.set_index_buffer(g.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..g.index_count, 0, 0..1);
        }
        if !inst_groups.is_empty() {
            pass.set_pipeline(&self.instanced);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            for (ptr, first, count) in &inst_groups {
                let Some(m) = self.inst_meshes.get(ptr) else { continue };
                let a = *first as u64 * INST_STRIDE;
                let b = a + *count as u64 * INST_STRIDE;
                pass.set_vertex_buffer(0, m.vb.slice(..));
                pass.set_vertex_buffer(1, self.inst_buf.slice(a..b));
                pass.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..m.index_count, 0, 0..*count);
            }
        }
        if self.foliage_count > 0 {
            pass.set_pipeline(&self.foliage);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_vertex_buffer(0, self.foliage_mesh.vb.slice(..));
            pass.set_vertex_buffer(
                1,
                self.foliage_buf
                    .slice(..self.foliage_count as u64 * FOLIAGE_STRIDE),
            );
            pass.set_index_buffer(self.foliage_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..self.foliage_mesh.index_count, 0, 0..self.foliage_count);
        }
        if let Some(g) = &scene.grass {
            let blades = g.blade_count();
            if blades > 0 && !grass_runs.is_empty() {
                if g.world_stable {
                    // Endless meadow: each blade is a thin tapered triangle
                    // (3 vertices) a few cm wide, so grass looks full close up
                    // and the same from far away.
                    pass.set_pipeline(&self.grass_quad);
                    pass.set_bind_group(0, &self.globals_bg, &[]);
                    pass.set_bind_group(1, &self.grass_bg, &[]);
                    pass.set_vertex_buffer(0, self.grass_attr_buf.slice(..));
                    for (first, end) in &grass_runs {
                        pass.draw(0..3, *first..*end);
                    }
                } else {
                    pass.set_pipeline(&self.grass);
                    pass.set_bind_group(0, &self.globals_bg, &[]);
                    pass.set_bind_group(1, &self.grass_bg, &[]);
                    pass.set_vertex_buffer(0, self.grass_attr_buf.slice(..));
                    // One line per blade (base vertex + tip vertex): same blade
                    // count, two vertices each instead of three triangle corners.
                    // Draw only the runs of cells that pass the CPU frustum cull.
                    for (first, end) in &grass_runs {
                        pass.draw(0..2, *first..*end);
                    }
                }
            }
        }
        if self.line_count > 0 {
            pass.set_pipeline(&self.line);
            pass.set_bind_group(0, &self.globals_bg, &[]);
            pass.set_vertex_buffer(0, self.line_buf.slice(..));
            pass.draw(0..self.line_count, 0..1);
        }

        }

        // ---- Rasterizer shadow-light pass (raster-only lighting): copy the
        // depth buffer, then draw one fullscreen triangle with multiply
        // blending that darkens every pixel the sun shadow map says is blocked.
        if !opts.old_lighting && !shape_active {
            let targets = self.targets.as_ref().expect("render targets were prepared");
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &targets.depth_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &targets.depth_copy_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::Extent3d {
                    width: targets.width,
                    height: targets.height,
                    depth_or_array_layers: 1,
                },
            );
            if lamp_room {
                // Lamp room: additive warm light from the visible lamp only.
                let mut lp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lamplight"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                lp.set_pipeline(&self.lamplight);
                lp.set_bind_group(0, &self.globals_bg, &[]);
                lp.set_bind_group(1, &targets.shadowlight_bg, &[]);
                lp.draw(0..3, 0..1);
            } else {
                // Big room: multiply darken where the sun shadow map is blocked.
                let mut slp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadowlight"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &targets.hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                slp.set_pipeline(&self.shadowlight);
                slp.set_bind_group(0, &self.globals_bg, &[]);
                slp.set_bind_group(1, &targets.shadowlight_bg, &[]);
                slp.draw(0..3, 0..1);
            }
        }

        // ---- Additive light volumes (beams, lamp halo, floor pools, sun card).
        // Drawn after the lamp/shadow lighting passes so their glow is added on
        // top, depth-tested against the stored scene depth.
        if !shape_active && self.lightvol_count > 0 {
            let targets = self.targets.as_ref().expect("render targets were prepared");
            let mut vp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("lightvol"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            vp.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
            vp.set_scissor_rect(vx, vy, vw, vh);
            vp.set_pipeline(&self.lightvol);
            vp.set_bind_group(0, &self.globals_bg, &[]);
            vp.set_vertex_buffer(
                0,
                self.lightvol_buf
                    .slice(..self.lightvol_count as u64 * std::mem::size_of::<LightVolVertex>() as u64),
            );
            vp.draw(0..self.lightvol_count, 0..1);
        }
    }

    /// Tone-map the HDR scene into `target` (the swapchain view or a capture
    /// texture). Runs the bloom bright/blur chain, then composite with ACES,
    /// bloom add, vignette and a spatial edge anti-alias filter. Every frame is
    /// independent: there is no TAA and no frame history.
    pub fn render_post(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
    ) {
        let Some(t) = self.targets.as_ref() else { return };
        let (bw, bh) = t.bloom_size;
        let params = PostParams {
            exposure: 0.95,
            bloom_strength: 0.28,
            threshold: 1.2,
            vignette: 0.36,
            bloom_texel: [1.0 / bw as f32, 1.0 / bh as f32],
            hdr_texel: [1.0 / t.width as f32, 1.0 / t.height as f32],
            pad: [0.0; 2],
            pad2: [0.0; 2],
        };
        queue.write_buffer(&self.post_params_buf, 0, bytemuck::bytes_of(&params));

        let bloom_a = &t.bloom_a;
        let bloom_b = &t.bloom_b;
        let bright = &self.bright;
        let blur_h = &self.blur_h;
        let blur_v = &self.blur_v;
        let composite = &self.composite;
        let bright_bg = &t.bright_bg;
        let blur_a_bg = &t.blur_a_bg;
        let blur_b_bg = &t.blur_b_bg;
        let composite_bg = &t.composite_bg;

        let mut bloom_pass = |label: &str,
                              dst: &wgpu::TextureView,
                              pipeline: &wgpu::RenderPipeline,
                              bg: &wgpu::BindGroup| {
            let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            p.set_pipeline(pipeline);
            p.set_bind_group(0, bg, &[]);
            p.draw(0..3, 0..1);
        };
        // hdr -> bloom_a (bright); then two Gaussian rounds on quarter-res targets.
        bloom_pass("post-bright", bloom_a, bright, bright_bg);
        bloom_pass("post-blur-h1", bloom_b, blur_h, blur_a_bg);
        bloom_pass("post-blur-v1", bloom_a, blur_v, blur_b_bg);
        bloom_pass("post-blur-h2", bloom_b, blur_h, blur_a_bg);
        bloom_pass("post-blur-v2", bloom_a, blur_v, blur_b_bg);
        drop(bloom_pass);

        let mut p = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("post-composite"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(composite);
        p.set_bind_group(0, composite_bg, &[]);
        p.draw(0..3, 0..1);
    }
}

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub fov: f32,
    /// When true the eye is kept inside the box room so walls never block the view.
    pub inside_room: bool,
    /// Half extents of the room floor (x, z) and the wall height.
    pub room_half: [f32; 2],
    pub room_h: f32,
}

impl Default for Camera {
    fn default() -> Self {
        // Framed for the forest room; `fit_room` adapts it to any other scene.
        Self {
            target: Vec3::new(0.0, 1.55, -0.35),
            yaw: 0.42,
            pitch: 0.15,
            dist: 8.2,
            fov: 58.0_f32.to_radians(),
            inside_room: true,
            room_half: [crate::scene::FOREST_HX, crate::scene::FOREST_HZ],
            room_h: crate::scene::FOREST_H,
        }
    }
}

impl Camera {
    /// First-person camera for the endless meadow: eye at 1.7 m, looking
    /// forward and slightly down, with no room clamp.
    pub fn meadow() -> Self {
        Self {
            target: Vec3::new(0.0, 1.55, 0.0),
            yaw: 0.35,
            pitch: 0.03,
            dist: 5.0,
            fov: 58.0_f32.to_radians(),
            inside_room: false,
            room_half: [1.0e6, 1.0e6],
            room_h: 1000.0,
        }
    }

    /// Take the room size from the scene so clamping and zoom fit it.
    pub fn fit_room(&mut self, scene: &Scene) {
        if let Some((_mn, mx)) = scene.room_bounds() {
            let t = crate::scene::WALL_T;
            self.inside_room = true;
            self.room_half = [(mx.x - t).max(0.5), (mx.z - t).max(0.5)];
            self.room_h = (mx.y - t).max(1.0);
        }
    }

    pub fn raw_eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        self.target
            + Vec3::new(cp * self.yaw.sin(), self.pitch.sin(), cp * self.yaw.cos()) * self.dist
    }

    pub fn eye(&self) -> Vec3 {
        let mut e = self.raw_eye();
        if self.inside_room {
            let m = 0.22;
            let hx = self.room_half[0];
            let hz = self.room_half[1];
            e.x = e.x.clamp(-hx + m, hx - m);
            e.y = e.y.clamp(m, (self.room_h - m).max(m + 0.1));
            e.z = e.z.clamp(-hz + m, hz - m);
        }
        e
    }

    pub fn forward(&self) -> Vec3 {
        let e = self.eye();
        (self.target - e).normalize_or_zero()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or_zero()
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize_or_zero()
    }

    pub fn view(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye(), self.target, Vec3::Y)
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov, aspect.max(0.05), 0.03, 120.0) * self.view()
    }

    /// First-person look: `dx`, `dy` are pointer / stick deltas in points.
    /// The eye stays still and the view turns: drag or push right to look
    /// right, drag or push down to look down. The look-at point is placed in
    /// front of the eye along the new heading at the current zoom distance, so
    /// pan, zoom and walking keep working the same way.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        let eye = self.eye();
        self.yaw -= dx * 0.0075;
        self.pitch = (self.pitch + dy * 0.0075).clamp(-1.35, 1.35);
        let cp = self.pitch.cos();
        let back = Vec3::new(cp * self.yaw.sin(), self.pitch.sin(), cp * self.yaw.cos());
        self.target = eye - back * self.dist;
    }

    pub fn zoom(&mut self, factor: f32) {
        self.dist = (self.dist * factor).clamp(0.85, 20.0);
    }

    /// Walk the camera on the floor from a joystick: `right` and `forward`
    /// are -1..1 stick amounts, `dt` is seconds. Keeps the orbit distance and
    /// the view direction, and stays inside the room.
    pub fn walk(&mut self, right: f32, forward: f32, dt: f32) {
        let speed = 2.4f32;
        let fh = Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos());
        let rh = fh.cross(Vec3::Y);
        self.target += (fh * forward + rh * right) * (speed * dt);
        if self.inside_room {
            let tx = (self.room_half[0] - 0.8).max(0.5);
            let tz = (self.room_half[1] - 0.8).max(0.5);
            self.target.x = self.target.x.clamp(-tx, tx);
            self.target.y = self.target.y.clamp(0.15, (self.room_h - 0.7).max(0.3));
            self.target.z = self.target.z.clamp(-tz, tz);
        }
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let s = self.dist * 0.0016;
        self.target += self.up() * (dy * s) - self.right() * (dx * s);
        if self.inside_room {
            let tx = (self.room_half[0] - 0.8).max(0.5);
            let tz = (self.room_half[1] - 0.8).max(0.5);
            self.target.x = self.target.x.clamp(-tx, tx);
            self.target.y = self.target.y.clamp(0.15, (self.room_h - 0.7).max(0.3));
            self.target.z = self.target.z.clamp(-tz, tz);
        }
    }

    /// World ray for a normalised device coordinate (x right, y up, -1..1).
    pub fn ray(&self, ndc: Vec2, aspect: f32) -> (Vec3, Vec3) {
        let inv = self.view_proj(aspect).inverse();
        let p = inv.project_point3(Vec3::new(ndc.x, ndc.y, 0.5));
        let e = self.eye();
        (e, (p - e).normalize_or_zero())
    }
}

// ---------------------------------------------------------------------------
// Offscreen rendering + PNG capture (used by `--capture` and tests)
// ---------------------------------------------------------------------------

/// Create a headless Vulkan device.
pub fn create_headless() -> Result<(wgpu::Device, wgpu::Queue, String), String> {
    let mut idesc = wgpu::InstanceDescriptor::new_without_display_handle();
    idesc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(idesc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .map_err(|e| format!("No Vulkan adapter found: {e:?}"))?;
    let info = adapter.get_info();
    let desc = adapter_info_string(&info);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("mirage-headless"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .map_err(|e| format!("Could not create Vulkan device: {e:?}"))?;
    Ok((device, queue, desc))
}

pub fn adapter_info_string(info: &wgpu::AdapterInfo) -> String {
    format!(
        "{} | {:?} | {}",
        info.name,
        info.backend,
        info.driver_info
    )
}

/// Render one frame offscreen and save it as a PNG.
#[allow(clippy::too_many_arguments)]
/// Six inward-pointing frustum planes (normalised) from a view-projection
/// matrix, for the CPU grass-cell cull.
fn frustum_planes(m: Mat4) -> [glam::Vec4; 6] {
    let r0 = glam::Vec4::new(m.x_axis.x, m.y_axis.x, m.z_axis.x, m.w_axis.x);
    let r1 = glam::Vec4::new(m.x_axis.y, m.y_axis.y, m.z_axis.y, m.w_axis.y);
    let r2 = glam::Vec4::new(m.x_axis.z, m.y_axis.z, m.z_axis.z, m.w_axis.z);
    let r3 = glam::Vec4::new(m.x_axis.w, m.y_axis.w, m.z_axis.w, m.w_axis.w);
    let n = |v: glam::Vec4| v / v.truncate().length().max(1e-6);
    [n(r3 + r0), n(r3 - r0), n(r3 + r1), n(r3 - r1), n(r2), n(r3 - r2)]
}

/// Static per-blade data for the grass shader: 16 bytes per blade.
/// [base_x f32, base_z f32, pack(height,width,yaw,lean) u32, tone u32].
/// Mirrors `GrassField::blade` and the old hashes in shaders/grass.wgsl.
fn build_grass_attrs(g: &crate::grass::GrassField) -> Vec<u8> {
    let count = g.blade_count();
    let mut out = Vec::with_capacity(count as usize * GRASS_ATTR_STRIDE as usize);
    let per = g.per_cell.max(1);
    for s in 0..count {
        let id = s / per;
        let cx = id % g.cells_x.max(1);
        let cz = id / g.cells_x.max(1);
        let jx = g.hf(s, 3, 1);
        let jz = g.hf(s, 5, 2);
        let bx = g.origin_x + (cx as f32 + jx) * g.cell;
        let bz = g.origin_z + (cz as f32 + jz) * g.cell;
        let q = |v: f32| -> u32 { ((v.clamp(0.0, 1.0) * 255.0).round() as u32) & 255 };
        let h = q(g.hf(s, 7, 3));
        let w = q(g.hf(s, 11, 4));
        let yaw = q(g.hf(s, 13, 5));
        let lean = q(g.hf(s, 17, 6));
        let tone = q(g.hf(s, 19, 7));
        let pack1 = h | (w << 8) | (yaw << 16) | (lean << 24);
        out.extend_from_slice(&bx.to_le_bytes());
        out.extend_from_slice(&bz.to_le_bytes());
        out.extend_from_slice(&pack1.to_le_bytes());
        out.extend_from_slice(&tone.to_le_bytes());
    }
    out
}

pub fn capture_png(
    path: &str,
    scene: &Scene,
    cam: &Camera,
    width: u32,
    height: u32,
    opts: &RenderOptions,
) -> Result<String, String> {
    let (device, queue, info) = create_headless()?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("capture-color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());

    let mut renderer = Renderer::new(&device, format);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("capture-encoder"),
    });
    renderer.render_scene(
        &device,
        &queue,
        &mut encoder,
        scene,
        cam,
        width,
        height,
        [0.0, 0.0, width as f32, height as f32],
        opts,
    );
    renderer.render_post(&queue, &mut encoder, &color_view);

    // Optional benchmark: MIRAGE_FRAMES=N times N full scene + post frames.
    let mut bench_note = String::new();
    let bench_n: u32 = std::env::var("MIRAGE_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if bench_n > 0 {
        let one_frame = |renderer: &mut Renderer, device: &wgpu::Device, queue: &wgpu::Queue| {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench") });
            renderer.render_scene(device, queue, &mut enc, scene, cam, width, height, [0.0, 0.0, width as f32, height as f32], opts);
            renderer.render_post(queue, &mut enc, &color_view);
            queue.submit(std::iter::once(enc.finish()));
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        };
        one_frame(&mut renderer, &device, &queue);
        let t0 = std::time::Instant::now();
        for _ in 0..bench_n {
            one_frame(&mut renderer, &device, &queue);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / bench_n as f64;
        bench_note = format!(" | bench {ms:.2} ms/frame over {bench_n} frames");
    }

    let bytes_per_pixel = 4u32;
    let unpadded = width * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded.div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture-readback"),
        size: (padded as u64) * (height as u64),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("GPU poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|_| "Map channel closed".to_string())?
        .map_err(|e| format!("Buffer map failed: {e:?}"))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("Map range failed: {e:?}"))?;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for row in 0..height as usize {
        let start = row * padded as usize;
        rgba.extend_from_slice(&data[start..start + unpadded as usize]);
    }
    drop(data);
    staging.unmap();
    let img = image::RgbaImage::from_raw(width, height, rgba)
        .ok_or_else(|| "Could not assemble the image".to_string())?;
    img.save(path).map_err(|e| format!("Save failed: {e}"))?;
    Ok(format!("{info}{bench_note}"))
}
