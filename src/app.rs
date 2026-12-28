//! Winit application shell shared by Android and desktop.
//! Android uses NativeActivity (android_main); desktop uses winit's event loop.

use crate::render::Renderer;
use crate::ui::Editor;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::window::{Window, WindowId};

#[cfg(target_os = "android")]
pub type AndroidApp = winit::platform::android::activity::AndroidApp;
#[cfg(not(target_os = "android"))]
pub type AndroidApp = ();

struct GpuState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    last_frame: Instant,
}

impl GpuState {
    fn new(window: Arc<Window>, egui_ctx: egui::Context) -> Result<Self, String> {
        let size = window.inner_size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let mut idesc = wgpu::InstanceDescriptor::new_without_display_handle();
        idesc.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(idesc);
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("Vulkan surface: {e}"))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("No Vulkan graphics device: {e:?}"))?;
        log::info!("GPU: {}", crate::render::adapter_info_string(&adapter.get_info()));
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mirage"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| format!("Vulkan device: {e:?}"))?;
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or_else(|| caps.formats.first().copied().unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb));
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::Fifo
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: w,
            height: h,
            present_mode,
            color_space: wgpu::SurfaceColorSpace::Auto,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        let renderer = Renderer::new(&device, format);
        let mut egui_renderer = egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
        let _ = &mut egui_renderer;
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(4096),
        );
        Ok(Self {
            window,
            surface,
            config,
            device,
            queue,
            renderer,
            egui_ctx,
            egui_state,
            egui_renderer,
            last_frame: Instant::now(),
        })
    }

    fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.config.width = w;
        self.config.height = h;
        self.surface.configure(&self.device, &self.config);
        // The HDR target, depth buffer and bloom buffers are recreated lazily by
        // the renderer in render_scene when the size changes.
    }

    fn render(&mut self, editor: &mut Editor) {
        let dt = (Instant::now() - self.last_frame).as_secs_f32().clamp(0.0, 0.05);
        self.last_frame = Instant::now();
        editor.tick(dt);

        let raw_input = self.egui_state.take_egui_input(&self.window);
        let full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            editor.ui(ui);
        });
        self.egui_state
            .handle_platform_output(&self.window, full_output.platform_output);
        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                self.egui_renderer.update_texture(&self.device, &self.queue, *id, delta);
            }
        }

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            _ => return,
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });

        let opts = editor.render_options();
        // Draw the 3D view only in the free area between the egui panels, in
        // physical pixels. Picking uses the same rect, so taps line up.
        let ppp = full_output.pixels_per_point.max(0.01);
        let vr = editor.viewport_rect;
        let viewport_px = [
            vr.left() * ppp,
            vr.top() * ppp,
            (vr.width() * ppp).max(1.0),
            (vr.height() * ppp).max(1.0),
        ];
        self.renderer.render_scene(
            &self.device,
            &self.queue,
            &mut encoder,
            &editor.scene,
            &editor.camera,
            self.config.width,
            self.config.height,
            viewport_px,
            &opts,
        );
        // Bloom, ACES tone mapping and spatial anti-aliasing into the swapchain.
        self.renderer.render_post(&self.queue, &mut encoder, &view);

        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        let extra = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &paint_jobs,
            &screen,
        );
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            let mut pass = pass.forget_lifetime();
            self.egui_renderer.render(&mut pass, &paint_jobs, &screen);
        }
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        if !extra.is_empty() {
            self.queue.submit(extra);
        }
        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
    }
}

pub struct App {
    #[cfg(target_os = "android")]
    android_app: Option<winit::platform::android::activity::AndroidApp>,
    egui_ctx: egui::Context,
    editor: Editor,
    state: Option<GpuState>,
}

impl App {
    pub fn new(app: Option<AndroidApp>) -> Self {
        let egui_ctx = egui::Context::default();
        let editor = Editor::new(&egui_ctx);
        Self {
            #[cfg(target_os = "android")]
            android_app: app,
            egui_ctx,
            editor,
            state: None,
        }
    }

    fn create_state(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("Mirage Engine")
            .with_inner_size(LogicalSize::new(1280.0, 800.0));
        match event_loop.create_window(attrs) {
            Ok(window) => {
                let window = Arc::new(window);
                match GpuState::new(window, self.egui_ctx.clone()) {
                    Ok(state) => self.state = Some(state),
                    Err(e) => {
                        log::error!("GPU init failed: {e}");
                        eprintln!("GPU init failed: {e}");
                        event_loop.exit();
                    }
                }
            }
            Err(e) => {
                log::error!("window creation failed: {e}");
                event_loop.exit();
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            self.create_state(event_loop);
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Android: drop the surface and window before the OS destroys them.
        self.state = None;
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return };
        if state.window.id() != window_id {
            return;
        }
        let _ = state.egui_state.on_window_event(&state.window, &event);
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                let state = self.state.as_mut().unwrap();
                state.render(&mut self.editor);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state {
            state.window.request_redraw();
        }
    }
}

pub fn run_desktop() -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| format!("event loop: {e}"))?;
    let mut app = App::new(None);
    event_loop.run_app(&mut app).map_err(|e| format!("run: {e}"))
}

#[cfg(target_os = "android")]
#[no_mangle]
    pub extern "C" fn android_main(app: AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("Mirage"),
    );
    log::info!("Mirage android_main starting");
    let event_loop = {
        let mut builder = EventLoop::builder();
        winit::platform::android::EventLoopBuilderExtAndroid::with_android_app(&mut builder, app.clone());
        builder.build()
    };
    let Ok(event_loop) = event_loop else {
        log::error!("could not create the Android event loop");
        return;
    };
    let mut a = App::new(Some(app));
    if let Err(e) = event_loop.run_app(&mut a) {
        log::error!("event loop ended: {e:?}");
    }
}
