//! PC VR (OpenXR) support. Enabled with the `vr` Cargo feature.
//!
//! What works here: OpenXR runtime / headset probe (`mirage --vr`). It finds
//! the active OpenXR runtime (SteamVR, Pimax Play with PimaxXR, ...), reports
//! the headset and the per-eye view resolution, and checks the Vulkan binding
//! extension that the stereo renderer needs.
//!
//! Stereo rendering into the headset swapchain is the next step: wgpu 30 does
//! not let an app wrap an external VkImage (the OpenXR swapchain) as a wgpu
//! texture, so that path needs a small raw Vulkan copy layer. This module was
//! compiled but not run against a headset.

use openxr as xr;

pub fn probe() -> Result<(), String> {
    unsafe {
        let entry = xr::Entry::load(&()).map_err(|e| {
            format!(
                "OpenXR loader not found ({e}). Install SteamVR or Pimax Play with the PimaxXR \
                 OpenXR runtime, and make sure that runtime is the active OpenXR runtime."
            )
        })?;
        let available = entry
            .enumerate_extensions()
            .map_err(|e| format!("OpenXR extensions: {e}"))?;
        let mut enabled = xr::ExtensionSet::default();
        enabled.khr_vulkan_enable2 = available.khr_vulkan_enable2;
        enabled.khr_vulkan_enable = available.khr_vulkan_enable;
        let app_info = xr::ApplicationInfo {
            application_name: "Mirage Engine",
            application_version: 1,
            engine_name: "Mirage",
            engine_version: 1,
            api_version: xr::Version::new(1, 0, 0),
        };
        let instance = entry
            .create_instance(&app_info, &enabled, &[], &())
            .map_err(|e| format!("OpenXR create_instance: {e}"))?;
        let props = instance
            .properties()
            .map_err(|e| format!("OpenXR properties: {e}"))?;
        println!("OpenXR runtime: {}", props.runtime_name);
        let system = instance
            .system(xr::FormFactor::HEAD_MOUNTED_DISPLAY)
            .map_err(|e| format!("No VR headset found (is it switched on?): {e}"))?;
        let sys = instance
            .system_properties(system)
            .map_err(|e| format!("OpenXR system properties: {e}"))?;
        println!("Headset: {} (vendor 0x{:04x})", sys.system_name, sys.vendor_id);
        for cfg in [
            xr::ViewConfigurationType::PRIMARY_STEREO,
            xr::ViewConfigurationType::PRIMARY_MONO,
        ] {
            if let Ok(views) = instance.enumerate_view_configuration_views(system, cfg) {
                for (i, v) in views.iter().enumerate() {
                    println!(
                        "  {:?} view {}: recommended {}x{}, max {}x{}",
                        cfg,
                        i,
                        v.recommended_image_rect_width,
                        v.recommended_image_rect_height,
                        v.max_image_rect_width,
                        v.max_image_rect_height
                    );
                }
            }
        }
        println!(
            "Vulkan binding extensions: enable2={} enable={}",
            available.khr_vulkan_enable2, available.khr_vulkan_enable
        );
        println!(
            "OpenXR probe OK. The stereo HMD renderer is not wired up in this build yet \
             (see README section PC VR)."
        );
        Ok(())
    }
}
