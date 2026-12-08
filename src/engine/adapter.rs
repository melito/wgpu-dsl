use serde::{Deserialize, Serialize};

/// Information describing an available physical GPU adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_info: String,
}

impl AdapterInfo {
    /// Discovers and lists all physical GPUs / graphics adapters detected on the system.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn list_adapters() -> Vec<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });

        instance
            .enumerate_adapters(wgpu::Backends::all())
            .into_iter()
            .map(|a| {
                let info = a.get_info();
                Self {
                    name: info.name,
                    backend: format!("{:?}", info.backend),
                    device_type: format!("{:?}", info.device_type),
                    vendor_id: info.vendor,
                    device_id: info.device,
                    driver_info: info.driver_info,
                }
            })
            .collect()
    }
}
