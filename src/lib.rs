#![allow(non_snake_case)]

mod bc6h;
mod bc7;
mod backend;
mod blend;
mod encoder;
mod interp;
pub(crate) mod interval;
pub(crate) mod jit;
mod objects;
mod raster;
mod shade;
mod texture;
mod types;

pub use types::Config;

pub fn new_instance(config: Config) -> wgpu::Instance {
    wgpu::Instance::from_custom(backend::InstanceBody { config })
}

pub fn new_instance_default() -> wgpu::Instance {
    new_instance(Config::default())
}
