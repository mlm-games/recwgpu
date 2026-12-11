#![allow(non_snake_case)]

mod backend;
mod blend;
mod encoder;
mod interp;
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
