use bytemuck::Pod;
use gpu_verify::shaders::{PCLIP_DECODE_WGSL, PCLIP_FK_BFSL_WGSL};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline, util::DeviceExt};

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub decode: ComputePipeline,
    pub fk: ComputePipeline,
}

impl Gpu {
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = match pollster::block_on(instance.request_adapter(&Default::default())) {
            Ok(adapter) => adapter,
            Err(e) => {
                assert!(
                    std::env::var_os("PREPOSE_REQUIRE_GPU").is_none(),
                    "GPU required: {e}"
                );
                eprintln!("Skipping compute parity because no adapter is available: {e}");
                return None;
            }
        };
        let info = adapter.get_info();
        eprintln!(
            "Adapter: {} ({:?}, {:?})",
            info.name, info.backend, info.device_type
        );
        if std::env::var_os("PREPOSE_REQUIRE_GPU").is_some() {
            assert_ne!(
                info.device_type,
                wgpu::DeviceType::Cpu,
                "PREPOSE_REQUIRE_GPU rejected CPU software adapter: {}",
                info.name
            );
        }
        #[cfg(target_os = "macos")]
        assert_eq!(info.backend, wgpu::Backend::Metal);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let pipeline = |label, source: &'static str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Some(Self {
            decode: pipeline("decode", PCLIP_DECODE_WGSL),
            fk: pipeline("fk", PCLIP_FK_BFSL_WGSL),
            device,
            queue,
        })
    }

    pub fn upload<T: Pod>(&self, data: &[T], usage: Usage) -> Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage,
            })
    }

    pub fn output<T>(&self, count: usize) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (count * size_of::<T>()) as u64,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }

    pub fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &ComputePipeline,
        buffers: &[&Buffer],
        joints: u32,
        rows: u32,
    ) {
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(joints.div_ceil(64), rows, 1);
    }

    pub fn submit_and_wait(&self, encoder: wgpu::CommandEncoder) {
        self.submit_commands_and_wait(encoder.finish());
    }

    pub fn submit_commands_and_wait(&self, commands: wgpu::CommandBuffer) {
        self.queue.submit([commands]);
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
    }

    pub fn read<T: Pod>(&self, src: &Buffer) -> Vec<T> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: src.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.encoder();
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, src.size());
        self.queue.submit([encoder.finish()]);
        let (send, recv) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            send.send(result).unwrap()
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        recv.recv().unwrap().unwrap();
        staging
            .get_mapped_range(..)
            .unwrap()
            .chunks_exact(size_of::<T>())
            .map(bytemuck::pod_read_unaligned)
            .collect()
    }
}
