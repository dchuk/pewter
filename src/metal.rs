use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::Pod;
use objc2::rc::Retained;
use objc2::runtime::{ProtocolObject, ProtocolObject as Proto};
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBarrierScope, MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBuffer, MTLCommandBuffer,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineDescriptor, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLDispatchType, MTLFunction, MTLFunctionType, MTLLanguageVersion, MTLLibrary,
    MTLPipelineOption, MTLResource, MTLResourceOptions, MTLSize,
};

const PAGE_SIZE: usize = 4096;

/// Thin, safe wrapper around a Metal `MTLBuffer` (`StorageModeShared`).
#[derive(Clone)]
pub struct MtlBuffer {
    inner: Retained<ProtocolObject<dyn MTLBuffer>>,
    byte_len: usize,
}

// Metal buffers are safe to share across host threads when synchronized via
// command buffers / explicit host barriers.
unsafe impl Send for MtlBuffer {}
unsafe impl Sync for MtlBuffer {}

impl MtlBuffer {
    /// Allocate a zeroed shared-memory Metal buffer of `len_bytes` bytes.
    pub fn alloc(device: &ProtocolObject<dyn MTLDevice>, len_bytes: usize) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        let buf = device
            .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("Failed to allocate Metal buffer of {len_bytes} bytes"))?;
        Ok(Self {
            inner: buf,
            byte_len: len_bytes,
        })
    }

    /// Allocate a shared-memory Metal buffer initialized from a `Pod` slice.
    pub fn from_slice<T: Pod>(device: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Result<Self> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return Self::alloc(device, 0);
        }
        let ptr = NonNull::new(bytes.as_ptr() as *mut c_void)
            .ok_or_else(|| anyhow!("Null slice pointer"))?;
        let buf = unsafe {
            device.newBufferWithBytes_length_options(
                ptr,
                bytes.len(),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| {
            anyhow!(
                "Failed to allocate Metal buffer from slice ({} bytes)",
                bytes.len()
            )
        })?;
        Ok(Self {
            inner: buf,
            byte_len: bytes.len(),
        })
    }

    /// Wrap an existing 4096-byte page-aligned mmap region with zero copy.
    ///
    /// # Safety
    /// The caller MUST keep the backing `Mmap` alive for at least as long as
    /// this `MtlBuffer` (and any in-flight GPU work referencing it) exists.
    pub unsafe fn from_mmap_nocopy(
        device: &ProtocolObject<dyn MTLDevice>,
        ptr: *mut c_void,
        len_bytes: usize,
    ) -> Result<Self> {
        if ptr.is_null() {
            bail!("from_mmap_nocopy received null pointer");
        }
        if !(ptr as usize).is_multiple_of(PAGE_SIZE) {
            bail!(
                "from_mmap_nocopy pointer {:p} is not {}-byte page aligned",
                ptr,
                PAGE_SIZE
            );
        }
        if len_bytes == 0 {
            bail!("from_mmap_nocopy requires non-zero length");
        }
        // Round up to a multiple of PAGE_SIZE (valid for mmap regions, which are page-backed).
        let aligned_len = len_bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let nn = NonNull::new(ptr).ok_or_else(|| anyhow!("Null mmap pointer"))?;
        let buf = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                nn,
                aligned_len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or_else(|| {
            anyhow!(
                "newBufferWithBytesNoCopy failed for ptr={:p} len={} (aligned={})",
                ptr,
                len_bytes,
                aligned_len
            )
        })?;
        Ok(Self {
            inner: buf,
            byte_len: len_bytes,
        })
    }

    /// View the first `count` elements of type `T` in unified shared memory.
    pub fn as_slice<T: Pod>(&self, count: usize) -> &[T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("as_slice byte size overflow");
        assert!(
            needed <= self.inner.length(),
            "MtlBuffer::as_slice out of bounds: need {needed} bytes, buffer has {} bytes",
            self.inner.length()
        );
        if count == 0 {
            return &[];
        }
        let ptr = self.inner.contents().as_ptr() as *const T;
        assert!(
            (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
            "MtlBuffer pointer {:p} not aligned for {}",
            ptr,
            std::any::type_name::<T>()
        );
        unsafe { std::slice::from_raw_parts(ptr, count) }
    }

    /// Mutably view the first `count` elements of type `T` in unified shared memory.
    pub fn as_mut_slice<T: Pod>(&self, count: usize) -> &mut [T] {
        let needed = count
            .checked_mul(std::mem::size_of::<T>())
            .expect("as_mut_slice byte size overflow");
        assert!(
            needed <= self.inner.length(),
            "MtlBuffer::as_mut_slice out of bounds: need {needed} bytes, buffer has {} bytes",
            self.inner.length()
        );
        if count == 0 {
            return &mut [];
        }
        let ptr = self.inner.contents().as_ptr() as *mut T;
        assert!(
            (ptr as usize).is_multiple_of(std::mem::align_of::<T>()),
            "MtlBuffer pointer {:p} not aligned for {}",
            ptr,
            std::any::type_name::<T>()
        );
        unsafe { std::slice::from_raw_parts_mut(ptr, count) }
    }

    /// Underlying `MTLBuffer` protocol object reference.
    #[inline]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.inner
    }

    /// Raw shared-memory host pointer.
    #[inline]
    pub fn contents_ptr(&self) -> *mut c_void {
        self.inner.contents().as_ptr()
    }

    /// Logical byte length requested when constructing this buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }
}

/// Core Metal runtime context holding device, primary + auxiliary command queues, and compiled pipelines.
pub struct MetalContext {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub aux_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub pipelines: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
}

impl MetalContext {
    /// Initialize Metal on the default Apple Silicon GPU.
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("No Metal GPU device found")?;
        let queue = device
            .newCommandQueue()
            .context("Failed to create Metal command queue")?;
        let aux_queue = device
            .newCommandQueue()
            .context("Failed to create auxiliary Metal command queue")?;
        Ok(Self {
            device,
            queue,
            aux_queue,
            pipelines: HashMap::new(),
        })
    }

    /// Device display name (e.g., `Apple M1 Pro`).
    pub fn device_name(&self) -> String {
        self.device.name().to_string()
    }

    /// Recommended max GPU working set size in bytes.
    pub fn max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Compile all `(name, source)` Metal shader sources and register every kernel function.
    ///
    /// When `cache_dir` is provided, loads/updates `cache_dir/pipelines_v1.binarchive`
    /// via `MTLBinaryArchive` so subsequent launches skip shader JIT compilation.
    pub fn compile_library(
        &mut self,
        sources: &[(&str, &str)],
        cache_dir: Option<&Path>,
    ) -> Result<()> {
        let opts = MTLCompileOptions::new();
        #[allow(deprecated)]
        opts.setFastMathEnabled(true);
        opts.setLanguageVersion(MTLLanguageVersion::Version3_1);

        // Optionally open or create a binary archive for pipeline caching.
        let archive_path = cache_dir.map(|d| d.join("pipelines_v1.binarchive"));
        let mut archive: Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> = None;
        let mut archive_dirty = false;

        if let Some(ref path) = archive_path {
            let loaded = if path.is_file() {
                let desc = MTLBinaryArchiveDescriptor::new();
                let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
                desc.setUrl(Some(&url));
                self.device
                    .newBinaryArchiveWithDescriptor_error(&desc)
                    .ok()
            } else {
                None
            };

            if let Some(arch) = loaded {
                archive = Some(arch);
            } else {
                let desc = MTLBinaryArchiveDescriptor::new();
                if let Ok(arch) = self.device.newBinaryArchiveWithDescriptor_error(&desc) {
                    archive = Some(arch);
                    archive_dirty = true;
                }
            }
        }

        for &(label, src) in sources {
            let ns_src = NSString::from_str(src);
            let library = self
                .device
                .newLibraryWithSource_options_error(&ns_src, Some(&opts))
                .map_err(|err| {
                    anyhow!(
                        "Failed to compile Metal shader '{label}': {}",
                        err.localizedDescription()
                    )
                })?;

            let fn_names = library.functionNames();
            let count = fn_names.count();
            for i in 0..count {
                let fn_name = fn_names.objectAtIndex(i);
                let Some(func) = library.newFunctionWithName(&fn_name) else {
                    continue;
                };
                if func.functionType() != MTLFunctionType::Kernel {
                    continue;
                }
                let name_str = fn_name.to_string();

                let pso = if let Some(ref arch) = archive {
                    let desc = MTLComputePipelineDescriptor::new();
                    desc.setComputeFunction(Some(&func));
                    let arch_arr = NSArray::from_slice(&[arch.as_ref()]);
                    desc.setBinaryArchives(Some(&arch_arr));

                    let built = self.device
                        .newComputePipelineStateWithDescriptor_options_reflection_error(
                            &desc,
                            MTLPipelineOption::None,
                            None,
                        );
                    match built {
                        Ok(pso) => {
                            if arch
                                .addComputePipelineFunctionsWithDescriptor_error(&desc)
                                .is_ok()
                            {
                                archive_dirty = true;
                            }
                            pso
                        }
                        Err(_) => {
                            // Fall back to direct compilation without archive.
                            self.device
                                .newComputePipelineStateWithFunction_error(&func)
                                .map_err(|err| {
                                    anyhow!(
                                        "Failed to build pipeline '{name_str}' from '{label}': {}",
                                        err.localizedDescription()
                                    )
                                })?
                        }
                    }
                } else {
                    self.device
                        .newComputePipelineStateWithFunction_error(&func)
                        .map_err(|err| {
                            anyhow!(
                                "Failed to build pipeline '{name_str}' from '{label}': {}",
                                err.localizedDescription()
                            )
                        })?
                };

                self.pipelines.insert(name_str, pso);
            }
        }

        if archive_dirty
            && let (Some(arch), Some(path)) = (archive, archive_path)
            && let Some(parent) = path.parent()
        {
            let _ = std::fs::create_dir_all(parent);
            let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
            let _ = arch.serializeToURL_error(&url);
        }

        Ok(())
    }

    /// Look up a compiled compute pipeline state by kernel function name.
    pub fn pipeline(&self, name: &str) -> Result<&ProtocolObject<dyn MTLComputePipelineState>> {
        self.pipelines
            .get(name)
            .map(|p| p.as_ref())
            .ok_or_else(|| anyhow!("Metal compute pipeline '{name}' not found"))
    }

    /// Allocate a new command buffer on this context's primary command queue.
    pub fn new_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        self.queue
            .commandBuffer()
            .expect("Metal commandQueue.commandBuffer() returned nil")
    }

    /// Allocate a new command buffer on the auxiliary command queue (used to overlap
    /// DFlash2 `append_and_propose` concurrently with target `rollback_async` on idle GPU cores).
    pub fn new_aux_command_buffer(&self) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
        self.aux_queue
            .commandBuffer()
            .expect("Metal aux commandQueue.commandBuffer() returned nil")
    }

    /// Create a concurrent compute command encoder (`MTLDispatchType::Concurrent`).
    pub fn new_concurrent_encoder(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
        cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("computeCommandEncoderWithDispatchType(Concurrent) returned nil")
    }

    /// Create a serial compute command encoder (`MTLDispatchType::Serial`).
    pub fn new_serial_encoder(
        cb: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
        cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
            .expect("computeCommandEncoderWithDispatchType(Serial) returned nil")
    }

    /// Encode a 3D threadgroup dispatch with sequential `(buffer, byte_offset)` bindings
    /// at indices `0..buffers.len()` and inline `setBytes` bindings at `(index, data)`.
    pub fn dispatch_3d(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        encoder.setComputePipelineState(pso);
        for (idx, &(buf, offset)) in buffers.iter().enumerate() {
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(buf), offset, idx);
            }
        }
        for &(idx, slice) in bytes {
            if !slice.is_empty() {
                let ptr = NonNull::new(slice.as_ptr() as *mut c_void).expect("non-null byte slice");
                unsafe {
                    encoder.setBytes_length_atIndex(ptr, slice.len(), idx);
                }
            }
        }
        let grid = MTLSize {
            width: grid_tgs.0,
            height: grid_tgs.1,
            depth: grid_tgs.2,
        };
        let tg = MTLSize {
            width: tg_size.0,
            height: tg_size.1,
            depth: tg_size.2,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    /// Encode a 2D threadgroup dispatch (`depth = 1`).
    pub fn dispatch_2d(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        Self::dispatch_3d(encoder, pso, buffers, bytes, grid_tgs, tg_size);
    }

    /// Encode a 1D threadgroup dispatch.
    pub fn dispatch_1d(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        Self::dispatch_3d(encoder, pso, buffers, bytes, grid_tgs, tg_size);
    }

    /// Encode a 3D threadgroup dispatch with explicit `(slot_index, buffer, byte_offset)` bindings.
    pub fn dispatch_3d_indexed(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        pso: &ProtocolObject<dyn MTLComputePipelineState>,
        buffers: &[(usize, &ProtocolObject<dyn MTLBuffer>, usize)],
        bytes: &[(usize, &[u8])],
        grid_tgs: (usize, usize, usize),
        tg_size: (usize, usize, usize),
    ) {
        encoder.setComputePipelineState(pso);
        for &(idx, buf, offset) in buffers {
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(buf), offset, idx);
            }
        }
        for &(idx, slice) in bytes {
            if !slice.is_empty() {
                let ptr = NonNull::new(slice.as_ptr() as *mut c_void).expect("non-null byte slice");
                unsafe {
                    encoder.setBytes_length_atIndex(ptr, slice.len(), idx);
                }
            }
        }
        let grid = MTLSize {
            width: grid_tgs.0,
            height: grid_tgs.1,
            depth: grid_tgs.2,
        };
        let tg = MTLSize {
            width: tg_size.0,
            height: tg_size.1,
            depth: tg_size.2,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    /// Insert a full buffer-scope memory barrier on a compute encoder.
    #[inline]
    pub fn barrier_all(encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>) {
        encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
    }

    /// Insert a fine-grained resource memory barrier for a specific set of buffers.
    pub fn barrier_buffers(
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        bufs: &[&ProtocolObject<dyn MTLBuffer>],
    ) {
        if bufs.is_empty() {
            return;
        }
        let resources: Vec<NonNull<Proto<dyn MTLResource>>> = bufs
            .iter()
            .map(|b| {
                let res: &Proto<dyn MTLResource> = Proto::from_ref(*b);
                NonNull::from(res)
            })
            .collect();
        let ptr = NonNull::new(resources.as_ptr() as *mut NonNull<Proto<dyn MTLResource>>)
            .expect("non-empty resource list");
        unsafe {
            encoder.memoryBarrierWithResources_count(ptr, resources.len());
        }
    }
}
