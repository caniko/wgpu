//! Vulkan Surface and Swapchain implementation using native Vulkan surfaces.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use core::any::Any;

use ash::{ext, google, khr, vk};
use wgpu_sync::{Mutex, MutexGuard};

use crate::vulkan::{
    conv, map_host_device_oom_and_lost_err,
    semaphore_list::SemaphoreType,
    swapchain::{
        Surface, SurfaceTextureMetadata, Swapchain, SwapchainSubmissionSemaphoreGuard, WindowHandle,
    },
    DeviceShared, InstanceShared, PnextChain,
};

pub(crate) struct NativeSurface {
    raw: vk::SurfaceKHR,
    functor: khr::surface::Instance,
    instance: Arc<InstanceShared>,
    /// Built from the window's `HWND` (Windows only) to answer the display-HDR
    /// query; `None` for non-Win32 surfaces.
    #[cfg(windows)]
    hdr_source: Option<crate::auxil::dxgi::hdr::DxgiHdrSource>,
    /// A caller-provided `pNext` chain to attach to the [`vk::SwapchainCreateInfoKHR`]
    /// of the next swapchain created for this surface.
    ///
    /// Set only through
    /// [`Surface::set_next_swapchain_create_chain()`](crate::vulkan::Surface::set_next_swapchain_create_chain).
    next_swapchain_create_chain: Mutex<Option<PnextChain>>,
}

impl NativeSurface {
    pub fn from_vk_surface_khr(
        instance: &crate::vulkan::Instance,
        raw: vk::SurfaceKHR,
        hwnd: Option<WindowHandle>,
    ) -> Self {
        #[cfg(not(windows))]
        let _ = hwnd;
        let functor = khr::surface::Instance::new(&instance.shared.entry, &instance.shared.raw);
        Self {
            raw,
            functor,
            instance: Arc::clone(&instance.shared),
            #[cfg(windows)]
            hdr_source: hwnd.map(|wh| crate::auxil::dxgi::hdr::DxgiHdrSource::new(wh.0)),
            next_swapchain_create_chain: Mutex::new(None),
        }
    }

    pub fn as_raw(&self) -> vk::SurfaceKHR {
        self.raw
    }

    /// # Safety
    ///
    /// See [`Surface::set_next_swapchain_create_chain()`](crate::vulkan::Surface::set_next_swapchain_create_chain).
    pub unsafe fn set_next_swapchain_create_chain(&self, chain: *mut core::ffi::c_void) {
        *self.next_swapchain_create_chain.lock() = Some(PnextChain::new(chain));
    }
}

impl Drop for NativeSurface {
    fn drop(&mut self) {
        unsafe {
            self.functor.destroy_surface(self.raw, None);
        }
    }
}

impl Surface for NativeSurface {
    fn surface_capabilities(
        &self,
        adapter: &crate::vulkan::Adapter,
    ) -> Option<crate::SurfaceCapabilities> {
        if !adapter.private_caps.can_present {
            return None;
        }
        let queue_family_index = 0; //TODO
        {
            profiling::scope!("vkGetPhysicalDeviceSurfaceSupportKHR");
            match unsafe {
                self.functor.get_physical_device_surface_support(
                    adapter.raw,
                    queue_family_index,
                    self.raw,
                )
            } {
                Ok(true) => (),
                Ok(false) => return None,
                Err(e) => {
                    log::error!("get_physical_device_surface_support: {e}");
                    return None;
                }
            }
        }

        let caps = {
            profiling::scope!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
            match unsafe {
                self.functor
                    .get_physical_device_surface_capabilities(adapter.raw, self.raw)
            } {
                Ok(caps) => caps,
                Err(e) => {
                    log::error!("get_physical_device_surface_capabilities: {e}");
                    return None;
                }
            }
        };

        // If image count is 0, the support number of images is unlimited.
        let max_image_count = if caps.max_image_count == 0 {
            !0
        } else {
            caps.max_image_count
        };

        // `0xFFFFFFFF` indicates that the extent depends on the created swapchain.
        let current_extent = if caps.current_extent.width != !0 && caps.current_extent.height != !0
        {
            Some(wgt::Extent3d {
                width: caps.current_extent.width,
                height: caps.current_extent.height,
                depth_or_array_layers: 1,
            })
        } else {
            None
        };

        let raw_present_modes = {
            profiling::scope!("vkGetPhysicalDeviceSurfacePresentModesKHR");
            match unsafe {
                self.functor
                    .get_physical_device_surface_present_modes(adapter.raw, self.raw)
            } {
                Ok(present_modes) => present_modes,
                Err(e) => {
                    log::error!("get_physical_device_surface_present_modes: {e}");
                    // Per definition of `SurfaceCapabilities`, there must be at least one present mode.
                    return None;
                }
            }
        };

        let raw_surface_formats = {
            profiling::scope!("vkGetPhysicalDeviceSurfaceFormatsKHR");
            match unsafe {
                self.functor
                    .get_physical_device_surface_formats(adapter.raw, self.raw)
            } {
                Ok(formats) => formats,
                Err(e) => {
                    log::error!("get_physical_device_surface_formats: {e}");
                    // Per definition of `SurfaceCapabilities`, there must be at least one present format.
                    return None;
                }
            }
        };

        // Group the driver's (format, color space) pairs into one entry per
        // format, preserving the driver's format order.
        let mut formats: Vec<wgt::SurfaceFormatCapabilities> = Vec::new();
        for (format, color_space) in raw_surface_formats
            .into_iter()
            .filter_map(conv::map_vk_surface_formats)
        {
            let color_spaces = color_space.to_color_spaces().unwrap();
            match formats.iter_mut().find(|fc| fc.format == format) {
                Some(fc) => fc.color_spaces |= color_spaces,
                None => formats.push(wgt::SurfaceFormatCapabilities {
                    format,
                    color_spaces,
                }),
            }
        }
        Some(crate::SurfaceCapabilities {
            formats,
            // TODO: Right now we're always truncating the swap chain
            // (presumably - we're actually setting the min image count which isn't necessarily the swap chain size)
            // Instead, we should use extensions when available to wait in present.
            // See https://github.com/gfx-rs/wgpu/issues/2869
            maximum_frame_latency: (caps.min_image_count - 1)..=(max_image_count - 1), // Note this can't underflow since both `min_image_count` is at least one and we already patched `max_image_count`.
            current_extent,
            usage: conv::map_vk_image_usage(caps.supported_usage_flags),
            present_modes: raw_present_modes
                .into_iter()
                .flat_map(conv::map_vk_present_mode)
                .collect(),
            composite_alpha_modes: conv::map_vk_composite_alpha(caps.supported_composite_alpha),
        })
    }

    unsafe fn create_swapchain(
        &self,
        device: &crate::vulkan::Device,
        config: &crate::SurfaceConfiguration,
        provided_old_swapchain: Option<Box<dyn Swapchain>>,
    ) -> Result<Box<dyn Swapchain>, crate::SurfaceError> {
        profiling::scope!("Device::create_swapchain");
        let functor = khr::swapchain::Device::new(&self.instance.raw, &device.shared.raw);

        let old_swapchain = provided_old_swapchain
            .as_ref()
            .map(|osc| osc.as_any().downcast_ref::<NativeSwapchain>().unwrap().raw)
            .unwrap_or(vk::SwapchainKHR::null());

        let color_space = conv::map_surface_color_space(config.color_space);

        let original_format = device.shared.private_caps.map_texture_format(config.format);
        let mut raw_flags = vk::SwapchainCreateFlagsKHR::empty();
        let mut raw_view_formats: Vec<vk::Format> = vec![];
        if !config.view_formats.is_empty() {
            raw_flags |= vk::SwapchainCreateFlagsKHR::MUTABLE_FORMAT;
            raw_view_formats = config
                .view_formats
                .iter()
                .map(|f| device.shared.private_caps.map_texture_format(*f))
                .collect();
            raw_view_formats.push(original_format);
        }

        let mut info = vk::SwapchainCreateInfoKHR::default()
            .flags(raw_flags)
            .surface(self.raw)
            .min_image_count(config.maximum_frame_latency + 1) // TODO: https://github.com/gfx-rs/wgpu/issues/2869
            .image_format(original_format)
            .image_color_space(color_space)
            .image_extent(vk::Extent2D {
                width: config.extent.width,
                height: config.extent.height,
            })
            .image_array_layers(config.extent.depth_or_array_layers)
            .image_usage(conv::map_texture_usage(config.usage))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
            .composite_alpha(conv::map_composite_alpha_mode(config.composite_alpha_mode))
            .present_mode(conv::map_present_mode(config.present_mode))
            .clipped(true)
            .old_swapchain(old_swapchain);

        let mut format_list_info = vk::ImageFormatListCreateInfo::default();
        if !raw_view_formats.is_empty() {
            format_list_info = format_list_info.view_formats(&raw_view_formats);
            info = info.push_next(&mut format_list_info);
        }

        let create_chain = self.next_swapchain_create_chain.lock().take();
        if let Some(chain) = create_chain {
            // SAFETY: The contract on `Surface::set_next_swapchain_create_chain()` keeps
            // the chain valid and unaliased until this swapchain creation returns.
            info.p_next = unsafe { chain.splice_into(info.p_next) };
        }

        let result = {
            profiling::scope!("vkCreateSwapchainKHR");
            unsafe { functor.create_swapchain(&info, None) }
        };

        let raw = match result {
            Ok(swapchain) => swapchain,
            Err(error) => {
                return Err(match error {
                    vk::Result::ERROR_SURFACE_LOST_KHR
                    | vk::Result::ERROR_INITIALIZATION_FAILED => crate::SurfaceError::Lost,
                    vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR => {
                        crate::SurfaceError::Other("Native window is in use")
                    }
                    // We don't use VK_EXT_image_compression_control
                    // VK_ERROR_COMPRESSION_EXHAUSTED_EXT
                    other => map_host_device_oom_and_lost_err(other).into(),
                });
            }
        };

        let creation_error = |error| {
            unsafe { functor.destroy_swapchain(raw, None) };
            crate::vulkan::map_host_device_oom_err(error)
        };
        let images = unsafe { functor.get_swapchain_images(raw) }.map_err(creation_error)?;

        // The presentation engine may still be signalling the acquire semaphore
        // when a device is lost or an acquired image is discarded.
        let fence = unsafe {
            device
                .shared
                .raw
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(creation_error)?;

        // NOTE: It's important that we define the same number of acquire/present semaphores
        // as we will need to index into them with the image index.
        let mut acquire_semaphores = Vec::with_capacity(images.len());
        for i in 0..images.len() {
            let semaphore =
                SwapchainAcquireSemaphore::new(&device.shared, i).inspect_err(|_| unsafe {
                    device.shared.raw.destroy_fence(fence, None);
                    functor.destroy_swapchain(raw, None);
                })?;
            acquire_semaphores.push(Arc::new(Mutex::new(semaphore)));
        }

        let present_semaphores = (0..images.len())
            .map(|i| {
                Arc::new(Mutex::new(SwapchainPresentSemaphores::new(
                    &device.shared,
                    i,
                )))
            })
            .collect::<Vec<_>>();

        Ok(Box::new(NativeSwapchain {
            raw,
            functor,
            device: Arc::clone(&device.shared),
            presents: Vec::new(),
            next_present: 0,
            retirement: if device
                .shared
                .enabled_extensions
                .contains(&ext::swapchain_maintenance1::NAME)
            {
                Retirement::Ready
            } else {
                Retirement::Unverified
            },
            images,
            fence,
            acquire_pending: false,
            pending_acquire: None,
            config: config.clone(),
            acquire_semaphores,
            next_acquire_index: 0,
            present_semaphores,
            next_present_time: None,
            next_present_chain: None,
        }))
    }

    #[cfg(windows)]
    fn display_hdr_info(&self) -> Option<wgt::DisplayHdrInfo> {
        self.hdr_source.as_ref()?.display_hdr_info()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Retirement {
    Ready,
    Acquired,
    Drained,
    // Missing extension, discarded frame or failed present. Never treat a
    // later successful present as evidence for the missing frame.
    Unverified,
}

pub(crate) struct NativeSwapchain {
    raw: vk::SwapchainKHR,
    functor: khr::swapchain::Device,
    device: Arc<DeviceShared>,
    images: Vec<vk::Image>,
    /// Fence used to wait on the acquired image.
    fence: vk::Fence,
    acquire_pending: bool,
    retirement: Retirement,
    // Reuse fences in presentation order, not swapchain image order.
    presents: Vec<vk::Fence>,
    next_present: usize,
    /// The image index and suboptimal flag from a [`vkAcquireNextImageKHR`]
    /// call whose [`fence`] wait timed out.
    ///
    /// The image stays acquired, and its acquire semaphore and the fence stay
    /// pending, so the next acquire waits on the fence again for this image
    /// instead of acquiring another.
    ///
    /// [`vkAcquireNextImageKHR`]: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vkAcquireNextImageKHR
    /// [`fence`]: NativeSwapchain::fence
    pending_acquire: Option<(u32, bool)>,
    config: crate::SurfaceConfiguration,

    /// Semaphores used between image acquisition and the first submission
    /// that uses that image. This is indexed using [`next_acquire_index`].
    ///
    /// Because we need to provide this to [`vkAcquireNextImageKHR`], we haven't
    /// received the swapchain image index for the frame yet, so we cannot use
    /// that to index it.
    ///
    /// Before we pass this to [`vkAcquireNextImageKHR`], we ensure that we wait on
    /// the submission indicated by [`previously_used_submission_index`]. This ensures
    /// the semaphore is no longer in use before we use it.
    ///
    /// [`next_acquire_index`]: NativeSwapchain::next_acquire_index
    /// [`vkAcquireNextImageKHR`]: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vkAcquireNextImageKHR
    /// [`previously_used_submission_index`]: SwapchainAcquireSemaphore::previously_used_submission_index
    acquire_semaphores: Vec<Arc<Mutex<SwapchainAcquireSemaphore>>>,
    /// The index of the next acquire semaphore to use.
    ///
    /// This is incremented each time we acquire a new image, and wraps around
    /// to 0 when it reaches the end of [`acquire_semaphores`].
    ///
    /// [`acquire_semaphores`]: NativeSwapchain::acquire_semaphores
    next_acquire_index: usize,

    /// Semaphore sets used between all submissions that write to an image and
    /// the presentation of that image.
    ///
    /// This is indexed by the swapchain image index returned by
    /// [`vkAcquireNextImageKHR`].
    ///
    /// We know it is safe to use these semaphores because use them
    /// _after_ the acquire semaphore. Because the acquire semaphore
    /// has been signaled, the previous presentation using that image
    /// is known-finished, so this semaphore is no longer in use.
    ///
    /// [`vkAcquireNextImageKHR`]: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vkAcquireNextImageKHR
    present_semaphores: Vec<Arc<Mutex<SwapchainPresentSemaphores>>>,

    /// The present timing information which will be set in the next call to [`present()`](crate::Queue::present()).
    ///
    /// # Safety
    ///
    /// This must only be set if the VK_GOOGLE_display_timing extension is enabled.
    next_present_time: Option<vk::PresentTimeGOOGLE>,

    /// A caller-provided `pNext` chain to attach to the [`vk::PresentInfoKHR`] of the next
    /// call to [`present()`](crate::Queue::present()).
    ///
    /// Set only through
    /// [`Surface::set_next_present_chain()`](crate::vulkan::Surface::set_next_present_chain).
    next_present_chain: Option<PnextChain>,
}

impl Drop for NativeSwapchain {
    fn drop(&mut self) {
        unsafe {
            self.functor.destroy_swapchain(self.raw, None);
        }
    }
}

impl Swapchain for NativeSwapchain {
    unsafe fn release_resources(&mut self, device: &crate::vulkan::Device) {
        profiling::scope!("Swapchain::release_resources");
        if self.retirement != Retirement::Drained {
            // Rendering has finished (release_resources contract). Only legacy
            // swapchains without a complete present-fence history need idle.
            if self.retirement == Retirement::Unverified {
                profiling::scope!("vkDeviceWaitIdle");
                let _ = unsafe { device.shared.raw.device_wait_idle() };
            }
            // Even device idle cannot prove that the window system has signalled
            // an acquire semaphore that the application never submitted.
            let start = std::time::Instant::now();
            if self.acquire_pending {
                self.retire_fences(&[self.fence], start);
            }
            if !self.presents.is_empty() {
                self.retire_fences(&self.presents, start);
            }
        }
        unsafe { device.shared.raw.destroy_fence(self.fence, None) };
        for fence in self.presents.drain(..) {
            unsafe { device.shared.raw.destroy_fence(fence, None) };
        }

        // A live texture may still hold the final reference after device loss.
        self.acquire_semaphores.clear();
        self.present_semaphores.clear();
    }

    unsafe fn acquire(
        &mut self,
        timeout: Option<core::time::Duration>,
        fence: &crate::vulkan::Fence,
    ) -> Result<crate::AcquiredSurfaceTexture<crate::api::Vulkan>, crate::SurfaceError> {
        // Share one budget across the previous external signal, slot reuse,
        // acquisition and (on Windows) frame pacing.
        let start = std::time::Instant::now();
        let remaining_ns = || match timeout {
            Some(duration) => duration
                .saturating_sub(start.elapsed())
                .as_nanos()
                .min(u128::from(u64::MAX - 1)) as u64,
            None => u64::MAX,
        };

        if !self.wait_for_acquire(remaining_ns())? {
            return Err(crate::SurfaceError::Timeout);
        }
        if self.retirement != Retirement::Unverified {
            if let Some(&next) = self.presents.get(self.next_present) {
                // Wait before acquiring, but reset only when actually presenting:
                // acquisition itself can time out and be retried.
                if !self.wait_fences(&[next], remaining_ns())? {
                    return Err(crate::SurfaceError::Timeout);
                }
            }
        }

        // AcquireNextImageKHR on Android (prior to Android 11) doesn't support timeouts
        // and will also log verbose warnings if tying to use a timeout.
        //
        // Android 10 implementation for reference:
        // https://android.googlesource.com/platform/frameworks/native/+/refs/tags/android-mainline-10.0.0_r13/vulkan/libvulkan/swapchain.cpp#1426
        // Android 11 implementation for reference:
        // https://android.googlesource.com/platform/frameworks/native/+/refs/tags/android-mainline-11.0.0_r45/vulkan/libvulkan/swapchain.cpp#1438
        //
        // Android 11 corresponds to an SDK_INT/ro.build.version.sdk of 30
        let legacy_android =
            cfg!(target_os = "android") && self.device.instance.android_sdk_version < 30;

        let acquire_semaphore_arc = self.get_acquire_semaphore();
        // Nothing should be using this, so we don't block, but panic if we fail to lock.
        let acquire_semaphore_guard = acquire_semaphore_arc
            .try_lock()
            .expect("Failed to lock a SwapchainSemaphores.");

        // Wait for all commands writing to the previously acquired image to
        // complete.
        //
        // Almost all the steps in the usual acquire-draw-present flow are
        // asynchronous: they get something started on the presentation engine
        // or the GPU, but on the CPU, control returns immediately. Without some
        // sort of intervention, the CPU could crank out frames much faster than
        // the presentation engine can display them.
        //
        // This is the intervention: if any submissions drew on this image, and
        // thus waited for `locked_swapchain_semaphores.acquire`, wait for all
        // of them to finish, thus ensuring that it's okay to pass `acquire` to
        // `vkAcquireNextImageKHR` again.
        let completed = self.device.wait_for_fence(
            fence,
            acquire_semaphore_guard.previously_used_submission_index,
            remaining_ns(),
        )?;
        if !completed {
            return Err(crate::SurfaceError::Timeout);
        }

        // will block if no image is available
        let (index, suboptimal) = match self.pending_acquire.take() {
            // The last acquire timed out waiting on this image's fence.
            Some(acquired) => acquired,
            None => unsafe {
                profiling::scope!("vkAcquireNextImageKHR");
                let acquired = self.functor.acquire_next_image(
                    self.raw,
                    if legacy_android {
                        u64::MAX
                    } else {
                        remaining_ns()
                    },
                    acquire_semaphore_guard.acquire,
                    self.fence,
                );
                let image = match acquired {
                    // We treat `VK_SUBOPTIMAL_KHR` as `VK_SUCCESS` on Android.
                    // See the comment in `map_present_result`.
                    #[cfg(target_os = "android")]
                    Ok((index, _)) => (index, false),
                    #[cfg(not(target_os = "android"))]
                    Ok(pair) => pair,
                    Err(error) => {
                        return match error {
                            // An exhausted shared budget makes this a zero-timeout poll.
                            vk::Result::TIMEOUT | vk::Result::NOT_READY => {
                                Err(crate::SurfaceError::Timeout)
                            }
                            vk::Result::ERROR_OUT_OF_DATE_KHR => Err(crate::SurfaceError::Outdated),
                            vk::Result::ERROR_SURFACE_LOST_KHR => Err(crate::SurfaceError::Lost),
                            // We don't use VK_EXT_full_screen_exclusive
                            // VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT
                            other => Err(map_host_device_oom_and_lost_err(other).into()),
                        };
                    }
                };
                self.acquire_pending = true;
                self.retirement = match self.retirement {
                    Retirement::Ready | Retirement::Drained => Retirement::Acquired,
                    Retirement::Acquired | Retirement::Unverified => Retirement::Unverified,
                };
                image
            },
        };
        // Preserve the Windows FIFO pacing workaround (#8310, #8354) without
        // blocking on the new image in other present modes (#9559).
        if cfg!(target_os = "windows")
            && matches!(
                self.config.present_mode,
                wgt::PresentMode::Fifo | wgt::PresentMode::FifoRelaxed
            )
        {
            self.pending_acquire = Some((index, suboptimal));
            if !self.wait_for_acquire(remaining_ns())? {
                return Err(crate::SurfaceError::Timeout);
            }
            self.pending_acquire = None;
        }

        drop(acquire_semaphore_guard);
        // We only advance the surface semaphores if we successfully acquired an image, otherwise
        // we should try to re-acquire using the same semaphores.
        self.advance_acquire_semaphore();

        let present_semaphore_arc = self.get_present_semaphores(index);

        // special case for Intel Vulkan returning bizarre values (ugh)
        if self.device.vendor_id == crate::auxil::db::intel::VENDOR && index > 0x100 {
            return Err(crate::SurfaceError::Outdated);
        }

        let identity = self.device.texture_identity_factory.next();

        let texture = crate::vulkan::SurfaceTexture {
            index,
            texture: crate::vulkan::Texture {
                raw: self.images[index as usize],
                drop_guard: None,
                memory: crate::vulkan::TextureMemory::External,
                format: self.config.format,
                copy_size: crate::CopyExtent {
                    width: self.config.extent.width,
                    height: self.config.extent.height,
                    depth: 1,
                },
                identity,
                present_transition: crate::vulkan::PresentTransition::PresentSrc,
            },
            metadata: Box::new(NativeSurfaceTextureMetadata {
                acquire_semaphores: acquire_semaphore_arc,
                present_semaphores: present_semaphore_arc,
            }),
        };
        Ok(crate::AcquiredSurfaceTexture {
            texture,
            suboptimal,
        })
    }

    unsafe fn discard_texture(
        &mut self,
        _texture: crate::vulkan::SurfaceTexture,
    ) -> Result<(), crate::SurfaceError> {
        self.retirement = Retirement::Unverified;
        Ok(())
    }

    unsafe fn present(
        &mut self,
        queue: &crate::vulkan::Queue,
        texture: crate::vulkan::SurfaceTexture,
        damage_rects: &[wgt::Rect<u32>],
    ) -> Result<crate::PresentStatus, crate::SurfaceError> {
        let metadata = texture
            .metadata
            .as_any()
            .downcast_ref::<NativeSurfaceTextureMetadata>()
            .unwrap();
        let mut acquire_semaphore = metadata.acquire_semaphores.lock();
        let mut present_semaphores = metadata.present_semaphores.lock();

        let wait_semaphores = present_semaphores.get_present_wait_semaphores();

        // Reset the acquire and present semaphores internal state
        // to be ready for the next frame.
        //
        // We do this before the actual call to present to ensure that
        // even if this method errors and early outs, we have reset
        // the state for next frame.
        acquire_semaphore.end_semaphore_usage();
        present_semaphores.end_semaphore_usage();

        drop(acquire_semaphore);

        let swapchains = [self.raw];
        let image_indices = [texture.index];
        let vk_info = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&image_indices)
            .wait_semaphores(&wait_semaphores);

        let mut display_timing;
        let present_times;
        let vk_info = if let Some(present_time) = self.next_present_time.take() {
            debug_assert!(
                self.device
                    .enabled_extensions
                    .contains(&google::display_timing::NAME),
                "`next_present_time` should only be set if VK_GOOGLE_display_timing is enabled"
            );
            present_times = [present_time];
            display_timing = vk::PresentTimesInfoGOOGLE::default().times(&present_times);
            // SAFETY: We know that VK_GOOGLE_display_timing is present because of the safety contract on `next_present_time`.
            vk_info.push_next(&mut display_timing)
        } else {
            vk_info
        };

        let rects: Vec<vk::RectLayerKHR>;
        let present_region;
        let mut present_regions;
        let mut vk_info =
            if self.device.private_caps.incremental_present && !damage_rects.is_empty() {
                rects = conv::map_damage_rects(damage_rects);
                present_region = vk::PresentRegionKHR::default().rectangles(&rects);
                present_regions = vk::PresentRegionsKHR::default()
                    .regions(core::slice::from_ref(&present_region));
                vk_info.push_next(&mut present_regions)
            } else {
                vk_info
            };

        // A caller-supplied pNext chain may already carry its own present fence.
        let tracked = self.retirement == Retirement::Acquired && self.next_present_chain.is_none();
        self.retirement = Retirement::Unverified;
        let mut fence_info;
        let fences;
        if tracked {
            let fence = if let Some(&fence) = self.presents.get(self.next_present) {
                unsafe { self.device.raw.reset_fences(&[fence]) }
                    .map_err(map_host_device_oom_and_lost_err)?;
                fence
            } else {
                let fence = unsafe {
                    self.device
                        .raw
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                }
                .map_err(map_host_device_oom_and_lost_err)?;
                self.presents.push(fence);
                fence
            };
            fences = [fence];
            fence_info = vk::SwapchainPresentFenceInfoEXT::default().fences(&fences);
            vk_info = vk_info.push_next(&mut fence_info);
        }

        if let Some(chain) = self.next_present_chain.take() {
            // SAFETY: The contract on `Surface::set_next_present_chain()` keeps the chain
            // valid and unaliased until this present completes.
            vk_info.p_next = unsafe { chain.splice_into(vk_info.p_next) };
        }

        profiling::scope!("vkQueuePresentKHR");
        let result = unsafe { self.functor.queue_present(queue.raw, &vk_info) };
        // OOM does not enqueue the fence. Outdated/lost surfaces do enqueue it.
        if tracked
            && matches!(
                result,
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            )
        {
            let unused = self.presents.swap_remove(self.next_present);
            unsafe { self.device.raw.destroy_fence(unused, None) };
        }
        let status = map_present_result(result)?;
        if tracked {
            self.retirement = Retirement::Ready;
            self.next_present = (self.next_present + 1) % self.images.len();
        }
        Ok(status)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn map_present_result(
    result: Result<bool, vk::Result>,
) -> Result<crate::PresentStatus, crate::SurfaceError> {
    match result {
        // Android 10+ returns SUBOPTIMAL on every rotated frame if preTransform
        // is IDENTITY. Reconfiguring the same swapchain cannot fix that.
        Ok(true) if !cfg!(target_os = "android") => Ok(crate::PresentStatus::Suboptimal),
        Ok(_) => Ok(crate::PresentStatus::Good),
        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Err(crate::SurfaceError::Outdated),
        Err(vk::Result::ERROR_SURFACE_LOST_KHR) => Err(crate::SurfaceError::Lost),
        Err(error) => Err(map_host_device_oom_and_lost_err(error).into()),
    }
}

impl NativeSwapchain {
    fn retire_fences(&self, fences: &[vk::Fence], start: std::time::Instant) {
        let timeout = if cfg!(target_os = "android") {
            core::time::Duration::from_millis(500)
                .saturating_sub(start.elapsed())
                .as_nanos() as u64
        } else {
            u64::MAX
        };
        match unsafe { self.device.raw.wait_for_fences(fences, true, timeout) } {
            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {}
            Err(error) => {
                // No error channel remains at Drop. Destroying pending fences or
                // unwinding into native window teardown would be unsound.
                log::error!("Failed to retire swapchain fences: {error:?}");
                std::process::abort();
            }
        }
    }

    fn wait_fences(
        &self,
        fences: &[vk::Fence],
        timeout_ns: u64,
    ) -> Result<bool, crate::DeviceError> {
        match unsafe { self.device.raw.wait_for_fences(fences, true, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(error) => Err(map_host_device_oom_and_lost_err(error)),
        }
    }

    pub(in crate::vulkan) fn drain(
        &mut self,
        device: &Arc<DeviceShared>,
        timeout: core::time::Duration,
    ) -> Result<bool, crate::SurfaceError> {
        if !Arc::ptr_eq(&self.device, device)
            || matches!(
                self.retirement,
                Retirement::Acquired | Retirement::Unverified
            )
        {
            return Err(crate::SurfaceError::Other("Vulkan retirement unverified"));
        }
        let start = std::time::Instant::now();
        let remaining = || {
            timeout
                .saturating_sub(start.elapsed())
                .as_nanos()
                .min(u128::from(u64::MAX - 1)) as u64
        };
        if !self.wait_for_acquire(remaining())?
            || (!self.presents.is_empty() && !self.wait_fences(&self.presents, remaining())?)
        {
            return Ok(false);
        }
        self.retirement = Retirement::Drained;
        Ok(true)
    }

    pub(crate) fn wait_for_acquire(&mut self, timeout_ns: u64) -> Result<bool, crate::DeviceError> {
        if self.acquire_pending {
            // wait_all must be true on some Android devices (#8769).
            if !self.wait_fences(&[self.fence], timeout_ns)? {
                return Ok(false);
            }
            unsafe { self.device.raw.reset_fences(&[self.fence]) }
                .map_err(map_host_device_oom_and_lost_err)?;
            self.acquire_pending = false;
        }
        Ok(true)
    }

    pub(crate) fn as_raw(&self) -> vk::SwapchainKHR {
        self.raw
    }

    pub fn set_next_present_time(&mut self, present_timing: vk::PresentTimeGOOGLE) {
        if self
            .device
            .enabled_extensions
            .contains(&google::display_timing::NAME)
        {
            self.next_present_time = Some(present_timing);
        } else {
            panic!(
                "Tried to set display timing properties without the VK_GOOGLE_display_timing extension enabled."
            );
        }
    }

    /// # Safety
    ///
    /// See [`Surface::set_next_present_chain()`](crate::vulkan::Surface::set_next_present_chain).
    pub unsafe fn set_next_present_chain(&mut self, chain: *mut core::ffi::c_void) {
        self.next_present_chain = Some(PnextChain::new(chain));
    }

    /// Mark the current frame finished, advancing to the next acquire semaphore.
    fn advance_acquire_semaphore(&mut self) {
        let semaphore_count = self.acquire_semaphores.len();
        self.next_acquire_index = (self.next_acquire_index + 1) % semaphore_count;
    }

    /// Get the next acquire semaphore that should be used with this swapchain.
    fn get_acquire_semaphore(&self) -> Arc<Mutex<SwapchainAcquireSemaphore>> {
        self.acquire_semaphores[self.next_acquire_index].clone()
    }

    /// Get the set of present semaphores that should be used with the given image index.
    fn get_present_semaphores(&self, index: u32) -> Arc<Mutex<SwapchainPresentSemaphores>> {
        self.present_semaphores[index as usize].clone()
    }
}

/// Semaphore used to acquire a swapchain image.
struct SwapchainAcquireSemaphore {
    device: Arc<DeviceShared>,
    /// A semaphore that is signaled when this image is safe for us to modify.
    ///
    /// When [`vkAcquireNextImageKHR`] returns the index of the next swapchain
    /// image that we should use, that image may actually still be in use by the
    /// presentation engine, and is not yet safe to modify. However, that
    /// function does accept a semaphore that it will signal when the image is
    /// indeed safe to begin messing with.
    ///
    /// This semaphore is:
    ///
    /// - waited for by the first queue submission to operate on this image
    ///   since it was acquired, and
    ///
    /// - signaled by [`vkAcquireNextImageKHR`] when the acquired image is ready
    ///   for us to use.
    ///
    /// [`vkAcquireNextImageKHR`]: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vkAcquireNextImageKHR
    acquire: vk::Semaphore,

    /// True if the next command submission operating on this image should wait
    /// for [`acquire`].
    ///
    /// We must wait for `acquire` before drawing to this swapchain image, but
    /// because `wgpu-hal` queue submissions are always strongly ordered, only
    /// the first submission that works with a swapchain image actually needs to
    /// wait. We set this flag when this image is acquired, and clear it the
    /// first time it's passed to [`Queue::submit`] as a surface texture.
    ///
    /// Additionally, semaphores can only be waited on once, so we need to ensure
    /// that we only actually pass this semaphore to the first submission that
    /// uses that image.
    ///
    /// [`acquire`]: SwapchainAcquireSemaphore::acquire
    /// [`Queue::submit`]: crate::Queue::submit
    should_wait_for_acquire: bool,

    /// The fence value of the last command submission that wrote to this image.
    ///
    /// The next time we try to acquire this image, we'll block until
    /// this submission finishes, proving that [`acquire`] is ready to
    /// pass to `vkAcquireNextImageKHR` again.
    ///
    /// [`acquire`]: SwapchainAcquireSemaphore::acquire
    previously_used_submission_index: crate::FenceValue,
}

impl SwapchainAcquireSemaphore {
    fn new(device: &Arc<DeviceShared>, index: usize) -> Result<Self, crate::DeviceError> {
        Ok(Self {
            device: Arc::clone(device),
            acquire: device
                .new_binary_semaphore(&format!("SwapchainImageSemaphore: Index {index} acquire"))?,
            should_wait_for_acquire: true,
            previously_used_submission_index: 0,
        })
    }

    /// Sets the fence value which the next acquire will wait for. This prevents
    /// the semaphore from being used while the previous submission is still in flight.
    fn set_used_fence_value(&mut self, value: crate::FenceValue) {
        self.previously_used_submission_index = value;
    }

    /// Return the semaphore that commands drawing to this image should wait for, if any.
    ///
    /// This only returns `Some` once per acquisition; see
    /// [`SwapchainAcquireSemaphore::should_wait_for_acquire`] for details.
    fn get_acquire_wait_semaphore(&mut self) -> Option<vk::Semaphore> {
        if self.should_wait_for_acquire {
            self.should_wait_for_acquire = false;
            Some(self.acquire)
        } else {
            None
        }
    }

    /// Indicates the cpu-side usage of this semaphore has finished for the frame,
    /// so reset internal state to be ready for the next frame.
    fn end_semaphore_usage(&mut self) {
        // Reset the acquire semaphore, so that the next time we acquire this
        // image, we can wait for it again.
        self.should_wait_for_acquire = true;
    }
}

impl Drop for SwapchainAcquireSemaphore {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_semaphore(self.acquire, None);
        }
    }
}

struct SwapchainPresentSemaphores {
    device: Arc<DeviceShared>,
    /// A pool of semaphores for ordering presentation after drawing.
    ///
    /// The first [`present_index`] semaphores in this vector are:
    ///
    /// - all waited on by the call to [`vkQueuePresentKHR`] that presents this
    ///   image, and
    ///
    /// - each signaled by some [`vkQueueSubmit`] queue submission that draws to
    ///   this image, when the submission finishes execution.
    ///
    /// This vector accumulates one semaphore per submission that writes to this
    /// image. This is awkward, but hard to avoid: [`vkQueuePresentKHR`]
    /// requires a semaphore to order it with respect to drawing commands, and
    /// we can't attach new completion semaphores to a command submission after
    /// it's been submitted. This means that, at submission time, we must create
    /// the semaphore we might need if the caller's next action is to enqueue a
    /// presentation of this image.
    ///
    /// An alternative strategy would be for presentation to enqueue an empty
    /// submit, ordered relative to other submits in the usual way, and
    /// signaling a single presentation semaphore. But we suspect that submits
    /// are usually expensive enough, and semaphores usually cheap enough, that
    /// performance-sensitive users will avoid making many submits, so that the
    /// cost of accumulated semaphores will usually be less than the cost of an
    /// additional submit.
    ///
    /// Only the first [`present_index`] semaphores in the vector are actually
    /// going to be signalled by submitted commands, and need to be waited for
    /// by the next present call. Any semaphores beyond that index were created
    /// for prior presents and are simply being retained for recycling.
    ///
    /// [`present_index`]: SwapchainPresentSemaphores::present_index
    /// [`vkQueuePresentKHR`]: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vkQueuePresentKHR
    /// [`vkQueueSubmit`]: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vkQueueSubmit
    present: Vec<vk::Semaphore>,

    /// The number of semaphores in [`present`] to be signalled for this submission.
    ///
    /// [`present`]: SwapchainPresentSemaphores::present
    present_index: usize,

    /// Which image this semaphore set is used for.
    frame_index: usize,
}

impl SwapchainPresentSemaphores {
    fn new(device: &Arc<DeviceShared>, frame_index: usize) -> Self {
        Self {
            device: Arc::clone(device),
            present: Vec::new(),
            present_index: 0,
            frame_index,
        }
    }

    /// Return the semaphore that the next submission that writes to this image should
    /// signal when it's done.
    ///
    /// See [`SwapchainPresentSemaphores::present`] for details.
    fn get_submit_signal_semaphore(
        &mut self,
        device: &DeviceShared,
    ) -> Result<vk::Semaphore, crate::DeviceError> {
        // Try to recycle a semaphore we created for a previous presentation.
        let sem = match self.present.get(self.present_index) {
            Some(sem) => *sem,
            None => {
                let sem = device.new_binary_semaphore(&format!(
                    "SwapchainImageSemaphore: Image {} present semaphore {}",
                    self.frame_index, self.present_index
                ))?;
                self.present.push(sem);
                sem
            }
        };

        self.present_index += 1;

        Ok(sem)
    }

    /// Indicates the cpu-side usage of this semaphore has finished for the frame,
    /// so reset internal state to be ready for the next frame.
    fn end_semaphore_usage(&mut self) {
        // Reset the index to 0, so that the next time we get a semaphore, we
        // start from the beginning of the list.
        self.present_index = 0;
    }

    /// Return the semaphores that a presentation of this image should wait on.
    ///
    /// Return a slice of semaphores that the call to [`vkQueueSubmit`] that
    /// ends this image's acquisition should wait for. See
    /// [`SwapchainPresentSemaphores::present`] for details.
    ///
    /// Reset `self` to be ready for the next acquisition cycle.
    ///
    /// [`vkQueueSubmit`]: https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html#vkQueueSubmit
    fn get_present_wait_semaphores(&mut self) -> Vec<vk::Semaphore> {
        self.present[0..self.present_index].to_vec()
    }
}

impl Drop for SwapchainPresentSemaphores {
    fn drop(&mut self) {
        unsafe {
            for sem in &self.present {
                self.device.raw.destroy_semaphore(*sem, None);
            }
        }
    }
}

struct NativeSurfaceTextureMetadata {
    acquire_semaphores: Arc<Mutex<SwapchainAcquireSemaphore>>,
    present_semaphores: Arc<Mutex<SwapchainPresentSemaphores>>,
}

impl core::fmt::Debug for NativeSurfaceTextureMetadata {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NativeSurfaceTextureMetadata")
            .finish_non_exhaustive()
    }
}

impl SurfaceTextureMetadata for NativeSurfaceTextureMetadata {
    fn get_semaphore_guard(&self) -> Box<dyn SwapchainSubmissionSemaphoreGuard + '_> {
        Box::new(NativeSwapchainSubmissionSemaphoreGuard {
            acquire_semaphore_guard: self
                .acquire_semaphores
                .try_lock()
                .expect("Failed to lock surface acquire semaphore"),
            present_semaphores_guard: self
                .present_semaphores
                .try_lock()
                .expect("Failed to lock surface present semaphores"),
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct NativeSwapchainSubmissionSemaphoreGuard<'a> {
    acquire_semaphore_guard: MutexGuard<'a, SwapchainAcquireSemaphore>,
    present_semaphores_guard: MutexGuard<'a, SwapchainPresentSemaphores>,
}

impl<'a> SwapchainSubmissionSemaphoreGuard for NativeSwapchainSubmissionSemaphoreGuard<'a> {
    fn set_used_fence_value(&mut self, value: u64) {
        self.acquire_semaphore_guard.set_used_fence_value(value);
    }

    fn get_acquire_wait_semaphore(&mut self) -> Option<SemaphoreType> {
        self.acquire_semaphore_guard
            .get_acquire_wait_semaphore()
            .map(SemaphoreType::Binary)
    }

    fn get_submit_signal_semaphore(
        &mut self,
        device: &DeviceShared,
    ) -> Result<SemaphoreType, crate::DeviceError> {
        self.present_semaphores_guard
            .get_submit_signal_semaphore(device)
            .map(SemaphoreType::Binary)
    }
}

#[test]
fn present_distinguishes_reconfiguration_from_surface_loss() {
    use crate::{PresentStatus, SurfaceError};

    assert_eq!(map_present_result(Ok(false)), Ok(PresentStatus::Good));
    let suboptimal = map_present_result(Ok(true)).unwrap();
    if cfg!(target_os = "android") {
        assert_eq!(suboptimal, PresentStatus::Good);
    } else {
        assert_eq!(suboptimal, PresentStatus::Suboptimal);
    }
    assert_eq!(
        map_present_result(Err(vk::Result::ERROR_OUT_OF_DATE_KHR)),
        Err(SurfaceError::Outdated)
    );
    assert_eq!(
        map_present_result(Err(vk::Result::ERROR_SURFACE_LOST_KHR)),
        Err(SurfaceError::Lost)
    );
    #[cfg(not(feature = "device_lost_panic"))]
    assert_eq!(
        map_present_result(Err(vk::Result::ERROR_DEVICE_LOST)),
        Err(SurfaceError::Device(crate::DeviceError::Lost))
    );
}
