/* SPDX-License-Identifier: MIT */
/* gex_wgpu on a desktop, against native Dawn.
 *
 * The driver itself never depended on a browser: it takes a WGPUDevice and
 * speaks webgpu.h, and everything emscripten-shaped lives in the page glue.
 * So the only things missing to run an ordinary Linux GL application through
 * it are a device and a way to put a finished frame on the screen, which is
 * what this file is.
 *
 * The device comes from Dawn's native implementation of the same C API the
 * browser provides. Presentation goes through Mesa's software winsys -- the
 * one softpipe and llvmpipe use -- because that is what every frontend
 * already knows how to drive, from GLX to EGL to Wayland. Softpipe can hand
 * the winsys its own resource directly, since it rendered into CPU memory;
 * this driver's pixels are on the GPU, so a frame is read back and copied.
 * That readback is the cost of the arrangement and it is per frame, not per
 * draw.
 */
#include <stdbool.h>
#include <stdint.h>

#include "gex_wgpu_public.h"

/* sw_winsys.h uses bool and pipe types without including anything. */
#include "pipe/p_state.h"
#include "frontend/sw_winsys.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "util/u_inlines.h"
#include "util/os_time.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/format/u_format.h"
#include "util/box.h"

#include <stdio.h>
#include <string.h>
#include <sched.h>
#include <time.h>

struct gex_wgpu_sw_screen {
   struct sw_winsys *winsys;
   /* The scanout resource and the displaytarget it is copied into. One is
    * enough: a frontend presents one drawable at a time and reuses its back
    * buffer, so this is a cache with the only entry that is ever hot. */
   struct pipe_resource *presented;
   struct sw_displaytarget *target;
   unsigned target_width;
   unsigned target_height;
   unsigned target_stride;
   enum pipe_format target_format;
   void (*wrapped_destroy)(struct pipe_screen *);
};

/* Per screen, not one global.
 *
 * Mesa builds a screen per X display connection and a toolkit on more than
 * one thread opens several, so this used to be whichever screen was created
 * last -- every other screen then presented through that one's winsys and
 * displaytarget, at that one's size. The device is shared (see create_device)
 * but the drawable is not. */
#define GEX_WGPU_SW_SCREENS 8
static struct {
   struct pipe_screen *screen;
   struct gex_wgpu_sw_screen *state;
} sw_screens[GEX_WGPU_SW_SCREENS];

static struct gex_wgpu_sw_screen *
sw_state_for(struct pipe_screen *screen)
{
   for (unsigned i = 0; i < GEX_WGPU_SW_SCREENS; ++i)
      if (sw_screens[i].screen == screen)
         return sw_screens[i].state;
   return NULL;
}

/* The instance the device came from. Kept because the driver's blocking
 * readbacks need something to pump; see gex_wgpu_jspi_wait below. */
static WGPUInstance native_instance;

/* --- device ------------------------------------------------------------- */

struct request_result {
   WGPUAdapter adapter;
   WGPUDevice device;
   bool done;
};

static void
on_adapter(WGPURequestAdapterStatus status, WGPUAdapter adapter,
           WGPUStringView message, void *userdata1, void *userdata2)
{
   (void)userdata2;
   struct request_result *out = userdata1;
   out->adapter = status == WGPURequestAdapterStatus_Success ? adapter : NULL;
   out->done = true;
   if (!out->adapter)
      fprintf(stderr, "gex-wgpu: no adapter: %.*s\n",
              (int)(message.length == WGPU_STRLEN ? 0 : message.length),
              message.data ? message.data : "");
}

static void
on_device(WGPURequestDeviceStatus status, WGPUDevice device,
          WGPUStringView message, void *userdata1, void *userdata2)
{
   (void)userdata2;
   struct request_result *out = userdata1;
   out->device = status == WGPURequestDeviceStatus_Success ? device : NULL;
   out->done = true;
   if (!out->device)
      fprintf(stderr, "gex-wgpu: no device: %.*s\n",
              (int)(message.length == WGPU_STRLEN ? 0 : message.length),
              message.data ? message.data : "");
}

static void
on_uncaptured_error(WGPUDevice const *device, WGPUErrorType type,
                    WGPUStringView message, void *userdata1, void *userdata2)
{
   (void)device; (void)userdata1; (void)userdata2;
   /* The browser prints these to the console and the page's error capture
    * turns them into a failed run. On a desktop nothing else is listening, so
    * this is the only place a validation error is ever seen. */
   fprintf(stderr, "gex-wgpu: WebGPU error (type %u): %.*s\n", (unsigned)type,
           (int)(message.length == WGPU_STRLEN ? 0 : message.length),
           message.data ? message.data : "");
}

/* Block until a future completes. Native Dawn has a real event loop, so this
 * is the supported way to make an asynchronous API synchronous during
 * start-up; nothing else is running yet. */
static bool
wait_for(WGPUInstance instance, WGPUFuture future)
{
   WGPUFutureWaitInfo wait = { .future = future, .completed = false };
   const WGPUWaitStatus status =
      wgpuInstanceWaitAny(instance, 1, &wait, UINT64_MAX);
   return status == WGPUWaitStatus_Success && wait.completed;
}

static WGPUDevice
create_device(void)
{
   /* One device for the whole process, however many screens ask.
    *
    * Mesa builds a screen per X display connection, and a toolkit that
    * renders on more than one thread opens more than one: Krita reaches five.
    * Each was given a WebGPU device of its own, which costs seconds of
    * adapter and device creation each -- and, worse, made resource sharing
    * across them impossible. Qt shares GL contexts (QOpenGLWidget requires
    * it, and composites the whole window through the shared one), and a
    * texture created on one WebGPU device does not exist on another. Nothing
    * reports that: the sharing simply yields nothing, and Krita's window was
    * black while every draw it did issue succeeded.
    *
    * Nothing releases the device, so there is no reference counting to do
    * here; the process keeps it until it exits. */
   static WGPUDevice cached;
   if (cached)
      return cached;
   WGPUInstanceDescriptor instance_desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
   /* WaitAny is what the two requests below are answered through, and it is
    * off unless asked for. */
#ifdef WGPU_INSTANCE_LIMITS_INIT
   /* An instance feature and limit since mid-2025's webgpu.h, which had them
    * as instance "capabilities". */
   static const WGPUInstanceFeatureName instance_features[] = {
      WGPUInstanceFeatureName_TimedWaitAny,
   };
   WGPUInstanceLimits instance_limits = WGPU_INSTANCE_LIMITS_INIT;
   instance_limits.timedWaitAnyMaxCount = 4;
   instance_desc.requiredFeatureCount = ARRAY_SIZE(instance_features);
   instance_desc.requiredFeatures = instance_features;
   instance_desc.requiredLimits = &instance_limits;
#else
   instance_desc.capabilities.timedWaitAnyEnable = 1;
   instance_desc.capabilities.timedWaitAnyMaxCount = 4;
#endif
   /* Dawn's Metal backend has texture-formats-tier1 and -tier2 as
    * experimental, which an adapter only offers with this; it enables nothing
    * the driver does not ask for. */
   static const char *const toggles[] = { "allow_unsafe_apis" };
   WGPUDawnTogglesDescriptor toggles_desc = WGPU_DAWN_TOGGLES_DESCRIPTOR_INIT;
   toggles_desc.enabledToggleCount = ARRAY_SIZE(toggles);
   toggles_desc.enabledToggles = toggles;
   instance_desc.nextInChain = &toggles_desc.chain;
   WGPUInstance instance = wgpuCreateInstance(&instance_desc);
   native_instance = instance;
   if (!instance) {
      fprintf(stderr, "gex-wgpu: wgpuCreateInstance failed\n");
      return NULL;
   }

   struct request_result adapter_result = { 0 };
   WGPURequestAdapterOptions adapter_options =
      WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
   adapter_options.powerPreference = WGPUPowerPreference_HighPerformance;
   /* GEX_WGPU_FALLBACK_ADAPTER asks for Dawn's software adapter instead of the
    * GPU. Not a way to run anything -- it is far too slow for that, and the
    * hardware path is the target -- but for telling a bad command stream apart
    * from a driver or hardware problem when something hangs: a stream a CPU
    * implementation executes happily is at least well-formed.
    *
    * The Dawn built in this tree has no fallback adapter -- it answers "No
    * supported adapters" -- so this needs one built with SwiftShader before
    * it is of any use. Left in because the question it answers is the first
    * one worth asking about a hang. */
   if (getenv("GEX_WGPU_FALLBACK_ADAPTER"))
      adapter_options.forceFallbackAdapter = true;
   WGPURequestAdapterCallbackInfo adapter_cb =
      WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
   adapter_cb.mode = WGPUCallbackMode_WaitAnyOnly;
   adapter_cb.callback = on_adapter;
   adapter_cb.userdata1 = &adapter_result;
   if (!wait_for(instance, wgpuInstanceRequestAdapter(instance,
                                                      &adapter_options,
                                                      adapter_cb)) ||
       !adapter_result.adapter)
      return NULL;

   /* A device gets none of the optional features and WebGPU's *default*
    * limits unless it asks, and the driver derives GL capability from what
    * the device actually has -- so a bare request is not a conservative
    * choice, it is a smaller GL. Left unasked, this reported GL 2.1 rather
    * than 3.3: ARB_depth_buffer_float and EXT_packed_float are GL 3.0
    * requirements and each is one optional WebGPU feature.
    *
    * The same list the browser side asks for, for the same reasons, so that
    * the two targets present the same driver. Anything the adapter does not
    * have is dropped rather than requested -- requesting a missing feature
    * fails the whole device. */
   static const WGPUFeatureName optional[] = {
      WGPUFeatureName_TextureCompressionBC,
      /* GL ES 3.2's compression. Every browser adapter measured has all
       * three, and without them st/mesa decodes ASTC and ETC2 on the CPU --
       * correct, but a different path from the one the browser takes. */
      WGPUFeatureName_TextureCompressionASTC,
      WGPUFeatureName_TextureCompressionASTCSliced3D,
      WGPUFeatureName_TextureCompressionETC2,
      WGPUFeatureName_Depth32FloatStencil8,
      WGPUFeatureName_RG11B10UfloatRenderable,
      WGPUFeatureName_DepthClipControl,
      WGPUFeatureName_Float32Filterable,
      WGPUFeatureName_Float32Blendable,
      WGPUFeatureName_ClipDistances,
      WGPUFeatureName_DualSourceBlending,
      WGPUFeatureName_FramebufferFetch,
      WGPUFeatureName_TimestampQuery,
      /* Subgroups. Requested although nothing uses it yet: WGSL has the
       * ballots ARB_shader_group_vote needs and this adapter grants the
       * feature, but Tint's SPIR-V reader does not know
       * OpGroupNonUniformAny, so the extension stays unclaimed. Asking here
       * costs nothing and is one fewer thing to find later. */
      WGPUFeatureName_Subgroups,
      /* texture-formats-tier1 and -tier2, which browsers have since
       * Chromium 154: the device is the one a browser's would be, and the
       * Vulkan driver's formats use them. This driver's format tables do
       * not yet -- R16_UNORM and its relatives are still promoted to float32
       * -- and Dawn's own Unorm16TextureFormats and Snorm16TextureFormats
       * stay unrequested, being what no browser has. GEX_WGPU_FEATURE_TRACE=1
       * prints what the adapter actually has. */
      WGPUFeatureName_TextureFormatsTier1,
      WGPUFeatureName_TextureFormatsTier2,
      /* Deliberately not here: `texture-component-swizzle`. Chromium has
       * it and this pinned Dawn does not, so adopting
       * it would leave the native path unable to reproduce what the browser
       * does -- and the native path is where the debugger is. */
   };
   WGPUFeatureName granted[sizeof(optional) / sizeof(optional[0])];
   size_t granted_count = 0;
   if (getenv("GEX_WGPU_FEATURE_TRACE"))
      for (size_t i = 0; i < sizeof(optional) / sizeof(optional[0]); ++i)
         fprintf(stderr, "gex-feature: %u %s\n", (unsigned)optional[i],
                 wgpuAdapterHasFeature(adapter_result.adapter, optional[i])
                    ? "yes" : "NO");
   for (size_t i = 0; i < sizeof(optional) / sizeof(optional[0]); ++i)
      if (wgpuAdapterHasFeature(adapter_result.adapter, optional[i]))
         granted[granted_count++] = optional[i];

   /* Limits, likewise clamped to the adapter: st/mesa needs 13 constant
    * buffers per stage for ARB_uniform_buffer_object and WebGPU's default is
    * 12, and storage buffers in the vertex stage default to none at all. */
   WGPULimits adapter_limits = WGPU_LIMITS_INIT;
   WGPULimits limits = WGPU_LIMITS_INIT;
#ifdef WGPU_COMPATIBILITY_MODE_LIMITS_INIT
   /* The per-stage storage limits, in a struct of their own since mid-2025's
    * webgpu.h: chained to both the query and the request. */
   WGPUCompatibilityModeLimits adapter_stage_limits = WGPU_COMPATIBILITY_MODE_LIMITS_INIT;
   WGPUCompatibilityModeLimits stage_limits = WGPU_COMPATIBILITY_MODE_LIMITS_INIT;
   adapter_limits.nextInChain = &adapter_stage_limits.chain;
   limits.nextInChain = &stage_limits.chain;
#define GEX_ADAPTER_STAGE adapter_stage_limits
#define GEX_STAGE stage_limits
#else
#define GEX_ADAPTER_STAGE adapter_limits
#define GEX_STAGE limits
#endif
   const bool have_limits =
      wgpuAdapterGetLimits(adapter_result.adapter, &adapter_limits) ==
      WGPUStatus_Success;
   if (have_limits) {
#define GEX_WANT(field, value)                                              \
      if (adapter_limits.field != WGPU_LIMIT_U32_UNDEFINED &&               \
          adapter_limits.field > 0)                                         \
         limits.field = MIN2(adapter_limits.field, (uint32_t)(value))
#define GEX_WANT_STAGE(field, value)                                        \
      if (GEX_ADAPTER_STAGE.field != WGPU_LIMIT_U32_UNDEFINED &&            \
          GEX_ADAPTER_STAGE.field > 0)                                      \
         GEX_STAGE.field = MIN2(GEX_ADAPTER_STAGE.field, (uint32_t)(value))
      GEX_WANT(maxUniformBuffersPerShaderStage, 16);
      GEX_WANT(maxInterStageShaderVariables, 32);
      /* A uniform block is bound with a dynamic offset here -- one buffer
       * serves many draws from the constant ring -- so a pipeline layout's
       * *dynamic* uniform buffer count is the vertex and fragment stages'
       * blocks added together, and WebGPU defaults that to 8 while allowing
       * 16 per stage. Dawn names the fix in the message itself:
       *
       *   The number of dynamic uniform buffers (11) exceeds the maximum
       *   per-pipeline-layout limit (8). This adapter supports a higher
       *   maxDynamicUniformBuffersPerPipelineLayout of 16
       *
       * Asked for at twice maxUniformBuffersPerShaderStage, because both
       * stages contribute to one layout. */
      GEX_WANT(maxDynamicUniformBuffersPerPipelineLayout, 32);
      /* And the spilled blocks, which are dynamic storage buffers out of a
       * separate and smaller ration. */
      GEX_WANT(maxDynamicStorageBuffersPerPipelineLayout, 16);
      /* Asked for sixteen and this adapter grants ten, which is its own
       * maximum rather than a tier nobody opted into: requesting
       * WGPUFeatureLevel_Core explicitly on the adapter, instead of leaving
       * it Undefined, changes nothing -- measured on 2026-09-05 with
       * GEX_WGPU_LIMIT_TRACE, which prints what the adapter offers beside
       * what was asked. So a shader wanting eleven storage buffers in one
       * stage is refused by the device, not by this driver, and
       * direct_state_access.vertex_arrays_enable_disable_attributes is that.
       * The usual suspicion -- see the note about asking for limits -- does
       * not apply here. */
      /* 24 is GEX_WGPU_MAX_SHADER_BUFFERS, this driver's own array bound.
       * This adapter still grants ten -- measured, and its own maximum as the
       * note above says -- but the browser's granted exactly the sixteen it
       * was asked for while a shader wanted seventeen, so the ask was the
       * constraint there and not the adapter. */
      /* Vertex attributes. WebGPU's guarantee is sixteen and this driver had
       * never asked for more, which is a ceiling on the *passthrough*
       * rasterisation of a geometry or tessellation draw: every varying the
       * emulated stage produces arrives as a vertex attribute, so sixteen
       * varyings leaves nothing free -- "points drawn one pixel wide (no free
       * vertex attribute)" is that, and so are
       * geometry_shader.limits.max_output_components and
       * tessellation_shader's max_in_out_attributes. */
      GEX_WANT(maxVertexAttributes, 32);
      GEX_WANT(maxStorageBuffersPerShaderStage, 24);
      GEX_WANT_STAGE(maxStorageBuffersInVertexStage, 24);
      GEX_WANT_STAGE(maxStorageBuffersInFragmentStage, 24);
      /* Storage *textures*, which WebGPU defaults to four per stage where
       * GL 4.2 asks for eight image uniforms. Dawn says so itself when a
       * shader wants more --
       *
       *   The number of storage textures (5) in the Compute stage exceeds the
       *   maximum per-stage limit (4). This adapter supports a higher maximum
       *
       * -- and that "supports a higher maximum" is the whole point: nobody
       * had asked. Blender's EEVEE binds five in one dispatch and
       * KHR-GL44.shader_image_load_store's allTargets cases want seven. */
      /* 8 is GEX_WGPU_MAX_SHADER_IMAGES' writable share, and the 56 and 32
       * below are GEX_WGPU_MAX_SAMPLERS plus the reserve the fragment unit
       * count is taken from, and GEX_WGPU_MAX_SAMPLERS; they live in
       * gex_wgpu_screen.c and are not visible here, so keep them in step. */
      GEX_WANT(maxStorageTexturesPerShaderStage, 8);
      GEX_WANT_STAGE(maxStorageTexturesInVertexStage, 8);
      GEX_WANT_STAGE(maxStorageTexturesInFragmentStage, 8);
      /* And sampled textures, for the same reason: GL 3.3 wants sixteen per
       * stage, which is WebGPU's default, but a stage that also splits
       * combined samplers can name more -- and the fragment stage's unit
       * count is what this leaves after the read-only images and the
       * framebuffer copies (gex_wgpu_screen.c, max_fs_samplers), so 56 is
       * what all 32 units cost. */
      GEX_WANT(maxSampledTexturesPerShaderStage, 56);
      /* Samplers, which nobody asked for, so every device had WebGPU's
       * sixteen. Dawn grants no more than that in any case, and the
       * fragment stage shares bindings past it; an implementation granting
       * more (Firefox's wgpu offers 64) needs no sharing at all. */
      GEX_WANT(maxSamplersPerShaderStage, 32);
      /* Eight RGBA8 draw buffers is exactly WebGPU's default 32 bytes per
       * sample, so GL 3.2's eight draw buffers of any wider format fails on
       * it. */
      /* GL's worst case, not WebGPU's next tier up: eight draw buffers of
       * RGBA32F is 128 bytes per sample. GEX_WANT clamps to what the adapter
       * offers, so asking for the requirement costs nothing where it is not
       * available -- this adapter grants 32 either way. */
      GEX_WANT(maxColorAttachmentBytesPerSample, 128);
      /* Compute, because a *granted* limit of 256 is what st/mesa reads and
       * ARB_compute_shader wants 1024 -- GL 4.3 requires
       * MAX_COMPUTE_WORK_GROUP_INVOCATIONS to be at least that. WebGPU's
       * default is 256, but requestDevice may ask for more and the adapter
       * decides; asking is the difference between "the device cannot" and
       * "nobody asked it to". */
      GEX_WANT(maxComputeInvocationsPerWorkgroup, 1024);
      GEX_WANT(maxComputeWorkgroupSizeX, 1024);
      GEX_WANT(maxComputeWorkgroupSizeY, 1024);
      GEX_WANT(maxComputeWorkgroupSizeZ, 64);
      /* GL's minimum is 32 KiB, but GL_MAX_COMPUTE_SHARED_MEMORY_SIZE is
       * whatever this grants, and shaders written against a desktop driver
       * use more: Photon's deferred4_a declares 36 KiB and failed to link
       * ("Too much shared memory used (36860/32768)") on an adapter that
       * offers 48. As much as the adapter has, up to WebGPU's top tier. */
      GEX_WANT(maxComputeWorkgroupStorageSize, 65536);
      /* Textures, because the *GL version* depends on them and nothing else
       * does: the 4.1 rung of _mesa_compute_version requires a 16384 texture
       * and 2048 array layers where WebGPU guarantees 8192 and 256. A device
       * that can do more will say so; one that cannot leaves the caps at the
       * floor and the driver reports GL 4.0. */
      GEX_WANT(maxTextureDimension1D, 16384);
      GEX_WANT(maxTextureDimension2D, 16384);
      GEX_WANT(maxTextureDimension3D, 2048);
      GEX_WANT(maxTextureArrayLayers, 2048);
      /* Buffers, 256 MiB unless more is asked for (library_wink.js). */
#define GEX_WANT64(field)                                                   \
      if (adapter_limits.field != WGPU_LIMIT_U64_UNDEFINED &&               \
          adapter_limits.field > 0)                                         \
         limits.field = MIN2(adapter_limits.field, (uint64_t)1 << 31)
      GEX_WANT64(maxBufferSize);
      GEX_WANT64(maxStorageBufferBindingSize);
#undef GEX_WANT64
      /* The alignment limits run the other way: *lower* is better, and the
       * default is the worst allowed. WebGPU will not grant below 32 for
       * these, so ask for the adapter's own value clamped up to that floor --
       * this adapter offers 4 for both.
       *
       * It is worth asking. The 256 default is reported straight through to
       * GL as SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT and
       * UNIFORM_BUFFER_OFFSET_ALIGNMENT, so every glBindBufferRange offset an
       * application picks has to be a multiple of it. One that packs tighter
       * -- 64 or 128 bytes, which is ordinary -- gets GL_INVALID_VALUE for a
       * binding the hardware would have accepted, and
       * KHR-GL45.shader_storage_buffer_object.advanced-switchBuffers is
       * exactly that: it binds at 128-byte strides without asking. */
#define GEX_WANT_LOW(field, floor)                                          \
      if (adapter_limits.field != WGPU_LIMIT_U32_UNDEFINED &&               \
          adapter_limits.field > 0)                                         \
         limits.field = MAX2(adapter_limits.field, (uint32_t)(floor))
      GEX_WANT_LOW(minUniformBufferOffsetAlignment, 32);
      GEX_WANT_LOW(minStorageBufferOffsetAlignment, 32);
#undef GEX_WANT_LOW
#undef GEX_WANT_STAGE
#undef GEX_WANT
      /* GEX_WGPU_CAP_LIMITS="maxInterStageShaderVariables=16,..." lowers what
       * is asked for, so a desktop run sees what a browser adapter grants:
       * the GL caps, and so the extensions and the MC_GL_* paths a
       * shaderpack takes, follow these. */
      const char *cap = getenv("GEX_WGPU_CAP_LIMITS");
      while (cap && *cap) {
         char name[64];
         unsigned value;
         int used = 0;
         if (sscanf(cap, "%63[^=]=%u%n", name, &value, &used) != 2)
            break;
#define GEX_CAP(field)                                                      \
         if (!strcmp(name, #field)) limits.field = MIN2(limits.field, value);
#define GEX_CAP_STAGE(field)                                                \
         if (!strcmp(name, #field)) GEX_STAGE.field = MIN2(GEX_STAGE.field, value);
         GEX_CAP(maxUniformBuffersPerShaderStage)
         GEX_CAP(maxInterStageShaderVariables)
         GEX_CAP(maxVertexAttributes)
         GEX_CAP(maxStorageBuffersPerShaderStage)
         GEX_CAP_STAGE(maxStorageBuffersInVertexStage)
         GEX_CAP_STAGE(maxStorageBuffersInFragmentStage)
         GEX_CAP(maxStorageTexturesPerShaderStage)
         GEX_CAP_STAGE(maxStorageTexturesInVertexStage)
         GEX_CAP_STAGE(maxStorageTexturesInFragmentStage)
         GEX_CAP(maxDynamicUniformBuffersPerPipelineLayout)
         GEX_CAP(maxDynamicStorageBuffersPerPipelineLayout)
         GEX_CAP(maxSampledTexturesPerShaderStage)
         GEX_CAP(maxSamplersPerShaderStage)
         GEX_CAP(maxColorAttachmentBytesPerSample)
         GEX_CAP(maxBufferSize)
         GEX_CAP(maxStorageBufferBindingSize)
#undef GEX_CAP_STAGE
#undef GEX_CAP
         cap += used;
         if (*cap == ',')
            ++cap;
      }
      if (getenv("GEX_WGPU_LIMIT_TRACE"))
         fprintf(stderr, "gex-limits: adapter vertex attributes %u "
                 "(asked %u)\n", adapter_limits.maxVertexAttributes,
                 limits.maxVertexAttributes);
      if (getenv("GEX_WGPU_LIMIT_TRACE"))
         fprintf(stderr, "gex-limits: adapter colour bytes/sample %u "
                 "(asked %u), storage textures/stage %u, storage "
                 "buffers/stage %u (asked %u) vertex %u fragment %u\n",
                 adapter_limits.maxColorAttachmentBytesPerSample,
                 limits.maxColorAttachmentBytesPerSample,
                 adapter_limits.maxStorageTexturesPerShaderStage,
                 adapter_limits.maxStorageBuffersPerShaderStage,
                 limits.maxStorageBuffersPerShaderStage,
                 GEX_ADAPTER_STAGE.maxStorageBuffersInVertexStage,
                 GEX_ADAPTER_STAGE.maxStorageBuffersInFragmentStage);
      if (getenv("GEX_WGPU_LIMIT_TRACE"))
         fprintf(stderr, "gex-limits: adapter buffer offset alignment "
                 "uniform %u storage %u (lower is better; the default is "
                 "256 and asking is what gets it)\n",
                 adapter_limits.minUniformBufferOffsetAlignment,
                 adapter_limits.minStorageBufferOffsetAlignment);
      fprintf(stderr, "gex-wgpu: adapter inter-stage variables %u (asking "
              "for %u)\n", adapter_limits.maxInterStageShaderVariables,
              limits.maxInterStageShaderVariables);
      fprintf(stderr,
              "gex-wgpu: adapter compute limits invocations/workgroup %u "
              "workgroup %ux%ux%u shared %uB (asking for %u)\n",
              adapter_limits.maxComputeInvocationsPerWorkgroup,
              adapter_limits.maxComputeWorkgroupSizeX,
              adapter_limits.maxComputeWorkgroupSizeY,
              adapter_limits.maxComputeWorkgroupSizeZ,
              adapter_limits.maxComputeWorkgroupStorageSize,
              limits.maxComputeInvocationsPerWorkgroup);
   }

   struct request_result device_result = { 0 };
   WGPUDeviceDescriptor device_desc = WGPU_DEVICE_DESCRIPTOR_INIT;
   device_desc.requiredFeatureCount = granted_count;
   device_desc.requiredFeatures = granted;
   if (have_limits)
      device_desc.requiredLimits = &limits;
   device_desc.uncapturedErrorCallbackInfo.callback = on_uncaptured_error;
   fprintf(stderr, "gex-wgpu: requesting %zu of %zu optional features\n",
           granted_count, sizeof(optional) / sizeof(optional[0]));
   WGPURequestDeviceCallbackInfo device_cb =
      WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
   device_cb.mode = WGPUCallbackMode_WaitAnyOnly;
   device_cb.callback = on_device;
   device_cb.userdata1 = &device_result;
   if (!wait_for(instance, wgpuAdapterRequestDevice(adapter_result.adapter,
                                                    &device_desc, device_cb)))
      return NULL;
   cached = device_result.device;
   return cached;
}

/* --- blocking readback ---------------------------------------------------
 *
 * WebGPU has no synchronous map, and Gallium's transfer interface is entirely
 * synchronous, so the driver bridges the two by spinning on its own `done`
 * flag around gex_wgpu_jspi_wait(). In the browser that call suspends the
 * whole wasm stack through JSPI and the page's event loop runs the callback.
 * Natively there is no stack to suspend and no page: the callback runs when
 * Dawn is asked to run it, which is what this does.
 *
 * The signal half exists only for JSPI's benefit -- something has to resolve
 * the promise -- and has nothing to do here, because by the time control
 * returns from ProcessEvents the callbacks have already run.
 */
void gex_wgpu_jspi_wait(void);
void gex_wgpu_jspi_signal(void);

WGPUDevice
gex_wgpu_native_device(void)
{
   return create_device();
}

WGPUInstance
gex_wgpu_native_instance(void)
{
   create_device();
   return native_instance;
}

void
gex_wgpu_jspi_wait(void)
{
   if (!native_instance) return;
   wgpuInstanceProcessEvents(native_instance);
   /* Yield rather than sleep, for a while.
    *
    * A readback finishes in about a millisecond, and nanosleep cannot be
    * asked for less than the scheduler's granularity -- ask for 20 us and
    * get 60 -- so a fixed sleep per poll spent most of the wait asleep past
    * the point the data had arrived. That showed up as 43% of Minecraft's
    * frame inside flush_frontbuffer. sched_yield returns immediately when
    * nothing else wants the core, which makes this a polite spin.
    *
    * The sleep is kept for the tail: if something really is not coming back,
    * burning a core on it helps nobody. */
   static unsigned spins;
   if (++spins < 4096) {
      sched_yield();
      return;
   }
   const struct timespec tick = { .tv_sec = 0, .tv_nsec = 50000 };
   nanosleep(&tick, NULL);
}

/* Reset by the caller's success, so a long wait does not leave the next one
 * starting in its slow tail. */
void
gex_wgpu_jspi_signal(void)
{
}

/* --- presentation ------------------------------------------------------- */

static void
gex_wgpu_sw_flush_frontbuffer(struct pipe_screen *screen,
                              struct pipe_context *pipe,
                              struct pipe_resource *resource,
                              unsigned level, unsigned layer,
                              void *context_private, unsigned nboxes,
                              struct pipe_box *sub_box)
{
   struct gex_wgpu_sw_screen *state = sw_state_for(screen);
   /* Every early return here is a dropped frame, and a dropped frame is
    * indistinguishable from an application that did not draw. Krita swaps its
    * window six times and one present came out, so say which of these it
    * was. */
   if (!state || !state->winsys || !resource || !pipe) {
      extern bool gex_wgpu_present_logging(void);
      static unsigned dropped;
      if (gex_wgpu_present_logging() && dropped++ < 8)
         fprintf(stderr,
                 "gex-wgpu: present dropped (%s) screen=%p resource=%p\n",
                 !state ? "no state for this screen"
                    : !state->winsys ? "no winsys"
                    : !resource ? "no resource" : "no current context",
                 (void *)screen, (void *)resource);
      return;
   }
   extern uint64_t gex_wgpu_present_nanos;
   const int64_t present_start = os_time_get_nano();
   struct sw_winsys *winsys = state->winsys;

   if (state->target &&
       (state->target_width != resource->width0 ||
        state->target_height != resource->height0 ||
        state->target_format != resource->format)) {
      winsys->displaytarget_destroy(winsys, state->target);
      state->target = NULL;
   }
   if (!state->target) {
      unsigned stride = 0;
      state->target = winsys->displaytarget_create(
         winsys, PIPE_BIND_DISPLAY_TARGET, resource->format,
         resource->width0, resource->height0, 64, NULL, &stride);
      if (!state->target) return;
      /* The winsys picks this, and it is not width * bytes-per-pixel: the
       * X11 backend pads every row out to its own alignment. Computing it
       * here instead of keeping what displaytarget_create returned shifted
       * each row a little further than the last, which reads as a shear --
       * glxgears' gears came out as diagonal streaks with, tellingly, exactly
       * the right pixels in them. */
      state->target_stride = stride;
      state->target_width = resource->width0;
      state->target_height = resource->height0;
      state->target_format = resource->format;
   }

   /* GPU to CPU, once a frame. The driver's own transfer path is what
    * glReadPixels uses, so this needs nothing of its internals. */
   struct pipe_transfer *transfer = NULL;
   struct pipe_box box;
   u_box_2d(0, 0, resource->width0, resource->height0, &box);
   uint8_t *from = pipe->texture_map(pipe, resource, level, PIPE_MAP_READ,
                                     &box, &transfer);
   if (!from) return;

   /* What actually reached the front buffer, as opposed to what the driver
    * believes it drew. Minecraft 26.2 rendered 148 draws a frame at 30 fps
    * into a window that screenshotted pure black, and no counter in the
    * driver could tell "the draws went somewhere else" from "the copy to X
    * is broken". GEX_WGPU_PRESENT_LOG=1 prints the presented pixels; set it
    * to a path prefix to also write the first frame and every 300th as a
    * PPM. */
   {
      static int present_log = -1;
      static const char *prefix;
      if (present_log < 0) {
         const char *value = getenv("GEX_WGPU_PRESENT_LOG");
         present_log = value && *value ? 1 : 0;
         prefix = value && *value != '1' ? value : NULL;
      }
      if (present_log) {
         static uint64_t seen;
         const unsigned bpp = util_format_get_blocksize(resource->format);
         uint64_t sum = 0, nonzero = 0;
         for (unsigned y = 0; y < resource->height0; ++y) {
            const uint8_t *row = from + (size_t)y * transfer->stride;
            for (unsigned x = 0; x < resource->width0 * bpp; ++x) {
               sum += row[x];
               nonzero += row[x] != 0;
            }
         }
         const double bytes =
            (double)resource->width0 * resource->height0 * bpp;
         const bool report = seen < 8 || seen % 30 == 0;
         if (report) {
            /* Which colour targets the frame's draws actually went to. A
             * black present with a busy driver is either "the draws landed
             * elsewhere" or "the copy to X is broken", and the histogram is
             * what separates them. */
            extern void gex_wgpu_report_draw_targets(void);
            gex_wgpu_report_draw_targets();
         }
         if (report)
            fprintf(stderr,
                    "gex-wgpu: present %llu %ux%u fmt=%d stride=%u "
                    "mean=%.1f nonzero=%.1f%%\n",
                    (unsigned long long)seen, resource->width0,
                    resource->height0, (int)resource->format,
                    transfer->stride, sum / bytes, 100.0 * nonzero / bytes);
         {
            extern const char *gex_wgpu_presented_trace_take(void);
            const char *trace = gex_wgpu_presented_trace_take();
            if (report)
               fprintf(stderr, "gex-wgpu: on the window this frame: %s\n",
                       trace[0] ? trace : "nothing");
         }
         if (prefix && report && bpp == 4) {
            char path[512];
            snprintf(path, sizeof(path), "%s-%llu.ppm", prefix,
                     (unsigned long long)seen);
            FILE *out = fopen(path, "wb");
            if (out) {
               fprintf(out, "P6\n%u %u\n255\n", resource->width0,
                       resource->height0);
               /* A window is usually BGRA here, and writing its first three
                * bytes as RGB swaps red and blue -- which read as a driver
                * colour bug in a dump that was otherwise correct. Ask the
                * format which way round it is. */
               const bool bgr =
                  util_format_get_component_bits(resource->format,
                                                 UTIL_FORMAT_COLORSPACE_RGB,
                                                 0) &&
                  (resource->format == PIPE_FORMAT_B8G8R8A8_UNORM ||
                   resource->format == PIPE_FORMAT_B8G8R8X8_UNORM ||
                   resource->format == PIPE_FORMAT_B8G8R8A8_SRGB ||
                   resource->format == PIPE_FORMAT_B8G8R8X8_SRGB);
               for (unsigned y = 0; y < resource->height0; ++y) {
                  const uint8_t *row = from + (size_t)y * transfer->stride;
                  for (unsigned x = 0; x < resource->width0; ++x) {
                     const uint8_t *texel = row + (size_t)x * 4;
                     const uint8_t rgb[3] = {
                        texel[bgr ? 2 : 0], texel[1], texel[bgr ? 0 : 2],
                     };
                     fwrite(rgb, 1, 3, out);
                  }
               }
               fclose(out);
            }
         }
         ++seen;
      }
   }

   uint8_t *to = winsys->displaytarget_map(winsys, state->target,
                                           PIPE_MAP_WRITE);
   if (to) {
      const unsigned bytes =
         util_format_get_stride(resource->format, resource->width0);
      const unsigned rows =
         util_format_get_nblocksy(resource->format, resource->height0);
      /* Never wider than either side's row. */
      const unsigned copy = MIN3(bytes, state->target_stride,
                                 transfer->stride);
      for (unsigned y = 0; y < rows; ++y)
         memcpy(to + (size_t)y * state->target_stride,
                from + (size_t)y * transfer->stride, copy);
      winsys->displaytarget_unmap(winsys, state->target);
   }
   pipe->texture_unmap(pipe, transfer);
   (void)layer;

   /* Name the texture the window is actually made of, so the per-draw
    * counter that has always been reported as "presented buffer: N" means
    * something. It was never assigned, so it read 0 whatever happened --
    * which is indistinguishable from a frame whose draws all went elsewhere,
    * the exact question Minecraft 26.2 raised. */
   {
      extern WGPUTexture gex_wgpu_presented_texture;
      extern WGPUTexture gex_wgpu_resource_texture(struct pipe_resource *);
      gex_wgpu_presented_texture = gex_wgpu_resource_texture(resource);
   }

   extern uint64_t gex_wgpu_presents;
   ++gex_wgpu_presents;
   /* The frame boundary the draw bisection counts from. */
   extern uint64_t gex_wgpu_frame_draw;
   gex_wgpu_frame_draw = 0;
   gex_wgpu_present_nanos += os_time_get_nano() - present_start;
   winsys->displaytarget_display(winsys, state->target, context_private,
                                 nboxes, sub_box);
   (void)screen;
}

static void
gex_wgpu_sw_destroy(struct pipe_screen *screen)
{
   struct gex_wgpu_sw_screen *state = sw_state_for(screen);
   if (state) {
      if (state->target && state->winsys)
         state->winsys->displaytarget_destroy(state->winsys, state->target);
      void (*wrapped)(struct pipe_screen *) = state->wrapped_destroy;
      for (unsigned i = 0; i < GEX_WGPU_SW_SCREENS; ++i)
         if (sw_screens[i].screen == screen) {
            sw_screens[i].screen = NULL;
            sw_screens[i].state = NULL;
         }
      FREE(state);
      if (wrapped) wrapped(screen);
   }
}

struct pipe_screen *
gex_wgpu_sw_screen_create(struct sw_winsys *winsys)
{
   WGPUDevice device = create_device();
   if (!device) {
      fprintf(stderr, "gex-wgpu: no native WebGPU device; not creating a "
                      "screen\n");
      return NULL;
   }
   struct pipe_screen *screen = gex_wgpu_screen_create(device);
   if (!screen) return NULL;

   struct gex_wgpu_sw_screen *state = CALLOC_STRUCT(gex_wgpu_sw_screen);
   if (!state) return screen;
   state->winsys = winsys;
   state->wrapped_destroy = screen->destroy;
   unsigned slot = GEX_WGPU_SW_SCREENS;
   for (unsigned i = 0; i < GEX_WGPU_SW_SCREENS; ++i)
      if (!sw_screens[i].screen) { slot = i; break; }
   if (slot == GEX_WGPU_SW_SCREENS) {
      /* Eight display connections is already more than any toolkit seen
       * here opens; a ninth would present through a stale drawable, so say
       * so rather than do that. */
      fprintf(stderr, "gex-wgpu: more than %u screens; not presenting for "
                      "this one\n", (unsigned)GEX_WGPU_SW_SCREENS);
      FREE(state);
      return screen;
   }
   sw_screens[slot].screen = screen;
   sw_screens[slot].state = state;
   screen->flush_frontbuffer = gex_wgpu_sw_flush_frontbuffer;
   screen->destroy = gex_wgpu_sw_destroy;
   fprintf(stderr, "gex-wgpu: native screen on Dawn\n");
   return screen;
}
