/* SPDX-License-Identifier: MIT */
/*
 * wink: st/mesa on gex_wgpu, driven directly -- no EGL, no DRI, no winsys.
 *
 * The shape is gex's wire decoder's (ports/mesa/src/gexgl-mesa.cpp in the
 * gex repository), which has run this frontend on this driver in a browser
 * for a long time: a pipe_frontend_drawable whose attachments are plain
 * textures this file owns, st_api_create_context for the context, and a
 * texture-to-texture copy onto the canvas for presentation. What changes is
 * everything the wire decided for it: sizes, formats, versions and canvases
 * come from the caller, one surface and context each at a time becomes any
 * number, and a context no longer carries a surface's visual (see
 * wink_context_create).
 *
 * Two ways to run it:
 *
 *  - Here: everything on the thread that called wink_init. On a worker, the
 *    canvas must have been transferred to it (an OffscreenCanvas), and the
 *    driver's readbacks suspend that worker's stack through JSPI.
 *
 *  - On the main thread (WINK_INIT_GL_ON_MAIN_THREAD, threaded builds): the
 *    application calls GL from a worker, but the device, the canvas and the
 *    whole driver live on the browser's main thread, where the canvas already
 *    is. Contexts run Mesa's glthread with the main thread as its driver
 *    thread (_mesa_glthread_init_remote): GL calls are marshalled on the
 *    worker and executed on main, and a call that needs an answer waits for
 *    it. Everything else wink does -- surfaces, contexts, make-current -- is
 *    a call run there too (wink_rpc). The worker never touches WebGPU and
 *    never needs JSPI; the main thread's runner in library_wink.js is entered
 *    through WebAssembly.promising by wink itself, on a stack of its own.
 */
#define WINK_BUILDING 1
#include "wink.h"
#include "wink_private.h"

#include <webgpu/webgpu.h>

#include "frontend/api.h"
#include "mesa/glapi/glapi/glapi.h"
#include "mesa/main/glthread.h"
#include "mesa/main/mtypes.h"
#include "mesa/main/texobj.h"
#include "mesa/state_tracker/st_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_context.h"
#include "pipe/p_state.h"
#include "util/u_atomic.h"
#include "util/u_inlines.h"
#include "util/u_queue.h"
#include "util/os_time.h"
#include "util/u_debug.h"
#include <assert.h>
#include "gex_wgpu_public.h"
#include "wink_log.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/threading.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct wink_surface {
   /* First: st/mesa hands the drawable back to the callbacks below. */
   struct pipe_frontend_drawable base;
   struct st_visual visual;
   struct pipe_resource *attachments[ST_ATTACHMENT_COUNT];
   unsigned width, height;
   bool offscreen;
   bool manage_canvas_size;
   bool opaque;
   WGPUSurface canvas;
   bool configured;
   /* On the main thread: how many frames a swap waits for, and the two swaps
    * that may be in flight. */
   int swap_interval;
   struct util_queue_fence swap_fence[2];
   unsigned swap_index;
};

struct wink_context {
   struct st_context *st;
   enum wink_api api;
   int major, minor;
   /* GL_RENDERER, which st_context only points to. */
   char renderer[256];
};

struct image_entry {
   struct image_entry *next;
   wink_image *handle;
   struct pipe_resource *texture;
   unsigned internalformat;
};

/* Never dereference an application-provided image handle, or recycle handles
 * after destruction. GL image validation must also reject stale handles. */
static struct image_entry *images;
static uintptr_t next_image_handle = 1;
static pthread_mutex_t image_mutex = PTHREAD_MUTEX_INITIALIZER;

static bool
get_egl_image(struct pipe_frontend_screen *fscreen, void *handle,
              struct st_egl_image *out)
{
   bool found = false;
   pthread_mutex_lock(&image_mutex);
   for (struct image_entry *image = images; image; image = image->next) {
      if (image->handle != handle)
         continue;
      if (out) {
         memset(out, 0, sizeof(*out));
         pipe_resource_reference(&out->texture, image->texture);
         out->format = image->texture->format;
         out->internalformat = image->internalformat;
      }
      found = true;
      break;
   }
   pthread_mutex_unlock(&image_mutex);
   return found;
}

static bool
validate_egl_image(struct pipe_frontend_screen *fscreen, void *handle)
{
   return get_egl_image(fscreen, handle, NULL);
}

static struct {
   bool initialized;
   /* WINK_INIT_GL_ON_MAIN_THREAD. */
   bool remote;
   /* Here: the one thread that may call wink. Remote: the main thread. */
   pthread_t owner;
   WGPUDevice device;
   struct pipe_frontend_screen fscreen;
   struct st_config_options options;
   uint32_t next_drawable_id;
   int lost;
   /* Remote: wink's own calls, run on the main thread. */
   struct util_queue control;
} wink;

#ifdef WINK_HAVE_VULKAN
void wvk_platform_set_remote(bool remote);
static inline void
wink_vk_set_remote(bool remote)
{
   wvk_platform_set_remote(remote);
}
#endif

/* What is current is per thread, as GL's is. */
static _Thread_local wink_context *tls_current;
static _Thread_local wink_surface *tls_draw, *tls_read;

/* ---------------------------------------------------------------------- */

static bool
calling_thread_ok(void)
{
#ifdef __EMSCRIPTEN_PTHREADS__
   /* Remote: any application thread, but not main -- it would wait for
    * itself. */
   if (wink.remote)
      return !emscripten_is_main_browser_thread();
   return pthread_equal(pthread_self(), wink.owner);
#else
   return true;
#endif
}

/* The guard every entry point after wink_init starts with. */
static int
check_ready(void)
{
   if (!wink.initialized)
      return WINK_ERROR_NOT_INITIALIZED;
   if (!calling_thread_ok())
      return WINK_ERROR_WRONG_THREAD;
   if (p_atomic_read(&wink.lost))
      return WINK_ERROR_DEVICE_LOST;
   return WINK_OK;
}

static void
set_status(int *status, int value)
{
   if (status)
      *status = value;
}

/* Copy a caller's struct over the defaults, as far as the caller's size says
 * it reaches: an older caller's shorter struct leaves the newer fields at
 * their defaults. */
static bool
take_attribs(void *dst, size_t dst_size, const void *src)
{
   if (!src)
      return true;
   uint32_t size;
   memcpy(&size, src, sizeof(size));
   if (size < sizeof(uint32_t))
      return false;
   memcpy((char *)dst + sizeof(uint32_t), (const char *)src + sizeof(uint32_t),
          (size < dst_size ? size : dst_size) - sizeof(uint32_t));
   return true;
}

/* ---------------------------------------------------------------------- */
/* The main thread's side of remote mode */

/* A job was queued for the main thread: have library_wink.js run it. */
static void
wink_kick(struct util_queue *queue)
{
   wink_js_kick(queue);
}

static bool
runner_should_yield(void *data)
{
   (void)data;
   return wink_js_runner_should_yield();
}

/* library_wink.js's runner, on the main thread, through
 * WebAssembly.promising: the jobs may suspend (every readback does). One turn
 * of the queue; returns whether it needs another. */
EMSCRIPTEN_KEEPALIVE int
wink_main_run_queue(struct util_queue *queue)
{
   return util_queue_run_external_turn(queue, runner_should_yield, NULL);
}

/* library_wink.js, when the frame a queue was held for has been shown. */
EMSCRIPTEN_KEEPALIVE void
wink_main_release_queue(struct util_queue *queue, uint32_t hold)
{
   util_queue_external_release(queue, hold);
}

/* library_wink.js, when the device is lost: a flag any thread can read,
 * where a JS one would be visible only to the thread that set it. */
EMSCRIPTEN_KEEPALIVE void
wink_set_device_lost(void)
{
   p_atomic_set(&wink.lost, 1);
}

struct wink_rpc {
   void (*fn)(void *arg);
   void *arg;
};

static void
wink_rpc_execute(void *job, void *gdata, int thread_index)
{
   struct wink_rpc *rpc = job;
   rpc->fn(rpc->arg);
}

/* Run fn(arg) on the main thread and wait for it. */
static void
wink_rpc(void (*fn)(void *arg), void *arg)
{
#ifdef __EMSCRIPTEN__
   const bool here = !wink.remote || emscripten_is_main_browser_thread();
#else
   const bool here = true;
#endif
   if (here) {
      fn(arg);
      return;
   }
   struct wink_rpc rpc = { fn, arg };
   struct util_queue_fence fence;
   util_queue_fence_init(&fence);
   util_queue_add_job(&wink.control, &rpc, &fence, wink_rpc_execute, NULL, 0);
   util_queue_fence_wait(&fence);
   util_queue_fence_destroy(&fence);
}

/* ---------------------------------------------------------------------- */

void
wink_init_attribs_default(wink_init_attribs *a)
{
   memset(a, 0, sizeof(*a));
   a->size = sizeof(*a);
}

void
wink_surface_attribs_default(wink_surface_attribs *a)
{
   memset(a, 0, sizeof(*a));
   a->size = sizeof(*a);
   a->width = 1;
   a->height = 1;
   a->alpha_bits = 8;
   a->depth_bits = 24;
   a->stencil_bits = 8;
}

void
wink_context_attribs_default(wink_context_attribs *a)
{
   memset(a, 0, sizeof(*a));
   a->size = sizeof(*a);
   a->api = WINK_API_OPENGL_COMPAT;
}

const char *
wink_status_string(int status)
{
   switch (status) {
   case WINK_OK: return "ok";
   case WINK_ERROR_NO_WEBGPU: return "no WebGPU adapter or device";
   case WINK_ERROR_NO_JSPI: return "JSPI (WebAssembly.Suspending) is unavailable";
   case WINK_ERROR_WRONG_THREAD: return "called from the wrong thread";
   case WINK_ERROR_NOT_INITIALIZED: return "wink_init has not succeeded";
   case WINK_ERROR_BAD_ATTRIBUTE: return "invalid attribute";
   case WINK_ERROR_BAD_VERSION: return "requested version unavailable";
   case WINK_ERROR_BAD_PROFILE: return "invalid API or profile";
   case WINK_ERROR_NO_CANVAS: return "no canvas, or it already has another context";
   case WINK_ERROR_OUT_OF_MEMORY: return "out of memory";
   case WINK_ERROR_DEVICE_LOST: return "WebGPU device lost";
   case WINK_ERROR_BAD_SURFACE: return "invalid surface";
   case WINK_ERROR_BAD_CONTEXT: return "invalid context";
   default: return "unknown wink status";
   }
}

/* ---------------------------------------------------------------------- */
/* Initialization */

static int
get_frontend_param(struct pipe_frontend_screen *fscreen,
                   enum st_manager_param param)
{
   (void)fscreen;
   (void)param;
   return 0;
}

/* glthread tells the frontend about its driver thread; DRI uses it to show the
 * queue on the HUD, and there is no HUD here. */
static void
set_background_context(struct st_context *st,
                       struct util_queue_monitoring *queue_info)
{
   (void)st;
   (void)queue_info;
}

int
wink_setenv(const char *name, const char *value)
{
   if (!name || !*name || strchr(name, '='))
      return WINK_ERROR_BAD_ATTRIBUTE;
   int r = value ? setenv(name, value, 1) : unsetenv(name);
   return r == 0 ? WINK_OK : WINK_ERROR_OUT_OF_MEMORY;
}

/* Module.winkEnv, as "NAME=value" lines: the driver and Mesa read their
 * switches with getenv, and a browser's environment is otherwise empty. */
static void
apply_js_env(void)
{
   int len = wink_js_get_env(NULL, 0);
   if (len <= 1)
      return;
   char *buf = malloc(len);
   if (!buf)
      return;
   wink_js_get_env(buf, len);
   for (char *line = buf, *next; line && *line; line = next) {
      next = strchr(line, '\n');
      if (next)
         *next++ = '\0';
      char *eq = strchr(line, '=');
      if (eq && eq != line) {
         *eq = '\0';
         setenv(line, eq + 1, 1);
      }
   }
   free(buf);
}

static int
init_here(const wink_init_attribs *a)
{
   /* Without JSPI the driver's waits would spin on a promise that can never
    * settle, so refuse here instead of hanging on the first readback. */
   if (!wink_js_has_jspi())
      return WINK_ERROR_NO_JSPI;

   apply_js_env();

   WGPUDevice device = a->webgpu_device;
   if (device)
      wgpuDeviceAddRef(device);
   else
      device = wink_js_acquire_device();
   if (!device)
      return WINK_ERROR_NO_WEBGPU;
#ifdef __EMSCRIPTEN__
   wink_js_ensure_adapter_info(device);
#endif

   memset(&wink.options, 0, sizeof(wink.options));
   wink_fill_st_options(&wink.options);

   /* The screen keeps the device's queue but not the device itself, so the
    * reference taken above is what keeps it alive until wink_shutdown. */
   wink.fscreen.screen = gex_wgpu_screen_create(device);
   if (!wink.fscreen.screen) {
      wgpuDeviceRelease(device);
      return WINK_ERROR_NO_WEBGPU;
   }
#if MESA_GLTHREAD_REMOTE
   /* WINK_ASYNC_MAP (glthread.c): gex takes a buffer's CPU copy from the
    * GL thread. */
   _mesa_glthread_remote_shadow_bytes = gex_wgpu_buffer_shadow_bytes;
   _mesa_glthread_remote_shadow_align = gex_wgpu_buffer_shadow_align();
   _mesa_glthread_remote_adopt_shadow = gex_wgpu_buffer_adopt_shadow;
#endif
   wink.fscreen.get_param = get_frontend_param;
   wink.fscreen.set_background_context = set_background_context;
   wink.fscreen.get_egl_image = get_egl_image;
   wink.fscreen.validate_egl_image = validate_egl_image;
   wink.device = device;
   wink.owner = pthread_self();
   wink.lost = 0;
   return WINK_OK;
}

struct init_rpc {
   const wink_init_attribs *attribs;
   int status;
};

static void
init_rpc(void *p)
{
   struct init_rpc *rpc = p;
   rpc->status = init_here(rpc->attribs);
}

int
wink_init(const wink_init_attribs *attribs)
{
   if (wink.initialized)
      return calling_thread_ok() ? WINK_OK : WINK_ERROR_WRONG_THREAD;

   wink_init_attribs a;
   wink_init_attribs_default(&a);
   if (!take_attribs(&a, sizeof(a), attribs))
      return WINK_ERROR_BAD_ATTRIBUTE;

   bool remote = a.flags & WINK_INIT_GL_ON_MAIN_THREAD;
#ifdef __EMSCRIPTEN_PTHREADS__
   /* Already on the main thread: there is nothing to hand over. */
   if (remote && emscripten_is_main_browser_thread())
      remote = false;
#else
   if (remote)
      return WINK_ERROR_BAD_ATTRIBUTE;
#endif

   int status;
   if (remote) {
      if (!util_queue_init_external(&wink.control, "wink", 16, 0, NULL,
                                    wink_kick, NULL))
         return WINK_ERROR_OUT_OF_MEMORY;
      wink.remote = true;
      struct init_rpc rpc = { &a, WINK_OK };
      wink_rpc(init_rpc, &rpc);
      status = rpc.status;
      if (status != WINK_OK) {
         util_queue_destroy(&wink.control);
         wink.remote = false;
      }
#ifdef WINK_HAVE_VULKAN
      /* wvk: waits and acquires on the worker sleep for the main thread's notifications */
      wink_vk_set_remote(wink.remote);
#endif
   } else {
      status = init_here(&a);
   }
   wink.initialized = status == WINK_OK;
   return status;
}

static void
shutdown_rpc(void *p)
{
   (void)p;
   st_api_make_current(NULL, NULL, NULL);
   pthread_mutex_lock(&image_mutex);
   while (images) {
      struct image_entry *image = images;
      images = image->next;
      pipe_resource_reference(&image->texture, NULL);
      free(image);
   }
   pthread_mutex_unlock(&image_mutex);
   st_screen_destroy(&wink.fscreen);
   wink.fscreen.screen->destroy(wink.fscreen.screen);
   wgpuDeviceRelease(wink.device);
}

void
wink_shutdown(void)
{
   if (!wink.initialized || !calling_thread_ok())
      return;
   if (tls_current)
      wink_make_current(NULL, NULL, NULL);
   wink_rpc(shutdown_rpc, NULL);
   if (wink.remote)
      util_queue_destroy(&wink.control);
   memset(&wink, 0, sizeof(wink));
}

struct versions_rpc {
   int core, compat, es;
};

static void
versions_rpc(void *p)
{
   struct versions_rpc *v = p;
   int es1 = 0;
   st_api_query_versions(&wink.fscreen, &wink.options, &v->core, &v->compat,
                         &es1, &v->es);
}

int
wink_query_versions(int *core, int *compat, int *es)
{
   int status = check_ready();
   if (status != WINK_OK)
      return status;
   struct versions_rpc v = { 0, 0, 0 };
   wink_rpc(versions_rpc, &v);
   if (core) *core = v.core;
   if (compat) *compat = v.compat;
   if (es) *es = v.es;
   return WINK_OK;
}

int
wink_device_lost(void)
{
   return p_atomic_read(&wink.lost);
}

void *
wink_webgpu_device(void)
{
   return wink.device;
}

/* ---------------------------------------------------------------------- */
/* Surfaces: the default framebuffer */

static bool
surface_flush_front(struct st_context *st, struct pipe_frontend_drawable *drawable,
                    enum st_attachment_type statt)
{
   (void)st;
   (void)drawable;
   (void)statt;
   /* Nothing to copy to until wink_swap_buffers: the front buffer is just a
    * texture. Single-buffered rendering is shown by the next swap. */
   return true;
}

static bool
surface_flush_swapbuffers(struct st_context *st, struct pipe_frontend_drawable *drawable)
{
   (void)st;
   (void)drawable;
   return true;
}

static bool
surface_validate(struct st_context *st, struct pipe_frontend_drawable *drawable,
                 const enum st_attachment_type *statts, unsigned count,
                 struct pipe_resource **out, struct pipe_resource **resolve)
{
   (void)st;
   wink_surface *s = (wink_surface *)drawable;
   struct pipe_screen *screen = wink.fscreen.screen;

   for (unsigned i = 0; i < count; ++i) {
      const enum st_attachment_type statt = statts[i];
      out[i] = NULL;
      if (statt >= ST_ATTACHMENT_COUNT)
         return false;

      if (!s->attachments[statt]) {
         enum pipe_format format = PIPE_FORMAT_NONE;
         unsigned bind = 0;
         switch (statt) {
         case ST_ATTACHMENT_FRONT_LEFT:
         case ST_ATTACHMENT_BACK_LEFT:
            format = s->visual.color_format;
            /* Never PIPE_BIND_DISPLAY_TARGET: nothing is scanned out, the
             * texture is copied onto the canvas by wink_swap_buffers. */
            bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW;
            break;
         case ST_ATTACHMENT_DEPTH_STENCIL:
            format = s->visual.depth_stencil_format;
            bind = PIPE_BIND_DEPTH_STENCIL;
            break;
         default:
            break;
         }
         if (format == PIPE_FORMAT_NONE)
            continue;

         struct pipe_resource templ;
         memset(&templ, 0, sizeof(templ));
         templ.target = PIPE_TEXTURE_2D;
         templ.format = format;
         templ.width0 = s->width;
         templ.height0 = s->height;
         templ.depth0 = 1;
         templ.array_size = 1;
         templ.nr_samples = s->visual.samples;
         templ.nr_storage_samples = s->visual.samples;
         templ.bind = bind;
         s->attachments[statt] = screen->resource_create(screen, &templ);
         if (!s->attachments[statt])
            return false;
      }
      /* The caller owns what it is handed. */
      pipe_resource_reference(&out[i], s->attachments[statt]);
   }
   if (resolve)
      *resolve = NULL;
   return true;
}

static enum pipe_format
choose_depth_stencil(unsigned depth, unsigned stencil)
{
   struct pipe_screen *screen = wink.fscreen.screen;
   static const enum pipe_format d24s8[] = {
      PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_FORMAT_S8_UINT_Z24_UNORM, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
   };
   static const enum pipe_format d32s8[] = {
      PIPE_FORMAT_Z32_FLOAT_S8X24_UINT, PIPE_FORMAT_Z24_UNORM_S8_UINT,
   };
   static const enum pipe_format d32[] = {
      PIPE_FORMAT_Z32_FLOAT, PIPE_FORMAT_Z32_FLOAT_S8X24_UINT,
   };
   static const enum pipe_format d24[] = {
      PIPE_FORMAT_Z24X8_UNORM, PIPE_FORMAT_Z24_UNORM_S8_UINT, PIPE_FORMAT_Z32_FLOAT,
   };
   static const enum pipe_format d16[] = {
      PIPE_FORMAT_Z16_UNORM, PIPE_FORMAT_Z24X8_UNORM, PIPE_FORMAT_Z32_FLOAT,
   };
   const enum pipe_format *list;
   unsigned n;
   if (!depth && !stencil)
      return PIPE_FORMAT_NONE;
   if (stencil) {
      list = depth > 24 ? d32s8 : d24s8;
      n = depth > 24 ? ARRAY_SIZE(d32s8) : ARRAY_SIZE(d24s8);
   } else if (depth > 24) {
      list = d32; n = ARRAY_SIZE(d32);
   } else if (depth > 16) {
      list = d24; n = ARRAY_SIZE(d24);
   } else {
      list = d16; n = ARRAY_SIZE(d16);
   }
   for (unsigned i = 0; i < n; ++i) {
      if (screen->is_format_supported(screen, list[i], PIPE_TEXTURE_2D, 0, 0,
                                      PIPE_BIND_DEPTH_STENCIL))
         return list[i];
   }
   return PIPE_FORMAT_NONE;
}

static wink_surface *
surface_create_here(const wink_surface_attribs *a, int *status)
{
   wink_surface *s = calloc(1, sizeof(*s));
   if (!s) {
      set_status(status, WINK_ERROR_OUT_OF_MEMORY);
      return NULL;
   }
   s->width = a->width;
   s->height = a->height;
   s->offscreen = a->offscreen;
   s->manage_canvas_size = a->manage_canvas_size;
   s->opaque = a->alpha_bits == 0 || a->opaque;
   s->swap_interval = wink.remote ? 1 : WINK_SWAP_UNPACED;
   util_queue_fence_init(&s->swap_fence[0]);
   util_queue_fence_init(&s->swap_fence[1]);

   /* RGBA8 even without alpha: the canvas is configured RGBA8Unorm so the
    * present is a plain copy (WebGPU will not copy between RGBA and BGRA),
    * and an opaque composite mode is what hides the alpha channel. A native
    * surface is BGRA8, which is what Metal presents. */
   s->visual.buffer_mask = ST_ATTACHMENT_FRONT_LEFT_MASK | ST_ATTACHMENT_BACK_LEFT_MASK;
#ifdef __EMSCRIPTEN__
   s->visual.color_format = a->srgb ? PIPE_FORMAT_R8G8B8A8_SRGB : PIPE_FORMAT_R8G8B8A8_UNORM;
#else
   s->visual.color_format = a->srgb ? PIPE_FORMAT_B8G8R8A8_SRGB : PIPE_FORMAT_B8G8R8A8_UNORM;
#endif
   s->visual.depth_stencil_format = choose_depth_stencil(a->depth_bits, a->stencil_bits);
   if (s->visual.depth_stencil_format != PIPE_FORMAT_NONE)
      s->visual.buffer_mask |= ST_ATTACHMENT_DEPTH_STENCIL_MASK;
   else if (a->depth_bits || a->stencil_bits) {
      free(s);
      set_status(status, WINK_ERROR_BAD_ATTRIBUTE);
      return NULL;
   }
   s->visual.accum_format = PIPE_FORMAT_NONE;
   s->visual.samples = 0;

   s->base.visual = &s->visual;
   s->base.fscreen = &wink.fscreen;
   /* st/mesa keys its framebuffer cache on this; any unique non-zero value. */
   s->base.ID = ++wink.next_drawable_id;
   s->base.stamp = 1;
   s->base.flush_front = surface_flush_front;
   s->base.validate = surface_validate;
   s->base.flush_swapbuffers = surface_flush_swapbuffers;

   if (!s->offscreen) {
#ifdef __EMSCRIPTEN__
      s->canvas = wink_js_create_surface(a->canvas);
#else
      s->canvas = wink_native_create_surface(a->native_layer);
#endif
      if (!s->canvas) {
         free(s);
         set_status(status, WINK_ERROR_NO_CANVAS);
         return NULL;
      }
   }
   set_status(status, WINK_OK);
   return s;
}

struct surface_create_rpc {
   const wink_surface_attribs *attribs;
   int status;
   wink_surface *result;
};

static void
surface_create_rpc(void *p)
{
   struct surface_create_rpc *rpc = p;
   rpc->result = surface_create_here(rpc->attribs, &rpc->status);
}

wink_surface *
wink_surface_create(const wink_surface_attribs *attribs, int *status)
{
   int ready = check_ready();
   if (ready != WINK_OK) {
      set_status(status, ready);
      return NULL;
   }
   wink_surface_attribs a;
   wink_surface_attribs_default(&a);
   if (!take_attribs(&a, sizeof(a), attribs) ||
       a.width <= 0 || a.height <= 0 ||
       (a.alpha_bits != 0 && a.alpha_bits != 8) ||
       (a.depth_bits != 0 && a.depth_bits != 16 && a.depth_bits != 24 && a.depth_bits != 32) ||
       (a.stencil_bits != 0 && a.stencil_bits != 8) ||
       a.samples > 1) {
      set_status(status, WINK_ERROR_BAD_ATTRIBUTE);
      return NULL;
   }
   struct surface_create_rpc rpc = { &a, WINK_OK, NULL };
   wink_rpc(surface_create_rpc, &rpc);
   set_status(status, rpc.status);
   return rpc.result;
}

static void
drop_attachments(wink_surface *s)
{
   for (unsigned i = 0; i < ST_ATTACHMENT_COUNT; ++i)
      pipe_resource_reference(&s->attachments[i], NULL);
}

static void
surface_destroy_rpc(void *p)
{
   wink_surface *s = p;
   /* st/mesa caches a framebuffer per drawable; it must forget this one. */
   st_api_destroy_drawable(&s->base);
   drop_attachments(s);
   if (s->canvas) {
      if (s->configured)
         wgpuSurfaceUnconfigure(s->canvas);
      wgpuSurfaceRelease(s->canvas);
   }
   util_queue_fence_destroy(&s->swap_fence[0]);
   util_queue_fence_destroy(&s->swap_fence[1]);
   free(s);
}

void
wink_surface_destroy(wink_surface *s)
{
   if (!s || !wink.initialized || !calling_thread_ok())
      return;
   if (tls_draw == s || tls_read == s)
      wink_make_current(tls_current, tls_draw == s ? NULL : tls_draw,
                        tls_read == s ? NULL : tls_read);
   /* Remote: nothing may still be presenting it. */
   util_queue_fence_wait(&s->swap_fence[0]);
   util_queue_fence_wait(&s->swap_fence[1]);
   wink_rpc(surface_destroy_rpc, s);
}

struct resize_rpc {
   wink_surface *s;
   unsigned width, height;
};

static void
surface_resize_here(wink_surface *s, unsigned width, unsigned height)
{
   /* The attachments are the old size: drop them so validate builds new
    * ones, and bump the stamp, which is the only thing that makes st/mesa
    * ask again. The canvas is reconfigured by the next swap. */
   s->width = width;
   s->height = height;
   drop_attachments(s);
   p_atomic_inc(&s->base.stamp);
   s->configured = false;
   /* And the stamp is only looked at while framebuffer state is dirty, as
    * DRI's drawable invalidation knows: without this a context bound to the
    * surface keeps drawing into, and reading from, the old size. A context
    * bound later revalidates when it is made current. */
   struct st_context *st = st_api_get_current();
   if (st)
      st_context_invalidate_state(st, ST_INVALIDATE_FB_STATE);
}

static void
resize_rpc(void *p)
{
   struct resize_rpc *rpc = p;
   surface_resize_here(rpc->s, rpc->width, rpc->height);
}

#if MESA_GLTHREAD_REMOTE
static void
resize_glthread(struct gl_context *ctx, void *p)
{
   (void)ctx;
   resize_rpc(p);
}
#endif

int
wink_surface_resize(wink_surface *s, int width, int height)
{
   int status = check_ready();
   if (status != WINK_OK)
      return status;
   if (!s)
      return WINK_ERROR_BAD_SURFACE;
   if (width <= 0 || height <= 0)
      return WINK_ERROR_BAD_ATTRIBUTE;
   if ((unsigned)width == s->width && (unsigned)height == s->height)
      return WINK_OK;
   struct resize_rpc rpc = { s, (unsigned)width, (unsigned)height };
#if MESA_GLTHREAD_REMOTE
   /* After the frames already recorded against the old size, not before. */
   if (wink.remote && tls_current && (tls_draw == s || tls_read == s)) {
      _mesa_glthread_call(tls_current->st->ctx, resize_glthread, &rpc);
      return WINK_OK;
   }
#endif
   wink_rpc(resize_rpc, &rpc);
   return WINK_OK;
}

void
wink_surface_get_size(const wink_surface *s, int *width, int *height)
{
   if (width) *width = s ? (int)s->width : 0;
   if (height) *height = s ? (int)s->height : 0;
}

int
wink_swap_interval(wink_surface *s, int interval)
{
   if (!s)
      return WINK_ERROR_BAD_SURFACE;
   if (interval < WINK_SWAP_UNPACED)
      return WINK_ERROR_BAD_ATTRIBUTE;
   s->swap_interval = interval;
   return WINK_OK;
}

void
wink_yield_frames(int frames)
{
   wink_js_yield_frame(frames > 0 ? frames : 0);
}

/* ---------------------------------------------------------------------- */
/* Contexts */

static unsigned
st_flags_for(uint32_t flags)
{
   unsigned out = 0;
   if (flags & WINK_CONTEXT_DEBUG) out |= ST_CONTEXT_FLAG_DEBUG;
   if (flags & WINK_CONTEXT_FORWARD_COMPATIBLE) out |= ST_CONTEXT_FLAG_FORWARD_COMPATIBLE;
   if (flags & WINK_CONTEXT_NO_ERROR) out |= ST_CONTEXT_FLAG_NO_ERROR;
   if (flags & WINK_CONTEXT_RELEASE_NONE) out |= ST_CONTEXT_FLAG_RELEASE_NONE;
   return out;
}

static unsigned
pipe_flags_for(uint32_t flags)
{
   unsigned out = 0;
   if (flags & WINK_CONTEXT_ROBUST_ACCESS) out |= PIPE_CONTEXT_ROBUST_BUFFER_ACCESS;
   if (flags & WINK_CONTEXT_LOSE_ON_RESET) out |= PIPE_CONTEXT_LOSE_CONTEXT_ON_RESET;
   return out;
}

static struct st_context *
create_st(gl_api profile, const wink_context_attribs *a, enum st_context_error *error)
{
   struct st_context_attribs attribs;
   memset(&attribs, 0, sizeof(attribs));
   attribs.profile = profile;
   /* st/mesa computes the version it can support and only compares it with
    * what was asked for; asking for 1.0 skips the comparison and yields the
    * real ceiling, which wink_context_create then checks itself. */
   attribs.major = 1;
   attribs.minor = 0;
   attribs.flags = st_flags_for(a->flags);
   attribs.context_flags = pipe_flags_for(a->flags);
   /* A visual with no formats: _mesa_make_current only compares components
    * both sides have, so this context can be made current with any surface.
    * Double-buffered, since every wink surface is. */
   attribs.visual.buffer_mask = ST_ATTACHMENT_FRONT_LEFT_MASK | ST_ATTACHMENT_BACK_LEFT_MASK;
   attribs.visual.color_format = PIPE_FORMAT_NONE;
   attribs.visual.depth_stencil_format = PIPE_FORMAT_NONE;
   attribs.visual.accum_format = PIPE_FORMAT_NONE;
   attribs.options = wink.options;
   return st_api_create_context(&wink.fscreen, &attribs, error,
                                a->share ? a->share->st : NULL);
}

static wink_context *
context_create_here(const wink_context_attribs *a, int *status)
{
   const int want = a->major * 10 + a->minor;

   gl_api profile;
   switch (a->api) {
   case WINK_API_OPENGL_ES:
      /* ES 1.x is its own API (fixed function, st/mesa's emulation of it);
       * no version asked for means the newest, ES 3.x. */
      profile = want && want < 20 ? API_OPENGLES : API_OPENGLES2;
      break;
   case WINK_API_OPENGL_CORE:
      /* There is no core profile below 3.2; GLX and EGL give compatibility
       * for such a request, and so does this. */
      profile = want && want < 32 ? API_OPENGL_COMPAT : API_OPENGL_CORE;
      break;
   case WINK_API_OPENGL_COMPAT:
      profile = API_OPENGL_COMPAT;
      break;
   default:
      set_status(status, WINK_ERROR_BAD_PROFILE);
      return NULL;
   }

   enum st_context_error error = ST_CONTEXT_SUCCESS;
   struct st_context *st = create_st(profile, a, &error);
   if (!st) {
      set_status(status, error == ST_CONTEXT_ERROR_NO_MEMORY ? WINK_ERROR_OUT_OF_MEMORY
                                                             : WINK_ERROR_BAD_VERSION);
      return NULL;
   }
   const int have = st->ctx->Version;
   if (want && have < want) {
      st_destroy_context(st);
      set_status(status, WINK_ERROR_BAD_VERSION);
      return NULL;
   }

#if MESA_GLTHREAD_REMOTE
   /* The application's GL calls are recorded on its thread and run here. */
   if (wink.remote && !_mesa_glthread_init_remote(st->ctx, wink_kick, NULL)) {
      st_destroy_context(st);
      set_status(status, WINK_ERROR_OUT_OF_MEMORY);
      return NULL;
   }
#endif

   wink_context *c = calloc(1, sizeof(*c));
   if (!c) {
      st_destroy_context(st);
      set_status(status, WINK_ERROR_OUT_OF_MEMORY);
      return NULL;
   }
   c->st = st;
   c->api = profile == API_OPENGLES2 || profile == API_OPENGLES ? WINK_API_OPENGL_ES
          : profile == API_OPENGL_CORE ? WINK_API_OPENGL_CORE : WINK_API_OPENGL_COMPAT;
   c->major = have / 10;
   c->minor = have % 10;
   /* "wink OpenGL 4.6 on WebGPU (...)": the version is only known here.
    * driconf's force_gl_renderer still wins. */
   if (!st->ctx->Const.RendererOverride) {
      char api[32];
      snprintf(api, sizeof(api), "OpenGL%s %d.%d", c->api == WINK_API_OPENGL_ES ? " ES" : "",
               c->major, c->minor);
      gex_wgpu_renderer_name(wink.fscreen.screen, api, c->renderer, sizeof(c->renderer));
      st->ctx->Const.RendererOverride = c->renderer;
   }
   set_status(status, WINK_OK);
   return c;
}

struct context_create_rpc {
   const wink_context_attribs *attribs;
   int status;
   wink_context *result;
};

static void
context_create_rpc(void *p)
{
   struct context_create_rpc *rpc = p;
   rpc->result = context_create_here(rpc->attribs, &rpc->status);
}

wink_context *
wink_context_create(const wink_context_attribs *attribs, int *status)
{
   int ready = check_ready();
   if (ready != WINK_OK) {
      set_status(status, ready);
      return NULL;
   }
   wink_context_attribs a;
   wink_context_attribs_default(&a);
   if (!take_attribs(&a, sizeof(a), attribs) || a.major < 0 || a.minor < 0) {
      set_status(status, WINK_ERROR_BAD_ATTRIBUTE);
      return NULL;
   }
   struct context_create_rpc rpc = { &a, WINK_OK, NULL };
   wink_rpc(context_create_rpc, &rpc);
   set_status(status, rpc.status);
   return rpc.result;
}

static void
context_destroy_rpc(void *p)
{
   wink_context *c = p;
#if MESA_GLTHREAD_REMOTE
   if (wink.remote) {
      struct util_queue *jobs = &c->st->ctx->GLThread.queue;
      _mesa_glthread_finish(c->st->ctx);
      wink_js_forget_queue(jobs);
      /* The surface of a swap still held may outlive the context. */
      util_queue_external_release(jobs, jobs->external_hold_id);
   }
#endif
   st_destroy_context(c->st);
   free(c);
}

void
wink_context_destroy(wink_context *c)
{
   if (!c || !wink.initialized || !calling_thread_ok())
      return;
   if (tls_current == c)
      wink_make_current(NULL, NULL, NULL);
   wink_rpc(context_destroy_rpc, c);
}

void
wink_context_get_version(const wink_context *c, int *api, int *major, int *minor)
{
   if (api) *api = c ? (int)c->api : -1;
   if (major) *major = c ? c->major : 0;
   if (minor) *minor = c ? c->minor : 0;
}

struct make_current_rpc {
   wink_context *c;
   wink_surface *draw, *read;
   bool ok;
};

static void
make_current_rpc(void *p)
{
   struct make_current_rpc *rpc = p;
#if MESA_GLTHREAD_REMOTE
   /* What the application recorded before this must run against the old
    * binding; this is the driver thread, so this runs it. */
   if (wink.remote && rpc->c)
      _mesa_glthread_finish(rpc->c->st->ctx);
#endif
   rpc->ok = st_api_make_current(rpc->c ? rpc->c->st : NULL,
                                 rpc->draw ? &rpc->draw->base : NULL,
                                 rpc->read ? &rpc->read->base : NULL);
}

int
wink_make_current(wink_context *c, wink_surface *draw, wink_surface *read)
{
   int status = check_ready();
   if (status != WINK_OK)
      return status;
   if (!c && (draw || read))
      return WINK_ERROR_BAD_CONTEXT;

#if MESA_GLTHREAD_REMOTE
   /* Whatever this thread recorded for the old context goes first. */
   if (wink.remote && tls_current)
      _mesa_glthread_flush_batch(tls_current->st->ctx);
#endif

   struct make_current_rpc rpc = { c, draw, read, false };
   wink_rpc(make_current_rpc, &rpc);
   if (!rpc.ok)
      return WINK_ERROR_BAD_CONTEXT;

#if MESA_GLTHREAD_REMOTE
   /* This thread becomes the context's application thread: its GL calls go
    * through the marshal dispatch into the context's batches. */
   if (wink.remote) {
      struct gl_context *ctx = c ? c->st->ctx : NULL;
      _mesa_glapi_set_context(ctx);
      _mesa_glapi_set_dispatch(ctx ? ctx->MarshalExec : NULL);
   }
#endif
   tls_current = c;
   tls_draw = c ? draw : NULL;
   tls_read = c ? read : NULL;
   return WINK_OK;
}

wink_context *
wink_get_current_context(void)
{
   return tls_current;
}

wink_surface *
wink_get_current_surface(void)
{
   return tls_draw;
}

struct image_create_rpc {
   struct st_context *st;
   uint32_t texture;
   wink_image *image;
   int status;
};

static void
image_create_rpc(void *p)
{
   struct image_create_rpc *rpc = p;
   struct gl_context *ctx = rpc->st->ctx;
   _mesa_glthread_finish(ctx);
   struct gl_texture_object *obj = _mesa_lookup_texture(ctx, rpc->texture);
   rpc->status = WINK_ERROR_BAD_ATTRIBUTE;
   if (!obj || obj->Target != GL_TEXTURE_2D)
      return;
   _mesa_test_texobj_completeness(ctx, obj);
   if (!obj->_BaseComplete || obj->Attrib.BaseLevel != 0)
      return;
   struct gl_texture_image *tex = obj->Image[0][0];
   if (!tex || !tex->pt || tex->NumSamples > 1)
      return;
   struct image_entry *image = calloc(1, sizeof(*image));
   rpc->status = WINK_ERROR_OUT_OF_MEMORY;
   if (!image)
      return;
   pipe_resource_reference(&image->texture, tex->pt);
   image->internalformat = tex->InternalFormat;
   obj->pt_externally_shared = true;
   ctx->Shared->HasExternallySharedImages = true;
   rpc->st->pipe->flush_resource(rpc->st->pipe, tex->pt);
   st_context_flush(rpc->st, 0, NULL, NULL, NULL);
   pthread_mutex_lock(&image_mutex);
   if (next_image_handle) {
      image->handle = (wink_image *)next_image_handle++;
      image->next = images;
      images = image;
      rpc->image = image->handle;
      rpc->status = WINK_OK;
   }
   pthread_mutex_unlock(&image_mutex);
   if (!rpc->image) {
      pipe_resource_reference(&image->texture, NULL);
      free(image);
   }
}

#if MESA_GLTHREAD_REMOTE
static void
image_create_glthread(struct gl_context *ctx, void *p)
{
   image_create_rpc(p);
}
#endif

wink_image *
wink_image_create_texture_2d(uint32_t texture, int *status)
{
   int ready = check_ready();
   if (ready == WINK_OK && !tls_current)
      ready = WINK_ERROR_BAD_CONTEXT;
   if (ready != WINK_OK) {
      set_status(status, ready);
      return NULL;
   }
   struct image_create_rpc rpc = { .st = tls_current->st, .texture = texture };
#if MESA_GLTHREAD_REMOTE
   if (wink.remote)
      _mesa_glthread_call(tls_current->st->ctx, image_create_glthread, &rpc);
   else
#endif
      wink_rpc(image_create_rpc, &rpc);
   set_status(status, rpc.status);
   return rpc.image;
}

static void
image_destroy_rpc(void *handle)
{
   pthread_mutex_lock(&image_mutex);
   for (struct image_entry **link = &images; *link; link = &(*link)->next) {
      struct image_entry *image = *link;
      if (image->handle != handle)
         continue;
      *link = image->next;
      pipe_resource_reference(&image->texture, NULL);
      free(image);
      break;
   }
   pthread_mutex_unlock(&image_mutex);
}

#if MESA_GLTHREAD_REMOTE
static void
image_destroy_glthread(struct gl_context *ctx, void *handle)
{
   image_destroy_rpc(handle);
}
#endif

void
wink_image_destroy(wink_image *image)
{
   if (!image || check_ready() != WINK_OK)
      return;
#if MESA_GLTHREAD_REMOTE
   /* An import recorded on this context must retain the image before its
    * handle is removed. The separate control queue can overtake GL batches. */
   if (wink.remote && tls_current) {
      _mesa_glthread_call(tls_current->st->ctx, image_destroy_glthread, image);
      return;
   }
#endif
   if (tls_current)
      _mesa_glthread_finish(tls_current->st->ctx);
   wink_rpc(image_destroy_rpc, image);
}

void *
wink_get_proc_address(const char *name)
{
   /* The dispatch stubs, which call through the calling thread's table --
    * the execution one here, the marshal one on a remote context's
    * application thread: valid in any context, and the only GL wink exposes. */
   if (!name || strncmp(name, "gl", 2) != 0)
      return NULL;
   return (void *)_mesa_glapi_get_proc_address(name);
}

/* ---------------------------------------------------------------------- */
/* Presentation */

static bool
configure_canvas(wink_surface *s)
{
   if (s->configured)
      return true;
   WGPUSurfaceConfiguration cfg;
   memset(&cfg, 0, sizeof(cfg));
   cfg.device = wink.device;
   cfg.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopyDst;
#ifdef __EMSCRIPTEN__
   cfg.format = WGPUTextureFormat_RGBA8Unorm;
   /* emdawnwebgpu sets the canvas element's size from these unless they are
    * zero; zero leaves the page in charge of it. */
   cfg.width = s->manage_canvas_size ? s->width : 0;
   cfg.height = s->manage_canvas_size ? s->height : 0;
#else
   /* A native surface is the surface's size, which the window's resizes set. */
   cfg.format = WGPUTextureFormat_BGRA8Unorm;
   cfg.width = s->width;
   cfg.height = s->height;
#endif
   /* A browser composites a WebGPU canvas either opaque or premultiplied;
    * GPUCanvasAlphaMode has no unpremultiplied. */
   cfg.alphaMode = s->opaque ? WGPUCompositeAlphaMode_Opaque
                             : WGPUCompositeAlphaMode_Premultiplied;
   cfg.presentMode = WGPUPresentMode_Fifo;
   wgpuSurfaceConfigure(s->canvas, &cfg);
   s->configured = true;
   return true;
}

#ifndef __EMSCRIPTEN__
/* WINK_CAPTURE=N:FILE.bmp writes the back buffer of the Nth swap to a file,
 * for looking at what reached the screen where nothing can capture it. Read
 * back through the context, as glReadPixels would. */
static void
maybe_capture(struct st_context *st, struct pipe_resource *back)
{
   static int64_t frame = -1;
   static uint64_t swaps;
   static char path[512];
   if (frame < 0) {
      const char *env = getenv("WINK_CAPTURE");
      frame = 0;
      if (!env || sscanf(env, "%" SCNd64 ":%511s", &frame, path) != 2)
         frame = INT64_MAX;
   }
   if (++swaps != (uint64_t)frame || !st)
      return;

   const unsigned w = back->width0, h = back->height0;
   struct pipe_transfer *transfer = NULL;
   const uint8_t *data = pipe_texture_map(st->pipe, back, 0, 0, PIPE_MAP_READ, 0, 0, w, h, &transfer);
   FILE *f = data ? fopen(path, "wb") : NULL;
   if (f) {
      /* A bottom-up 32-bit BMP, which is BGRA: swap for RGBA buffers. */
      const bool rgba = back->format == PIPE_FORMAT_R8G8B8A8_UNORM ||
                        back->format == PIPE_FORMAT_R8G8B8A8_SRGB;
      const uint32_t bytes = w * h * 4;
      uint8_t header[54] = { 'B', 'M' };
      const uint32_t fields[] = { 54 + bytes, 54, 40, w, h };
      memcpy(header + 2, &fields[0], 4);
      memcpy(header + 10, &fields[1], 4);
      memcpy(header + 14, &fields[2], 4);
      memcpy(header + 18, &fields[3], 4);
      memcpy(header + 22, &fields[4], 4);
      header[26] = 1;
      header[28] = 32;
      fwrite(header, 1, sizeof(header), f);
      uint8_t *row = malloc(w * 4);
      for (unsigned y = h; row && y-- > 0;) {
         memcpy(row, data + (uint64_t)y * transfer->stride, w * 4);
         for (unsigned x = 0; rgba && x < w; ++x) {
            const uint8_t r = row[x * 4];
            row[x * 4] = row[x * 4 + 2];
            row[x * 4 + 2] = r;
         }
         fwrite(row, 1, w * 4, f);
      }
      free(row);
      fclose(f);
      log_dbg("swap %" PRIu64 " written to %s\n", swaps, path);
   }
   if (data)
      pipe_texture_unmap(st->pipe, transfer);
}
#endif

/* Flush the current context and copy the back buffer onto the canvas. */
static void
swap_here(wink_surface *s)
{
   /* END_OF_FRAME submits the frame. Not glFinish: that also refreshes
    * persistent mappings, a readback every frame for nothing. */
   struct st_context *st = st_api_get_current();
   if (st)
      st_context_flush(st, ST_FLUSH_END_OF_FRAME, NULL, NULL, NULL);
   if (s->offscreen)
      return;

   struct pipe_resource *back = s->attachments[ST_ATTACHMENT_BACK_LEFT];
   WGPUTexture from = back ? gex_wgpu_resource_texture(back) : NULL;
   if (!from)
      return; /* nothing has been drawn to it yet */
#ifndef __EMSCRIPTEN__
   maybe_capture(st, back);
#endif

   configure_canvas(s);
   WGPUSurfaceTexture current;
   memset(&current, 0, sizeof(current));
   wgpuSurfaceGetCurrentTexture(s->canvas, &current);
   if (!current.texture ||
       (current.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
        current.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal)) {
      if (current.texture)
         wgpuTextureRelease(current.texture);
      s->configured = false;
      return;
   }

   /* The canvas may be a different size from the surface -- the page resized
    * it, or the surface was resized and the page has not caught up -- and a
    * copy past either edge is a validation error that loses the frame. */
   WGPUExtent3D extent = {
      MIN2(s->width, wgpuTextureGetWidth(current.texture)),
      MIN2(s->height, wgpuTextureGetHeight(current.texture)),
      1,
   };
   WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(wink.device, NULL);
   if (encoder) {
      WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
      src.texture = from;
      WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
      dst.texture = current.texture;
      wgpuCommandEncoderCopyTextureToTexture(encoder, &src, &dst, &extent);
      WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
      if (commands) {
         WGPUQueue queue = wgpuDeviceGetQueue(wink.device);
         wgpuQueueSubmit(queue, 1, &commands);
         wgpuQueueRelease(queue);
         wgpuCommandBufferRelease(commands);
      }
      wgpuCommandEncoderRelease(encoder);
   }
   /* No wgpuSurfacePresent in a browser: the frame is presented when this
    * thread next yields to its event loop. Natively it is presented here,
    * FIFO, which is also the pacing. */
#ifndef __EMSCRIPTEN__
   wgpuSurfacePresent(s->canvas);
#endif
   wgpuTextureRelease(current.texture);
}

/* After a swap: `frames` animation frames, or one turn of the event loop,
 * and the GPU done with the frame before this one. */
static void
pace_frame(int frames)
{
   WGPUQueue queue = wgpuDeviceGetQueue(wink.device);
   wink_js_pace_frame(queue, frames);
   wgpuQueueRelease(queue);
}

static void
swap_rpc(void *p)
{
   swap_here(p);
}

#if MESA_GLTHREAD_REMOTE
/* A remote swap, run on the main thread after the frame's batches. The
 * event loop must get a turn for the frame to be presented, and waiting for
 * the next animation frame is also the pacing. Only this context waits: the
 * runner serves every context, and suspended here it would hold up the others
 * for as long as this one has frames to draw. */
static void
swap_glthread(struct gl_context *ctx, void *p)
{
   wink_surface *s = p;
   struct util_queue *jobs = &ctx->GLThread.queue;
   swap_here(s);
   const uint32_t hold = util_queue_external_hold(jobs);
   WGPUQueue queue = wgpuDeviceGetQueue(wink.device);
   wink_js_pace_queue(jobs, hold, queue,
                      s->swap_interval > 0 ? s->swap_interval : 0);
   wgpuQueueRelease(queue);
}
#endif

int
wink_swap_buffers(wink_surface *s)
{
   int status = check_ready();
   if (status != WINK_OK)
      return status;
   if (!s)
      return WINK_ERROR_BAD_SURFACE;

#if MESA_GLTHREAD_REMOTE
   if (wink.remote && tls_current) {
      /* At most two frames in flight: queue this one, then wait until the
       * one before it has been presented. */
      const unsigned i = s->swap_index;
      s->swap_index ^= 1;
      static uint64_t swap_wait_ns;
      util_queue_fence_wait(&s->swap_fence[i]);
      _mesa_glthread_call_async(tls_current->st->ctx, swap_glthread, s,
                                &s->swap_fence[i]);
      const int64_t t1 = os_time_get_nano();
      util_queue_fence_wait(&s->swap_fence[i ^ 1]);
      swap_wait_ns += (uint64_t)(os_time_get_nano() - t1);
      /* Every 240 frames: how often this thread waited for the main thread
       * between swaps, and for which GL calls -- each wait is a round trip
       * through the main thread's event loop. */
      static unsigned swaps;
      if (++swaps % 240 == 0) {
         char why[640];
         uint64_t waits, copies;
         _mesa_glthread_remote_census(why, sizeof(why), 240, &waits, &copies);
         const uint64_t uploads = _mesa_glthread_remote_uploads;
         const uint64_t upload_kib = _mesa_glthread_remote_upload_bytes >> 10;
         _mesa_glthread_remote_uploads = 0;
         _mesa_glthread_remote_upload_bytes = 0;
         /* And how long it was held back without asking anything: by the
          * swap, which waits for the frame before this one to be presented,
          * and by glthread's queue, which holds a few batches at most. */
         static uint64_t last_full_ns, last_readbacks, last_kicks;
         extern uint64_t gex_wgpu_readbacks;
         const uint64_t full_ns = tls_current->st->ctx->GLThread.queue.full_wait_ns;
         const uint64_t readbacks = gex_wgpu_readbacks;
         const uint64_t kicks = tls_current->st->ctx->GLThread.queue.kicks;
         log_dbg("frame: %.1f waits for the main thread (%s); %.2f ms on the "
                 "swap, %.2f on a full queue of %d batches; %.2f GPU readbacks "
                 "and %.1f wakeups on main\n", waits / 240.0,
                 why[0] ? why : "none",
                 swap_wait_ns / 240.0 / 1e6, (full_ns - last_full_ns) / 240.0 / 1e6,
                 (int)tls_current->st->ctx->GLThread.queue.max_jobs + 2,
                 (readbacks - last_readbacks) / 240.0,
                 (kicks - last_kicks) / 240.0);
         if (copies || uploads)
            log_dbg("frame: copied rather than waited for: %.1f client-array "
                    "draws (%u read live so far), %.1f big uploads of %.1f KiB\n",
                    copies / 240.0, _mesa_glthread_remote_unmatched,
                    uploads / 240.0, upload_kib / 240.0);
         /* WINK_ASYNC_FENCE (glthread.c): ClientWaitSync answered here, with no
          * round trip: the fence already signalled, waited for, or timed out. */
         static uint64_t last_fences[3];
         uint64_t fences[3];
         for (unsigned f = 0; f < 3; ++f) {
            fences[f] = _mesa_glthread_remote_fences[f] - last_fences[f];
            last_fences[f] = _mesa_glthread_remote_fences[f];
         }
         if (fences[0] || fences[1] || fences[2])
            log_dbg("frame: ClientWaitSync %.2f already signalled, %.2f waited "
                    "for, %.2f timed out (WINK_ASYNC_FENCE)\n", fences[0] / 240.0,
                    fences[1] / 240.0, fences[2] / 240.0);
         /* WINK_LOCAL_GETERROR, WINK_ASYNC_BUFFERS, WINK_ASYNC_MAP
          * (glthread.c). */
         static uint64_t last_answers[9];
         uint64_t answers[9];
         for (unsigned f = 0; f < 9; ++f) {
            answers[f] = _mesa_glthread_remote_answers[f] - last_answers[f];
            last_answers[f] = _mesa_glthread_remote_answers[f];
         }
         if (answers[0] || answers[1] || answers[2] || answers[3] ||
             answers[5] || answers[7])
            log_dbg("frame: without asking main: GetError %.2f (asked %.2f), "
                    "CreateBuffers %.2f, BufferStorage %.2f (%.2f known "
                    "error-free), MapNamedBufferRange %.2f, GetError presumed "
                    "%.2f\n", answers[0] / 240.0, answers[1] / 240.0,
                    answers[2] / 240.0, answers[3] / 240.0, answers[4] / 240.0,
                    answers[5] / 240.0, answers[7] / 240.0);
         /* Neither should happen. */
         if (answers[6] || answers[8])
            log_wrn("over 240 frames: %llu maps answered with what was not the "
                    "driver's (WINK_ASYNC_MAP), %llu GL errors hidden "
                    "(WINK_GETERROR_NOWAIT)\n", (unsigned long long)answers[6],
                    (unsigned long long)answers[8]);
         gex_wgpu_call_census(240);
         swap_wait_ns = 0;
         last_full_ns = full_ns;
         last_readbacks = readbacks;
         last_kicks = kicks;
      }
      return WINK_OK;
   }
#endif
   wink_rpc(swap_rpc, s);
   /* Remote without a current context: nothing to pace, and this thread
    * need not be one that can suspend. */
   if (!wink.remote && s->swap_interval != WINK_SWAP_UNPACED)
      pace_frame(s->swap_interval);
   return WINK_OK;
}

/* ---------------------------------------------------------------------- */
/* Vulkan: src/wink/vulkan's entry points, under wink's names. */

#ifdef WINK_HAVE_VULKAN
#include <vulkan/vulkan_core.h>

PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char *name);
VkResult wvk_create_canvas_surface(VkInstance instance, const char *selector,
                                   const VkAllocationCallbacks *allocator, VkSurfaceKHR *surface);

#ifdef __EMSCRIPTEN_PTHREADS__
#include "wink_vk_rpc.h"
#endif
#ifdef __EMSCRIPTEN_PTHREADS__

/* Asynchronous submits and presents (wink_vk_rpc_gen.py's ASYNC): the
 * application's arguments are copied into one allocation and queued for the
 * main thread, and the worker goes on. The queue is in order, so whatever the
 * worker calls next that reaches the main thread runs after them; what it
 * waits for (fences, acquires) the main thread notifies (wvk_sync.c,
 * wvk_wsi.c). The FIFO present's wait for the display then holds up the
 * main thread, not the worker, which records the next frame meanwhile, at
 * most as far ahead as the swapchain's images and the application's fences
 * allow, and as the control queue's slots: a full queue blocks the worker. */

VkResult wvk_swapchain_last_present_result(VkSwapchainKHR swapchain);

struct wink_vk_async_job {
   void (*run)(struct wink_vk_async_job *job);
   PFN_vkVoidFunction target;
   VkQueue queue;
   uint32_t count;
   void *info;
   VkFence fence;
   /* the copies follow */
};

static uint32_t wink_vk_async_submits, wink_vk_async_presents;

static void
wink_vk_async_execute(void *data, void *gdata, int thread_index)
{
   struct wink_vk_async_job *job = data;
   job->run(job);
}

static void
wink_vk_async_cleanup(void *data, void *gdata, int thread_index)
{
   free(data);
}

/* A bump allocator over one allocation sized by a first pass. */
struct wink_vk_arena {
   char *base;
   size_t used, size;
};

static void *
wink_vk_arena_copy(struct wink_vk_arena *arena, const void *src, size_t size)
{
   if (!size || !src)
      return NULL;
   const size_t at = (arena->used + 15) & ~(size_t)15;
   arena->used = at + size;
   if (!arena->base)
      return NULL;
   assert(arena->used <= arena->size);
   memcpy(arena->base + at, src, size);
   return arena->base + at;
}

/* WINK_VK_ASYNC=0: every submit and present waits for the main thread
 * again, as before; for telling a bug of the asynchronous path apart. */
static bool
wink_vk_async_enabled(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_VK_ASYNC", true);
   return enabled;
}

static bool
wink_vk_async_queue(struct wink_vk_async_job *job)
{
   if (!wink.remote || emscripten_is_main_browser_thread() || !wink_vk_async_enabled())
      return false;
   util_queue_add_job(&wink.control, job, NULL, wink_vk_async_execute, wink_vk_async_cleanup, 0);
   return true;
}

/* vkQueueSubmit: VkSubmitInfo, with the timeline values its pNext may carry. */
static bool
wink_vk_copy_submits(struct wink_vk_arena *arena, uint32_t count, const VkSubmitInfo *src, VkSubmitInfo **out)
{
   VkSubmitInfo *dst = wink_vk_arena_copy(arena, src, sizeof(*src) * count);
   for (uint32_t i = 0; i < count; ++i) {
      const VkSubmitInfo *s = &src[i];
      const void *next = NULL;
      for (const VkBaseInStructure *ext = s->pNext; ext; ext = ext->pNext) {
         if (ext->sType != VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO || next)
            return false; /* an extension the copy does not know */
         const VkTimelineSemaphoreSubmitInfo *t = (const void *)ext;
         VkTimelineSemaphoreSubmitInfo *tc = wink_vk_arena_copy(arena, t, sizeof(*t));
         const uint64_t *waits = wink_vk_arena_copy(arena, t->pWaitSemaphoreValues, sizeof(uint64_t) * t->waitSemaphoreValueCount);
         const uint64_t *signals = wink_vk_arena_copy(arena, t->pSignalSemaphoreValues, sizeof(uint64_t) * t->signalSemaphoreValueCount);
         if (tc) {
            tc->pNext = NULL;
            tc->pWaitSemaphoreValues = waits;
            tc->pSignalSemaphoreValues = signals;
         }
         next = tc ? (const void *)tc : (const void *)1;
      }
      const VkSemaphore *wait = wink_vk_arena_copy(arena, s->pWaitSemaphores, sizeof(VkSemaphore) * s->waitSemaphoreCount);
      const VkPipelineStageFlags *stages = wink_vk_arena_copy(arena, s->pWaitDstStageMask, sizeof(VkPipelineStageFlags) * s->waitSemaphoreCount);
      const VkCommandBuffer *cmds = wink_vk_arena_copy(arena, s->pCommandBuffers, sizeof(VkCommandBuffer) * s->commandBufferCount);
      const VkSemaphore *signal = wink_vk_arena_copy(arena, s->pSignalSemaphores, sizeof(VkSemaphore) * s->signalSemaphoreCount);
      if (dst) {
         dst[i].pNext = next;
         dst[i].pWaitSemaphores = wait;
         dst[i].pWaitDstStageMask = stages;
         dst[i].pCommandBuffers = cmds;
         dst[i].pSignalSemaphores = signal;
      }
   }
   *out = dst;
   return true;
}

static void
wink_vk_async_run_submit(struct wink_vk_async_job *job)
{
   ((PFN_vkQueueSubmit)job->target)(job->queue, job->count, job->info, job->fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL
wink_vk_async_vkQueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence)
{
   struct wink_vk_arena arena = { 0 };
   VkSubmitInfo *copy = NULL;
   if (wink.remote && !emscripten_is_main_browser_thread() &&
       wink_vk_copy_submits(&arena, submitCount, pSubmits, &copy)) {
      arena.size = arena.used;
      arena.used = 0;
      struct wink_vk_async_job *job = malloc(sizeof(*job) + 16 + arena.size);
      if (job) {
         arena.base = (char *)(((uintptr_t)(job + 1) + 15) & ~(uintptr_t)15);
         wink_vk_copy_submits(&arena, submitCount, pSubmits, &copy);
         *job = (struct wink_vk_async_job){
            .run = wink_vk_async_run_submit,
            .target = (PFN_vkVoidFunction)p_atomic_read(&wink_vk_rpc_targets[WINK_VK_RPC_INDEX_vkQueueSubmit]),
            .queue = queue, .count = submitCount, .info = copy, .fence = fence,
         };
         __atomic_add_fetch(&wink_vk_async_submits, 1, __ATOMIC_RELAXED);
         if (wink_vk_async_queue(job))
            return VK_SUCCESS;
         free(job);
      }
   }
   return wink_vk_rpc_vkQueueSubmit(queue, submitCount, pSubmits, fence);
}

/* vkQueueSubmit2: the infos' arrays, no extensions. */
static bool
wink_vk_copy_submits2(struct wink_vk_arena *arena, uint32_t count, const VkSubmitInfo2 *src, VkSubmitInfo2 **out)
{
   VkSubmitInfo2 *dst = wink_vk_arena_copy(arena, src, sizeof(*src) * count);
   for (uint32_t i = 0; i < count; ++i) {
      const VkSubmitInfo2 *s = &src[i];
      if (s->pNext)
         return false;
      for (uint32_t j = 0; j < s->waitSemaphoreInfoCount; ++j)
         if (s->pWaitSemaphoreInfos[j].pNext)
            return false;
      for (uint32_t j = 0; j < s->commandBufferInfoCount; ++j)
         if (s->pCommandBufferInfos[j].pNext)
            return false;
      for (uint32_t j = 0; j < s->signalSemaphoreInfoCount; ++j)
         if (s->pSignalSemaphoreInfos[j].pNext)
            return false;
      const VkSemaphoreSubmitInfo *wait = wink_vk_arena_copy(arena, s->pWaitSemaphoreInfos, sizeof(*wait) * s->waitSemaphoreInfoCount);
      const VkCommandBufferSubmitInfo *cmds = wink_vk_arena_copy(arena, s->pCommandBufferInfos, sizeof(*cmds) * s->commandBufferInfoCount);
      const VkSemaphoreSubmitInfo *signal = wink_vk_arena_copy(arena, s->pSignalSemaphoreInfos, sizeof(*signal) * s->signalSemaphoreInfoCount);
      if (dst) {
         dst[i].pWaitSemaphoreInfos = wait;
         dst[i].pCommandBufferInfos = cmds;
         dst[i].pSignalSemaphoreInfos = signal;
      }
   }
   *out = dst;
   return true;
}

static void
wink_vk_async_run_submit2(struct wink_vk_async_job *job)
{
   ((PFN_vkQueueSubmit2)job->target)(job->queue, job->count, job->info, job->fence);
}

static VkResult
wink_vk_async_submit2(int index, VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence)
{
   struct wink_vk_arena arena = { 0 };
   VkSubmitInfo2 *copy = NULL;
   if (!wink.remote || emscripten_is_main_browser_thread() ||
       !wink_vk_copy_submits2(&arena, submitCount, pSubmits, &copy))
      return VK_INCOMPLETE; /* the caller goes synchronous */
   arena.size = arena.used;
   arena.used = 0;
   struct wink_vk_async_job *job = malloc(sizeof(*job) + 16 + arena.size);
   if (!job)
      return VK_INCOMPLETE;
   arena.base = (char *)(((uintptr_t)(job + 1) + 15) & ~(uintptr_t)15);
   wink_vk_copy_submits2(&arena, submitCount, pSubmits, &copy);
   *job = (struct wink_vk_async_job){
      .run = wink_vk_async_run_submit2,
      .target = (PFN_vkVoidFunction)p_atomic_read(&wink_vk_rpc_targets[index]),
      .queue = queue, .count = submitCount, .info = copy, .fence = fence,
   };
   __atomic_add_fetch(&wink_vk_async_submits, 1, __ATOMIC_RELAXED);
   if (wink_vk_async_queue(job))
      return VK_SUCCESS;
   free(job);
   return VK_INCOMPLETE;
}

static VKAPI_ATTR VkResult VKAPI_CALL
wink_vk_async_vkQueueSubmit2(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence)
{
   if (wink_vk_async_submit2(WINK_VK_RPC_INDEX_vkQueueSubmit2, queue, submitCount, pSubmits, fence) == VK_SUCCESS)
      return VK_SUCCESS;
   return wink_vk_rpc_vkQueueSubmit2(queue, submitCount, pSubmits, fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL
wink_vk_async_vkQueueSubmit2KHR(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence)
{
   if (wink_vk_async_submit2(WINK_VK_RPC_INDEX_vkQueueSubmit2KHR, queue, submitCount, pSubmits, fence) == VK_SUCCESS)
      return VK_SUCCESS;
   return wink_vk_rpc_vkQueueSubmit2KHR(queue, submitCount, pSubmits, fence);
}

/* vkQueuePresentKHR: the semaphores, swapchains and indices, and of
 * VK_KHR_swapchain_maintenance1 the present modes and fences wvk reads. The
 * results are the last present's: this one's are not known yet. */
static bool
wink_vk_copy_present(struct wink_vk_arena *arena, const VkPresentInfoKHR *src, VkPresentInfoKHR **out)
{
   VkPresentInfoKHR *dst = wink_vk_arena_copy(arena, src, sizeof(*src));
   const void *chain = NULL;
   for (const VkBaseInStructure *ext = src->pNext; ext; ext = ext->pNext) {
      void *copy = NULL;
      switch ((int)ext->sType) {
      case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR: {
         const VkSwapchainPresentModeInfoKHR *m = (const void *)ext;
         VkSwapchainPresentModeInfoKHR *mc = wink_vk_arena_copy(arena, m, sizeof(*m));
         const VkPresentModeKHR *modes = wink_vk_arena_copy(arena, m->pPresentModes, sizeof(VkPresentModeKHR) * m->swapchainCount);
         if (mc)
            mc->pPresentModes = modes;
         copy = mc;
         break;
      }
      case VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR: {
         const VkSwapchainPresentFenceInfoKHR *f = (const void *)ext;
         VkSwapchainPresentFenceInfoKHR *fc = wink_vk_arena_copy(arena, f, sizeof(*f));
         const VkFence *fences = wink_vk_arena_copy(arena, f->pFences, sizeof(VkFence) * f->swapchainCount);
         if (fc)
            fc->pFences = fences;
         copy = fc;
         break;
      }
      case VK_STRUCTURE_TYPE_PRESENT_REGIONS_KHR:
      case VK_STRUCTURE_TYPE_PRESENT_ID_KHR:
         /* wvk presents the whole image and keeps no ids: drop them */
         continue;
      default:
         return false;
      }
      if (copy) {
         ((VkBaseOutStructure *)copy)->pNext = (void *)chain;
         chain = copy;
      }
   }
   const VkSemaphore *wait = wink_vk_arena_copy(arena, src->pWaitSemaphores, sizeof(VkSemaphore) * src->waitSemaphoreCount);
   const VkSwapchainKHR *swapchains = wink_vk_arena_copy(arena, src->pSwapchains, sizeof(VkSwapchainKHR) * src->swapchainCount);
   const uint32_t *indices = wink_vk_arena_copy(arena, src->pImageIndices, sizeof(uint32_t) * src->swapchainCount);
   if (dst) {
      dst->pNext = chain;
      dst->pWaitSemaphores = wait;
      dst->pSwapchains = swapchains;
      dst->pImageIndices = indices;
      dst->pResults = NULL;
   }
   *out = dst;
   return true;
}

static void
wink_vk_async_run_present(struct wink_vk_async_job *job)
{
   ((PFN_vkQueuePresentKHR)job->target)(job->queue, job->info);
}

static void wink_vk_census(void);

static VKAPI_ATTR VkResult VKAPI_CALL
wink_vk_async_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo)
{
   struct wink_vk_arena arena = { 0 };
   VkPresentInfoKHR *copy = NULL;
   if (wink.remote && !emscripten_is_main_browser_thread() &&
       wink_vk_copy_present(&arena, pPresentInfo, &copy)) {
      arena.size = arena.used;
      arena.used = 0;
      struct wink_vk_async_job *job = malloc(sizeof(*job) + 16 + arena.size);
      if (job) {
         arena.base = (char *)(((uintptr_t)(job + 1) + 15) & ~(uintptr_t)15);
         wink_vk_copy_present(&arena, pPresentInfo, &copy);
         *job = (struct wink_vk_async_job){
            .run = wink_vk_async_run_present,
            .target = (PFN_vkVoidFunction)p_atomic_read(&wink_vk_rpc_targets[WINK_VK_RPC_INDEX_vkQueuePresentKHR]),
            .queue = queue, .info = copy,
         };
         VkResult result = VK_SUCCESS;
         for (uint32_t i = 0; i < pPresentInfo->swapchainCount; ++i) {
            const VkResult r = wvk_swapchain_last_present_result(pPresentInfo->pSwapchains[i]);
            if (pPresentInfo->pResults)
               pPresentInfo->pResults[i] = r;
            if (r < 0 || (result == VK_SUCCESS && r != VK_SUCCESS))
               result = r;
         }
         if (wink_vk_async_queue(job)) {
            __atomic_add_fetch(&wink_vk_async_presents, 1, __ATOMIC_RELAXED);
            wink_vk_census();
            return result;
         }
         free(job);
      }
   }
   return wink_vk_rpc_vkQueuePresentKHR(queue, pPresentInfo);
}

/* WINK_VK_CENSUS=1: every 240 presents, which entrypoints still waited for
 * the main thread, a frame, and how many submits and presents did not; and
 * how long the worker slept waiting for the GPU (wvk_sync.c), which a submit
 * reaches only once main has heard wgpuQueueOnSubmittedWorkDone. And what
 * the replays of the submits did (wvk_census). */
extern uint64_t wvk_worker_wait_ns, wvk_worker_waits, wvk_early_retires;
extern void wvk_census_line(char *line, size_t size, uint32_t frames);

static void
wink_vk_census(void)
{
   static int enabled = -1;
   static uint32_t presents;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_VK_CENSUS", false);
   if (!enabled || ++presents < 240)
      return;
   char line[2048];
   size_t len = 0;
   uint32_t total = 0;
   for (unsigned i = 0; i < WINK_VK_RPC_COUNT; ++i) {
      const uint32_t calls = __atomic_exchange_n(&wink_vk_rpc_calls[i], 0, __ATOMIC_RELAXED);
      if (!calls)
         continue;
      total += calls;
      if (len < sizeof(line) - 64)
         len += snprintf(line + len, sizeof(line) - len, "%s%s %.2f", len ? ", " : "", wink_vk_rpc_names[i], calls / (double)presents);
   }
   log_dbg("Vulkan waited for the main thread %.2f times a frame over %u presents (%s); %.2f submits and "
           "%.2f presents a frame queued without waiting\n", total / (double)presents, presents, len ? line : "none",
           __atomic_exchange_n(&wink_vk_async_submits, 0, __ATOMIC_RELAXED) / (double)presents,
           __atomic_exchange_n(&wink_vk_async_presents, 0, __ATOMIC_RELAXED) / (double)presents);
   log_dbg("Vulkan slept %.2f ms a frame in %.2f waits a frame for the GPU to finish a submit, over %u "
           "presents; %.2f submits a frame finished ahead of WebGPU reporting them done (WINK_VK_GPU_LAG)\n",
           __atomic_exchange_n(&wvk_worker_wait_ns, 0, __ATOMIC_RELAXED) / 1e6 / presents,
           __atomic_exchange_n(&wvk_worker_waits, 0, __ATOMIC_RELAXED) / (double)presents, presents,
           __atomic_exchange_n(&wvk_early_retires, 0, __ATOMIC_RELAXED) / (double)presents);
   wvk_census_line(line, sizeof(line), presents);
   log_dbg("Vulkan a frame, over %u presents: %s\n", presents, line);
   presents = 0;
}
#endif

WINK_EXPORT wink_vk_void_function
wink_vk_get_instance_proc_addr(void *instance, const char *name)
{
   PFN_vkVoidFunction actual = vk_icdGetInstanceProcAddr((VkInstance)instance, name);
#ifdef __EMSCRIPTEN_PTHREADS__
   if (wink.remote)
      actual = wink_vk_rpc_wrap(name, actual);
#endif
   return (wink_vk_void_function)actual;
}

struct wink_vk_surface_rpc {
   VkInstance instance;
   const char *selector;
   VkSurfaceKHR surface;
   VkResult result;
};

static void
wink_vk_surface_create_rpc(void *data)
{
   struct wink_vk_surface_rpc *a = data;
   a->result = wvk_create_canvas_surface(a->instance, a->selector, NULL, &a->surface);
}

WINK_EXPORT int
wink_vk_create_surface(void *instance, const char *selector, uint64_t *surface)
{
   struct wink_vk_surface_rpc a = { .instance = (VkInstance)instance, .selector = selector };
   wink_rpc(wink_vk_surface_create_rpc, &a);
   *surface = (uint64_t)a.surface;
   return a.result;
}
#else
/* Built without the Vulkan driver: there is none to find, so windowing
 * layers can ask without knowing how wink was built. */
WINK_EXPORT wink_vk_void_function
wink_vk_get_instance_proc_addr(void *instance, const char *name)
{
   return NULL;
}

WINK_EXPORT int
wink_vk_create_surface(void *instance, const char *selector, uint64_t *surface)
{
   *surface = 0;
   return -3; /* VK_ERROR_INITIALIZATION_FAILED */
}
#endif
