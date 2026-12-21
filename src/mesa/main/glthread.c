/*
 * Copyright © 2012 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

/** @file glthread.c
 *
 * Support functions for the glthread feature of Mesa.
 *
 * In multicore systems, many applications end up CPU-bound with about half
 * their time spent inside their rendering thread and half inside Mesa.  To
 * alleviate this, we put a shim layer in Mesa at the GL dispatch level that
 * quickly logs the GL commands to a buffer to be processed by a worker
 * thread.
 */

#include "main/mtypes.h"
#include <inttypes.h>
#include "main/glthread.h"
#include "main/glthread_marshal.h"
#include "main/hash.h"
#include "main/bufferobj.h"
#include "util/u_memory.h"
#include "main/image.h"
#include "main/glformats.h"
#include "dispatch.h"
#include "main/pixelstore.h"
#include "util/u_atomic.h"
#include "util/u_thread.h"
#include "util/u_cpu_detect.h"
#include "util/u_debug.h"
#include "util/thread_sched.h"
#include "util/log.h"
#include "util/os_time.h"
#include "main/syncobj.h"

#include "state_tracker/st_context.h"

static void
glthread_update_global_locking(struct gl_context *ctx)
{
   struct gl_shared_state *shared = ctx->Shared;

   /* Determine if we should lock the global mutexes. */
   simple_mtx_lock(&shared->Mutex);
   int64_t current_time = os_time_get_nano();

   /* We can only lock the mutexes after NoLockDuration nanoseconds have
    * passed since multiple contexts were active.
    */
   bool lock_mutexes = shared->GLThread.LastContextSwitchTime +
                       shared->GLThread.NoLockDuration < current_time;

   /* Check if multiple contexts are active (the last executing context is
    * different).
    */
   if (ctx != shared->GLThread.LastExecutingCtx) {
      if (lock_mutexes) {
         /* If we get here, we've been locking the global mutexes for a while
          * and now we are switching contexts. */
         if (shared->GLThread.LastContextSwitchTime +
             120 * ONE_SECOND_IN_NS < current_time) {
            /* If it's been more than 2 minutes of only one active context,
             * indicating that there was no other active context for a long
             * time, reset the no-lock time to its initial state of only 1
             * second. This is most likely an infrequent situation of
             * multi-context loading of game content and shaders.
             * (this is a heuristic)
             */
            shared->GLThread.NoLockDuration = ONE_SECOND_IN_NS;
         } else if (shared->GLThread.NoLockDuration < 32 * ONE_SECOND_IN_NS) {
            /* Double the no-lock duration if we are transitioning from only
             * one active context to multiple active contexts after a short
             * time, up to a maximum of 32 seconds, indicating that multiple
             * contexts are frequently executing. (this is a heuristic)
             */
            shared->GLThread.NoLockDuration *= 2;
         }

         lock_mutexes = false;
      }

      /* There are multiple active contexts. Update the last executing context
       * and the last context switch time. We only start locking global mutexes
       * after LastContextSwitchTime + NoLockDuration passes, so this
       * effectively resets the non-locking stopwatch to 0, so that multiple
       * contexts can execute simultaneously as long as they are not idle.
       */
      shared->GLThread.LastExecutingCtx = ctx;
      shared->GLThread.LastContextSwitchTime = current_time;
   }
   simple_mtx_unlock(&shared->Mutex);

   ctx->GLThread.LockGlobalMutexes = lock_mutexes;
}

static void
glthread_unmarshal_batch(void *job, void *gdata, int thread_index)
{
   struct glthread_batch *batch = (struct glthread_batch*)job;
   struct gl_context *ctx = batch->ctx;
   unsigned pos = 0;
   unsigned used = batch->used;
   uint64_t *buffer = batch->buffer;
   struct gl_shared_state *shared = ctx->Shared;

   /* Determine once every 64 batches whether shared mutexes should be locked.
    * We have to do this less frequently because os_time_get_nano() is very
    * expensive if the clock source is not TSC. See:
    *    https://gitlab.freedesktop.org/mesa/mesa/-/issues/8910
    */
   if (ctx->GLThread.GlobalLockUpdateBatchCounter++ % 64 == 0)
      glthread_update_global_locking(ctx);

#if MESA_GLTHREAD_REMOTE
   /* One executor thread serves every remote context, so the one current
    * there is not necessarily this batch's. */
   if (ctx->GLThread.remote)
      _mesa_glapi_set_context(ctx);
#endif

   /* Execute the GL calls. */
   _mesa_glapi_set_dispatch(ctx->Dispatch.Current);

   /* Here we lock the mutexes once globally if possible. If not, we just
    * fallback to the individual API calls doing it.
    */
   bool lock_mutexes = ctx->GLThread.LockGlobalMutexes;
   if (lock_mutexes) {
      _mesa_HashLockMutex(&shared->BufferObjects);
      ctx->BufferObjectsLocked = true;
      simple_mtx_lock(&shared->TexMutex);
      ctx->TexturesLocked = true;
   }

   while (pos < used) {
      const struct marshal_cmd_base *cmd =
         (const struct marshal_cmd_base *)&buffer[pos];

      pos += _mesa_unmarshal_dispatch[cmd->cmd_id](ctx, cmd);
   }

   if (lock_mutexes) {
      ctx->TexturesLocked = false;
      simple_mtx_unlock(&shared->TexMutex);
      ctx->BufferObjectsLocked = false;
      _mesa_HashUnlockMutex(&shared->BufferObjects);
   }

   assert(pos == used);
   batch->used = 0;

   unsigned batch_index = batch - ctx->GLThread.batches;
   _mesa_glthread_signal_call(&ctx->GLThread.LastProgramChangeBatch, batch_index);
   _mesa_glthread_signal_call(&ctx->GLThread.LastDListChangeBatchIndex, batch_index);

   p_atomic_inc(&ctx->GLThread.stats.num_batches);
}

static void
glthread_apply_thread_sched_policy(struct gl_context *ctx, bool initialization)
{
   struct glthread_state *glthread = &ctx->GLThread;

   if (!glthread->thread_sched_enabled)
      return;

   /* Apply our thread scheduling policy for better multithreading
    * performance.
    */
   if (initialization || ++glthread->pin_thread_counter % 128 == 0) {
      int cpu = util_get_current_cpu();

      if (cpu >= 0 &&
          util_thread_sched_apply_policy(glthread->queue.threads[0],
                                         UTIL_THREAD_GLTHREAD, cpu,
                                         &glthread->thread_sched_state)) {
         /* If it's successful, apply the policy to the driver threads too. */
         ctx->pipe->set_context_param(ctx->pipe,
                                      PIPE_CONTEXT_PARAM_UPDATE_THREAD_SCHEDULING,
                                      cpu);
      }
   }
}

static void
glthread_thread_initialization(void *job, void *gdata, int thread_index)
{
   struct gl_context *ctx = (struct gl_context*)job;

   st_set_background_context(ctx, &ctx->GLThread.stats);
   _mesa_glapi_set_context(ctx);
}

static void
_mesa_glthread_init_dispatch(struct gl_context *ctx,
                             struct _glapi_table *table)
{
   _mesa_glthread_init_dispatch0(ctx, table);
   _mesa_glthread_init_dispatch1(ctx, table);
   _mesa_glthread_init_dispatch2(ctx, table);
   _mesa_glthread_init_dispatch3(ctx, table);
   _mesa_glthread_init_dispatch4(ctx, table);
   _mesa_glthread_init_dispatch5(ctx, table);
   _mesa_glthread_init_dispatch6(ctx, table);
   _mesa_glthread_init_dispatch7(ctx, table);
}

static void glthread_init_state(struct gl_context *ctx);

void
_mesa_glthread_init(struct gl_context *ctx)
{
   struct pipe_screen *screen = ctx->screen;
   struct glthread_state *glthread = &ctx->GLThread;
   assert(!glthread->enabled);

   if (!screen->caps.map_unsynchronized_thread_safe ||
       !screen->caps.allow_mapped_buffers_during_execution)
      return;

   if (!util_queue_init(&glthread->queue, "gl", MARSHAL_MAX_BATCHES - 2,
                        1, 0, NULL)) {
      return;
   }

   glthread_init_state(ctx);
   if (!util_queue_is_initialized(&glthread->queue))
      return;

   /* Execute the thread initialization function in the thread. */
   struct util_queue_fence fence;
   util_queue_fence_init(&fence);
   util_queue_add_job(&glthread->queue, ctx, &fence,
                      glthread_thread_initialization, NULL, 0);
   util_queue_fence_wait(&fence);
   util_queue_fence_destroy(&fence);

   glthread->thread_sched_enabled = ctx->pipe->set_context_param &&
                                    util_thread_scheduler_enabled();
   util_thread_scheduler_init_state(&glthread->thread_sched_state);
   glthread_apply_thread_sched_policy(ctx, true);
}

#if MESA_GLTHREAD_REMOTE
bool
_mesa_glthread_init_remote(struct gl_context *ctx, util_queue_kick_func kick,
                           void *kick_data)
{
   struct glthread_state *glthread = &ctx->GLThread;
   assert(!glthread->enabled);

   /* WINK_GLTHREAD_BATCHES: how many of the MARSHAL_MAX_BATCHES batches the
    * application thread may have in flight, so the queue depth can be A/B'd
    * within one binary (R479). Clamped to [4, MARSHAL_MAX_BATCHES]. */
   const int64_t batches = CLAMP(debug_get_num_option("WINK_GLTHREAD_BATCHES",
                                                      MARSHAL_MAX_BATCHES),
                                 4, MARSHAL_MAX_BATCHES);

   /* No map_unsynchronized_thread_safe requirement: nothing is mapped on the
    * application thread, because a remote context never uploads. */
   if (!util_queue_init_external(&glthread->queue, "gl",
                                 (unsigned)batches - 2, 0, NULL,
                                 kick, kick_data))
      return false;

   glthread->remote = true;
   glthread->driver_thread = thrd_current();
   /* WINK_LOCAL_GETERROR: whatever ran before glthread may have left an
    * error, so the first GetError asks. */
   glthread->cmd_seq = 1;
   glthread_init_state(ctx);
   if (!util_queue_is_initialized(&glthread->queue)) {
      glthread->remote = false;
      return false;
   }

   /* This is the driver thread. */
   glthread_thread_initialization(ctx, NULL, 0);
   glthread->thread_sched_enabled = false;
   return true;
}
#endif

static void
glthread_init_state(struct gl_context *ctx)
{
   struct glthread_state *glthread = &ctx->GLThread;

   _mesa_InitHashTable(&glthread->VAOs);
   _mesa_glthread_reset_vao(&glthread->DefaultVAO);
   glthread->CurrentVAO = &glthread->DefaultVAO;
   /* GL's initial fog state. */
   glthread->Fog = (struct glthread_fog){
      .known = true, .enabled = false, .mode = GL_EXP,
      .start = 0.0f, .end = 1.0f, .density = 1.0f,
   };
   glthread->DepthFunc = GL_LESS;
   glthread->DepthMask = true;

   ctx->MarshalExec = _mesa_alloc_dispatch_table(true);
   if (!ctx->MarshalExec) {
      _mesa_DeinitHashTable(&glthread->VAOs, NULL, NULL);
      util_queue_destroy(&glthread->queue);
      memset(&glthread->queue, 0, sizeof(glthread->queue));
      return;
   }

   _mesa_glthread_init_dispatch(ctx, ctx->MarshalExec);
   _mesa_init_pixelstore_attrib(ctx, &glthread->Unpack);

   for (unsigned i = 0; i < MARSHAL_MAX_BATCHES; i++) {
      glthread->batches[i].ctx = ctx;
      util_queue_fence_init(&glthread->batches[i].fence);
   }
   glthread->next_batch = &glthread->batches[glthread->next];
   glthread->used = 0;
   glthread->stats.queue = &glthread->queue;

   _mesa_glthread_init_call_fence(&glthread->LastProgramChangeBatch);
   _mesa_glthread_init_call_fence(&glthread->LastDListChangeBatchIndex);

   _mesa_glthread_enable(ctx);
}

static void
free_vao(void *data, UNUSED void *userData)
{
   free(data);
}

static void glthread_disable(struct gl_context *ctx);
#if MESA_GLTHREAD_REMOTE
static void glthread_names_free(struct glthread_state *glthread);
#endif

void
_mesa_glthread_destroy(struct gl_context *ctx)
{
   struct glthread_state *glthread = &ctx->GLThread;

   glthread_disable(ctx);

   if (util_queue_is_initialized(&glthread->queue)) {
      util_queue_destroy(&glthread->queue);
#if MESA_GLTHREAD_REMOTE
      glthread_names_free(glthread);
#endif

      for (unsigned i = 0; i < MARSHAL_MAX_BATCHES; i++)
         util_queue_fence_destroy(&glthread->batches[i].fence);

      _mesa_DeinitHashTable(&glthread->VAOs, free_vao, NULL);
      _mesa_glthread_release_upload_buffer(ctx, false);
   }
}

void _mesa_glthread_enable(struct gl_context *ctx)
{
   if (ctx->GLThread.enabled ||
       ctx->Dispatch.Current == ctx->Dispatch.ContextLost ||
       (ctx->GLThread.DebugOutputSynchronous && !GLTHREAD_IS_REMOTE(ctx)))
      return;

   ctx->GLThread.enabled = true;
   ctx->GLApi = ctx->MarshalExec;

   /* glthread takes over all thread scheduling. */
   ctx->st->thread_scheduler_disabled = true;

   /* Update the dispatch only if the dispatch is current. */
   if (_mesa_get_dispatch(ctx) == ctx->Dispatch.Current) {
       _mesa_set_dispatch(ctx, ctx->GLApi);
   }
}

void _mesa_glthread_disable(struct gl_context *ctx)
{
   /* A remote context cannot run without glthread: turning it off would put
    * the application thread on the direct dispatch, calling a driver that
    * only works on the executor. Context loss is handled by the lost
    * dispatch on the driver side, and synchronous debug output is simply not
    * synchronous. */
   if (GLTHREAD_IS_REMOTE(ctx))
      return;
   glthread_disable(ctx);
}

static void glthread_disable(struct gl_context *ctx)
{
   if (!ctx->GLThread.enabled)
      return;

   _mesa_glthread_finish(ctx);

   ctx->GLThread.enabled = false;
   ctx->GLApi = ctx->Dispatch.Current;

   /* Re-enable thread scheduling in st/mesa when glthread is disabled. */
   if (ctx->pipe->set_context_param && util_thread_scheduler_enabled())
      ctx->st->thread_scheduler_disabled = false;

   /* Update the dispatch only if the dispatch is current. */
   if (_mesa_get_dispatch(ctx) == ctx->MarshalExec) {
       _mesa_set_dispatch(ctx, ctx->GLApi);
   }

   /* Unbind VBOs in all VAOs that glthread bound for non-VBO vertex uploads
    * to restore original states.
    */
   if (!_mesa_is_desktop_gl_core(ctx))
      _mesa_glthread_unbind_uploaded_vbos(ctx);
}

static void
glthread_finalize_batch(struct glthread_state *glthread,
                        unsigned *num_items_counter)
{
   struct glthread_batch *next = glthread->next_batch;

   /* Mark the end of the batch, but don't increment "used". */
   struct marshal_cmd_base *last =
      (struct marshal_cmd_base *)&next->buffer[glthread->used];
   last->cmd_id = NUM_DISPATCH_CMD;

   p_atomic_add(num_items_counter, glthread->used);
   next->used = glthread->used;
   glthread->used = 0;

   glthread->LastCallList = NULL;
   glthread->LastBindBuffer1 = NULL;
   glthread->LastBindBuffer2 = NULL;
}

void
_mesa_glthread_flush_batch(struct gl_context *ctx)
{
   struct glthread_state *glthread = &ctx->GLThread;
   if (!glthread->enabled)
      return;

   if (ctx->Dispatch.Current == ctx->Dispatch.ContextLost &&
       !GLTHREAD_IS_REMOTE(ctx)) {
      _mesa_glthread_disable(ctx);
      return;
   }

   if (!glthread->used)
      return; /* the batch is empty */

   glthread_apply_thread_sched_policy(ctx, false);
   glthread_finalize_batch(glthread, &glthread->stats.num_offloaded_items);

   struct glthread_batch *next = glthread->next_batch;

   util_queue_add_job(&glthread->queue, next, &next->fence,
                      glthread_unmarshal_batch, NULL, 0);
   glthread->last = glthread->next;
   glthread->next = (glthread->next + 1) % MARSHAL_MAX_BATCHES;
   glthread->next_batch = &glthread->batches[glthread->next];
}

#if MESA_GLTHREAD_REMOTE
static void glthread_remote_note_wait(struct glthread_state *glthread,
                                      int64_t since);
#endif

/**
 * Waits for all pending batches have been unmarshaled.
 *
 * This can be used by the main thread to synchronize access to the context,
 * since the worker thread will be idle after this.
 */
void
_mesa_glthread_finish(struct gl_context *ctx)
{
   struct glthread_state *glthread = &ctx->GLThread;
   if (!glthread->enabled)
      return;

#if MESA_GLTHREAD_REMOTE
   if (glthread->remote) {
      /* Inside one of this context's own jobs: what is queued behind it must
       * not run first, and nothing else would run it. */
      if (util_queue_is_external_executor(&glthread->queue))
         return;
      /* Elsewhere on the driver thread -- the embedder making the context
       * current, say. The application thread flushed before asking for that
       * and is waiting, so what is queued can run here and now; waiting for
       * it would wait for this very thread. */
      if (u_thread_is_self(glthread->driver_thread)) {
         util_queue_run_external(&glthread->queue);
         return;
      }
      /* The application thread: never execute here (the partial batch below
       * would call the driver on the wrong thread); submit and wait. */
      const int64_t since = os_time_get_nano();
      _mesa_glthread_flush_batch(ctx);
      struct glthread_batch *last = &glthread->batches[glthread->last];
      if (!util_queue_fence_is_signalled(&last->fence)) {
         util_queue_fence_wait(&last->fence);
         p_atomic_inc(&glthread->stats.num_syncs);
         glthread_remote_note_wait(glthread, since);
      }
      glthread->sync_why = NULL;
      return;
   }
#endif

   /* If this is called from the worker thread, then we've hit a path that
    * might be called from either the main thread or the worker (such as some
    * dri interface entrypoints), in which case we don't need to actually
    * synchronize against ourself.
    */
   if (u_thread_is_self(glthread->queue.threads[0]))
      return;

   struct glthread_batch *last = &glthread->batches[glthread->last];
   struct glthread_batch *next = glthread->next_batch;
   bool synced = false;

   if (!util_queue_fence_is_signalled(&last->fence)) {
      util_queue_fence_wait(&last->fence);
      synced = true;
   }

   glthread_apply_thread_sched_policy(ctx, false);

   if (glthread->used) {
      glthread_finalize_batch(glthread, &glthread->stats.num_direct_items);

      /* Since glthread_unmarshal_batch changes the dispatch to direct,
       * restore it after it's done.
       */
      struct _glapi_table *dispatch = GET_DISPATCH();
      glthread_unmarshal_batch(next, NULL, 0);
      _mesa_glapi_set_dispatch(dispatch);

      /* It's not a sync because we don't enqueue partial batches, but
       * it would be a sync if we did. So count it anyway.
       */
      synced = true;
   }

   if (synced)
      p_atomic_inc(&glthread->stats.num_syncs);
}

#if MESA_GLTHREAD_REMOTE
struct glthread_call {
   struct gl_context *ctx;
   void (*fn)(struct gl_context *ctx, void *data);
   void *data;
};

static void
glthread_call_execute(void *job, void *gdata, int thread_index)
{
   struct glthread_call *call = job;
   _mesa_glapi_set_context(call->ctx);
   _mesa_glapi_set_dispatch(call->ctx->Dispatch.Current);
   call->fn(call->ctx, call->data);
}

static void
glthread_call_free(void *job, void *gdata, int thread_index)
{
   free(job);
}

/* Why the application thread of a remote context waited: see
 * _mesa_glthread_remote_census. Keyed by the name's address, which is a
 * string literal at every caller. Written only on application threads, and a
 * census of the order of magnitude needs no lock. */
#define GLTHREAD_REMOTE_REASONS 64
static struct {
   const char *why;
   uint64_t count;
   uint64_t ns;   /* from the flush to the answer, summed */
} glthread_remote_reasons[GLTHREAD_REMOTE_REASONS];
uint64_t _mesa_glthread_remote_copies;
uint32_t _mesa_glthread_remote_unmatched;
uint64_t _mesa_glthread_remote_uploads, _mesa_glthread_remote_upload_bytes;

const char *
_mesa_glthread_remote_pname_name(const char *func, unsigned pname)
{
   static struct { const char *func; unsigned pname; char name[40]; } names[32];
   static unsigned used;
   for (unsigned i = 0; i < used; ++i)
      if (names[i].func == func && names[i].pname == pname)
         return names[i].name;
   if (used == ARRAY_SIZE(names))
      return func;
   names[used].func = func;
   names[used].pname = pname;
   snprintf(names[used].name, sizeof(names[used].name), "%s 0x%04x", func, pname);
   return names[used++].name;
}

static void
glthread_remote_note_wait(struct glthread_state *glthread, int64_t since)
{
   const char *why = glthread->sync_why ? glthread->sync_why : "(unnamed)";
   const int64_t ns = os_time_get_nano() - since;
   glthread->sync_why = NULL;
   for (unsigned i = 0; i < GLTHREAD_REMOTE_REASONS; ++i) {
      if (!glthread_remote_reasons[i].why)
         glthread_remote_reasons[i].why = why;
      if (glthread_remote_reasons[i].why == why) {
         glthread_remote_reasons[i].count++;
         glthread_remote_reasons[i].ns += ns > 0 ? (uint64_t)ns : 0;
         return;
      }
   }
}

void
_mesa_glthread_remote_census(char *out, size_t len, unsigned frames,
                             uint64_t *waits, uint64_t *copies)
{
   uint64_t total = 0;
   size_t used = 0;
   if (len)
      out[0] = 0;
   for (unsigned pass = 0; pass < 2; ++pass) {
      /* The largest first: a selection pass per entry over a short table. */
      bool taken[GLTHREAD_REMOTE_REASONS] = {false};
      for (unsigned n = 0; n < GLTHREAD_REMOTE_REASONS; ++n) {
         int best = -1;
         for (unsigned i = 0; i < GLTHREAD_REMOTE_REASONS; ++i)
            if (glthread_remote_reasons[i].why && !taken[i] &&
                glthread_remote_reasons[i].count &&
                (best < 0 ||
                 glthread_remote_reasons[i].count > glthread_remote_reasons[best].count))
               best = (int)i;
         if (best < 0)
            break;
         taken[best] = true;
         if (pass == 0) {
            total += glthread_remote_reasons[best].count;
         } else if (used + 48 < len) {
            int w = snprintf(out + used, len - used, "%s%s %.2f, %.2f ms",
                             used ? "; " : "", glthread_remote_reasons[best].why,
                             (double)glthread_remote_reasons[best].count / frames,
                             glthread_remote_reasons[best].ns / 1e6 / frames);
            if (w > 0)
               used += (size_t)w;
         }
      }
   }
   for (unsigned i = 0; i < GLTHREAD_REMOTE_REASONS; ++i) {
      glthread_remote_reasons[i].count = 0;
      glthread_remote_reasons[i].ns = 0;
   }
   *waits = total;
   *copies = _mesa_glthread_remote_copies;
   _mesa_glthread_remote_copies = 0;
}

/* glTexImage2D / glTexSubImage2D from client memory, in a remote context:
 * the driver thread reads the pixels, which the application may rewrite the
 * moment the call returns, so the generated path waits. Minecraft uploads its
 * animated sprites and its lightmap this way, ~10 a frame. The bytes the
 * driver will read -- the span the unpack state addresses, which glthread
 * tracks -- are copied up to 16 MiB, and the call runs on the driver thread
 * with its pixel pointer moved into the copy by the same distance, under the
 * same unpack state, since everything before it has run there. A NULL
 * TexImage2D reads nothing and needs no copy. MESA_GLTHREAD_REMOTE_COPY=0
 * waits, as for client arrays. */
struct glthread_remote_image {
   bool sub;
   GLenum target, format, type;
   GLint level, a, b, internalformat, border;
   GLsizei width, height;
   const GLvoid *pixels;
   /* the copied span follows */
};

static void
glthread_remote_image_run(struct gl_context *ctx, void *p)
{
   struct glthread_remote_image *im = p;
   if (im->sub)
      CALL_TexSubImage2D(ctx->Dispatch.Current,
                         (im->target, im->level, im->a, im->b, im->width,
                          im->height, im->format, im->type, im->pixels));
   else
      CALL_TexImage2D(ctx->Dispatch.Current,
                      (im->target, im->level, im->internalformat, im->width,
                       im->height, im->border, im->format, im->type,
                       im->pixels));
   free(im);
}

static bool
glthread_remote_image(struct gl_context *ctx, struct glthread_remote_image *args)
{
   static int on = -1;
   if (on < 0) {
      const char *v = getenv("MESA_GLTHREAD_REMOTE_COPY");
      on = !(v && *v == '0');
   }
   if (!on || args->width < 0 || args->height < 0)
      return false;
   const GLubyte *first = NULL;
   size_t span = 0;
   if (args->pixels && args->width && args->height) {
      const struct gl_pixelstore_attrib *unpack = &ctx->GLThread.Unpack;
      const GLint bpp = _mesa_bytes_per_pixel(args->format, args->type);
      if (bpp <= 0)
         return false;
      first = _mesa_image_address2d(unpack, args->pixels, args->width,
                                    args->height, args->format, args->type,
                                    0, 0);
      const GLubyte *last =
         _mesa_image_address2d(unpack, args->pixels, args->width,
                               args->height, args->format, args->type,
                               args->height - 1, 0);
      if (!first || !last || last < first)
         return false;
      span = (size_t)(last - first) + (size_t)args->width * (size_t)bpp;
      if (span > (16u << 20))
         return false;
   }
   struct glthread_remote_image *im = malloc(sizeof(*im) + span);
   if (!im)
      return false;
   *im = *args;
   if (span) {
      uint8_t *copy = (uint8_t *)(im + 1);
      memcpy(copy, first, span);
      im->pixels = (const GLvoid *)((uintptr_t)args->pixels - (uintptr_t)first +
                                    (uintptr_t)copy);
      _mesa_glthread_remote_uploads++;
      _mesa_glthread_remote_upload_bytes += span;
   }
   _mesa_glthread_call_async(ctx, glthread_remote_image_run, im, NULL);
   return true;
}

bool
_mesa_glthread_remote_TexImage2D(struct gl_context *ctx, GLenum target,
                                 GLint level, GLint internalformat,
                                 GLsizei width, GLsizei height, GLint border,
                                 GLenum format, GLenum type,
                                 const GLvoid *pixels)
{
   struct glthread_remote_image args = {
      .sub = false, .target = target, .format = format, .type = type,
      .level = level, .internalformat = internalformat, .border = border,
      .width = width, .height = height, .pixels = pixels,
   };
   return glthread_remote_image(ctx, &args);
}

bool
_mesa_glthread_remote_TexSubImage2D(struct gl_context *ctx, GLenum target,
                                    GLint level, GLint xoffset, GLint yoffset,
                                    GLsizei width, GLsizei height,
                                    GLenum format, GLenum type,
                                    const GLvoid *pixels)
{
   struct glthread_remote_image args = {
      .sub = true, .target = target, .format = format, .type = type,
      .level = level, .a = xoffset, .b = yoffset,
      .width = width, .height = height, .pixels = pixels,
   };
   return glthread_remote_image(ctx, &args);
}

void
_mesa_glthread_call(struct gl_context *ctx,
                    void (*fn)(struct gl_context *ctx, void *data),
                    void *data)
{
   struct glthread_state *glthread = &ctx->GLThread;

   glthread->cmd_seq++;   /* WINK_LOCAL_GETERROR: it may raise an error */
   if (u_thread_is_self(glthread->driver_thread)) {
      _mesa_glthread_finish(ctx);
      struct _glapi_table *dispatch = GET_DISPATCH();
      _mesa_glapi_set_dispatch(ctx->Dispatch.Current);
      fn(ctx, data);
      _mesa_glapi_set_dispatch(dispatch);
      return;
   }

   struct glthread_call call = { ctx, fn, data };
   struct util_queue_fence fence;
   util_queue_fence_init(&fence);
   const int64_t since = os_time_get_nano();
   _mesa_glthread_flush_batch(ctx);
   util_queue_add_job(&glthread->queue, &call, &fence, glthread_call_execute,
                      NULL, 0);
   util_queue_fence_wait(&fence);
   util_queue_fence_destroy(&fence);
   p_atomic_inc(&glthread->stats.num_syncs);
   glthread_remote_note_wait(glthread, since);
}

void
_mesa_glthread_call_async(struct gl_context *ctx,
                          void (*fn)(struct gl_context *ctx, void *data),
                          void *data, struct util_queue_fence *fence)
{
   struct glthread_call *call = malloc(sizeof(*call));
   ctx->GLThread.cmd_seq++;   /* WINK_LOCAL_GETERROR */
   call->ctx = ctx;
   call->fn = fn;
   call->data = data;
   _mesa_glthread_flush_batch(ctx);
   util_queue_add_job(&ctx->GLThread.queue, call, fence, glthread_call_execute,
                      glthread_call_free, 0);
}

/* WINK_ASYNC_FENCE (default on; "0" is the A/B): glFenceSync and
 * glClientWaitSync on a remote context's application thread, without waiting
 * for the driver thread to run everything queued.
 *
 * Both return a value, so glthread marshals them synchronously, and in remote
 * mode each was a round trip: the application thread stopped until the main
 * thread had executed the whole queue. Minecraft 26.2 calls the pair once a
 * frame (GlCommandEncoder.submit pacing its staging memory, MAX_SUBMITS_IN_FLIGHT
 * = 2), so the render thread and the main thread took turns: ~3.2 ms of a
 * 14 ms frame (findings 2026-11-15, "wink on 26.2").
 *
 * FenceSync makes the sync object here and queues only its flush (which
 * submits) to the driver thread, with a fence of its own; ClientWaitSync
 * answers from that fence: signalled -> ALREADY_SIGNALED, timeout 0 ->
 * TIMEOUT_EXPIRED, else wait for that job alone -> CONDITION_SATISFIED or
 * TIMEOUT_EXPIRED. "Signalled" means the driver thread has executed everything
 * before the fence and submitted it -- what the synchronous path answered too:
 * gex_wgpu returns no driver fence, so a flushed fence was always signalled.
 * Anything this does not take (another condition, flags, a sync object made
 * the synchronous way, an invalid name) goes the synchronous way and gets its
 * error there. */
uint64_t _mesa_glthread_remote_fences[3];

static bool
glthread_async_fence(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_ASYNC_FENCE", true);
   return enabled;
}

static void
glthread_fence_flush_run(struct gl_context *ctx, void *data)
{
   _mesa_fence_sync_flush(ctx, data);
}

static void
glthread_unref_sync_run(struct gl_context *ctx, void *data)
{
   _mesa_unref_sync_object(ctx, data, 1);
}

/* Drops the reference ClientWaitSync took. Deleting the object calls into the
 * driver, so if this would be the last reference (a DeleteSync ran on the driver
 * thread meanwhile), the drop goes there. */
static void
glthread_unref_sync(struct gl_context *ctx, struct gl_sync_object *obj)
{
   simple_mtx_lock(&ctx->Shared->Mutex);
   if (obj->RefCount > 1) {
      obj->RefCount--;
      simple_mtx_unlock(&ctx->Shared->Mutex);
      return;
   }
   simple_mtx_unlock(&ctx->Shared->Mutex);
   _mesa_glthread_call_async(ctx, glthread_unref_sync_run, obj, NULL);
}

GLsync
_mesa_glthread_remote_FenceSync(struct gl_context *ctx, GLenum condition,
                                GLbitfield flags)
{
   if (condition != GL_SYNC_GPU_COMMANDS_COMPLETE || flags != 0 ||
       !glthread_async_fence())
      return NULL;

   struct gl_sync_object *obj = _mesa_new_remote_sync(ctx, condition, flags);
   if (!obj)
      return NULL;

   /* Queued BEFORE the object is visible: queueing resets its fence, so no
    * thread can find it signalled before the flush has run. */
   _mesa_glthread_call_async(ctx, glthread_fence_flush_run, obj,
                             &obj->remote_done);
   _mesa_publish_sync(ctx, obj);
   return (GLsync)obj;
}

bool
_mesa_glthread_remote_ClientWaitSync(struct gl_context *ctx, GLsync sync,
                                     GLbitfield flags, GLuint64 timeout,
                                     GLenum *ret)
{
   if ((flags & ~GL_SYNC_FLUSH_COMMANDS_BIT) || !glthread_async_fence())
      return false;

   struct gl_sync_object *obj = _mesa_get_and_ref_sync(ctx, sync, true);
   if (!obj)
      return false;
   if (!obj->remote) {
      glthread_unref_sync(ctx, obj);
      return false;
   }

   /* The flush was queued with the batch before it (call_async flushes), so
    * GL_SYNC_FLUSH_COMMANDS_BIT has nothing left to do. */
   if (util_queue_fence_is_signalled(&obj->remote_done)) {
      *ret = GL_ALREADY_SIGNALED;
      _mesa_glthread_remote_fences[0]++;
   } else if (timeout == 0) {
      *ret = GL_TIMEOUT_EXPIRED;
      _mesa_glthread_remote_fences[2]++;
   } else {
      bool done = true;
      if (timeout == GL_TIMEOUT_IGNORED)
         util_queue_fence_wait(&obj->remote_done);
      else
         done = util_queue_fence_wait_timeout(&obj->remote_done,
                                              os_time_get_absolute_timeout(timeout));
      *ret = done ? GL_CONDITION_SATISFIED : GL_TIMEOUT_EXPIRED;
      _mesa_glthread_remote_fences[done ? 1 : 2]++;
   }

   glthread_unref_sync(ctx, obj);
   return true;
}

/* WINK_LOCAL_GETERROR and WINK_ASYNC_BUFFERS (both default on; "0" is the
 * A/B): glGetError, glCreateBuffers and glBufferStorage / glNamedBufferStorage
 * on a remote context's application thread, without a round trip.
 *
 * Each returns a value or reads client memory of no stated size, so glthread
 * marshals them synchronously, and in remote mode each made the application
 * thread wait until the driver thread had executed everything queued.
 * Minecraft 26.3's renderpearl brackets every buffer it makes with
 * clearGlErrors (GetError until NO_ERROR), CreateBuffers, NamedBufferStorage
 * and GetError, and clears errors before every map: ~19 round trips a frame,
 * ~17 of them these four (2026-12-08).
 *
 * CreateBuffers hands out names glGenBuffers reserved on the driver thread
 * (WINK_ASYNC_NAMES), and queues their objects' creation: what glCreateBuffers
 * does with names it finds itself (_mesa_create_reserved_buffers). Until then
 * a reserved name is a glGenBuffers name the application never saw: IsBuffer
 * is false for it and nothing else can bind it. BufferStorage is queued, its
 * data copied when there is any.
 *
 * GetError is answered GL_NO_ERROR here when every command queued since the
 * driver thread last answered it is one known to raise no error: a
 * CreateBuffers or a name refill from here, or a BufferStorage validated here
 * as bufferobj.c's validate_buffer_storage would (a name CreateBuffers just
 * made, the core flags in a valid combination, at most 64 MiB). The error
 * slot is one value that only GetError clears (_mesa_GetError), so that answer
 * is the driver thread's own. Anything else, and every GetError inside
 * Begin/End, asks the driver thread. What this does not foresee is an
 * allocation failing there (GL_OUT_OF_MEMORY): gex_wgpu_resource_create
 * refuses no buffer the device takes, 256 MiB at least, but its calloc and
 * WebGPU's buffer can fail. */
uint64_t _mesa_glthread_remote_answers[9];

static bool
glthread_local_geterror(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_LOCAL_GETERROR", true);
   return enabled;
}

static bool
glthread_async_buffers(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_ASYNC_BUFFERS", true);
   return enabled;
}

/* WINK_GETERROR_NOWAIT: a GetError that the rule above cannot answer is
 * answered GL_NO_ERROR anyway, and a job queued in its place takes the error
 * slot on the driver thread at the same point in the stream, logging what it
 * finds. That changes GL: an error raised by a draw is printed instead of
 * returned. It is exact for a caller that clears errors (renderpearl's
 * clearGlErrors, which asked main ~1.1 times a frame on 263n and waited
 * ~1 ms a frame for it, 2026-12-09; with Iris, 8 times and 4-11 ms), and
 * loses the error for a caller that checks one. The error callers check for
 * is GL_OUT_OF_MEMORY, so the first GetError after a big allocation still
 * asks. Off unless set to 1. */
static bool
glthread_geterror_nowait(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_GETERROR_NOWAIT", false);
   return enabled;
}

static void
glthread_geterror_run(struct gl_context *ctx, void *data)
{
   (void)data;
   const GLenum error = CALL_GetError(ctx->Dispatch.Current, ());
   if (error == GL_NO_ERROR)
      return;
   if (_mesa_glthread_remote_answers[8]++ < 8)
      mesa_log(MESA_LOG_WARN, "wink", "GL error 0x%x was raised before a GetError "
              "answered GL_NO_ERROR without waiting (WINK_GETERROR_NOWAIT)\n",
              error);
}

bool
_mesa_glthread_remote_GetError(struct gl_context *ctx, GLenum *ret)
{
   struct glthread_state *glthread = &ctx->GLThread;
   if (!glthread_local_geterror() || glthread->inside_begin_end)
      return false;
   if (glthread->cmd_seq - glthread->error_seq == glthread->error_safe) {
      *ret = GL_NO_ERROR;
      _mesa_glthread_remote_answers[0]++;
      return true;
   }
   if (glthread_geterror_nowait() && !glthread->big_alloc_queued) {
      _mesa_glthread_call_async(ctx, glthread_geterror_run, NULL, NULL);
      /* The slot is clear again once the job has run. */
      glthread->error_seq = glthread->cmd_seq;
      glthread->error_safe = 0;
      *ret = GL_NO_ERROR;
      _mesa_glthread_remote_answers[7]++;
      return true;
   }
   glthread->sync_why = "GetError";
   *ret = _mesa_glthread_call_GetError(ctx);
   /* Everything queued before it has run, and the slot is clear again. */
   glthread->error_seq = glthread->cmd_seq;
   glthread->error_safe = 0;
   glthread->big_alloc_queued = false;
   _mesa_glthread_remote_answers[1]++;
   return true;
}

static void
glthread_fresh_add(struct glthread_state *glthread, GLuint name)
{
   const unsigned cap = ARRAY_SIZE(glthread->fresh_names);
   if (glthread->fresh_count == cap) {
      /* The oldest is forgotten: its storage just stops being known safe. */
      memmove(glthread->fresh_names, glthread->fresh_names + 1,
              (cap - 1) * sizeof(GLuint));
      glthread->fresh_count--;
   }
   glthread->fresh_names[glthread->fresh_count++] = name;
}

static bool
glthread_fresh_take(struct glthread_state *glthread, GLuint name)
{
   for (unsigned i = 0; i < glthread->fresh_count; ++i) {
      if (glthread->fresh_names[i] == name) {
         glthread->fresh_names[i] = glthread->fresh_names[--glthread->fresh_count];
         return true;
      }
   }
   return false;
}

void
_mesa_glthread_remote_forget_buffers(struct gl_context *ctx, GLsizei n,
                                     const GLuint *names)
{
   struct glthread_state *glthread = &ctx->GLThread;
   _mesa_glthread_remote_forget_names(ctx, BITFIELD_BIT(GLTHREAD_GEN_BUFFERS),
                                      n, names);
   for (GLsizei i = 0; names && i < n; ++i) {
      glthread_fresh_take(glthread, names[i]);
      /* Its block went with the storage job: the driver owns it. */
      if (glthread->premap_name == names[i])
         glthread->premap_mem = NULL;
   }
}

/* WINK_ASYNC_NAMES (default on; "0" is the A/B): glGen* and glCreate* on a
 * remote context's application thread, without a round trip.
 *
 * They return names, so each waited until the driver thread had executed
 * everything queued: with Iris, glGenTextures five times a frame, 1-4 ms.
 * Names are reserved ahead instead, 32 of a kind at a time, and more asked for
 * without waiting when half are gone. A reserved glGen* name is one the
 * application never saw; a reserved glCreate* name has its object already, as
 * the driver's glCreate* made it.
 *
 * Outside the core profile an application may make up names of textures,
 * framebuffers and renderbuffers, and one of those could be a name reserved
 * here. So there each name given out is noted, and the first use of any other
 * ends the reserving of that kind: whatever was reserved is never given out.
 * That is one context's view, so contexts that share objects don't reserve. */
struct glthread_names {
   GLsizei n;
   enum glthread_name_kind kind;
   GLuint names[];
};

static bool
glthread_async_names(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_ASYNC_NAMES", true);
   return enabled;
}

static void
glthread_reserve_names_run(struct gl_context *ctx, void *data)
{
   struct glthread_names *r = data;
   struct _glapi_table *disp = ctx->Dispatch.Current;
   switch (r->kind) {
   case GLTHREAD_GEN_BUFFERS:
      CALL_GenBuffers(disp, (r->n, r->names));
      break;
   case GLTHREAD_GEN_TEXTURES:
      CALL_GenTextures(disp, (r->n, r->names));
      break;
   case GLTHREAD_GEN_VERTEX_ARRAYS:
      CALL_GenVertexArrays(disp, (r->n, r->names));
      break;
   case GLTHREAD_GEN_FRAMEBUFFERS:
      CALL_GenFramebuffers(disp, (r->n, r->names));
      break;
   case GLTHREAD_GEN_RENDERBUFFERS:
      CALL_GenRenderbuffers(disp, (r->n, r->names));
      break;
   case GLTHREAD_GEN_SAMPLERS:
      CALL_GenSamplers(disp, (r->n, r->names));
      break;
   case GLTHREAD_NEW_VERTEX_ARRAYS:
      CALL_CreateVertexArrays(disp, (r->n, r->names));
      break;
   case GLTHREAD_NEW_FRAMEBUFFERS:
      CALL_CreateFramebuffers(disp, (r->n, r->names));
      break;
   case GLTHREAD_NEW_SAMPLERS:
      CALL_CreateSamplers(disp, (r->n, r->names));
      break;
   case GLTHREAD_NEW_TEXTURES_2D:
      CALL_CreateTextures(disp, (GL_TEXTURE_2D, r->n, r->names));
      break;
   case GLTHREAD_NEW_TEXTURES_2D_ARRAY:
      CALL_CreateTextures(disp, (GL_TEXTURE_2D_ARRAY, r->n, r->names));
      break;
   case GLTHREAD_NEW_TEXTURES_3D:
      CALL_CreateTextures(disp, (GL_TEXTURE_3D, r->n, r->names));
      break;
   case GLTHREAD_NEW_TEXTURES_CUBE:
      CALL_CreateTextures(disp, (GL_TEXTURE_CUBE_MAP, r->n, r->names));
      break;
   case GLTHREAD_NAME_KINDS:
      break;
   }
}

static bool
glthread_names_ask(struct gl_context *ctx, enum glthread_name_kind kind)
{
   struct glthread_name_pool *pool = &ctx->GLThread.name_pools[kind];
   /* Zeros where the driver thread fails: a name GL never gives. */
   struct glthread_names *r =
      calloc(1, sizeof(*r) + GLTHREAD_NAME_REFILL * sizeof(GLuint));
   if (!r)
      return false;
   r->n = GLTHREAD_NAME_REFILL;
   r->kind = kind;
   util_queue_fence_init(&pool->refill_done);
   pool->refill = r;
   _mesa_glthread_call_async(ctx, glthread_reserve_names_run, r,
                             &pool->refill_done);
   ctx->GLThread.error_safe++;   /* n > 0 and a valid target raise none */
   return true;
}

/* The names asked for, if they are there. There is room: they are asked for
 * with at most half of the pool left. */
static void
glthread_names_collect(struct glthread_state *glthread,
                       struct glthread_name_pool *pool, bool wait)
{
   if (!pool->refill)
      return;
   if (!util_queue_fence_is_signalled(&pool->refill_done)) {
      if (!wait)
         return;
      const int64_t since = os_time_get_nano();
      glthread->sync_why = "reserved names";
      util_queue_fence_wait(&pool->refill_done);
      glthread_remote_note_wait(glthread, since);
   }
   util_queue_fence_destroy(&pool->refill_done);
   for (GLsizei i = 0; i < pool->refill->n; ++i)
      if (pool->refill->names[i])
         pool->names[pool->count++] = pool->refill->names[i];
   free(pool->refill);
   pool->refill = NULL;
}

static void
glthread_names_free(struct glthread_state *glthread)
{
   for (unsigned i = 0; i < GLTHREAD_NAME_KINDS; ++i) {
      struct glthread_name_pool *pool = &glthread->name_pools[i];
      if (pool->refill)
         util_queue_fence_destroy(&pool->refill_done);
      free(pool->refill);
      pool->refill = NULL;
      pool->count = 0;
   }
   for (unsigned i = 0; i < GLTHREAD_NAME_SPACES; ++i) {
      free(glthread->given_names[i].bits);
      glthread->given_names[i] = (struct glthread_given_names){0};
   }
}

static int
glthread_name_space(enum glthread_name_kind kind)
{
   switch (kind) {
   case GLTHREAD_GEN_TEXTURES:
   case GLTHREAD_NEW_TEXTURES_2D:
   case GLTHREAD_NEW_TEXTURES_2D_ARRAY:
   case GLTHREAD_NEW_TEXTURES_3D:
   case GLTHREAD_NEW_TEXTURES_CUBE:
      return GLTHREAD_TEXTURE_NAMES;
   case GLTHREAD_GEN_FRAMEBUFFERS:
   case GLTHREAD_NEW_FRAMEBUFFERS:
      return GLTHREAD_FRAMEBUFFER_NAMES;
   case GLTHREAD_GEN_RENDERBUFFERS:
      return GLTHREAD_RENDERBUFFER_NAMES;
   default:
      return -1;
   }
}

static void
glthread_names_made_up(struct glthread_given_names *given)
{
   given->made_up = true;
   free(given->bits);
   given->bits = NULL;
   given->words = 0;
}

void
_mesa_glthread_remote_given_names(struct gl_context *ctx,
                                  enum glthread_name_kind kind, GLsizei n,
                                  const GLuint *names)
{
   const int space = glthread_name_space(kind);
   if (ctx->API == API_OPENGL_CORE || space < 0 || !names)
      return;
   struct glthread_given_names *given = &ctx->GLThread.given_names[space];
   for (GLsizei i = 0; i < n && !given->made_up; ++i) {
      const unsigned word = names[i] / 32;
      if (word >= given->words) {
         /* The driver gives the lowest free names, so this stays small. */
         const unsigned words = MAX2(word + 1, MAX2(given->words * 2, 32));
         uint32_t *bits = names[i] < (1u << 24) ? realloc(given->bits, words * 4) : NULL;
         if (!bits) {
            glthread_names_made_up(given);
            return;
         }
         memset(bits + given->words, 0, (words - given->words) * 4);
         given->bits = bits;
         given->words = words;
      }
      given->bits[word] |= BITFIELD_BIT(names[i] % 32);
   }
}

void
_mesa_glthread_remote_use_name(struct gl_context *ctx,
                               enum glthread_name_space space, GLuint name)
{
   struct glthread_given_names *given = &ctx->GLThread.given_names[space];
   if (!name || given->made_up || ctx->API == API_OPENGL_CORE)
      return;
   if (name / 32 >= given->words ||
       !(given->bits[name / 32] & BITFIELD_BIT(name % 32)))
      glthread_names_made_up(given);
}

static bool
glthread_may_reserve(const struct gl_context *ctx, enum glthread_name_kind kind)
{
   const int space = glthread_name_space(kind);
   return ctx->API == API_OPENGL_CORE || space < 0 ||
          (!ctx->GLThread.given_names[space].made_up && !ctx->Shared->EverShared);
}

bool
_mesa_glthread_remote_names(struct gl_context *ctx,
                            enum glthread_name_kind kind, GLsizei n,
                            GLuint *names)
{
   struct glthread_state *glthread = &ctx->GLThread;
   struct glthread_name_pool *pool = &glthread->name_pools[kind];
   if (n <= 0 || n > GLTHREAD_NAME_REFILL || !names ||
       glthread->inside_begin_end ||
       u_thread_is_self(glthread->driver_thread) ||
       (kind != GLTHREAD_GEN_BUFFERS &&
        (!glthread_async_names() || !glthread_may_reserve(ctx, kind))))
      return false;
   glthread_names_collect(glthread, pool, false);
   if (pool->count < (unsigned)n) {
      if (!pool->refill && !glthread_names_ask(ctx, kind))
         return false;
      glthread_names_collect(glthread, pool, true);
      if (pool->count < (unsigned)n)
         return false;
   }
   /* The oldest first, so that names count up as an application's would. */
   memcpy(names, pool->names, n * sizeof(GLuint));
   pool->count -= n;
   memmove(pool->names, pool->names + n, pool->count * sizeof(GLuint));
   if (pool->count <= GLTHREAD_NAME_REFILL / 2 && !pool->refill)
      glthread_names_ask(ctx, kind);
   _mesa_glthread_remote_given_names(ctx, kind, n, names);
   return true;
}

bool
_mesa_glthread_remote_CreateTextures(struct gl_context *ctx, GLenum target,
                                     GLsizei n, GLuint *names)
{
   enum glthread_name_kind kind;
   switch (target) {
   case GL_TEXTURE_2D:       kind = GLTHREAD_NEW_TEXTURES_2D; break;
   case GL_TEXTURE_2D_ARRAY: kind = GLTHREAD_NEW_TEXTURES_2D_ARRAY; break;
   case GL_TEXTURE_3D:       kind = GLTHREAD_NEW_TEXTURES_3D; break;
   case GL_TEXTURE_CUBE_MAP: kind = GLTHREAD_NEW_TEXTURES_CUBE; break;
   default:                  return false;
   }
   return _mesa_glthread_remote_names(ctx, kind, n, names);
}

/* A reserved name deleted before it was handed out is free again on the
 * driver thread, which may give it out once more. */
void
_mesa_glthread_remote_forget_names(struct gl_context *ctx, uint32_t kinds,
                                   GLsizei n, const GLuint *names)
{
   struct glthread_state *glthread = &ctx->GLThread;
   if (!names || n <= 0)
      return;
   const int space = glthread_name_space(ffs(kinds) - 1);
   if (space >= 0) {
      struct glthread_given_names *given = &glthread->given_names[space];
      for (GLsizei i = 0; i < n; ++i)
         if (names[i] / 32 < given->words)
            given->bits[names[i] / 32] &= ~BITFIELD_BIT(names[i] % 32);
   }
   u_foreach_bit(kind, kinds) {
      struct glthread_name_pool *pool = &glthread->name_pools[kind];
      glthread_names_collect(glthread, pool, false);
      for (GLsizei i = 0; i < n && pool->count; ++i) {
         for (unsigned j = 0; j < pool->count; ++j) {
            if (pool->names[j] == names[i]) {
               pool->names[j] = pool->names[--pool->count];
               break;
            }
         }
      }
   }
}

static void
glthread_create_buffers_run(struct gl_context *ctx, void *data)
{
   _mesa_create_reserved_buffers(ctx, ((struct glthread_names *)data)->n,
                                 ((struct glthread_names *)data)->names);
   free(data);
}

bool
_mesa_glthread_remote_CreateBuffers(struct gl_context *ctx, GLsizei n,
                                    GLuint *buffers)
{
   struct glthread_state *glthread = &ctx->GLThread;
   if (!glthread_async_buffers() ||
       !_mesa_glthread_remote_names(ctx, GLTHREAD_GEN_BUFFERS, n, buffers))
      return false;
   struct glthread_names *c = malloc(sizeof(*c) + n * sizeof(GLuint));
   if (!c)
      return false;
   c->n = n;
   memcpy(c->names, buffers, n * sizeof(GLuint));
   for (GLsizei i = 0; i < n; ++i)
      glthread_fresh_add(glthread, buffers[i]);
   _mesa_glthread_call_async(ctx, glthread_create_buffers_run, c, NULL);
   glthread->error_safe++;
   _mesa_glthread_remote_answers[2]++;
   return true;
}

/* Memory GL is likely to be out of only for something big: past 64 MiB, at
 * four bytes a texel. */
#define GLTHREAD_BIG_ALLOC (64ll << 20)

void
_mesa_glthread_remote_note_buffer(struct gl_context *ctx, int64_t size)
{
   if (size > GLTHREAD_BIG_ALLOC)
      ctx->GLThread.big_alloc_queued = true;
}

void
_mesa_glthread_remote_note_texture(struct gl_context *ctx, int64_t width,
                                   int64_t height, int64_t depth)
{
   /* Past any size limit too: that is GL_INVALID_VALUE. */
   if (width > 8192 || height > 8192 || depth > 2048 ||
       width * height * depth > GLTHREAD_BIG_ALLOC / 4)
      ctx->GLThread.big_alloc_queued = true;
}

struct glthread_buffer_storage {
   GLuint target_or_name;
   GLsizeiptr size;
   GLbitfield flags;
   bool named, has_data;
   /* WINK_ASYNC_MAP: the block the buffer's driver adopts as its CPU copy,
    * which a map may have handed out already; owned by this job. */
   void *adopt;
   size_t adopt_capacity;
   /* size bytes of data follow when has_data */
};

/* WINK_ASYNC_MAP (default on; "0" is the A/B): a write map of a buffer whose
 * storage was just queued, answered on the application thread.
 *
 * The map wants a pointer back, and the pointer is the driver's CPU copy of
 * the buffer, made on the driver thread -- so every map was a round trip:
 * Minecraft 26.3 maps each buffer it makes persistently, right after making
 * it (GlBuffer$Direct), 0.7 times a frame. Here the application thread
 * allocates that copy itself when it queues the storage (_mesa_glthread_
 * remote_BufferStorage), the storage job has the driver adopt it, and a map
 * that follows with nothing queued in between returns it and queues the real
 * map, which returns the same pointer.
 *
 * Only where that holds whatever the driver thread is doing: storage made
 * without data (so the copy starts as the driver's would, all zeros, and no
 * upload of the data overwrites what the application wrote meanwhile),
 * mapped with no read, persistently, as storage allows; and only for a driver
 * that sets the hooks below (wink.c, gex_wgpu_buffer_adopt_shadow). A block
 * the driver does not adopt (an allocation failed on the driver thread) is
 * leaked, since the application may hold it: counted, and must stay 0. */
size_t (*_mesa_glthread_remote_shadow_bytes)(size_t size);
unsigned _mesa_glthread_remote_shadow_align;
bool (*_mesa_glthread_remote_adopt_shadow)(struct pipe_resource *res,
                                           void *mem, size_t capacity);

static bool
glthread_async_map(void)
{
   static int enabled = -1;
   if (enabled < 0)
      enabled = debug_get_bool_option("WINK_ASYNC_MAP", true);
   return enabled && _mesa_glthread_remote_shadow_bytes &&
          _mesa_glthread_remote_adopt_shadow;
}

static void
glthread_adopt_refused(const char *why, GLuint name)
{
   static bool said;
   _mesa_glthread_remote_answers[6]++;
   if (!said) {
      said = true;
      mesa_log(MESA_LOG_DEBUG, "wink", "buffer %u's CPU copy, handed out on the GL "
              "thread, was %s (WINK_ASYNC_MAP)\n", name, why);
   }
}

static void
glthread_buffer_storage_run(struct gl_context *ctx, void *data)
{
   struct glthread_buffer_storage *s = data;
   const void *bytes = s->has_data ? (const void *)(s + 1) : NULL;
   if (s->named)
      CALL_NamedBufferStorage(ctx->Dispatch.Current,
                              (s->target_or_name, s->size, bytes, s->flags));
   else
      CALL_BufferStorage(ctx->Dispatch.Current,
                         (s->target_or_name, s->size, bytes, s->flags));
   if (s->adopt) {
      struct gl_buffer_object *obj =
         _mesa_lookup_bufferobj(ctx, s->target_or_name);
      if (!obj || !obj->buffer ||
          !_mesa_glthread_remote_adopt_shadow(obj->buffer, s->adopt,
                                              s->adopt_capacity))
         glthread_adopt_refused("not adopted by the driver", s->target_or_name);
   }
   free(s);
}

struct glthread_map {
   GLuint buffer;
   GLintptr offset;
   GLsizeiptr length;
   GLbitfield access;
   void *expect;
};

static void
glthread_map_run(struct gl_context *ctx, void *data)
{
   struct glthread_map *m = data;
   void *p = CALL_MapNamedBufferRange(ctx->Dispatch.Current,
                                      (m->buffer, m->offset, m->length,
                                       m->access));
   if (p != m->expect)
      glthread_adopt_refused("not what the driver's map returned", m->buffer);
   free(m);
}

bool
_mesa_glthread_remote_MapNamedBufferRange(struct gl_context *ctx,
                                          GLuint buffer, GLintptr offset,
                                          GLsizeiptr length,
                                          GLbitfield access, void **ret)
{
   struct glthread_state *glthread = &ctx->GLThread;
   if (!glthread->premap_mem || glthread->premap_name != buffer ||
       glthread->premap_seq != glthread->cmd_seq)
      return false;
   /* What map_buffer_range (bufferobj.c) would refuse, checked here: a map
    * that passes raises nothing on a buffer that has storage and no mapping.
    * The flags are the subset the driver serves from its CPU copy. */
   const GLbitfield allowed = GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT |
                              GL_MAP_INVALIDATE_BUFFER_BIT |
                              GL_MAP_FLUSH_EXPLICIT_BIT |
                              GL_MAP_UNSYNCHRONIZED_BIT |
                              GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
   const GLbitfield storage = glthread->premap_flags;
   if (offset < 0 || length <= 0 || offset > glthread->premap_size - length ||
       (access & ~allowed) || !(access & GL_MAP_WRITE_BIT) ||
       !(access & GL_MAP_PERSISTENT_BIT) ||
       ((access & GL_MAP_COHERENT_BIT) && !(storage & GL_MAP_COHERENT_BIT)))
      return false;
   struct glthread_map *m = malloc(sizeof(*m));
   if (!m)
      return false;
   *m = (struct glthread_map){ buffer, offset, length, access,
                               glthread->premap_mem + offset };
   *ret = m->expect;
   glthread->premap_mem = NULL;   /* one map: a second would raise an error */
   _mesa_glthread_call_async(ctx, glthread_map_run, m, NULL);
   glthread->error_safe++;
   _mesa_glthread_remote_answers[5]++;
   return true;
}

bool
_mesa_glthread_remote_BufferStorage(struct gl_context *ctx,
                                    GLuint target_or_name, GLsizeiptr size,
                                    const GLvoid *data, GLbitfield flags,
                                    bool named)
{
   struct glthread_state *glthread = &ctx->GLThread;
   const GLuint name = named ? target_or_name :
                       target_or_name == GL_ARRAY_BUFFER ?
                       glthread->CurrentArrayBufferName : 0;
   /* Taken whichever way the call goes: after it the name may have storage. */
   const bool fresh = name && glthread_fresh_take(glthread, name);
   _mesa_glthread_remote_note_buffer(ctx, size);
   if (!glthread_async_buffers() || size <= 0 ||
       (data && size > (16 << 20)))
      return false;

   /* What the driver thread would refuse (validate_buffer_storage and
    * inlined_buffer_storage, bufferobj.c), checked here; a call that passes
    * can raise only GL_OUT_OF_MEMORY. Immutable is the fresh name's: it has
    * had no storage call since CreateBuffers made it. */
   const GLbitfield core = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT |
                           GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT |
                           GL_DYNAMIC_STORAGE_BIT | GL_CLIENT_STORAGE_BIT;
   const bool safe =
      fresh &&
      (ctx->API == API_OPENGL_CORE || ctx->API == API_OPENGL_COMPAT) &&
      size <= (64 << 20) && !(flags & ~core) &&
      (!(flags & GL_MAP_PERSISTENT_BIT) ||
       (flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT))) &&
      (!(flags & GL_MAP_COHERENT_BIT) || (flags & GL_MAP_PERSISTENT_BIT));

   struct glthread_buffer_storage *s =
      malloc(sizeof(*s) + (data ? (size_t)size : 0));
   if (!s)
      return false;
   s->target_or_name = target_or_name;
   s->size = size;
   s->flags = flags;
   s->named = named;
   s->has_data = data != NULL;
   s->adopt = NULL;
   s->adopt_capacity = 0;
   if (data)
      memcpy(s + 1, data, (size_t)size);
   /* WINK_ASYNC_MAP: the CPU copy a persistent write map will return. */
   glthread->premap_mem = NULL;
   if (safe && named && !data && glthread_async_map() &&
       (flags & GL_MAP_PERSISTENT_BIT) && (flags & GL_MAP_WRITE_BIT) &&
       !(flags & GL_MAP_READ_BIT)) {
      s->adopt_capacity = _mesa_glthread_remote_shadow_bytes((size_t)size);
      s->adopt = align_calloc(s->adopt_capacity,
                              MAX2(_mesa_glthread_remote_shadow_align, 16));
   }
   /* The job may have run and freed s by the time the call returns. */
   uint8_t *const adopt = s->adopt;
   _mesa_glthread_call_async(ctx, glthread_buffer_storage_run, s, NULL);
   _mesa_glthread_remote_answers[3]++;
   if (adopt) {
      glthread->premap_name = name;
      glthread->premap_seq = glthread->cmd_seq;
      glthread->premap_size = size;
      glthread->premap_flags = flags;
      glthread->premap_mem = adopt;
   }
   if (safe) {
      glthread->error_safe++;
      _mesa_glthread_remote_answers[4]++;
   }
   return true;
}
#endif

void
_mesa_glthread_finish_before(struct gl_context *ctx, const char *func)
{
   ctx->GLThread.sync_why = func;
   _mesa_glthread_finish(ctx);

   /* Uncomment this if you want to know where glthread syncs. */
   /*printf("fallback to sync: %s\n", func);*/
}

void
_mesa_error_glthread_safe(struct gl_context *ctx, GLenum error, bool glthread,
                          const char *format, ...)
{
   if (glthread) {
      _mesa_marshal_InternalSetError(error);
   } else {
      char s[MAX_DEBUG_MESSAGE_LENGTH];
      va_list args;

      va_start(args, format);
      ASSERTED size_t len = vsnprintf(s, MAX_DEBUG_MESSAGE_LENGTH, format, args);
      va_end(args);

      /* Whoever calls _mesa_error should use shorter strings. */
      assert(len < MAX_DEBUG_MESSAGE_LENGTH);

      _mesa_error(ctx, error, "%s", s);
   }
}

bool
_mesa_glthread_invalidate_zsbuf(struct gl_context *ctx)
{
   struct glthread_state *glthread = &ctx->GLThread;
   if (!glthread->enabled)
      return false;
   _mesa_marshal_InternalInvalidateFramebufferAncillaryMESA();
   return true;
}

void
_mesa_glthread_PixelStorei(struct gl_context *ctx, GLenum pname, GLint param)
{
   switch (pname) {
   case GL_UNPACK_SWAP_BYTES:
      ctx->GLThread.Unpack.SwapBytes = !!param;
      break;
   case GL_UNPACK_LSB_FIRST:
      ctx->GLThread.Unpack.LsbFirst = !!param;
      break;
   case GL_UNPACK_ROW_LENGTH:
      if (param >= 0)
         ctx->GLThread.Unpack.RowLength = param;
      break;
   case GL_UNPACK_IMAGE_HEIGHT:
      if (param >= 0)
         ctx->GLThread.Unpack.ImageHeight = param;
      break;
   case GL_UNPACK_SKIP_PIXELS:
      if (param >= 0)
         ctx->GLThread.Unpack.SkipPixels = param;
      break;
   case GL_UNPACK_SKIP_ROWS:
      if (param >= 0)
         ctx->GLThread.Unpack.SkipRows = param;
      break;
   case GL_UNPACK_SKIP_IMAGES:
      if (param >= 0)
         ctx->GLThread.Unpack.SkipImages = param;
      break;
   case GL_UNPACK_ALIGNMENT:
      if (param >= 1 && param <= 8 && util_is_power_of_two_nonzero(param))
         ctx->GLThread.Unpack.Alignment = param;
      break;
   case GL_UNPACK_COMPRESSED_BLOCK_WIDTH:
      if (param >= 0)
         ctx->GLThread.Unpack.CompressedBlockWidth = param;
      break;
   case GL_UNPACK_COMPRESSED_BLOCK_HEIGHT:
      if (param >= 0)
         ctx->GLThread.Unpack.CompressedBlockHeight = param;
      break;
   case GL_UNPACK_COMPRESSED_BLOCK_DEPTH:
      if (param >= 0)
         ctx->GLThread.Unpack.CompressedBlockDepth = param;
      break;
   case GL_UNPACK_COMPRESSED_BLOCK_SIZE:
      if (param >= 0)
         ctx->GLThread.Unpack.CompressedBlockSize = param;
      break;
   }
}
