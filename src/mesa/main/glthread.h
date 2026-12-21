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

#ifndef _GLTHREAD_H
#define _GLTHREAD_H

/* The size of one batch and the maximum size of one call.
 *
 * This should be as low as possible, so that:
 * - multiple synchronizations within a frame don't slow us down much
 * - a smaller number of calls per frame can still get decent parallelism
 * - the memory footprint of the queue is low, and with that comes a lower
 *   chance of experiencing CPU cache thrashing
 * but it should be high enough so that u_queue overhead remains negligible.
 */
#define MARSHAL_MAX_CMD_BUFFER_SIZE (8 * 1024)

/* We need to leave 1 slot at the end to insert the END marker for unmarshal
 * calls that look ahead to know where the batch ends.
 */
#define MARSHAL_MAX_CMD_SIZE (MARSHAL_MAX_CMD_BUFFER_SIZE - 8)

/* The number of batch slots in memory.
 *
 * One batch is being executed, one batch is being filled, the rest are
 * waiting batches. There must be at least 1 slot for a waiting batch,
 * so the minimum number of batches is 3.
 */
#if MESA_GLTHREAD_REMOTE
/* A remote context's executor is a browser's main thread, which runs batches
 * only when its event loop gets to them, so it drains in bursts: with 8, a
 * ~9 ms Minecraft frame still waited 0.35 ms a frame for queue space (and 4.4
 * ms while a GPU readback stalled main once a frame, R479). 64 batches of 8 KiB
 * is 512 KiB per context. */
#define MARSHAL_MAX_BATCHES 64
#else
#define MARSHAL_MAX_BATCHES 8
#endif

/* Special value for glEnableClientState(GL_PRIMITIVE_RESTART_NV). */
#define VERT_ATTRIB_PRIMITIVE_RESTART_NV -1

#include <inttypes.h>
#include <stdbool.h>
#include "util/u_queue.h"
#include "compiler/shader_enums.h"
#include "main/config.h"
#include "main/hash.h"
#include "util/glheader.h"

#ifdef __cplusplus
extern "C" {
#endif

struct gl_context;
struct gl_buffer_object;
struct _glapi_table;

/**
 * Client pixel packing/unpacking attributes
 */
struct gl_pixelstore_attrib
{
   GLint Alignment;
   GLint RowLength;
   GLint SkipPixels;
   GLint SkipRows;
   GLint ImageHeight;
   GLint SkipImages;
   GLboolean SwapBytes;
   GLboolean LsbFirst;
   GLboolean Invert;        /**< GL_MESA_pack_invert */
   GLint CompressedBlockWidth;   /**< GL_ARB_compressed_texture_pixel_storage */
   GLint CompressedBlockHeight;
   GLint CompressedBlockDepth;
   GLint CompressedBlockSize;
   struct gl_buffer_object *BufferObj; /**< GL_ARB_pixel_buffer_object */
};

/* Used by both glthread and gl_context. */
union gl_vertex_format_user {
   struct {
      GLenum16 Type;        /**< datatype: GL_FLOAT, GL_INT, etc */
      bool Bgra;            /**< true if GL_BGRA, else GL_RGBA */
      uint8_t Size:5;       /**< components per element (1,2,3,4) */
      bool Normalized:1;    /**< GL_ARB_vertex_program */
      bool Integer:1;       /**< Integer-valued? */
      bool Doubles:1;       /**< double values are not converted to floats */
   };
   uint32_t All;
};

#define MESA_PACK_VFORMAT(type, size, normalized, integer, doubles) \
   (union gl_vertex_format_user){{ \
      .Type = MIN2(type, 0xffff), /* 0xffff means invalid value */ \
      .Bgra = size == GL_BGRA, \
      .Size = size == GL_BGRA ? 4 : MIN2(size, 5), /* 5 means invalid value */ \
      .Normalized = normalized, \
      .Integer = integer, \
      .Doubles = doubles \
   }}

struct glthread_attrib {
   /* Per attrib: */
   uint8_t ElementSize;       /**< max 32 */
   uint8_t BufferIndex;       /**< Referring to Attrib[BufferIndex]. */
   uint16_t RelativeOffset;   /**< max 0xffff in Mesa */
   union gl_vertex_format_user Format;

   /* Per buffer binding: */
   GLuint Divisor;
   int16_t Stride;            /**< max 2048 */
   int8_t EnabledAttribCount; /**< Number of enabled attribs using this buffer. */
   const void *Pointer;
};

struct glthread_vao {
   GLuint Name;
   GLuint CurrentElementBufferName;
   GLbitfield UserEnabled; /**< Vertex attribs enabled by the user. */
   GLbitfield Enabled; /**< UserEnabled with POS vs GENERIC0 aliasing resolved. */
   GLbitfield BufferEnabled; /**< "Enabled" converted to buffer bindings. */
   GLbitfield BufferInterleaved; /**< Bitmask of buffers used by multiple attribs. */
   GLbitfield UserPointerMask; /**< Bitmask of buffer bindings. */
   GLbitfield NonNullPointerMask; /**< Bitmask of buffer bindings with non-NULL user pointers. */
   GLbitfield NonZeroDivisorMask; /**< Bitmask of buffer bindings. */

   struct glthread_attrib Attrib[VERT_ATTRIB_MAX];
};

/** A single batch of commands queued up for execution. */
struct glthread_batch
{
   /** Batch fence for waiting for the execution to finish. */
   struct util_queue_fence fence;

   /** The worker thread will access the context with this. */
   struct gl_context *ctx;

   /**
    * Number of uint64_t elements filled already.
    * This is 0 when it's being filled because glthread::used holds the real
    * value temporarily, and glthread::used is copied to this variable when
    * the batch is submitted.
    */
   unsigned used;

   /** Data contained in the command buffer. */
   uint64_t buffer[MARSHAL_MAX_CMD_BUFFER_SIZE / 8];
};

struct glthread_client_attrib {
   struct glthread_vao VAO;
   GLuint CurrentArrayBufferName;
   int ClientActiveTexture;
   GLuint RestartIndex;
   bool PrimitiveRestart;
   bool PrimitiveRestartFixedIndex;

   /** Whether this element of the client attrib stack contains saved state. */
   bool Valid;
};

/* The fog state glthread keeps so that queries need not wait for the driver
 * thread: Sodium reads GL_FOG, GL_FOG_START, GL_FOG_END and GL_FOG_COLOR for
 * every pass of every frame. The color is as set; queries clamp it to [0, 1],
 * which is what the driver answers for a fixed-point framebuffer. */
struct glthread_fog {
   bool known;     /* everything below matches the driver's state */
   bool enabled;   /* GL_FOG */
   GLenum16 mode;
   GLfloat start, end, density, color[4];
};

/* For glPushAttrib / glPopAttrib. */
struct glthread_attrib_node {
   GLbitfield Mask;
   int ActiveTexture;
   GLenum16 MatrixMode;
   struct glthread_fog Fog;      /* GL_FOG_BIT */
   bool FogEnabled;              /* GL_ENABLE_BIT */
   bool Blend;
   bool CullFace;
   bool DepthTest;
   bool Lighting;
   bool PolygonStipple;
   bool RescaleNormal;           /* GL_TRANSFORM_BIT, GL_ENABLE_BIT */
   bool ColorMaterial;           /* GL_LIGHTING_BIT, GL_ENABLE_BIT */
   GLenum16 DepthFunc;           /* GL_DEPTH_BUFFER_BIT */
   bool DepthMask;               /* GL_DEPTH_BUFFER_BIT */
};

typedef enum {
   M_MODELVIEW,
   M_PROJECTION,
   M_PROGRAM0,
   M_PROGRAM_LAST = M_PROGRAM0 + MAX_PROGRAM_MATRICES - 1,
   M_TEXTURE0,
   M_TEXTURE_LAST = M_TEXTURE0 + MAX_TEXTURE_UNITS - 1,
   M_DUMMY, /* used instead of reporting errors */
   M_NUM_MATRIX_STACKS,
} gl_matrix_index;

#if MESA_GLTHREAD_REMOTE
/* What _mesa_glthread_remote_names has names of: glGen*'s, then glCreate*'s,
 * whose objects exist already. */
enum glthread_name_kind {
   GLTHREAD_GEN_BUFFERS,
   GLTHREAD_GEN_TEXTURES,
   GLTHREAD_GEN_VERTEX_ARRAYS,
   GLTHREAD_GEN_FRAMEBUFFERS,
   GLTHREAD_GEN_RENDERBUFFERS,
   GLTHREAD_GEN_SAMPLERS,
   GLTHREAD_NEW_VERTEX_ARRAYS,
   GLTHREAD_NEW_FRAMEBUFFERS,
   GLTHREAD_NEW_SAMPLERS,
   GLTHREAD_NEW_TEXTURES_2D,
   GLTHREAD_NEW_TEXTURES_2D_ARRAY,
   GLTHREAD_NEW_TEXTURES_3D,
   GLTHREAD_NEW_TEXTURES_CUBE,
   GLTHREAD_NAME_KINDS,
};

/* The kinds of name an application may make up outside the core profile, by
 * binding it: what glGen* and glCreate* gave out, a bit each, until it uses
 * one they did not. */
enum glthread_name_space {
   GLTHREAD_TEXTURE_NAMES,
   GLTHREAD_FRAMEBUFFER_NAMES,
   GLTHREAD_RENDERBUFFER_NAMES,
   GLTHREAD_NAME_SPACES,
};
struct glthread_given_names {
   uint32_t *bits;
   unsigned words;
   bool made_up;
};

#define GLTHREAD_NAME_REFILL 32
struct glthread_name_pool {
   GLuint names[2 * GLTHREAD_NAME_REFILL];
   unsigned count;
   /* The next names, once `refill_done`; NULL when none were asked for. */
   struct glthread_names *refill;
   struct util_queue_fence refill_done;
};
#endif

struct glthread_state
{
   /** Multithreaded queue. */
   struct util_queue queue;

   /** This is sent to the driver for framebuffer overlay / HUD. */
   struct util_queue_monitoring stats;

   /** Whether GLThread is enabled. */
   bool enabled;
   bool inside_begin_end;
   bool thread_sched_enabled;

   /**
    * MESA_GLTHREAD_REMOTE: the driver may only be called on this context's
    * executor thread -- the queue has none of its own; see
    * _mesa_glthread_init_remote -- so nothing glthread would normally do on
    * the application thread may touch it. Where glthread would call the
    * driver directly, it runs the call on the executor instead
    * (_mesa_glthread_call); it never uploads; and a draw that reads client
    * memory is waited for rather than copied.
    */
   bool remote;
   thrd_t driver_thread;
   /* The GL function the next wait is for, named by the remote-call macros
    * and _mesa_glthread_finish_before; see _mesa_glthread_remote_census. */
   const char *sync_why;
#if MESA_GLTHREAD_REMOTE
   /* WINK_LOCAL_GETERROR (glthread.c): commands queued for, or run on, the
    * driver thread so far; that count when the driver thread last answered
    * GetError; and how many queued since are known to raise no error. */
   uint32_t cmd_seq, error_seq, error_safe;
   /* WINK_GETERROR_NOWAIT (glthread.c): something big enough to run out of
    * memory was queued since the driver thread last answered GetError. */
   bool big_alloc_queued;
   /* WINK_ASYNC_NAMES (glthread.c): names reserved on the driver thread, not
    * yet handed out. */
   struct glthread_name_pool name_pools[GLTHREAD_NAME_KINDS];
   struct glthread_given_names given_names[GLTHREAD_NAME_SPACES];
   /* WINK_ASYNC_BUFFERS (glthread.c): names CreateBuffers handed out that have
    * had no storage yet. */
   GLuint fresh_names[16];
   unsigned fresh_count;
   /* WINK_ASYNC_MAP (glthread.c): the buffer whose storage was queued last
    * with a block its driver is to adopt as the buffer's CPU copy, valid
    * while cmd_seq is still premap_seq (nothing queued since). */
   GLuint premap_name;
   uint32_t premap_seq;
   GLsizeiptr premap_size;
   GLbitfield premap_flags;
   uint8_t *premap_mem;
#endif

   /** Display lists. */
   GLenum16 ListMode; /**< Zero if not inside display list, else list mode. */
   unsigned ListBase;
   unsigned ListCallDepth;

   /** For L3 cache pinning. */
   unsigned pin_thread_counter;
   unsigned thread_sched_state;

   /** The ring of batches in memory. */
   struct glthread_batch batches[MARSHAL_MAX_BATCHES];

   /** Pointer to the batch currently being filled. */
   struct glthread_batch *next_batch;

   /** Index of the last submitted batch. */
   unsigned last;

   /** Index of the batch being filled and about to be submitted. */
   unsigned next;

   /** Number of uint64_t elements filled already. */
   unsigned used;

   /** Upload buffer. */
   struct gl_buffer_object *upload_buffer;
   uint8_t *upload_ptr;
   unsigned upload_offset;
   int upload_buffer_private_refcount;

   /** Primitive restart state. */
   bool PrimitiveRestart;
   bool PrimitiveRestartFixedIndex;
   bool _PrimitiveRestart;
   GLuint RestartIndex;
   GLuint _RestartIndex[4]; /**< Restart index for index_size = 1,2,4. */

   /** Vertex Array objects tracked by glthread independently of Mesa. */
   struct _mesa_HashTable VAOs;
   struct glthread_vao *CurrentVAO;
   struct glthread_vao *LastLookedUpVAO;
   struct glthread_vao DefaultVAO;
   struct glthread_client_attrib ClientAttribStack[MAX_CLIENT_ATTRIB_STACK_DEPTH];
   int ClientAttribStackTop;
   int ClientActiveTexture;

   /** Currently-bound buffer object IDs. */
   GLuint CurrentArrayBufferName;
   GLuint CurrentDrawIndirectBufferName;
   GLuint CurrentPixelPackBufferName;
   GLuint CurrentPixelUnpackBufferName;
   GLuint CurrentQueryBufferName;
   GLuint CurrentCopyReadBufferName;
   GLuint CurrentCopyWriteBufferName;

   /**
    * The batch index of the last occurence of glLinkProgram or
    * glDeleteProgram or -1 if there is no such enqueued call.
    */
   int LastProgramChangeBatch;

   /**
    * The batch index of the last occurence of glEndList or
    * glDeleteLists or -1 if there is no such enqueued call.
    */
   int LastDListChangeBatchIndex;

   /** Basic matrix state tracking. */
   int ActiveTexture;
   GLenum16 MatrixMode;
   gl_matrix_index MatrixIndex;
   /* Fog, for queries without a sync; unknown after a display list runs, and
    * then fetched once by the next fog query (glthread_get.c). */
   struct glthread_fog Fog;
   struct glthread_attrib_node AttribStack[MAX_ATTRIB_STACK_DEPTH];
   int AttribStackDepth;
   int MatrixStackDepth[M_NUM_MATRIX_STACKS];

   /** Enable states. */
   bool Blend;
   bool DepthTest;
   bool CullFace;
   bool DebugOutputSynchronous;
   bool Lighting;
   bool PolygonStipple;
   /* Kept for queries, which otherwise wait for the driver thread: Minecraft
    * mods save and restore these around their overlays. */
   bool RescaleNormal;
   bool ColorMaterial;
   GLenum16 DepthFunc;
   bool DepthMask;

   GLuint CurrentDrawFramebuffer;
   GLuint CurrentReadFramebuffer;
   GLuint CurrentProgram;

   /** The last added call of the given function. */
   struct marshal_cmd_CallList *LastCallList;
   struct marshal_cmd_BindBuffer *LastBindBuffer1;
   struct marshal_cmd_BindBuffer *LastBindBuffer2;

   /** Global mutex update info. */
   unsigned GlobalLockUpdateBatchCounter;
   bool LockGlobalMutexes;

   struct gl_pixelstore_attrib Unpack;
};

void _mesa_glthread_init(struct gl_context *ctx);
void _mesa_glthread_destroy(struct gl_context *ctx);

#if MESA_GLTHREAD_REMOTE
/* Enable glthread with the calling thread as the driver thread, for a platform
 * whose driver can only run there: in a browser, the main thread, which owns
 * the WebGPU device. Batches are handed to util_queue_run_external, which the
 * embedder calls on this thread whenever `kick` asks it to. The application
 * thread is whichever makes the context current next, by setting its own
 * glapi context and dispatch (to ctx->MarshalExec). */
bool _mesa_glthread_init_remote(struct gl_context *ctx,
                                util_queue_kick_func kick, void *kick_data);

/* Run fn(ctx, data) on the driver thread, after everything already submitted,
 * with the context current and its execution dispatch installed, and wait for
 * it. On the driver thread itself it runs at once. The generated
 * _mesa_glthread_call_<Function> helpers are this with a GL call inside. */
void _mesa_glthread_call(struct gl_context *ctx,
                         void (*fn)(struct gl_context *ctx, void *data),
                         void *data);

/* The same without waiting: `fence` is signalled when fn has run, and `data`
 * must live until then. */
void _mesa_glthread_call_async(struct gl_context *ctx,
                               void (*fn)(struct gl_context *ctx, void *data),
                               void *data, struct util_queue_fence *fence);

/* Every wait the application thread of a remote context made since the last
 * call, by the GL function that made it ("12 GetIntegerv, 3 ReadPixels"), and
 * the client-array draws copied rather than waited for; then starts again.
 * The application thread's own census: call it there. */
void _mesa_glthread_remote_census(char *out, size_t len, unsigned frames,
                                  uint64_t *waits,
                                  uint64_t *copies);

/* WINK_ASYNC_FENCE (glthread.c): FenceSync / ClientWaitSync on the application
 * thread, called first by their generated marshal functions in remote mode. NULL
 * / false: not taken, go the synchronous way. Counts of ClientWaitSync answers
 * given here: [0] already signalled, [1] waited for and satisfied, [2] timed out. */
GLsync _mesa_glthread_remote_FenceSync(struct gl_context *ctx, GLenum condition,
                                       GLbitfield flags);
bool _mesa_glthread_remote_ClientWaitSync(struct gl_context *ctx, GLsync sync,
                                          GLbitfield flags, GLuint64 timeout,
                                          GLenum *ret);
extern uint64_t _mesa_glthread_remote_fences[3];
/* WINK_LOCAL_GETERROR / WINK_ASYNC_BUFFERS / WINK_ASYNC_MAP (glthread.c), on
 * the application thread, called first by the generated marshal functions in
 * remote mode: true when the call was answered or queued here. Counts: [0]
 * GetError answered here, [1] GetError asked of the driver thread, [2]
 * CreateBuffers queued, [3] BufferStorage queued, [4] of those known to raise
 * no error, [5] MapNamedBufferRange answered here, [6] of those whose block
 * the driver did not adopt or whose map returned another pointer (must stay
 * 0), [7] GetError answered without waiting (WINK_GETERROR_NOWAIT), [8]
 * errors the driver thread found behind such an answer. */
bool _mesa_glthread_remote_GetError(struct gl_context *ctx, GLenum *ret);
bool _mesa_glthread_remote_CreateBuffers(struct gl_context *ctx, GLsizei n,
                                         GLuint *buffers);
bool _mesa_glthread_remote_BufferStorage(struct gl_context *ctx,
                                         GLuint target_or_name, GLsizeiptr size,
                                         const GLvoid *data, GLbitfield flags,
                                         bool named);
void _mesa_glthread_remote_forget_buffers(struct gl_context *ctx, GLsizei n,
                                          const GLuint *names);
/* WINK_ASYNC_NAMES (glthread.c): glGen* and glCreate* from names reserved on
 * the driver thread, false to ask it; and glDelete*, for the kinds in `kinds`,
 * of names that may still be among them. */
bool _mesa_glthread_remote_names(struct gl_context *ctx,
                                 enum glthread_name_kind kind, GLsizei n,
                                 GLuint *names);
bool _mesa_glthread_remote_CreateTextures(struct gl_context *ctx, GLenum target,
                                          GLsizei n, GLuint *names);
void _mesa_glthread_remote_forget_names(struct gl_context *ctx, uint32_t kinds,
                                        GLsizei n, const GLuint *names);
/* glGen* or glCreate* gave these out, and an application binds this one. */
void _mesa_glthread_remote_given_names(struct gl_context *ctx,
                                       enum glthread_name_kind kind, GLsizei n,
                                       const GLuint *names);
void _mesa_glthread_remote_use_name(struct gl_context *ctx,
                                    enum glthread_name_space space, GLuint name);
/* WINK_GETERROR_NOWAIT: storage of this size is about to be queued. */
void _mesa_glthread_remote_note_texture(struct gl_context *ctx, int64_t width,
                                        int64_t height, int64_t depth);
void _mesa_glthread_remote_note_buffer(struct gl_context *ctx, int64_t size);
bool _mesa_glthread_remote_MapNamedBufferRange(struct gl_context *ctx,
                                               GLuint buffer, GLintptr offset,
                                               GLsizeiptr length,
                                               GLbitfield access, void **ret);
/* WINK_ASYNC_MAP: set by the embedder for a driver that can take, as a new
 * buffer's CPU copy, a block the application thread allocated -- the copy a
 * write map of the buffer then returns. Its size for a buffer of `size` bytes
 * and its alignment; and the adoption, on the driver thread, false if the
 * resource has a copy already or the block is too small. */
extern size_t (*_mesa_glthread_remote_shadow_bytes)(size_t size);
extern unsigned _mesa_glthread_remote_shadow_align;
struct pipe_resource;
extern bool (*_mesa_glthread_remote_adopt_shadow)(struct pipe_resource *res,
                                                  void *mem, size_t capacity);
extern uint64_t _mesa_glthread_remote_answers[9];
/* Counted by the copying draw paths: draws copied, and client arrays a copied
 * draw found no copy for and read live (must stay 0). */
extern uint64_t _mesa_glthread_remote_copies;
extern uint32_t _mesa_glthread_remote_unmatched;
/* Buffer uploads too big for one command, sent along as a copy instead of
 * waited for, and their bytes (reset by the census). */
extern uint64_t _mesa_glthread_remote_uploads, _mesa_glthread_remote_upload_bytes;
/* "GetIntegerv 0x8b8d": one stable string per (function, pname), for the
 * census's sync_why. */
const char *_mesa_glthread_remote_pname_name(const char *func, unsigned pname);
/* glTexImage2D / glTexSubImage2D from client memory in a remote context, sent
 * along as a copy; false when the call has to wait instead. */
bool _mesa_glthread_remote_TexImage2D(struct gl_context *ctx, GLenum target,
                                      GLint level, GLint internalformat,
                                      GLsizei width, GLsizei height,
                                      GLint border, GLenum format, GLenum type,
                                      const GLvoid *pixels);
bool _mesa_glthread_remote_TexSubImage2D(struct gl_context *ctx, GLenum target,
                                         GLint level, GLint xoffset,
                                         GLint yoffset, GLsizei width,
                                         GLsizei height, GLenum format,
                                         GLenum type, const GLvoid *pixels);

#define GLTHREAD_IS_REMOTE(ctx) unlikely((ctx)->GLThread.remote)
/* Before a synchronous call glthread makes on the application thread: in a
 * remote context, make the named GL call on the driver thread and return. */
#define GLTHREAD_REMOTE_CALL(ctx, name, ...)                                  \
   do {                                                                     \
      if (GLTHREAD_IS_REMOTE(ctx)) {                                        \
         (ctx)->GLThread.sync_why = #name;                                  \
         _mesa_glthread_call_##name((ctx), __VA_ARGS__);                     \
         return;                                                            \
      }                                                                     \
   } while (0)
#define GLTHREAD_REMOTE_CALL_RET(ctx, name, ...)                              \
   do {                                                                     \
      if (GLTHREAD_IS_REMOTE(ctx)) {                                        \
         (ctx)->GLThread.sync_why = #name;                                  \
         return _mesa_glthread_call_##name((ctx), __VA_ARGS__);              \
      }                                                                     \
   } while (0)
#else
#define GLTHREAD_IS_REMOTE(ctx) false
#define GLTHREAD_REMOTE_CALL(ctx, name, ...) do { } while (0)
#define GLTHREAD_REMOTE_CALL_RET(ctx, name, ...) do { } while (0)
#endif

void _mesa_glthread_init_dispatch0(struct gl_context *ctx,
                                   struct _glapi_table *table);
void _mesa_glthread_init_dispatch1(struct gl_context *ctx,
                                   struct _glapi_table *table);
void _mesa_glthread_init_dispatch2(struct gl_context *ctx,
                                   struct _glapi_table *table);
void _mesa_glthread_init_dispatch3(struct gl_context *ctx,
                                   struct _glapi_table *table);
void _mesa_glthread_init_dispatch4(struct gl_context *ctx,
                                   struct _glapi_table *table);
void _mesa_glthread_init_dispatch5(struct gl_context *ctx,
                                   struct _glapi_table *table);
void _mesa_glthread_init_dispatch6(struct gl_context *ctx,
                                   struct _glapi_table *table);
void _mesa_glthread_init_dispatch7(struct gl_context *ctx,
                                   struct _glapi_table *table);

void _mesa_glthread_enable(struct gl_context *ctx);
void _mesa_glthread_disable(struct gl_context *ctx);
void _mesa_glthread_flush_batch(struct gl_context *ctx);
void _mesa_glthread_finish(struct gl_context *ctx);
void _mesa_glthread_finish_before(struct gl_context *ctx, const char *func);
bool _mesa_glthread_invalidate_zsbuf(struct gl_context *ctx);
void _mesa_glthread_release_upload_buffer(struct gl_context *ctx, bool async_release);
void _mesa_glthread_upload(struct gl_context *ctx, const void *data,
                           GLsizeiptr size, unsigned *out_offset,
                           struct gl_buffer_object **out_buffer,
                           uint8_t **out_ptr,
                           unsigned start_offset);
void _mesa_glthread_reset_vao(struct glthread_vao *vao);
void _mesa_error_glthread_safe(struct gl_context *ctx, GLenum error,
                               bool glthread, const char *format, ...);
void _mesa_glthread_execute_list(struct gl_context *ctx, GLuint list);

void _mesa_glthread_DeleteBuffers(struct gl_context *ctx, GLsizei n,
                                  const GLuint *buffers);

void _mesa_glthread_BindVertexArray(struct gl_context *ctx, GLuint id);
void _mesa_glthread_DeleteVertexArrays(struct gl_context *ctx,
                                       GLsizei n, const GLuint *ids);
void _mesa_glthread_GenVertexArrays(struct gl_context *ctx,
                                    GLsizei n, GLuint *arrays);
void _mesa_glthread_set_prim_restart(struct gl_context *ctx, GLenum cap,
                                     bool value);
void _mesa_glthread_PrimitiveRestartIndex(struct gl_context *ctx, GLuint index);
void _mesa_glthread_ClientState(struct gl_context *ctx, GLuint *vaobj,
                                gl_vert_attrib attrib, bool enable);
void _mesa_glthread_AttribDivisor(struct gl_context *ctx, const GLuint *vaobj,
                                  gl_vert_attrib attrib, GLuint divisor);
void _mesa_glthread_AttribPointer(struct gl_context *ctx, gl_vert_attrib attrib,
                                  union gl_vertex_format_user format,
                                  GLsizei stride, const void *pointer);
void _mesa_glthread_DSAAttribPointer(struct gl_context *ctx, GLuint vao,
                                     GLuint buffer, gl_vert_attrib attrib,
                                     union gl_vertex_format_user format,
                                     GLsizei stride, GLintptr offset);
void _mesa_glthread_AttribFormat(struct gl_context *ctx, GLuint attribindex,
                                 union gl_vertex_format_user format,
                                 GLuint relativeoffset);
void _mesa_glthread_DSAAttribFormat(struct gl_context *ctx, GLuint vaobj,
                                    GLuint attribindex,
                                    union gl_vertex_format_user format,
                                    GLuint relativeoffset);
void _mesa_glthread_VertexBuffer(struct gl_context *ctx, GLuint bindingindex,
                                 GLuint buffer, GLintptr offset, GLsizei stride);
void _mesa_glthread_DSAVertexBuffer(struct gl_context *ctx, GLuint vaobj,
                                    GLuint bindingindex, GLuint buffer,
                                    GLintptr offset, GLsizei stride);
void _mesa_glthread_DSAVertexBuffers(struct gl_context *ctx, GLuint vaobj,
                                     GLuint first, GLsizei count,
                                     const GLuint *buffers,
                                     const GLintptr *offsets,
                                     const GLsizei *strides);
void _mesa_glthread_BindingDivisor(struct gl_context *ctx, GLuint bindingindex,
                                   GLuint divisor);
void _mesa_glthread_DSABindingDivisor(struct gl_context *ctx, GLuint vaobj,
                                      GLuint bindingindex, GLuint divisor);
void _mesa_glthread_AttribBinding(struct gl_context *ctx, GLuint attribindex,
                                  GLuint bindingindex);
void _mesa_glthread_DSAAttribBinding(struct gl_context *ctx, GLuint vaobj,
                                     GLuint attribindex, GLuint bindingindex);
void _mesa_glthread_DSAElementBuffer(struct gl_context *ctx, GLuint vaobj,
                                     GLuint buffer);
void _mesa_glthread_PushClientAttrib(struct gl_context *ctx, GLbitfield mask,
                                     bool set_default);
void _mesa_glthread_PopClientAttrib(struct gl_context *ctx);
void _mesa_glthread_ClientAttribDefault(struct gl_context *ctx, GLbitfield mask);
void _mesa_glthread_InterleavedArrays(struct gl_context *ctx, GLenum format,
                                      GLsizei stride, const GLvoid *pointer);
void _mesa_glthread_ProgramChanged(struct gl_context *ctx);
void _mesa_glthread_UnrollDrawElements(struct gl_context *ctx,
                                       GLenum mode, GLsizei count, GLenum type,
                                       const GLvoid *indices, GLint basevertex);
void _mesa_glthread_unbind_uploaded_vbos(struct gl_context *ctx);
void _mesa_glthread_PixelStorei(struct gl_context *ctx, GLenum pname,
                                GLint param);

void GLAPIENTRY _mesa_InternalReleaseBufferMESA(GLvoid *buffer);

#ifdef __cplusplus
}
#endif

#endif /* _GLTHREAD_H*/
