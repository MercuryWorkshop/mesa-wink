/*
 * Copyright © 2016 Advanced Micro Devices, Inc.
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 * OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NON-INFRINGEMENT. IN NO EVENT SHALL THE COPYRIGHT HOLDERS, AUTHORS
 * AND/OR ITS SUPPLIERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
 * USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 */

/* Job queue with execution in a separate thread.
 *
 * Jobs can be added from any thread. After that, the wait call can be used
 * to wait for completion of the job.
 */

#ifndef U_QUEUE_H
#define U_QUEUE_H

#include <string.h>

#include "cnd_monotonic.h"
#include "simple_mtx.h"
#include "util/futex.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_thread.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UTIL_QUEUE_INIT_USE_MINIMUM_PRIORITY      (1 << 0)
#define UTIL_QUEUE_INIT_RESIZE_IF_FULL            (1 << 1)
#define UTIL_QUEUE_INIT_SET_FULL_THREAD_AFFINITY  (1 << 2)
/* No thread of its own: jobs run wherever util_queue_run_external is called,
 * and each util_queue_add_job calls the queue's kick hook to ask for that.
 * For a platform whose only suitable executor is a thread the queue does not
 * own -- a browser's main thread, the one that holds the WebGPU device. Set by
 * util_queue_init_external, not by util_queue_init. */
#define UTIL_QUEUE_INIT_EXTERNAL_EXECUTOR         (1 << 3)

#if UTIL_FUTEX_SUPPORTED
#define UTIL_QUEUE_FENCE_FUTEX
#else
#define UTIL_QUEUE_FENCE_STANDARD
#endif

#ifdef UTIL_QUEUE_FENCE_FUTEX
/* Job completion fence.
 * Put this into your job structure.
 */
struct util_queue_fence {
   /* The fence can be in one of three states:
    *  0 - signaled
    *  1 - unsignaled
    *  2 - unsignaled, may have waiters
    */
   uint32_t val;
};

static inline void
util_queue_fence_init(struct util_queue_fence *fence)
{
   fence->val = 0;
}

static inline void
util_queue_fence_destroy(struct util_queue_fence *fence)
{
   assert(p_atomic_read_relaxed(&fence->val) == 0);
   /* no-op */
}

static inline void
util_queue_fence_signal(struct util_queue_fence *fence)
{
   uint32_t val = (uint32_t)p_atomic_xchg(&fence->val, 0);

   assert(val != 0);

   if (val == 2)
      futex_wake(&fence->val, INT32_MAX);
}

/**
 * Move \p fence back into unsignalled state.
 *
 * \warning The caller must ensure that no other thread may currently be
 *          waiting (or about to wait) on the fence.
 */
static inline void
util_queue_fence_reset(struct util_queue_fence *fence)
{
#ifdef NDEBUG
   fence->val = 1;
#else
   uint32_t v = (uint32_t)p_atomic_xchg(&fence->val, 1);
   assert(v == 0);
#endif
}

static inline bool
util_queue_fence_is_signalled(struct util_queue_fence *fence)
{
   return p_atomic_read_relaxed(&fence->val) == 0;
}
#endif

#ifdef UTIL_QUEUE_FENCE_STANDARD
/* Job completion fence.
 * Put this into your job structure.
 */
struct util_queue_fence {
   mtx_t mutex;
   struct u_cnd_monotonic cond;
   int signalled;
};

void util_queue_fence_init(struct util_queue_fence *fence);
void util_queue_fence_destroy(struct util_queue_fence *fence);
void util_queue_fence_signal(struct util_queue_fence *fence);

/**
 * Move \p fence back into unsignalled state.
 *
 * \warning The caller must ensure that no other thread may currently be
 *          waiting (or about to wait) on the fence.
 */
#if !THREAD_SANITIZER
static inline void
util_queue_fence_reset(struct util_queue_fence *fence)
{
   assert(fence->signalled);
   fence->signalled = 0;
}

static inline bool
util_queue_fence_is_signalled(struct util_queue_fence *fence)
{
   return fence->signalled != 0;
}
#else
static inline void
util_queue_fence_reset(struct util_queue_fence *fence)
{
   assert(fence->signalled);
   fence->signalled = 0;
}

static inline bool
util_queue_fence_is_signalled(struct util_queue_fence *fence)
{
   mtx_lock(&fence->mutex);
   bool signalled = fence->signalled != 0;
   mtx_unlock(&fence->mutex);
   return signalled;
}
#endif
#endif

void
_util_queue_fence_wait(struct util_queue_fence *fence);

static inline void
util_queue_fence_wait(struct util_queue_fence *fence)
{
   if (unlikely(!util_queue_fence_is_signalled(fence)))
      _util_queue_fence_wait(fence);
}

bool
_util_queue_fence_wait_timeout(struct util_queue_fence *fence,
                               int64_t abs_timeout);

/**
 * Wait for the fence to be signaled with a timeout.
 *
 * \param fence the fence
 * \param abs_timeout the absolute timeout in nanoseconds, relative to the
 *                    clock provided by os_time_get_nano.
 *
 * \return true if the fence was signaled, false if the timeout occurred.
 */
static inline bool
util_queue_fence_wait_timeout(struct util_queue_fence *fence,
                              int64_t abs_timeout)
{
   if (util_queue_fence_is_signalled(fence))
      return true;

   if (abs_timeout == (int64_t)OS_TIMEOUT_INFINITE) {
      _util_queue_fence_wait(fence);
      return true;
   }

   return _util_queue_fence_wait_timeout(fence, abs_timeout);
}

typedef void (*util_queue_execute_func)(void *job, void *gdata, int thread_index);

struct util_queue_job {
   void *job;
   void *global_data;
   size_t job_size;
   struct util_queue_fence *fence;
   util_queue_execute_func execute;
   util_queue_execute_func cleanup;
};

struct util_queue;
typedef void (*util_queue_kick_func)(struct util_queue *queue);

/* Put this into your context. */
struct util_queue {
   char name[14]; /* 13 characters = the thread name without the index */
   mtx_t lock;
   bool create_threads_on_demand;
   cnd_t has_queued_cond;
   cnd_t has_space_cond;
   thrd_t *threads;
   unsigned flags;
   int num_queued;
   unsigned max_threads;
   unsigned num_threads; /* decreasing this number will terminate threads */
   int max_jobs;
   int write_idx, read_idx; /* ring buffer pointers */
   size_t total_jobs_size;  /* memory use of all jobs in the queue */
   struct util_queue_job *jobs;
   void *global_data;

   /* UTIL_QUEUE_INIT_EXTERNAL_EXECUTOR: called after a job is added, and the
    * thread currently inside util_queue_run_external (or none). */
   util_queue_kick_func kick;
   void *kick_data;
   bool external_running;
   /* Time adders spent waiting for a free slot, in ns: for an external queue,
    * how long the application thread was held back by its executor. */
   uint64_t full_wait_ns;
   /* External executor: 1 while a kick is outstanding, so a burst of jobs costs
    * the executor one wakeup, not one each (a proxied call and a postMessage on
    * the web); the executor clears it before it reads the queue. kicks counts
    * the wakeups actually sent. */
   uint32_t kick_pending;
   uint64_t kicks;
   thrd_t external_thread;
   /* External executor, and its alone: the fence of the job it is running;
    * whether util_queue_external_hold stopped the queue, the fence of the job
    * that did, and which hold it is. */
   struct util_queue_fence *external_fence;
   bool external_held;
   struct util_queue_fence *external_held_fence;
   uint32_t external_hold_id;

   /* for cleanup at exit(), protected by exit_mutex */
   struct list_head head;
};

bool util_queue_init(struct util_queue *queue,
                     const char *name,
                     unsigned max_jobs,
                     unsigned num_threads,
                     unsigned flags,
                     void *global_data);
void util_queue_destroy(struct util_queue *queue);

/* A queue with no threads (UTIL_QUEUE_INIT_EXTERNAL_EXECUTOR): `kick` is
 * called, on the adding thread and without the queue lock, after every job is
 * added; whoever it wakes calls util_queue_run_external. Fences, finish and
 * drop_job behave as for a threaded queue, except that nothing may wait on the
 * queue from inside util_queue_run_external for a job queued behind the one
 * running -- there is no second thread to run it. */
bool util_queue_init_external(struct util_queue *queue,
                              const char *name,
                              unsigned max_jobs,
                              unsigned flags,
                              void *global_data,
                              util_queue_kick_func kick,
                              void *kick_data);

/* Run every job queued, including ones added while running, and return how
 * many ran. For an external-executor queue; the caller is the executor. It
 * runs what is queued behind a held job too, as whoever calls this wants the
 * queue empty; that job stays held. */
unsigned util_queue_run_external(struct util_queue *queue);

/* The same for an executor with several queues, which should take turns:
 * returns after a job for which `yield` is true (NULL: never), and at a held
 * job. Returns whether there is more to run now. */
bool util_queue_run_external_turn(struct util_queue *queue,
                                  bool (*yield)(void *data), void *data);

/* From inside a job of an external-executor queue, last: the job is not over
 * when it returns, but when something happens that is not the executor's to
 * wait for. Until util_queue_external_release its fence is not signalled and
 * util_queue_run_external_turn runs no job behind it, while the executor is
 * free for its other queues. Ends the hold before, if there is one. Returns
 * what to release it with. */
uint32_t util_queue_external_hold(struct util_queue *queue);

/* On the executor. Returns false if that hold was over already. */
bool util_queue_external_release(struct util_queue *queue, uint32_t hold);

/* Whether the calling thread is inside util_queue_run_external for `queue`. */
static inline bool
util_queue_is_external_executor(struct util_queue *queue)
{
   return (queue->flags & UTIL_QUEUE_INIT_EXTERNAL_EXECUTOR) &&
          queue->external_running &&
          u_thread_is_self(queue->external_thread);
}

/* optional cleanup callback is called after fence is signaled: */
void util_queue_add_job(struct util_queue *queue,
                        void *job,
                        struct util_queue_fence *fence,
                        util_queue_execute_func execute,
                        util_queue_execute_func cleanup,
                        const size_t job_size);
void util_queue_drop_job(struct util_queue *queue,
                         struct util_queue_fence *fence);

void util_queue_finish(struct util_queue *queue);

/* Adjust the number of active threads. The new number of threads can't be
 * greater than the initial number of threads at the creation of the queue,
 * and it can't be less than 1.
 */
void
util_queue_adjust_num_threads(struct util_queue *queue, unsigned num_threads,
                              bool locked);

int64_t util_queue_get_thread_time_nano(struct util_queue *queue,
                                        unsigned thread_index);

/* util_queue needs to be cleared to zeroes for this to work */
static inline bool
util_queue_is_initialized(struct util_queue *queue)
{
   return queue->threads != NULL;
}

/* Convenient structure for monitoring the queue externally and passing
 * the structure between Mesa components. The queue doesn't use it directly.
 */
struct util_queue_monitoring
{
   /* For querying the thread busyness. */
   struct util_queue *queue;

   /* Counters updated by the user of the queue. */
   unsigned num_offloaded_items;
   unsigned num_direct_items;
   unsigned num_syncs;
   unsigned num_batches;
};

#ifdef __cplusplus
}
#endif

#endif
