/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 */
#include "wvk_sync.h"

#include "wvk_device.h"
#include "wvk_platform.h"
#include "wvk_queue.h"

#include "util/os_time.h"

/* signaled and serial are written on the thread that owns the driver and,
 * in remote mode, read (and host-signaled) on the application's worker. */
static VkResult
wvk_sync_init(struct vk_device *device, struct vk_sync *vk_sync, uint64_t initial_value)
{
   struct wvk_sync *sync = container_of(vk_sync, struct wvk_sync, base);
   __atomic_store_n(&sync->serial, 0, __ATOMIC_RELAXED);
   __atomic_store_n(&sync->signaled, initial_value != 0, __ATOMIC_RELEASE);
   return VK_SUCCESS;
}

static void
notify_waiters(struct vk_device *vk_device)
{
   struct wvk_device *dev = container_of(vk_device, struct wvk_device, vk);
   wvk_platform_notify(&dev->queue.progress);
}

static void
wvk_sync_finish(struct vk_device *device, struct vk_sync *vk_sync)
{
}

static VkResult
wvk_sync_signal(struct vk_device *device, struct vk_sync *vk_sync, uint64_t value)
{
   struct wvk_sync *sync = container_of(vk_sync, struct wvk_sync, base);
   __atomic_store_n(&sync->serial, 0, __ATOMIC_RELAXED);
   __atomic_store_n(&sync->signaled, true, __ATOMIC_RELEASE);
   notify_waiters(device);
   return VK_SUCCESS;
}

static VkResult
wvk_sync_reset(struct vk_device *device, struct vk_sync *vk_sync)
{
   struct wvk_sync *sync = container_of(vk_sync, struct wvk_sync, base);
   __atomic_store_n(&sync->signaled, false, __ATOMIC_RELAXED);
   __atomic_store_n(&sync->serial, 0, __ATOMIC_RELEASE);
   return VK_SUCCESS;
}

void
wvk_sync_set_pending(struct vk_sync *vk_sync, uint64_t serial)
{
   struct wvk_sync *sync = container_of(vk_sync, struct wvk_sync, base);
   assert(wvk_sync_is_wvk(vk_sync));
   __atomic_store_n(&sync->signaled, false, __ATOMIC_RELAXED);
   __atomic_store_n(&sync->serial, serial, __ATOMIC_RELEASE);
}

static bool
is_done(struct wvk_queue *queue, const struct wvk_sync *sync, bool pending_is_enough)
{
   if (__atomic_load_n(&sync->signaled, __ATOMIC_ACQUIRE))
      return true;
   const uint64_t serial = __atomic_load_n(&sync->serial, __ATOMIC_ACQUIRE);
   if (!serial)
      return false;
   return pending_is_enough || wvk_queue_completed(queue) >= serial;
}

/* For wink's WINK_VK_CENSUS line: how long, and how many times, a worker
 * slept below waiting for the GPU. */
PUBLIC uint64_t wvk_worker_wait_ns, wvk_worker_waits;

/* Remote mode, on the application's worker: the main thread drives WebGPU and
 * retires submits (try_retire, in wvk_queue.c); sleep until it makes progress.
 * No round trip to the main thread, and no polling. */
static VkResult
wait_many_on_worker(struct wvk_device *dev, uint32_t wait_count, const struct vk_sync_wait *waits,
                    bool any, bool pending, uint64_t abs_timeout_ns)
{
   for (;;) {
      const uint32_t seen = __atomic_load_n(&dev->queue.progress, __ATOMIC_ACQUIRE);
      uint32_t done = 0;
      for (uint32_t i = 0; i < wait_count; ++i) {
         const struct wvk_sync *sync = container_of(waits[i].sync, struct wvk_sync, base);
         if (is_done(&dev->queue, sync, pending)) {
            if (any)
               return VK_SUCCESS;
            ++done;
         }
      }
      if (done == wait_count)
         return VK_SUCCESS;
      if (vk_device_is_lost(&dev->vk))
         return VK_ERROR_DEVICE_LOST;
      const uint64_t now = os_time_get_nano();
      if (now >= abs_timeout_ns)
         return VK_TIMEOUT;
      /* Wake at least every 50 ms anyway, in case something changed without a notify. */
      const uint64_t left = abs_timeout_ns - now;
      wvk_platform_wait_word(&dev->queue.progress, seen, MIN2(left, 50ull * 1000 * 1000));
      __atomic_add_fetch(&wvk_worker_wait_ns, os_time_get_nano() - now, __ATOMIC_RELAXED);
      __atomic_add_fetch(&wvk_worker_waits, 1, __ATOMIC_RELAXED);
   }
}

static VkResult
wvk_sync_wait_many(struct vk_device *vk_device, uint32_t wait_count,
                   const struct vk_sync_wait *waits, enum vk_sync_wait_flags flags,
                   uint64_t abs_timeout_ns)
{
   struct wvk_device *dev = container_of(vk_device, struct wvk_device, vk);
   const bool any = flags & VK_SYNC_WAIT_ANY;
   const bool pending = flags & VK_SYNC_WAIT_PENDING;

   if (wvk_platform_is_worker())
      return wait_many_on_worker(dev, wait_count, waits, any, pending, abs_timeout_ns);

   /* GetFenceStatus and zero-timeout waits must advance completion too.
    * Native callbacks are WaitAnyOnly, and retiring a submit publishes its
    * readbacks. Testing the deadline before polling leaves a polling-only
    * client (Skia's async readback) observing NOT_READY forever. */
   if (!pending)
      wvk_queue_wait_progress(&dev->queue, 0);

   for (;;) {
      uint32_t done = 0;
      for (uint32_t i = 0; i < wait_count; ++i) {
         const struct wvk_sync *sync = container_of(waits[i].sync, struct wvk_sync, base);
         if (is_done(&dev->queue, sync, pending)) {
            if (any)
               return VK_SUCCESS;
            ++done;
         }
      }
      if (done == wait_count)
         return VK_SUCCESS;
      if (vk_device_is_lost(&dev->vk))
         return VK_ERROR_DEVICE_LOST;
      if (os_time_get_nano() >= abs_timeout_ns)
         return VK_TIMEOUT;

      /* Something on the queue finishing may be what is waited for. If
       * nothing is on it, only another thread can signal the host side;
       * poll for that. */
      VkResult result = wvk_queue_wait_progress(&dev->queue, abs_timeout_ns);
      if (result == VK_ERROR_DEVICE_LOST)
         return result;
      if (result == VK_NOT_READY)
         wvk_platform_sleep(100 * 1000);
   }
}

const struct vk_sync_type wvk_sync_type = {
   .size = sizeof(struct wvk_sync),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT | VK_SYNC_FEATURE_GPU_MULTI_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT |
               VK_SYNC_FEATURE_CPU_RESET | VK_SYNC_FEATURE_CPU_SIGNAL | VK_SYNC_FEATURE_WAIT_ANY |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = wvk_sync_init,
   .finish = wvk_sync_finish,
   .signal = wvk_sync_signal,
   .reset = wvk_sync_reset,
   .wait_many = wvk_sync_wait_many,
};
