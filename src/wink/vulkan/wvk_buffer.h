/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef WVK_BUFFER_H
#define WVK_BUFFER_H

#include "wvk_private.h"

#include "vk_buffer.h"

struct wvk_device_memory;

/* A range of its memory's WGPUBuffer. */
struct wvk_buffer {
   struct vk_buffer vk;
   struct wvk_device_memory *mem;
   uint64_t offset;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(wvk_buffer, vk.base, VkBuffer, VK_OBJECT_TYPE_BUFFER)

/* wink_vk_rpc_gen.py's LOCAL_WHEN predicates for vkBindBufferMemory and
 * vkBindBufferMemory2 (wvk_buffer.c). */
bool wvk_bind_buffer_memory_ready(VkDeviceMemory memory);
bool wvk_bind_buffer_memory2_ready(uint32_t count,
                                   const VkBindBufferMemoryInfo *infos);

#endif
