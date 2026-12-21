/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 *
 * What both wink drivers call themselves:
 *
 *   wink OpenGL 4.6 on WebGPU (intel xe-lpg, browser)
 *   wink Vulkan 1.3 on WebGPU (Apple M2, Metal)
 *
 * the API and its version, then the WebGPU device and what WebGPU runs on.
 */
#ifndef WINK_DEVICE_NAME_H
#define WINK_DEVICE_NAME_H

#include <webgpu/webgpu.h>

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static inline int
wink_string_view_len(WGPUStringView sv)
{
   if (!sv.data)
      return 0;
   return sv.length == WGPU_STRLEN ? (int)strlen(sv.data) : (int)sv.length;
}

static inline const char *
wink_backend_name(WGPUBackendType type)
{
   switch (type) {
   case WGPUBackendType_Metal: return "Metal";
   case WGPUBackendType_Vulkan: return "Vulkan";
   case WGPUBackendType_D3D12: return "D3D12";
   case WGPUBackendType_D3D11: return "D3D11";
   case WGPUBackendType_OpenGL: return "OpenGL";
   case WGPUBackendType_OpenGLES: return "OpenGL ES";
   case WGPUBackendType_Null: return "null";
   /* A browser does not say which. */
   default: return "browser";
   }
}

/* The device in a few words. A browser keeps its name to itself, and says at
 * most the vendor and the architecture. */
static inline void
wink_device_name(char *out, size_t size, const WGPUAdapterInfo *info)
{
   const WGPUStringView name =
      wink_string_view_len(info->device) ? info->device : info->description;
   if (wink_string_view_len(name)) {
      snprintf(out, size, "%.*s", wink_string_view_len(name), name.data);
      return;
   }
   const int vendor = wink_string_view_len(info->vendor);
   const int architecture = wink_string_view_len(info->architecture);
   if (vendor || architecture)
      snprintf(out, size, "%.*s%s%.*s", vendor, vendor ? info->vendor.data : "",
               vendor && architecture ? " " : "", architecture,
               architecture ? info->architecture.data : "");
   else
      snprintf(out, size, "unknown device");
}

/* `api` is "OpenGL", "Vulkan 1.3" and so on. */
static inline void
wink_driver_name(char *out, size_t size, const char *api, const WGPUAdapterInfo *info)
{
   char device[160];
   wink_device_name(device, sizeof(device), info);
   snprintf(out, size, "wink %s on WebGPU (%s, %s)", api, device, wink_backend_name(info->backendType));
}

/* Everything WebGPU says of the device, for the log. */
static inline void
wink_adapter_details(char *out, size_t size, const WGPUAdapterInfo *info)
{
   snprintf(out, size, "vendor \"%.*s\" architecture \"%.*s\" device \"%.*s\" description \"%.*s\" backend %s ids %04x:%04x",
            wink_string_view_len(info->vendor), info->vendor.data ? info->vendor.data : "",
            wink_string_view_len(info->architecture), info->architecture.data ? info->architecture.data : "",
            wink_string_view_len(info->device), info->device.data ? info->device.data : "",
            wink_string_view_len(info->description), info->description.data ? info->description.data : "",
            wink_backend_name(info->backendType), info->vendorID, info->deviceID);
}

#endif
