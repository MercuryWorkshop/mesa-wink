/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 *
 * The driver's own NIR passes, besides wvk_shader.c's.
 */
#ifndef WVK_NIR_H
#define WVK_NIR_H

#include "compiler/nir/nir.h"
#include "vulkan/vulkan_core.h"

struct nir_builder;

/* The descriptors whose records a shader reads, set << 10 | slot, in the
 * order the push binding has them: only those, as sets may be far bigger
 * than what a shader uses of them. After those of the draw's fragment
 * shader for one that runs as a vertex shader, from where the driver's
 * data says (WVK_DRIVER_RECORDS). */
struct wvk_records {
   uint16_t *slots;
   uint32_t count, capacity;
   bool vertex;
};

/* Where among them the record of binding `slot` of `group` is, in words. */
uint32_t wvk_records_place(struct wvk_records *records, uint32_t group, uint32_t slot);

/* Word `word` of the record of binding `slot` of `group` (see
 * wvk_descriptor_set_layout.h, WVK_META_OFFSET); `meta` is where each
 * group's records start, in words. */
nir_def *wvk_nir_load_meta(struct nir_builder *b, struct wvk_records *records, uint32_t group, uint32_t slot,
                           uint32_t word);

/* Cooperative matrices as arrays of the one invocation that is a subgroup
 * (wvk_nir_cmat.c): before variable copies are lowered. */
bool wvk_nir_lower_cooperative_matrix(nir_shader *nir);

/* bfloat16's and 8-bit floats' conversions to and from 32-bit floats, as
 * integer arithmetic of their bits (wvk_nir_minifloats.c). */
bool wvk_nir_lower_minifloats(nir_shader *nir);

/* Tile image reads, and reads of input attachments that are the pass's
 * colour attachments, as framebuffer fetches of the attachments whose
 * formats `formats` has (wvk_nir_fetch.c): which locations the shader
 * reads of tile images, and which input attachments, gathered too. */
bool wvk_nir_lower_framebuffer_fetch(nir_shader *nir, const uint32_t *formats, const uint8_t *inputs,
                                     const uint8_t *color_map, uint8_t *tile_reads, uint8_t *input_reads);
/* Whether an attachment of the format can be read so. */
struct wvk_physical_device;
bool wvk_nir_fetchable(const struct wvk_physical_device *pdev, VkFormat format);
/* The components a fetch of an attachment of the format is, and the
 * shader's output to it. */
unsigned wvk_nir_fetch_components(VkFormat format);

/* Coarse shading (VK_KHR_fragment_shading_rate) of a fragment shader
 * (wvk_nir_fsr.c): whether it is done, of the pipeline's rate and
 * combiner ops in the driver's data (else gl_ShadingRateEXT is 1x1's
 * alone); the location + 1 of the varying of the primitive's rate (0:
 * none, 1x1); and what builds the attachment's rate at the pixel (NULL:
 * none, 1x1). */
struct wvk_fsr_options {
   bool enabled;
   uint8_t varying;
   nir_def *(*attachment)(struct nir_builder *b, const void *data);
   const void *data;
};
bool wvk_nir_lower_fragment_shading_rate(nir_shader *nir, const struct wvk_fsr_options *options);

/* 64-bit atomics on buffers and shared memory, as 32-bit accesses under a
 * lock (wvk_nir_atomic64.c): after their explicit io. */
bool wvk_nir_lower_atomic64(nir_shader *nir);

/* Texel buffers as storage buffers, their format as their records say. */
bool wvk_nir_lower_texel_buffers(nir_shader *nir, struct wvk_records *records);

/* Views' swizzles, as their records say. */
bool wvk_nir_lower_view_swizzles(nir_shader *nir, struct wvk_records *records);

/* What WebGPU's samplers cannot do, as samplers' records say: border
 * colours, mirroring once, LOD bias, unnormalized coordinates, and
 * sampling integer textures at all. */
bool wvk_nir_lower_samplers(nir_shader *nir, struct wvk_records *records, bool reductions);

/* Image accesses bounded by their views (robustImageAccess2), and null
 * views reading and querying zero (nullDescriptor), as records say. */
bool wvk_nir_lower_robust_images(nir_shader *nir, struct wvk_records *records, bool bounds, bool null);
/* A view's minimum LOD, where the device has them (VK_EXT_image_view_min_lod):
 * before the samplers' lowering. */
bool wvk_nir_lower_view_min_lod(nir_shader *nir, struct wvk_records *records);
/* The slices of 3D images storage views have (VK_EXT_image_sliced_view_of_3d,
 * and 2D views of 3D images): after the robust images' bounds. */
bool wvk_nir_lower_image_slices(nir_shader *nir, struct wvk_records *records);

/* Storage images shaders do atomics on, as their image's buffer of
 * texels (wvk_image.h), where their records say. */
bool wvk_nir_lower_image_atomics(nir_shader *nir, struct wvk_records *records);

/* Subgroups of one invocation (wvk_nir_subgroups.c). */
bool wvk_nir_lower_subgroups(nir_shader *nir);

/* 8- and 16-bit values as 32-bit words, but half floats of float
 * operations (wvk_nir_small_types.c). */
bool wvk_nir_widen_small_types(nir_shader *nir);


#endif
