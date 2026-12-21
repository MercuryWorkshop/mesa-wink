/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 *
 * One set of every descriptor there is, written after it is bound, of
 * which each shader reads a few by constants: Iris's "descriptor heap".
 *
 *   - the limits and the layout Iris looks for, found as it does
 *   - a texture chosen as it runs among a constant array's; a vertex
 *     shader's texture; swizzles of both, which are the set's records'
 *   - a geometry shader that reads the set too
 *   - descriptors written again between draws' submits
 *   - a dispatch that writes one buffer as two of the set's, after buffers
 *     of more memories than are merged
 *   - a shader of more than WebGPU can bind fails at its pipeline
 *   - a buffer of 440 MiB, which Iris's shader packs have
 */
#include "wvk_test.h"

#include "heap_comp.h"
#include "heap_frag.h"
#include "heap_geom.h"
#include "heap_vert.h"
#include "unbound_frag.h"

enum { W = 64, H = 16, SAMPLERS = 128, BUFFERS = 128, UNIFORMS = 15, STORAGE_IMAGES = 16 };

static VkDescriptorSetLayoutCreateInfo
layout_info(uint32_t images, VkDescriptorSetLayoutBinding *b, VkDescriptorBindingFlags *f,
            VkDescriptorSetLayoutBindingFlagsCreateInfo *flags)
{
   const struct { VkDescriptorType type; uint32_t count; } of[5] = {
      { VK_DESCRIPTOR_TYPE_SAMPLER, SAMPLERS }, { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, images },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, BUFFERS }, { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, UNIFORMS },
      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, STORAGE_IMAGES },
   };
   for (uint32_t i = 0; i < 5; ++i) {
      b[i] = (VkDescriptorSetLayoutBinding){ i, of[i].type, of[i].count, VK_SHADER_STAGE_ALL, NULL };
      f[i] = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
   }
   *flags = (VkDescriptorSetLayoutBindingFlagsCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, .bindingCount = 5, .pBindingFlags = f,
   };
   return (VkDescriptorSetLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = flags,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, .bindingCount = 5, .pBindings = b,
   };
}

static bool
supported(uint32_t images)
{
   VkDescriptorSetLayoutBinding b[5];
   VkDescriptorBindingFlags f[5];
   VkDescriptorSetLayoutBindingFlagsCreateInfo flags;
   const VkDescriptorSetLayoutCreateInfo info = layout_info(images, b, f, &flags);
   VkDescriptorSetLayoutSupport support = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT };
   vkGetDescriptorSetLayoutSupport(dev, &info, &support);
   return support.supported;
}

static VkResult
make_pipeline(VkPipelineLayout layout, VkShaderModule vs, VkShaderModule gs, VkShaderModule fs, VkPipeline *pipeline)
{
   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkDynamicState dynamic[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
   return vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1, .pColorAttachmentFormats = &format,
      },
      .stageCount = gs ? 3 : 2,
      .pStages = (const VkPipelineShaderStageCreateInfo[]){
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_GEOMETRY_BIT, .module = gs, .pName = "main" },
      },
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1 },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1.0f },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT },
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1,
         .pAttachments = &(VkPipelineColorBlendAttachmentState){ .colorWriteMask = 0xf } },
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 2,
         .pDynamicStates = dynamic },
      .layout = layout,
   }, NULL, pipeline);
}

static void
write_image(VkDescriptorSet set, uint32_t element, VkImageView view)
{
   vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 1, .dstArrayElement = element,
      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &(VkDescriptorImageInfo){ .imageView = view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL },
   }, 0, NULL);
}

static void
write_buffer(VkDescriptorSet set, uint32_t element, VkBuffer buffer, VkDeviceSize offset)
{
   vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 2, .dstArrayElement = element,
      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &(VkDescriptorBufferInfo){ buffer, offset, 16 },
   }, 0, NULL);
}

static void
test_written_twice(VkDescriptorSet set, VkPipelineLayout layout)
{
   struct buffer others[6];
   for (uint32_t i = 0; i < 6; ++i) {
      others[i] = make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, HOST);
      memset(others[i].map, 0x55, 16);
      write_buffer(set, i, others[i].buffer, 0);
   }
   struct buffer both = make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, HOST);
   memcpy(both.map, (const uint32_t[4]){ 10, 20, 30, 40 }, 16);
   write_buffer(set, 100, both.buffer, 0);
   write_buffer(set, 101, both.buffer, 0);
   VkShaderModule cs = make_module(spv_heap_comp, sizeof(spv_heap_comp));
   VkPipeline pipeline;
   VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &(VkComputePipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                 .module = cs, .pName = "main" },
      .layout = layout }, NULL, &pipeline));
   VkCommandBuffer cmd = begin();
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
   vkCmdDispatch(cmd, 1, 1, 1);
   submit_and_wait(cmd);
   const uint32_t *got = both.map;
   CHECK(got[0] == 11 && got[1] == 21 && got[2] == 31 && got[3] == 41, "a buffer written as two: %u %u %u %u", got[0], got[1],
         got[2], got[3]);
   vkDestroyPipeline(dev, pipeline, NULL);
   vkDestroyShaderModule(dev, cs, NULL);
   free_buffer(&both);
   for (uint32_t i = 0; i < 6; ++i)
      free_buffer(&others[i]);
}

static void
test_large_buffer(void)
{
   const VkDeviceSize size = 440611920;
   struct buffer large = make_buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                              VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   struct buffer out = make_buffer(16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, HOST);
   VkCommandBuffer cmd = begin();
   vkCmdFillBuffer(cmd, large.buffer, size - 16, 16, 0x12345678);
   vkCmdCopyBuffer(cmd, large.buffer, out.buffer, 1, &(VkBufferCopy){ size - 16, 0, 16 });
   submit_and_wait(cmd);
   CHECK(((const uint32_t *)out.map)[3] == 0x12345678, "the end of a 440 MiB buffer is 0x%08x",
         ((const uint32_t *)out.map)[3]);
   free_buffer(&large);
   free_buffer(&out);
}

int
main(void)
{
   const char *extensions[] = { "VK_KHR_portability_subset", "VK_KHR_dynamic_rendering" };
   VkPhysicalDeviceVulkan12Features vk12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
      .runtimeDescriptorArray = VK_TRUE, .descriptorBindingPartiallyBound = VK_TRUE,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingStorageImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE,
      .descriptorBindingUniformBufferUpdateAfterBind = VK_TRUE,
   };
   VkPhysicalDeviceDynamicRenderingFeatures rendering = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, .pNext = &vk12, .dynamicRendering = VK_TRUE,
   };
   test_init(2, extensions, &(VkPhysicalDeviceFeatures2){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &rendering,
      .features = { .shaderSampledImageArrayDynamicIndexing = VK_TRUE, .geometryShader = VK_TRUE } });
   PFN_vkCmdBeginRenderingKHR begin_rendering =
      (PFN_vkCmdBeginRenderingKHR)vkGetDeviceProcAddr(dev, "vkCmdBeginRenderingKHR");
   PFN_vkCmdEndRenderingKHR end_rendering =
      (PFN_vkCmdEndRenderingKHR)vkGetDeviceProcAddr(dev, "vkCmdEndRenderingKHR");

   VkPhysicalDeviceDescriptorIndexingProperties p = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES };
   vkGetPhysicalDeviceProperties2(pdev, &(VkPhysicalDeviceProperties2){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p });
#define LEAST(a, b) ((a) < (b) ? (a) : (b))
   const uint32_t samplers = LEAST(p.maxPerStageDescriptorUpdateAfterBindSamplers,
                                   p.maxDescriptorSetUpdateAfterBindSamplers);
   const uint32_t buffers = LEAST(p.maxPerStageDescriptorUpdateAfterBindStorageBuffers,
                                  p.maxDescriptorSetUpdateAfterBindStorageBuffers);
   const uint32_t sampled = LEAST(p.maxPerStageDescriptorUpdateAfterBindSampledImages,
                                  p.maxDescriptorSetUpdateAfterBindSampledImages);
   const uint32_t all = LEAST(p.maxPerStageUpdateAfterBindResources - 32,
                              p.maxUpdateAfterBindDescriptorsInAllPools / 3);
   CHECK(samplers >= 160 && buffers >= 128 && sampled > 32 && all > 128 + BUFFERS + UNIFORMS + STORAGE_IMAGES,
         "limits of %u samplers, %u storage buffers, %u sampled images, %u resources", samplers, buffers, sampled, all);
   /* As many images as the layout has room for. */
   uint32_t images = 0, too_many = 2049;
   while (too_many - images > 1) {
      const uint32_t mid = (images + too_many) / 2;
      if (supported(mid))
         images = mid;
      else
         too_many = mid;
   }
   printf("%u sampled images in the set\n", images);
   CHECK(images > 301, "room for %u images", images);
   if (failures)
      return test_finish();

   VkDescriptorSetLayoutBinding b[5];
   VkDescriptorBindingFlags f[5];
   VkDescriptorSetLayoutBindingFlagsCreateInfo flags;
   const VkDescriptorSetLayoutCreateInfo info = layout_info(images, b, f, &flags);
   VkDescriptorSetLayout set_layout;
   VK(vkCreateDescriptorSetLayout(dev, &info, NULL, &set_layout));
   VkPipelineLayout layout;
   VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &set_layout,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &(VkPushConstantRange){ VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8 },
   }, NULL, &layout));
   VkDescriptorPoolSize sizes[5];
   for (uint32_t i = 0; i < 5; ++i)
      sizes[i] = (VkDescriptorPoolSize){ b[i].descriptorType, b[i].descriptorCount };
   VkDescriptorPool sets;
   VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, .maxSets = 1, .poolSizeCount = 5, .pPoolSizes = sizes,
   }, NULL, &sets));
   VkDescriptorSet set;
   VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = sets, .descriptorSetCount = 1,
      .pSetLayouts = &set_layout,
   }, &set));

   VkShaderModule vs = make_module(spv_heap_vert, sizeof(spv_heap_vert));
   VkShaderModule fs = make_module(spv_heap_frag, sizeof(spv_heap_frag));
   VkShaderModule bad = make_module(spv_unbound_frag, sizeof(spv_unbound_frag));
   VkShaderModule gs = make_module(spv_heap_geom, sizeof(spv_heap_geom));
   VkPipeline pipeline = VK_NULL_HANDLE, with_gs = VK_NULL_HANDLE, none = VK_NULL_HANDLE;
   VK(make_pipeline(layout, vs, VK_NULL_HANDLE, fs, &pipeline));
   VK(make_pipeline(layout, vs, gs, fs, &with_gs));
   const VkResult refused = make_pipeline(layout, vs, VK_NULL_HANDLE, bad, &none);
   CHECK(refused != VK_SUCCESS, "a pipeline of a shader that indexes the whole set");

   /* Four textures of a quarter of red, and each a colour of its own in
    * green and blue that its view swaps; what the vertex shader adds; the
    * number the fragment shader looks for. */
   const float colors[6][4] = { { .25f, 1, 0, 1 }, { .25f, 0, 1, 1 }, { .25f, 1, 1, 1 }, { .25f, 0, 0, 1 },
                                { .25f, 0, 0, 1 }, { .25f, .5f, 0, 1 } };
   const uint32_t at[5] = { 3, 150, 299, 300, 301 };
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
   const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   struct image textures[6], id = make_image(1, 1, VK_FORMAT_R32_UINT, usage);
   VkImageView views[6];
   VkCommandBuffer cmd = begin();
   for (int i = 0; i < 6; ++i) {
      textures[i] = make_image(4, 4, VK_FORMAT_R8G8B8A8_UNORM, usage);
      VkClearColorValue c;
      memcpy(c.float32, colors[i], sizeof(c.float32));
      vkCmdClearColorImage(cmd, textures[i].image, VK_IMAGE_LAYOUT_GENERAL, &c, 1, &range);
      /* The vertex shader's has its red in green alone. */
      VK(vkCreateImageView(dev, &(VkImageViewCreateInfo){
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = textures[i].image,
         .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM, .subresourceRange = range,
         .components = i == 4 ? (VkComponentMapping){ VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_R,
                                                      VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE }
                              : (VkComponentMapping){ VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_B,
                                                      VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_A },
      }, NULL, &views[i]));
   }
   vkCmdClearColorImage(cmd, id.image, VK_IMAGE_LAYOUT_GENERAL, &(VkClearColorValue){ .uint32 = { 77 } }, 1, &range);
   submit_and_wait(cmd);

   struct buffer rects = make_buffer(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, HOST);
   struct buffer tint = make_buffer(16, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, HOST);
   struct buffer out = make_buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, HOST);
   memcpy(rects.map, (const float[4]){ -1, -1, 2, 2 }, 16);
   memcpy(tint.map, (const float[4]){ 1, .5f, .5f, 1 }, 16);
   VkSampler sampler;
   VK(vkCreateSampler(dev, &(VkSamplerCreateInfo){ .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO }, NULL, &sampler));
   struct image target = make_image(W, H, VK_FORMAT_R8G8B8A8_UNORM,
                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

   /* The last frame is the second's, through the geometry shader. */
   for (int frame = 0; frame < 3; ++frame) {
      cmd = begin();
      begin_rendering(cmd, &(VkRenderingInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { { 0, 0 }, { W, H } }, .layerCount = 1,
         .colorAttachmentCount = 1,
         .pColorAttachments = &(VkRenderingAttachmentInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = target.view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE },
      });
      vkCmdSetViewport(cmd, 0, 1, &(VkViewport){ 0, 0, W, H, 0, 1 });
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, frame == 2 ? with_gs : pipeline);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, NULL);
      for (uint32_t i = 0; i < 4; ++i) {
         vkCmdSetScissor(cmd, 0, 1, &(VkRect2D){ { i * W / 4, 0 }, { W / 4, H } });
         vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4, &i);
         vkCmdDraw(cmd, 4, 1, 0, 0);
      }
      end_rendering(cmd);
      vkCmdCopyImageToBuffer(cmd, target.image, VK_IMAGE_LAYOUT_GENERAL, out.buffer, 1, &(VkBufferImageCopy){
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { W, H, 1 } });
      /* Bound already, and written now; then one of them again. */
      if (!frame) {
         for (int i = 0; i < 5; ++i)
            write_image(set, at[i], views[i]);
         write_image(set, 200, id.view);
         const uint32_t used[4] = { 90, 100, 101, 5 };
         for (int i = 0; i < 4; ++i) {
            vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){
               .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 0,
               .dstArrayElement = used[i], .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
               .pImageInfo = &(VkDescriptorImageInfo){ .sampler = sampler } }, 0, NULL);
         }
         vkUpdateDescriptorSets(dev, 2, (const VkWriteDescriptorSet[]){
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 2, .dstArrayElement = 77,
              .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              .pBufferInfo = &(VkDescriptorBufferInfo){ rects.buffer, 0, 16 } },
            { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = 3, .dstArrayElement = 9,
              .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              .pBufferInfo = &(VkDescriptorBufferInfo){ tint.buffer, 0, 16 } },
         }, 0, NULL);
      } else if (frame == 1) {
         write_image(set, at[1], views[5]);
      }
      submit_and_wait(cmd);
      for (int i = 0; i < 4; ++i) {
         const uint8_t *got = (const uint8_t *)out.map + (H / 2 * W + i * W / 4 + W / 8) * 4;
         const float *c = colors[frame && i == 1 ? 5 : i];
         /* Red as it is, green and blue swapped and halved, a quarter of
          * green the vertex shader's. */
         const int want[4] = { 64, (int)(c[2] * 127.5f + 63.75f), (int)(c[1] * 127.5f), 255 };
         CHECK(near(got[0], want[0]) && near(got[1], want[1]) && near(got[2], want[2]) && near(got[3], want[3]),
               "frame %d, texture %d: %d %d %d %d, not %d %d %d %d", frame, i, got[0], got[1], got[2], got[3], want[0],
               want[1], want[2], want[3]);
      }
   }

   test_written_twice(set, layout);
   test_large_buffer();

   for (int i = 0; i < 6; ++i) {
      vkDestroyImageView(dev, views[i], NULL);
      free_image(&textures[i]);
   }
   free_image(&id);
   free_image(&target);
   free_buffer(&rects);
   free_buffer(&tint);
   free_buffer(&out);
   vkDestroySampler(dev, sampler, NULL);
   vkDestroyPipeline(dev, pipeline, NULL);
   vkDestroyPipeline(dev, with_gs, NULL);
   vkDestroyShaderModule(dev, gs, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs, NULL);
   vkDestroyShaderModule(dev, bad, NULL);
   vkDestroyDescriptorPool(dev, sets, NULL);
   vkDestroyPipelineLayout(dev, layout, NULL);
   vkDestroyDescriptorSetLayout(dev, set_layout, NULL);
   return test_finish();
}
