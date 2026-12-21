/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 *
 * A thousand draws a pass, a cell of the image each, as Minecraft issues
 * them, every cell checked and the submits timed:
 *
 *   sets      a new descriptor set for every draw, its uniform buffer the
 *             next 256 bytes of one buffer
 *   dynamic   one set, and a dynamic offset for every draw
 *   sections  one set, and a vertex buffer slice for every draw
 *   same      a multi-draw's commands as draws of their own
 *   multi     vkCmdDrawMultiIndexedEXT
 *   fans      the same of triangle fans, which the driver makes lists of
 *   mixed     two pipelines, two sets, blend constants and scissors taken in
 *             turn: what one draw set, the next must not keep
 *
 * All of it is one render pass, and but for the fans must be one of
 * WebGPU's too: a pass a draw is what the uniform buffer's place in its memory once made of it.
 */
#include "wvk_test.h"

#include "cells_frag.h"
#include "cells_vert.h"

#include <time.h>

enum { COLUMNS = 40, ROWS = 25, CELL = 4, CELLS = COLUMNS * ROWS, W = COLUMNS * CELL, H = ROWS * CELL,
       FRAMES = 12 };

enum mode { SETS, DYNAMIC, SECTIONS, SAME, MULTI, FANS, MIXED, MODES };
static const char *const names[] = { "sets", "dynamic", "sections", "same", "multi", "fans", "mixed" };

#ifdef __EMSCRIPTEN__
void wvk_census_line(char *line, size_t size, uint32_t frames);
#endif

/* WebGPU's render passes since the last call, or -1. */
static double
passes_since(void)
{
   double passes = -1;
#ifdef __EMSCRIPTEN__
   char line[1024];
   wvk_census_line(line, sizeof(line), 1);
   const char *at = strstr(line, " passes");
   while (at && at > line && at[-1] != ' ')
      --at;
   if (at)
      passes = atof(at);
#endif
   return passes;
}

static double
now_ms(void)
{
   struct timespec t;
   clock_gettime(CLOCK_MONOTONIC, &t);
   return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void
cell_color(int i, uint8_t rgb[3])
{
   rgb[0] = (uint8_t)(i * 37 + 11);
   rgb[1] = (uint8_t)(i * 91 + 5);
   rgb[2] = (uint8_t)(i * 13 + 60);
}

static VkPipeline
make_pipeline(VkPipelineLayout layout, VkShaderModule vs, VkShaderModule fs, VkPrimitiveTopology topology, bool constant)
{
   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkPipelineShaderStageCreateInfo stages[] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
   };
   const VkVertexInputAttributeDescription attrs[] = {
      { .location = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 0 },
      { .location = 1, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 8 },
   };
   const VkDynamicState dynamic[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                      VK_DYNAMIC_STATE_BLEND_CONSTANTS };
   VkPipeline pipeline;
   VK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &(VkGraphicsPipelineCreateInfo){
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &(VkPipelineRenderingCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1, .pColorAttachmentFormats = &format,
      },
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &(VkPipelineVertexInputStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = 1,
         .pVertexBindingDescriptions = &(VkVertexInputBindingDescription){ .stride = 5 * sizeof(float) },
         .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = attrs,
      },
      .pInputAssemblyState = &(VkPipelineInputAssemblyStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = topology,
      },
      .pViewportState = &(VkPipelineViewportStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .scissorCount = 1,
      },
      .pRasterizationState = &(VkPipelineRasterizationStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1.0f,
      },
      .pMultisampleState = &(VkPipelineMultisampleStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      },
      .pColorBlendState = &(VkPipelineColorBlendStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1,
         .pAttachments = &(VkPipelineColorBlendAttachmentState){
            .blendEnable = constant,
            .srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR, .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
            .colorWriteMask = 0xf,
         },
      },
      .pDynamicState = &(VkPipelineDynamicStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = 3, .pDynamicStates = dynamic,
      },
      .layout = layout,
   }, NULL, &pipeline));
   return pipeline;
}

int
main(void)
{
   const char *extensions[] = { "VK_KHR_portability_subset", "VK_KHR_dynamic_rendering", "VK_EXT_multi_draw" };
   VkPhysicalDeviceMultiDrawFeaturesEXT multi = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT, .multiDraw = VK_TRUE,
   };
   VkPhysicalDeviceDynamicRenderingFeatures rendering = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, .pNext = &multi,
      .dynamicRendering = VK_TRUE,
   };
   test_init(3, extensions, &(VkPhysicalDeviceFeatures2){
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &rendering });
   PFN_vkCmdBeginRenderingKHR begin_rendering =
      (PFN_vkCmdBeginRenderingKHR)vkGetDeviceProcAddr(dev, "vkCmdBeginRenderingKHR");
   PFN_vkCmdEndRenderingKHR end_rendering =
      (PFN_vkCmdEndRenderingKHR)vkGetDeviceProcAddr(dev, "vkCmdEndRenderingKHR");
   PFN_vkCmdDrawMultiIndexedEXT draw_multi =
      (PFN_vkCmdDrawMultiIndexedEXT)vkGetDeviceProcAddr(dev, "vkCmdDrawMultiIndexedEXT");

   /* Every cell's quad in its colour, then all of them in white. */
   struct buffer vertices = make_buffer(2 * CELLS * 4 * 20, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, HOST);
   struct buffer indices = make_buffer(20, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, HOST);
   struct buffer uniforms = make_buffer_at((CELLS + 2) * 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, HOST, PACKED);
   struct buffer out = make_buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, HOST);
   memcpy(indices.map, (const uint16_t[10]){ 0, 1, 2, 0, 2, 3, 0, 1, 2, 3 }, 20);
   float *v = vertices.map;
   for (int white = 0; white < 2; ++white) {
      for (int i = 0; i < CELLS; ++i) {
         uint8_t rgb[3];
         cell_color(i, rgb);
         const float x0 = -1 + 2.0f * (i % COLUMNS) / COLUMNS, x1 = x0 + 2.0f / COLUMNS;
         const float y0 = -1 + 2.0f * (i / COLUMNS) / ROWS, y1 = y0 + 2.0f / ROWS;
         const float xy[4][2] = { { x0, y0 }, { x1, y0 }, { x1, y1 }, { x0, y1 } };
         for (int k = 0; k < 4; ++k) {
            *v++ = xy[k][0];
            *v++ = xy[k][1];
            for (int c = 0; c < 3; ++c)
               *v++ = white ? 1.0f : rgb[c] / 255.0f;
         }
      }
   }
   /* Each cell's colour; then white, and red. */
   for (int i = 0; i < CELLS + 2; ++i) {
      uint8_t rgb[3];
      cell_color(i, rgb);
      float *u = (float *)((uint8_t *)uniforms.map + i * 256);
      for (int c = 0; c < 3; ++c)
         u[c] = i < CELLS ? rgb[c] / 255.0f : i == CELLS || !c;
      u[3] = 1;
   }

   struct image target = make_image(W, H, VK_FORMAT_R8G8B8A8_UNORM,
                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
   struct image white = make_image(1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
   const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   VkCommandBuffer cmd = begin();
   vkCmdClearColorImage(cmd, white.image, VK_IMAGE_LAYOUT_GENERAL,
                        &(VkClearColorValue){ .float32 = { 1, 1, 1, 1 } }, 1, &range);
   submit_and_wait(cmd);
   VkSampler sampler;
   VK(vkCreateSampler(dev, &(VkSamplerCreateInfo){ .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO }, NULL, &sampler));

   VkDescriptorSetLayout set_layouts[2];
   VkPipelineLayout layouts[2];
   VkPipeline pipelines[2], constant, fans;
   VkShaderModule vs = make_module(spv_cells_vert, sizeof(spv_cells_vert));
   VkShaderModule fs = make_module(spv_cells_frag, sizeof(spv_cells_frag));
   for (int dynamic = 0; dynamic < 2; ++dynamic) {
      VK(vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2,
         .pBindings = (const VkDescriptorSetLayoutBinding[]){
            { 0, dynamic ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
              VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
            { 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL },
         },
      }, NULL, &set_layouts[dynamic]));
      VK(vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
         .pSetLayouts = &set_layouts[dynamic],
      }, NULL, &layouts[dynamic]));
      pipelines[dynamic] = make_pipeline(layouts[dynamic], vs, fs, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
   }
   constant = make_pipeline(layouts[0], vs, fs, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, true);
   fans = make_pipeline(layouts[0], vs, fs, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, false);
   VkDescriptorPool sets_pool;
   VK(vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = CELLS + 2, .poolSizeCount = 3,
      .pPoolSizes = (const VkDescriptorPoolSize[]){
         { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, CELLS + 2 }, { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1 },
         { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, CELLS + 2 },
      },
   }, NULL, &sets_pool));

   VkMultiDrawIndexedInfoEXT commands[CELLS], fan_commands[CELLS];
   for (int i = 0; i < CELLS; ++i) {
      commands[i] = (VkMultiDrawIndexedInfoEXT){ 0, 6, i * 4 };
      fan_commands[i] = (VkMultiDrawIndexedInfoEXT){ 6, 4, i * 4 };
   }

   for (enum mode mode = 0; mode < MODES; ++mode) {
      double times[FRAMES], record = 0;
      passes_since();
      for (int frame = 0; frame < FRAMES; ++frame) {
         VK(vkResetDescriptorPool(dev, sets_pool, 0));
         const double t0 = now_ms();
         cmd = begin();
         vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                              0, 0, NULL, 0, NULL, 1, &(VkImageMemoryBarrier){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL, .image = target.image, .subresourceRange = range,
         });
         begin_rendering(cmd, &(VkRenderingInfo){
            .sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = { { 0, 0 }, { W, H } }, .layerCount = 1,
            .colorAttachmentCount = 1,
            .pColorAttachments = &(VkRenderingAttachmentInfo){
               .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = target.view,
               .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
               .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            },
         });
         vkCmdSetViewport(cmd, 0, 1, &(VkViewport){ 0, 0, W, H, 0, 1 });
         vkCmdSetScissor(cmd, 0, 1, &(VkRect2D){ { 0, 0 }, { W, H } });
         vkCmdBindIndexBuffer(cmd, indices.buffer, 0, VK_INDEX_TYPE_UINT16);
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mode == FANS ? fans : pipelines[mode == DYNAMIC]);
         const bool tinted = mode == SETS || mode == DYNAMIC;
         const VkDeviceSize whites = CELLS * 4 * 20;
         vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.buffer, &(VkDeviceSize){ tinted ? whites : 0 });

         VkDescriptorSet set[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
         const int set_count = mode == SETS ? CELLS : mode == MIXED ? 2 : 1;
         for (int i = 0; i < set_count; ++i) {
            VkDescriptorSet s;
            VK(vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){
               .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = sets_pool,
               .descriptorSetCount = 1, .pSetLayouts = &set_layouts[mode == DYNAMIC],
            }, &s));
            const VkDeviceSize at = mode == SETS ? i : mode == DYNAMIC ? 0 : CELLS + i;
            vkUpdateDescriptorSets(dev, 2, (const VkWriteDescriptorSet[]){
               { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = 0,
                 .descriptorCount = 1,
                 .descriptorType = mode == DYNAMIC ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                                                   : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                 .pBufferInfo = &(VkDescriptorBufferInfo){ uniforms.buffer, at * 256, 16 } },
               { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = 1,
                 .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                 .pImageInfo = &(VkDescriptorImageInfo){ sampler, white.view, VK_IMAGE_LAYOUT_GENERAL } },
            }, 0, NULL);
            if (mode == SETS) {
               vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layouts[0], 0, 1, &s, 0, NULL);
               vkCmdDrawIndexed(cmd, 6, 1, 0, i * 4, 0);
            } else {
               set[i] = s;
            }
         }
         if (mode != SETS && mode != DYNAMIC)
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layouts[0], 0, 1, &set[0], 0, NULL);
         if (mode == MULTI || mode == FANS)
            draw_multi(cmd, CELLS, mode == FANS ? fan_commands : commands, 1, 0, sizeof(commands[0]), NULL);
         for (int i = 0; i < CELLS && mode != SETS && mode != MULTI && mode != FANS; ++i) {
            if (mode == DYNAMIC) {
               vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layouts[1], 0, 1, &set[0], 1,
                                       &(uint32_t){ i * 256 });
            } else if (mode == SECTIONS) {
               vkCmdBindVertexBuffers(cmd, 0, 1, &vertices.buffer, &(VkDeviceSize){ i * 4 * 20 });
            } else if (mode == MIXED) {
               /* Of 1 the red set; of 2 half the cell; of 3 the constant's
                * blending, green or blue in turn. */
               vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layouts[0], 0, 1, &set[i % 4 == 1],
                                       0, NULL);
               const VkRect2D half = { { i % COLUMNS * CELL, 0 }, { CELL / 2, H } };
               vkCmdSetScissor(cmd, 0, 1, i % 4 == 2 ? &half : &(VkRect2D){ { 0, 0 }, { W, H } });
               vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, i % 4 == 3 ? constant : pipelines[0]);
               if (i % 4 == 3)
                  vkCmdSetBlendConstants(cmd, (const float[4]){ 0, i % 8 == 3, i % 8 != 3, 1 });
            }
            vkCmdDrawIndexed(cmd, 6, 1, 0, mode == SECTIONS ? 0 : i * 4, 0);
         }
         end_rendering(cmd);
         vkCmdCopyImageToBuffer(cmd, target.image, VK_IMAGE_LAYOUT_GENERAL, out.buffer, 1, &(VkBufferImageCopy){
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = { W, H, 1 } });
         VK(vkEndCommandBuffer(cmd));
         VkFence fence;
         VK(vkCreateFence(dev, &(VkFenceCreateInfo){ .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &fence));
         const double t1 = now_ms();
         VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
         }, fence));
         times[frame] = now_ms() - t1;
         record += t1 - t0;
         VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
         vkDestroyFence(dev, fence, NULL);
         vkFreeCommandBuffers(dev, pool, 1, &cmd);

         if (frame && frame != FRAMES - 1)
            continue;
         int bad = 0, first = -1;
         for (int i = 0; i < CELLS; ++i) {
            uint8_t rgb[3];
            cell_color(i, rgb);
            for (int right = 0; right < 2; ++right) {
               const uint8_t *p = (const uint8_t *)out.map +
                                  ((i / COLUMNS * CELL + 2) * W + i % COLUMNS * CELL + right * (CELL - 1)) * 4;
               int want[3] = { rgb[0], rgb[1], rgb[2] };
               if (mode == MIXED) {
                  const int k = i % 4;
                  want[0] *= k != 3 && !(k == 2 && right);
                  want[1] *= k != 1 && !(k == 2 && right) && !(k == 3 && i % 8 != 3);
                  want[2] *= k != 1 && !(k == 2 && right) && !(k == 3 && i % 8 == 3);
               }
               if (!near(p[0], want[0]) || !near(p[1], want[1]) || !near(p[2], want[2])) {
                  ++bad;
                  if (first < 0)
                     first = i;
               }
            }
         }
         CHECK(!bad, "%s, frame %d: %d half cells wrong, the first in cell %d", names[mode], frame, bad, first);
      }
      const double passes = passes_since() / FRAMES;
      /* A fan's list of indices is made in a compute pass before it. */
      CHECK(passes <= 1 || mode == FANS, "%s: %.1f render passes for one", names[mode], passes);
      /* The median, of the frames after the first. */
      for (int i = 1; i < FRAMES; ++i) {
         for (int j = i; j > 1 && times[j] < times[j - 1]; --j) {
            const double t = times[j];
            times[j] = times[j - 1];
            times[j - 1] = t;
         }
      }
      printf("%s: submit %.2f ms, recorded in %.2f ms\n", names[mode], times[FRAMES / 2], record / FRAMES);
   }

   vkDestroyDescriptorPool(dev, sets_pool, NULL);
   vkDestroyPipeline(dev, constant, NULL);
   vkDestroyPipeline(dev, fans, NULL);
   for (int i = 0; i < 2; ++i) {
      vkDestroyPipeline(dev, pipelines[i], NULL);
      vkDestroyPipelineLayout(dev, layouts[i], NULL);
      vkDestroyDescriptorSetLayout(dev, set_layouts[i], NULL);
   }
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs, NULL);
   vkDestroySampler(dev, sampler, NULL);
   free_image(&target);
   free_image(&white);
   free_buffer(&vertices);
   free_buffer(&indices);
   free_buffer(&uniforms);
   free_buffer(&out);
   return test_finish();
}
