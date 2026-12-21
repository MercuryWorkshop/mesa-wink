/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 *
 * Shaders: the runtime's vk_shader, compiled SPIR-V -> NIR -> WGSL with
 * the compiler the GL driver uses (src/wink/compiler). What is Vulkan's
 * here is getting vtn's NIR into the shape that compiler takes:
 *
 *   - every descriptor at its WebGPU binding: set N is @group(N), and each
 *     element of a Vulkan binding a binding of its own (see
 *     wvk_descriptor_set_layout.h)
 *   - combined image samplers taken apart into a texture and a sampler,
 *     which is all WGSL has
 *   - push constants read from a storage buffer at the driver's binding
 *
 * and saying what the shader uses, which is what the bind group layouts
 * of a pipeline are made of: a Vulkan set layout does not say whether a
 * texture is 2D or a cube, float or integer, and WebGPU insists.
 *
 * Of a pipeline's state, only vertex attributes WebGPU cannot step are
 * compiled in (pull_divided_attributes). WebGPU pipelines are made at the
 * draw, from the modules here and whatever the state is then.
 */
#include "wvk_shader.h"

#include "wvk_descriptor_set_layout.h"
#include "wvk_device.h"
#include "wvk_format.h"
#include "wvk_nir.h"
#include "wvk_physical_device.h"
#include "wvk_query.h"
#include "wvk_sampler.h"

#include "gex_wgpu_nir.h"

#include "vk_blend.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_builtin_builder.h"
#include "compiler/nir/nir_deref.h"
#include "compiler/nir/nir_lower_blend.h"
#include "compiler/nir/nir_serialize.h"
#include "compiler/nir/nir_xfb_info.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/format/u_format.h"
#include "util/u_dynarray.h"
#include "util/u_atomic.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "vk_format.h"
#include "vk_nir.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_ycbcr_conversion.h"
#include "vk_graphics_state.h"
#include "vk_pipeline.h"

#include <stdlib.h>

#ifdef WVK_HAVE_FLOAT64
#include "wvk_float64_spv.h"
#endif


void
wvk_init_nir_options(nir_shader_compiler_options *options)
{
   *options = *gex_wgpu_nir_options();
   /* InstanceIndex, the builtin, is instance_index, the builtin: both count
    * from firstInstance. GL's gl_InstanceID does not, which is why the GL
    * driver leaves this off. */
   options->instance_id_includes_base_index = true;
   /* Vulkan's provoking vertex is the first, as WGSL's: flat costs nothing
    * here. */
   options->io_options &= ~nir_io_always_interpolate_convergent_fs_inputs;
   /* Half floats in and out of words, for texel buffers and attributes:
    * the SPIR-V emitter has them, and lowered they would be 16-bit
    * integers, which WGSL does not have. */
   options->lower_pack_half_2x16 = false;
   options->lower_unpack_half_2x16 = false;
   /* Saturating arithmetic, which integer dot products have: SPIR-V's is
    * Intel's alone. */
   options->lower_uadd_sat = true;
   /* OpUMulExtended and friends, which the emitter has not. */
   options->lower_mul_high = true;
   options->lower_usub_sat = true;
   options->lower_iadd_sat = true;
}

static const nir_shader_compiler_options *
wvk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                    const struct vk_pipeline_robustness_state *rs)
{
   struct wvk_physical_device *pdev = container_of(vk_pdev, struct wvk_physical_device, vk);
   return &pdev->nir_options;
}

static struct spirv_to_nir_options
wvk_get_spirv_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                      const struct vk_pipeline_robustness_state *rs)
{
   /* Buffers through vulkan_resource_index, which zink's emitter turns
    * back into the variables; push constants as a variable, which becomes
    * a storage buffer. */
   return (struct spirv_to_nir_options){
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_logical,
      .shared_addr_format = nir_address_format_32bit_offset,
      .constant_addr_format = nir_address_format_32bit_index_offset,
   };
}

static void
optimize(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_undef);
   } while (progress);
}

static nir_def *driver_buffer(nir_builder *b, uint32_t binding);

/* vkCmdDispatchBase's base workgroup, from the driver's data: WebGPU's
 * workgroup ids start at zero. */
static bool
lower_base_workgroup_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_workgroup_id &&
       intr->intrinsic != nir_intrinsic_load_global_invocation_id &&
       intr->intrinsic != nir_intrinsic_load_base_workgroup_id)
      return false;
   if (intr->def.bit_size != 32 || intr->def.num_components != 3)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *base = nir_load_ssbo(b, 3, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH), nir_imm_int(b, WVK_DRIVER_BASE_GROUP),
                                 .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   if (intr->intrinsic == nir_intrinsic_load_base_workgroup_id) {
      nir_def_replace(&intr->def, base);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_global_invocation_id) {
      const uint16_t *size = b->shader->info.workgroup_size;
      base = nir_imul(b, base, nir_imm_ivec3(b, size[0], size[1], size[2]));
   }
   nir_def *sum = nir_iadd(b, &intr->def, base);
   nir_def_rewrite_uses_after(&intr->def, sum);
   return true;
}

/* gl_DeviceIndex, of the one device there is, which NIR has no intrinsic
 * for. */
static bool
lower_device_index_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_system_value || var->data.location != SYSTEM_VALUE_DEVICE_INDEX)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_def_replace(&intr->def, nir_imm_intN_t(b, 0, intr->def.bit_size));
   /* And its deref, of a variable that goes. */
   nir_deref_instr_remove_if_unused(deref);
   return true;
}

/* OpQuantizeToF16, through WGSL's pack2x16float, which leaves what
 * f16 cannot hold undefined: those, and denormals, which flush, by hand. */
static bool
lower_quantize_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_fquantize2f16)
      return false;
   b->cursor = nir_before_instr(instr);
   nir_def *a = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < a->num_components; ++i) {
      nir_def *x = nir_channel(b, a, i);
      nir_def *mag = nir_fabs(b, x);
      nir_def *sign = nir_iand_imm(b, x, 0x80000000u);
      nir_def *half = nir_channel(b, nir_unpack_half_2x16(b, nir_pack_half_2x16(b, nir_vec2(b, x, nir_imm_float(b, 0)))), 0);
      /* What rounds past the largest half, 65504, is infinite. */
      nir_def *inf = nir_ior_imm(b, sign, 0x7f800000u);
      nir_def *v = nir_bcsel(b, nir_fge_imm(b, mag, 65520.0f), inf, half);
      v = nir_bcsel(b, nir_flt_imm(b, mag, 6.103515625e-05f /* 2^-14 */), sign, v);
      comps[i] = nir_bcsel(b, nir_fneu(b, x, x), x, v);
   }
   nir_def_replace(&alu->def, nir_vec(b, comps, a->num_components));
   return true;
}

/* Helper invocations, which WGSL has no builtin for: those outside the
 * primitive cover no samples, and the shader knows which it demoted. */
/* A sampling at an explicit LOD at an offset not constant: the offset,
 * in texels of the level the LOD is of, moved into the coordinates --
 * which nir_lower_tex would scale by level 0's. */
static bool
lower_lod_offset_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int offset_src = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   const int lod_src = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   const int coord_src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (tex->op != nir_texop_txl || offset_src < 0 || lod_src < 0 || coord_src < 0 ||
       nir_src_is_const(tex->src[offset_src].src) || tex->sampler_dim == GLSL_SAMPLER_DIM_RECT ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)
      return false;
   b->cursor = nir_before_instr(instr);
   const unsigned dims = tex->coord_components - tex->is_array;
   nir_def *level = nir_imax(b, nir_f2i32(b, nir_ffloor(b, tex->src[lod_src].src.ssa)), nir_imm_int(b, 0));
   nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, tex->coord_components, nir_type_int32, false, false);
   nir_tex_instr_add_src(nir_instr_as_tex(nir_def_instr(size)), nir_tex_src_lod, level);
   nir_def *offset = nir_i2f32(b, nir_trim_vector(b, tex->src[offset_src].src.ssa, dims));
   nir_def *moved = nir_fmul(b, offset, nir_frcp(b, nir_i2f32(b, nir_trim_vector(b, size, dims))));
   nir_def *coord = tex->src[coord_src].src.ssa;
   nir_def *c[4];
   for (unsigned i = 0; i < coord->num_components; ++i)
      c[i] = i < dims ? nir_fadd(b, nir_channel(b, coord, i), nir_channel(b, moved, i)) : nir_channel(b, coord, i);
   nir_src_rewrite(&tex->src[coord_src].src, nir_vec(b, c, coord->num_components));
   nir_tex_instr_remove_src(tex, offset_src);
   return true;
}

/* An offset that is not a constant, which WGSL's are: a gather's, and
 * since VK_KHR_maintenance8 any sampling's or fetch's. */
static bool
dynamic_offset(const nir_instr *instr, const void *data)
{
   const nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int i = nir_tex_instr_src_index(tex, nir_tex_src_offset);
   return i >= 0 && !nir_src_is_const(tex->src[i].src);
}

/* 64-bit floats, which WGSL has none of: Mesa's library of them in
 * integer arithmetic (float64.glsl), made once. Its 64-bit integers are
 * pairs of words later, as the shader's are. */
static const nir_shader *
float64_library(struct wvk_physical_device *pdev)
{
#ifdef WVK_HAVE_FLOAT64
   simple_mtx_lock(&pdev->float64_lock);
   if (!pdev->float64) {
      const struct spirv_capabilities caps = {
         .Addresses = true, .Float64 = true, .Int8 = true, .Int16 = true, .Int64 = true, .Shader = true,
      };
      const struct spirv_to_nir_options options = {
         .capabilities = &caps,
         .environment = NIR_SPIRV_VULKAN,
         .create_library = true,
      };
      nir_shader *nir = spirv_to_nir(wvk_float64_spv_source, sizeof(wvk_float64_spv_source) / 4, NULL,
                                     MESA_SHADER_VERTEX, "main", &options, &pdev->nir_options);
      if (nir) {
         NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
         NIR_PASS(_, nir, nir_lower_returns);
         NIR_PASS(_, nir, nir_inline_functions);
         nir_sweep(nir);
      }
      pdev->float64 = nir;
   }
   simple_mtx_unlock(&pdev->float64_lock);
   return pdev->float64;
#else
   (void)pdev;
   return NULL;
#endif
}

/* Operations of 64-bit floats, a component at a time, which the library's
 * functions are of. */
static bool
is_float64_alu(const nir_instr *instr, const void *data)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   const nir_op_info *info = &nir_op_infos[alu->op];
   if (alu->def.bit_size == 64 && nir_alu_type_get_base_type(info->output_type) == nir_type_float)
      return true;
   for (unsigned i = 0; i < info->num_inputs; ++i) {
      if (alu->src[i].src.ssa->bit_size == 64 &&
          nir_alu_type_get_base_type(info->input_types[i]) == nir_type_float)
         return true;
   }
   return false;
}

/* The library's parameters are 64-bit integers, which the calls' double
 * variables are read as through casts, and vars_to_ssa leaves a variable
 * that is cast alone: the variables of the integers they are read as. */
static bool
retype_cast_params(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *cast = nir_instr_as_deref(instr);
            if (cast->deref_type != nir_deref_type_cast || !nir_deref_mode_is(cast, nir_var_function_temp))
               continue;
            nir_deref_instr *parent = nir_deref_instr_parent(cast);
            if (!parent || parent->deref_type != nir_deref_type_var ||
                glsl_get_bit_size(parent->type) != glsl_get_bit_size(cast->type) ||
                glsl_get_components(parent->type) != glsl_get_components(cast->type) ||
                !glsl_type_is_vector_or_scalar(cast->type))
               continue;
            parent->var->type = cast->type;
            progress = true;
         }
      }
   }
   if (!progress)
      return false;
   nir_fixup_deref_types(nir);
   /* The casts are of the type they cast to now. */
   NIR_PASS(_, nir, nir_opt_deref);
   return true;
}

/* Conversions between half and double floats, by way of floats: the
 * library's are of floats and doubles alone. */
static bool
half_double_conversion_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (!nir_op_infos[alu->op].is_conversion ||
       nir_alu_type_get_base_type(nir_op_infos[alu->op].input_types[0]) != nir_type_float ||
       nir_alu_type_get_base_type(nir_op_infos[alu->op].output_type) != nir_type_float)
      return false;
   const unsigned from = alu->src[0].src.ssa->bit_size, to = alu->def.bit_size;
   if (!((from == 16 && to == 64) || (from == 64 && to == 16)))
      return false;
   b->cursor = nir_before_instr(&alu->instr);
   nir_def *x = nir_mov_alu(b, alu->src[0], alu->def.num_components);
   if (alu->op == nir_op_f2f16_rtz) {
      /* Toward zero, which by way of a float would round twice: the
       * double's bits truncated. */
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < x->num_components; ++i) {
         nir_def *hi = nir_unpack_64_2x32_split_y(b, nir_channel(b, x, i));
         nir_def *lo = nir_unpack_64_2x32_split_x(b, nir_channel(b, x, i));
         nir_def *sign = nir_iand_imm(b, nir_ushr_imm(b, hi, 16), 0x8000);
         nir_def *exp = nir_iand_imm(b, nir_ushr_imm(b, hi, 20), 0x7ff);
         nir_def *mant = nir_iand_imm(b, hi, 0xfffff);
         nir_def *e = nir_iadd_imm(b, exp, 15 - 1023);
         nir_def *normal = nir_ior(b, nir_ishl_imm(b, e, 10), nir_ushr_imm(b, mant, 10));
         /* Below the least normal: the mantissa, its 1 with it, shifted. */
         nir_def *shift = nir_isub_imm(b, 1, e);
         nir_def *sub = nir_bcsel(b, nir_ilt_imm(b, shift, 12),
                                  nir_ushr(b, nir_ior_imm(b, nir_ushr_imm(b, mant, 10), 0x400), shift), nir_imm_int(b, 0));
         nir_def *nan = nir_ine_imm(b, nir_ior(b, mant, lo), 0);
         nir_def *h = nir_bcsel(b, nir_ieq_imm(b, exp, 0x7ff), nir_bcsel(b, nan, nir_imm_int(b, 0x7e00), nir_imm_int(b, 0x7c00)),
                      nir_bcsel(b, nir_ige_imm(b, e, 31), nir_imm_int(b, 0x7bff),
                      nir_bcsel(b, nir_ige_imm(b, e, 1), normal, sub)));
         comps[i] = nir_u2u16(b, nir_ior(b, sign, h));
      }
      nir_def_replace(&alu->def, nir_vec(b, comps, x->num_components));
      return true;
   }
   nir_def *f = nir_f2f32(b, x);
   nir_def_replace(&alu->def, to == 64 ? nir_f2f64(b, f) : nir_f2f16(b, f));
   return true;
}

static void
lower_float64(struct wvk_physical_device *pdev, nir_shader *nir)
{
   /* Variables of them the shader no longer uses, which the emitter would
    * still declare. */
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp | nir_var_shader_temp, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (!(nir->info.bit_sizes_float & 64))
      return;
   const nir_shader *library = float64_library(pdev);
   if (!library) {
      mesa_loge("a shader of 64-bit floats, without Mesa's library of them");
      return;
   }
   /* Variables of them indexed dynamically, which vars_to_ssa leaves:
    * values, chosen among. */
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_function_temp, UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_shader_alu_pass, half_double_conversion_instr, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_flrp, 64, false);
   NIR_PASS(_, nir, nir_lower_alu_to_scalar, is_float64_alu, NULL);
   /* Every operation: those the library has no function of, in terms of
    * those it has. */
   const nir_lower_doubles_options all = (nir_lower_doubles_options)(
      nir_lower_drcp | nir_lower_dsqrt | nir_lower_drsq | nir_lower_dtrunc | nir_lower_dfloor | nir_lower_dceil |
      nir_lower_dfract | nir_lower_dround_even | nir_lower_dmod | nir_lower_dsub | nir_lower_ddiv |
      nir_lower_dsign | nir_lower_dminmax | nir_lower_dsat | nir_lower_fp64_full_software);
   NIR_PASS(_, nir, nir_lower_doubles, library, all);
   bool conversions = false;
   NIR_PASS(conversions, nir, nir_lower_int64_float_conversions);
   if (conversions) {
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_lower_doubles, library, all);
   }
   /* The calls' parameters: values, and their variables gone, which the
    * emitter would declare of types WGSL has not. */
   NIR_PASS(_, nir, retype_cast_params);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp | nir_var_shader_temp, NULL);
}

static void
wvk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                   const struct vk_pipeline_robustness_state *rs)
{
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_entrypoints(nir);
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* WGSL's discard is a demote: a terminate is one, and a return. */
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
      NIR_PASS(_, nir, nir_lower_halt_to_return);
      NIR_PASS(_, nir, nir_lower_returns);
   }
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~nir_var_function_temp);
   NIR_PASS(_, nir, wvk_nir_lower_cooperative_matrix);
   NIR_PASS(_, nir, wvk_nir_lower_minifloats);
   /* Copies of memory (OpCopyMemory of untyped pointers, and sized ones):
    * of the variable, where the types agree, else loads and stores -- while
    * they are still derefs, before any access is lowered to an offset. */
   NIR_PASS(_, nir, nir_opt_memcpy);
   NIR_PASS(_, nir, nir_lower_memcpy);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   lower_float64(container_of(vk_pdev, struct wvk_physical_device, vk), nir);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_device_index_instr, nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, wvk_nir_lower_subgroups);
   /* ALU the SPIR-V emitter has no instruction for. */
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_quantize_instr, nir_metadata_control_flow, NULL);
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, gex_wgpu_nir_lower_helper_invocations);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   }
   /* Input attachments are textures, fetched at the fragment: the
    * runtime's subpasses are passes of their own. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const nir_input_attachment_options ia = { 0 };
      NIR_PASS(_, nir, nir_lower_input_attachments, &ia);
   }
   optimize(nir);
}

/* The vertex attributes the shader reads itself: those of instance-rate
 * bindings with a divisor other than 1, since WebGPU steps an instance
 * attribute every instance; and those WebGPU cannot lay out, of a stride
 * not whole words or at an offset its format is not aligned to. */
static bool
is_pulled(const struct vk_vertex_input_state *vi, int location)
{
   if (!vi || location < 0 || location >= MESA_VK_MAX_VERTEX_ATTRIBUTES ||
       !(vi->attributes_valid & BITFIELD_BIT(location)))
      return false;
   const struct vk_vertex_attribute_state *a = &vi->attributes[location];
   const struct vk_vertex_binding_state *vb = &vi->bindings[a->binding];
   const uint32_t align = MIN2(vk_format_get_blocksize(a->format), 4);
   /* And those WebGPU has no format of, where the shader can read them. */
   if (!wvk_format_vertex_native(a->format))
      return wvk_format_vertex_pullable(a->format);
   return (vb->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE && vb->divisor != 1) ||
          (vb->stride % 4) || (align && a->offset % align);
}

/* Whether a vertex shader reads the attribute at `location` itself: where
 * WebGPU cannot, or for points drawn as quads (`all`, expand_points) every
 * one the shader can. */
/* Whether the attribute at `location` is of another numeric type than the
 * shader reads it as (legacyVertexAttributes): WebGPU's vertex formats have
 * to be of the shader's, so the shader reads it itself -- the bits of its
 * value as its format makes it, as the type it reads. Not of 64-bit ones. */
static bool
mismatched(const struct wvk_shader *shader, const struct vk_vertex_input_state *vi, int location)
{
   if (!shader || !vi || location < 0 || location >= 32 || !(vi->attributes_valid & BITFIELD_BIT(location)))
      return false;
   const enum pipe_format format = vk_format_to_pipe_format(vi->attributes[location].format);
   const struct util_format_description *desc = util_format_description(format);
   if (!desc || desc->channel[0].size == 64)
      return false;
   return util_format_is_pure_sint(format) != !!(shader->attribs_sint & BITFIELD_BIT(location)) ||
          util_format_is_pure_uint(format) != !!(shader->attribs_uint & BITFIELD_BIT(location));
}

static bool
pulls(const struct wvk_shader *shader, const struct vk_vertex_input_state *vi, int location, bool all)
{
   if (!all)
      return is_pulled(vi, location) || (mismatched(shader, vi, location) &&
                                         wvk_format_vertex_pullable(vi->attributes[location].format));
   return vi && location >= 0 && location < MESA_VK_MAX_VERTEX_ATTRIBUTES &&
          (vi->attributes_valid & BITFIELD_BIT(location)) &&
          wvk_format_vertex_pullable(vi->attributes[location].format);
}

/* The attributes of `read` a vertex shader reads itself, as `vi` has them,
 * hashed: 0 for none (wvk_shader_key.pulled). A stride is only what makes
 * an attribute pulled, the draw giving its value. */
static uint64_t
pull_key(const struct wvk_shader *shader, const struct vk_vertex_input_state *vi, bool all)
{
   const uint32_t read = shader->attribs_read;
   if (!vi)
      return 0;
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &all, sizeof(all));
   bool any = false;
   /* And those it reads that the draw has none of (vertexAttributeRobustness). */
   const uint32_t missing = read & ~vi->attributes_valid;
   if (missing) {
      _mesa_blake3_update(&ctx, &missing, sizeof(missing));
      any = true;
   }
   u_foreach_bit(location, vi->attributes_valid & read) {
      if (!pulls(shader, vi, location, all))
         continue;
      const struct vk_vertex_attribute_state *a = &vi->attributes[location];
      const struct vk_vertex_binding_state *vb = &vi->bindings[a->binding];
      const uint32_t words[] = { location, a->binding, a->format, a->offset, vb->divisor, vb->input_rate,
                                 vb->stride % 4 };
      _mesa_blake3_update(&ctx, words, sizeof(words));
      any = true;
   }
   if (!any)
      return 0;
   blake3_hash hash;
   _mesa_blake3_final(&ctx, hash);
   uint64_t key;
   memcpy(&key, hash, sizeof(key));
   return key | 1;
}

static bool wants_sample_shading(const struct vk_graphics_pipeline_state *state);

static void
wvk_hash_state(struct vk_physical_device *device, const struct vk_graphics_pipeline_state *state,
               const struct vk_features *enabled_features, VkShaderStageFlags stages,
               blake3_hash blake3_out)
{
   /* Only the attributes a vertex shader reads itself are compiled in. */
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   const struct vk_vertex_input_state *vi = state ? state->vi : NULL;
   if ((stages & VK_SHADER_STAGE_VERTEX_BIT) && vi) {
      u_foreach_bit(location, vi->attributes_valid) {
         if (!is_pulled(vi, location))
            continue;
         const struct vk_vertex_attribute_state *a = &vi->attributes[location];
         const struct vk_vertex_binding_state *vb = &vi->bindings[a->binding];
         const uint32_t words[] = { location, a->binding, a->format, a->offset, vb->divisor, vb->stride,
                                    vb->input_rate };
         _mesa_blake3_update(&ctx, words, sizeof(words));
      }
   }
   /* And whether fragments are shaded per sample. */
   if (stages & VK_SHADER_STAGE_FRAGMENT_BIT) {
      const uint8_t per_sample = wants_sample_shading(state);
      _mesa_blake3_update(&ctx, &per_sample, 1);
      /* And alpha to one and to coverage, which it may do itself. */
      const uint8_t alpha[3] = {
         state && state->ms && state->ms->alpha_to_one_enable,
         state && state->ms && state->ms->alpha_to_coverage_enable,
         state && state->ms ? state->ms->rasterization_samples : 1,
      };
      _mesa_blake3_update(&ctx, alpha, sizeof(alpha));
      /* And whether the pass has depth or stencil, without which it drops
       * its depth writes (compile_one). */
      const struct vk_render_pass_state *rp = state ? state->rp : NULL;
      const uint8_t no_depth = rp && vk_render_pass_state_has_attachment_info(rp) &&
                               rp->depth_attachment_format == VK_FORMAT_UNDEFINED &&
                               rp->stencil_attachment_format == VK_FORMAT_UNDEFINED;
      _mesa_blake3_update(&ctx, &no_depth, 1);
   }
   /* And whether images may be null, which shaders check themselves;
    * whether views may have minimum LODs, which they clamp to; and whether
    * cubes may be non-seamless, which they keep their cubes' samplers for. */
   const uint8_t checked[5] = {
      enabled_features->nullDescriptor, enabled_features->minLod, enabled_features->nonSeamlessCubeMap,
      enabled_features->image2DViewOf3D || enabled_features->sampler2DViewOf3D, enabled_features->imageSlicedViewOf3D,
   };
   _mesa_blake3_update(&ctx, checked, sizeof(checked));
   _mesa_blake3_final(&ctx, blake3_out);
}

/* The colour outputs at the locations of the attachments they are for
 * (dynamicRenderingLocalRead's colorAttachmentLocations), WebGPU's targets
 * being the pass's attachments in order: attachment i's is the output at
 * location map[i]. An output no attachment is at is gone. */
static bool
remap_color_outputs(nir_shader *nir, const uint8_t map[8])
{
   NIR_PASS(_, nir, nir_lower_io_array_vars_to_elements_no_indirects, true);
   bool gone = false;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location < FRAG_RESULT_DATA0)
         continue;
      const unsigned location = var->data.location - FRAG_RESULT_DATA0;
      int attachment = -1;
      for (unsigned i = 0; i < 8 && attachment < 0; ++i) {
         if (map[i] == location)
            attachment = i;
      }
      if (attachment < 0) {
         var->data.mode = nir_var_shader_temp;
         gone = true;
      } else {
         var->data.location = FRAG_RESULT_DATA0 + attachment;
      }
   }
   if (gone) {
      nir_fixup_deref_modes(nir);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   }
   return nir_progress(true, nir_shader_get_entrypoint(nir), nir_metadata_all);
}

/* Alpha to one, which WebGPU has not: a fragment shader's colour outputs
 * with an alpha of one. And alpha to coverage where it is on too, or the
 * shader writes its own sample mask, which WebGPU's will not go with:
 * the shader's, the samples covered as its first output's alpha says,
 * that many of them. */
static bool
lower_alpha_to_one(nir_shader *nir, bool to_one, bool to_coverage, unsigned samples)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_variable *mask_var = NULL;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == FRAG_RESULT_SAMPLE_MASK)
         mask_var = var;
   }
   bool progress = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_variable *var = nir_intrinsic_get_var(intr, 0);
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         if (!var || var->data.mode != nir_var_shader_out || var->data.location < FRAG_RESULT_DATA0 ||
             !glsl_type_is_vector_or_scalar(deref->type) || glsl_get_base_type(deref->type) != GLSL_TYPE_FLOAT ||
             glsl_get_vector_elements(deref->type) < 4 || !(nir_intrinsic_write_mask(intr) & 0x8))
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *value = intr->src[1].ssa;
         if (to_coverage && var->data.location == FRAG_RESULT_DATA0 && var->data.index == 0) {
            nir_def *alpha = nir_fsat(&b, nir_channel(&b, value, 3));
            nir_def *n = nir_f2u32(&b, nir_fround_even(&b, nir_fmul_imm(&b, alpha, samples)));
            nir_def *covered = nir_bcsel(&b, nir_uge_imm(&b, n, 32), nir_imm_int(&b, -1),
                                         nir_iadd_imm(&b, nir_ishl(&b, nir_imm_int(&b, 1), n), -1));
            if (!mask_var) {
               /* An array, as the SPIR-V's is: not what
                * nir_create_variable_with_location will make. */
               mask_var = nir_variable_create(nir, nir_var_shader_out, glsl_array_type(glsl_int_type(), 1, 0),
                                              "gl_SampleMask");
               mask_var->data.location = FRAG_RESULT_SAMPLE_MASK;
               mask_var->data.driver_location = nir->num_outputs++;
               /* Of every sample, until the shader says. */
               nir_builder top = nir_builder_at(nir_before_impl(impl));
               nir_store_deref(&top, nir_build_deref_array_imm(&top, nir_build_deref_var(&top, mask_var), 0),
                               nir_imm_int(&top, -1), 0x1);
            }
            nir_deref_instr *m = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, mask_var), 0);
            nir_store_deref(&b, m, nir_iand(&b, nir_load_deref(&b, m), covered), 0x1);
         }
         if (to_one) {
            nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(&b, value, nir_imm_floatN_t(&b, 1.0, value->bit_size), 3));
         }
         progress = true;
      }
   }
   return nir_progress(progress, impl, nir_metadata_control_flow);
}

/* Vulkan's logic ops, which WebGPU has no colour state for.
 *
 * The fragment shader does them. A logic op is defined on an attachment's
 * integer representation -- XOR of 0.5 and 0.25 is not a float operation --
 * so each output is taken to the attachment format's own integers, combined
 * with the destination's, and brought back; float and sRGB attachments are
 * not logic-op'd, and their outputs pass as they are. The destination is a
 * copy of the attachment taken before the draw (wvk_cmd_draw.c), read at
 * the fragment: WebGPU will not have a pass read what it renders to. So
 * primitives of one draw that overlap see the attachment as it was before
 * the draw rather than each other. */
enum logic_kind {
   LOGIC_NONE,
   LOGIC_UNORM,
   LOGIC_SNORM,
   LOGIC_UINT,
   LOGIC_SINT,
};

/* A component's representation in the format: its kind and its bits. */
static enum logic_kind
logic_channel(VkFormat format, unsigned component, unsigned *bits)
{
   const struct util_format_description *d = vk_format_description(format);
   *bits = 0;
   if (!d || d->colorspace != UTIL_FORMAT_COLORSPACE_RGB || d->layout != UTIL_FORMAT_LAYOUT_PLAIN ||
       d->swizzle[component] > PIPE_SWIZZLE_W)
      return LOGIC_NONE;
   const struct util_format_channel_description *c = &d->channel[d->swizzle[component]];
   *bits = c->size;
   if (!c->size || c->size > 32)
      return LOGIC_NONE;
   if (c->type == UTIL_FORMAT_TYPE_UNSIGNED)
      return c->normalized ? LOGIC_UNORM : LOGIC_UINT;
   if (c->type == UTIL_FORMAT_TYPE_SIGNED)
      return c->normalized ? LOGIC_SNORM : LOGIC_SINT;
   return LOGIC_NONE;
}

/* Whether a logic op does anything to an attachment of `format`. */
bool
wvk_format_takes_logic_op(VkFormat format)
{
   for (unsigned c = 0; c < 4; ++c) {
      unsigned bits;
      if (logic_channel(format, c, &bits) != LOGIC_NONE)
         return true;
   }
   return false;
}

static nir_def *
logic_apply(nir_builder *b, VkLogicOp op, nir_def *s, nir_def *d)
{
   switch (op) {
   case VK_LOGIC_OP_CLEAR: return nir_imm_int(b, 0);
   case VK_LOGIC_OP_AND: return nir_iand(b, s, d);
   case VK_LOGIC_OP_AND_REVERSE: return nir_iand(b, s, nir_inot(b, d));
   case VK_LOGIC_OP_COPY: return s;
   case VK_LOGIC_OP_AND_INVERTED: return nir_iand(b, nir_inot(b, s), d);
   case VK_LOGIC_OP_NO_OP: return d;
   case VK_LOGIC_OP_XOR: return nir_ixor(b, s, d);
   case VK_LOGIC_OP_OR: return nir_ior(b, s, d);
   case VK_LOGIC_OP_NOR: return nir_inot(b, nir_ior(b, s, d));
   case VK_LOGIC_OP_EQUIVALENT: return nir_inot(b, nir_ixor(b, s, d));
   case VK_LOGIC_OP_INVERT: return nir_inot(b, d);
   case VK_LOGIC_OP_OR_REVERSE: return nir_ior(b, s, nir_inot(b, d));
   case VK_LOGIC_OP_COPY_INVERTED: return nir_inot(b, s);
   case VK_LOGIC_OP_OR_INVERTED: return nir_ior(b, nir_inot(b, s), d);
   case VK_LOGIC_OP_NAND: return nir_inot(b, nir_iand(b, s, d));
   case VK_LOGIC_OP_SET: default: return nir_imm_int(b, -1);
   }
}

/* One component: the source and the destination as the format's integers,
 * combined, and the result as the output's value again. */
static nir_def *
logic_component(nir_builder *b, VkLogicOp op, enum logic_kind kind, unsigned bits, nir_def *src,
                nir_def *dst)
{
   const uint32_t mask = bits >= 32 ? ~0u : (1u << bits) - 1u;
   nir_def *s, *d;
   switch (kind) {
   case LOGIC_UNORM:
      s = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, src), mask)));
      d = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, dst), mask)));
      break;
   case LOGIC_SNORM: {
      const double max = (double)((1u << (bits - 1)) - 1u);
      s = nir_f2i32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fmax(b, nir_fmin(b, src, nir_imm_float(b, 1.0f)),
                                                                       nir_imm_float(b, -1.0f)), max)));
      d = nir_f2i32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fmax(b, nir_fmin(b, dst, nir_imm_float(b, 1.0f)),
                                                                       nir_imm_float(b, -1.0f)), max)));
      break;
   }
   default:
      s = src;
      d = dst;
      break;
   }
   nir_def *r = nir_iand_imm(b, logic_apply(b, op, nir_iand_imm(b, s, mask), nir_iand_imm(b, d, mask)), mask);
   /* Signed kinds take their sign from the top bit they have. */
   if ((kind == LOGIC_SNORM || kind == LOGIC_SINT) && bits < 32)
      r = nir_ishr_imm(b, nir_ishl_imm(b, r, 32 - bits), 32 - bits);
   switch (kind) {
   case LOGIC_UNORM:
      return nir_fmul_imm(b, nir_u2f32(b, r), 1.0 / (double)mask);
   case LOGIC_SNORM:
      return nir_fmax(b, nir_fmul_imm(b, nir_i2f32(b, r), 1.0 / (double)((1u << (bits - 1)) - 1u)),
                      nir_imm_float(b, -1.0f));
   default:
      return r;
   }
}

struct logic_op_state {
   const struct wvk_shader_key *key;
   nir_variable *dst[8];
   uint8_t reads;
};

static bool
lower_logic_op_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct logic_op_state *state = data;
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location < FRAG_RESULT_DATA0 ||
       var->data.index != 0 || !glsl_type_is_vector_or_scalar(deref->type))
      return false;
   unsigned rt = var->data.location - FRAG_RESULT_DATA0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return false;
      rt += nir_src_as_uint(deref->arr.index);
   } else if (deref->deref_type != nir_deref_type_var) {
      return false;
   }
   if (rt >= 8 || !state->key->logic_format[rt])
      return false;
   const VkFormat format = (VkFormat)state->key->logic_format[rt];
   const VkLogicOp op = (VkLogicOp)(state->key->logic_op - 1);

   /* The copy of the attachment, as the format samples. */
   if (!state->dst[rt]) {
      const enum glsl_base_type base = vk_format_is_uint(format)   ? GLSL_TYPE_UINT
                                       : vk_format_is_sint(format) ? GLSL_TYPE_INT
                                                                   : GLSL_TYPE_FLOAT;
      nir_variable *tex = nir_variable_create(b->shader, nir_var_uniform,
                                              glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, base), "wvk_logic_op_dst");
      tex->data.descriptor_set = WVK_DRIVER_GROUP;
      tex->data.binding = WVK_DRIVER_SLOT_LOGIC_OP + rt;
      state->dst[rt] = tex;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *coord = nir_f2i32(b, nir_trim_vector(b, nir_load_frag_coord(b), 2));
   nir_def *dst = nir_txf(b, coord, .texture_deref = nir_build_deref_var(b, state->dst[rt]), .lod = nir_imm_int(b, 0),
                          .dest_type = vk_format_is_uint(format)   ? nir_type_uint32
                                       : vk_format_is_sint(format) ? nir_type_int32
                                                                   : nir_type_float32);
   nir_def *src = intr->src[1].ssa;
   nir_def *out[4];
   for (unsigned c = 0; c < src->num_components; ++c) {
      unsigned bits;
      const enum logic_kind kind = logic_channel(format, c, &bits);
      out[c] = kind == LOGIC_NONE ? nir_channel(b, src, c)
                                  : logic_component(b, op, kind, bits, nir_channel(b, src, c), nir_channel(b, dst, c));
   }
   nir_src_rewrite(&intr->src[1], nir_vec(b, out, src->num_components));
   state->reads |= BITFIELD_BIT(rt);
   return true;
}

static bool
lower_logic_op(nir_shader *nir, const struct wvk_shader_key *key, uint8_t *reads)
{
   struct logic_op_state state = { .key = key };
   const bool progress = nir_shader_intrinsics_pass(nir, lower_logic_op_instr, nir_metadata_control_flow, &state);
   *reads = state.reads;
   return progress;
}

/* Blending WebGPU cannot do, done by the fragment shader: where colour
 * factors use both CONSTANT_COLOR and CONSTANT_ALPHA, which WebGPU's one
 * blend constant cannot both be (wvk_shader_blend_mask). What the shader
 * writes to such an attachment goes to a local, and at the end it is
 * blended with what the attachment holds -- a copy of it, as a logic op
 * reads -- by the attachment's equation, with the blend constants of the
 * driver's data, and written. Its second output, a dual-source blend's,
 * is then only a local. */
static nir_def *
blend_factor_value(nir_builder *b, VkBlendFactor f, unsigned c, nir_def *s, nir_def *s1, nir_def *d, nir_def *k)
{
   nir_def *one = nir_imm_float(b, 1.0f);
   switch (f) {
   case VK_BLEND_FACTOR_ZERO: return nir_imm_float(b, 0.0f);
   case VK_BLEND_FACTOR_SRC_COLOR: return nir_channel(b, s, c);
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR: return nir_fsub(b, one, nir_channel(b, s, c));
   case VK_BLEND_FACTOR_DST_COLOR: return nir_channel(b, d, c);
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR: return nir_fsub(b, one, nir_channel(b, d, c));
   case VK_BLEND_FACTOR_SRC_ALPHA: return nir_channel(b, s, 3);
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA: return nir_fsub(b, one, nir_channel(b, s, 3));
   case VK_BLEND_FACTOR_DST_ALPHA: return nir_channel(b, d, 3);
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA: return nir_fsub(b, one, nir_channel(b, d, 3));
   case VK_BLEND_FACTOR_CONSTANT_COLOR: return nir_channel(b, k, c);
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR: return nir_fsub(b, one, nir_channel(b, k, c));
   case VK_BLEND_FACTOR_CONSTANT_ALPHA: return nir_channel(b, k, 3);
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA: return nir_fsub(b, one, nir_channel(b, k, 3));
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:
      return c == 3 ? one : nir_fmin(b, nir_channel(b, s, 3), nir_fsub(b, one, nir_channel(b, d, 3)));
   case VK_BLEND_FACTOR_SRC1_COLOR: return nir_channel(b, s1, c);
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR: return nir_fsub(b, one, nir_channel(b, s1, c));
   case VK_BLEND_FACTOR_SRC1_ALPHA: return nir_channel(b, s1, 3);
   case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return nir_fsub(b, one, nir_channel(b, s1, 3));
   case VK_BLEND_FACTOR_ONE:
   default: return one;
   }
}

/* Each component clamped as a normalized attachment's are, before
 * blending: its values, and the factors are of those -- not clamped
 * themselves, where a signed one's 1 - x is up to 2, as the CTS's
 * reference and the hardware have it. */
static nir_def *
blend_clamp(nir_builder *b, nir_def *v, const struct util_format_description *d)
{
   if (d && d->is_unorm)
      return nir_fsat(b, v);
   if (d && d->is_snorm)
      return nir_fmax(b, nir_fmin(b, v, nir_imm_float(b, 1.0f)), nir_imm_float(b, -1.0f));
   return v;
}

/* Each fdiv after `from`, up to `to`, of one block: q = a / b, then
 * q + (a - q * b) / b, one Newton step, which rounds it correctly where
 * the first quotient was within an ulp. */
static void
exact_divisions(nir_instr *from, nir_instr *to)
{
   if (from->block != to->block)
      return;
   for (nir_instr *instr = nir_instr_next(from); instr && instr != nir_instr_next(to); instr = nir_instr_next(instr)) {
      if (instr->type != nir_instr_type_alu || nir_instr_as_alu(instr)->op != nir_op_fdiv)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_builder e = nir_builder_at(nir_after_instr(instr));
      nir_def *n = nir_ssa_for_alu_src(&e, alu, 0), *d = nir_ssa_for_alu_src(&e, alu, 1);
      nir_def *q = &alu->def;
      nir_def *r = nir_ffma(&e, nir_fneg(&e, q), d, n);
      nir_def *better = nir_ffma(&e, r, nir_frcp(&e, d), q);
      /* Where the first was not a number, or its divisor 0, as it was. */
      better = nir_bcsel(&e, nir_feq(&e, better, better), better, q);
      nir_def_rewrite_uses_after(q, better);
      instr = nir_def_instr(better);
   }
}

static nir_def *
blend_apply(nir_builder *b, uint32_t eq, VkFormat format, nir_def *s, nir_def *s1, nir_def *d, nir_def *k)
{
   const struct util_format_description *desc = vk_format_description(format);
   s = blend_clamp(b, s, desc);
   s1 = blend_clamp(b, s1, desc);
   d = blend_clamp(b, d, desc);
   k = blend_clamp(b, k, desc);
   /* An advanced equation: NIR's (nir_lower_blend). */
   if (eq & WVK_BLEND_ADVANCED) {
      const nir_lower_blend_rt rt = {
         .format = vk_format_to_pipe_format(format),
         .advanced_blend = 1,
         .blend_mode = (enum pipe_advanced_blend_mode)(eq & 63),
         .src_premultiplied = (eq >> 6) & 1,
         .dst_premultiplied = (eq >> 7) & 1,
         .overlap = (enum pipe_blend_overlap_mode)((eq >> 8) & 3),
      };
      /* Its divisions correctly rounded: an equation's branches are chosen
       * by where the quotient is -- premultiplied colour over alpha against
       * 1 -- which a GPU's reciprocal misses by an ulp. So each quotient is
       * made again from its remainder, as Metal's division is exact. */
      nir_def *mark = nir_undef(b, 1, 32);
      nir_def *blended = nir_color_blend_advanced(b, &rt, s, d);
      exact_divisions(nir_def_instr(mark), nir_def_instr(blended));
      nir_instr_remove(nir_def_instr(mark));
      return blended;
   }
   nir_def *out[4];
   for (unsigned c = 0; c < 4; ++c) {
      const uint32_t e = c == 3 ? eq >> 13 : eq;
      const VkBlendOp op = (VkBlendOp)((e >> 10) & 7);
      nir_def *sc = nir_channel(b, s, c), *dc = nir_channel(b, d, c);
      if (op == VK_BLEND_OP_MIN) {
         out[c] = nir_fmin(b, sc, dc);
         continue;
      }
      if (op == VK_BLEND_OP_MAX) {
         out[c] = nir_fmax(b, sc, dc);
         continue;
      }
      nir_def *sf = blend_factor_value(b, (VkBlendFactor)(e & 31), c, s, s1, d, k);
      nir_def *df = blend_factor_value(b, (VkBlendFactor)((e >> 5) & 31), c, s, s1, d, k);
      nir_def *st = nir_fmul(b, sc, sf), *dt = nir_fmul(b, dc, df);
      out[c] = op == VK_BLEND_OP_SUBTRACT           ? nir_fsub(b, st, dt)
               : op == VK_BLEND_OP_REVERSE_SUBTRACT ? nir_fsub(b, dt, st)
                                                    : nir_fadd(b, st, dt);
   }
   return nir_vec(b, out, 4);
}

/* The attachment an output's store is to, and the component it starts
 * at, or -1. */
static int
blend_store_target(nir_intrinsic_instr *intr, unsigned *index)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return -1;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location < FRAG_RESULT_DATA0 ||
       var->data.location >= FRAG_RESULT_DATA0 + 8 || !glsl_type_is_vector_or_scalar(deref->type) ||
       !glsl_type_is_float_16_32(deref->type))
      return -1;
   int rt = var->data.location - FRAG_RESULT_DATA0;
   if (deref->deref_type == nir_deref_type_array) {
      if (!nir_src_is_const(deref->arr.index))
         return -1;
      rt += nir_src_as_uint(deref->arr.index);
   } else if (deref->deref_type != nir_deref_type_var) {
      return -1;
   }
   *index = var->data.index;
   return rt < 8 ? rt : -1;
}

static bool
lower_blend(nir_shader *nir, const struct wvk_shader_key *key, uint8_t *reads)
{
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_out, UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *src[8] = { 0 }, *src1 = NULL;
   u_foreach_bit(rt, key->blend_mask)
      src[rt] = nir_local_variable_create(impl, glsl_vec4_type(), "wvk_blend_src");
   /* Every store to them, to the locals instead. */
   bool dual = false;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         unsigned index;
         const int rt = blend_store_target(intr, &index);
         if (rt < 0 || !(key->blend_mask & BITFIELD_BIT(rt)) || (index && rt))
            continue;
         nir_variable *var = nir_intrinsic_get_var(intr, 0);
         if (index && !src1)
            src1 = nir_local_variable_create(impl, glsl_vec4_type(), "wvk_blend_src1");
         dual |= index != 0;
         b.cursor = nir_before_instr(instr);
         const unsigned frac = var->data.location_frac;
         nir_def *v = nir_f2f32(&b, intr->src[1].ssa);
         nir_def *comps[4];
         for (unsigned c = 0; c < 4; ++c)
            comps[c] = c >= frac && c - frac < v->num_components ? nir_channel(&b, v, c - frac)
                                                                  : nir_undef(&b, 1, 32);
         nir_store_var(&b, index ? src1 : src[rt], nir_vec(&b, comps, 4),
                       (nir_intrinsic_write_mask(intr) << frac) & 0xf);
         nir_instr_remove(instr);
      }
   }
   /* At the end, blended and written. */
   b.cursor = nir_after_impl(impl);
   nir_def *coord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *k = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH), nir_imm_int(&b, WVK_DRIVER_BLEND),
                              .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   u_foreach_bit(rt, key->blend_mask) {
      nir_variable *tex = nir_variable_create(nir, nir_var_uniform,
                                              glsl_texture_type(key->samples > 1 ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D,
                                                                false, GLSL_TYPE_FLOAT),
                                              "wvk_blend_dst");
      tex->data.descriptor_set = WVK_DRIVER_GROUP;
      tex->data.binding = WVK_DRIVER_SLOT_LOGIC_OP + rt;
      nir_deref_instr *deref = nir_build_deref_var(&b, tex);
      nir_def *d = key->samples > 1
         ? nir_txf_ms(&b, coord, nir_load_sample_id(&b), .texture_deref = deref, .dest_type = nir_type_float32)
         : nir_txf(&b, coord, .texture_deref = deref, .lod = nir_imm_int(&b, 0), .dest_type = nir_type_float32);
      nir_def *s1 = rt == 0 && src1 ? nir_load_var(&b, src1) : nir_imm_vec4(&b, 0, 0, 0, 0);
      nir_def *r = blend_apply(&b, key->blend_equation[rt], (VkFormat)key->logic_format[rt],
                               nir_load_var(&b, src[rt]), s1, d, k);
      nir_foreach_shader_out_variable(var, nir) {
         if (var->data.index != 0 || var->data.location < FRAG_RESULT_DATA0)
            continue;
         const unsigned loc = var->data.location - FRAG_RESULT_DATA0;
         const struct glsl_type *t = var->type;
         nir_deref_instr *deref = nir_build_deref_var(&b, var);
         if (glsl_type_is_array(t)) {
            if (rt < loc || rt >= loc + glsl_get_length(t))
               continue;
            deref = nir_build_deref_array_imm(&b, deref, rt - loc);
            t = glsl_get_array_element(t);
         } else if (rt != loc) {
            continue;
         }
         if (!glsl_type_is_vector_or_scalar(t) || !glsl_type_is_float_16_32(t))
            continue;
         const unsigned n = glsl_get_vector_elements(t), frac = var->data.location_frac;
         nir_def *v = nir_channels(&b, r, BITFIELD_RANGE(frac, n));
         nir_store_deref(&b, deref, glsl_get_bit_size(t) == 16 ? nir_f2f16(&b, v) : v, BITFIELD_MASK(n));
      }
      *reads |= BITFIELD_BIT(rt);
   }
   /* The second output, a local now. */
   if (dual) {
      nir_remove_dead_derefs_impl(impl);
      nir_foreach_shader_out_variable_safe(var, nir) {
         if (var->data.index != 0 && var->data.location == FRAG_RESULT_DATA0)
            exec_node_remove(&var->node);
      }
   }
   return nir_progress(true, impl, nir_metadata_none);
}

static bool
is_constant_alpha_factor(uint8_t f)
{
   return f == VK_BLEND_FACTOR_CONSTANT_ALPHA || f == VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
}

static bool
is_constant_color_factor(uint8_t f)
{
   return f == VK_BLEND_FACTOR_CONSTANT_COLOR || f == VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
}

uint32_t
wvk_shader_blend_mask(const struct vk_dynamic_graphics_state *dyn, uint32_t written)
{
   uint32_t alpha = 0, color = 0;
   for (uint32_t i = 0; i < MIN2(dyn->cb.attachment_count, 8); ++i) {
      const struct vk_color_blend_attachment_state *a = &dyn->cb.attachments[i];
      /* MIN and MAX take no factors, nor do advanced equations. */
      if (!a->blend_enable || !(written & BITFIELD_BIT(i)) || !a->write_mask ||
          a->color_blend_op == VK_BLEND_OP_MIN || a->color_blend_op == VK_BLEND_OP_MAX ||
          a->color_blend_op >= VK_BLEND_OP_ZERO_EXT)
         continue;
      if (is_constant_alpha_factor(a->src_color_blend_factor) || is_constant_alpha_factor(a->dst_color_blend_factor))
         alpha |= BITFIELD_BIT(i);
      if (is_constant_color_factor(a->src_color_blend_factor) || is_constant_color_factor(a->dst_color_blend_factor))
         color |= BITFIELD_BIT(i);
   }
   return alpha && color ? alpha : 0;
}

/* The vertex a point drawn as a quad is of (expand_points), or a vertex
 * shader run as compute (run_vertices), in a local of this name: where its
 * attributes are pulled from; and the instance, of the latter. */
#define WVK_POINT_VERTEX "wvk_vertex"
#define WVK_RUN_INSTANCE "wvk_instance"

static nir_def *load_index(nir_builder *b, nir_def *start, nir_def *size, nir_def *at, nir_def **restarts);

/* Points drawn as quads (largePoints), which WebGPU has none of: six
 * vertices a point, which wvk_cmd_draw.c draws as a triangle list. The
 * point is vertex_index / 6 and the corner vertex_index % 6; the point's
 * vertex is that, or for an indexed draw its index in the index buffer
 * plus BaseVertex, and every attribute is pulled at it (the local
 * WVK_POINT_VERTEX, pull_divided_attributes) -- none where the index
 * restarts primitives, the quad out of the clip volume. At the end the position
 * moves to the corner by half of PointSize, in pixels of the viewport,
 * whose inverse size the driver's data has: in Vulkan's clip space, before
 * the viewport transform, where +y is down whatever the viewport's sign.
 * And gl_PointCoord goes to the fragment shader at `point_coord` - 1. */
static void
expand_points(nir_shader *nir, unsigned point_coord)
{
   NIR_PASS(_, nir, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   /* The point, its corner, and its vertex. */
   nir_def *raw = nir_load_vertex_id(&b);
   nir_def *point = nir_udiv_imm(&b, raw, 6);
   nir_def *corner = nir_umod_imm(&b, raw, 6);
   nir_def *index = nir_load_ssbo(&b, 3, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                  nir_imm_int(&b, WVK_DRIVER_POINT_INDEX), .align_mul = 8,
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def *start = nir_channel(&b, index, 0), *size = nir_channel(&b, index, 1);
   nir_def *no = nir_imm_false(&b);
   nir_push_if(&b, nir_ine_imm(&b, size, 0));
   nir_def *restarts;
   nir_def *indexed = nir_iadd(&b, load_index(&b, start, size, point, &restarts), nir_load_base_vertex(&b));
   restarts = nir_iand(&b, restarts, nir_ine_imm(&b, nir_channel(&b, index, 2), 0));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *vertex = nir_if_phi(&b, indexed, point);
   nir_def *gone = nir_if_phi(&b, restarts, no);
   nir_variable *element = nir_local_variable_create(impl, glsl_uint_type(), WVK_POINT_VERTEX);
   nir_store_var(&b, element, vertex, 0x1);

   /* What the shader says of its vertex is the point's; and its position
    * and point size go to locals, until the end. */
   nir_variable *position_out = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
   nir_variable *size_out = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PSIZ);
   if (!position_out) {
      position_out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      position_out->data.location = VARYING_SLOT_POS;
   }
   nir_variable *position = nir_local_variable_create(impl, glsl_vec4_type(), "wvk_point_position");
   nir_variable *point_size = nir_local_variable_create(impl, glsl_float_type(), "wvk_point_size");
   nir_store_var(&b, position, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_store_var(&b, point_size, nir_imm_float(&b, 1.0f), 0x1);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_vertex_id && &intr->def != raw)
               nir_def_replace(&intr->def, vertex);
            continue;
         }
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type != nir_deref_type_var || (deref->var != position_out && deref->var != size_out))
            continue;
         deref->var = deref->var == position_out ? position : point_size;
         deref->modes = nir_var_function_temp;
      }
   }
   nir_fixup_deref_modes(nir);

   b.cursor = nir_after_impl(impl);
   nir_def *pos = nir_load_var(&b, position);
   nir_def *diameter = nir_fmin(&b, nir_fmax(&b, nir_load_var(&b, point_size), nir_imm_float(&b, 1.0f)),
                                nir_imm_float(&b, WVK_MAX_POINT_SIZE));
   nir_def *scale = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                  nir_imm_int(&b, WVK_DRIVER_POINT_SCALE), .align_mul = 8,
                                  .access = ACCESS_NON_WRITEABLE);
   /* Corners 0 1 2 and 2 1 3 of the square: -1 left or up, +1 right or down. */
   nir_def *right = nir_ior(&b, nir_ieq_imm(&b, corner, 1), nir_uge_imm(&b, corner, 4));
   nir_def *down = nir_ior(&b, nir_ieq_imm(&b, corner, 2), nir_ior(&b, nir_ieq_imm(&b, corner, 3),
                                                                  nir_ieq_imm(&b, corner, 5)));
   nir_def *dx = nir_bcsel(&b, right, nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
   nir_def *dy = nir_bcsel(&b, down, nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
   nir_def *w = nir_channel(&b, pos, 3);
   nir_def *reach = nir_fmul(&b, diameter, w);
   nir_def *x = nir_ffma(&b, nir_fmul(&b, dx, nir_channel(&b, scale, 0)), reach, nir_channel(&b, pos, 0));
   nir_def *y = nir_ffma(&b, nir_fmul(&b, dy, nir_channel(&b, scale, 1)), reach, nir_channel(&b, pos, 1));
   nir_store_var(&b, position_out,
                 nir_bcsel(&b, gone, nir_imm_vec4(&b, 2.0f, 2.0f, 2.0f, 1.0f), nir_vec4(&b, x, y, nir_channel(&b, pos, 2), w)),
                 0xf);
   if (point_coord) {
      nir_variable *coord = nir_find_variable_with_location(nir, nir_var_shader_out,
                                                            VARYING_SLOT_VAR0 + point_coord - 1);
      if (!coord) {
         coord = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "wvk_point_coord");
         coord->data.location = VARYING_SLOT_VAR0 + point_coord - 1;
         coord->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      }
      nir_def *s = nir_fmul_imm(&b, nir_fadd_imm(&b, dx, 1.0f), 0.5f);
      nir_def *t = nir_fmul_imm(&b, nir_fadd_imm(&b, dy, 1.0f), 0.5f);
      nir_store_var(&b, coord, nir_vec4(&b, s, t, nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)), 0xf);
   }
   /* PointSize is WebGPU's to refuse, and no longer written. */
   if (size_out)
      exec_node_remove(&size_out->node);
   nir_progress(true, impl, nir_metadata_none);
}

/* An index of the draw's index buffer at `at`, as the driver's data says
 * it is (WVK_DRIVER_POINT_INDEX: where it starts, and its size), and
 * whether it is the one that restarts primitives. */
static nir_def *
load_index(nir_builder *b, nir_def *start, nir_def *size, nir_def *at, nir_def **restarts)
{
   nir_def *byte = nir_iadd(b, start, nir_imul(b, at, size));
   nir_def *word = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_INDEX), nir_iand_imm(b, byte, ~3),
                                 .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   nir_def *bits = nir_ishl_imm(b, size, 3);
   nir_def *part = nir_ubitfield_extract(b, word, nir_ishl_imm(b, nir_iand_imm(b, byte, 3), 3), bits);
   nir_def *four = nir_ieq_imm(b, size, 4);
   nir_def *value = nir_bcsel(b, four, word, part);
   *restarts = nir_ieq(b, value, nir_bcsel(b, four, nir_imm_int(b, -1),
                                           nir_iadd_imm(b, nir_ishl(b, nir_imm_int(b, 1), bits), -1)));
   return value;
}

/* Wide lines as quads (wideLines), which WebGPU has none of: six vertices
 * a segment, a triangle list of two (wvk_cmd_draw.c). The segment is
 * vertex_index / 6 -- its endpoints 2s and 2s + 1 of a list, s and s + 1
 * of a strip, from the draw's first vertex or index -- and the corner
 * vertex_index % 6, which is of one endpoint: the vertex shader runs for
 * that one, with its attributes pulled there. At its end the position
 * moves across the line by half its width: up or down where the line is
 * more across than up, else sideways, as Vulkan's non-strict and Bresenham
 * lines are; or along its normal, for rectangular lines, and by a pixel
 * more for smooth ones -- the other endpoint's position read from what the
 * draw's vertex shader, run as compute, captured (run_vertices). A segment
 * across a restart goes. With `line_coord`, the varying there says where
 * on the line the vertex is, in pixels: across it, and along it from the
 * start of the list's line or the strip -- a rectangle's length, or a
 * parallelogram's along its major axis -- for the stipple and the coverage
 * (lower_line_fs). */
static void
expand_lines(nir_shader *nir, unsigned line_coord)
{
   NIR_PASS(_, nir, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *raw = nir_load_vertex_id(&b);
   nir_def *segment = nir_udiv_imm(&b, raw, 6);
   nir_def *corner = nir_umod_imm(&b, raw, 6);
   nir_def *line = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                 nir_imm_int(&b, WVK_DRIVER_LINE), .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   nir_def *run = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                nir_imm_int(&b, WVK_DRIVER_VERTEX_RUN), .align_mul = 16,
                                .access = ACCESS_NON_WRITEABLE);
   nir_def *index = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                  nir_imm_int(&b, WVK_DRIVER_POINT_INDEX), .align_mul = 8,
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def *first_end = nir_bcsel(&b, nir_ine_imm(&b, nir_channel(&b, line, 1), 0), segment,
                                  nir_ishl_imm(&b, segment, 1));
   /* Corners 0 1 2 and 3 4 5: A- B- A+ and A+ B- B+. */
   nir_def *at_b = nir_ior(&b, nir_ieq_imm(&b, corner, 1), nir_uge_imm(&b, corner, 4));
   nir_def *up = nir_ior(&b, nir_ieq_imm(&b, corner, 2), nir_ior(&b, nir_ieq_imm(&b, corner, 3),
                                                                nir_ieq_imm(&b, corner, 5)));
   nir_def *own_at = nir_iadd(&b, first_end, nir_b2i32(&b, at_b));
   nir_def *other_at = nir_iadd(&b, first_end, nir_b2i32(&b, nir_inot(&b, at_b)));
   nir_def *first = nir_channel(&b, run, 2);
   nir_def *start = nir_channel(&b, index, 0), *size = nir_channel(&b, index, 1);
   nir_def *no = nir_imm_false(&b);
   nir_def *plain = nir_iadd(&b, first, own_at);
   nir_push_if(&b, nir_ine_imm(&b, size, 0));
   nir_def *own_restarts, *other_restarts;
   nir_def *own = load_index(&b, start, size, nir_iadd(&b, first, own_at), &own_restarts);
   load_index(&b, start, size, nir_iadd(&b, first, other_at), &other_restarts);
   nir_def *indexed = nir_iadd(&b, own, nir_load_base_vertex(&b));
   nir_def *restarts = nir_iand(&b, nir_ine_imm(&b, nir_channel(&b, run, 3), 0),
                                nir_ior(&b, own_restarts, other_restarts));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *vertex = nir_if_phi(&b, indexed, plain);
   nir_def *gone = nir_if_phi(&b, restarts, no);
   nir_variable *element = nir_local_variable_create(impl, glsl_uint_type(), WVK_POINT_VERTEX);
   nir_store_var(&b, element, vertex, 0x1);

   nir_variable *position_out = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
   if (!position_out) {
      position_out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      position_out->data.location = VARYING_SLOT_POS;
   }
   nir_variable *position = nir_local_variable_create(impl, glsl_vec4_type(), "wvk_line_position");
   nir_store_var(&b, position, nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_vertex_id && &intr->def != raw)
               nir_def_replace(&intr->def, vertex);
            continue;
         }
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type != nir_deref_type_var || deref->var != position_out)
            continue;
         deref->var = position;
         deref->modes = nir_var_function_temp;
      }
   }
   nir_fixup_deref_modes(nir);

   b.cursor = nir_after_impl(impl);
   nir_def *pos = nir_load_var(&b, position);
   nir_def *instance = nir_isub(&b, nir_load_instance_id(&b), nir_load_base_instance(&b));
   nir_def *other_slot = nir_iadd(&b, nir_imul(&b, instance, nir_channel(&b, run, 0)), other_at);
   nir_def *other = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE),
                                  nir_ishl_imm(&b, other_slot, 4), .align_mul = 16,
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def *scale = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                  nir_imm_int(&b, WVK_DRIVER_POINT_SCALE), .align_mul = 8,
                                  .access = ACCESS_NON_WRITEABLE);
   /* Which way the line goes, in pixels. */
   nir_def *own_xy = nir_fdiv(&b, nir_trim_vector(&b, pos, 2), nir_channel(&b, pos, 3));
   nir_def *other_xy = nir_fdiv(&b, nir_trim_vector(&b, other, 2), nir_channel(&b, other, 3));
   nir_def *d = nir_fdiv(&b, nir_fsub(&b, other_xy, own_xy), scale);
   nir_def *across = nir_fge(&b, nir_fabs(&b, nir_channel(&b, d, 0)), nir_fabs(&b, nir_channel(&b, d, 1)));
   nir_def *side = nir_bcsel(&b, up, nir_imm_float(&b, 1.0f), nir_imm_float(&b, -1.0f));
   nir_def *width = nir_fmin(&b, nir_fmax(&b, nir_channel(&b, line, 0), nir_imm_float(&b, 1.0f)),
                             nir_imm_float(&b, WVK_MAX_LINE_WIDTH));
   nir_def *reach = nir_fmul(&b, nir_fmul(&b, side, width), nir_channel(&b, pos, 3));
   nir_def *zero = nir_imm_float(&b, 0.0f);
   nir_def *dx = nir_bcsel(&b, across, zero, nir_fmul(&b, reach, nir_channel(&b, scale, 0)));
   nir_def *dy = nir_bcsel(&b, across, nir_fmul(&b, reach, nir_channel(&b, scale, 1)), zero);
   /* A rectangle's: along the normal of A to B -- d is twice the pixels,
    * from the vertex to the other end -- by half the width, and a pixel
    * more where it is smooth, the coverage falling off there. */
   nir_def *mode = nir_channel(&b, line, 2);
   nir_def *rectangle = nir_ine_imm(&b, mode, 0);
   nir_def *ab = nir_fmul_imm(&b, nir_bcsel(&b, at_b, nir_fneg(&b, d), d), 0.5f);
   nir_def *length = nir_fsqrt(&b, nir_fdot(&b, ab, ab));
   nir_def *normal = nir_bcsel(&b, nir_flt_imm(&b, length, 1e-6f), nir_imm_vec2(&b, 0.0f, 1.0f),
                               nir_fdiv(&b, nir_vec2(&b, nir_fneg(&b, nir_channel(&b, ab, 1)), nir_channel(&b, ab, 0)),
                                        length));
   nir_def *half = nir_fadd(&b, nir_fmul_imm(&b, width, 0.5f),
                            nir_bcsel(&b, nir_ieq_imm(&b, mode, 2), nir_imm_float(&b, 1.0f), zero));
   nir_def *out = nir_fmul(&b, nir_fmul_imm(&b, nir_fmul(&b, side, half), 2.0f), nir_channel(&b, pos, 3));
   dx = nir_bcsel(&b, rectangle, nir_fmul(&b, out, nir_fmul(&b, nir_channel(&b, normal, 0), nir_channel(&b, scale, 0))),
                  dx);
   dy = nir_bcsel(&b, rectangle, nir_fmul(&b, out, nir_fmul(&b, nir_channel(&b, normal, 1), nir_channel(&b, scale, 1))),
                  dy);
   nir_def *moved = nir_vec4(&b, nir_fadd(&b, nir_channel(&b, pos, 0), dx), nir_fadd(&b, nir_channel(&b, pos, 1), dy),
                             nir_channel(&b, pos, 2), nir_channel(&b, pos, 3));
   nir_store_var(&b, position_out, nir_bcsel(&b, gone, nir_imm_zero(&b, 4, 32), moved), 0xf);

   if (line_coord) {
      /* How long a segment is, of pixels: a rectangle's length, a
       * parallelogram's along its major axis. */
#define SEGMENT_LENGTH(v)                                                                                        \
      nir_bcsel(&b, rectangle, nir_fsqrt(&b, nir_fdot(&b, v, v)),                                             \
                nir_fmax(&b, nir_fabs(&b, nir_channel(&b, v, 0)), nir_fabs(&b, nir_channel(&b, v, 1))))
      /* Of a stippled strip, the segments before this one, back to the
       * strip's start or its last restart: from their ends' positions. */
      nir_variable *before = nir_local_variable_create(impl, glsl_float_type(), "wvk_line_before");
      nir_variable *at = nir_local_variable_create(impl, glsl_uint_type(), "wvk_line_segment");
      nir_store_var(&b, before, zero, 0x1);
      nir_store_var(&b, at, segment, 0x1);
      nir_push_if(&b, nir_iand(&b, nir_ine_imm(&b, nir_channel(&b, line, 1), 0),
                              nir_ine_imm(&b, nir_channel(&b, line, 3), 0)));
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *j = nir_load_var(&b, at);
         nir_break_if(&b, nir_ieq_imm(&b, j, 0));
         nir_def *prev = nir_iadd_imm(&b, j, -1);
         nir_def *no_restart = nir_imm_false(&b);
         nir_push_if(&b, nir_iand(&b, nir_ine_imm(&b, size, 0), nir_ine_imm(&b, nir_channel(&b, run, 3), 0)));
         nir_def *r0, *r1;
         load_index(&b, start, size, nir_iadd(&b, first, prev), &r0);
         load_index(&b, start, size, nir_iadd(&b, first, j), &r1);
         nir_def *restarted = nir_ior(&b, r0, r1);
         nir_pop_if(&b, NULL);
         nir_break_if(&b, nir_if_phi(&b, restarted, no_restart));
         nir_def *slot = nir_iadd(&b, nir_imul(&b, instance, nir_channel(&b, run, 0)), prev);
         nir_def *p = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE), nir_ishl_imm(&b, slot, 4),
                                    .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
         nir_def *q = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE),
                                    nir_ishl_imm(&b, nir_iadd_imm(&b, slot, 1), 4), .align_mul = 16,
                                    .access = ACCESS_NON_WRITEABLE);
         nir_def *pq = nir_fmul_imm(&b, nir_fdiv(&b, nir_fsub(&b, nir_fdiv(&b, nir_trim_vector(&b, q, 2), nir_channel(&b, q, 3)),
                                                            nir_fdiv(&b, nir_trim_vector(&b, p, 2), nir_channel(&b, p, 3))),
                                                 scale),
                                    0.5f);
         nir_store_var(&b, before, nir_fadd(&b, nir_load_var(&b, before), SEGMENT_LENGTH(pq)), 0x1);
         nir_store_var(&b, at, prev, 0x1);
      }
      nir_pop_loop(&b, loop);
      nir_pop_if(&b, NULL);
      nir_def *along = nir_fadd(&b, nir_load_var(&b, before), nir_bcsel(&b, at_b, SEGMENT_LENGTH(ab), zero));
#undef SEGMENT_LENGTH
      nir_def *across_px = nir_fmul(&b, side, nir_bcsel(&b, rectangle, half, nir_fmul_imm(&b, width, 0.5f)));
      /* The output the fragment shader's input there was given, if any
       * (match_fragment_inputs), as expand_points has it. */
      nir_variable *coord = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_VAR0 + line_coord - 1);
      if (!coord) {
         coord = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "wvk_line_coord");
         coord->data.location = VARYING_SLOT_VAR0 + line_coord - 1;
      }
      coord->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
      nir_store_var(&b, coord, nir_vec4(&b, across_px, along, zero, zero), 0xf);
   }
   nir_progress(true, impl, nir_metadata_none);
}

/* The variable of the cull distances among `mode`'s: after the clip
 * distances, in their slots (nir_merge_clip_cull_distance_vars). */
static nir_variable *
cull_distance_var(nir_shader *nir, nir_variable_mode mode)
{
   if (!nir->info.cull_distance_array_size)
      return NULL;
   const unsigned first = nir->info.clip_distance_array_size;
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (var->data.compact && var->data.location >= VARYING_SLOT_CLIP_DIST0 &&
          var->data.location <= VARYING_SLOT_CLIP_DIST1 &&
          (var->data.location - VARYING_SLOT_CLIP_DIST0) * 4 + var->data.location_frac == first)
         return var;
   }
   return NULL;
}

static int record_slot(unsigned location);

/* What transform feedback captures of a stage's outputs, from its
 * nir_xfb_info: by record slot, where a record has the output. */
static void
gather_xfb(struct wvk_shader *shader, const nir_shader *nir)
{
   const nir_xfb_info *xfb = nir->xfb_info;
   shader->xfb_buffers = 0;
   shader->xfb_output_count = 0;
   if (!xfb)
      return;
   for (unsigned b = 0; b < 4; ++b) {
      shader->xfb_strides[b] = xfb->buffers[b].stride;
      shader->xfb_streams[b] = MIN2(xfb->buffer_to_stream[b], 3);
      if (xfb->buffers_written & BITFIELD_BIT(b))
         shader->xfb_buffers |= BITFIELD_BIT(b);
   }
   for (unsigned i = 0; i < xfb->output_count && shader->xfb_output_count < WVK_MAX_XFB_OUTPUTS; ++i) {
      const nir_xfb_output_info *o = &xfb->outputs[i];
      const int slot = record_slot(o->location);
      if (slot < 0 || !o->component_mask || !(shader->xfb_buffers & BITFIELD_BIT(o->buffer)))
         continue;
      shader->xfb_outputs[shader->xfb_output_count++] = (struct wvk_xfb_output){
         .slot = slot, .component = ffs(o->component_mask) - 1, .count = util_bitcount(o->component_mask),
         .buffer = o->buffer, .offset = o->offset,
      };
   }
}

/* A varying's slot in a record (WVK_RECORD_BUILTINS), or -1 for one it
 * has not. */
static int
record_slot(unsigned location)
{
   switch (location) {
   case VARYING_SLOT_POS: return 0;
   case VARYING_SLOT_PSIZ: return 1;
   case VARYING_SLOT_CLIP_DIST0: return 2;
   case VARYING_SLOT_CLIP_DIST1: return 3;
   case VARYING_SLOT_CULL_DIST0: return 4;
   case VARYING_SLOT_CULL_DIST1: return 5;
   case VARYING_SLOT_LAYER: return 6;
   case VARYING_SLOT_VIEWPORT: return 7;
   case VARYING_SLOT_PRIMITIVE_ID: return 8;
   default:
      return location >= VARYING_SLOT_VAR0 && location < VARYING_SLOT_VAR0 + 32
                ? WVK_RECORD_BUILTINS + (int)(location - VARYING_SLOT_VAR0)
                : -1;
   }
}

/* Slot `slot` of a record, of the packed ones of `slots` (mesh_slots), or
 * -1; all of them, as they are, for no `slots`. */
static int
packed_slot(uint64_t slots, int slot)
{
   if (!slots || slot < 0)
      return slot;
   return slot < 64 && (slots & BITFIELD64_BIT(slot)) ? (int)util_bitcount64(slots & BITFIELD64_MASK(slot)) : -1;
}

/* How many generic varyings a record of these variables has: to the last
 * slot of theirs. */
static unsigned
record_vars(nir_shader *nir, nir_variable_mode mode)
{
   unsigned vars = 0;
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (var->data.location < VARYING_SLOT_VAR0 || var->data.location >= VARYING_SLOT_VAR0 + 32 || var->data.patch)
         continue;
      const struct glsl_type *type = nir_is_arrayed_io(var, nir->info.stage) ? glsl_get_array_element(var->type)
                                                                             : var->type;
      vars = MAX2(vars, var->data.location - VARYING_SLOT_VAR0 + glsl_count_vec4_slots(type, false, true));
   }
   return MIN2(vars, 32);
}

/* A patch varying's slot in a patch's record (wvk_patch_stride), or -1. */
static int
patch_slot(unsigned location)
{
   if (location == VARYING_SLOT_TESS_LEVEL_OUTER)
      return 0;
   if (location == VARYING_SLOT_TESS_LEVEL_INNER)
      return 1;
   return location >= VARYING_SLOT_PATCH0 && location < VARYING_SLOT_PATCH0 + 30
             ? 2 + (int)(location - VARYING_SLOT_PATCH0)
             : -1;
}

/* How many patch varyings a patch's record has: to the last of theirs. */
static unsigned
patch_vars(nir_shader *nir, nir_variable_mode mode)
{
   unsigned vars = 0;
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (!var->data.patch || var->data.location < VARYING_SLOT_PATCH0)
         continue;
      vars = MAX2(vars, var->data.location - VARYING_SLOT_PATCH0 + glsl_count_vec4_slots(var->type, false, true));
   }
   return MIN2(vars, 30);
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_vec4_slots(type, false, bindless);
}

/* A lowered output's store or load made one of a record in buffer
 * `binding` from byte `base`: words of 32 bits, a vec4 a slot. What is not
 * in a record is dropped, or reads as 0. */
static void
record_access_slot(nir_builder *b, nir_intrinsic_instr *intr, uint32_t binding, nir_def *base, int slot);

static void
record_access(nir_builder *b, nir_intrinsic_instr *intr, uint32_t binding, nir_def *base, bool patch)
{
   const unsigned location = nir_intrinsic_io_semantics(intr).location;
   record_access_slot(b, intr, binding, base, patch ? patch_slot(location) : record_slot(location));
}

/* An access of a record's slot `slot`, -1 for none. */
static void
record_access_slot(nir_builder *b, nir_intrinsic_instr *intr, uint32_t binding, nir_def *base, int slot)
{
   const bool store = intr->intrinsic == nir_intrinsic_store_output ||
                      intr->intrinsic == nir_intrinsic_store_per_vertex_output ||
                      intr->intrinsic == nir_intrinsic_store_per_primitive_output;
   nir_def *offset = nir_get_io_offset_src(intr)->ssa;
   const unsigned component = nir_intrinsic_component(intr);
   if (slot < 0) {
      if (store)
         nir_instr_remove(&intr->instr);
      else
         nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
      return;
   }
   nir_def *byte = nir_iadd(b, base, nir_iadd_imm(b, nir_ishl_imm(b, offset, 4), slot * 16 + component * 4));
   if (store) {
      nir_def *value = intr->src[0].ssa;
      const nir_alu_type type = nir_intrinsic_src_type(intr);
      unsigned mask = nir_intrinsic_write_mask(intr) & BITFIELD_MASK(value->num_components);
      if (value->bit_size == 16) {
         value = nir_alu_type_get_base_type(type) == nir_type_float ? nir_f2f32(b, value)
                 : nir_alu_type_get_base_type(type) == nir_type_int ? nir_i2i32(b, value)
                                                                      : nir_u2u32(b, value);
      } else if (value->bit_size == 64) {
         /* Two words a component, as its slot has them. */
         for (unsigned c = 0; c < value->num_components; ++c) {
            if (mask & BITFIELD_BIT(c))
               nir_store_ssbo(b, nir_unpack_64_2x32(b, nir_channel(b, value, c)), driver_buffer(b, binding),
                              nir_iadd_imm(b, byte, c * 8), .write_mask = 0x3, .align_mul = 4);
         }
         nir_instr_remove(&intr->instr);
         return;
      }
      /* A component at a time where some are not written: the words'
       * stores after have no holes. */
      if (mask == BITFIELD_MASK(value->num_components)) {
         nir_store_ssbo(b, value, driver_buffer(b, binding), byte, .write_mask = mask, .align_mul = 4);
      } else {
         u_foreach_bit(c, mask)
            nir_store_ssbo(b, nir_channel(b, value, c), driver_buffer(b, binding), nir_iadd_imm(b, byte, c * 4),
                           .write_mask = 0x1, .align_mul = 4);
      }
      nir_instr_remove(&intr->instr);
   } else {
      nir_def *value;
      if (intr->def.bit_size == 64) {
         nir_def *out[4];
         for (unsigned c = 0; c < intr->def.num_components; ++c)
            out[c] = nir_pack_64_2x32(b, nir_load_ssbo(b, 2, 32, driver_buffer(b, binding), nir_iadd_imm(b, byte, c * 8),
                                                       .align_mul = 4));
         value = nir_vec(b, out, intr->def.num_components);
      } else {
         value = nir_load_ssbo(b, intr->def.num_components, 32, driver_buffer(b, binding), byte, .align_mul = 4);
      }
      if (intr->def.bit_size == 16) {
         value = nir_alu_type_get_base_type(nir_intrinsic_dest_type(intr)) == nir_type_float ? nir_f2f16(b, value)
                                                                                           : nir_u2u16(b, value);
      }
      nir_def_replace(&intr->def, value);
   }
}

/* The draw's vertex, 0 its first, that is vertex `j` of the geometry
 * shader's input primitive `prim`, for the draw's topology (a
 * VkPrimitiveTopology), as Vulkan's primitive assembly has it. Or, for the
 * driver's geometry shader of a draw without one (wvk_shader_cull_geometry),
 * in the order the primitive is rasterized in, which its fragments'
 * barycentric coordinates are of: round by one, the provoking vertex where
 * it was, for a strip's odd triangles and a fan's where the provoking
 * vertex is the last, and a strip with adjacency's odd ones where it is the
 * first. */
static nir_def *
primitive_vertex(nir_builder *b, nir_def *topology, nir_def *prim, nir_def *j, nir_def *prims, bool raster_order,
                 bool provoking_last)
{
   nir_def *odd = nir_ine_imm(b, nir_iand_imm(b, prim, 1), 0);
   if (raster_order) {
      /* Of a triangle's vertices (a, b, c): (c, a, b). */
      nir_def *round = nir_bcsel(b, nir_ieq_imm(b, j, 0), nir_imm_int(b, 2), nir_iadd_imm(b, j, -1));
      nir_def *is_strip = nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
      nir_def *is_fan = nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN);
      nir_def *is_adj = nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY);
      if (provoking_last) {
         nir_def *turn = nir_ior(b, nir_iand(b, is_strip, odd), is_fan);
         j = nir_bcsel(b, turn, round, j);
      } else {
         /* Its triangle is vertices 0, 2 and 4: (2, 4, 0) of them. */
         nir_def *pair = nir_ushr_imm(b, j, 1);
         nir_def *turned = nir_bcsel(b, nir_ieq_imm(b, pair, 2), nir_imm_int(b, 0), nir_iadd_imm(b, pair, 1));
         nir_def *adj_j = nir_iadd(b, nir_ishl_imm(b, turned, 1), nir_iand_imm(b, j, 1));
         j = nir_bcsel(b, nir_iand(b, is_adj, odd), adj_j, j);
      }
   }
   /* A strip's triangle: i, i + 1, i + 2, or i, i + 2, i + 1 where odd. */
   nir_def *strip = nir_iadd(b, prim, nir_bcsel(b, nir_iand(b, odd, nir_ine_imm(b, j, 0)), nir_isub_imm(b, 3, j), j));
   /* A fan's: i + 1, i + 2, 0. */
   nir_def *fan = nir_bcsel(b, nir_ieq_imm(b, j, 2), nir_imm_int(b, 0), nir_iadd(b, prim, nir_iadd_imm(b, j, 1)));
   /* A strip's with adjacency: Vulkan's table of first, middle and last
    * primitives, even and odd, and of one alone. */
   nir_def *i2 = nir_ishl_imm(b, prim, 1);
   nir_def *first = nir_ieq_imm(b, prim, 0), *last = nir_ieq(b, prim, nir_iadd_imm(b, prims, -1));
   static const int8_t alone[6] = { 0, 1, 2, 5, 4, 3 }, head[6] = { 0, 1, 2, 6, 4, 3 };
   static const int8_t mid_odd[6] = { 2, -2, 0, 3, 4, 6 }, mid_even[6] = { 0, -2, 2, 6, 4, 3 };
   static const int8_t last_odd[6] = { 2, -2, 0, 3, 4, 5 }, last_even[6] = { 0, -2, 2, 5, 4, 3 };
   nir_def *adj = nir_imm_int(b, 0);
   for (int k = 5; k >= 0; --k) {
      nir_def *mid = nir_bcsel(b, odd, nir_imm_int(b, mid_odd[k]), nir_imm_int(b, mid_even[k]));
      nir_def *end = nir_bcsel(b, odd, nir_imm_int(b, last_odd[k]), nir_imm_int(b, last_even[k]));
      nir_def *rel = nir_bcsel(b, last, end, mid);
      nir_def *v = nir_bcsel(b, first, nir_imm_int(b, head[k]), nir_iadd(b, i2, rel));
      v = nir_bcsel(b, nir_iand(b, first, last), nir_imm_int(b, alone[k]), v);
      adj = nir_bcsel(b, nir_ieq_imm(b, j, k), v, adj);
   }
   nir_def *per = nir_bcsel(b, nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_LINE_LIST), nir_imm_int(b, 2),
                  nir_bcsel(b, nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST), nir_imm_int(b, 3),
                  nir_bcsel(b, nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY), nir_imm_int(b, 4),
                  nir_bcsel(b, nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY),
                            nir_imm_int(b, 6), nir_imm_int(b, 0)))));
   nir_def *list = nir_iadd(b, nir_imul(b, prim, per), j);
   nir_def *v = nir_bcsel(b, nir_ine_imm(b, per, 0), list, nir_iadd(b, prim, j));
   v = nir_bcsel(b, nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP), strip, v);
   v = nir_bcsel(b, nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN), fan, v);
   v = nir_bcsel(b, nir_ieq_imm(b, topology, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY), adj, v);
   return v;
}

/* The vertex streams a geometry shader emits to, to the last one: of its
 * emits, however much of its info has been gathered. */
static unsigned
wvk_geometry_streams(const nir_shader *nir)
{
   unsigned streams = 1;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_emit_vertex || intr->intrinsic == nir_intrinsic_end_primitive)
               streams = MAX2(streams, MIN2(nir_intrinsic_stream_id(intr), 3) + 1);
         }
      }
   }
   return streams;
}

/* A geometry shader as compute (key.geometry 1), which WebGPU has no stage
 * of: an invocation a primitive of the draw, instance by instance, and a
 * shader invocation of each (the driver's data, WVK_DRIVER_GEOMETRY). Its
 * inputs are the vertex shader's records (key.runs 3) of the primitive's
 * vertices; its outputs a record it keeps, which EmitVertex writes out at
 * the invocation's next vertex -- slot 0 is none, of position 0, which
 * unwritten indices name -- with the indices of what the vertex completes
 * of a strip, as a list: which the draw after draws (key.geometry 2).
 * Each vertex stream's vertices and lists are after those of all
 * invocations of the streams before (as many as the driver's data says
 * there is room for), and its primitives are counted apart, clipping's of
 * the rasterized stream's. Compute's stage after its buffers are words
 * (compile_one). */
static void
lower_geometry(nir_shader *nir, struct wvk_shader *shader, unsigned vs_vars, bool after_tess, bool stats,
               unsigned raster_stream, bool provoking_last)
{
   const unsigned vertices_in = mesa_vertices_per_prim(nir->info.gs.input_primitive);
   const unsigned streams = wvk_geometry_streams(nir);
   const unsigned max_vertices = nir->info.gs.vertices_out;
   const unsigned invocations = MAX2(nir->info.gs.invocations, 1);
   const unsigned output = nir->info.gs.output_primitive;
   const unsigned indices = wvk_geometry_indices(output, max_vertices);
   const uint32_t in_stride = wvk_record_stride(vs_vars);
   shader->record_vars = record_vars(nir, nir_var_shader_out);
   const uint32_t out_stride = wvk_record_stride(shader->record_vars);
   const unsigned slots = WVK_RECORD_BUILTINS + shader->record_vars;
   /* Its cull distances, after its clip distances. */
   const unsigned culls = cull_distance_var(nir, nir_var_shader_out) ? MIN2(nir->info.cull_distance_array_size, 8) : 0;
   const unsigned first_cull = nir->info.clip_distance_array_size;

   NIR_PASS(_, nir, nir_lower_gs_intrinsics,
            nir_lower_gs_intrinsics_per_stream | nir_lower_gs_intrinsics_count_vertices_per_primitive);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_in | nir_var_shader_out, UINT32_MAX);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out)
      var->data.driver_location = var->data.location;
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, type_size_vec4,
            nir_lower_io_lower_64bit_to_32);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   /* Which invocation of which primitive of which instance. */
   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *groups = nir_load_num_workgroups(&b);
   nir_def *g = nir_iadd(&b, nir_channel(&b, id, 0),
                         nir_imul(&b, nir_channel(&b, id, 1), nir_imul_imm(&b, nir_channel(&b, groups, 0), 64)));
   nir_def *geo = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                nir_imm_int(&b, WVK_DRIVER_GEOMETRY), .align_mul = 16,
                                .access = ACCESS_NON_WRITEABLE);
   nir_def *count = nir_channel(&b, geo, 0), *prims = nir_umax(&b, nir_channel(&b, geo, 1), nir_imm_int(&b, 1));
   nir_def *topology = nir_channel(&b, geo, 3);
   nir_def *total = nir_channel(&b, geo, 2);
   /* The invocations each stream has room for: all of them, or after
    * tessellation as many as its buffers were made for. */
   nir_def *capacity = total;
   nir_def *invocation = nir_umod_imm(&b, g, invocations);
   nir_def *primitive = nir_udiv_imm(&b, g, invocations);
   nir_def *prim = nir_umod(&b, primitive, prims);
   nir_def *instance = nir_udiv(&b, primitive, prims);
   nir_def *vertex_base = nir_imul(&b, instance, count);
   /* After tessellation, as many as the tessellator made, of its lists
    * (wvk_tessellator.c's scan): every primitive of every instance. */
   if (after_tess) {
      nir_def *tess = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                    nir_imm_int(&b, WVK_DRIVER_TESS), .align_mul = 16,
                                    .access = ACCESS_NON_WRITEABLE);
      total = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_TESS_COUNTS),
                            nir_iadd_imm(&b, nir_ishl_imm(&b, nir_channel(&b, tess, 3), 4), 13 * 4),
                            .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
      prim = primitive;
   }
   /* The vertex it writes next is the first of its own; a stream's, of
    * the stream's, after all invocations' of the streams before. */
   nir_def *first_out[4], *first_index[4];
   nir_variable *made[4];
   for (unsigned st = 0; st < streams; ++st) {
      nir_def *slot = st ? nir_iadd(&b, nir_imul_imm(&b, capacity, st), g) : g;
      first_out[st] = nir_iadd_imm(&b, nir_imul_imm(&b, slot, max_vertices), 1);
      first_index[st] = nir_imul_imm(&b, slot, indices);
      made[st] = nir_local_variable_create(impl, glsl_uint_type(), "wvk_gs_primitives");
      nir_store_var(&b, made[st], nir_imm_int(&b, 0), 0x1);
   }
   nir_variable *record = nir_local_variable_create(impl, glsl_array_type(glsl_uvec4_type(), slots, 16),
                                                    "wvk_gs_record");
   for (unsigned i = 0; i < slots; ++i)
      nir_store_deref(&b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, record), i), nir_imm_zero(&b, 4, 32),
                      0xf);
   /* The vertex unwritten indices name: outside the clip volume, which a
    * point or line of it is not drawn in either. */
   nir_push_if(&b, nir_ieq_imm(&b, g, 0));
   nir_store_ssbo(&b, nir_imm_vec4(&b, 2.0f, 2.0f, 2.0f, 1.0f), driver_buffer(&b, WVK_DRIVER_SLOT_GS_VERTICES),
                  nir_imm_int(&b, 0), .write_mask = 0xf, .align_mul = 16);
   nir_pop_if(&b, NULL);
   nir_if *run_if = nir_push_if(&b, nir_ult(&b, g, total));
   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, run_if);

   /* Emits, collected first: each is a branch, which splits its block. */
   struct util_dynarray emits;
   util_dynarray_init(&emits, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_input: {
            nir_def *slot;
            if (after_tess) {
               /* The vertex the tessellator's list names, a record of the
                * evaluation shader's. */
               nir_def *at = nir_iadd(&b, nir_imul_imm(&b, prim, vertices_in), intr->src[0].ssa);
               slot = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_INDEX), nir_ishl_imm(&b, at, 2),
                                    .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
            } else {
               slot = nir_iadd(&b, vertex_base, primitive_vertex(&b, topology, prim, intr->src[0].ssa, prims,
                                                                 nir->info.internal, provoking_last));
            }
            record_access(&b, intr, WVK_DRIVER_SLOT_CAPTURE, nir_imul_imm(&b, slot, in_stride), false);
            break;
         }
         case nir_intrinsic_load_input:
            nir_def_replace(&intr->def, nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size));
            break;
         case nir_intrinsic_load_primitive_id:
            nir_def_replace(&intr->def, prim);
            break;
         case nir_intrinsic_load_invocation_id:
            nir_def_replace(&intr->def, invocation);
            break;
         case nir_intrinsic_store_output:
         case nir_intrinsic_load_output: {
            /* The record it keeps, as words. */
            const int slot = record_slot(nir_intrinsic_io_semantics(intr).location);
            const bool store = intr->intrinsic == nir_intrinsic_store_output;
            if (slot < 0) {
               if (store)
                  nir_instr_remove(instr);
               else
                  nir_def_replace(&intr->def, nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size));
               break;
            }
            nir_deref_instr *at = nir_build_deref_array(
               &b, nir_build_deref_var(&b, record), nir_iadd_imm(&b, nir_get_io_offset_src(intr)->ssa, slot));
            const unsigned component = nir_intrinsic_component(intr);
            if (store) {
               nir_def *value = intr->src[0].ssa;
               if (value->bit_size == 16)
                  value = nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) == nir_type_float
                             ? nir_f2f32(&b, value) : nir_u2u32(&b, value);
               nir_def *words[4];
               nir_def *old = nir_load_deref(&b, at);
               const unsigned mask = nir_intrinsic_write_mask(intr);
               for (unsigned c = 0; c < 4; ++c) {
                  const int k = (int)c - (int)component;
                  words[c] = k >= 0 && k < (int)value->num_components && (mask & BITFIELD_BIT(k))
                                ? nir_channel(&b, value, k) : nir_channel(&b, old, c);
               }
               nir_store_deref(&b, at, nir_vec(&b, words, 4), 0xf);
               nir_instr_remove(instr);
            } else {
               nir_def *v = nir_channels(&b, nir_load_deref(&b, at),
                                         BITFIELD_RANGE(component, intr->def.num_components));
               if (intr->def.bit_size == 16)
                  v = nir_u2u16(&b, v);
               nir_def_replace(&intr->def, v);
            }
            break;
         }
         case nir_intrinsic_emit_vertex_with_counter:
            if (nir_intrinsic_stream_id(intr) < streams)
               util_dynarray_append(&emits, intr);
            else
               nir_instr_remove(instr);
            break;
         case nir_intrinsic_end_primitive_with_counter:
         case nir_intrinsic_set_vertex_and_primitive_count:
            nir_instr_remove(instr);
            break;
         default:
            break;
         }
      }
   }

   util_dynarray_foreach(&emits, nir_intrinsic_instr *, e) {
      nir_intrinsic_instr *intr = *e;
      const unsigned stream = nir_intrinsic_stream_id(intr);
      b.cursor = nir_before_instr(&intr->instr);
      nir_def *emitted = intr->src[0].ssa, *in_primitive = intr->src[1].ssa;
      nir_push_if(&b, nir_ult_imm(&b, emitted, max_vertices));
      /* The vertex: its record. */
      nir_def *out = nir_iadd(&b, first_out[stream], emitted);
      nir_def *base = nir_imul_imm(&b, out, out_stride);
      for (unsigned i = 0; i < slots; ++i) {
         nir_def *words = nir_load_deref(&b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, record), i));
         nir_store_ssbo(&b, words, driver_buffer(&b, WVK_DRIVER_SLOT_GS_VERTICES), nir_iadd_imm(&b, base, i * 16),
                        .write_mask = 0xf, .align_mul = 16);
      }
      /* And what it completes: a triangle of a strip, as the strip has it
       * -- i, i + 1, i + 2, or where odd i, i + 2, i + 1 -- or a segment, or
       * the point. */
      const unsigned per = output == MESA_PRIM_TRIANGLE_STRIP ? 3 : output == MESA_PRIM_LINE_STRIP ? 2 : 1;
      nir_def *n = nir_load_var(&b, made[stream]);
      nir_push_if(&b, nir_uge_imm(&b, in_primitive, per - 1));
      nir_def *at = nir_ishl_imm(&b, nir_iadd(&b, first_index[stream], nir_imul_imm(&b, n, per)), 2);
      nir_def *ids[3];
      if (per == 3) {
         nir_def *odd = nir_ine_imm(&b, nir_iand_imm(&b, in_primitive, 1), 0);
         nir_def *a = nir_iadd_imm(&b, out, -2), *m = nir_iadd_imm(&b, out, -1);
         ids[0] = a;
         ids[1] = nir_bcsel(&b, odd, out, m);
         ids[2] = nir_bcsel(&b, odd, m, out);
         /* Of the last vertex's flat varyings: from the vertex just
          * emitted, the triangle's last, round the same way. */
         if (provoking_last) {
            ids[0] = out;
            ids[1] = nir_bcsel(&b, odd, m, a);
            ids[2] = nir_bcsel(&b, odd, a, m);
         }
      } else if (per == 2) {
         ids[0] = nir_iadd_imm(&b, out, -1);
         ids[1] = out;
         if (provoking_last) {
            ids[0] = out;
            ids[1] = nir_iadd_imm(&b, out, -1);
         }
      } else {
         ids[0] = out;
      }
      /* Not where its every vertex has a cull distance of one plane
       * negative: culled, as WebGPU has no cull distances. */
      nir_def *culled = nir_imm_false(&b);
      for (unsigned c = 0; c < culls; ++c) {
         nir_def *all = nir_imm_true(&b);
         for (unsigned v = 0; v < per; ++v) {
            nir_def *d = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_GS_VERTICES),
                                       nir_iadd_imm(&b, nir_imul_imm(&b, ids[v], out_stride),
                                                    (record_slot(VARYING_SLOT_CLIP_DIST0) + (first_cull + c) / 4) * 16 +
                                                       ((first_cull + c) % 4) * 4),
                                       .align_mul = 4);
            all = nir_iand(&b, all, nir_flt_imm(&b, d, 0.0));
         }
         culled = nir_ior(&b, culled, all);
      }
      nir_push_if(&b, nir_inot(&b, culled));
      nir_store_ssbo(&b, nir_vec(&b, ids, per), driver_buffer(&b, WVK_DRIVER_SLOT_GS_INDICES), at,
                     .write_mask = BITFIELD_MASK(per), .align_mul = 4);
      nir_store_var(&b, made[stream], nir_iadd_imm(&b, n, 1), 0x1);
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);
      nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&emits);
   /* Its primitives, for the pipeline statistics query: what it made, and
    * what clipping has of them, the rasterized stream's; and for the
    * primitives generated queries, each stream's. */
   if (stats) {
      b.cursor = nir_after_impl(impl);
      nir_def *all = nir_imm_int(&b, 0);
      for (unsigned st = 0; st < streams; ++st) {
         nir_def *n = nir_load_var(&b, made[st]);
         all = nir_iadd(&b, all, n);
         unsigned counters[3], count = 0;
         counters[count++] = WVK_COUNTER_PRIMITIVES(st);
         if (st == raster_stream) {
            counters[count++] = util_logbase2(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT);
            counters[count++] = util_logbase2(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT);
         }
         nir_push_if(&b, nir_ine_imm(&b, n, 0));
         for (unsigned i = 0; i < count; ++i)
            nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS), nir_imm_int(&b, counters[i] * 4), n,
                            .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      }
      nir_push_if(&b, nir_ine_imm(&b, all, 0));
      nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS),
                      nir_imm_int(&b, util_logbase2(VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT) * 4),
                      all, .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(&b, NULL);
   }
   nir_progress(true, impl, nir_metadata_none);
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_shader_out)
      exec_node_remove(&var->node);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* The index of an invocation of compute run as a stage, rows of `width`
 * by as many workgroups as fit (wvk_cmd_draw.c's dispatch_graphics). */
static nir_def *
compute_slot(nir_builder *b, unsigned width)
{
   nir_def *id = nir_load_global_invocation_id(b, 32);
   nir_def *groups = nir_load_num_workgroups(b);
   return nir_iadd(b, nir_channel(b, id, 0),
                   nir_imul(b, nir_channel(b, id, 1), nir_imul_imm(b, nir_channel(b, groups, 0), width)));
}

/* A tessellation control shader as compute (key.tess 1): a workgroup a
 * patch of each instance, an invocation a vertex of its output patch, so
 * that barrier() is the workgroup's and gl_InvocationID the invocation's
 * index in it. Its inputs are the vertex shader's records (key.runs 3) of
 * the patch's vertices; its outputs a record a vertex and a record a patch
 * (levels, then patch varyings), in buffers that barriers make the
 * workgroup's, which the tessellator and evaluation shader read after. */
static void
lower_tcs(nir_shader *nir, struct wvk_shader *shader, unsigned vs_vars)
{
   const unsigned vertices_out = MAX2(nir->info.tess.tcs_vertices_out, 1);
   shader->record_vars = record_vars(nir, nir_var_shader_out);
   shader->patch_vars = patch_vars(nir, nir_var_shader_out);
   const uint32_t in_stride = wvk_record_stride(vs_vars);
   const uint32_t out_stride = wvk_record_stride(shader->record_vars);
   const uint32_t patch_stride = wvk_patch_stride(shader->patch_vars);

   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_in | nir_var_shader_out, UINT32_MAX);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out)
      var->data.driver_location = var->data.location;
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, type_size_vec4,
            nir_lower_io_lower_64bit_to_32);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *wg = nir_load_workgroup_id(&b);
   nir_def *groups = nir_load_num_workgroups(&b);
   nir_def *patch_global = nir_iadd(&b, nir_channel(&b, wg, 0), nir_imul(&b, nir_channel(&b, wg, 1),
                                                                          nir_channel(&b, groups, 0)));
   nir_def *invocation = nir_load_local_invocation_index(&b);
   nir_def *tess = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH), nir_imm_int(&b, WVK_DRIVER_TESS),
                                 .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   nir_def *count = nir_channel(&b, tess, 0);
   nir_def *per_instance = nir_umax(&b, nir_channel(&b, tess, 1), nir_imm_int(&b, 1));
   nir_def *vertices_in = nir_channel(&b, tess, 2);
   nir_def *instance = nir_udiv(&b, patch_global, per_instance);
   nir_def *patch = nir_umod(&b, patch_global, per_instance);
   nir_def *first_in = nir_iadd(&b, nir_imul(&b, instance, count), nir_imul(&b, patch, vertices_in));
   nir_def *patch_base = nir_imul_imm(&b, patch_global, patch_stride);
   nir_if *run_if = nir_push_if(&b, nir_ult(&b, patch_global, nir_channel(&b, tess, 3)));
   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, run_if);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_input: {
            nir_def *base = nir_imul_imm(&b, nir_iadd(&b, first_in, intr->src[0].ssa), in_stride);
            record_access(&b, intr, WVK_DRIVER_SLOT_CAPTURE, base, false);
            break;
         }
         case nir_intrinsic_load_per_vertex_output:
         case nir_intrinsic_store_per_vertex_output: {
            nir_def *vertex = intr->src[intr->intrinsic == nir_intrinsic_store_per_vertex_output ? 1 : 0].ssa;
            nir_def *base = nir_imul_imm(&b, nir_iadd(&b, nir_imul_imm(&b, patch_global, vertices_out), vertex),
                                         out_stride);
            record_access(&b, intr, WVK_DRIVER_SLOT_TESS_VERTICES, base, false);
            break;
         }
         case nir_intrinsic_load_output:
         case nir_intrinsic_store_output:
            record_access(&b, intr, WVK_DRIVER_SLOT_TESS_PATCHES, patch_base, true);
            break;
         case nir_intrinsic_load_input:
            nir_def_replace(&intr->def, nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size));
            break;
         case nir_intrinsic_load_patch_vertices_in:
            nir_def_replace(&intr->def, vertices_in);
            break;
         case nir_intrinsic_load_primitive_id:
            nir_def_replace(&intr->def, patch);
            break;
         case nir_intrinsic_load_invocation_id:
            nir_def_replace(&intr->def, invocation);
            break;
         case nir_intrinsic_barrier:
            /* What it orders of outputs is storage now. */
            if (nir_intrinsic_memory_modes(intr) & (nir_var_shader_out | nir_var_shader_in))
               nir_intrinsic_set_memory_modes(intr, (nir_intrinsic_memory_modes(intr) &
                                                     ~(nir_var_shader_out | nir_var_shader_in)) |
                                                       nir_var_mem_ssbo);
            break;
         default:
            break;
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_shader_out)
      exec_node_remove(&var->node);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* A tessellation evaluation shader as compute (key.tess 1): an invocation a
 * domain point the tessellator made, as many as it counted (an indirect
 * dispatch). The point says its patch; its inputs are the control shader's
 * records of the patch's vertices and of the patch; its outputs a record,
 * at the point's vertex of the draw after, slot 0 being the one unwritten
 * indices name. */
static void
lower_tes(nir_shader *nir, struct wvk_shader *shader, unsigned tcs_vars, unsigned tcs_patch_vars,
          unsigned patch_vertices)
{
   const unsigned domain = nir->info.tess._primitive_mode;
   shader->record_vars = record_vars(nir, nir_var_shader_out);
   const uint32_t in_stride = wvk_record_stride(tcs_vars);
   const uint32_t patch_stride = wvk_patch_stride(tcs_patch_vars);
   const uint32_t out_stride = wvk_record_stride(shader->record_vars);

   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_in | nir_var_shader_out, UINT32_MAX);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out)
      var->data.driver_location = var->data.location;
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out, type_size_vec4,
            nir_lower_io_lower_64bit_to_32);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *k = compute_slot(&b, 64);
   nir_def *tess = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH), nir_imm_int(&b, WVK_DRIVER_TESS),
                                 .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   nir_def *per_instance = nir_umax(&b, nir_channel(&b, tess, 1), nir_imm_int(&b, 1));
   nir_def *vertices = nir_imm_int(&b, MAX2(patch_vertices, 1));
   /* The points the tessellator made, after each patch's counts and
    * where they go. */
   nir_def *total = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_TESS_COUNTS),
                                  nir_ishl_imm(&b, nir_ishl_imm(&b, nir_channel(&b, tess, 3), 2), 2), .align_mul = 4,
                                  .access = ACCESS_NON_WRITEABLE);
   /* The vertex unwritten indices name: out of sight. */
   nir_push_if(&b, nir_ieq_imm(&b, k, 0));
   nir_store_ssbo(&b, nir_imm_vec4(&b, 2.0f, 2.0f, 2.0f, 1.0f), driver_buffer(&b, WVK_DRIVER_SLOT_GS_VERTICES),
                  nir_imm_int(&b, 0), .write_mask = 0xf, .align_mul = 16);
   nir_pop_if(&b, NULL);
   nir_def *point = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_TESS_POINTS), nir_ishl_imm(&b, k, 4),
                                  .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   nir_def *patch_global = nir_channel(&b, point, 3);
   nir_def *u = nir_channel(&b, point, 0), *v = nir_channel(&b, point, 1);
   nir_def *w = domain == TESS_PRIMITIVE_TRIANGLES ? nir_fsub(&b, nir_fsub_imm(&b, 1.0f, u), v)
                                                   : nir_imm_float(&b, 0.0f);
   nir_def *coord = nir_vec3(&b, u, v, w);
   nir_def *first_in = nir_imul(&b, patch_global, vertices);
   nir_def *patch_base = nir_imul_imm(&b, patch_global, patch_stride);
   nir_def *out_base = nir_imul_imm(&b, nir_iadd_imm(&b, k, 1), out_stride);
   nir_if *run_if = nir_push_if(&b, nir_ult(&b, k, total));
   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, run_if);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_input: {
            nir_def *base = nir_imul_imm(&b, nir_iadd(&b, first_in, intr->src[0].ssa), in_stride);
            record_access(&b, intr, WVK_DRIVER_SLOT_TESS_VERTICES, base, false);
            break;
         }
         case nir_intrinsic_load_input:
            record_access(&b, intr, WVK_DRIVER_SLOT_TESS_PATCHES, patch_base, true);
            break;
         case nir_intrinsic_load_output:
         case nir_intrinsic_store_output:
            record_access(&b, intr, WVK_DRIVER_SLOT_GS_VERTICES, out_base, false);
            break;
         case nir_intrinsic_load_tess_coord:
            nir_def_replace(&intr->def, nir_trim_vector(&b, coord, intr->def.num_components));
            break;
         case nir_intrinsic_load_tess_coord_xy:
            nir_def_replace(&intr->def, nir_vec2(&b, u, v));
            break;
         case nir_intrinsic_load_tess_level_outer:
         case nir_intrinsic_load_tess_level_inner: {
            const unsigned slot = intr->intrinsic == nir_intrinsic_load_tess_level_outer ? 0 : 1;
            nir_def *levels = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_TESS_PATCHES),
                                            nir_iadd_imm(&b, patch_base, slot * 16), .align_mul = 16,
                                            .access = ACCESS_NON_WRITEABLE);
            nir_def_replace(&intr->def, nir_trim_vector(&b, levels, intr->def.num_components));
            break;
         }
         case nir_intrinsic_load_patch_vertices_in:
            nir_def_replace(&intr->def, vertices);
            break;
         case nir_intrinsic_load_primitive_id:
            nir_def_replace(&intr->def, nir_umod(&b, patch_global, per_instance));
            break;
         default:
            break;
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_shader_out)
      exec_node_remove(&var->node);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* A record's slots of a variable, from binding `binding` at `base`, into
 * the variable (geometry_vertex_shader): as nir_lower_io lays it out, of
 * the packed slots of `slots` (packed_slot). */
static void
load_record_into(nir_builder *b, nir_deref_instr *deref, const struct glsl_type *type, unsigned location,
                 unsigned frac, bool compact, uint32_t binding, nir_def *base, uint64_t slots)
{
   if (compact) {
      for (unsigned e = 0; e < glsl_get_length(type); ++e) {
         const unsigned total = frac + e;
         const int slot = packed_slot(slots, record_slot(location + total / 4));
         if (slot < 0)
            continue;
         nir_def *word = nir_load_ssbo(b, 1, 32, driver_buffer(b, binding),
                                       nir_iadd_imm(b, base, slot * 16 + (total % 4) * 4), .align_mul = 4,
                                       .access = ACCESS_NON_WRITEABLE);
         nir_store_deref(b, nir_build_deref_array_imm(b, deref, e), word, 0x1);
      }
      return;
   }
   if (glsl_type_is_struct_or_ifc(type)) {
      unsigned at = location;
      for (unsigned f = 0; f < glsl_get_length(type); ++f) {
         const struct glsl_type *field = glsl_get_struct_field(type, f);
         load_record_into(b, nir_build_deref_struct(b, deref, f), field, at, 0, false, binding, base, slots);
         at += glsl_count_vec4_slots(field, false, true);
      }
      return;
   }
   if (glsl_type_is_array(type) || glsl_type_is_matrix(type)) {
      const struct glsl_type *element = glsl_type_is_array(type) ? glsl_get_array_element(type)
                                                                 : glsl_get_column_type(type);
      const unsigned n = glsl_type_is_array(type) ? glsl_get_length(type) : glsl_get_matrix_columns(type);
      const unsigned per = glsl_count_vec4_slots(element, false, true);
      for (unsigned e = 0; e < n; ++e)
         load_record_into(b, nir_build_deref_array_imm(b, deref, e), element, location + e * per, frac, false,
                          binding, base, slots);
      return;
   }
   if (glsl_type_is_vector_or_scalar(type) && glsl_get_bit_size(type) == 64) {
      /* Two words a component, two components a slot. */
      nir_def *out[4];
      const unsigned n = glsl_get_vector_elements(type);
      for (unsigned c = 0; c < n; ++c) {
         const unsigned at = frac / 2 + c;
         const int slot = packed_slot(slots, record_slot(location + at / 2));
         out[c] = slot < 0 ? nir_imm_int64(b, 0)
                           : nir_pack_64_2x32(b, nir_load_ssbo(b, 2, 32, driver_buffer(b, binding),
                                                               nir_iadd_imm(b, base, slot * 16 + (at % 2) * 8),
                                                               .align_mul = 4, .access = ACCESS_NON_WRITEABLE));
      }
      nir_store_deref(b, deref, nir_vec(b, out, n), BITFIELD_MASK(n));
      return;
   }
   const int slot = packed_slot(slots, record_slot(location));
   if (slot < 0 || !glsl_type_is_vector_or_scalar(type))
      return;
   const unsigned n = glsl_get_vector_elements(type);
   nir_def *value = nir_load_ssbo(b, n, 32, driver_buffer(b, binding), nir_iadd_imm(b, base, slot * 16 + frac * 4),
                                  .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   if (glsl_get_bit_size(type) == 16)
      value = glsl_get_base_type(type) == GLSL_TYPE_FLOAT16 ? nir_f2f16(b, value) : nir_u2u16(b, value);
   nir_store_deref(b, deref, value, BITFIELD_MASK(n));
}

static bool split_io_structs(nir_shader *nir);

/* The vertex shader of the draw after a geometry shader run as compute
 * (key.geometry 2), made of the geometry shader's source: its outputs,
 * each of the record lower_geometry wrote of the vertex vertex_index names.
 * Where the fragment shader reads barycentric coordinates or inputs of each
 * vertex (key.bary, key.per_vertex), vertex_index is where in the lists
 * the vertex is, whose index it pulls (wvk_cmd_draw.c's draw_pulled_list):
 * its corner of the primitive is its coordinate, and the primitive's
 * vertices' records the inputs, a flat uvec4 of each slot. */
static void
geometry_vertex_shader(nir_shader *nir, const struct wvk_shader_key *key)
{
   const unsigned primitive_id = key->primitive_id, raster_stream = key->raster_stream;
   const enum mesa_prim output = nir->info.stage == MESA_SHADER_GEOMETRY ? nir->info.gs.output_primitive
                                                                          : MESA_PRIM_TRIANGLE_STRIP;
   const unsigned corners = output == MESA_PRIM_TRIANGLE_STRIP ? 3 : output == MESA_PRIM_LINE_STRIP ? 2 : 1;
   const bool pulled = (key->bary || key->per_vertex) && !key->points && corners > 1;
   NIR_PASS(_, nir, split_io_structs);
   /* Of the rasterized stream's varyings, where the streams' share
    * locations: the others' are transform feedback's alone. */
   nir_foreach_shader_out_variable_safe(var, nir) {
      if (var->data.location >= VARYING_SLOT_VAR0 && !(var->data.stream & NIR_STREAM_PACKED) &&
          var->data.stream != raster_stream)
         exec_node_remove(&var->node);
   }
   const uint32_t stride = wvk_record_stride(record_vars(nir, nir_var_shader_out));
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_system_value)
      exec_node_remove(&var->node);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list list;
   nir_cf_extract(&list, nir_before_impl(impl), nir_after_impl(impl));
   nir_cf_delete(&list);
   exec_list_make_empty(&impl->locals);
   memset(&nir->info.gs, 0, sizeof(nir->info.gs));
   memset(&nir->info.tess, 0, sizeof(nir->info.tess));
   nir->info.stage = MESA_SHADER_VERTEX;
   /* A position, which the record has even of a shader that writes none:
    * the vertex unwritten indices name is out of sight. */
   if (!nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS)) {
      nir_variable *pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      pos->data.location = VARYING_SLOT_POS;
   }
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *position = nir_load_vertex_id(&b), *record = position, *corner = nir_imm_int(&b, 0);
   nir_def *start = NULL, *size = NULL, *restarts;
   if (pulled) {
      nir_def *words = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                     nir_imm_int(&b, WVK_DRIVER_POINT_INDEX), .align_mul = 8,
                                     .access = ACCESS_NON_WRITEABLE);
      start = nir_channel(&b, words, 0);
      size = nir_channel(&b, words, 1);
      corner = nir_umod_imm(&b, position, corners);
      record = load_index(&b, start, size, position, &restarts);
   }
   /* Lists that begin at their last vertex (lower_geometry's
    * provoking_last) have the primitive's vertices round by one. */
   nir_def *vertex = corner;
   if (pulled && key->provoking_last)
      vertex = nir_umod_imm(&b, nir_iadd_imm(&b, corner, corners - 1), corners);
   nir_def *base = nir_imul_imm(&b, record, stride);
   /* Of its generic varyings those the fragment shader reads: the others'
    * locations are for what else it reads, and transform feedback's
    * capture is of the records. */
   nir_foreach_shader_out_variable_safe(var, nir) {
      if (var->data.location < VARYING_SLOT_VAR0 || var->data.location == VARYING_SLOT_PRIMITIVE_ID)
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      const unsigned slots = glsl_count_attribute_slots(var->type, false);
      bool read = false;
      for (unsigned i = 0; i < slots && first + i < WVK_MAX_VARYINGS; ++i)
         read |= key->fs_inputs[first + i] != 0;
      if (!read)
         exec_node_remove(&var->node);
   }
   nir_foreach_shader_out_variable(var, nir)
      load_record_into(&b, nir_build_deref_var(&b, var), var->type, var->data.location, var->data.location_frac,
                       var->data.compact, WVK_DRIVER_SLOT_GS_VERTICES, base, 0);
   /* The coordinates, perspective and linear: 1 at its corner. */
   for (unsigned m = 0, at = key->bary; key->bary && m < 2; ++m) {
      if (!(key->bary_uses & BITFIELD_BIT(m)))
         continue;
      nir_variable *var = nir_variable_create(nir, nir_var_shader_out, glsl_vec_type(3), "wvk_bary");
      var->data.location = VARYING_SLOT_VAR0 + at++ - 1;
      var->data.interpolation = m ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH;
      nir_def *c[3];
      for (unsigned i = 0; i < 3; ++i)
         c[i] = nir_b2f32(&b, nir_ieq_imm(&b, vertex, i));
      nir_store_var(&b, var, nir_vec(&b, c, 3), 0x7);
   }
   /* The primitive's vertices' slots, the last again for a segment's
    * third; a point's are all its own. */
   const unsigned count = util_bitcount(key->per_vertex_mask);
   for (unsigned v = 0; key->per_vertex && v < 3; ++v) {
      nir_def *at = record;
      if (pulled) {
         const unsigned own = MIN2(v, corners - 1);
         at = load_index(&b, start, size,
                         nir_iadd_imm(&b, nir_isub(&b, position, corner),
                                      key->provoking_last ? (own + 1) % corners : own),
                         &restarts);
      }
      nir_def *from = nir_imul_imm(&b, at, stride);
      u_foreach_bit(i, key->per_vertex_mask) {
         nir_variable *var = nir_variable_create(nir, nir_var_shader_out, glsl_uvec4_type(), "wvk_per_vertex");
         var->data.location =
            VARYING_SLOT_VAR0 + key->per_vertex - 1 + v * count + util_bitcount(key->per_vertex_mask & BITFIELD_MASK(i));
         var->data.interpolation = INTERP_MODE_FLAT;
         const int slot = record_slot(VARYING_SLOT_VAR0 + i);
         nir_def *words = slot < 0 ? nir_imm_zero(&b, 4, 32)
                                   : nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_GS_VERTICES),
                                                   nir_iadd_imm(&b, from, slot * 16), .align_mul = 16,
                                                   .access = ACCESS_NON_WRITEABLE);
         nir_store_var(&b, var, words, 0xf);
      }
   }
   /* gl_PrimitiveID, which a vertex shader has no builtin of: a flat
    * varying, where the fragment shader reads it (lower_fs_primitive_id). */
   nir_variable *id = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_ID);
   if (id && primitive_id) {
      id->data.location = VARYING_SLOT_VAR0 + primitive_id - 1;
      id->data.interpolation = INTERP_MODE_FLAT;
   } else if (id) {
      id->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(nir);
   }
   nir_progress(true, impl, nir_metadata_none);
}

/* Mesh and task shaders (VK_EXT_mesh_shader), which WebGPU has no stages
 * of, as compute; and the vertex shader of the draw of what a mesh shader
 * made (wvk_cmd_draw.c's draw_mesh). */

/* A primitive's slot in its record (wvk_mesh_block), or -1. */
static int
primitive_slot(unsigned location)
{
   switch (location) {
   case VARYING_SLOT_PRIMITIVE_INDICES: return 0;
   case VARYING_SLOT_CULL_PRIMITIVE: return 1;
   case VARYING_SLOT_POS:
   case VARYING_SLOT_PSIZ: return -1;
   default: return record_slot(location);
   }
}

/* The slots of a record (record_slot), or a primitive's (primitive_slot),
 * that a mesh shader's vertices, or primitives, have: a bit each, of those
 * it writes -- a vertex's position, and a primitive's indices and cull,
 * whatever it does -- which its records have, packed (packed_slot). */
static uint64_t
mesh_slots(nir_shader *nir, bool per_primitive)
{
   uint64_t slots = per_primitive ? 0x3 : 0x1;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.per_primitive != per_primitive || !glsl_type_is_array(var->type))
         continue;
      const struct glsl_type *element = glsl_get_array_element(var->type);
      const unsigned n = var->data.compact ? DIV_ROUND_UP(var->data.location_frac + glsl_get_length(element), 4)
                                           : glsl_count_vec4_slots(element, false, true);
      for (unsigned i = 0; i < n; ++i) {
         const int slot = per_primitive ? primitive_slot(var->data.location + i) : record_slot(var->data.location + i);
         if (slot >= 0 && slot < 64)
            slots |= BITFIELD64_BIT(slot);
      }
   }
   return slots;
}

/* A task payload's word at `offset`, bytes from `base` in the payloads'
 * buffer, of the load's size. */
static nir_def *
load_payload(nir_builder *b, nir_def *base, nir_def *offset, unsigned components, unsigned bit_size)
{
   nir_def *byte = nir_iadd(b, base, offset);
   if (bit_size == 32)
      return nir_load_ssbo(b, components, 32, driver_buffer(b, WVK_DRIVER_SLOT_CAPTURE), byte, .align_mul = 4,
                           .access = ACCESS_NON_WRITEABLE);
   if (bit_size == 64) {
      nir_def *out[4];
      for (unsigned c = 0; c < components; ++c)
         out[c] = nir_pack_64_2x32(b, nir_load_ssbo(b, 2, 32, driver_buffer(b, WVK_DRIVER_SLOT_CAPTURE),
                                                    nir_iadd_imm(b, byte, c * 8), .align_mul = 4,
                                                    .access = ACCESS_NON_WRITEABLE));
      return nir_vec(b, out, components);
   }
   /* 8 and 16 bits: of the words they are in. */
   nir_def *out[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < components; ++c) {
      nir_def *at = nir_iadd_imm(b, byte, c * (bit_size / 8));
      nir_def *word = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_CAPTURE), nir_iand_imm(b, at, ~3),
                                    .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
      nir_def *bits = nir_ubitfield_extract(b, word, nir_ishl_imm(b, nir_iand_imm(b, at, 3), 3), nir_imm_int(b, bit_size));
      out[c] = nir_u2uN(b, bits, bit_size);
   }
   return nir_vec(b, out, components);
}

/* The workgroup of a mesh or task shader run as compute: its index in
 * the dispatch, rows of 65535 (dispatch_graphics_groups), as wide as the
 * header's `dispatch` says. Not the number of workgroups, which Tint has
 * as a private variable and whose uniformity it cannot see: a barrier
 * under this index's test would have it broadcast through workgroup
 * storage, of which the shader may use all there is. */
static nir_def *
mesh_group_index(nir_builder *b, unsigned dispatch)
{
   nir_def *wg = nir_load_workgroup_id(b);
   nir_def *width = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_TESS_COUNTS), nir_imm_int(b, dispatch * 4),
                                  .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   return nir_iadd(b, nir_channel(b, wg, 0), nir_imul(b, nir_channel(b, wg, 1), width));
}

/* A word of a mesh draw's header, which its passes read. */
static nir_def *
mesh_header(nir_builder *b, unsigned word, unsigned n)
{
   return nir_load_ssbo(b, n, 32, driver_buffer(b, WVK_DRIVER_SLOT_TESS_COUNTS), nir_imm_int(b, word * 4),
                        .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
}

/* Workgroup `index` of a grid of `dims`, as an ID. */
static nir_def *
unflatten_group(nir_builder *b, nir_def *index, nir_def *dims)
{
   nir_def *x = nir_umax(b, nir_channel(b, dims, 0), nir_imm_int(b, 1));
   nir_def *y = nir_umax(b, nir_channel(b, dims, 1), nir_imm_int(b, 1));
   return nir_vec3(b, nir_umod(b, index, x), nir_umod(b, nir_udiv(b, index, x), y), nir_udiv(b, index, nir_imul(b, x, y)));
}

/* The shader's workgroup ID, count and global invocation ID, and its base
 * group's, as the locals at the start say. */
static bool
lower_mesh_ids(nir_builder *b, nir_intrinsic_instr *intr, nir_variable *id, nir_variable *count)
{
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
      nir_def_replace(&intr->def, nir_load_var(b, id));
      return true;
   case nir_intrinsic_load_num_workgroups:
      nir_def_replace(&intr->def, nir_load_var(b, count));
      return true;
   case nir_intrinsic_load_base_workgroup_id:
      nir_def_replace(&intr->def, nir_imm_zero(b, 3, 32));
      return true;
   case nir_intrinsic_barrier: {
      /* Of outputs and payloads, which are buffers' now. */
      const nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
      const nir_variable_mode moved = nir_var_shader_out | nir_var_mem_task_payload;
      if (!(modes & moved))
         return false;
      nir_intrinsic_set_memory_modes(intr, (modes & ~moved) | nir_var_mem_ssbo);
      return true;
   }
   case nir_intrinsic_load_draw_id:
      /* DrawIndex, which the draw's words say (set_draw_parameters). */
      nir_def_replace(&intr->def, nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                                                nir_imm_int(b, WVK_DRIVER_DRAW_OFFSET + 8), .align_mul = 4,
                                                .access = ACCESS_NON_WRITEABLE));
      return true;
   case nir_intrinsic_load_global_invocation_id: {
      nir_def *size = nir_imm_ivec3(b, b->shader->info.workgroup_size[0], b->shader->info.workgroup_size[1],
                                    b->shader->info.workgroup_size[2]);
      nir_def *global = nir_iadd(b, nir_imul(b, nir_load_var(b, id), size), nir_load_local_invocation_id(b));
      nir_def_replace(&intr->def, nir_u2uN(b, global, intr->def.bit_size));
      return true;
   }
   default:
      return false;
   }
}

/* A mesh shader as compute (key.mesh 1): a workgroup a mesh workgroup of
 * the draw -- of the dispatch the draw says, or, after a task shader, of
 * the grid the task workgroup it finds in the launches' sums launched,
 * reading its payload. Its outputs are a record of each vertex, at
 * WVK_DRIVER_SLOT_GS_VERTICES, and a block of its primitives' records, at
 * WVK_DRIVER_SLOT_GS_INDICES, which SetMeshOutputsEXT's counts begin; the
 * draw after reads them (key.mesh 2). */
static void
lower_mesh(nir_shader *nir, struct wvk_shader *shader, bool after_task, bool stats)
{
   const unsigned max_vertices = nir->info.mesh.max_vertices_out;
   const unsigned max_primitives = nir->info.mesh.max_primitives_out;
   const uint64_t vertex_slots = mesh_slots(nir, false), prim_slots = mesh_slots(nir, true);
   shader->record_vars = util_bitcount64(vertex_slots);
   shader->prim_vars = util_bitcount64(prim_slots);
   const uint32_t vertex_stride = 16 * shader->record_vars;
   const uint32_t prim_stride = 16 * shader->prim_vars;
   const uint32_t block = wvk_mesh_block(max_primitives, shader->prim_vars);

   /* The payload's size is its layout's. */
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_task_payload, glsl_get_natural_size_align_bytes);
   const uint32_t payload = wvk_payload_stride(nir->info.task_payload_size);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload, nir_address_format_32bit_offset);
   /* A halt, which ntv has none of, is a return of the one function. */
   NIR_PASS(_, nir, nir_lower_halt_to_return);
   NIR_PASS(_, nir, nir_lower_returns);
   /* A component of an output's vector, which lower_io would have none of:
    * a store of it, or of the vector with it. */
   NIR_PASS(_, nir, nir_lower_array_deref_of_vec, nir_var_shader_out, NULL,
            nir_lower_direct_array_deref_of_vec_load | nir_lower_indirect_array_deref_of_vec_load |
               nir_lower_direct_array_deref_of_vec_store | nir_lower_indirect_array_deref_of_vec_store);
   nir_foreach_shader_out_variable(var, nir)
      var->data.driver_location = var->data.location;
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_out, type_size_vec4, nir_lower_io_lower_64bit_to_32);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *id = nir_local_variable_create(impl, glsl_uvec_type(3), "wvk_mesh_id");
   nir_variable *count = nir_local_variable_create(impl, glsl_uvec_type(3), "wvk_mesh_count");
   nir_variable *group = nir_local_variable_create(impl, glsl_uint_type(), "wvk_mesh_group");
   nir_variable *payload_base = nir_local_variable_create(impl, glsl_uint_type(), "wvk_mesh_payload");
   nir_variable *made = nir_local_variable_create(impl, glsl_uint_type(), "wvk_mesh_primitives");
   nir_builder b = nir_builder_create(impl);

   /* What the body reads and writes, of the locals the start sets. */
   nir_foreach_block(blk, impl) {
      nir_foreach_instr_safe(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (lower_mesh_ids(&b, intr, id, count))
            continue;
         b.cursor = nir_before_instr(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_per_vertex_output:
         case nir_intrinsic_store_per_vertex_output: {
            nir_def *vertex = intr->src[intr->intrinsic == nir_intrinsic_store_per_vertex_output ? 1 : 0].ssa;
            nir_def *at = nir_iadd(&b, nir_imul_imm(&b, nir_load_var(&b, group), max_vertices), vertex);
            record_access_slot(&b, intr, WVK_DRIVER_SLOT_GS_VERTICES, nir_imul_imm(&b, at, vertex_stride),
                               packed_slot(vertex_slots, record_slot(nir_intrinsic_io_semantics(intr).location)));
            break;
         }
         case nir_intrinsic_load_per_primitive_output:
         case nir_intrinsic_store_per_primitive_output: {
            nir_def *prim = intr->src[intr->intrinsic == nir_intrinsic_store_per_primitive_output ? 1 : 0].ssa;
            nir_def *base = nir_iadd(&b, nir_imul_imm(&b, nir_load_var(&b, group), block),
                                     nir_iadd_imm(&b, nir_imul_imm(&b, prim, prim_stride), 16));
            record_access_slot(&b, intr, WVK_DRIVER_SLOT_GS_INDICES, base,
                               packed_slot(prim_slots, primitive_slot(nir_intrinsic_io_semantics(intr).location)));
            break;
         }
         case nir_intrinsic_load_output:
            nir_def_replace(&intr->def, nir_imm_zero(&b, intr->def.num_components, intr->def.bit_size));
            break;
         case nir_intrinsic_store_output:
            nir_instr_remove(instr);
            break;
         case nir_intrinsic_set_vertex_and_primitive_count: {
            /* The first invocation's counts are the workgroup's. */
            nir_def *counts = nir_vec2(&b, intr->src[0].ssa, intr->src[1].ssa);
            nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
            nir_store_ssbo(&b, counts, driver_buffer(&b, WVK_DRIVER_SLOT_GS_INDICES),
                           nir_imul_imm(&b, nir_load_var(&b, group), block), .write_mask = 0x3, .align_mul = 8);
            nir_pop_if(&b, NULL);
            nir_store_var(&b, made, intr->src[1].ssa, 0x1);
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_load_task_payload:
            nir_def_replace(&intr->def, load_payload(&b, nir_load_var(&b, payload_base), intr->src[0].ssa,
                                                     intr->def.num_components, intr->def.bit_size));
            break;
         default:
            break;
         }
      }
   }

   /* The start: which mesh workgroup, of which task workgroup's grid. Its
    * records are the round's (draw_mesh). */
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   b.cursor = nir_before_impl(impl);
   nir_def *local = mesh_group_index(&b, WVK_MESH_DISPATCH);
   nir_store_var(&b, group, local, 0x1);
   nir_def *m = nir_iadd(&b, local, mesh_header(&b, WVK_MESH_BASE, 1));
   nir_store_var(&b, made, nir_imm_int(&b, 0), 0x1);
   nir_def *total = mesh_header(&b, WVK_MESH_TOTAL, 1);
   if (after_task) {
      /* The last task workgroup whose sum of those before is at most m. */
      nir_def *tasks = mesh_header(&b, WVK_MESH_FIRST_TOTAL, 1);
      nir_variable *lo = nir_local_variable_create(impl, glsl_uint_type(), "wvk_lo");
      nir_variable *hi = nir_local_variable_create(impl, glsl_uint_type(), "wvk_hi");
      nir_store_var(&b, lo, nir_imm_int(&b, 0), 0x1);
      nir_store_var(&b, hi, nir_usub_sat(&b, tasks, nir_imm_int(&b, 1)), 0x1);
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *l = nir_load_var(&b, lo), *h = nir_load_var(&b, hi);
         nir_break_if(&b, nir_uge(&b, l, h));
         nir_def *mid = nir_ushr_imm(&b, nir_iadd_imm(&b, nir_iadd(&b, l, h), 1), 1);
         nir_def *sum = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_TESS_PATCHES),
                                      nir_iadd_imm(&b, nir_ishl_imm(&b, mid, 4), 12), .align_mul = 4,
                                      .access = ACCESS_NON_WRITEABLE);
         nir_def *below = nir_uge(&b, m, sum);
         nir_store_var(&b, lo, nir_bcsel(&b, below, mid, l), 0x1);
         nir_store_var(&b, hi, nir_bcsel(&b, below, h, nir_iadd_imm(&b, mid, -1)), 0x1);
      }
      nir_pop_loop(&b, loop);
      nir_def *t = nir_load_var(&b, lo);
      nir_def *launch = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_TESS_PATCHES), nir_ishl_imm(&b, t, 4),
                                      .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
      nir_def *dims = nir_trim_vector(&b, launch, 3);
      nir_store_var(&b, count, dims, 0x7);
      nir_store_var(&b, id, unflatten_group(&b, nir_isub(&b, m, nir_channel(&b, launch, 3)), dims), 0x7);
      nir_store_var(&b, payload_base, nir_imul_imm(&b, t, payload), 0x1);
   } else {
      nir_def *dims = mesh_header(&b, WVK_MESH_FIRST, 3);
      nir_store_var(&b, count, dims, 0x7);
      nir_store_var(&b, id, unflatten_group(&b, m, dims), 0x7);
      nir_store_var(&b, payload_base, nir_imm_int(&b, 0), 0x1);
   }
   nir_if *run_if = nir_push_if(&b, nir_ult(&b, local, total));
   {
      /* Its block's counts and culls none, until it says otherwise: the
       * buffers are the submit's mesh draws', which the last left as they
       * were. A primitive an invocation, round the workgroup. */
      const unsigned invocations = MAX2(nir->info.workgroup_size[0] * nir->info.workgroup_size[1] *
                                           nir->info.workgroup_size[2], 1);
      nir_def *index = nir_load_local_invocation_index(&b);
      nir_def *at = nir_imul_imm(&b, local, block);
      nir_push_if(&b, nir_ieq_imm(&b, index, 0));
      nir_store_ssbo(&b, nir_imm_zero(&b, 2, 32), driver_buffer(&b, WVK_DRIVER_SLOT_GS_INDICES), at, .write_mask = 0x3,
                     .align_mul = 8);
      nir_pop_if(&b, NULL);
      nir_variable *p = nir_local_variable_create(impl, glsl_uint_type(), "wvk_mesh_cull");
      nir_store_var(&b, p, index, 0x1);
      nir_loop *loop = nir_push_loop(&b);
      {
         nir_def *prim = nir_load_var(&b, p);
         nir_break_if(&b, nir_uge_imm(&b, prim, max_primitives));
         nir_store_ssbo(&b, nir_imm_int(&b, 0), driver_buffer(&b, WVK_DRIVER_SLOT_GS_INDICES),
                        nir_iadd(&b, at, nir_iadd_imm(&b, nir_imul_imm(&b, prim, prim_stride), 32)),
                        .write_mask = 0x1, .align_mul = 4);
         nir_store_var(&b, p, nir_iadd_imm(&b, prim, invocations), 0x1);
      }
      nir_pop_loop(&b, loop);
      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_ssbo);
   }
   nir_cf_reinsert(&body, b.cursor);
   /* For the queries: its invocations, and the primitives it made. */
   b.cursor = nir_after_cf_list(&run_if->then_list);
   if (stats) {
      nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS),
                      nir_imm_int(&b, util_logbase2(VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT) * 4),
                      nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
      nir_def *n = nir_load_var(&b, made);
      nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS), nir_imm_int(&b, WVK_COUNTER_MESH_PRIMITIVES * 4),
                      n, .atomic_op = nir_atomic_op_iadd);
      /* Clipping's too, of the primitives the draw rasterizes. */
      nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS),
                      nir_imm_int(&b, util_logbase2(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT) * 4), n,
                      .atomic_op = nir_atomic_op_iadd);
      nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS),
                      nir_imm_int(&b, util_logbase2(VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT) * 4), n,
                      .atomic_op = nir_atomic_op_iadd);
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, run_if);
   nir_progress(true, impl, nir_metadata_none);
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_out | nir_var_mem_task_payload)
      exec_node_remove(&var->node);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* A task shader as compute (key.task 1): a workgroup a task workgroup of
 * the draw, whose payload is at WVK_DRIVER_SLOT_CAPTURE and whose launch --
 * the grid of mesh workgroups EmitMeshTasksEXT says -- at
 * WVK_DRIVER_SLOT_TESS_PATCHES, which the scan after sums (draw_mesh). */
static void
lower_task(nir_shader *nir, struct wvk_shader *shader, bool stats)
{
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_task_payload, glsl_get_natural_size_align_bytes);
   const uint32_t payload = wvk_payload_stride(nir->info.task_payload_size);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_task_payload, nir_address_format_32bit_offset);
   /* EmitMeshTasksEXT ends the invocation: a halt after it, which is a
    * return of the one function, the rest of the body not run. */
   NIR_PASS(_, nir, nir_lower_halt_to_return);
   NIR_PASS(_, nir, nir_lower_returns);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *id = nir_local_variable_create(impl, glsl_uvec_type(3), "wvk_task_id");
   nir_variable *count = nir_local_variable_create(impl, glsl_uvec_type(3), "wvk_task_count");
   nir_variable *group = nir_local_variable_create(impl, glsl_uint_type(), "wvk_task_group");
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(blk, impl) {
      nir_foreach_instr_safe(instr, blk) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (lower_mesh_ids(&b, intr, id, count))
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *base = NULL;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_task_payload:
         case nir_intrinsic_store_task_payload:
         case nir_intrinsic_task_payload_atomic:
         case nir_intrinsic_task_payload_atomic_swap:
            base = nir_imul_imm(&b, nir_load_var(&b, group), payload);
            break;
         default:
            break;
         }
         switch (intr->intrinsic) {
         case nir_intrinsic_load_task_payload: {
            nir_def *byte = nir_iadd(&b, base, intr->src[0].ssa);
            nir_def *v;
            if (intr->def.bit_size == 32) {
               v = nir_load_ssbo(&b, intr->def.num_components, 32, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE), byte,
                                 .align_mul = 4);
            } else {
               v = load_payload(&b, base, intr->src[0].ssa, intr->def.num_components, intr->def.bit_size);
            }
            nir_def_replace(&intr->def, v);
            break;
         }
         case nir_intrinsic_store_task_payload: {
            nir_def *value = intr->src[0].ssa;
            nir_def *byte = nir_iadd(&b, base, intr->src[1].ssa);
            const unsigned mask = nir_intrinsic_write_mask(intr);
            if (value->bit_size == 64) {
               for (unsigned c = 0; c < value->num_components; ++c) {
                  if (mask & BITFIELD_BIT(c))
                     nir_store_ssbo(&b, nir_unpack_64_2x32(&b, nir_channel(&b, value, c)),
                                    driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE), nir_iadd_imm(&b, byte, c * 8),
                                    .write_mask = 0x3, .align_mul = 4);
               }
            } else if (value->bit_size < 32) {
               /* Of the bits of their words, which others may be storing
                * the rest of. */
               for (unsigned c = 0; c < value->num_components; ++c) {
                  if (!(mask & BITFIELD_BIT(c)))
                     continue;
                  nir_def *at = nir_iadd_imm(&b, byte, c * (value->bit_size / 8));
                  nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, at, 3), 3);
                  nir_def *bits = nir_ishl(&b, nir_u2u32(&b, nir_channel(&b, value, c)), shift);
                  nir_def *keep = nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, BITFIELD_MASK(value->bit_size)), shift));
                  nir_def *word_at = nir_iand_imm(&b, at, ~3);
                  nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE), word_at, keep,
                                  .atomic_op = nir_atomic_op_iand);
                  nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE), word_at, bits,
                                  .atomic_op = nir_atomic_op_ior);
               }
            } else {
               nir_store_ssbo(&b, value, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE), byte, .write_mask = mask,
                              .align_mul = 4);
            }
            nir_instr_remove(instr);
            break;
         }
         case nir_intrinsic_task_payload_atomic:
            nir_def_replace(&intr->def, nir_ssbo_atomic(&b, intr->def.bit_size, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE),
                                                        nir_iadd(&b, base, intr->src[0].ssa), intr->src[1].ssa,
                                                        .atomic_op = nir_intrinsic_atomic_op(intr)));
            break;
         case nir_intrinsic_task_payload_atomic_swap:
            nir_def_replace(&intr->def,
                            nir_ssbo_atomic_swap(&b, intr->def.bit_size, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE),
                                                 nir_iadd(&b, base, intr->src[0].ssa), intr->src[1].ssa,
                                                 intr->src[2].ssa, .atomic_op = nir_intrinsic_atomic_op(intr)));
            break;
         case nir_intrinsic_launch_mesh_workgroups: {
            /* The first invocation's grid is the workgroup's. */
            nir_def *dims = intr->src[0].ssa;
            nir_push_if(&b, nir_ieq_imm(&b, nir_load_local_invocation_index(&b), 0));
            nir_store_ssbo(&b, dims, driver_buffer(&b, WVK_DRIVER_SLOT_TESS_PATCHES),
                           nir_ishl_imm(&b, nir_load_var(&b, group), 4), .write_mask = 0x7, .align_mul = 16);
            nir_pop_if(&b, NULL);
            nir_instr_remove(instr);
            break;
         }
         default:
            break;
         }
      }
   }
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   b.cursor = nir_before_impl(impl);
   nir_def *t = mesh_group_index(&b, WVK_MESH_FIRST_DISPATCH);
   nir_store_var(&b, group, t, 0x1);
   nir_def *dims = mesh_header(&b, WVK_MESH_FIRST, 3);
   nir_store_var(&b, count, dims, 0x7);
   nir_store_var(&b, id, unflatten_group(&b, t, dims), 0x7);
   nir_if *run_if = nir_push_if(&b, nir_ult(&b, t, mesh_header(&b, WVK_MESH_FIRST_TOTAL, 1)));
   nir_cf_reinsert(&body, b.cursor);
   b.cursor = nir_after_cf_list(&run_if->then_list);
   if (stats)
      nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS),
                      nir_imm_int(&b, util_logbase2(VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT) * 4),
                      nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
   nir_pop_if(&b, run_if);
   nir_progress(true, impl, nir_metadata_none);
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_mem_task_payload)
      exec_node_remove(&var->node);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* The vertex shader of the draw after a mesh shader run as compute (key.mesh
 * 2), made of its source: a vertex a corner of a primitive of each mesh
 * workgroup, as many as it may make -- those it did not, or culled, or of
 * a vertex it did not, out of sight. Its outputs are the vertex's record's,
 * and the primitive's, flat, from its record. */
static void
mesh_vertex_shader(nir_shader *nir, const struct wvk_shader_key *key)
{
   const unsigned max_vertices = nir->info.mesh.max_vertices_out;
   const unsigned max_primitives = nir->info.mesh.max_primitives_out;
   const unsigned corners = nir->info.mesh.primitive_type == MESA_PRIM_POINTS  ? 1
                            : nir->info.mesh.primitive_type == MESA_PRIM_LINES ? 2
                                                                               : 3;
   const uint64_t slots[2] = { mesh_slots(nir, false), mesh_slots(nir, true) };
   const uint32_t vertex_stride = 16 * util_bitcount64(slots[0]);
   const uint32_t prim_stride = 16 * util_bitcount64(slots[1]);
   const uint32_t block = wvk_mesh_block(max_primitives, util_bitcount64(slots[1]));
   /* Its cull distances, after its clip distances. */
   const unsigned culls = cull_distance_var(nir, nir_var_shader_out) ? MIN2(nir->info.cull_distance_array_size, 8) : 0;
   const unsigned first_cull = nir->info.clip_distance_array_size;

   /* Its outputs, a vertex's or a primitive's: not arrays. A primitive's
    * are flat. */
   struct util_dynarray outs[2];
   util_dynarray_init(&outs[0], NULL);
   util_dynarray_init(&outs[1], NULL);
   nir_foreach_shader_out_variable_safe(var, nir) {
      const unsigned loc = var->data.location;
      if (!glsl_type_is_array(var->type) || loc == VARYING_SLOT_PRIMITIVE_INDICES || loc == VARYING_SLOT_CULL_PRIMITIVE ||
          loc == VARYING_SLOT_PRIMITIVE_SHADING_RATE) {
         exec_node_remove(&var->node);
         continue;
      }
      var->type = glsl_get_array_element(var->type);
      const bool of_primitive = var->data.per_primitive;
      if (of_primitive) {
         var->data.interpolation = INTERP_MODE_FLAT;
         var->data.per_primitive = false;
      }
      util_dynarray_append(&outs[of_primitive], var);
   }
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_shader_in | nir_var_system_value | nir_var_mem_task_payload |
                                                     nir_var_mem_shared)
      exec_node_remove(&var->node);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list list;
   nir_cf_extract(&list, nir_before_impl(impl), nir_after_impl(impl));
   nir_cf_delete(&list);
   exec_list_make_empty(&impl->locals);
   memset(&nir->info.mesh, 0, sizeof(nir->info.mesh));
   nir->info.stage = MESA_SHADER_VERTEX;
   nir->info.shared_size = 0;
   nir->info.task_payload_size = 0;
   nir_variable *pos = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
   if (!pos) {
      pos = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
      pos->data.location = VARYING_SLOT_POS;
   }

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *position = nir_load_vertex_id(&b);
   nir_def *prim = nir_udiv_imm(&b, position, corners);
   nir_def *corner = nir_umod_imm(&b, position, corners);
   nir_def *m = nir_udiv_imm(&b, prim, max_primitives);
   nir_def *local = nir_umod_imm(&b, prim, max_primitives);
   nir_def *at = nir_imul_imm(&b, m, block);
   nir_def *made = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_GS_INDICES), at, .align_mul = 8,
                                 .access = ACCESS_NON_WRITEABLE);
   nir_def *record = nir_iadd(&b, at, nir_iadd_imm(&b, nir_imul_imm(&b, local, prim_stride), 16));
   nir_def *indices = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_GS_INDICES), record, .align_mul = 16,
                                    .access = ACCESS_NON_WRITEABLE);
   nir_def *culled = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_GS_INDICES),
                                   nir_iadd_imm(&b, record, 16), .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   /* Its corner, round by one where the provoking vertex is the last, whose
    * flat varyings WebGPU's first is to have. */
   nir_def *vertex = corner;
   if (key->provoking_last && corners > 1)
      vertex = nir_umod_imm(&b, nir_iadd_imm(&b, corner, corners - 1), corners);
   nir_def *own = nir_channel(&b, indices, 0);
   for (unsigned c = 1; c < corners; ++c)
      own = nir_bcsel(&b, nir_ieq_imm(&b, vertex, c), nir_channel(&b, indices, c), own);
   nir_def *valid = nir_iand(&b, nir_ult(&b, local, nir_channel(&b, made, 1)), nir_ieq_imm(&b, culled, 0));
   for (unsigned c = 0; c < corners; ++c)
      valid = nir_iand(&b, valid, nir_ult(&b, nir_channel(&b, indices, c), nir_channel(&b, made, 0)));
   /* Culled by a distance every corner's is negative of: WebGPU has no
    * cull distances. */
   for (unsigned i = 0; i < culls; ++i) {
      const unsigned at = first_cull + i;
      const int slot = packed_slot(slots[0], record_slot(VARYING_SLOT_CLIP_DIST0 + at / 4));
      if (slot < 0)
         continue;
      nir_def *outside = nir_imm_true(&b);
      for (unsigned c = 0; c < corners; ++c) {
         nir_def *corner_at = nir_iadd(&b, nir_imul_imm(&b, m, max_vertices),
                                       nir_umin(&b, nir_channel(&b, indices, c), nir_imm_int(&b, max_vertices - 1)));
         nir_def *d = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_GS_VERTICES),
                                    nir_iadd_imm(&b, nir_imul_imm(&b, corner_at, vertex_stride), slot * 16 + (at % 4) * 4),
                                    .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
         outside = nir_iand(&b, outside, nir_flt_imm(&b, d, 0.0));
      }
      valid = nir_iand(&b, valid, nir_inot(&b, outside));
   }
   nir_def *vertex_base =
      nir_imul_imm(&b, nir_iadd(&b, nir_imul_imm(&b, m, max_vertices), nir_umin(&b, own, nir_imm_int(&b, max_vertices - 1))),
                   vertex_stride);
   for (unsigned k = 0; k < 2; ++k) {
      util_dynarray_foreach(&outs[k], nir_variable *, v) {
         nir_variable *var = *v;
         load_record_into(&b, nir_build_deref_var(&b, var), var->type, var->data.location, var->data.location_frac,
                          var->data.compact, k ? WVK_DRIVER_SLOT_GS_INDICES : WVK_DRIVER_SLOT_GS_VERTICES,
                          k ? record : vertex_base, slots[k]);
      }
      util_dynarray_fini(&outs[k]);
   }
   /* What the fragment shader reads of the primitive's vertices
    * (key.bary, key.per_vertex), as geometry_vertex_shader writes them:
    * the coordinates, perspective and linear, 1 at the vertex's corner;
    * and the vertices' slots, in the primitive's order, the last again for
    * a segment's third, a point's all its own. */
   for (unsigned k = 0, loc = key->bary; key->bary && k < 2; ++k) {
      if (!(key->bary_uses & BITFIELD_BIT(k)))
         continue;
      nir_variable *var = nir_variable_create(nir, nir_var_shader_out, glsl_vec_type(3), "wvk_bary");
      var->data.location = VARYING_SLOT_VAR0 + loc++ - 1;
      var->data.interpolation = k ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH;
      nir_def *c[3];
      for (unsigned i = 0; i < 3; ++i)
         c[i] = nir_b2f32(&b, nir_ieq_imm(&b, vertex, i));
      nir_store_var(&b, var, nir_vec(&b, c, 3), 0x7);
   }
   const unsigned per_vertex_count = util_bitcount(key->per_vertex_mask);
   for (unsigned v = 0; key->per_vertex && v < 3; ++v) {
      nir_def *index = nir_umin(&b, nir_channel(&b, indices, MIN2(v, corners - 1)), nir_imm_int(&b, max_vertices - 1));
      nir_def *from = nir_imul_imm(&b, nir_iadd(&b, nir_imul_imm(&b, m, max_vertices), index), vertex_stride);
      u_foreach_bit(i, key->per_vertex_mask) {
         nir_variable *var = nir_variable_create(nir, nir_var_shader_out, glsl_uvec4_type(), "wvk_per_vertex");
         var->data.location = VARYING_SLOT_VAR0 + key->per_vertex - 1 + v * per_vertex_count +
                              util_bitcount(key->per_vertex_mask & BITFIELD_MASK(i));
         var->data.interpolation = INTERP_MODE_FLAT;
         const int slot = packed_slot(slots[0], record_slot(VARYING_SLOT_VAR0 + i));
         nir_def *words = slot < 0 ? nir_imm_zero(&b, 4, 32)
                                   : nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_GS_VERTICES),
                                                   nir_iadd_imm(&b, from, slot * 16), .align_mul = 16,
                                                   .access = ACCESS_NON_WRITEABLE);
         nir_store_var(&b, var, words, 0xf);
      }
   }
   /* gl_PrimitiveID, which a vertex shader has no builtin of: a flat
    * varying, where the fragment shader reads it (lower_fs_primitive_id). */
   nir_variable *id = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_ID);
   if (key->primitive_id) {
      if (!id) {
         id = nir_variable_create(nir, nir_var_shader_out, glsl_int_type(), "wvk_primitive_id");
         nir_store_var(&b, id, nir_imm_int(&b, 0), 0x1);
      }
      id->data.location = VARYING_SLOT_VAR0 + key->primitive_id - 1;
      id->data.interpolation = INTERP_MODE_FLAT;
   } else if (id) {
      id->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(nir);
   }
   /* Out of sight, for one not made. */
   nir_def *p = nir_load_var(&b, pos);
   nir_store_var(&b, pos, nir_bcsel(&b, valid, p, nir_imm_zero(&b, 4, 32)), 0xf);
   nir_progress(true, impl, nir_metadata_none);
}

/* Whether an instruction writes storage: a buffer, or an image. */
static bool
writes_storage_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   bool *writes = data;
   switch (intr->intrinsic) {
   case nir_intrinsic_store_deref:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      *writes |= nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_mem_ssbo);
      break;
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      *writes = true;
      break;
   default:
      break;
   }
   return false;
}

/* A vertex shader's storage writes gone, for the draw: WebGPU's vertex
 * shaders write no storage, and its compute shader has done them before
 * (run_vertices). An atomic gives the value as it is. Those to buffers
 * first, and to images (`data` non-NULL) once the images the shader
 * writes have their formats, which they then have as its compute
 * shader's do (format_storage_images). */
static bool
strip_storage_writes_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool images = data != NULL;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_store_deref:
      if (images || !nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_mem_ssbo))
         return false;
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      if (images || !nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_mem_ssbo))
         return false;
      nir_def_replace(&intr->def, nir_load_deref(b, nir_src_as_deref(intr->src[0])));
      return true;
   case nir_intrinsic_image_deref_store:
      if (!images)
         return false;
      nir_instr_remove(&intr->instr);
      return true;
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      if (!images)
         return false;
      nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
      return true;
   default:
      return false;
   }
}

/* A vertex shader as the compute shader doing its storage writes (key.runs;
 * vertexPipelineStoresAndAtomics): an invocation a vertex of each instance
 * of the draw the driver's data has (WVK_DRIVER_VERTEX_RUN) -- the vertex
 * an index of the index buffer for an indexed draw, but where it restarts
 * primitives -- with its attributes all pulled there, and its outputs gone;
 * or with `capture`, their clip positions kept, 16 bytes a vertex at
 * WVK_DRIVER_SLOT_CAPTURE. Compute's stage after its buffers are words
 * (compile_one). */
static void
run_vertices(nir_shader *nir, struct wvk_shader *shader, unsigned runs)
{
   const bool capture = runs == 2, records = runs == 3;
   NIR_PASS(_, nir, nir_lower_returns);
   nir_variable *position = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
   if (records) {
      /* Its outputs a record a vertex: stores of slots (write_records). */
      shader->record_vars = record_vars(nir, nir_var_shader_out);
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees, nir_var_shader_out, UINT32_MAX);
      nir_foreach_shader_out_variable(var, nir)
         var->data.driver_location = var->data.location;
      NIR_PASS(_, nir, nir_lower_io, nir_var_shader_out, type_size_vec4, nir_lower_io_lower_64bit_to_32);
   } else {
      nir_foreach_shader_out_variable(var, nir)
         var->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(nir);
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   /* Which vertex of which instance: rows of 64 * groups wide. */
   nir_def *id = nir_load_global_invocation_id(&b, 32);
   nir_def *groups = nir_load_num_workgroups(&b);
   nir_def *slot = nir_iadd(&b, nir_channel(&b, id, 0),
                            nir_imul(&b, nir_channel(&b, id, 1), nir_imul_imm(&b, nir_channel(&b, groups, 0), 64)));
   nir_def *run = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                nir_imm_int(&b, WVK_DRIVER_VERTEX_RUN), .align_mul = 16,
                                .access = ACCESS_NON_WRITEABLE);
   nir_def *count = nir_umax(&b, nir_channel(&b, run, 0), nir_imm_int(&b, 1));
   nir_def *at = nir_iadd(&b, nir_channel(&b, run, 2), nir_umod(&b, slot, count));
   nir_def *instance = nir_iadd(&b, nir_load_base_instance(&b), nir_udiv(&b, slot, count));
   nir_def *index = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                  nir_imm_int(&b, WVK_DRIVER_POINT_INDEX), .align_mul = 8,
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def *start = nir_channel(&b, index, 0), *size = nir_channel(&b, index, 1);
   nir_def *no = nir_imm_false(&b);
   nir_push_if(&b, nir_ine_imm(&b, size, 0));
   nir_def *byte = nir_iadd(&b, start, nir_imul(&b, at, size));
   nir_def *word = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_INDEX), nir_iand_imm(&b, byte, ~3),
                                 .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   nir_def *bits = nir_ishl_imm(&b, size, 3);
   nir_def *part = nir_ubitfield_extract(&b, word, nir_ishl_imm(&b, nir_iand_imm(&b, byte, 3), 3), bits);
   nir_def *value = nir_bcsel(&b, nir_ieq_imm(&b, size, 4), word, part);
   nir_def *all_ones = nir_bcsel(&b, nir_ieq_imm(&b, size, 4), nir_imm_int(&b, -1),
                                 nir_iadd_imm(&b, nir_ishl(&b, nir_imm_int(&b, 1), bits), -1));
   nir_def *restarts = nir_iand(&b, nir_ine_imm(&b, nir_channel(&b, run, 3), 0), nir_ieq(&b, value, all_ones));
   nir_def *indexed = nir_iadd(&b, value, nir_load_base_vertex(&b));
   nir_push_else(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_def *vertex = nir_if_phi(&b, indexed, at);
   nir_def *restart = nir_if_phi(&b, restarts, no);
   nir_def *skip = nir_ior(&b, nir_uge(&b, slot, nir_channel(&b, run, 1)), restart);
   nir_variable *vertex_var = nir_local_variable_create(impl, glsl_uint_type(), WVK_POINT_VERTEX);
   nir_variable *instance_var = nir_local_variable_create(impl, glsl_uint_type(), WVK_RUN_INSTANCE);
   nir_store_var(&b, vertex_var, vertex, 0x1);
   nir_store_var(&b, instance_var, instance, 0x1);
   nir_if *run_if = nir_push_if(&b, nir_inot(&b, skip));
   nir_cf_reinsert(&body, b.cursor);
   /* Or only where it is, for wide lines to read (expand_lines). */
   if (capture) {
      b.cursor = nir_after_cf_list(&run_if->then_list);
      nir_def *pos = position ? nir_load_var(&b, position) : nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
      nir_store_ssbo(&b, pos, driver_buffer(&b, WVK_DRIVER_SLOT_CAPTURE), nir_ishl_imm(&b, slot, 4),
                     .write_mask = 0xf, .align_mul = 16);
   }
   nir_pop_if(&b, run_if);

   /* What the shader says of its vertex and instance is these; and its
    * outputs, of a record at `slot`. */
   const uint32_t stride = wvk_record_stride(shader->record_vars);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_vertex_id) {
            nir_def_replace(&intr->def, vertex);
         } else if (intr->intrinsic == nir_intrinsic_load_instance_id) {
            nir_def_replace(&intr->def, instance);
         } else if (records && (intr->intrinsic == nir_intrinsic_store_output ||
                                intr->intrinsic == nir_intrinsic_load_output)) {
            b.cursor = nir_before_instr(instr);
            record_access(&b, intr, WVK_DRIVER_SLOT_CAPTURE, nir_imul_imm(&b, slot, stride), false);
         }
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_temp, NULL);
}

/* What of a fragment shader a point's quad does not give it: gl_PointCoord,
 * which the vertex shader sends (expand_points), and facing front. */
static bool
lower_point_fs_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   nir_variable *coord = data;
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_load_front_face:
      nir_def_replace(&intr->def, nir_imm_true(b));
      return true;
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_point_coord_maybe_flipped:
      nir_def_replace(&intr->def, coord ? nir_trim_vector(b, nir_load_var(b, coord), 2)
                                        : nir_imm_vec2(b, 0.5f, 0.5f));
      return true;
   default:
      return false;
   }
}

static bool
lower_point_fs(nir_shader *nir, unsigned point_coord)
{
   nir_variable *coord = NULL;
   if (point_coord) {
      coord = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "wvk_point_coord");
      coord->data.location = VARYING_SLOT_VAR0 + point_coord - 1;
      coord->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   }
   return nir_shader_intrinsics_pass(nir, lower_point_fs_instr, nir_metadata_control_flow, coord);
}

/* A line's quad's fragments where they are on the line (expand_lines):
 * gone where its stipple's bit for where along the line they are is clear
 * -- the bit of that in pixels over the factor -- and of a smooth line, of
 * alpha by how much of their pixel is within half the width of it. */
static bool
lower_line_fs(nir_shader *nir, unsigned line_coord)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *coord = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "wvk_line_coord");
   coord->data.location = VARYING_SLOT_VAR0 + line_coord - 1;
   coord->data.interpolation = INTERP_MODE_NOPERSPECTIVE;
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *at = nir_load_var(&b, coord);
   nir_def *line = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                 nir_imm_int(&b, WVK_DRIVER_LINE), .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   nir_def *stipple = nir_channel(&b, line, 3);
   nir_def *factor = nir_umax(&b, nir_ushr_imm(&b, stipple, 16), nir_imm_int(&b, 1));
   nir_def *place = nir_f2u32(&b, nir_fmax(&b, nir_channel(&b, at, 1), nir_imm_float(&b, 0.0f)));
   nir_def *bit = nir_iand_imm(&b, nir_udiv(&b, place, factor), 15);
   nir_def *clear = nir_ieq_imm(&b, nir_iand_imm(&b, nir_ushr(&b, stipple, bit), 1), 0);
   nir_terminate_if(&b, nir_iand(&b, nir_ine_imm(&b, stipple, 0), clear));
   nir_def *half = nir_fmul_imm(&b, nir_channel(&b, line, 0), 0.5f);
   nir_def *covered = nir_fsat(&b, nir_fsub(&b, nir_fadd_imm(&b, half, 0.5f), nir_fabs(&b, nir_channel(&b, at, 0))));
   nir_def *coverage = nir_bcsel(&b, nir_ieq_imm(&b, nir_channel(&b, line, 2), 2), covered, nir_imm_float(&b, 1.0f));
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_deref)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         nir_variable *var = nir_deref_instr_get_variable(deref);
         if (!var || var->data.mode != nir_var_shader_out || var->data.location < FRAG_RESULT_DATA0 ||
             !glsl_type_is_vector(deref->type) || glsl_get_base_type(deref->type) != GLSL_TYPE_FLOAT ||
             glsl_get_vector_elements(deref->type) < 4 || !(nir_intrinsic_write_mask(intr) & 0x8))
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *value = intr->src[1].ssa;
         nir_def *alpha = nir_fmul(&b, nir_channel(&b, value, 3), coverage);
         nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(&b, value, alpha, 3));
      }
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/* What of a point a fragment shader reads: 1 gl_PointCoord, 2 gl_FrontFacing. */
static bool
point_state_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   uint8_t *state = data;
   if (intr->intrinsic == nir_intrinsic_load_point_coord ||
       intr->intrinsic == nir_intrinsic_load_point_coord_maybe_flipped)
      *state |= 1;
   else if (intr->intrinsic == nir_intrinsic_load_front_face)
      *state |= 2;
   else if (intr->intrinsic == nir_intrinsic_load_primitive_id)
      *state |= 4;
   return false;
}

/* gl_PrimitiveID of a fragment shader after a vertex shader: WebGPU's
 * primitive_index -- which ntv's PrimitiveId input is to Tint -- and of a
 * point's or line's quad, whose triangles are two a primitive, half of it
 * (`quads`). */
static bool
native_fs_primitive_id(nir_shader *nir, bool quads)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID);
   nir_variable *index = nir_variable_create(nir, nir_var_shader_in, glsl_uint_type(), "wvk_primitive_index");
   index->data.location = VARYING_SLOT_PRIMITIVE_ID;
   index->data.interpolation = INTERP_MODE_FLAT;
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *id = nir_load_var(&b, index);
   if (quads)
      id = nir_ushr_imm(&b, id, 1);
   if (var) {
      var->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(nir);
      nir_store_var(&b, var, id, 0x1);
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_load_primitive_id)
            nir_def_replace(&nir_instr_as_intrinsic(instr)->def, id);
      }
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/* gl_PrimitiveID as 0, where no geometry shader gives it. */
static bool
zero_fs_primitive_id(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID);
   if (var) {
      var->data.mode = nir_var_shader_temp;
      nir_fixup_deref_modes(nir);
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      nir_store_var(&b, var, nir_imm_zero(&b, glsl_get_vector_elements(var->type), 32), 0x1);
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(instr)->intrinsic != nir_intrinsic_load_primitive_id)
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def_replace(&nir_instr_as_intrinsic(instr)->def, nir_imm_int(&b, 0));
      }
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/* The discard rectangle test (VK_EXT_discard_rectangles), first thing: a
 * fragment outside every rectangle, or with exclusive ones in one, goes.
 * Of the rectangles the driver's data has (WVK_DRIVER_DISCARD). */
static bool
lower_discard_rects(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *x = nir_f2i32(&b, nir_ffloor(&b, nir_channel(&b, fc, 0)));
   nir_def *y = nir_f2i32(&b, nir_ffloor(&b, nir_channel(&b, fc, 1)));
   nir_def *head = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH), nir_imm_int(&b, WVK_DRIVER_DISCARD),
                                 .align_mul = 16, .access = ACCESS_NON_WRITEABLE);
   nir_def *count = nir_channel(&b, head, 0);
   nir_def *inside = nir_imm_false(&b);
   for (unsigned i = 0; i < WVK_MAX_DISCARD_RECTANGLES; ++i) {
      nir_def *r = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                 nir_imm_int(&b, WVK_DRIVER_DISCARD + 16 + 16 * i), .align_mul = 16,
                                 .access = ACCESS_NON_WRITEABLE);
      nir_def *in = nir_iand(&b, nir_ilt(&b, nir_imm_int(&b, i), count),
                             nir_iand(&b, nir_iand(&b, nir_ige(&b, x, nir_channel(&b, r, 0)), nir_ige(&b, y, nir_channel(&b, r, 1))),
                                      nir_iand(&b, nir_ilt(&b, x, nir_channel(&b, r, 2)), nir_ilt(&b, y, nir_channel(&b, r, 3)))));
      inside = nir_ior(&b, inside, in);
   }
   nir_def *exclusive = nir_ine_imm(&b, nir_channel(&b, head, 1), 0);
   nir_terminate_if(&b, nir_bcsel(&b, exclusive, inside, nir_inot(&b, inside)));
   return nir_progress(true, impl, nir_metadata_none);
}

/* gl_PrimitiveID of a fragment shader after a geometry shader: the flat
 * varying at `location`, which the draw's vertex shader has of the
 * geometry shader's records (geometry_vertex_shader). */
static bool
lower_fs_primitive_id(nir_shader *nir, unsigned location)
{
   nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID);
   if (!var) {
      var = nir_variable_create(nir, nir_var_shader_in, glsl_int_type(), "wvk_primitive_id");
      var->data.location = VARYING_SLOT_PRIMITIVE_ID;
   }
   var->data.location = VARYING_SLOT_VAR0 + location;
   var->data.interpolation = INTERP_MODE_FLAT;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_primitive_id)
            continue;
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def_replace(&intr->def, nir_load_var(&b, var));
      }
   }
   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* Barycentric coordinates and each vertex's inputs
 * (VK_KHR_fragment_shader_barycentric), which WGSL has neither of: what a
 * fragment shader reads of them -- bit 0 perspective coordinates, bit 1
 * linear ones; and the generic slots of its inputs of each vertex. */
static void
gather_barycentrics(nir_shader *nir, uint8_t *uses, uint32_t *per_vertex)
{
   *uses = 0;
   *per_vertex = 0;
   nir_foreach_shader_in_variable(var, nir) {
      if (!var->data.per_vertex || var->data.location < VARYING_SLOT_VAR0 || !glsl_type_is_array(var->type))
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      const unsigned slots = glsl_count_attribute_slots(glsl_get_array_element(var->type), false);
      for (unsigned i = 0; i < slots && first + i < WVK_MAX_VARYINGS; ++i)
         *per_vertex |= BITFIELD_BIT(first + i);
   }
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_barycentric_coord_pixel:
            case nir_intrinsic_load_barycentric_coord_centroid:
            case nir_intrinsic_load_barycentric_coord_sample:
            case nir_intrinsic_load_barycentric_coord_at_sample:
            case nir_intrinsic_load_barycentric_coord_at_offset:
               *uses |= nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE ? 2 : 1;
               break;
            default:
               break;
            }
         }
      }
   }
}

/* A value of `type` at generic slot `slot`, component `frac`, of the words
 * of flat uvec4 inputs, a slot each (NULL: zero). */
static void
store_from_slots(nir_builder *b, nir_deref_instr *deref, const struct glsl_type *type, unsigned slot, unsigned frac,
                 nir_variable *const *slots)
{
   if (glsl_type_is_struct_or_ifc(type)) {
      unsigned at = slot;
      for (unsigned f = 0; f < glsl_get_length(type); ++f) {
         const struct glsl_type *field = glsl_get_struct_field(type, f);
         store_from_slots(b, nir_build_deref_struct(b, deref, f), field, at, 0, slots);
         at += glsl_count_attribute_slots(field, false);
      }
      return;
   }
   if (glsl_type_is_array(type) || glsl_type_is_matrix(type)) {
      const struct glsl_type *element = glsl_type_is_array(type) ? glsl_get_array_element(type)
                                                                 : glsl_get_column_type(type);
      const unsigned n = glsl_type_is_array(type) ? glsl_get_length(type) : glsl_get_matrix_columns(type);
      const unsigned per = glsl_count_attribute_slots(element, false);
      for (unsigned e = 0; e < n; ++e)
         store_from_slots(b, nir_build_deref_array_imm(b, deref, e), element, slot + e * per, frac, slots);
      return;
   }
   if (!glsl_type_is_vector_or_scalar(type))
      return;
   const unsigned n = glsl_get_vector_elements(type);
   const unsigned bits = glsl_get_bit_size(type);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < n; ++c) {
      /* 64-bit ones two words each, two a slot. */
      const unsigned word = bits == 64 ? (frac / 2 + c) * 2 : frac + c;
      const unsigned s = slot + word / 4;
      nir_variable *var = s < WVK_MAX_VARYINGS ? slots[s] : NULL;
      nir_def *words = var ? nir_load_var(b, var) : nir_imm_zero(b, 4, 32);
      if (bits == 64)
         comps[c] = nir_pack_64_2x32_split(b, nir_channel(b, words, word % 4), nir_channel(b, words, word % 4 + 1));
      else if (bits == 16)
         comps[c] = glsl_get_base_type(type) == GLSL_TYPE_FLOAT16 ? nir_f2f16(b, nir_channel(b, words, word % 4))
                                                                  : nir_u2u16(b, nir_channel(b, words, word % 4));
      else
         comps[c] = nir_channel(b, words, word % 4);
   }
   nir_def *value = nir_vec(b, comps, n);
   if (glsl_type_is_boolean(type))
      value = nir_ine_imm(b, value, 0);
   nir_store_deref(b, deref, value, BITFIELD_MASK(n));
}

/* The coordinates as vec3 varyings from location bary - 1 on, perspective
 * then linear, of those it reads; and each vertex's inputs as flat uvec4
 * varyings from per_vertex - 1 on, the slots of `mask` of the first vertex,
 * then the second's, then the third's -- which the vertex shader after a
 * geometry shader writes of the primitive's records
 * (geometry_vertex_shader). Without them, zero. */
static bool
lower_fs_barycentrics(nir_shader *nir, uint8_t uses, uint32_t mask, unsigned bary, unsigned per_vertex)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_variable *coord[2] = { NULL, NULL };
   for (unsigned m = 0, at = bary; bary && m < 2; ++m) {
      if (!(uses & BITFIELD_BIT(m)))
         continue;
      coord[m] = nir_variable_create(nir, nir_var_shader_in, glsl_vec_type(3), m ? "wvk_bary_linear" : "wvk_bary");
      coord[m]->data.location = VARYING_SLOT_VAR0 + at++ - 1;
      coord[m]->data.interpolation = m ? INTERP_MODE_NOPERSPECTIVE : INTERP_MODE_SMOOTH;
   }
   nir_variable *slots[3][WVK_MAX_VARYINGS];
   memset(slots, 0, sizeof(slots));
   const unsigned count = util_bitcount(mask);
   if (per_vertex) {
      u_foreach_bit(i, mask) {
         const unsigned index = util_bitcount(mask & BITFIELD_MASK(i));
         for (unsigned v = 0; v < 3; ++v) {
            nir_variable *var = nir_variable_create(nir, nir_var_shader_in, glsl_uvec4_type(), "wvk_per_vertex");
            var->data.location = VARYING_SLOT_VAR0 + per_vertex - 1 + v * count + index;
            var->data.interpolation = INTERP_MODE_FLAT;
            slots[v][i] = var;
         }
      }
   }
   /* Each input of each vertex a local of its array, filled at the start. */
   nir_foreach_shader_in_variable_safe(var, nir) {
      if (!var->data.per_vertex)
         continue;
      nir_variable *local = nir_local_variable_create(impl, var->type, "wvk_vertices");
      if (var->data.location >= VARYING_SLOT_VAR0 && glsl_type_is_array(var->type)) {
         const struct glsl_type *element = glsl_get_array_element(var->type);
         for (unsigned v = 0; v < MIN2(glsl_get_length(var->type), 3); ++v)
            store_from_slots(&b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, local), v), element,
                             var->data.location - VARYING_SLOT_VAR0, var->data.location_frac, slots[v]);
      }
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref && nir_instr_as_deref(instr)->deref_type == nir_deref_type_var &&
                nir_instr_as_deref(instr)->var == var)
               nir_instr_as_deref(instr)->var = local;
         }
      }
      exec_node_remove(&var->node);
   }
   nir_fixup_deref_modes(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_barycentric_coord_pixel &&
             intr->intrinsic != nir_intrinsic_load_barycentric_coord_centroid &&
             intr->intrinsic != nir_intrinsic_load_barycentric_coord_sample &&
             intr->intrinsic != nir_intrinsic_load_barycentric_coord_at_sample &&
             intr->intrinsic != nir_intrinsic_load_barycentric_coord_at_offset)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_variable *var = coord[nir_intrinsic_interp_mode(intr) == INTERP_MODE_NOPERSPECTIVE];
         nir_def *value;
         if (!var) {
            value = nir_imm_zero(&b, 3, 32);
         } else {
            nir_deref_instr *deref = nir_build_deref_var(&b, var);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_barycentric_coord_centroid:
               value = nir_interp_deref_at_centroid(&b, 3, 32, &deref->def);
               break;
            case nir_intrinsic_load_barycentric_coord_sample:
               value = nir_interp_deref_at_sample(&b, 3, 32, &deref->def, nir_load_sample_id(&b));
               break;
            case nir_intrinsic_load_barycentric_coord_at_sample:
               value = nir_interp_deref_at_sample(&b, 3, 32, &deref->def, intr->src[0].ssa);
               break;
            case nir_intrinsic_load_barycentric_coord_at_offset:
               value = nir_interp_deref_at_offset(&b, 3, 32, &deref->def, intr->src[0].ssa);
               break;
            default:
               value = nir_load_deref(&b, deref);
               break;
            }
         }
         nir_def_replace(&intr->def, value);
      }
   }
   return nir_progress(true, impl, nir_metadata_none);
}

/* Sample shading, which WebGPU does where a fragment shader reads its
 * sample: at every sample, which is at least as many as any minimum. */
static bool
wants_sample_shading(const struct vk_graphics_pipeline_state *state)
{
   return state && state->ms && state->ms->sample_shading_enable && state->ms->min_sample_shading > 0.0f;
}

/* Where a sample is in its pixel: WebGPU's multisampling is of 4 samples,
 * at Vulkan's standard locations for 4, or of 1 at the centre. */
static nir_def *
sample_position(nir_builder *b, nir_def *id, unsigned samples)
{
   if (samples <= 1)
      return nir_imm_vec2(b, 0.5f, 0.5f);
   static const float x[4] = { 0.375f, 0.875f, 0.125f, 0.625f }, y[4] = { 0.125f, 0.375f, 0.625f, 0.875f };
   nir_def *px = nir_imm_float(b, x[3]), *py = nir_imm_float(b, y[3]);
   for (int i = 2; i >= 0; --i) {
      px = nir_bcsel(b, nir_ieq_imm(b, id, i), nir_imm_float(b, x[i]), px);
      py = nir_bcsel(b, nir_ieq_imm(b, id, i), nir_imm_float(b, y[i]), py);
   }
   return nir_vec2(b, px, py);
}

struct sample_state {
   unsigned samples;
   bool frag_coord;
};

/* gl_SamplePosition, which WGSL has not; and with sample shading
 * gl_FragCoord at the sample, which WGSL's is at the pixel's centre. */
static bool
lower_sample_pos_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct sample_state *s = data;
   if (intr->intrinsic == nir_intrinsic_load_sample_pos || intr->intrinsic == nir_intrinsic_load_sample_pos_or_center) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, sample_position(b, nir_load_sample_id(b), s->samples));
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_frag_coord && s->frag_coord && s->samples > 1) {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *pos = sample_position(b, nir_load_sample_id(b), s->samples);
      nir_def *xy = nir_fadd(b, nir_ffloor(b, nir_trim_vector(b, &intr->def, 2)), pos);
      nir_def *fc = nir_vec4(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1), nir_channel(b, &intr->def, 2),
                             nir_channel(b, &intr->def, 3));
      nir_def_rewrite_uses_after(&intr->def, fc);
      return true;
   }
   return false;
}

/* interpolateAtCentroid, AtSample and AtOffset, which WGSL has none of:
 * the input at the centre, moved by its derivatives to the offset --
 * exact for what interpolates linearly across the pixel, which is all
 * that does; the centroid is the centre. */
static bool
lower_interp_at_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct sample_state *s = data;
   if (intr->intrinsic != nir_intrinsic_interp_deref_at_centroid &&
       intr->intrinsic != nir_intrinsic_interp_deref_at_sample &&
       intr->intrinsic != nir_intrinsic_interp_deref_at_offset)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value = nir_load_deref(b, nir_src_as_deref(intr->src[0]));
   nir_def *offset = NULL;
   if (intr->intrinsic == nir_intrinsic_interp_deref_at_offset)
      offset = intr->src[1].ssa;
   else if (intr->intrinsic == nir_intrinsic_interp_deref_at_sample)
      offset = nir_fadd_imm(b, sample_position(b, intr->src[1].ssa, s->samples), -0.5);
   if (offset) {
      value = nir_fadd(b, value, nir_fmul(b, nir_ddx(b, value), nir_channel(b, offset, 0)));
      value = nir_fadd(b, value, nir_fmul(b, nir_ddy(b, value), nir_channel(b, offset, 1)));
   }
   nir_def_replace(&intr->def, value);
   return true;
}

/* Inputs to interpolate at each sample, or at the centroid: WebGPU wants
 * the vertex output and the fragment input to interpolate alike, and the
 * vertex shader's is at the centre. A sample's is its value moved there,
 * which shades per sample as Vulkan's Sample does; a centroid's the
 * centre. */
static bool
lower_input_sampling(nir_shader *nir, const struct sample_state *s)
{
   struct set *sampled = _mesa_pointer_set_create(NULL);
   nir_foreach_shader_in_variable(var, nir) {
      if (var->data.location < VARYING_SLOT_VAR0)
         continue;
      if (var->data.sample)
         _mesa_set_add(sampled, var);
      var->data.sample = false;
      var->data.centroid = false;
   }
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            nir_variable *var = intr->intrinsic == nir_intrinsic_load_deref ? nir_intrinsic_get_var(intr, 0) : NULL;
            if (!var || !_mesa_set_search(sampled, var))
               continue;
            b.cursor = nir_after_instr(instr);
            nir_def *offset = nir_fadd_imm(&b, sample_position(&b, nir_load_sample_id(&b), s->samples), -0.5);
            nir_def *value = nir_fadd(&b, &intr->def, nir_fmul(&b, nir_ddx(&b, &intr->def), nir_channel(&b, offset, 0)));
            value = nir_fadd(&b, value, nir_fmul(&b, nir_ddy(&b, &intr->def), nir_channel(&b, offset, 1)));
            nir_def_rewrite_uses_after(&intr->def, value);
            progress = true;
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
   _mesa_set_destroy(sampled, NULL);
   return progress;
}

/* The fragment shader made to run for each sample: it reads the sample,
 * in a test that never passes and that nothing can tell never does -- the
 * draw's viewport, from the driver's data, is under 16. */
static bool
shade_per_sample(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *viewport = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                     nir_imm_int(&b, WVK_DRIVER_VIEWPORT), .align_mul = 4,
                                     .access = ACCESS_NON_WRITEABLE);
   nir_demote_if(&b, nir_ieq(&b, nir_load_sample_id(&b), nir_iadd_imm(&b, viewport, 0x10000)));
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID);
   nir->info.fs.uses_sample_shading = true;
   /* Its inputs stay at the pixel's centre, not each sample's: WebGPU has
    * a vertex output and the fragment input it meets interpolate alike, and
    * the vertex shader is made without knowing. */
   return nir_progress(true, impl, nir_metadata_none);
}

/* The layout of Vulkan binding (set, binding), or NULL. */
static const struct wvk_descriptor_set_binding_layout *
binding_layout(const struct vk_shader_compile_info *info, uint32_t set, uint32_t binding)
{
   if (set >= info->set_layout_count || !info->set_layouts[set])
      return NULL;
   const struct wvk_descriptor_set_layout *layout =
      container_of(info->set_layouts[set], struct wvk_descriptor_set_layout, vk);
   if (binding >= layout->binding_count || layout->bindings[binding].type == VK_DESCRIPTOR_TYPE_MAX_ENUM)
      return NULL;
   return &layout->bindings[binding];
}

/*
 * Textures, samplers and storage images: one variable per element of the
 * binding, at its WebGPU binding, and a combined image sampler as two.
 */

struct split_var {
   uint32_t count;
   nir_variable **texture;   /* or the image, or the sampler of a bare one */
   nir_variable **sampler;   /* combined image samplers only */
   /* A combined image sampler's planes after the first, of a YCbCr
    * conversion (nir_vk_lower_ycbcr_tex): textures of their own, and a
    * sampler of the chroma filter for them. */
   nir_variable **planes[2];
   nir_variable **chroma;
};

struct lower_state {
   const struct vk_shader_compile_info *info;
   struct hash_table *split;   /* nir_variable * -> struct split_var * */
   bool failed;
};

static nir_variable *
new_var(nir_shader *nir, nir_variable_mode mode, const struct glsl_type *type,
        const nir_variable *from, uint32_t binding, const char *suffix, uint32_t element)
{
   char name[64];
   snprintf(name, sizeof(name), "%s%s%u", from->name ? from->name : "res", suffix, element);
   nir_variable *var = nir_variable_create(nir, mode, type, name);
   var->data.descriptor_set = from->data.descriptor_set;
   var->data.binding = binding;
   var->data.access = from->data.access;
   var->data.image.format = from->data.image.format;
   var->data.how_declared = from->data.how_declared;
   return var;
}

/* An integer cube texture as the 2D array of its faces, which is what is
 * bound for one (wvk_descriptor_set.c): WebGPU samples no integer
 * textures, and a cube's faces are fetched from by hand
 * (wvk_nir_descriptors.c). */
static const struct glsl_type *
integer_cube_as_array(const struct glsl_type *type)
{
   if (!glsl_type_is_texture(type) || glsl_get_sampler_dim(type) != GLSL_SAMPLER_DIM_CUBE ||
       glsl_get_sampler_result_type(type) == GLSL_TYPE_FLOAT)
      return type;
   return glsl_texture_type(GLSL_SAMPLER_DIM_2D, true, glsl_get_sampler_result_type(type));
}

static void
split_resource_vars(nir_shader *nir, struct lower_state *state)
{
   /* The variables to split, first: the new ones join the same list. */
   struct util_dynarray originals;
   util_dynarray_init(&originals, state->split);
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image)
      util_dynarray_append(&originals, var);

   util_dynarray_foreach(&originals, nir_variable *, v) {
      nir_variable *var = *v;
      const struct glsl_type *bare = glsl_without_array(var->type);
      if (!glsl_type_is_sampler(bare) && !glsl_type_is_texture(bare) && !glsl_type_is_image(bare))
         continue;
      /* The driver's own are where they go: a logic op's copies. */
      if (var->data.descriptor_set == WVK_DRIVER_GROUP && var->data.binding >= WVK_DRIVER_SLOT_BASE)
         continue;
      const struct wvk_descriptor_set_binding_layout *bl =
         binding_layout(state->info, var->data.descriptor_set, var->data.binding);
      if (!bl) {
         mesa_loge("a shader uses set %u binding %u, which its pipeline layout does not have",
                   var->data.descriptor_set, var->data.binding);
         state->failed = true;
         continue;
      }
      struct split_var *s = rzalloc(state->split, struct split_var);
      /* The layout's count: an array without a size is as big as that. */
      s->count = glsl_type_is_array(var->type) ? MAX2(bl->count, 1) : 1;
      s->texture = rzalloc_array(s, nir_variable *, s->count);
      const bool combined = glsl_type_is_sampler(bare) && !glsl_type_is_bare_sampler(bare);
      if (combined)
         s->sampler = rzalloc_array(s, nir_variable *, s->count);
      for (uint32_t e = 0; e < s->count; ++e) {
         if (combined) {
            const struct glsl_type *texture = integer_cube_as_array(
               glsl_texture_type(glsl_get_sampler_dim(bare), glsl_sampler_type_is_array(bare),
                                 glsl_get_sampler_result_type(bare)));
            s->texture[e] = new_var(nir, nir_var_uniform, texture, var, bl->slot + e, "_tex", e);
            s->sampler[e] = new_var(nir, nir_var_uniform,
                                    glsl_sampler_type_is_shadow(bare) ? glsl_bare_shadow_sampler_type()
                                                                      : glsl_bare_sampler_type(),
                                    var, bl->slot + bl->count + e, "_smp", e);
            for (uint32_t p = 1; p < MIN2(bl->planes, 3); ++p) {
               if (!s->planes[p - 1])
                  s->planes[p - 1] = rzalloc_array(s, nir_variable *, s->count);
               s->planes[p - 1][e] = new_var(nir, nir_var_uniform, texture, var, bl->slot + (1 + p) * bl->count + e,
                                             "_plane", e);
            }
            if (bl->planes > 1) {
               if (!s->chroma)
                  s->chroma = rzalloc_array(s, nir_variable *, s->count);
               s->chroma[e] = new_var(nir, nir_var_uniform, glsl_bare_sampler_type(), var,
                                      bl->slot + (1 + bl->planes) * bl->count + e, "_chroma", e);
            }
         } else if (glsl_type_is_image(bare) && (glsl_get_sampler_dim(bare) == GLSL_SAMPLER_DIM_SUBPASS ||
                                                 glsl_get_sampler_dim(bare) == GLSL_SAMPLER_DIM_SUBPASS_MS)) {
            /* An input attachment: fetched, as a texture, at the layer
             * or view drawn. A multisampled one is one layer. */
            const bool ms = glsl_get_sampler_dim(bare) == GLSL_SAMPLER_DIM_SUBPASS_MS;
            const struct glsl_type *texture =
               glsl_texture_type(ms ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D, !ms,
                                 glsl_get_sampler_result_type(bare));
            s->texture[e] = new_var(nir, nir_var_uniform, texture, var, bl->slot + e, "_ia", e);
         } else if (glsl_type_is_image(bare) && glsl_get_sampler_dim(bare) == GLSL_SAMPLER_DIM_CUBE) {
            /* A cube image is a 2D array of its faces, as Vulkan addresses
             * it, and as WebGPU can bind it: no storage cube textures. */
            const struct glsl_type *array =
               glsl_image_type(GLSL_SAMPLER_DIM_2D, true, glsl_get_sampler_result_type(bare));
            s->texture[e] = new_var(nir, var->data.mode, array, var, bl->slot + e, "_", e);
         } else {
            s->texture[e] = new_var(nir, var->data.mode, integer_cube_as_array(bare), var, bl->slot + e, "_", e);
         }
      }
      _mesa_hash_table_insert(state->split, var, s);
   }
}

/* Where a deref of a split resource points: its elements, the constant
 * part of which one, and the rest, NULL if the index is constant. Arrays
 * of arrays are flattened, as the layout's elements are. */
struct element_ref {
   struct split_var *s;
   uint32_t base;
   nir_def *index;
   /* A texture's plane, of a YCbCr conversion's sampling. */
   uint32_t plane;
};

static bool
resolve_element(struct lower_state *state, nir_builder *b, nir_deref_instr *deref, struct element_ref *out)
{
   *out = (struct element_ref){ 0 };
   for (nir_deref_instr *d = deref; d; d = nir_deref_instr_parent(d)) {
      if (d->deref_type == nir_deref_type_var) {
         struct hash_entry *he = _mesa_hash_table_search(state->split, d->var);
         if (!he)
            return false;
         out->s = he->data;
         out->base = MIN2(out->base, out->s->count - 1);
         return true;
      }
      if (d->deref_type != nir_deref_type_array)
         continue;
      const uint32_t stride = glsl_type_is_array(d->type) ? glsl_get_aoa_size(d->type) : 1;
      if (nir_src_is_const(d->arr.index)) {
         out->base += nir_src_as_uint(d->arr.index) * stride;
      } else {
         b->cursor = nir_before_instr(&deref->instr);
         nir_def *i = nir_imul_imm(b, d->arr.index.ssa, stride);
         out->index = out->index ? nir_iadd(b, out->index, i) : i;
      }
   }
   return false;
}

static nir_variable *
ref_var(const struct element_ref *r, uint32_t element, bool sampler)
{
   element = MIN2(element, r->s->count - 1);
   if (!sampler && r->plane && r->plane <= 2 && r->s->planes[r->plane - 1])
      return r->s->planes[r->plane - 1][element];
   if (sampler && r->plane && r->s->chroma)
      return r->s->chroma[element];
   return sampler && r->s->sampler ? r->s->sampler[element] : r->s->texture[element];
}

/* The values an index can have, where they can be told: constants, those
 * of an array of them a variable index reads -- which is how a shader that
 * knows its descriptors in an array of thousands names them -- and choices
 * and sums of such. */
#define MAX_INDEX_VALUES 64

struct index_values {
   uint32_t count;
   uint32_t values[MAX_INDEX_VALUES];
};

static bool
add_index_value(struct index_values *v, uint32_t value)
{
   for (uint32_t i = 0; i < v->count; ++i) {
      if (v->values[i] == value)
         return true;
   }
   if (v->count == MAX_INDEX_VALUES)
      return false;
   v->values[v->count++] = value;
   return true;
}

static bool gather_index_values(nir_scalar s, struct index_values *v, unsigned depth);

/* What a variable of the function's holds at any of its elements: every
 * store to it, if nothing but loads and stores uses it. */
static bool
gather_stored_values(nir_deref_instr *load, unsigned component, struct index_values *v, unsigned depth)
{
   nir_variable *var = nir_deref_instr_get_variable(load);
   if (!var || var->data.mode != nir_var_function_temp || var->constant_initializer ||
       !glsl_type_is_vector_or_scalar(load->type))
      return false;
   nir_foreach_block(block, nir_cf_node_get_function(&load->instr.block->cf_node)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (nir_deref_instr_get_variable(d) != var)
               continue;
            nir_foreach_use_including_if(use, &d->def) {
               if (nir_src_is_if(use))
                  return false;
               nir_instr *user = nir_src_use_instr(use);
               if (user->type == nir_instr_type_deref)
                  continue;
               if (user->type != nir_instr_type_intrinsic)
                  return false;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
               if (intr->intrinsic != nir_intrinsic_load_deref &&
                   !(intr->intrinsic == nir_intrinsic_store_deref && use == &intr->src[0]))
                  return false;
            }
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_deref ||
                nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0])) != var ||
                !(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(component)))
               continue;
            if (nir_src_as_deref(intr->src[0])->type != load->type ||
                !gather_index_values(nir_get_scalar(intr->src[1].ssa, component), v, depth))
               return false;
         }
      }
   }
   return true;
}

static bool
gather_index_values(nir_scalar s, struct index_values *v, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return add_index_value(v, (uint32_t)nir_scalar_as_uint(s));
   if (nir_def_instr(s.def)->type == nir_instr_type_undef)
      return true;
   if (!depth--)
      return false;
   if (nir_scalar_is_intrinsic(s) && nir_scalar_intrinsic_op(s) == nir_intrinsic_load_deref)
      return gather_stored_values(nir_src_as_deref(nir_def_as_intrinsic(s.def)->src[0]), s.comp, v, depth);
   if (nir_def_instr(s.def)->type == nir_instr_type_phi) {
      nir_foreach_phi_src(src, nir_instr_as_phi(nir_def_instr(s.def))) {
         if (!gather_index_values(nir_get_scalar(src->src.ssa, s.comp), v, depth))
            return false;
      }
      return true;
   }
   if (!nir_scalar_is_alu(s))
      return false;
   const nir_op op = nir_scalar_alu_op(s);
   if (op == nir_op_bcsel)
      return gather_index_values(nir_scalar_chase_alu_src(s, 1), v, depth) &&
             gather_index_values(nir_scalar_chase_alu_src(s, 2), v, depth);
   if (op != nir_op_iadd && op != nir_op_imul && op != nir_op_ishl)
      return false;
   struct index_values x = { 0 }, y = { 0 };
   if (!gather_index_values(nir_scalar_chase_alu_src(s, 0), &x, depth) ||
       !gather_index_values(nir_scalar_chase_alu_src(s, 1), &y, depth))
      return false;
   for (uint32_t i = 0; i < x.count; ++i) {
      for (uint32_t j = 0; j < y.count; ++j) {
         const uint32_t value = op == nir_op_iadd   ? x.values[i] + y.values[j]
                                : op == nir_op_imul ? x.values[i] * y.values[j]
                                                    : x.values[i] << (y.values[j] & 31);
         if (!add_index_value(v, value))
            return false;
      }
   }
   return true;
}

/* How many elements a dynamic index chooses among, from the constant
 * part on. */
static uint32_t
ref_choices(const struct element_ref *r)
{
   return r->index ? r->s->count - r->base : 1;
}

/* The most instructions one on dynamically indexed arrays is made. */
#define MAX_DYNAMIC_CHOICES 4096

/* An instruction on dynamically indexed arrays of resources: one on each
 * element they can be, and what the index says of their results. Reads
 * are all done, and selected from, which keeps them in uniform control
 * flow for derivatives; stores and atomics only where the index is.
 * `srcs` are the indices of the instruction's resource sources, `refs`
 * where they point: sources with the same index choose together. */
static nir_src *
instr_src(nir_instr *instr, unsigned index)
{
   if (instr->type == nir_instr_type_tex)
      return &nir_instr_as_tex(instr)->src[index].src;
   return &nir_instr_as_intrinsic(instr)->src[index];
}

static bool
rewrite_dynamic(nir_builder *b, nir_instr *instr, const unsigned *srcs, const bool *samplers,
                struct element_ref *refs, unsigned count, bool writes)
{
   /* The indices, each once. */
   nir_def *indices[2] = { NULL, NULL };
   uint32_t choices[2] = { 1, 1 };
   unsigned which[2];
   unsigned n_indices = 0;
   for (unsigned i = 0; i < count; ++i) {
      which[i] = 0;
      if (!refs[i].index)
         continue;
      unsigned k = 0;
      while (k < n_indices && indices[k] != refs[i].index)
         ++k;
      if (k == n_indices) {
         indices[n_indices] = refs[i].index;
         choices[n_indices++] = ref_choices(&refs[i]);
      } else {
         choices[k] = MIN2(choices[k], ref_choices(&refs[i]));
      }
      which[i] = k;
   }
   /* Only the elements an index can be, where that can be told. */
   struct index_values known[2] = { 0 };
   bool is_known[2] = { false, false };
   for (unsigned k = 0; k < n_indices; ++k) {
      if (gather_index_values(nir_get_scalar(indices[k], 0), &known[k], 8) && known[k].count) {
         /* Those past the end are the last, as every index there is. */
         uint32_t inside = 0;
         for (uint32_t i = 0; i < known[k].count; ++i) {
            if (known[k].values[i] < choices[k])
               known[k].values[inside++] = known[k].values[i];
         }
         is_known[k] = inside > 0;
         if (is_known[k])
            choices[k] = inside;
      }
   }
   if ((uint64_t)choices[0] * choices[1] > MAX_DYNAMIC_CHOICES) {
      mesa_loge("a %s shader indexes %u and %u descriptors by what is only known as it runs, which WebGPU cannot bind",
                _mesa_shader_stage_to_string(b->shader->info.stage), choices[0], choices[1]);
      return false;
   }
   b->cursor = nir_before_instr(instr);
   nir_def *def = nir_instr_def(instr);
   nir_def *result = NULL;
   for (uint32_t c0 = 0; c0 < choices[0]; ++c0) {
      for (uint32_t c1 = 0; c1 < choices[1]; ++c1) {
         const uint32_t picked[2] = { is_known[0] ? known[0].values[c0] : c0, is_known[1] ? known[1].values[c1] : c1 };
         nir_def *cond = nir_imm_true(b);
         for (unsigned k = 0; k < n_indices; ++k)
            cond = nir_iand(b, cond, nir_ieq_imm(b, indices[k], picked[k]));
         if (writes)
            nir_push_if(b, cond);
         /* The clone's resource sources, at the same places, made before
          * it. */
         nir_def *derefs[2];
         for (unsigned i = 0; i < count; ++i) {
            const uint32_t element = refs[i].base + (refs[i].index ? picked[which[i]] : 0);
            derefs[i] = &nir_build_deref_var(b, ref_var(&refs[i], element, samplers[i]))->def;
         }
         nir_instr *clone = nir_instr_clone(b->shader, instr);
         nir_builder_instr_insert(b, clone);
         for (unsigned i = 0; i < count; ++i)
            nir_src_rewrite(instr_src(clone, srcs[i]), derefs[i]);
         nir_def *value = nir_instr_def(clone);
         if (writes) {
            nir_pop_if(b, NULL);
            if (value)
               value = nir_if_phi(b, value, result ? result : nir_undef(b, value->num_components, value->bit_size));
            result = value;
         } else if (value) {
            result = result ? nir_bcsel(b, cond, value, result) : value;
         }
      }
   }
   if (def)
      nir_def_rewrite_uses(def, result);
   nir_instr_remove(instr);
   return true;
}

/* An access to a cube image as one to the 2D array of its faces, which
 * the variable now is: the coordinates are the same, and a size has the
 * faces as layers, which are six a cube. */
static void
cube_image_as_array(nir_builder *b, nir_intrinsic_instr *intr)
{
   const bool arrayed = nir_intrinsic_image_array(intr);
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);
   nir_intrinsic_set_image_array(intr, true);
   if (intr->intrinsic != nir_intrinsic_image_deref_size)
      return;
   const unsigned n = intr->def.num_components;
   intr->num_components = 3;
   intr->def.num_components = 3;
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *placeholder = nir_undef(b, n, intr->def.bit_size);
   nir_def_rewrite_uses(&intr->def, placeholder);
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *size = arrayed ? nir_vec3(b, nir_channel(b, &intr->def, 0), nir_channel(b, &intr->def, 1),
                                      nir_udiv_imm(b, nir_channel(b, &intr->def, 2), 6))
                           : nir_trim_vector(b, &intr->def, 2);
   nir_def_rewrite_uses(placeholder, nir_trim_vector(b, size, n));
   nir_instr_remove(nir_def_instr(placeholder));
}

/* Whether an image variable is written: stored to, or its texels atomics'. */
static bool
image_written_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_store && intr->intrinsic != nir_intrinsic_image_deref_atomic &&
       intr->intrinsic != nir_intrinsic_image_deref_atomic_swap)
      return false;
   nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
   if (var)
      _mesa_set_add(data, var);
   return false;
}

/* Storage images without a format (shaderStorageImageWriteWithoutFormat
 * and ReadWithoutFormat), which WGSL's have to have: the format of the
 * view a draw or dispatch binds there, which its variant is compiled for
 * (`records`); until one is, the 32-bit one-channel format of the image's
 * type, which WebGPU reads and writes, and atomics want. One only read is
 * a texture, which needs none. After split_resource_vars, where each
 * variable is one slot. */
static void
format_storage_images(nir_shader *nir, struct wvk_shader *shader, const struct wvk_shader_key *records,
                      struct util_dynarray *bgra)
{
   struct set *written = _mesa_pointer_set_create(NULL);
   nir_shader_intrinsics_pass(nir, image_written_instr, nir_metadata_all, written);
   nir_foreach_variable_with_modes(var, nir, nir_var_image) {
      if (var->data.image.format != PIPE_FORMAT_NONE || !_mesa_set_search(written, var))
         continue;
      const enum glsl_base_type base = glsl_get_sampler_result_type(glsl_without_array(var->type));
      VkFormat format = base == GLSL_TYPE_INT    ? VK_FORMAT_R32_SINT
                        : base == GLSL_TYPE_UINT ? VK_FORMAT_R32_UINT
                                                 : VK_FORMAT_R32_SFLOAT;
      if (shader->unformatted_count < WVK_MAX_UNFORMATTED_IMAGES) {
         const unsigned i = shader->unformatted_count++;
         shader->unformatted[i] = (uint16_t)(var->data.descriptor_set << 10 | var->data.binding);
         if (records && records->image_format[i])
            format = (VkFormat)records->image_format[i];
         shader->key.image_format[i] = format;
      } else {
         mesa_logw_once("more storage images without a format than %u", WVK_MAX_UNFORMATTED_IMAGES);
      }
      /* SPIR-V has no BGRA8 format, which WGSL's storage textures have
       * (bgra8unorm-storage), and which is the same to the shader: RGBA8
       * as ntv declares it, BGRA8 in the WGSL and the layout after. */
      if (format == VK_FORMAT_B8G8R8A8_UNORM) {
         format = VK_FORMAT_R8G8B8A8_UNORM;
         const uint32_t at = var->data.descriptor_set << 16 | var->data.binding;
         util_dynarray_append(bgra, at);
      }
      var->data.image.format = vk_format_to_pipe_format(format);
   }
   _mesa_set_destroy(written, NULL);
}

/* A storage texture ntv declared rgba8unorm that is bgra8unorm (see
 * format_storage_images): its declaration in the WGSL, in place. */
static void
declare_bgra_storage(char *wgsl, uint32_t group, uint32_t binding)
{
   char decl[48];
   snprintf(decl, sizeof(decl), "@group(%u) @binding(%u) var ", group, binding);
   char *at = wgsl ? strstr(wgsl, decl) : NULL;
   if (!at)
      return;
   const char *end = strchr(at, ';');
   char *format = strstr(at, "<rgba8unorm,");
   if (format && end && format < end)
      memcpy(format + 1, "bgra8unorm", strlen("bgra8unorm"));
}

/* Image loads and stores typed as the image is: SignExtend and ZeroExtend
 * let the value's signedness differ, and WGSL does not. The bits are the
 * same. */
static bool
match_image_type_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_image_deref_load && intr->intrinsic != nir_intrinsic_image_deref_store)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   enum glsl_base_type base = glsl_get_sampler_result_type(glsl_without_array(deref->type));
   /* A storage texture's channels are its format's: the variable too. */
   if (var && var->data.image.format != PIPE_FORMAT_NONE) {
      const enum pipe_format f = var->data.image.format;
      const enum glsl_base_type fbase = util_format_is_pure_sint(f)   ? GLSL_TYPE_INT
                                        : util_format_is_pure_uint(f) ? GLSL_TYPE_UINT
                                                                      : GLSL_TYPE_FLOAT;
      const struct glsl_type *bare = glsl_without_array(var->type);
      if (fbase != glsl_get_sampler_result_type(bare)) {
         var->type = glsl_type_wrap_in_arrays(
            glsl_image_type(glsl_get_sampler_dim(bare), glsl_sampler_type_is_array(bare), fbase), var->type);
         *(bool *)data = true;
      }
      base = fbase;
   }
   nir_alu_type want = base == GLSL_TYPE_INT ? nir_type_int : base == GLSL_TYPE_UINT ? nir_type_uint : nir_type_float;
   if (intr->intrinsic == nir_intrinsic_image_deref_load) {
      const nir_alu_type have = nir_intrinsic_dest_type(intr);
      if (nir_alu_type_get_base_type(have) == want || want == nir_type_float)
         return false;
      nir_intrinsic_set_dest_type(intr, want | nir_alu_type_get_type_size(have));
   } else {
      const nir_alu_type have = nir_intrinsic_src_type(intr);
      if (nir_alu_type_get_base_type(have) == want || want == nir_type_float)
         return false;
      nir_intrinsic_set_src_type(intr, want | nir_alu_type_get_type_size(have));
   }
   return true;
}

/* Queries of an integer cube, which is the 2D array of its faces
 * (integer_cube_as_array): sampling it is the samplers' lowering's. */
static bool
integer_cube_query_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || texture < 0 ||
       (tex->op != nir_texop_txs && tex->op != nir_texop_query_levels))
      return false;
   const struct glsl_type *type = glsl_without_array(nir_src_as_deref(tex->src[texture].src)->type);
   if (glsl_get_sampler_dim(type) != GLSL_SAMPLER_DIM_2D)
      return false;
   const bool arrayed = tex->is_array;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   if (tex->op != nir_texop_txs)
      return true;
   /* The faces' size, and cubes of six layers each. */
   const unsigned n = tex->def.num_components;
   tex->def.num_components = 3;
   b->cursor = nir_after_instr(instr);
   nir_def *placeholder = nir_undef(b, n, tex->def.bit_size);
   nir_def_rewrite_uses(&tex->def, placeholder);
   b->cursor = nir_after_instr(instr);
   nir_def *size = arrayed ? nir_vec3(b, nir_channel(b, &tex->def, 0), nir_channel(b, &tex->def, 1),
                                      nir_udiv_imm(b, nir_channel(b, &tex->def, 2), 6))
                           : nir_trim_vector(b, &tex->def, 2);
   nir_def_rewrite_uses(placeholder, nir_trim_vector(b, size, n));
   nir_instr_remove(nir_def_instr(placeholder));
   return true;
}

/* The float cubes a shader samples and the samplers it samples them with
 * (wvk_shader::cube_samples), where the device has non-seamless cubes; and
 * of a variant for non-seamless ones (key.non_seamless), each such cube
 * the 2D array of its faces, as an integer cube is, which the samplers'
 * lowering samples a face at a time. After the variables are split. */
static void
face_cubes(nir_shader *nir, struct wvk_shader *shader, uint8_t non_seamless)
{
   shader->cube_sample_count = 0;
   struct set *faced = _mesa_pointer_set_create(NULL);
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            const int t = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
            const int s = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE || t < 0 || s < 0)
               continue;
            nir_variable *texture = nir_deref_instr_get_variable(nir_src_as_deref(tex->src[t].src));
            nir_variable *sampler = nir_deref_instr_get_variable(nir_src_as_deref(tex->src[s].src));
            if (!texture || !sampler || glsl_type_is_array(texture->type) ||
                glsl_get_sampler_dim(texture->type) != GLSL_SAMPLER_DIM_CUBE ||
                glsl_get_sampler_result_type(texture->type) != GLSL_TYPE_FLOAT)
               continue;
            const uint32_t pair = (texture->data.descriptor_set << 10 | texture->data.binding) |
                                  (sampler->data.descriptor_set << 10 | sampler->data.binding) << 16;
            unsigned i = 0;
            while (i < shader->cube_sample_count && shader->cube_samples[i] != pair)
               ++i;
            if (i == shader->cube_sample_count) {
               if (i == WVK_MAX_CUBE_SAMPLES) {
                  mesa_logw_once("more samplings of cubes than %u, which sample seamlessly", WVK_MAX_CUBE_SAMPLES);
                  continue;
               }
               shader->cube_samples[shader->cube_sample_count++] = pair;
            }
            if (non_seamless & BITFIELD_BIT(i))
               _mesa_set_add(faced, texture);
         }
      }
   }
   set_foreach(faced, entry) {
      nir_variable *var = (nir_variable *)entry->key;
      var->type = glsl_texture_type(GLSL_SAMPLER_DIM_2D, true, GLSL_TYPE_FLOAT);
   }
   if (faced->entries)
      nir_fixup_deref_types(nir);
   _mesa_set_destroy(faced, NULL);
}

/* The descriptors of `src` of the shader's samplings that `of` says, as
 * runs of slots (struct wvk_slot_runs), which a draw looks at for a
 * variant. After the variables are split, an array's elements into slots
 * of their own. */
static int
compare_u16(const void *a, const void *b)
{
   return (int)*(const uint16_t *)a - (int)*(const uint16_t *)b;
}

static void
gather_slot_runs(nir_shader *nir, struct wvk_slot_runs *runs, nir_tex_src_type src,
                 bool (*of)(const nir_tex_instr *tex))
{
   memset(runs, 0, sizeof(*runs));
   uint16_t slots[256];
   unsigned count = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            const int at_src = nir_tex_instr_src_index(tex, src);
            if (at_src < 0 || !of(tex))
               continue;
            nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(tex->src[at_src].src));
            if (!var || glsl_type_is_array(var->type) || var->data.binding >= 1024 || var->data.descriptor_set >= 64) {
               runs->always = true;
               continue;
            }
            const uint16_t at = var->data.descriptor_set << 10 | var->data.binding;
            unsigned i = 0;
            while (i < count && slots[i] != at)
               ++i;
            if (i < count)
               continue;
            if (count == ARRAY_SIZE(slots))
               runs->always = true;
            else
               slots[count++] = at;
         }
      }
   }
   if (runs->always)
      return;
   qsort(slots, count, sizeof(slots[0]), compare_u16);
   for (unsigned i = 0; i < count; ++i) {
      const unsigned n = runs->count;
      if (n && slots[i] == runs->first[n - 1] + runs->length[n - 1]) {
         ++runs->length[n - 1];
      } else if (n == WVK_MAX_SLOT_RUNS) {
         runs->always = true;
         return;
      } else {
         runs->first[n] = slots[i];
         runs->length[n] = 1;
         ++runs->count;
      }
   }
}

/* A float sample, which a sampler's reduction is of. */
static bool
reducible_sample(const nir_tex_instr *tex)
{
   return !tex->is_shadow && nir_alu_type_get_base_type(tex->dest_type) == nir_type_float &&
          (tex->op == nir_texop_tex || tex->op == nir_texop_txb || tex->op == nir_texop_txl ||
           tex->op == nir_texop_txd);
}

/* A sampling or fetch of a texture, which a view's minimum LOD is of:
 * any, before the lowerings between here and wvk_nir_lower_view_min_lod
 * make one of another. */
static bool
image_sample(const nir_tex_instr *tex)
{
   return tex->sampler_dim != GLSL_SAMPLER_DIM_BUF;
}

/* Of a variant for 2D views of 3D images (key.views_3d), a query's result
 * of the 3D texture or image as the 2D one's: its first `n` components. */
static void
flat_query(nir_builder *b, nir_def *def, unsigned n)
{
   def->num_components = 3;
   b->cursor = nir_after_instr(nir_def_instr(def));
   nir_def *placeholder = nir_undef(b, n, def->bit_size);
   nir_def_rewrite_uses(def, placeholder);
   b->cursor = nir_after_instr(nir_def_instr(placeholder));
   nir_def_rewrite_uses(placeholder, nir_trim_vector(b, def, n));
   nir_instr_remove(nir_def_instr(placeholder));
}

struct flat_views_state {
   struct wvk_records *meta;
   struct set *deep;
};

static bool
flat_view_instr(nir_builder *b, nir_instr *instr, void *data)
{
   const struct flat_views_state *s = data;
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_sparse_load:
      case nir_intrinsic_image_deref_store:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_deref_samples:
         break;
      default:
         return false;
      }
      nir_variable *var = nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
      if (!var || !_mesa_set_search(s->deep, var))
         return false;
      nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_3D);
      nir_intrinsic_set_image_array(intr, false);
      if (intr->intrinsic == nir_intrinsic_image_deref_size) {
         flat_query(b, &intr->def, MIN2(intr->def.num_components, 2));
      } else if (intr->intrinsic != nir_intrinsic_image_deref_samples) {
         /* At z 0: the slices' lowering moves it to the view's slice. */
         b->cursor = nir_before_instr(instr);
         nir_src_rewrite(&intr->src[1], nir_vector_insert_imm(b, intr->src[1].ssa, nir_imm_int(b, 0), 2));
      }
      return true;
   }
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   const int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   nir_variable *var = texture >= 0 ? nir_deref_instr_get_variable(nir_src_as_deref(tex->src[texture].src)) : NULL;
   if (!var || !_mesa_set_search(s->deep, var))
      return false;
   b->cursor = nir_before_instr(instr);
   tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
   tex->is_array = false;
   switch (tex->op) {
   case nir_texop_txs:
      flat_query(b, &tex->def, MIN2(tex->def.num_components, 2));
      return true;
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
      return true;
   default:
      break;
   }
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_idx < 0)
      return true;
   nir_def *coord = tex->src[coord_idx].src.ssa;
   nir_def *slice = wvk_nir_load_meta(b, s->meta, var->data.descriptor_set, var->data.binding,
                                      WVK_META_TEX_SLICE);
   nir_def *z;
   if (tex->op == nir_texop_txf) {
      z = slice;
   } else {
      /* The middle of the slice, of the level's depth. */
      const int lod_idx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
      nir_def *level = tex->op == nir_texop_txl && lod_idx >= 0
                          ? nir_imax(b, nir_f2i32(b, tex->src[lod_idx].src.ssa), nir_imm_int(b, 0))
                          : nir_imm_int(b, 0);
      nir_def *size = nir_build_texture_query(b, tex, nir_texop_txs, 3, nir_type_int32, false, false);
      nir_tex_instr_add_src(nir_instr_as_tex(nir_def_instr(size)), nir_tex_src_lod, level);
      z = nir_fdiv(b, nir_fadd_imm(b, nir_u2f32(b, slice), 0.5), nir_i2f32(b, nir_channel(b, size, 2)));
   }
   nir_src_rewrite(&tex->src[coord_idx].src, nir_vec3(b, nir_channel(b, coord, 0), nir_channel(b, coord, 1), z));
   tex->coord_components = 3;
   /* Gradients and offsets of the third axis, none. */
   const nir_tex_src_type padded[] = { nir_tex_src_ddx, nir_tex_src_ddy, nir_tex_src_offset };
   for (unsigned i = 0; i < ARRAY_SIZE(padded); ++i) {
      const int idx = nir_tex_instr_src_index(tex, padded[i]);
      if (idx >= 0 && tex->src[idx].src.ssa->num_components == 2)
         nir_src_rewrite(&tex->src[idx].src,
                         nir_pad_vector_imm_int(b, tex->src[idx].src.ssa, 0, 3));
   }
   if (tex->op == nir_texop_tg4) {
      /* WGSL gathers no 3D textures: the component, of the nearest texel. */
      mesa_logw_once("a gather from a 2D view of a 3D image, which takes one texel");
      tex->op = nir_texop_txl;
      nir_tex_instr_add_src(tex, nir_tex_src_lod, nir_imm_float(b, 0.0f));
      b->cursor = nir_after_instr(instr);
      nir_def *c = nir_channel(b, &tex->def, tex->component);
      nir_def *all = nir_vec4(b, c, c, c, c);
      nir_def_rewrite_uses_after(&tex->def, all);
   }
   return true;
}

/* The 2D textures and storage images a shader has (wvk_shader::flat_views),
 * where the device has 2D views of 3D images; and of a variant for such
 * views bound (key.views_3d), each the 3D one the view is of -- a texture
 * sampled at the middle of the view's slice, which its record says, and
 * an image at z 0, which the slices' lowering moves to the slice
 * (wvk_nir_lower_image_slices). After the variables are split. */
static void
flat_views(nir_shader *nir, struct wvk_shader *shader, uint8_t views_3d)
{
   shader->flat_view_count = 0;
   struct flat_views_state s = { .meta = &shader->records, .deep = _mesa_pointer_set_create(NULL) };
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image) {
      const struct glsl_type *type = var->type;
      if (glsl_type_is_array(type) || !(glsl_type_is_texture(type) || glsl_type_is_image(type)) ||
          glsl_get_sampler_dim(type) != GLSL_SAMPLER_DIM_2D || glsl_sampler_type_is_array(type))
         continue;
      if (shader->flat_view_count == WVK_MAX_FLAT_VIEWS) {
         mesa_logw_once("more 2D textures and images than %u, which have no 2D views of 3D images",
                        WVK_MAX_FLAT_VIEWS);
         break;
      }
      const unsigned i = shader->flat_view_count++;
      shader->flat_views[i] = var->data.descriptor_set << 10 | var->data.binding;
      if (!(views_3d & BITFIELD_BIT(i)))
         continue;
      const enum glsl_base_type result = glsl_get_sampler_result_type(type);
      var->type = glsl_type_is_image(type) ? glsl_image_type(GLSL_SAMPLER_DIM_3D, false, result)
                                           : glsl_texture_type(GLSL_SAMPLER_DIM_3D, false, result);
      _mesa_set_add(s.deep, var);
   }
   if (s.deep->entries) {
      nir_fixup_deref_types(nir);
      nir_shader_instructions_pass(nir, flat_view_instr, nir_metadata_none, &s);
   }
   _mesa_set_destroy(s.deep, NULL);
}

static bool
rewrite_resource_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct lower_state *state = data;
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      /* A combined sampler has only its texture deref for fetches and
       * queries, and both for sampling; either way each half goes to its
       * own variable. */
      unsigned srcs[2];
      bool samplers[2];
      struct element_ref refs[2];
      unsigned count = 0;
      bool dynamic = false;
      /* A plane of a YCbCr conversion's sampling: its own texture. */
      uint32_t plane = 0;
      const int plane_src = nir_tex_instr_src_index(tex, nir_tex_src_plane);
      if (plane_src >= 0) {
         plane = nir_src_as_uint(tex->src[plane_src].src);
         nir_tex_instr_remove_src(tex, plane_src);
      }
      for (unsigned i = 0; i < tex->num_srcs && count < 2; ++i) {
         const bool is_sampler = tex->src[i].src_type == nir_tex_src_sampler_deref;
         if (tex->src[i].src_type != nir_tex_src_texture_deref && !is_sampler)
            continue;
         if (!resolve_element(state, b, nir_src_as_deref(tex->src[i].src), &refs[count]))
            continue;
         refs[count].plane = plane;
         srcs[count] = i;
         samplers[count] = is_sampler;
         dynamic |= refs[count].index != NULL;
         ++count;
      }
      if (!count)
         return false;
      if (dynamic) {
         if (!rewrite_dynamic(b, instr, srcs, samplers, refs, count, false)) {
            state->failed = true;
            return false;
         }
         return true;
      }
      b->cursor = nir_before_instr(instr);
      for (unsigned i = 0; i < count; ++i)
         nir_src_rewrite(&tex->src[srcs[i]].src,
                         &nir_build_deref_var(b, ref_var(&refs[i], refs[i].base, samplers[i]))->def);
      return true;
   }
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_levels: {
      struct element_ref ref;
      if (!resolve_element(state, b, nir_src_as_deref(intr->src[0]), &ref))
         return false;
      if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_CUBE)
         cube_image_as_array(b, intr);
      if (ref.index) {
         const unsigned src = 0;
         const bool sampler = false;
         const bool writes = intr->intrinsic == nir_intrinsic_image_deref_store ||
                             intr->intrinsic == nir_intrinsic_image_deref_atomic ||
                             intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
         if (!rewrite_dynamic(b, instr, &src, &sampler, &ref, 1, writes)) {
            state->failed = true;
            return false;
         }
         return true;
      }
      b->cursor = nir_before_instr(instr);
      nir_src_rewrite(&intr->src[0], &nir_build_deref_var(b, ref_var(&ref, ref.base, false))->def);
      return true;
   }
   case nir_intrinsic_vulkan_resource_index: {
      /* Buffers: each element its own binding, found by (set, binding) in
       * zink's emitter. A dynamic index stays, from the binding's first
       * element: lower_to_words chooses among them. */
      const uint32_t set = nir_intrinsic_desc_set(intr);
      const uint32_t binding = nir_intrinsic_binding(intr);
      /* The driver's own are where they go. */
      if (set == WVK_DRIVER_GROUP && binding >= WVK_DRIVER_SLOT_BASE)
         return false;
      const struct wvk_descriptor_set_binding_layout *bl = binding_layout(state->info, set, binding);
      if (!bl) {
         mesa_loge("a shader uses set %u binding %u, which its pipeline layout does not have",
                   set, binding);
         state->failed = true;
         return false;
      }
      nir_intrinsic_set_binding(intr, bl->slot);
      if (nir_src_is_const(intr->src[0])) {
         nir_intrinsic_set_binding(intr, bl->slot + MIN2(nir_src_as_uint(intr->src[0]), bl->count - 1));
         b->cursor = nir_before_instr(instr);
         nir_src_rewrite(&intr->src[0], nir_imm_int(b, 0));
      }
      return true;
   }
   default:
      return false;
   }
}

/* A buffer variable per element too, at its binding, so that zink's
 * emitter finds each by (set, binding). */
static void
split_buffer_vars(nir_shader *nir, struct lower_state *state)
{
   /* The originals first: the clones join the same list. */
   struct util_dynarray originals;
   util_dynarray_init(&originals, state->split);
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo | nir_var_mem_ssbo)
      util_dynarray_append(&originals, var);

   util_dynarray_foreach(&originals, nir_variable *, v) {
      nir_variable *var = *v;
      /* The driver's own, such as the push constants, are where they go. */
      if (var->data.descriptor_set == WVK_DRIVER_GROUP && var->data.binding >= WVK_DRIVER_SLOT_BASE)
         continue;
      const struct wvk_descriptor_set_binding_layout *bl =
         binding_layout(state->info, var->data.descriptor_set, var->data.binding);
      if (!bl) {
         /* Declared and never used is allowed to be missing. */
         exec_node_remove(&var->node);
         continue;
      }
      /* vtn declares an array of blocks as one block: how many there are
       * is the layout's to say. */
      const uint32_t count = bl->count;
      const struct glsl_type *bare = glsl_without_array(var->type);
      for (uint32_t e = 0; e < count; ++e) {
         nir_variable *v = e == 0 ? var : nir_variable_clone(var, nir);
         v->type = bare;
         v->data.binding = bl->slot + e;
         if (e)
            nir_shader_add_variable(nir, v);
      }
   }
}

/* Push constants: a read-only storage buffer at the driver's binding, as
 * WGSL has none. Storage, not uniform, since push constant blocks have
 * std430's 4-byte array strides, which a uniform buffer cannot. */
static bool
lower_push_constants(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_push_const) {
      var->data.mode = nir_var_mem_ssbo;
      var->data.descriptor_set = WVK_DRIVER_GROUP;
      var->data.binding = WVK_DRIVER_SLOT_PUSH;
      var->data.access |= ACCESS_NON_WRITEABLE | ACCESS_RESTRICT;
      progress = true;
   }
   if (progress)
      nir_fixup_deref_modes(nir);
   return progress;
}

static nir_def *driver_buffer(nir_builder *b, uint32_t binding);

/* The layer or view the pass renders: the driver's data (a pass a layer). */
static nir_def *
driver_layer(nir_builder *b, unsigned which)
{
   nir_def *words = nir_load_ssbo(b, 2, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                                  nir_imm_int(b, WVK_DRIVER_LAYER_OFFSET), .align_mul = 8,
                                  .access = ACCESS_NON_WRITEABLE);
   return nir_channel(b, words, which);
}

/* 16-bit generic varyings as 32-bit ones, which WGSL's are anyway: so
 * that those packed in one location, a component each, can be one vector
 * of it (nir_opt_vectorize_io_vars, which has only 32-bit ones). Each load
 * narrowed and each store widened. */
static const struct glsl_type *
widened_io_type(const struct glsl_type *type)
{
   if (glsl_type_is_array(type))
      return glsl_array_type(widened_io_type(glsl_get_array_element(type)), glsl_get_length(type),
                             glsl_get_explicit_stride(type));
   switch (glsl_get_base_type(type)) {
   case GLSL_TYPE_FLOAT16:
      return glsl_vector_type(GLSL_TYPE_FLOAT, glsl_get_vector_elements(type));
   case GLSL_TYPE_INT16:
      return glsl_vector_type(GLSL_TYPE_INT, glsl_get_vector_elements(type));
   case GLSL_TYPE_UINT16:
      return glsl_vector_type(GLSL_TYPE_UINT, glsl_get_vector_elements(type));
   default:
      return type;
   }
}

static bool
widen_small_io_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref && intr->intrinsic != nir_intrinsic_store_deref &&
       intr->intrinsic != nir_intrinsic_interp_deref_at_centroid && intr->intrinsic != nir_intrinsic_interp_deref_at_sample &&
       intr->intrinsic != nir_intrinsic_interp_deref_at_offset)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!nir_deref_mode_is_one_of(deref, nir_var_shader_in | nir_var_shader_out))
      return false;
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || !_mesa_set_search(data, var))
      return false;
   const enum glsl_base_type base = glsl_get_base_type(glsl_without_array(var->type));
   if (intr->intrinsic == nir_intrinsic_store_deref) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *value = intr->src[1].ssa;
      if (value->bit_size != 16)
         return false;
      value = base == GLSL_TYPE_FLOAT ? nir_f2f32(b, value) : base == GLSL_TYPE_INT ? nir_i2i32(b, value) : nir_u2u32(b, value);
      nir_src_rewrite(&intr->src[1], value);
      return true;
   }
   if (intr->def.bit_size != 16)
      return false;
   b->cursor = nir_after_instr(&intr->instr);
   intr->def.bit_size = 32;
   nir_def *narrow = base == GLSL_TYPE_FLOAT ? nir_f2f16(b, &intr->def) : nir_u2u16(b, &intr->def);
   nir_def_rewrite_uses_after(&intr->def, narrow);
   return true;
}

static bool
widen_small_io_vars(nir_shader *nir)
{
   struct set *widened = _mesa_pointer_set_create(NULL);
   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      if (var->data.location < VARYING_SLOT_VAR0 || glsl_get_bit_size(glsl_without_array(var->type)) != 16 ||
          (nir->info.stage == MESA_SHADER_VERTEX && var->data.mode == nir_var_shader_in) ||
          (nir->info.stage == MESA_SHADER_FRAGMENT && var->data.mode == nir_var_shader_out))
         continue;
      var->type = widened_io_type(var->type);
      _mesa_set_add(widened, var);
   }
   const bool any = widened->entries > 0;
   if (any) {
      nir_fixup_deref_types(nir);
      nir_shader_intrinsics_pass(nir, widen_small_io_instr, nir_metadata_control_flow, widened);
   }
   _mesa_set_destroy(widened, NULL);
   return any;
}

/* Loops with no way out -- an application's while (true) behind a
 * condition never met, which Vulkan runs as it is -- that WGSL, and Tint's
 * SPIR-V reader, have no structure for: one, after 2^32 iterations, which
 * no loop that is ever left sees. */
static bool
exit_endless_loops_in(nir_builder *b, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= exit_endless_loops_in(b, &nif->then_list);
         progress |= exit_endless_loops_in(b, &nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= exit_endless_loops_in(b, &loop->body);
         nir_block *after = nir_cf_node_as_block(nir_cf_node_next(node));
         if (nir_block_num_preds(after))
            break;
         nir_variable *count = nir_local_variable_create(b->impl, glsl_uint_type(), "wvk_endless");
         b->cursor = nir_before_cf_node(node);
         nir_store_var(b, count, nir_imm_int(b, 0), 0x1);
         b->cursor = nir_after_phis(nir_loop_first_block(loop));
         nir_def *n = nir_load_var(b, count);
         nir_push_if(b, nir_ieq_imm(b, n, 0xffffffff));
         nir_jump(b, nir_jump_break);
         nir_pop_if(b, NULL);
         nir_store_var(b, count, nir_iadd_imm(b, n, 1), 0x1);
         progress = true;
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

static bool
exit_endless_loops(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      const bool here = exit_endless_loops_in(&b, &impl->body);
      nir_progress(here, impl, nir_metadata_none);
      progress |= here;
   }
   if (progress)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   return progress;
}

/* gl_Layer and gl_ViewportIndex from a vertex shader. WebGPU renders one
 * layer and one viewport: a pass of several layers is one per layer, and
 * a vertex of another layer than the pass's goes out of the clip volume
 * -- x = 2w is outside whatever the viewport transform does -- so its
 * primitive is not drawn there. */
static bool
lower_layer_outputs(nir_shader *nir, struct wvk_shader *shader)
{
   if (nir->info.stage != MESA_SHADER_VERTEX)
      return false;
   bool progress = false;
   nir_variable *layer = NULL, *viewport = NULL, *position = NULL;
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == VARYING_SLOT_POS)
         position = var;
      if (var->data.location == VARYING_SLOT_LAYER || var->data.location == VARYING_SLOT_VIEWPORT) {
         if (var->data.location == VARYING_SLOT_LAYER)
            layer = var;
         else
            viewport = var;
         var->data.mode = nir_var_shader_temp;
         progress = true;
      }
   }
   if (layer && !glsl_type_is_scalar(layer->type))
      layer = NULL;
   if (viewport && !glsl_type_is_scalar(viewport->type))
      viewport = NULL;
   /* A viewport is a draw of its own, as a layer is a pass: what is not
    * the draw's goes out of the clip volume. */
   if ((layer || viewport) && position) {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      if (layer)
         nir_store_var(&b, layer, nir_imm_int(&b, 0), 0x1);
      if (viewport)
         nir_store_var(&b, viewport, nir_imm_int(&b, 0), 0x1);
      b.cursor = nir_after_impl(impl);
      nir_def *elsewhere = nir_imm_false(&b);
      if (layer)
         elsewhere = nir_ior(&b, elsewhere, nir_ine(&b, nir_load_var(&b, layer), driver_layer(&b, 0)));
      if (viewport) {
         nir_def *drawn = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                        nir_imm_int(&b, WVK_DRIVER_VIEWPORT), .align_mul = 4,
                                        .access = ACCESS_NON_WRITEABLE);
         elsewhere = nir_ior(&b, elsewhere, nir_ine(&b, nir_load_var(&b, viewport), drawn));
      }
      nir_push_if(&b, elsewhere);
      nir_store_var(&b, position, nir_imm_vec4(&b, 2.0f, 2.0f, 0.0f, 1.0f), 0xf);
      nir_pop_if(&b, NULL);
      nir_progress(true, impl, nir_metadata_none);
      shader->writes_layer = layer != NULL;
      shader->writes_viewport = viewport != NULL;
   }
   /* Locals, not SSA yet: a point's or a line's vertex (WVK_POINT_VERTEX)
    * is a local only stored until its attributes are pulled, after this,
    * which would find it gone and pull at the corner's vertex_index. */
   if (progress) {
      nir_fixup_deref_modes(nir);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_temp, NULL);
   }
   return progress;
}

/* gl_Layer in a fragment shader, and the view index: the pass's, from the
 * driver's data. */
static bool
lower_layer_id_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_deref && b->shader->info.stage == MESA_SHADER_FRAGMENT &&
       nir_intrinsic_get_var(intr, 0) && nir_intrinsic_get_var(intr, 0)->data.mode == nir_var_shader_in &&
       nir_intrinsic_get_var(intr, 0)->data.location == VARYING_SLOT_VIEWPORT) {
      /* The draw's, of the draw per viewport. */
      b->cursor = nir_before_instr(&intr->instr);
      nir_def_replace(&intr->def, nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                                                nir_imm_int(b, WVK_DRIVER_VIEWPORT), .align_mul = 4,
                                                .access = ACCESS_NON_WRITEABLE));
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_load_layer_id && intr->intrinsic != nir_intrinsic_load_view_index)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, driver_layer(b, intr->intrinsic == nir_intrinsic_load_view_index));
   return true;
}

/* Sampling an integer texture: WGSL has only fetches of those. Vulkan
 * samples integer formats nearest, so the fetch is of the texel the
 * coordinate falls in, clamped to the edge -- which is what vk_meta's and
 * nearly every application's samplers for these do. */

/*
 * Buffers as arrays of words. WGSL has layout rules of its own, which
 * std430 and row-major matrices break, and Tint then refuses the module.
 * So every access is lowered to an offset (nir_lower_explicit_io), and
 * each buffer becomes an array of 32-bit words -- of vec4s for a uniform
 * buffer, whose arrays WGSL wants 16 bytes apart -- which has no layout to
 * get wrong. This is what the GL driver does with its buffers too.
 */

/* Push constants through a descriptor, as every other buffer is, so that
 * the lowering below sees them the same way. */
static bool
push_constants_to_descriptor(nir_shader *nir)
{
   nir_variable *push = NULL;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ssbo) {
      if (var->data.descriptor_set == WVK_DRIVER_GROUP && var->data.binding == WVK_DRIVER_SLOT_PUSH)
         push = var;
   }
   if (!push)
      return false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var || deref->var != push)
               continue;
            b.cursor = nir_before_instr(instr);
            nir_def *index = nir_vulkan_resource_index(&b, 2, 32, nir_imm_int(&b, 0),
                                                       .desc_set = WVK_DRIVER_GROUP,
                                                       .binding = WVK_DRIVER_SLOT_PUSH,
                                                       .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            nir_def *desc = nir_load_vulkan_descriptor(&b, 2, 32, index,
                                                       .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
            nir_deref_instr *cast = nir_build_deref_cast(&b, desc, nir_var_mem_ssbo, push->type, 0);
            nir_def_replace(&deref->def, &cast->def);
         }
      }
      /* What hangs off the cast is an address of its size now. */
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_deref)
               continue;
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var && deref->deref_type != nir_deref_type_cast &&
                nir_deref_mode_is(deref, nir_var_mem_ssbo))
               deref->def.num_components = nir_src_num_components(deref->parent);
         }
      }
      nir_progress(true, impl, nir_metadata_none);
   }
   return true;
}

static nir_mem_access_size_align
word_access(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size, uint32_t align_mul,
            uint32_t align_offset, bool offset_is_const, enum gl_access_qualifier access,
            const void *cb_data)
{
   /* Whole words, a vector of them at most. A store of less than a word,
    * or not on one, is a word's atomics on its part; of more, the whole
    * words it has first. */
   const bool store = intrin == nir_intrinsic_store_ssbo || intrin == nir_intrinsic_store_shared;
   const uint32_t align = nir_combined_align(align_mul, align_offset);
   unsigned words = DIV_ROUND_UP(bytes, 4);
   if (store)
      words = align < 4 || bytes < 4 ? 1 : bytes / 4;
   return (nir_mem_access_size_align){
      .num_components = MIN2(words, 4),
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

/* Shared memory: 64-, 16- and 8-bit accesses as words, which WGSL has no
 * types for; the rest as they are, which ntv's shared block takes. */
static nir_mem_access_size_align
shared_access(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size, uint32_t align_mul, uint32_t align_offset,
              bool offset_is_const, enum gl_access_qualifier access, const void *cb_data)
{
   if (bit_size != 32)
      return word_access(intrin, bytes, bit_size, align_mul, align_offset, offset_is_const, access, cb_data);
   return (nir_mem_access_size_align){
      .num_components = MIN2(bytes / (bit_size / 8), 4),
      .bit_size = bit_size,
      .align = bit_size / 8,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

struct word_buffers {
   /* (set << 16 | binding) + 1 -> nir_variable * of words. */
   struct hash_table *vars;
   const struct vk_shader_compile_info *info;
   /* Uniform buffers: how big each block is, from the variables vtn made. */
   struct hash_table *ubo_sizes;
   /* Accesses whose binding a variable pointer chooses, which only the
    * index they are given at run time tells (lower_variable_buffers). */
   bool untraced;
   /* Bounds checked against each descriptor's range (its record's
    * WVK_META_BUF_RANGE): robustBufferAccess2, or null descriptors. */
   struct wvk_records *meta;
   bool robust_ubo, robust_ssbo;
   /* The shader's key: which buffers are merged (merge_binding). */
   const struct wvk_shader_key *key;
};

/* The merged binding of a storage or texel buffer (set, binding), or -1. */
static int
merged_slot(const struct wvk_shader_key *key, uint32_t set, uint32_t binding)
{
   for (uint32_t i = 0; key && i < key->merge_count; ++i) {
      if (key->merge_binding[i] == (set << 10 | binding))
         return key->merge_slot[i] - 1;
   }
   return -1;
}

/* The binding an index operand of load_ssbo and friends came from:
 * vulkan_resource_index, through load_vulkan_descriptor; and for a
 * dynamically indexed array of buffers, the index, else NULL. */
static bool
index_binding(nir_src src, uint32_t *set, uint32_t *binding, nir_def **dynamic)
{
   nir_scalar s = nir_scalar_resolved(src.ssa, 0);
   if (dynamic)
      *dynamic = NULL;
   for (unsigned depth = 0; depth < 8; ++depth) {
      if (!nir_scalar_is_intrinsic(s))
         return false;
      nir_intrinsic_instr *intr = nir_def_as_intrinsic(s.def);
      if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
         *set = nir_intrinsic_desc_set(intr);
         *binding = nir_intrinsic_binding(intr);
         if (dynamic && !nir_src_is_const(intr->src[0]))
            *dynamic = intr->src[0].ssa;
         return true;
      }
      if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor &&
          intr->intrinsic != nir_intrinsic_vulkan_resource_reindex)
         return false;
      s = nir_scalar_resolved(intr->src[0].ssa, 0);
   }
   return false;
}

/* How many elements the binding starting at WebGPU binding `slot` of
 * `set` has. */
static uint32_t
slot_elements(const struct vk_shader_compile_info *info, uint32_t set, uint32_t slot)
{
   if (set >= info->set_layout_count || !info->set_layouts[set])
      return 1;
   const struct wvk_descriptor_set_layout *layout =
      container_of(info->set_layouts[set], struct wvk_descriptor_set_layout, vk);
   for (uint32_t i = 0; i < layout->binding_count; ++i) {
      const struct wvk_descriptor_set_binding_layout *bl = &layout->bindings[i];
      if (bl->type != VK_DESCRIPTOR_TYPE_MAX_ENUM && bl->slot == slot)
         return MAX2(bl->count, 1);
   }
   return 1;
}

static nir_variable *
word_var(nir_shader *nir, struct word_buffers *wb, bool ubo, uint32_t set, uint32_t binding)
{
   void *k = (void *)(uintptr_t)(((uintptr_t)set << 16 | binding) + 1);
   struct hash_entry *he = _mesa_hash_table_search(wb->vars, k);
   if (he)
      return he->data;
   struct glsl_struct_field field = { .name = "words", .offset = 0 };
   if (ubo) {
      struct hash_entry *size = _mesa_hash_table_search(wb->ubo_sizes, k);
      const uint32_t bytes = size ? (uint32_t)(uintptr_t)size->data : 16;
      field.type = glsl_array_type(glsl_uvec4_type(), MAX2(DIV_ROUND_UP(bytes, 16), 1), 16);
   } else {
      field.type = glsl_array_type(glsl_uint_type(), 0, 4);
   }
   const struct glsl_type *type =
      glsl_interface_type(&field, 1, ubo ? GLSL_INTERFACE_PACKING_STD140 : GLSL_INTERFACE_PACKING_STD430,
                          false, ubo ? "wvk_ubo" : "wvk_ssbo");
   char name[32];
   snprintf(name, sizeof(name), "%s_%u_%u", ubo ? "ubo" : "ssbo", set, binding);
   nir_variable *var = nir_variable_create(nir, ubo ? nir_var_mem_ubo : nir_var_mem_ssbo, type, name);
   var->data.descriptor_set = set;
   var->data.binding = binding;
   var->interface_type = type;
   _mesa_hash_table_insert(wb->vars, k, var);
   return var;
}

/* The word at a byte offset: a deref of it, and for a uniform buffer the
 * component of the vec4 it is in. */
static nir_def *
load_word(nir_builder *b, nir_variable *var, bool ubo, nir_def *word)
{
   nir_deref_instr *words = nir_build_deref_struct(b, nir_build_deref_var(b, var), 0);
   if (!ubo)
      return nir_load_deref(b, nir_build_deref_array(b, words, word));
   nir_def *vec = nir_load_deref(b, nir_build_deref_array(b, words, nir_ushr_imm(b, word, 2)));
   return nir_vector_extract(b, vec, nir_iand_imm(b, word, 3));
}

static nir_def *lower_word_atomic(nir_builder *b, nir_variable *var, nir_intrinsic_instr *intr, nir_def *first);

/* The access, on the words of buffer (set, binding): its value, or NULL
 * for a store. */
/* Which word of the push binding, `push`, word `word` of a descriptor's
 * record is, as wvk_nir_load_meta has it. */
static nir_def *
record_word(nir_builder *b, struct word_buffers *wb, nir_variable *push, uint32_t set, uint32_t binding, uint32_t word)
{
   const uint32_t place = wvk_records_place(wb->meta, set, binding) + word;
   if (wb->meta->vertex)
      return nir_iadd_imm(b, load_word(b, push, false, nir_imm_int(b, WVK_DRIVER_RECORDS / 4)), place);
   return nir_imm_int(b, WVK_META_OFFSET / 4 + place);
}

static nir_def *
lower_word_access(nir_builder *b, struct word_buffers *wb, nir_intrinsic_instr *intr, bool ubo, uint32_t set,
                  uint32_t binding)
{
   /* A buffer merged into its WGPUBuffer's binding: the words of that,
    * from where its record says it is. */
   const int merged = set == WVK_DRIVER_GROUP && binding >= WVK_DRIVER_SLOT_BASE ? -1
                                                                                : merged_slot(wb->key, set, binding);
   /* A merged uniform buffer is read as storage, of words. */
   if (merged >= 0)
      ubo = false;
   nir_variable *var = merged >= 0 ? word_var(b->shader, wb, false, WVK_DRIVER_GROUP, WVK_DRIVER_SLOT_MERGED + merged)
                                   : word_var(b->shader, wb, ubo, set, binding);
   nir_def *base_word = NULL;
   if (merged >= 0) {
      nir_variable *push = word_var(b->shader, wb, false, WVK_DRIVER_GROUP, WVK_DRIVER_SLOT_PUSH);
      base_word = nir_ushr_imm(b, load_word(b, push, false, record_word(b, wb, push, set, binding, WVK_META_BUF_BASE)),
                               2);
   }
   /* The descriptor's range, where accesses are bounded by it: loads past
    * it are zero, and stores and atomics none. The size of a merged one is
    * its record's too. */
   nir_def *range = NULL;
   const bool bounded = nir_intrinsic_has_access(intr) && (nir_intrinsic_access(intr) & ACCESS_IN_BOUNDS);
   if ((((ubo ? wb->robust_ubo : wb->robust_ssbo) && !bounded) ||
        (merged >= 0 && intr->intrinsic == nir_intrinsic_get_ssbo_size)) &&
       wb->meta && (set != WVK_DRIVER_GROUP || binding < WVK_DRIVER_SLOT_BASE)) {
      /* From the push binding's words: this pass makes the words of any
       * load it could make of it. */
      nir_variable *push = word_var(b->shader, wb, false, WVK_DRIVER_GROUP, WVK_DRIVER_SLOT_PUSH);
      range = load_word(b, push, false, record_word(b, wb, push, set, binding, WVK_META_BUF_RANGE));
   }
   if (intr->intrinsic == nir_intrinsic_get_ssbo_size) {
      if (range)
         return range;
      nir_deref_instr *words = nir_build_deref_struct(b, nir_build_deref_var(b, var), 0);
      nir_def *length = nir_deref_buffer_array_length(b, 32, &words->def, .access = ACCESS_NON_WRITEABLE);
      return nir_imul_imm(b, length, 4);
   }

   const int offset_src = intr->intrinsic == nir_intrinsic_store_ssbo ? 2 : 1;
   nir_def *first = nir_ushr_imm(b, intr->src[offset_src].ssa, 2);
   /* Bounds are of the buffer's own words; its merged binding's are after
    * its base. */
   nir_def *own_first = first;
   if (base_word)
      first = nir_iadd(b, first, base_word);

   if (intr->intrinsic == nir_intrinsic_load_ubo || intr->intrinsic == nir_intrinsic_load_ssbo) {
      nir_def *comps[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < intr->def.num_components; ++c) {
         nir_def *at = nir_iadd_imm(b, first, c);
         comps[c] = load_word(b, var, ubo, at);
         if (range)
            comps[c] = nir_bcsel(b, nir_ult(b, nir_ishl_imm(b, nir_iadd_imm(b, own_first, c), 2), range), comps[c],
                                 nir_imm_int(b, 0));
      }
      return nir_vec(b, comps, intr->def.num_components);
   }

   nir_deref_instr *words = nir_build_deref_struct(b, nir_build_deref_var(b, var), 0);
   if (intr->intrinsic == nir_intrinsic_store_ssbo) {
      nir_def *value = intr->src[0].ssa;
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         nir_def *at = nir_iadd_imm(b, first, c);
         if (range)
            nir_push_if(b, nir_ult(b, nir_ishl_imm(b, nir_iadd_imm(b, own_first, c), 2), range));
         nir_store_deref(b, nir_build_deref_array(b, words, at), nir_channel(b, value, c), 0x1);
         if (range)
            nir_pop_if(b, NULL);
      }
      return NULL;
   }

   /* Atomics, on one word; none past the range, which returns zero. */
   if (range) {
      nir_def *zero = nir_imm_int(b, 0);
      nir_push_if(b, nir_ult(b, nir_ishl_imm(b, own_first, 2), range));
      nir_def *result = lower_word_atomic(b, var, intr, first);
      nir_pop_if(b, NULL);
      return nir_if_phi(b, result, zero);
   }
   return lower_word_atomic(b, var, intr, first);
}

/* An atomic on word `first` of a buffer's words. */
static nir_def *
lower_word_atomic(nir_builder *b, nir_variable *var, nir_intrinsic_instr *intr, nir_def *first)
{
   nir_deref_instr *words = nir_build_deref_struct(b, nir_build_deref_var(b, var), 0);
   nir_deref_instr *word = nir_build_deref_array(b, words, first);
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   if (op == nir_atomic_op_imin || op == nir_atomic_op_imax || op == nir_atomic_op_fadd || op == nir_atomic_op_fmin ||
       op == nir_atomic_op_fmax) {
      /* The words are unsigned, and so are WGSL's atomics on them: a
       * signed minimum or maximum is swapped in until nothing came
       * between; and so is a float sum, minimum or maximum, WGSL having
       * no atomics of floats (shaderBufferFloat32AtomicAdd and MinMax,
       * and images' through their buffers of texels). */
      nir_variable *old = nir_local_variable_create(b->impl, glsl_uint_type(), "atomic_old");
      nir_store_var(b, old, nir_deref_atomic(b, 32, &word->def, nir_imm_int(b, 0), .atomic_op = nir_atomic_op_iadd),
                    0x1);
      nir_loop *loop = nir_push_loop(b);
      {
         nir_def *cur = nir_load_var(b, old);
         nir_def *data = intr->src[2].ssa;
         nir_def *want = op == nir_atomic_op_imin   ? nir_imin(b, cur, data)
                         : op == nir_atomic_op_imax ? nir_imax(b, cur, data)
                         : op == nir_atomic_op_fadd ? nir_fadd(b, cur, data)
                         : op == nir_atomic_op_fmin ? nir_fmin(b, cur, data)
                                                    : nir_fmax(b, cur, data);
         nir_def *prev = nir_deref_atomic_swap(b, 32, &word->def, cur, want, .atomic_op = nir_atomic_op_cmpxchg);
         nir_store_var(b, old, prev, 0x1);
         nir_break_if(b, nir_ieq(b, prev, cur));
      }
      nir_pop_loop(b, loop);
      return nir_load_var(b, old);
   }
   if (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap)
      return nir_deref_atomic_swap(b, 32, &word->def, intr->src[2].ssa, intr->src[3].ssa,
                                   .atomic_op = nir_intrinsic_atomic_op(intr));
   return nir_deref_atomic(b, 32, &word->def, intr->src[2].ssa, .atomic_op = nir_intrinsic_atomic_op(intr));
}

static bool
lower_to_words_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct word_buffers *wb = data;
   bool ubo = false, writes = false;
   int index_src;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ubo:
      ubo = true;
      FALLTHROUGH;
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_get_ssbo_size:
      index_src = 0;
      break;
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      index_src = 0;
      writes = true;
      break;
   case nir_intrinsic_store_ssbo:
      index_src = 1;
      writes = true;
      break;
   default:
      return false;
   }
   uint32_t set, binding;
   nir_def *dynamic;
   if (!index_binding(intr->src[index_src], &set, &binding, &dynamic)) {
      /* A variable pointer's: after the rest. */
      wb->untraced = true;
      return false;
   }
   if ((intr->intrinsic == nir_intrinsic_load_ubo || intr->intrinsic == nir_intrinsic_load_ssbo) &&
       intr->def.bit_size != 32) {
      mesa_loge("a %u-bit buffer load", intr->def.bit_size);
      return false;
   }
   if (intr->intrinsic == nir_intrinsic_store_ssbo && intr->src[0].ssa->bit_size != 32) {
      mesa_loge("a %u-bit buffer store", intr->src[0].ssa->bit_size);
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);

   if (!dynamic) {
      nir_def *result = lower_word_access(b, wb, intr, ubo, set, binding);
      if (result)
         nir_def_replace(&intr->def, result);
      else
         nir_instr_remove(&intr->instr);
      return true;
   }

   /* An array of buffers, dynamically indexed: each element that can be,
    * reads selected from, writes where the index is. */
   const uint32_t count = slot_elements(wb->info, set, binding);
   nir_def *result = NULL;
   for (uint32_t e = 0; e < count; ++e) {
      nir_def *here = nir_ieq_imm(b, dynamic, e);
      if (writes)
         nir_push_if(b, here);
      nir_def *value = lower_word_access(b, wb, intr, ubo, set, binding + e);
      if (writes) {
         nir_pop_if(b, NULL);
         if (value)
            value = nir_if_phi(b, value, result ? result : nir_undef(b, value->num_components, value->bit_size));
         result = value;
      } else {
         result = result ? nir_bcsel(b, here, value, result) : value;
      }
   }
   if (result)
      nir_def_replace(&intr->def, result);
   else
      nir_instr_remove(&intr->instr);
   return true;
}

/* A buffer a variable pointer may choose: its set, WebGPU binding, and
 * whether uniform. */
struct buffer_candidate {
   uint32_t set, binding;
   bool ubo;
};

static uint32_t
buffer_id(uint32_t set, uint32_t binding)
{
   return set << 16 | binding;
}

/* Variable pointers (variablePointersStorageBuffer): a pointer's buffer
 * chosen by a phi or select, which no access can be told the binding of
 * from where its index came. So every buffer's index says at run time
 * which it is -- set << 16 | binding, the element added to the binding
 * -- and each such access is one on each buffer of its kind the shader
 * has, reads selected from and writes where the index is. */
static bool
lower_variable_buffers(nir_shader *nir, struct word_buffers *wb)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   struct util_dynarray candidates;
   util_dynarray_init(&candidates, NULL);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
            const uint32_t set = nir_intrinsic_desc_set(intr), binding = nir_intrinsic_binding(intr);
            const VkDescriptorType type = (VkDescriptorType)nir_intrinsic_desc_type(intr);
            const bool ubo = type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
                             type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                             type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
            /* Not the driver's own, which no pointer of the shader's is. */
            const bool driver = set == WVK_DRIVER_GROUP && binding >= WVK_DRIVER_SLOT_BASE;
            const uint32_t count = driver ? 0 : slot_elements(wb->info, set, binding);
            for (uint32_t e = 0; e < count; ++e) {
               bool seen = false;
               util_dynarray_foreach(&candidates, struct buffer_candidate, c)
                  seen |= c->set == set && c->binding == binding + e && c->ubo == ubo;
               if (!seen)
                  util_dynarray_append(&candidates, ((struct buffer_candidate){ set, binding + e, ubo }));
            }
            nir_def *id = nir_iadd_imm(&b, intr->src[0].ssa, buffer_id(set, binding));
            nir_def_replace(&intr->def, nir_vec2(&b, id, nir_imm_int(&b, 0)));
         } else if (intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
            nir_def *index = intr->src[0].ssa;
            nir_def_replace(&intr->def, nir_vec2(&b, nir_iadd(&b, nir_channel(&b, index, 0), intr->src[1].ssa),
                                                 nir_channel(&b, index, 1)));
         } else if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
            nir_def_replace(&intr->def, intr->src[0].ssa);
         }
      }
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         bool ubo = false, writes = false;
         int index_src = 0;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_ubo: ubo = true; break;
         case nir_intrinsic_load_ssbo:
         case nir_intrinsic_get_ssbo_size: break;
         case nir_intrinsic_ssbo_atomic:
         case nir_intrinsic_ssbo_atomic_swap: writes = true; break;
         case nir_intrinsic_store_ssbo: index_src = 1; writes = true; break;
         default: continue;
         }
         b.cursor = nir_before_instr(instr);
         nir_def *id = nir_channel(&b, intr->src[index_src].ssa, 0);
         nir_def *result = NULL;
         util_dynarray_foreach(&candidates, struct buffer_candidate, c) {
            if (c->ubo != ubo)
               continue;
            nir_def *here = nir_ieq_imm(&b, id, buffer_id(c->set, c->binding));
            if (writes)
               nir_push_if(&b, here);
            nir_def *value = lower_word_access(&b, wb, intr, ubo, c->set, c->binding);
            if (writes) {
               nir_pop_if(&b, NULL);
               if (value)
                  value = nir_if_phi(&b, value, result ? result : nir_undef(&b, value->num_components, value->bit_size));
               result = value;
            } else {
               result = result ? nir_bcsel(&b, here, value, result) : value;
            }
         }
         if (nir_intrinsic_infos[intr->intrinsic].has_dest && !result)
            result = nir_undef(&b, intr->def.num_components, intr->def.bit_size);
         if (result)
            nir_def_replace(&intr->def, result);
         else
            nir_instr_remove(instr);
      }
   }
   util_dynarray_fini(&candidates);
   return nir_progress(true, impl, nir_metadata_none);
}

/* What is left of the descriptors once every access has its binding: what
 * compares pointers (OpPtrEqual) -- the buffer each is of, as
 * lower_variable_buffers has it, and an offset of zero. */
static bool
leftover_descriptors_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      nir_def *id = nir_iadd_imm(b, nir_u2u32(b, intr->src[0].ssa),
                                 buffer_id(nir_intrinsic_desc_set(intr), nir_intrinsic_binding(intr)));
      nir_def *zero = nir_imm_int(b, 0);
      nir_def *comps[4] = { id, zero, zero, zero };
      nir_def_replace(&intr->def, nir_u2uN(b, nir_vec(b, comps, intr->def.num_components), intr->def.bit_size));
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex: {
      nir_def *index = intr->src[0].ssa;
      nir_def *comps[4];
      for (unsigned c = 0; c < index->num_components; ++c)
         comps[c] = nir_channel(b, index, c);
      comps[0] = nir_iadd(b, comps[0], nir_u2uN(b, intr->src[1].ssa, index->bit_size));
      nir_def_replace(&intr->def, nir_vec(b, comps, index->num_components));
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor:
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   default:
      return false;
   }
}

/* The index operand of loads from one of the driver's buffers. */
static nir_def *
driver_buffer(nir_builder *b, uint32_t binding)
{
   nir_def *index = nir_vulkan_resource_index(b, 2, 32, nir_imm_int(b, 0), .desc_set = WVK_DRIVER_GROUP,
                                              .binding = binding,
                                              .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   nir_def *desc = nir_load_vulkan_descriptor(b, 2, 32, index, .desc_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   return nir_channel(b, desc, 0);
}

/* The depth bounds test, which WebGPU has no depth-stencil state for.
 *
 * It tests the depth the attachment *holds*, not the fragment's, so the
 * fragment shader reads it from a copy of the attachment taken before the
 * draw (wvk_cmd_draw.c) and leaves where it is outside the bounds, which
 * the driver's data has. At the end, as Vulkan's late test is, so that a
 * killed fragment's side effects still happen; at the start for a shader
 * that asks for early fragment tests, which would not have them. */
static bool
lower_depth_bounds(nir_shader *nir)
{
   const bool early = nir->info.fs.early_fragment_tests;
   /* One way out, so that the end is where every invocation gets to. */
   if (!early)
      NIR_PASS(_, nir, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(early ? nir_before_impl(impl) : nir_after_impl(impl));
   nir_variable *tex = nir_variable_create(nir, nir_var_uniform,
                                           glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT),
                                           "wvk_depth_bounds_dst");
   tex->data.descriptor_set = WVK_DRIVER_GROUP;
   tex->data.binding = WVK_DRIVER_SLOT_DEPTH_BOUNDS;
   nir_def *coord = nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_def *held = nir_channel(&b, nir_txf(&b, coord, .texture_deref = nir_build_deref_var(&b, tex),
                                           .lod = nir_imm_int(&b, 0), .dest_type = nir_type_float32), 0);
   nir_def *bounds = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                   nir_imm_int(&b, WVK_DRIVER_DEPTH_BOUNDS), .align_mul = 8,
                                   .access = ACCESS_NON_WRITEABLE);
   nir_def *outside = nir_ior(&b, nir_flt(&b, held, nir_channel(&b, bounds, 0)),
                              nir_flt(&b, nir_channel(&b, bounds, 1), held));
   nir_terminate_if(&b, outside);
   return nir_progress(true, impl, nir_metadata_none);
}

/* BaseVertex, BaseInstance and DrawIndex. The driver's data says which
 * words of the draw binding the first two are -- a direct draw's own
 * values in the push buffer, or the fields of an indirect draw's command
 * where it is -- and says DrawIndex itself. See set_draw_parameters. */
static bool
lower_draw_parameters_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   unsigned c;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      c = 0;
      break;
   case nir_intrinsic_load_base_instance:
      c = 1;
      break;
   case nir_intrinsic_load_draw_id:
      c = 2;
      break;
   default:
      return false;
   }
   /* DrawIndex alone too: the draw's words say it. */
   struct wvk_shader *shader = data;
   shader->uses_draw_parameters = true;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *where = nir_load_ssbo(b, 4, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                                  nir_imm_int(b, WVK_DRIVER_DRAW_OFFSET), .align_mul = 16,
                                  .access = ACCESS_NON_WRITEABLE);
   nir_def *value = nir_channel(b, where, c);
   if (c < 2) {
      value = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_DRAW), nir_ishl_imm(b, value, 2),
                            .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
   }
   nir_def_replace(&intr->def, value);
   return true;
}

/* One channel of a vertex attribute, as its format has it, from the
 * attribute's first byte in the pulled binding. A channel of more than a
 * byte may straddle two words -- at an offset or of a stride its
 * components are not aligned to, or in a buffer bound at one
 * (legacyVertexAttributes) -- and is of the two joined. */
static nir_def *
fetch_channel(nir_builder *b, nir_def *address, const struct util_format_description *desc, unsigned c,
              uint32_t slot)
{
   const struct util_format_channel_description *ch = &desc->channel[c];
   nir_def *bit = nir_iadd_imm(b, nir_ishl_imm(b, address, 3), ch->shift);
   nir_def *at = nir_ishl_imm(b, nir_ushr_imm(b, bit, 5), 2);
   nir_def *word = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_VERTEX + slot), at, .align_mul = 4,
                                 .access = ACCESS_NON_WRITEABLE);
   nir_def *shift = nir_iand_imm(b, bit, 31);
   if (ch->size > 8) {
      nir_def *next = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_VERTEX + slot), nir_iadd_imm(b, at, 4),
                                    .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
      word = nir_bcsel(b, nir_ieq_imm(b, shift, 0), word,
                       nir_ior(b, nir_ushr(b, word, shift), nir_ishl(b, next, nir_isub(b, nir_imm_int(b, 32), shift))));
      shift = nir_imm_int(b, 0);
   }
   const bool is_signed = ch->type == UTIL_FORMAT_TYPE_SIGNED;
   nir_def *bits = ch->size == 32 ? word
                   : is_signed    ? nir_ibitfield_extract(b, word, shift, nir_imm_int(b, ch->size))
                                  : nir_ubitfield_extract(b, word, shift, nir_imm_int(b, ch->size));
   switch (ch->type) {
   case UTIL_FORMAT_TYPE_FLOAT:
      return ch->size == 16 ? nir_channel(b, nir_unpack_half_2x16(b, bits), 0) : bits;
   case UTIL_FORMAT_TYPE_UNSIGNED:
      if (ch->normalized)
         return nir_fdiv_imm(b, nir_u2f32(b, bits), (double)u_uintN_max(ch->size));
      return ch->pure_integer ? bits : nir_u2f32(b, bits);
   case UTIL_FORMAT_TYPE_SIGNED:
      if (ch->normalized)
         return nir_fmax(b, nir_fdiv_imm(b, nir_i2f32(b, bits), (double)u_intN_max(ch->size)),
                         nir_imm_float(b, -1.0f));
      return ch->pure_integer ? bits : nir_i2f32(b, bits);
   default:
      return nir_imm_int(b, 0);
   }
}

/* The vertex a vertex-rate attribute is fetched for, and the instance an
 * instance-rate one. */
static nir_def *
vertex_element(nir_builder *b)
{
   nir_foreach_function_temp_variable(var, b->impl) {
      if (var->name && !strcmp(var->name, WVK_POINT_VERTEX))
         return nir_load_var(b, var);
   }
   return nir_load_vertex_id(b);
}

static nir_def *
instance_element(nir_builder *b)
{
   nir_foreach_function_temp_variable(var, b->impl) {
      if (var->name && !strcmp(var->name, WVK_RUN_INSTANCE))
         return nir_load_var(b, var);
   }
   return nir_load_instance_id(b);
}

/* An attribute's value: Vulkan's element firstInstance + (InstanceIndex -
 * firstInstance) / divisor, or firstInstance for a divisor of 0, from
 * where the draw's range of the buffer starts in the binding. */
static nir_def *
fetch_attribute_wide(nir_builder *b, const struct vk_vertex_input_state *vi, int location, uint32_t slot,
                     unsigned wide_out)
{
   const struct vk_vertex_attribute_state *a = &vi->attributes[location];
   const struct vk_vertex_binding_state *vb = &vi->bindings[a->binding];
   nir_def *element;
   if (vb->input_rate == VK_VERTEX_INPUT_RATE_VERTEX) {
      element = vertex_element(b);
   } else {
      nir_def *first = nir_load_base_instance(b);
      element = first;
      if (vb->divisor)
         element = nir_iadd(b, first, nir_udiv_imm(b, nir_isub(b, instance_element(b), first), vb->divisor));
   }
   /* Where the binding starts, and its stride as the draw has it, which
    * may be dynamic: of the first four, and past them. */
   nir_def *start, *stride;
   if (slot < 4) {
      start = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                            nir_imm_int(b, WVK_DRIVER_PULL_OFFSET + slot * 4), .align_mul = 4,
                            .access = ACCESS_NON_WRITEABLE);
      stride = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                             nir_imm_int(b, WVK_DRIVER_PULL_STRIDES + slot * 4), .align_mul = 4,
                             .access = ACCESS_NON_WRITEABLE);
   } else {
      start = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                            nir_imm_int(b, WVK_DRIVER_PULL_MORE + (slot - 4) * 4), .align_mul = 4,
                            .access = ACCESS_NON_WRITEABLE);
      stride = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_PUSH),
                             nir_imm_int(b, WVK_DRIVER_PULL_MORE + 8 + (slot - 4) * 4), .align_mul = 4,
                             .access = ACCESS_NON_WRITEABLE);
   }
   nir_def *address = nir_iadd(b, start, nir_iadd_imm(b, nir_imul(b, element, stride), a->offset));
   if (wide_out) {
      /* Each 64-bit channel, its two words joined; the last one's missing
       * channels 0, and a fourth 1, as a narrower format's. */
      const struct util_format_description *d = vk_format_description(a->format);
      nir_def *out[4];
      for (unsigned c = 0; c < wide_out; ++c) {
         if (c < d->nr_channels) {
            nir_def *at = nir_iand_imm(b, nir_iadd_imm(b, address, d->channel[c].shift / 8), ~3);
            nir_def *lo = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_VERTEX + slot), at,
                                        .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
            nir_def *hi = nir_load_ssbo(b, 1, 32, driver_buffer(b, WVK_DRIVER_SLOT_VERTEX + slot),
                                        nir_iadd_imm(b, at, 4), .align_mul = 4, .access = ACCESS_NON_WRITEABLE);
            out[c] = nir_pack_64_2x32_split(b, lo, hi);
         } else {
            const bool is_float = d->channel[0].type == UTIL_FORMAT_TYPE_FLOAT;
            out[c] = c == 3 ? (is_float ? nir_imm_double(b, 1.0) : nir_imm_int64(b, 1)) : nir_imm_int64(b, 0);
         }
      }
      return nir_vec(b, out, wide_out);
   }

   const struct util_format_description *desc = vk_format_description(a->format);
   nir_def *channels[4];
   for (unsigned c = 0; c < desc->nr_channels; ++c)
      channels[c] = fetch_channel(b, address, desc, c, slot);
   const bool integer = util_format_is_pure_integer(desc->format);
   nir_def *out[4];
   for (unsigned i = 0; i < 4; ++i) {
      switch (desc->swizzle[i]) {
      case PIPE_SWIZZLE_X:
      case PIPE_SWIZZLE_Y:
      case PIPE_SWIZZLE_Z:
      case PIPE_SWIZZLE_W:
         out[i] = channels[desc->swizzle[i] - PIPE_SWIZZLE_X];
         break;
      case PIPE_SWIZZLE_1:
         out[i] = integer ? nir_imm_int(b, 1) : nir_imm_float(b, 1.0f);
         break;
      default:
         out[i] = nir_imm_int(b, 0);
         break;
      }
   }
   return nir_vec(b, out, 4);
}

static nir_def *
fetch_attribute(nir_builder *b, const struct vk_vertex_input_state *vi, int location, uint32_t slot)
{
   return fetch_attribute_wide(b, vi, location, slot, 0);
}

/* An attribute of 64-bit channels, as `components` 64-bit values. */
static nir_def *
fetch_attribute_64(nir_builder *b, const struct vk_vertex_input_state *vi, int location, uint32_t slot,
                   unsigned components)
{
   return fetch_attribute_wide(b, vi, location, slot, components);
}

static bool
zero_wide_input_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref || intr->def.bit_size != 64 ||
       !nir_deref_mode_is(nir_src_as_deref(intr->src[0]), nir_var_shader_in))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_imm_zero(b, intr->def.num_components, 64));
   return true;
}

static bool
pull_divided_attributes(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
                        struct wvk_shader *shader)
{
   const struct vk_vertex_input_state *vi = state ? state->vi : NULL;
   if (nir->info.stage != MESA_SHADER_VERTEX)
      return false;
   /* Compiled apart, the vertex input unknown: 64-bit attributes, which
    * WebGPU has no formats of, read zero, and a draw pulls them in a
    * variant (pull_key) -- WGSL has no 64-bit inputs to leave them. */
   if (!vi) {
      if (!nir_shader_intrinsics_pass(nir, zero_wide_input_instr, nir_metadata_control_flow, NULL))
         return false;
      nir_remove_dead_derefs(nir);
      nir_remove_dead_variables(nir, nir_var_shader_in, NULL);
      return true;
   }
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_deref)
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            if (!nir_deref_mode_is(deref, nir_var_shader_in))
               continue;
            /* A location of a matrix or an array is an element of it --
             * two a dvec3 or dvec4 column, which Vulkan counts as GL's
             * vertex inputs do not. */
            nir_variable *var = nir_deref_instr_get_variable(deref);
            int location = var->data.location - VERT_ATTRIB_GENERIC0;
            if (deref->deref_type == nir_deref_type_array && nir_src_is_const(deref->arr.index))
               location += nir_src_as_uint(deref->arr.index) * glsl_count_attribute_slots(deref->type, false);
            else if (deref->deref_type != nir_deref_type_var)
               continue;
            /* One the draw has no attribute at (vertexAttributeRobustness):
             * (0, 0, 0, 1), as a format's missing components are. */
            if (location >= 0 && location < MESA_VK_MAX_VERTEX_ATTRIBUTES &&
                !(vi->attributes_valid & BITFIELD_BIT(location))) {
               b.cursor = nir_before_instr(instr);
               const unsigned bits = intr->def.bit_size;
               const bool is_float = glsl_base_type_is_float(glsl_get_base_type(glsl_without_array(deref->type)));
               nir_def *zero = nir_imm_zero(&b, 1, bits);
               nir_def *one = is_float ? nir_imm_floatN_t(&b, 1.0, bits) : nir_imm_intN_t(&b, 1, bits);
               nir_def *c[4] = { zero, zero, zero, one };
               nir_def_replace(&intr->def, nir_vec(&b, c, intr->def.num_components));
               progress = true;
               continue;
            }
                     if (!pulls(shader, vi, location, shader->key.points || shader->key.runs || shader->key.lines))
               continue;
            const bool wide = vk_format_description(vi->attributes[location].format)->channel[0].size == 64;
            if ((glsl_get_bit_size(deref->type) == 64) != wide) {
               mesa_logw_once("an attribute of 64-bit %s read as %u-bit", wide ? "channels" : "values",
                              glsl_get_bit_size(deref->type));
               continue;
            }
            const uint32_t binding = vi->attributes[location].binding;
            uint32_t slot = 0;
            while (slot < shader->pulled_count && shader->pulled_bindings[slot] != binding)
               ++slot;
            if (slot == WVK_MAX_PULLED_BINDINGS) {
               mesa_logw_once("more than %u vertex bindings with divisors", WVK_MAX_PULLED_BINDINGS);
               continue;
            }
            if (slot == shader->pulled_count)
               shader->pulled_bindings[shader->pulled_count++] = binding;
            b.cursor = nir_before_instr(instr);
            if (wide) {
               nir_def_replace(&intr->def, fetch_attribute_64(&b, vi, location, slot, intr->def.num_components));
               progress = true;
               continue;
            }
            nir_def *value = nir_trim_vector(&b, fetch_attribute(&b, vi, location, slot), intr->def.num_components);
            /* A 16-bit input, of the 32-bit value. */
            if (intr->def.bit_size != 32) {
               const enum glsl_base_type base = glsl_get_base_type(deref->type);
               value = base == GLSL_TYPE_FLOAT16 ? nir_f2fN(&b, value, intr->def.bit_size)
                                                 : nir_u2uN(&b, value, intr->def.bit_size);
            }
            nir_def_replace(&intr->def, value);
            progress = true;
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
   if (progress) {
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_in, NULL);
   }
   return progress;
}

/* The viewport transform from the driver's data: a vertex shader's
 * position is scaled and moved to where Vulkan's viewport would have put
 * it, WebGPU's being kept inside the attachments. See set_viewport_scissor.
 * And of the one rasterized, y negated -- Vulkan's being down, WebGPU's up
 * -- but for a viewport of negative height, which flips it back, as the
 * driver's data says: one shader for both, not one compiled for each.
 *
 * Of the position as the shader leaves it, once, at its end: not at each
 * store, which a shader that stores it, reads it back and stores it again
 * -- a mesh shader's draw's, putting culled primitives out of sight --
 * had transformed twice, and flipped back. */
static bool
lower_viewport_transform(nir_shader *nir, bool rasterized)
{
   if (nir->info.stage != MESA_SHADER_VERTEX)
      return false;
   nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_POS);
   if (!var || glsl_get_components(var->type) != 4)
      return false;
   NIR_PASS(_, nir, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   /* The shader's position is a variable of its own, which what it stores
    * and loads of it are of; the output is stored once, at the end, of
    * that, transformed. What makes outputs records of a stage run as
    * compute after this sees that one store, and no load of an output. */
   /* None, of a stage run as compute whose outputs are its records by now:
    * nothing to do, and no store to make its output live again. */
   nir_variable *temp = NULL;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->deref_type == nir_deref_type_var) {
            if (deref->var == var) {
               if (!temp)
                  temp = nir_local_variable_create(impl, var->type, "wvk_position");
               deref->var = temp;
               deref->modes = nir_var_function_temp;
            }
         } else if (temp && deref->deref_type != nir_deref_type_cast &&
                    nir_deref_instr_get_variable(deref) == temp) {
            deref->modes = nir_var_function_temp;
         }
      }
   }
   if (!temp)
      return nir_progress(true, impl, nir_metadata_none);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *t = nir_load_ssbo(&b, 4, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                              nir_imm_int(&b, WVK_DRIVER_DATA_OFFSET), .align_mul = 16,
                              .access = ACCESS_NON_WRITEABLE);
   nir_def *pos = nir_load_var(&b, temp);
   nir_def *w = nir_channel(&b, pos, 3);
   nir_def *x = nir_ffma(&b, nir_channel(&b, pos, 0), nir_channel(&b, t, 0),
                         nir_fmul(&b, w, nir_channel(&b, t, 1)));
   nir_def *y = nir_ffma(&b, nir_channel(&b, pos, 1), nir_channel(&b, t, 2),
                         nir_fmul(&b, w, nir_channel(&b, t, 3)));
   if (rasterized) {
      nir_def *unflipped = nir_load_ssbo(&b, 1, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                                         nir_imm_int(&b, WVK_DRIVER_UNFLIPPED), .align_mul = 4,
                                         .access = ACCESS_NON_WRITEABLE);
      y = nir_bcsel(&b, nir_ine_imm(&b, unflipped, 0), y, nir_fneg(&b, y));
   }
   /* Depth: w - z where Vulkan's range is inverted, which WebGPU's
    * cannot be. */
   nir_def *d = nir_load_ssbo(&b, 2, 32, driver_buffer(&b, WVK_DRIVER_SLOT_PUSH),
                              nir_imm_int(&b, WVK_DRIVER_DEPTH_OFFSET), .align_mul = 16,
                              .access = ACCESS_NON_WRITEABLE);
   nir_def *z = nir_ffma(&b, nir_channel(&b, pos, 2), nir_channel(&b, d, 0),
                         nir_fmul(&b, w, nir_channel(&b, d, 1)));
   nir_store_var(&b, var, nir_vec4(&b, x, y, z, w), 0xf);
   return nir_progress(true, impl, nir_metadata_none);
}

static bool
lower_buffers_to_words(nir_shader *nir, const struct vk_shader_compile_info *info,
                       const struct vk_graphics_pipeline_state *state, struct wvk_shader *shader,
                       void *mem_ctx)
{
   const struct vk_pipeline_robustness_state *rs = info->robustness;
   struct word_buffers wb = {
      .vars = _mesa_pointer_hash_table_create(mem_ctx),
      .info = info,
      .key = &shader->key,
      .ubo_sizes = _mesa_pointer_hash_table_create(mem_ctx),
      .meta = &shader->records,
      .robust_ubo = rs && (rs->uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2 ||
                           rs->null_uniform_buffer_descriptor),
      .robust_ssbo = rs && (rs->storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2 ||
                            rs->null_storage_buffer_descriptor),
   };
   NIR_PASS(_, nir, push_constants_to_descriptor);
   /* How big each uniform block is, before its variable goes. */
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo) {
      void *k = (void *)(uintptr_t)(((uintptr_t)var->data.descriptor_set << 16 | var->data.binding) + 1);
      const uint32_t bytes = glsl_get_explicit_size(glsl_without_array(var->type), false);
      _mesa_hash_table_insert(wb.ubo_sizes, k, (void *)(uintptr_t)bytes);
   }
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, wvk_nir_lower_atomic64);
   /* What runs as compute is not rasterized itself: what is after it is. */
   NIR_PASS(_, nir, lower_viewport_transform,
            !shader->key.runs && shader->key.geometry != 1 && shader->key.tess != 1);
   /* Before the draw parameters: pulling reads BaseInstance. */
   NIR_PASS(_, nir, pull_divided_attributes, state, shader);
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_draw_parameters_instr, nir_metadata_control_flow,
               shader);
   }
   /* Stores of less than a word, atomics on the bits of it: others may
    * store to the rest of the word. */
   const nir_lower_mem_access_bit_sizes_options sizes = {
      .callback = word_access,
      .modes = nir_var_mem_ubo | nir_var_mem_ssbo,
      .may_lower_unaligned_stores_to_atomics = true,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &sizes);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   /* vtn's variables go; the words take their place. */
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_mem_ubo | nir_var_mem_ssbo)
      exec_node_remove(&var->node);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_to_words_instr, nir_metadata_none, &wb);
   if (wb.untraced)
      NIR_PASS(_, nir, lower_variable_buffers, &wb);
   /* Every access has its binding now; what is left of the descriptors is
    * which buffer, and their offset part, which is zero. */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, leftover_descriptors_instr, nir_metadata_control_flow, NULL);
   optimize(nir);
   return true;
}

/* 1D images are 2D textures one texel high, as 1D images are here: the
 * variable, the intrinsics' dimension, a y of 0 in coordinates, and sizes
 * without the height again. */
static bool
lower_1d_image_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_levels:
      break;
   default:
      return false;
   }
   if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_1D)
      return false;
   const bool array = nir_intrinsic_image_array(intr);
   nir_intrinsic_set_image_dim(intr, GLSL_SAMPLER_DIM_2D);

   if (intr->intrinsic == nir_intrinsic_image_deref_size) {
      b->cursor = nir_after_instr(&intr->instr);
      intr->def.num_components = array ? 3 : 2;
      intr->num_components = intr->def.num_components;
      nir_def *size = array ? nir_vec2(b, nir_channel(b, &intr->def, 0), nir_channel(b, &intr->def, 2))
                            : nir_channel(b, &intr->def, 0);
      nir_def_rewrite_uses_after(&intr->def, size);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_image_deref_samples ||
       intr->intrinsic == nir_intrinsic_image_deref_levels)
      return true;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *coord = intr->src[1].ssa;
   nir_def *zero = nir_imm_zero(b, 1, coord->bit_size);
   nir_def *xy[4] = {
      nir_channel(b, coord, 0), zero, array ? nir_channel(b, coord, 1) : zero, zero,
   };
   nir_src_rewrite(&intr->src[1], nir_vec(b, xy, coord->num_components));
   return true;
}

/* WGSL has no multisampled arrays, and multisampled images are one layer
 * here: the array goes from the texture, and the layer from its fetches. */
static bool
lower_ms_array_instr(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;
   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_MS || !tex->is_array)
      return false;
   const int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   b->cursor = nir_before_instr(instr);
   if (coord_idx >= 0 && tex->op != nir_texop_txs && tex->op != nir_texop_texture_samples)
      nir_src_rewrite(&tex->src[coord_idx].src, nir_trim_vector(b, tex->src[coord_idx].src.ssa, 2));
   tex->is_array = false;
   if (tex->op == nir_texop_txs) {
      /* The size: the layers are one. */
      b->cursor = nir_after_instr(instr);
      tex->def.num_components = 2;
      nir_def *size = nir_vec3(b, nir_channel(b, &tex->def, 0), nir_channel(b, &tex->def, 1), nir_imm_int(b, 1));
      nir_def_rewrite_uses_after(&tex->def, size);
   } else {
      tex->coord_components = 2;
   }
   return true;
}

static bool
lower_ms_arrays(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform) {
      const struct glsl_type *bare = glsl_without_array(var->type);
      if (!glsl_type_is_texture(bare) || glsl_get_sampler_dim(bare) != GLSL_SAMPLER_DIM_MS ||
          !glsl_sampler_type_is_array(bare))
         continue;
      var->type = glsl_type_wrap_in_arrays(
         glsl_texture_type(GLSL_SAMPLER_DIM_MS, false, glsl_get_sampler_result_type(bare)), var->type);
      progress = true;
   }
   if (!progress)
      return false;
   nir_fixup_deref_types(nir);
   return nir_shader_instructions_pass(nir, lower_ms_array_instr, nir_metadata_control_flow, NULL);
}

/* Demote is WGSL's discard already; Tint reads only OpKill for it. */
static bool
demote_to_terminate_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_demote)
      intr->intrinsic = nir_intrinsic_terminate;
   else if (intr->intrinsic == nir_intrinsic_demote_if)
      intr->intrinsic = nir_intrinsic_terminate_if;
   else
      return false;
   return true;
}

/* Structs among a stage's varyings -- GLSL's interface blocks, and arrays
 * of them -- as a variable for each member of each element: WGSL has no
 * structs there, and the SPIR-V emitter gives them offsets Tint refuses.
 * Each leaf takes the location and interpolation its member has. */
struct io_leaf {
   nir_variable *var;
   /* Which element of each array, and which member of each struct, from
    * the variable down to the leaf. */
   uint8_t path[8];
   uint8_t depth;
};

struct io_split {
   nir_variable *var;
   struct util_dynarray leaves;
   /* Indexed by a variable somewhere, and so left whole. */
   bool failed;
};

/* The leaves of `type`, at `location`: `offset` is how many locations
 * the arrays around it have moved it, for the members of the variable's
 * own struct, whose locations vtn resolved (nir_variable::members). */
static void
flatten_io_type(nir_shader *nir, struct io_split *split, const struct glsl_type *type, int location,
                unsigned offset, const struct nir_variable_data *data, bool top, uint8_t *path, uint8_t depth)
{
   const bool struct_below = glsl_type_is_struct_or_ifc(glsl_without_array(type));
   if (!struct_below || depth == ARRAY_SIZE(((struct io_leaf *)0)->path)) {
      nir_variable *var = nir_variable_clone(split->var, nir);
      var->type = type;
      var->members = NULL;
      var->num_members = 0;
      var->data.location = location;
      var->data.location_frac = 0;
      if (data) {
         var->data.location_frac = data->location_frac;
         var->data.interpolation = data->interpolation;
         var->data.centroid = data->centroid;
         var->data.sample = data->sample;
      }
      var->name = ralloc_asprintf(nir, "%s_%u", split->var->name ? split->var->name : "io",
                                  (unsigned)util_dynarray_num_elements(&split->leaves, struct io_leaf));
      nir_shader_add_variable(nir, var);
      struct io_leaf leaf = { .var = var, .depth = depth };
      memcpy(leaf.path, path, depth);
      util_dynarray_append(&split->leaves, leaf);
      return;
   }
   if (glsl_type_is_array(type)) {
      const struct glsl_type *elem = glsl_get_array_element(type);
      const unsigned slots = glsl_count_vec4_slots(elem, false, false);
      for (unsigned e = 0; e < glsl_get_length(type); ++e) {
         path[depth] = e;
         flatten_io_type(nir, split, elem, location + e * slots, offset + e * slots, data, top, path, depth + 1);
      }
      return;
   }
   int at = location;
   for (unsigned m = 0; m < glsl_get_length(type); ++m) {
      const struct glsl_type *member = glsl_get_struct_field(type, m);
      const struct nir_variable_data *member_data = data;
      if (top && split->var->members) {
         /* A member of the block is where vtn says, in each element. */
         member_data = &split->var->members[m];
         at = split->var->members[m].location + offset;
      }
      path[depth] = m;
      flatten_io_type(nir, split, member, at, offset, member_data, false, path, depth + 1);
      at += glsl_count_vec4_slots(member, false, false);
   }
}

static bool
split_io_structs(nir_shader *nir)
{
   nir_variable_mode mode;
   if (nir->info.stage == MESA_SHADER_VERTEX)
      mode = nir_var_shader_out;
   else if (nir->info.stage == MESA_SHADER_FRAGMENT)
      mode = nir_var_shader_in;
   else
      return false;

   struct util_dynarray splits = UTIL_DYNARRAY_INIT;
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (!glsl_type_is_struct_or_ifc(glsl_without_array(var->type)))
         continue;
      const int location = var->members ? var->members[0].location : var->data.location;
      if (location < VARYING_SLOT_VAR0)
         continue;
      struct io_split split = { .var = var, .leaves = UTIL_DYNARRAY_INIT };
      util_dynarray_append(&splits, split);
   }
   if (!splits.size)
      return false;
   util_dynarray_foreach(&splits, struct io_split, split) {
      uint8_t path[8];
      flatten_io_type(nir, split, split->var->type, split->var->data.location, 0, &split->var->data, true, path, 0);
   }

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_infos[intr->intrinsic].num_srcs || !nir_src_as_deref(intr->src[0]))
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            nir_variable *root = nir_deref_instr_get_variable(deref);
            struct io_split *split = NULL;
            util_dynarray_foreach(&splits, struct io_split, s) {
               if (s->var == root)
                  split = s;
            }
            if (!split)
               continue;
            nir_deref_path p;
            nir_deref_path_init(&p, deref, NULL);
            /* The leaf: struct members and array elements down to it, which
             * have to be constant. */
            uint8_t path[8];
            unsigned depth = 0, i = 1;
            for (; p.path[i]; ++i) {
               const struct glsl_type *parent = p.path[i - 1]->type;
               if (!glsl_type_is_struct_or_ifc(glsl_without_array(parent)) || depth == ARRAY_SIZE(path))
                  break;
               nir_deref_instr *d = p.path[i];
               if (d->deref_type == nir_deref_type_struct) {
                  path[depth++] = d->strct.index;
               } else if (d->deref_type == nir_deref_type_array && nir_src_is_const(d->arr.index)) {
                  path[depth++] = nir_src_as_uint(d->arr.index);
               } else {
                  split->failed = true;
                  break;
               }
            }
            struct io_leaf *leaf = NULL;
            util_dynarray_foreach(&split->leaves, struct io_leaf, l) {
               if (l->depth == depth && !memcmp(l->path, path, depth))
                  leaf = l;
            }
            if (!leaf) {
               nir_deref_path_finish(&p);
               split->failed = true;
               continue;
            }
            /* The rest of the chain, on the leaf. */
            b.cursor = nir_before_instr(instr);
            nir_deref_instr *d = nir_build_deref_var(&b, leaf->var);
            for (; p.path[i]; ++i)
               d = nir_build_deref_follower(&b, d, p.path[i]);
            nir_deref_path_finish(&p);
            nir_src_rewrite(&intr->src[0], &d->def);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   util_dynarray_foreach(&splits, struct io_split, split) {
      if (split->failed)
         mesa_logw_once("a varying struct indexed by a variable");
      else
         exec_node_remove(&split->var->node);
      util_dynarray_fini(&split->leaves);
   }
   util_dynarray_fini(&splits);
   NIR_PASS(_, nir, nir_opt_dce);
   return true;
}

/* Vectors of fewer than four components among a stage's outputs or
 * inputs, as vec4s. A fragment output of fewer than its attachment has,
 * which Vulkan leaves undefined, WebGPU refuses; and so does a vertex
 * output of more components than the fragment input at its location,
 * which Vulkan allows: every user varying is a vec4 on either side. A
 * location shared among components of several variables stays. */
static bool
pad_io_var(nir_shader *nir, nir_variable *var, unsigned size)
{
   const struct glsl_type *old = glsl_without_array(var->type);
   /* Nor a framebuffer fetch's, which is its attachment's components
    * (wvk_nir_fetch.c). */
   if (!glsl_type_is_vector_or_scalar(old) || glsl_get_vector_elements(old) == size ||
       glsl_get_bit_size(old) != 32 || var->data.location_frac ||
       (var->data.mode == nir_var_shader_in && var->data.fb_fetch_output))
      return false;
   nir_foreach_variable_with_modes(other, nir, var->data.mode) {
      if (other != var && other->data.location == var->data.location)
         return false;
   }
   /* Of every array level it has. */
   var->type = glsl_type_wrap_in_arrays(glsl_vector_type(glsl_get_base_type(old), size), var->type);
   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            const bool load = intr->intrinsic == nir_intrinsic_load_deref ||
                              intr->intrinsic == nir_intrinsic_interp_deref_at_centroid ||
                              intr->intrinsic == nir_intrinsic_interp_deref_at_sample ||
                              intr->intrinsic == nir_intrinsic_interp_deref_at_offset;
            if ((intr->intrinsic != nir_intrinsic_store_deref && !load) ||
                nir_intrinsic_get_var(intr, 0) != var ||
                !glsl_type_is_vector_or_scalar(nir_src_as_deref(intr->src[0])->type))
               continue;
            if (load) {
               /* What was read: the components it had, zero past those
                * there are. */
               const unsigned n = intr->def.num_components;
               b.cursor = nir_after_instr(instr);
               intr->num_components = size;
               intr->def.num_components = size;
               nir_def *read = n <= size ? nir_trim_vector(&b, &intr->def, n) : nir_pad_vector_imm_int(&b, &intr->def, 0, n);
               nir_def_rewrite_uses_after(&intr->def, read);
               continue;
            }
            /* What is written: the components it wrote, the rest zero. */
            b.cursor = nir_before_instr(instr);
            nir_def *value = intr->src[1].ssa;
            nir_def *comps[4];
            for (unsigned c = 0; c < size; ++c)
               comps[c] = c < value->num_components ? nir_channel(&b, value, c)
                                                    : nir_imm_zero(&b, 1, value->bit_size);
            nir_src_rewrite(&intr->src[1], nir_vec(&b, comps, size));
            intr->num_components = size;
            nir_intrinsic_set_write_mask(intr, (nir_intrinsic_write_mask(intr) |
                                                (0xf & ~BITFIELD_MASK(value->num_components))) &
                                                  BITFIELD_MASK(size));
         }
      }
   }
   return true;
}

static bool
pad_io_vectors(nir_shader *nir, const uint32_t *fetch_format)
{
   bool progress = false;
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* An attachment's the shader fetches, which Metal has the output
       * of as the input: its format's components (wvk_nir_fetch.c). */
      nir_foreach_shader_out_variable(var, nir) {
         const unsigned rt = var->data.location - FRAG_RESULT_DATA0;
         if (var->data.location >= FRAG_RESULT_DATA0)
            progress |= pad_io_var(nir, var, rt < 8 && fetch_format[rt] ? wvk_nir_fetch_components(fetch_format[rt]) : 4);
      }
   }
   if (nir->info.stage == MESA_SHADER_VERTEX || nir->info.stage == MESA_SHADER_FRAGMENT) {
      const nir_variable_mode mode = nir->info.stage == MESA_SHADER_VERTEX ? nir_var_shader_out : nir_var_shader_in;
      nir_foreach_variable_with_modes(var, nir, mode) {
         if (var->data.location >= VARYING_SLOT_VAR0 && var->data.location <= VARYING_SLOT_VAR31)
            progress |= pad_io_var(nir, var, 4);
      }
   }
   if (progress)
      nir_fixup_deref_types(nir);
   return progress;
}

static bool
lower_1d_images(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_variable_with_modes(var, nir, nir_var_image | nir_var_uniform) {
      const struct glsl_type *bare = glsl_without_array(var->type);
      if (!glsl_type_is_image(bare) || glsl_get_sampler_dim(bare) != GLSL_SAMPLER_DIM_1D)
         continue;
      var->type = glsl_type_wrap_in_arrays(
         glsl_image_type(GLSL_SAMPLER_DIM_2D, glsl_sampler_type_is_array(bare),
                         glsl_get_sampler_result_type(bare)), var->type);
      progress = true;
   }
   if (!progress)
      return false;
   nir_fixup_deref_types(nir);
   return nir_shader_intrinsics_pass(nir, lower_1d_image_instr, nir_metadata_control_flow, NULL);
}

/* The (set, binding) a buffer deref chain starts from: a variable, or
 * vtn's cast of a loaded descriptor. */
static bool
deref_buffer_binding(nir_deref_instr *deref, uint32_t *set, uint32_t *binding)
{
   while (deref) {
      if (deref->deref_type == nir_deref_type_var) {
         *set = deref->var->data.descriptor_set;
         *binding = deref->var->data.binding;
         return true;
      }
      if (deref->deref_type == nir_deref_type_cast) {
         nir_intrinsic_instr *intr = nir_src_as_intrinsic(deref->parent);
         while (intr && intr->intrinsic != nir_intrinsic_vulkan_resource_index)
            intr = nir_intrinsic_infos[intr->intrinsic].num_srcs ? nir_src_as_intrinsic(intr->src[0]) : NULL;
         if (!intr)
            return false;
         *set = nir_intrinsic_desc_set(intr);
         *binding = nir_intrinsic_binding(intr);
         return true;
      }
      deref = nir_deref_instr_parent(deref);
   }
   return false;
}

struct usage {
   /* (group << 16 | binding) of buffers used, and written. */
   struct set *used;
   struct set *written;
   /* Textures sampled (not only fetched or queried), and compared;
    * samplers used for comparisons. */
   struct set *sampled;
   struct set *compared;
   /* Images loaded from, or with atomics: those only stored to are
    * write-only, which more formats are storage of than read-write. */
   struct set *loaded;
};

static void *
key(uint32_t set, uint32_t binding)
{
   return (void *)(uintptr_t)(((uintptr_t)set << 16 | binding) + 1);
}

static void
note_var_deref(struct set *s, nir_src *src)
{
   nir_deref_instr *deref = nir_src_as_deref(*src);
   nir_variable *var = deref ? nir_deref_instr_get_variable(deref) : NULL;
   if (var)
      _mesa_set_add(s, key(var->data.descriptor_set, var->data.binding));
}

static bool
gather_usage_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct usage *u = data;
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      const bool samples = tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                           tex->op == nir_texop_txl || tex->op == nir_texop_txd ||
                           tex->op == nir_texop_tg4 || tex->op == nir_texop_lod;
      for (unsigned i = 0; i < tex->num_srcs; ++i) {
         if (tex->src[i].src_type != nir_tex_src_texture_deref &&
             tex->src[i].src_type != nir_tex_src_sampler_deref)
            continue;
         if (samples)
            note_var_deref(u->sampled, &tex->src[i].src);
         if (tex->is_shadow)
            note_var_deref(u->compared, &tex->src[i].src);
      }
      return false;
   }
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
         _mesa_set_add(u->used, key(nir_intrinsic_desc_set(intr), nir_intrinsic_binding(intr)));
         return false;
      }
      bool writes = false;
      switch (intr->intrinsic) {
      case nir_intrinsic_store_deref:
      case nir_intrinsic_deref_atomic:
      case nir_intrinsic_deref_atomic_swap:
         writes = true;
         break;
      case nir_intrinsic_image_deref_store:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
         /* An image never written is read-only, as Tint takes it. */
         note_var_deref(u->written, &intr->src[0]);
         if (intr->intrinsic != nir_intrinsic_image_deref_store)
            note_var_deref(u->loaded, &intr->src[0]);
         return false;
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_sparse_load:
         note_var_deref(u->loaded, &intr->src[0]);
         return false;
      default:
         break;
      }
      if (writes) {
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         uint32_t set, binding;
         if (deref && nir_deref_mode_is(deref, nir_var_mem_ssbo) &&
             deref_buffer_binding(deref, &set, &binding))
            _mesa_set_add(u->written, key(set, binding));
      }
      return false;
   }
   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      if (deref->deref_type == nir_deref_type_var &&
          (deref->var->data.mode & (nir_var_mem_ubo | nir_var_mem_ssbo)))
         _mesa_set_add(u->used, key(deref->var->data.descriptor_set, deref->var->data.binding));
   }
   return false;
}

static WGPUTextureViewDimension
view_dimension(const struct glsl_type *type)
{
   const bool array = glsl_sampler_type_is_array(type);
   switch (glsl_get_sampler_dim(type)) {
   case GLSL_SAMPLER_DIM_3D:
      return WGPUTextureViewDimension_3D;
   case GLSL_SAMPLER_DIM_CUBE:
      return array ? WGPUTextureViewDimension_CubeArray : WGPUTextureViewDimension_Cube;
   default:
      /* 1D is 2D here, as its images are. */
      return array ? WGPUTextureViewDimension_2DArray : WGPUTextureViewDimension_2D;
   }
}

static WGPUTextureFormat
storage_format(enum pipe_format format)
{
   const struct wvk_format *f = wvk_format_get(vk_format_from_pipe_format(format));
   return f ? f->texture : WGPUTextureFormat_Undefined;
}

/* The bindings the shader uses, for its bind group layouts. Variables it
 * does not use go, so that nothing has to be bound for them. */
static bool
reflect_bindings(nir_shader *nir, const struct vk_shader_compile_info *info,
                 struct wvk_shader *shader, void *mem_ctx)
{
   struct usage u = {
      .used = _mesa_pointer_set_create(mem_ctx),
      .written = _mesa_pointer_set_create(mem_ctx),
      .loaded = _mesa_pointer_set_create(mem_ctx),
      .sampled = _mesa_pointer_set_create(mem_ctx),
      .compared = _mesa_pointer_set_create(mem_ctx),
   };
   nir_shader_instructions_pass(nir, gather_usage_instr, nir_metadata_all, &u);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_uniform | nir_var_image, NULL);

   uint32_t count = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_uniform | nir_var_image)
      ++count;
   struct wvk_shader_binding *bindings = calloc(MAX2(count, 1), sizeof(*bindings));
   if (!bindings)
      return false;

   count = 0;
   nir_foreach_variable_with_modes_safe(var, nir, nir_var_mem_ubo | nir_var_mem_ssbo | nir_var_uniform | nir_var_image) {
      void *k = key(var->data.descriptor_set, var->data.binding);
      struct wvk_shader_binding *sb = &bindings[count];
      *sb = (struct wvk_shader_binding){
         .group = var->data.descriptor_set,
         .binding = var->data.binding,
      };
      const struct glsl_type *type = glsl_without_array(var->type);
      if (var->data.mode & (nir_var_mem_ubo | nir_var_mem_ssbo)) {
         if (!_mesa_set_search(u.used, k)) {
            exec_node_remove(&var->node);
            continue;
         }
         if (var->data.mode == nir_var_mem_ubo) {
            sb->kind = WVK_BINDING_UNIFORM;
            sb->min_size = glsl_get_explicit_size(type, false);
         } else if (_mesa_set_search(u.written, k)) {
            sb->kind = WVK_BINDING_STORAGE;
         } else {
            /* Read-only, which a vertex shader's storage has to be. */
            var->data.access |= ACCESS_NON_WRITEABLE;
            sb->kind = WVK_BINDING_STORAGE_READ;
         }
         if (var->data.descriptor_set == WVK_DRIVER_GROUP && var->data.binding >= WVK_DRIVER_SLOT_BASE) {
            /* A merged binding is all of a WGPUBuffer, bound at the draw. */
            sb->dynamic = var->data.binding < WVK_DRIVER_SLOT_MERGED ||
                          var->data.binding >= WVK_DRIVER_SLOT_MERGED + WVK_MAX_MERGED_BUFFERS;
            shader->uses_push_constants |= var->data.binding == WVK_DRIVER_SLOT_PUSH;
            shader->uses_draw_parameters |= var->data.binding == WVK_DRIVER_SLOT_DRAW;
         } else {
            /* The set layout's binding this slot came from. */
            const struct wvk_descriptor_set_layout *layout =
               var->data.descriptor_set < info->set_layout_count && info->set_layouts[var->data.descriptor_set]
                  ? container_of(info->set_layouts[var->data.descriptor_set],
                                 struct wvk_descriptor_set_layout, vk)
                  : NULL;
            if (layout && var->data.binding < layout->slot_count) {
               const struct wvk_descriptor_slot *slot = &layout->slots[var->data.binding];
               sb->dynamic = wvk_descriptor_type_is_dynamic(layout->bindings[slot->binding].type);
            }
         }
      } else if (glsl_type_is_bare_sampler(type)) {
         sb->kind = glsl_sampler_type_is_shadow(type) || _mesa_set_search(u.compared, k)
                       ? WVK_BINDING_SAMPLER_COMPARE : WVK_BINDING_SAMPLER;
      } else if (glsl_type_is_image(type) &&
                 ((var->data.access & ACCESS_NON_WRITEABLE) || !_mesa_set_search(u.written, k))) {
         /* Read-only, even if not read either: Tint takes no image that
          * is neither. */
         var->data.access |= ACCESS_NON_WRITEABLE;
         var->data.access &= ~ACCESS_NON_READABLE;
         /* Tint makes a read-only storage image a texture it loads from. */
         sb->kind = WVK_BINDING_TEXTURE;
         sb->view_dimension = view_dimension(type);
         sb->multisampled = glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_MS;
         switch (glsl_get_sampler_result_type(type)) {
         case GLSL_TYPE_INT: sb->sample_type = WGPUTextureSampleType_Sint; break;
         case GLSL_TYPE_UINT: sb->sample_type = WGPUTextureSampleType_Uint; break;
         default: sb->sample_type = WGPUTextureSampleType_UnfilterableFloat; break;
         }
      } else if (glsl_type_is_image(type)) {
         sb->kind = WVK_BINDING_STORAGE_TEXTURE;
         sb->view_dimension = view_dimension(type);
         sb->format = storage_format(var->data.image.format);
         if (sb->format == WGPUTextureFormat_Undefined) {
            mesa_loge("a storage image without a format, which WebGPU needs");
            free(bindings);
            return false;
         }
         if (!_mesa_set_search(u.loaded, k))
            var->data.access |= ACCESS_NON_READABLE;
         if (var->data.access & ACCESS_NON_WRITEABLE)
            sb->access = WGPUStorageTextureAccess_ReadOnly;
         else if (var->data.access & ACCESS_NON_READABLE)
            sb->access = WGPUStorageTextureAccess_WriteOnly;
         else
            sb->access = WGPUStorageTextureAccess_ReadWrite;
      } else {
         sb->kind = WVK_BINDING_TEXTURE;
         sb->view_dimension = view_dimension(type);
         sb->multisampled = glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_MS;
         switch (glsl_get_sampler_result_type(type)) {
         case GLSL_TYPE_INT:
            sb->sample_type = WGPUTextureSampleType_Sint;
            break;
         case GLSL_TYPE_UINT:
            sb->sample_type = WGPUTextureSampleType_Uint;
            break;
         default:
            if (_mesa_set_search(u.compared, k))
               sb->sample_type = WGPUTextureSampleType_Depth;
            else if (_mesa_set_search(u.sampled, k) && !sb->multisampled)
               sb->sample_type = WGPUTextureSampleType_Float;
            else
               /* Only fetched: the most any float texture binds as. */
               sb->sample_type = WGPUTextureSampleType_UnfilterableFloat;
            break;
         }
      }
      ++count;
   }
   shader->bindings = bindings;
   shader->binding_count = count;
   return true;
}

/* Whether a float operation is not to be contracted. */
static bool
has_no_contract(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (nir_alu_instr_no_contract(alu) && nir_op_infos[alu->op].output_type == nir_type_float)
               return true;
         }
      }
   }
   return false;
}

static VkResult
make_module(struct wvk_device *dev, const char *wgsl, const char *label, bool strict, WGPUShaderModule *out)
{
   WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
   source.code = wvk_sv(wgsl);
   WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
   desc.nextInChain = &source.chain;
#ifndef __EMSCRIPTEN__
   /* Dawn's, natively: Metal's safe math mode, which contracts nothing. */
   WGPUShaderModuleCompilationOptions options = WGPU_SHADER_MODULE_COMPILATION_OPTIONS_INIT;
   if (strict && wvk_physical_device_has_feature(wvk_device_physical(dev), WGPUFeatureName_ShaderModuleCompilationOptions)) {
      options.strictMath = true;
      source.chain.next = &options.chain;
   }
#endif
   desc.label = wvk_sv(label);
   *out = wgpuDeviceCreateShaderModule(dev->wgpu, &desc);
   return *out ? VK_SUCCESS : vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
}

static const struct vk_shader_ops wvk_shader_ops;

/* What a vertex or fragment shader is compiled from, kept to compile its
 * variants from (wvk_shader_draw_variant): its NIR as compile got it, and
 * copies of the set layouts the compile reads -- of their own, for a
 * shader outlives its layouts, and a cached one comes without them. */
struct wvk_shader_source {
   struct blob nir;
   VkShaderCreateFlagsEXT flags;
   VkShaderStageFlags next_stage_mask;
   /* The pipeline's robustness, which its variants are compiled with. */
   struct vk_pipeline_robustness_state robustness;
   uint32_t set_layout_count;
   struct wvk_descriptor_set_layout *layouts[MESA_VK_MAX_DESCRIPTOR_SETS];
   struct vk_descriptor_set_layout *vk_layouts[MESA_VK_MAX_DESCRIPTOR_SETS];

   simple_mtx_t lock;
   /* struct wvk_shader_key * -> struct wvk_shader * */
   struct hash_table *variants;
   /* Of its serialization, for the device's variants (variant_digest). */
   blake3_hash digest;
   bool digested;
};

/* Variants of any source, by what they are compiled of (variant_digest):
 * pipelines of one shader each -- the CTS makes one a draw -- have
 * sources alike, whose variants are alike. Their serializations, and
 * their ids, which the render pipelines of them are of; the oldest go
 * first. */
#define WVK_VARIANT_CACHE_SIZE 1024
struct wvk_cached_variant {
   blake3_hash digest;
   uint64_t id;
   void *data;
   size_t size;
};

struct wvk_variant_cache {
   simple_mtx_t lock;
   struct hash_table *table; /* digest -> struct wvk_cached_variant */
   struct wvk_cached_variant entries[WVK_VARIANT_CACHE_SIZE];
   uint32_t next;
   /* The bytes of the entries, held to `budget` (WINK_VK_VARIANT_CACHE_BYTES,
    * 32 MiB): each is a shader's WGSL and, of a pipeline's, its source NIR,
    * a hundred kilobytes and more, and a thousand of them were all wasm
    * heap. The oldest go first, as they do at the thousandth. */
   size_t bytes, budget;
};

static uint32_t
digest_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(blake3_hash));
}

static bool
digest_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(blake3_hash));
}

void
wvk_variant_cache_init(struct wvk_device *dev)
{
   struct wvk_variant_cache *c = calloc(1, sizeof(*c));
   if (!c)
      return;
   simple_mtx_init(&c->lock, mtx_plain);
   const char *budget = getenv("WINK_VK_VARIANT_CACHE_BYTES");
   c->budget = budget && *budget ? (size_t)strtoull(budget, NULL, 0) : (size_t)32 << 20;
   c->table = _mesa_hash_table_create(NULL, digest_hash, digest_equal);
   if (!c->table) {
      free(c);
      return;
   }
   dev->variant_cache = c;
}

void
wvk_variant_cache_finish(struct wvk_device *dev)
{
   struct wvk_variant_cache *c = dev->variant_cache;
   if (!c)
      return;
   for (uint32_t i = 0; i < WVK_VARIANT_CACHE_SIZE; ++i)
      free(c->entries[i].data);
   _mesa_hash_table_destroy(c->table, NULL);
   simple_mtx_destroy(&c->lock);
   free(c);
   dev->variant_cache = NULL;
}

static uint32_t
key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct wvk_shader_key));
}

static bool
key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(struct wvk_shader_key));
}

/* A layout as the compile reads it: without the samplers, which it does not. */
static struct wvk_descriptor_set_layout *
layout_alloc(uint32_t binding_count, uint32_t slot_count)
{
   struct wvk_descriptor_set_layout *l =
      calloc(1, sizeof(*l) + binding_count * sizeof(l->bindings[0]));
   if (!l)
      return NULL;
   l->binding_count = binding_count;
   l->slot_count = slot_count;
   l->slots = calloc(MAX2(slot_count, 1), sizeof(*l->slots));
   if (!l->slots) {
      free(l);
      return NULL;
   }
   return l;
}

static struct wvk_descriptor_set_layout *
layout_copy(const struct wvk_descriptor_set_layout *from)
{
   struct wvk_descriptor_set_layout *l = layout_alloc(from->binding_count, from->slot_count);
   if (!l)
      return NULL;
   l->descriptor_count = from->descriptor_count;
   l->dynamic_count = from->dynamic_count;
   l->inline_size = from->inline_size;
   memcpy(l->bindings, from->bindings, from->binding_count * sizeof(l->bindings[0]));
   for (uint32_t i = 0; i < from->binding_count; ++i)
      l->bindings[i].immutable_samplers = NULL;
   memcpy(l->slots, from->slots, from->slot_count * sizeof(l->slots[0]));
   return l;
}

static void
source_destroy(struct wvk_device *dev, struct wvk_shader_source *src)
{
   if (src->variants) {
      hash_table_foreach(src->variants, he) {
         struct wvk_shader *variant = he->data;
         if (variant)
            variant->vk.ops->destroy(&dev->vk, &variant->vk, NULL);
      }
      _mesa_hash_table_destroy(src->variants, NULL);
   }
   for (uint32_t g = 0; g < ARRAY_SIZE(src->layouts); ++g) {
      if (src->layouts[g]) {
         free(src->layouts[g]->slots);
         free(src->layouts[g]);
      }
   }
   blob_finish(&src->nir);
   simple_mtx_destroy(&src->lock);
   free(src);
}

static struct wvk_shader_source *
source_alloc(void)
{
   struct wvk_shader_source *src = calloc(1, sizeof(*src));
   if (!src)
      return NULL;
   blob_init(&src->nir);
   simple_mtx_init(&src->lock, mtx_plain);
   src->variants = _mesa_hash_table_create(NULL, key_hash, key_equal);
   if (!src->variants) {
      blob_finish(&src->nir);
      simple_mtx_destroy(&src->lock);
      free(src);
      return NULL;
   }
   return src;
}

/* The source of what compile is about to compile, before it changes it. */
static struct wvk_shader_source *
source_create(const struct vk_shader_compile_info *info)
{
   struct wvk_shader_source *src = source_alloc();
   if (!src)
      return NULL;
   nir_serialize(&src->nir, info->nir, false);
   src->flags = info->flags;
   src->next_stage_mask = info->next_stage_mask;
   if (info->robustness)
      src->robustness = *info->robustness;
   src->set_layout_count = MIN2(info->set_layout_count, ARRAY_SIZE(src->layouts));
   bool ok = !src->nir.out_of_memory;
   for (uint32_t g = 0; ok && g < src->set_layout_count; ++g) {
      if (!info->set_layouts[g])
         continue;
      src->layouts[g] = layout_copy(container_of(info->set_layouts[g], struct wvk_descriptor_set_layout, vk));
      ok = src->layouts[g] != NULL;
      if (ok)
         src->vk_layouts[g] = &src->layouts[g]->vk;
   }
   if (!ok) {
      src->set_layout_count = 0;
      source_destroy(NULL, src);
      return NULL;
   }
   return src;
}

static void
source_serialize(const struct wvk_shader_source *src, struct blob *blob)
{
   blob_write_uint32(blob, src->nir.size);
   blob_write_bytes(blob, src->nir.data, src->nir.size);
   blob_write_uint32(blob, src->flags);
   blob_write_uint32(blob, src->next_stage_mask);
   blob_write_bytes(blob, &src->robustness, sizeof(src->robustness));
   blob_write_uint32(blob, src->set_layout_count);
   for (uint32_t g = 0; g < src->set_layout_count; ++g) {
      const struct wvk_descriptor_set_layout *l = src->layouts[g];
      blob_write_uint8(blob, l != NULL);
      if (!l)
         continue;
      blob_write_uint32(blob, l->binding_count);
      blob_write_uint32(blob, l->slot_count);
      blob_write_uint32(blob, l->descriptor_count);
      blob_write_uint32(blob, l->dynamic_count);
      blob_write_uint32(blob, l->inline_size);
      for (uint32_t i = 0; i < l->binding_count; ++i) {
         const struct wvk_descriptor_set_binding_layout *b = &l->bindings[i];
         const uint32_t words[] = { b->type, b->count, b->stages, b->descriptor_index, b->dynamic_index,
                                    b->slot, b->inline_offset, b->inline_size, b->planes,
                                    b->plane_descriptor_index };
         blob_write_bytes(blob, words, sizeof(words));
      }
      for (uint32_t i = 0; i < l->slot_count; ++i) {
         blob_write_uint32(blob, l->slots[i].binding);
         blob_write_uint32(blob, l->slots[i].element);
         blob_write_uint8(blob, l->slots[i].sampler);
         blob_write_uint8(blob, l->slots[i].plane);
      }
   }
}

static struct wvk_shader_source *
source_deserialize(struct blob_reader *blob)
{
   struct wvk_shader_source *src = source_alloc();
   if (!src)
      return NULL;
   const uint32_t nir_size = blob_read_uint32(blob);
   const void *nir = blob_read_bytes(blob, nir_size);
   if (nir)
      blob_write_bytes(&src->nir, nir, nir_size);
   src->flags = blob_read_uint32(blob);
   src->next_stage_mask = blob_read_uint32(blob);
   blob_copy_bytes(blob, &src->robustness, sizeof(src->robustness));
   /* Read once: MIN2 would read it twice. */
   const uint32_t set_layout_count = blob_read_uint32(blob);
   src->set_layout_count = MIN2(set_layout_count, ARRAY_SIZE(src->layouts));
   for (uint32_t g = 0; !blob->overrun && g < src->set_layout_count; ++g) {
      if (!blob_read_uint8(blob))
         continue;
      const uint32_t binding_count = blob_read_uint32(blob);
      const uint32_t slot_count = blob_read_uint32(blob);
         if (blob->overrun || binding_count > WVK_MAX_SET_SLOTS || slot_count > WVK_MAX_SET_SLOTS)
         break;
      struct wvk_descriptor_set_layout *l = layout_alloc(binding_count, slot_count);
      if (!l)
         break;
      src->layouts[g] = l;
      src->vk_layouts[g] = &l->vk;
      l->descriptor_count = blob_read_uint32(blob);
      l->dynamic_count = blob_read_uint32(blob);
      l->inline_size = blob_read_uint32(blob);
      for (uint32_t i = 0; i < binding_count; ++i) {
         uint32_t words[10];
         blob_copy_bytes(blob, words, sizeof(words));
         l->bindings[i] = (struct wvk_descriptor_set_binding_layout){
            .type = words[0], .count = words[1], .stages = words[2], .descriptor_index = words[3],
            .dynamic_index = words[4], .slot = words[5], .inline_offset = words[6], .inline_size = words[7],
            .planes = words[8], .plane_descriptor_index = words[9],
         };
      }
      for (uint32_t i = 0; i < slot_count; ++i) {
         l->slots[i].binding = blob_read_uint32(blob);
         l->slots[i].element = blob_read_uint32(blob);
         l->slots[i].sampler = blob_read_uint8(blob);
         l->slots[i].plane = blob_read_uint8(blob);
      }
   }
   if (blob->overrun || !nir || src->nir.out_of_memory) {
      source_destroy(NULL, src);
      return NULL;
   }
   return src;
}

/* A live shader of `id` more (delta 1) or fewer (-1), or neither (0).
 * Returns how many are left. */
static uint32_t
shader_id_live(struct wvk_device *dev, uint64_t id, int delta)
{
   if (!dev->live_shader_ids || !id)
      return 0;
   simple_mtx_lock(&dev->cache_lock);
   const uint32_t was = (uint32_t)(uintptr_t)_mesa_hash_table_u64_search(dev->live_shader_ids, id);
   const uint32_t now = delta > 0 ? was + 1 : delta < 0 && was ? was - 1 : was;
   if (now)
      _mesa_hash_table_u64_insert(dev->live_shader_ids, id, (void *)(uintptr_t)now);
   else
      _mesa_hash_table_u64_remove(dev->live_shader_ids, id);
   simple_mtx_unlock(&dev->cache_lock);
   return now;
}

static bool variant_cache_has(struct wvk_device *dev, uint64_t id);

static void
wvk_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                   const VkAllocationCallbacks *pAllocator)
{
   struct wvk_shader *shader = wvk_shader_from_vk(vk_shader);
   struct wvk_device *dev = container_of(vk_dev, struct wvk_device, vk);
   /* The last of its id, which no cached variant has either: its
    * pipelines go too, each a WebGPU pipeline -- in a browser a JavaScript
    * object and the GPU process's pipeline state -- for nothing to draw
    * with again. */
   if (!shader_id_live(dev, shader->id, -1) && !variant_cache_has(dev, shader->id))
      wvk_device_prune_pipelines(dev, shader->id);
   for (uint32_t i = 0; i < ARRAY_SIZE(shader->cull_gs); ++i) {
      if (shader->cull_gs[i])
         wvk_shader_destroy(vk_dev, &shader->cull_gs[i]->vk, NULL);
   }
   if (shader->source)
      source_destroy(container_of(vk_dev, struct wvk_device, vk), shader->source);
   for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i) {
      if (shader->module[i])
         wgpuShaderModuleRelease(shader->module[i]);
      free(shader->wgsl[i]);
   }
   free(shader->bindings);
   free(shader->records.slots);
   vk_shader_free(vk_dev, pAllocator, vk_shader);
}

/* A varying as WVK_VARYING_* has it: integers are flat, as WGSL insists. */
static uint8_t
varying_code(const nir_variable *var)
{
   const enum glsl_base_type base = glsl_get_base_type(glsl_without_array(var->type));
   if (glsl_base_type_is_integer(base) || base == GLSL_TYPE_BOOL) {
      const bool is_signed = base == GLSL_TYPE_INT || base == GLSL_TYPE_INT16 || base == GLSL_TYPE_INT8 ||
                             base == GLSL_TYPE_INT64;
      return WVK_VARYING_PRESENT | WVK_VARYING_FLAT | (is_signed ? WVK_VARYING_SINT : WVK_VARYING_UINT);
   }
   switch (var->data.interpolation) {
   case INTERP_MODE_FLAT: return WVK_VARYING_PRESENT | WVK_VARYING_FLAT;
   case INTERP_MODE_NOPERSPECTIVE: return WVK_VARYING_PRESENT | WVK_VARYING_LINEAR;
   default: return WVK_VARYING_PRESENT;
   }
}

static void
record_varyings(nir_shader *nir, nir_variable_mode mode, uint8_t out[WVK_MAX_VARYINGS])
{
   memset(out, 0, WVK_MAX_VARYINGS);
   nir_foreach_variable_with_modes(var, nir, mode) {
      /* A framebuffer fetch's is no stage's before (wvk_nir_fetch.c). */
      if (var->data.location < VARYING_SLOT_VAR0 || (mode == nir_var_shader_in && var->data.fb_fetch_output))
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      const unsigned slots = glsl_count_attribute_slots(var->type, false);
      for (unsigned i = 0; i < slots && first + i < WVK_MAX_VARYINGS; ++i)
         out[first + i] = varying_code(var);
   }
}

/* Whether a vertex shader's outputs are what the fragment shader reads:
 * there, and interpolated as it has them. */
static bool
varyings_match(const struct wvk_shader *vs, const struct wvk_shader *fs)
{
   if (!fs)
      return true;
   const uint8_t how = WVK_VARYING_FLAT | WVK_VARYING_LINEAR;
   for (unsigned i = 0; i < WVK_MAX_VARYINGS; ++i) {
      if (fs->varyings[i] && (!vs->varyings[i] || (vs->varyings[i] & how) != (fs->varyings[i] & how)))
         return false;
   }
   return true;
}

/* The clip and cull distances among a stage's variables of `mode`, and
 * where each starts in the components of their slots. */
static unsigned
clip_distance_vars(nir_shader *nir, nir_variable_mode mode, nir_variable **vars, unsigned *starts)
{
   unsigned n = 0;
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (n < 2 && var->data.compact && var->data.location >= VARYING_SLOT_CLIP_DIST0 &&
          var->data.location <= VARYING_SLOT_CLIP_DIST1) {
         vars[n] = var;
         starts[n++] = (var->data.location - VARYING_SLOT_CLIP_DIST0) * 4 + var->data.location_frac;
      }
   }
   return n;
}

/* A vertex shader's clip and cull distances also as the fragment shader
 * reads them (key.clip_varying): at the end, their components as vec4s at
 * `location` on, where whatever it had there is no output any more. */
static void
write_clip_varyings(nir_shader *nir, unsigned location, unsigned slots)
{
   nir_variable *vars[2];
   unsigned starts[2];
   const unsigned n = clip_distance_vars(nir, nir_var_shader_out, vars, starts);
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location < VARYING_SLOT_VAR0)
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      if (first < location + slots && location < first + glsl_count_attribute_slots(var->type, false))
         var->data.mode = nir_var_shader_temp;
   }
   nir_fixup_deref_modes(nir);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_returns);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   for (unsigned j = 0; j < slots; ++j) {
      nir_def *comps[4];
      for (unsigned c = 0; c < 4; ++c) {
         const unsigned k = j * 4 + c;
         comps[c] = nir_imm_float(&b, 0.0f);
         for (unsigned v = 0; v < n; ++v) {
            if (k >= starts[v] && k - starts[v] < glsl_get_length(vars[v]->type))
               comps[c] = nir_load_deref(&b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, vars[v]),
                                                                        k - starts[v]));
         }
      }
      nir_variable *out = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "wvk_clip_distances");
      out->data.location = VARYING_SLOT_VAR0 + location + j;
      nir_store_var(&b, out, nir_vec(&b, comps, 4), 0xf);
   }
   nir_progress(true, impl, nir_metadata_none);
}

/* A fragment shader's clip and cull distances read from the vec4s at
 * `location` on (key.clip_varying), or none there are 0. */
static void
read_clip_varyings(nir_shader *nir, bool from, unsigned location, unsigned slots)
{
   nir_variable *vars[2];
   unsigned starts[2];
   const unsigned n = clip_distance_vars(nir, nir_var_shader_in, vars, starts);
   if (!n)
      return;
   struct set *lower = _mesa_pointer_set_create(NULL);
   for (unsigned v = 0; v < n; ++v)
      _mesa_set_add(lower, vars[v]);
   NIR_PASS(_, nir, nir_lower_indirect_var_derefs_to_if_else_trees, lower);
   _mesa_set_destroy(lower, NULL);
   nir_variable *ins[2] = { NULL };
   for (unsigned j = 0; from && j < slots; ++j) {
      ins[j] = nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "wvk_clip_distances");
      ins[j]->data.location = VARYING_SLOT_VAR0 + location + j;
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_load_deref)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
         nir_variable *var = nir_deref_instr_get_variable(deref);
         int v = var == vars[0] ? 0 : n > 1 && var == vars[1] ? 1 : -1;
         if (v < 0 || deref->deref_type != nir_deref_type_array || !nir_src_is_const(deref->arr.index))
            continue;
         const unsigned k = starts[v] + nir_src_as_uint(deref->arr.index);
         b.cursor = nir_before_instr(instr);
         nir_def *value = k / 4 < slots && ins[k / 4] ? nir_channel(&b, nir_load_var(&b, ins[k / 4]), k % 4)
                                                       : nir_imm_float(&b, 0.0f);
         nir_def_replace(&intr->def, value);
      }
   }
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_remove_dead_derefs);
   for (unsigned v = 0; v < n; ++v)
      exec_node_remove(&vars[v]->node);
}

/* A vertex shader's outputs made a fragment shader's inputs: interpolated
 * as it reads them, and of zero where it reads what is not written. */
static void
match_fragment_inputs(nir_shader *vs, const uint8_t inputs[WVK_MAX_VARYINGS])
{
   uint32_t written = 0;
   nir_foreach_shader_out_variable(var, vs) {
      if (var->data.location < VARYING_SLOT_VAR0)
         continue;
      const unsigned first = var->data.location - VARYING_SLOT_VAR0;
      const unsigned slots = glsl_count_attribute_slots(var->type, false);
      for (unsigned i = 0; i < slots && first + i < WVK_MAX_VARYINGS; ++i) {
         written |= BITFIELD_BIT(first + i);
         const uint8_t in = inputs[first + i];
         if (!in || (varying_code(var) & (WVK_VARYING_UINT | WVK_VARYING_SINT)))
            continue;
         var->data.interpolation = in & WVK_VARYING_FLAT     ? INTERP_MODE_FLAT
                                   : in & WVK_VARYING_LINEAR ? INTERP_MODE_NOPERSPECTIVE
                                                             : INTERP_MODE_SMOOTH;
      }
   }
   nir_function_impl *impl = nir_shader_get_entrypoint(vs);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   bool added = false;
   for (unsigned i = 0; i < WVK_MAX_VARYINGS; ++i) {
      const uint8_t in = inputs[i];
      if (!in || (written & BITFIELD_BIT(i)))
         continue;
      const struct glsl_type *type = in & WVK_VARYING_UINT ? glsl_uvec4_type()
                                     : in & WVK_VARYING_SINT ? glsl_ivec4_type()
                                                             : glsl_vec4_type();
      nir_variable *var = nir_variable_create(vs, nir_var_shader_out, type, "wvk_unwritten");
      var->data.location = VARYING_SLOT_VAR0 + i;
      var->data.interpolation = in & WVK_VARYING_FLAT     ? INTERP_MODE_FLAT
                                : in & WVK_VARYING_LINEAR ? INTERP_MODE_NOPERSPECTIVE
                                                          : INTERP_MODE_SMOOTH;
      nir_store_var(&b, var, nir_imm_zero(&b, 4, 32), 0xf);
      added = true;
   }
   nir_progress(added, impl, nir_metadata_control_flow);
}

/* A fragment shader's depth written nowhere: for a pass without depth. */
static bool
drop_depth_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_variable *var = nir_intrinsic_get_var(intr, 0);
   if (!var || var->data.mode != nir_var_shader_out || var->data.location != FRAG_RESULT_DEPTH)
      return false;
   nir_instr_remove(&intr->instr);
   return true;
}

/* A float's conversion to an integer where it is past the integer's range:
 * the integer's largest, as GPUs do. WGSL's saturates at the largest float
 * below it, 2^31 - 128 for i32. */
static bool
saturate_f2i_instr(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if ((alu->op != nir_op_f2i32 && alu->op != nir_op_f2u32) || nir_src_bit_size(alu->src[0].src) != 32)
      return false;
   b->cursor = nir_after_instr(&alu->instr);
   nir_def *x = nir_ssa_for_alu_src(b, alu, 0);
   const bool is_signed = alu->op == nir_op_f2i32;
   nir_def *over = nir_fge_imm(b, x, is_signed ? 2147483648.0 : 4294967296.0);
   nir_def *top = nir_imm_int(b, is_signed ? INT32_MAX : (int32_t)UINT32_MAX);
   nir_def *out = nir_bcsel(b, over, top, &alu->def);
   nir_def_rewrite_uses_after(&alu->def, out);
   return true;
}

/* 64-bit varyings, which WGSL has no types of: each an array of 32-bit
 * words at the same location -- a component a word, two a 64-bit one, and
 * a vector of more than two in two locations, as Vulkan counts them --
 * which its accesses pack and unpack. A vertex shader's inputs are
 * attributes, which it reads its own way. */
struct io64 {
   unsigned comps;     /* 64-bit components of the vector */
   unsigned slots;     /* locations a vector takes */
   unsigned elements;  /* vectors, of arrays and matrix columns */
   bool arrayed;
};

static const struct glsl_type *
io64_word_type(const struct io64 *io)
{
   const unsigned words = io->comps * 2;
   /* One vector in one location: its words; else a vec4 a location. */
   const struct glsl_type *t = glsl_vector_type(GLSL_TYPE_UINT, io->slots == 1 ? words : 4);
   if (io->elements * io->slots > 1)
      t = glsl_array_type(t, io->elements * io->slots, 0);
   return t;
}

/* The words at element `e` of a lowered variable, and its location after
 * where the vector's second half is. */
static nir_deref_instr *
io64_word_deref(nir_builder *b, nir_deref_instr *base, const struct io64 *io, nir_def *e, unsigned half)
{
   if (io->elements * io->slots == 1)
      return base;
   nir_def *at = nir_iadd_imm(b, nir_imul_imm(b, e, io->slots), half);
   return nir_build_deref_array(b, base, at);
}

/* Whether a varying is one lower_64bit_io lowers. */
static bool
io64_candidate(const nir_shader *nir, const nir_variable *var)
{
   if (var->data.location < VARYING_SLOT_VAR0)
      return false;
   const struct glsl_type *t = nir_is_arrayed_io(var, nir->info.stage) ? glsl_get_array_element(var->type)
                                                                       : var->type;
   return glsl_type_is_64bit(glsl_without_array_or_matrix(t)) && !glsl_type_is_struct_or_ifc(glsl_without_array(t));
}

static bool
lower_64bit_io(nir_shader *nir)
{
   const nir_variable_mode modes =
      nir_var_shader_out | (nir->info.stage == MESA_SHADER_VERTEX ? 0 : nir_var_shader_in);
   bool any = false;
   nir_foreach_variable_with_modes(var, nir, modes)
      any |= io64_candidate(nir, var);
   if (!any)
      return false;
   /* Accesses of whole vectors, of the types as they are. */
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_array_deref_of_vec, modes, NULL, nir_lower_direct_array_deref_of_vec_load |
            nir_lower_indirect_array_deref_of_vec_load | nir_lower_direct_array_deref_of_vec_store |
            nir_lower_indirect_array_deref_of_vec_store);

   struct hash_table *vars = _mesa_pointer_hash_table_create(NULL);
   nir_foreach_variable_with_modes(var, nir, modes) {
      if (!io64_candidate(nir, var))
         continue;
      const bool arrayed = nir_is_arrayed_io(var, nir->info.stage);
      const struct glsl_type *t = arrayed ? glsl_get_array_element(var->type) : var->type;
      struct io64 *io = ralloc(vars, struct io64);
      io->arrayed = arrayed;
      io->elements = 1;
      const struct glsl_type *e = t;
      while (glsl_type_is_array(e)) {
         io->elements *= glsl_get_length(e);
         e = glsl_get_array_element(e);
      }
      if (glsl_type_is_matrix(e)) {
         io->elements *= glsl_get_matrix_columns(e);
         e = glsl_get_column_type(e);
      }
      io->comps = glsl_get_vector_elements(e);
      io->slots = var->data.location_frac + io->comps * 2 > 4 ? 2 : 1;
      const struct glsl_type *words = io64_word_type(io);
      var->type = arrayed ? glsl_array_type(words, glsl_get_length(var->type), 0) : words;
      /* As 64-bit ones are, and WGSL's integers must say. */
      var->data.interpolation = INTERP_MODE_FLAT;
      _mesa_hash_table_insert(vars, var, io);
   }

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_deref && intr->intrinsic != nir_intrinsic_store_deref)
               continue;
            nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
            nir_variable *var = nir_deref_instr_get_variable(deref);
            struct hash_entry *he = var ? _mesa_hash_table_search(vars, var) : NULL;
            if (!he)
               continue;
            const struct io64 *io = he->data;
            b.cursor = nir_before_instr(instr);
            /* The deref's path: the vertex, then the element, of arrays and
             * a matrix's columns, innermost last. */
            nir_deref_path path;
            nir_deref_path_init(&path, deref, NULL);
            nir_deref_instr *base = nir_build_deref_var(&b, var);
            unsigned i = 1;
            if (io->arrayed) {
               base = nir_build_deref_array(&b, base, path.path[i]->arr.index.ssa);
               ++i;
            }
            nir_def *e = nir_imm_int(&b, 0);
            for (; path.path[i]; ++i) {
               nir_deref_instr *d = path.path[i];
               const struct glsl_type *parent = path.path[i - 1]->type;
               unsigned inner = 1;
               const struct glsl_type *t = glsl_get_array_element(parent);
               while (glsl_type_is_array(t)) {
                  inner *= glsl_get_length(t);
                  t = glsl_get_array_element(t);
               }
               if (glsl_type_is_matrix(t))
                  inner *= glsl_get_matrix_columns(t);
               if (glsl_type_is_matrix(parent))
                  inner = 1;
               e = nir_iadd(&b, e, nir_imul_imm(&b, d->arr.index.ssa, inner));
            }
            nir_deref_path_finish(&path);

            if (intr->intrinsic == nir_intrinsic_load_deref) {
               nir_def *words[8];
               for (unsigned h = 0; h < io->slots; ++h) {
                  nir_def *v = nir_load_deref(&b, io64_word_deref(&b, base, io, e, h));
                  for (unsigned c = 0; c < v->num_components && h * 4 + c < 8; ++c)
                     words[h * 4 + c] = nir_channel(&b, v, c);
               }
               nir_def *comps[4];
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  comps[c] = nir_pack_64_2x32_split(&b, words[2 * c], words[2 * c + 1]);
               nir_def_replace(&intr->def, nir_vec(&b, comps, intr->def.num_components));
            } else {
               nir_def *value = intr->src[1].ssa;
               const unsigned mask = nir_intrinsic_write_mask(intr);
               nir_def *words[8];
               nir_def *undef = nir_undef(&b, 1, 32);
               for (unsigned w = 0; w < 8; ++w)
                  words[w] = undef;
               for (unsigned c = 0; c < value->num_components; ++c) {
                  words[2 * c] = nir_unpack_64_2x32_split_x(&b, nir_channel(&b, value, c));
                  words[2 * c + 1] = nir_unpack_64_2x32_split_y(&b, nir_channel(&b, value, c));
               }
               for (unsigned h = 0; h < io->slots; ++h) {
                  const unsigned n = io->slots == 1 ? io->comps * 2 : 4;
                  unsigned wmask = 0;
                  for (unsigned c = 0; c < n; ++c) {
                     if (mask & BITFIELD_BIT((h * 4 + c) / 2))
                        wmask |= BITFIELD_BIT(c);
                  }
                  if (wmask)
                     nir_store_deref(&b, io64_word_deref(&b, base, io, e, h), nir_vec(&b, words + h * 4, n), wmask);
               }
               nir_instr_remove(instr);
            }
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   _mesa_hash_table_destroy(vars, NULL);
   NIR_PASS(_, nir, nir_remove_dead_derefs);
   return true;
}

/* The rate of the shading rate attachment's texel the pixel is in, of
 * texels of the size key.fsr_attachment says (wvk_nir_fsr.c). */
static nir_def *
fsr_attachment_rate(nir_builder *b, const void *data)
{
   const unsigned texel = *(const uint8_t *)data - 1;
   nir_variable *tex = nir_variable_create(b->shader, nir_var_uniform,
                                           glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT),
                                           "wvk_shading_rate_attachment");
   tex->data.descriptor_set = WVK_DRIVER_GROUP;
   tex->data.binding = WVK_DRIVER_SLOT_FSR;
   nir_def *pixel = nir_f2i32(b, nir_trim_vector(b, nir_load_frag_coord(b), 2));
   nir_def *coord = nir_ushr(b, pixel, nir_imm_ivec2(b, texel >> 4, texel & 0xf));
   return nir_channel(b, nir_txf(b, coord, .texture_deref = nir_build_deref_var(b, tex), .lod = nir_imm_int(b, 0),
                                 .dest_type = nir_type_uint32), 0);
}

/* gl_PrimitiveShadingRateEXT, which WebGPU has no output of: a flat
 * varying at the location the fragment shader's variant reads it at
 * (key.fsr_varying, wvk_nir_fsr.c), or none. Whether there was one. */
static bool
lower_primitive_shading_rate(nir_shader *nir, unsigned varying)
{
   nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_SHADING_RATE);
   if (!var || nir->info.stage == MESA_SHADER_FRAGMENT)
      return false;
   if (varying) {
      var->data.location = VARYING_SLOT_VAR0 + varying - 1;
      var->data.interpolation = INTERP_MODE_FLAT;
      return true;
   }
   var->data.mode = nir_var_shader_temp;
   nir_fixup_deref_modes(nir);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   return true;
}

/* A geometry or mesh shader's gl_PrimitiveShadingRateEXT, which it
 * records, as its other varyings, at the first generic location after
 * theirs -- of its compute shader and its draw's vertex shader alike --
 * and the fragment shader reads there (key.fsr_varying). That location
 * + 1, or 0. */
static unsigned
place_primitive_shading_rate(nir_shader *nir)
{
   nir_variable *var = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_SHADING_RATE);
   const unsigned location = record_vars(nir, nir_var_shader_out);
   if (!var || location >= 31)
      return 0;
   var->data.location = VARYING_SLOT_VAR0 + location;
   var->data.interpolation = INTERP_MODE_FLAT;
   return location + 1;
}

/* Whether a fragment shader has what coarse shading is not done with:
 * reads the sample mask -- not as gl_HelperInvocation is, a comparison
 * of it with zero (lower_helper_invocations) -- or which sample it is,
 * writes depth, stencil or the sample mask, or orders its invocations. */
static bool
shades_at_1x1(nir_shader *nir)
{
   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == FRAG_RESULT_DEPTH || var->data.location == FRAG_RESULT_STENCIL ||
          var->data.location == FRAG_RESULT_SAMPLE_MASK)
         return true;
   }
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_load_sample_mask_in:
               nir_foreach_use_including_if(use, &intr->def) {
                  if (nir_src_is_if(use))
                     return true;
                  nir_instr *user = nir_src_use_instr(use);
                  if (user->type != nir_instr_type_alu || nir_instr_as_alu(user)->op != nir_op_ieq ||
                      !nir_src_is_const(nir_instr_as_alu(user)->src[use == &nir_instr_as_alu(user)->src[0].src].src) ||
                      nir_src_as_uint(nir_instr_as_alu(user)->src[use == &nir_instr_as_alu(user)->src[0].src].src))
                     return true;
               }
               break;
            case nir_intrinsic_load_sample_id:
            case nir_intrinsic_load_sample_pos:
            case nir_intrinsic_load_sample_pos_or_center:
            case nir_intrinsic_interp_deref_at_sample:
            case nir_intrinsic_begin_invocation_interlock:
               return true;
            default:
               break;
            }
         }
      }
   }
   return false;
}

/* Whether a stage binds all the shader uses of its sets, which may have far
 * more (Vulkan's limits after binding). Buffers past the limit are merged
 * at the draw instead (bound_merges). */
static bool
binds_in_limits(struct wvk_device *dev, const struct wvk_shader *shader)
{
   const WGPULimits *l = &wvk_device_physical(dev)->limits;
   uint32_t samplers = 0, textures = 0, images = 0;
   for (uint32_t i = 0; i < shader->binding_count; ++i) {
      const enum wvk_binding_kind kind = shader->bindings[i].kind;
      samplers += kind == WVK_BINDING_SAMPLER || kind == WVK_BINDING_SAMPLER_COMPARE;
      textures += kind == WVK_BINDING_TEXTURE;
      images += kind == WVK_BINDING_STORAGE_TEXTURE;
   }
   const struct { const char *what; uint32_t count, limit; } used[] = {
      { "samplers", samplers, l->maxSamplersPerShaderStage },
      { "sampled images", textures, l->maxSampledTexturesPerShaderStage },
      { "storage images", images, l->maxStorageTexturesPerShaderStage },
   };
   bool fits = true;
   for (uint32_t i = 0; i < ARRAY_SIZE(used); ++i) {
      if (used[i].count <= used[i].limit)
         continue;
      mesa_loge("%s shader %" PRIu64 " uses %u %s, and WebGPU binds %u a stage",
                _mesa_shader_stage_to_string(shader->vk.stage), shader->id, used[i].count, used[i].what, used[i].limit);
      fits = false;
   }
   return fits;
}

static VkResult
compile_one(struct wvk_device *dev, struct vk_shader_compile_info *info,
            const struct vk_graphics_pipeline_state *pipeline_state, const struct wvk_shader_key *records,
            const VkAllocationCallbacks *pAllocator, struct vk_shader **shader_out)
{
   nir_shader *nir = info->nir;
   /* Compute's, for a vertex shader run as one (run_vertices). */
   mesa_shader_stage stage = nir->info.stage;
   VkResult result = VK_SUCCESS;

   struct wvk_shader *shader = vk_shader_zalloc(&dev->vk, &wvk_shader_ops, stage, pAllocator,
                                                sizeof(*shader));
   if (!shader) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   shader->id = p_atomic_inc_return(&dev->next_shader_id);
   shader_id_live(dev, shader->id, 1);

   void *mem_ctx = ralloc_context(NULL);
   struct lower_state state = {
      .info = info,
      .split = _mesa_pointer_hash_table_create(mem_ctx),
   };
   /* Buffers merged into their WGPUBuffers' bindings (lower_word_access). */
   if (records) {
      shader->key.merge_count = records->merge_count;
      memcpy(shader->key.merge_slot, records->merge_slot, sizeof(shader->key.merge_slot));
      memcpy(shader->key.merge_binding, records->merge_binding, sizeof(shader->key.merge_binding));
   }
   /* Where a geometry or mesh shader records gl_PrimitiveShadingRateEXT,
    * as its variants place it (place_primitive_shading_rate): of its
    * outputs as they are. */
   if ((stage == MESA_SHADER_GEOMETRY || stage == MESA_SHADER_MESH) &&
       nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_SHADING_RATE)) {
      const unsigned location = record_vars(nir, nir_var_shader_out);
      shader->shading_rate_location = location < 31 ? location + 1 : 0;
   }
   /* A fragment shader's inputs of each primitive (VK_EXT_mesh_shader):
    * flat, the vertex shader after the mesh shader writing them so. */
   if (stage == MESA_SHADER_FRAGMENT) {
      nir_foreach_shader_in_variable(var, nir) {
         if (var->data.per_primitive) {
            var->data.interpolation = INTERP_MODE_FLAT;
            var->data.per_primitive = false;
         }
      }
   }
   /* A fragment shader's barycentric coordinates and inputs of each
    * vertex: zero, but where the draw goes through a geometry shader,
    * which has them -- first, as the inputs of each vertex are arrays of a
    * vertex each, of any type. */
   if (stage == MESA_SHADER_FRAGMENT) {
      gather_barycentrics(nir, &shader->bary_uses, &shader->per_vertex_mask);
      if (shader->bary_uses || shader->per_vertex_mask) {
         const bool placed = records && (records->bary || records->per_vertex);
         NIR_PASS(_, nir, lower_fs_barycentrics, shader->bary_uses, shader->per_vertex_mask,
                  placed ? records->bary : 0, placed ? records->per_vertex : 0);
         if (placed) {
            shader->key.bary = records->bary;
            shader->key.per_vertex = records->per_vertex;
         }
      }
   }

   /* Varyings of a location each, and none 64-bit. */
   if (stage != MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, split_io_structs);
      NIR_PASS(_, nir, lower_64bit_io);
   }
   /* gl_PrimitiveShadingRateEXT: a vertex shader's variant's varying of
    * it, placed before its outputs are matched to the fragment shader's
    * inputs, and a geometry or mesh shader's variants' (compile_variant);
    * else none. Where a geometry or mesh shader records it. */
   if (stage != MESA_SHADER_FRAGMENT && stage != MESA_SHADER_COMPUTE) {
      shader->writes_shading_rate = lower_primitive_shading_rate(nir, 0);
      if (records && records->fsr_varying && nir_find_variable_with_location(nir, nir_var_shader_out,
                                                                             VARYING_SLOT_VAR0 + records->fsr_varying - 1))
         shader->key.fsr_varying = records->fsr_varying;
   }
   if (stage == MESA_SHADER_FRAGMENT)
      shader->fsr_1x1 = shades_at_1x1(nir);

   /* What transform feedback captures, which the driver's pass does
    * (capture_xfb): no shader's, nor any compute shader's to have. */
   if (nir->info.stage == MESA_SHADER_VERTEX)
      gather_xfb(shader, nir);
   nir->xfb_info = NULL;
   /* And the outputs are no transform feedback's, so that those packed in
    * a location may be one vector of it (nir_opt_vectorize_io_vars). */
   nir_foreach_shader_out_variable(var, nir) {
      var->data.explicit_xfb_buffer = false;
      var->data.explicit_xfb_stride = false;
      var->data.explicit_offset = false;
   }
   NIR_PASS(_, nir, lower_push_constants);
   /* Tessellation's stages as compute, for the records of the stage before. */
   unsigned workgroup = 64;
   if (nir->info.stage == MESA_SHADER_TESS_CTRL && records && records->tess == 1) {
      shader->key.tess = 1;
      shader->key.vs_vars = records->vs_vars;
      workgroup = MAX2(nir->info.tess.tcs_vertices_out, 1);
      lower_tcs(nir, shader, records->vs_vars);
   } else if (nir->info.stage == MESA_SHADER_TESS_EVAL && records && records->tess == 1) {
      shader->key.tess = 1;
      shader->key.vs_vars = records->vs_vars;
      shader->key.patch_vars = records->patch_vars;
      shader->key.patch_vertices = records->patch_vertices;
      lower_tes(nir, shader, records->vs_vars, records->patch_vars, records->patch_vertices);
   } else if (records && records->tess == 2) {
      shader->key.tess = 2;
   }
   /* A geometry shader as compute, for its draw's vertex shader's records. */
   /* A mesh or task shader as compute, which it is from here. */
   if (nir->info.stage == MESA_SHADER_MESH && records && records->mesh == 1) {
      shader->key.mesh = 1;
      shader->key.after_task = records->after_task;
      shader->key.stats = records->stats;
      lower_mesh(nir, shader, records->after_task, records->stats);
      nir->info.stage = stage = MESA_SHADER_COMPUTE;
      shader->vk.stage = MESA_SHADER_COMPUTE;
   } else if (nir->info.stage == MESA_SHADER_TASK && records && records->task == 1) {
      shader->key.task = 1;
      shader->key.stats = records->stats;
      lower_task(nir, shader, records->stats);
      nir->info.stage = stage = MESA_SHADER_COMPUTE;
      shader->vk.stage = MESA_SHADER_COMPUTE;
   } else if (records && records->mesh == 2) {
      shader->key.mesh = 2;
      shader->key.provoking_last = records->provoking_last;
   }
   if (nir->info.stage == MESA_SHADER_GEOMETRY && records && records->geometry == 1) {
      shader->key.geometry = 1;
      shader->key.vs_vars = records->vs_vars;
      shader->key.after_tess = records->after_tess;
      shader->key.stats = records->stats;
      shader->key.raster_stream = records->raster_stream;
      shader->key.provoking_last = records->provoking_last;
      lower_geometry(nir, shader, records->vs_vars, records->after_tess, records->stats, records->raster_stream,
                     records->provoking_last);
   } else if (records && records->geometry == 2) {
      shader->key.geometry = 2;
      /* Which its draw pulls its indices for (draw_pulled_list). */
      shader->key.bary = records->bary;
      shader->key.bary_uses = records->bary_uses;
      shader->key.per_vertex = records->per_vertex;
      shader->key.per_vertex_mask = records->per_vertex_mask;
      shader->key.provoking_last = records->provoking_last;
   }
   /* Where varyings are sampled is the fragment shader's alone: at the
    * centre, as far as WebGPU's matching of the stages goes. */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_foreach_shader_out_variable(var, nir) {
         var->data.sample = false;
         var->data.centroid = false;
      }
      /* The attributes read, before pulling makes some of them reads of
       * buffers: what a draw's vertex input is looked at for. */
      nir_foreach_shader_in_variable(var, nir) {
         const int first = var->data.location - VERT_ATTRIB_GENERIC0;
         const unsigned slots = glsl_count_attribute_slots(var->type, true);
         const enum glsl_base_type base = glsl_get_base_type(glsl_without_array_or_matrix(var->type));
         for (unsigned i = 0; first >= 0 && i < slots && first + i < 32; ++i) {
            shader->attribs_read |= BITFIELD_BIT(first + i);
            if (base == GLSL_TYPE_INT || base == GLSL_TYPE_INT16 || base == GLSL_TYPE_INT8)
               shader->attribs_sint |= BITFIELD_BIT(first + i);
            else if (base == GLSL_TYPE_UINT || base == GLSL_TYPE_UINT16 || base == GLSL_TYPE_UINT8)
               shader->attribs_uint |= BITFIELD_BIT(first + i);
         }
      }
      /* A draw of points as quads (expand_points) pulls every attribute. */
      shader->writes_point_size = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PSIZ);
      if (records && records->points) {
         shader->key.points = 1;
         shader->key.point_coord = records->point_coord;
         expand_points(nir, records->point_coord);
      }
      /* Storage writes, which its compute shader does (run_vertices), and
       * the draw's vertex shader has not. */
      nir_shader_intrinsics_pass(nir, writes_storage_instr, nir_metadata_all, &shader->writes_storage);
      if (records && records->lines) {
         shader->key.lines = 1;
         shader->key.line_coord = records->line_coord;
         expand_lines(nir, records->line_coord);
      }
      /* WebGPU has no cull distances: a draw with them culls in its
       * geometry shader (lower_geometry), which is the records'. */
      nir_variable *cull = cull_distance_var(nir, nir_var_shader_out);
      if (cull) {
         shader->cull_distances = MIN2(nir->info.cull_distance_array_size, 8);
         if (!records || !records->runs) {
            cull->data.mode = nir_var_shader_temp;
            nir_fixup_deref_modes(nir);
            NIR_PASS(_, nir, nir_lower_global_vars_to_local);
         }
      }
      if (records && records->runs) {
         shader->key.runs = records->runs;
         /* Capturing positions only: the writes are the other's. */
         if (records->runs == 2 && shader->writes_storage)
            NIR_PASS(_, nir, nir_shader_intrinsics_pass, strip_storage_writes_instr, nir_metadata_control_flow,
                     NULL);
         run_vertices(nir, shader, records->runs);
      } else if (shader->writes_storage) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, strip_storage_writes_instr, nir_metadata_control_flow, NULL);
      }
      shader->key.pulled = pull_key(shader, pipeline_state ? pipeline_state->vi : NULL,
                                    shader->key.points || shader->key.runs || shader->key.lines);
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT && records && records->color_remapped) {
      NIR_PASS(_, nir, remap_color_outputs, records->color_map);
      shader->key.color_remapped = 1;
      memcpy(shader->key.color_map, records->color_map, sizeof(records->color_map));
   }
   /* Colour attachments read as they are, by framebuffer fetch: where the
    * draw's are (key.fetch_format); tile image reads of others are zero. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, wvk_nir_lower_framebuffer_fetch, records ? records->fetch_format : NULL,
               records ? records->fetch_input : NULL, records && records->color_remapped ? records->color_map : NULL,
               &shader->tile_reads, &shader->input_reads);
      if (records) {
         memcpy(shader->key.fetch_format, records->fetch_format, sizeof(records->fetch_format));
         memcpy(shader->key.fetch_input, records->fetch_input, sizeof(records->fetch_input));
      }
      /* Coarse shading, of the draw's rate (key.fsr); gl_ShadingRateEXT
       * 1x1's else. Before what reads the pixel's position below, which
       * is the pixel's own. */
      struct wvk_fsr_options fsr = { 0 };
      if (records && records->fsr) {
         fsr.enabled = true;
         fsr.varying = records->fsr_varying;
         if (records->fsr_attachment) {
            fsr.attachment = fsr_attachment_rate;
            fsr.data = &records->fsr_attachment;
         }
         shader->key.fsr = records->fsr;
         shader->key.fsr_varying = records->fsr_varying;
         shader->key.fsr_attachment = records->fsr_attachment;
      }
      NIR_PASS(_, nir, wvk_nir_lower_fragment_shading_rate, &fsr);
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      if (records && records->occlusion) {
         shader->key.occlusion = records->occlusion;
         nir_variable *counter = nir_variable_create(nir, nir_var_shader_out,
                                                     glsl_float_type(), "wvk_passing_sample");
         counter->data.location = FRAG_RESULT_DATA0 + records->occlusion - 1;
         NIR_PASS(_, nir, nir_lower_returns);
         nir_function_impl *impl = nir_shader_get_entrypoint(nir);
         nir_builder b = nir_builder_at(nir_after_impl(impl));
         nir_store_var(&b, counter, nir_imm_float(&b, 1.0), 1);
         nir_progress(true, impl, nir_metadata_none);
      }
      const struct vk_multisample_state *ms = pipeline_state ? pipeline_state->ms : NULL;
      bool own_mask = false;
      nir_foreach_shader_out_variable(var, nir)
         own_mask |= var->data.location == FRAG_RESULT_SAMPLE_MASK;
      /* WebGPU has no alpha to coverage of one sample either. */
      const bool to_one = ms && ms->alpha_to_one_enable;
      const bool by_alpha = ms && ms->alpha_to_coverage_enable &&
                            (to_one || own_mask || ms->rasterization_samples <= 1);
      if (to_one || by_alpha)
         NIR_PASS(_, nir, lower_alpha_to_one, to_one, by_alpha, ms->rasterization_samples);
      shader->covers_by_alpha = by_alpha;
      shader->own_mask = own_mask;
      shader->key.alpha_to_one = to_one;
      shader->key.by_alpha = by_alpha;
      /* What of a point it reads, which a point drawn as a quad does not
       * give it: then from the vertex shader, for a draw's variant. */
      nir_shader_intrinsics_pass(nir, point_state_instr, nir_metadata_all, &shader->point_state);
      if (nir_find_variable_with_location(nir, nir_var_shader_in, VARYING_SLOT_PRIMITIVE_ID))
         shader->point_state |= 4;
      /* Its invocations, for the pipeline statistics query, first thing:
       * a helper's add is none. */
      if (records && records->stats) {
         nir_function_impl *impl = nir_shader_get_entrypoint(nir);
         nir_builder b = nir_builder_at(nir_before_impl(impl));
         nir_ssbo_atomic(&b, 32, driver_buffer(&b, WVK_DRIVER_SLOT_STATS),
                         nir_imm_int(&b, util_logbase2(VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT) * 4),
                         nir_imm_int(&b, 1), .atomic_op = nir_atomic_op_iadd);
         nir_progress(true, impl, nir_metadata_none);
         shader->key.stats = 1;
      }
      /* Its clip and cull distances: 0, but where a draw has them as
       * varyings (a variant). */
      shader->clip_inputs = MIN2(nir->info.clip_distance_array_size + nir->info.cull_distance_array_size, 8);
      if (shader->clip_inputs) {
         const bool from = records && records->clip_varying;
         read_clip_varyings(nir, from, from ? records->clip_varying - 1 : 0, from ? records->clip_slots : 0);
         if (from) {
            shader->key.clip_varying = records->clip_varying;
            shader->key.clip_slots = records->clip_slots;
         }
      }
      if (records && records->primitive_id) {
         NIR_PASS(_, nir, lower_fs_primitive_id, records->primitive_id - 1);
         shader->key.primitive_id = records->primitive_id;
      } else if (shader->point_state & 4) {
         /* WebGPU's fragment shaders have no primitive ID: 0, but after a
          * geometry shader, which gives it (a variant). */
         if (records && records->primitive_index) {
            NIR_PASS(_, nir, native_fs_primitive_id, records->primitive_index == 2);
            shader->key.primitive_index = records->primitive_index;
         } else {
            NIR_PASS(_, nir, zero_fs_primitive_id);
         }
      }
      if (records && records->points) {
         NIR_PASS(_, nir, lower_point_fs, records->point_coord);
         shader->key.points = 1;
         shader->key.point_coord = records->point_coord;
      }
      if (records && records->line_coord) {
         NIR_PASS(_, nir, lower_line_fs, records->line_coord);
         shader->key.line_coord = records->line_coord;
      }
      /* A draw's discard rectangle test, depth bounds test and logic op,
       * for its variant. */
      if (records && records->discard_rects) {
         NIR_PASS(_, nir, lower_discard_rects);
         shader->key.discard_rects = 1;
      }
      if (records && records->depth_bounds) {
         NIR_PASS(_, nir, lower_depth_bounds);
         shader->reads_depth_bounds = true;
         shader->key.depth_bounds = 1;
      }
      if (records && records->logic_op) {
         NIR_PASS(_, nir, lower_logic_op, records, &shader->logic_op_reads);
         shader->key.logic_op = records->logic_op;
         memcpy(shader->key.logic_format, records->logic_format, sizeof(records->logic_format));
      }
      if (records && records->blend_mask) {
         NIR_PASS(_, nir, lower_blend, records, &shader->logic_op_reads);
         shader->key.blend_mask = records->blend_mask;
         memcpy(shader->key.blend_equation, records->blend_equation, sizeof(records->blend_equation));
         memcpy(shader->key.logic_format, records->logic_format, sizeof(records->logic_format));
      }
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Depth dropped where the pass has none: the pipeline's, or the
       * draw's for a variant. */
      nir_foreach_shader_out_variable(var, nir)
         shader->source_writes_depth |= var->data.location == FRAG_RESULT_DEPTH;
      /* A render pass without depth is one that says what it has: a
       * fragment shader library's knows nothing of its attachments. */
      const struct vk_render_pass_state *rp = pipeline_state ? pipeline_state->rp : NULL;
      const bool no_depth = records ? records->no_depth
                                    : rp && vk_render_pass_state_has_attachment_info(rp) &&
                                         rp->depth_attachment_format == VK_FORMAT_UNDEFINED &&
                                         rp->stencil_attachment_format == VK_FORMAT_UNDEFINED;
      if (no_depth && shader->source_writes_depth) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, drop_depth_instr, nir_metadata_control_flow, NULL);
         /* The derefs of it go with the stores, and then the variable. */
         NIR_PASS(_, nir, nir_opt_dce);
         nir_foreach_shader_out_variable_safe(var, nir) {
            if (var->data.location == FRAG_RESULT_DEPTH)
               exec_node_remove(&var->node);
         }
         shader->key.no_depth = true;
      }
   }
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const bool per_sample = wants_sample_shading(pipeline_state);
      if (per_sample)
         NIR_PASS(_, nir, shade_per_sample);
      struct sample_state s = {
         .samples = pipeline_state && pipeline_state->ms ? pipeline_state->ms->rasterization_samples : 4,
         .frag_coord = per_sample,
      };
      bool placed = false;
      NIR_PASS(placed, nir, nir_shader_intrinsics_pass, lower_sample_pos_instr, nir_metadata_control_flow, &s);
      NIR_PASS(placed, nir, nir_shader_intrinsics_pass, lower_interp_at_instr, nir_metadata_control_flow, &s);
      NIR_PASS(placed, nir, lower_input_sampling, &s);
      shader->per_sample = per_sample;
      shader->uses_samples = placed;
      /* The coverage from alpha is of the samples too. */
      shader->key.samples = placed || shader->key.by_alpha ? s.samples : 0;
   }
   /* Shared memory as words, as ntv's is, and accessed a word at a time:
    * a 64-bit or 16-bit value is words' worth, which WGSL has no types of. */
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, glsl_get_natural_size_align_bytes);
      /* In words, which the size is made a whole number of: ntv's block is
       * of them, and a block of one 16-bit value (an explicit layout's,
       * workgroupMemoryExplicitLayout16BitAccess) would be none. */
      nir->info.shared_size = align(nir->info.shared_size, 4);
      /* A null initializer (shaderZeroInitializeWorkgroupMemory): stores of
       * zero, and the variable gone, which ntv would lay out again. */
      bool initialized = false;
      nir_foreach_variable_with_modes(var, nir, nir_var_mem_shared) {
         initialized |= var->constant_initializer != NULL || var->pointer_initializer != NULL;
         var->constant_initializer = NULL;
         var->pointer_initializer = NULL;
      }
      if (initialized)
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size, 4);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, NULL);
      NIR_PASS(_, nir, wvk_nir_lower_atomic64);
      /* Stores of less than a word, atomics on the bits of it. */
      const nir_lower_mem_access_bit_sizes_options shared = {
         .callback = shared_access,
         .modes = nir_var_mem_shared,
         .may_lower_unaligned_stores_to_atomics = true,
      };
      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &shared);
   }
   /* Varyings WGSL can have: no structs, and a location each; and flat
    * integers, which a vertex shader's need not say. */
   NIR_PASS(_, nir, split_io_structs);
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_foreach_shader_out_variable(var, nir) {
         if (var->data.location >= VARYING_SLOT_VAR0 &&
             glsl_base_type_is_integer(glsl_get_base_type(glsl_without_array_or_matrix(var->type))))
            var->data.interpolation = INTERP_MODE_FLAT;
      }
   }
   NIR_PASS(_, nir, widen_small_io_vars);
   NIR_PASS(_, nir, nir_opt_vectorize_io_vars,
            nir->info.stage == MESA_SHADER_VERTEX ? nir_var_shader_out
            : nir->info.stage == MESA_SHADER_FRAGMENT ? nir_var_shader_in : 0);
   NIR_PASS(_, nir, lower_layer_outputs, shader);
   bool viewport_read = false;
   NIR_PASS(viewport_read, nir, nir_shader_intrinsics_pass, lower_layer_id_instr, nir_metadata_control_flow, NULL);
   /* gl_ViewportIndex, read from the driver's data: no input of its own. */
   if (viewport_read && nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_in, NULL);
   }
   if (nir->info.stage == MESA_SHADER_COMPUTE)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_base_workgroup_instr, nir_metadata_control_flow, NULL);
   split_resource_vars(nir, &state);
   split_buffer_vars(nir, &state);
   /* Whether it is the draw's vertex shader, and not one run as compute. */
   shader->records.vertex = nir->info.stage != MESA_SHADER_FRAGMENT && nir->info.stage != MESA_SHADER_COMPUTE &&
                            !shader->key.runs && shader->key.geometry != 1 && shader->key.tess != 1 &&
                            shader->key.mesh != 1 && !shader->key.task;
   /* Writes by a dynamic index are ladders of ifs. */
   NIR_PASS(_, nir, nir_shader_instructions_pass, rewrite_resource_instr, nir_metadata_none, &state);
   if (dev->vk.enabled_features.nonSeamlessCubeMap) {
      shader->key.non_seamless = records ? records->non_seamless : 0;
      face_cubes(nir, shader, shader->key.non_seamless);
   }
   /* Min and max reductions, emulated in a variant for samplers bound
    * that reduce: not in every float sample, whose emulation was all a
    * shader of many samples was else. */
   bool reductions = false;
   if (dev->vk.enabled_features.samplerFilterMinmax) {
      gather_slot_runs(nir, &shader->reduce_samplers, nir_tex_src_sampler_deref, reducible_sample);
      shader->key.reduces = records ? records->reduces : 0;
      reductions = shader->reduce_samplers.always || shader->key.reduces;
   }
   /* And views' minimum LODs, which make two of every sample. */
   bool min_lods = false;
   if (dev->vk.enabled_features.minLod) {
      gather_slot_runs(nir, &shader->min_lod_views, nir_tex_src_texture_deref, image_sample);
      shader->key.min_lods = records ? records->min_lods : 0;
      min_lods = shader->min_lod_views.always || shader->key.min_lods;
   }
   if (dev->vk.enabled_features.image2DViewOf3D || dev->vk.enabled_features.sampler2DViewOf3D) {
      shader->key.views_3d = records ? records->views_3d : 0;
      flat_views(nir, shader, shader->key.views_3d);
   }
   NIR_PASS(_, nir, nir_shader_instructions_pass, integer_cube_query_instr, nir_metadata_control_flow, NULL);
   struct util_dynarray bgra;
   util_dynarray_init(&bgra, mem_ctx);
   format_storage_images(nir, shader, records, &bgra);
   if (nir->info.stage == MESA_SHADER_VERTEX && shader->writes_storage && shader->key.runs != 1)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, strip_storage_writes_instr, nir_metadata_control_flow,
               (void *)1);
   bool retyped = false;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, match_image_type_instr, nir_metadata_all, &retyped);
   if (retyped)
      nir_fixup_deref_types(nir);
   /* Out of bounds, and of null views: a texel replaced before the
    * swizzle takes it apart, as a fetched one is. */
   const struct vk_pipeline_robustness_state *robustness = info->robustness;
   NIR_PASS(_, nir, wvk_nir_lower_robust_images, &shader->records,
            robustness && robustness->images == VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
            dev->vk.enabled_features.nullDescriptor);
   if (dev->vk.enabled_features.imageSlicedViewOf3D || dev->vk.enabled_features.image2DViewOf3D)
      NIR_PASS(_, nir, wvk_nir_lower_image_slices, &shader->records);
   /* Swizzles first: a gather's is a gather of another component, which
    * then samples as its own; and the border replaces a texel before the
    * swizzle takes it apart. */
   NIR_PASS(_, nir, wvk_nir_lower_view_swizzles, &shader->records);
   /* Projection divided out first: the samplers' lowering takes the
    * coordinates as they are. And a gather at offsets WGSL has none of --
    * four, or one not constant -- is gathers each at one, or at the
    * coordinates moved; as is any sampling or fetch at an offset not
    * constant (VK_KHR_maintenance8). */
   const nir_lower_tex_options txp = { .lower_txp = ~0u };
   NIR_PASS(_, nir, nir_lower_tex, &txp);
   NIR_PASS(_, nir, nir_shader_instructions_pass, lower_lod_offset_instr, nir_metadata_control_flow, NULL);
   const nir_lower_tex_options offsets = {
      .lower_tg4_offsets = true,
      .lower_offset_filter = dynamic_offset,
   };
   NIR_PASS(_, nir, nir_lower_tex, &offsets);
   if (min_lods)
      NIR_PASS(_, nir, wvk_nir_lower_view_min_lod, &shader->records);
   NIR_PASS(_, nir, wvk_nir_lower_samplers, &shader->records, reductions);
   NIR_PASS(_, nir, lower_1d_images);
   NIR_PASS(_, nir, lower_ms_arrays);
   NIR_PASS(_, nir, pad_io_vectors, shader->key.fetch_format);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, demote_to_terminate_instr, nir_metadata_all, NULL);
   NIR_PASS(_, nir, wvk_nir_lower_image_atomics, &shader->records);
   NIR_PASS(_, nir, wvk_nir_lower_texel_buffers, &shader->records);
   lower_buffers_to_words(nir, info, pipeline_state, shader, mem_ctx);
   /* A vertex, geometry or tessellation shader run as compute is compute's
    * from here. */
   if (shader->key.runs || shader->key.geometry == 1 || shader->key.tess == 1) {
      nir->info.stage = stage = MESA_SHADER_COMPUTE;
      nir->info.workgroup_size[0] = workgroup;
      nir->info.workgroup_size[1] = nir->info.workgroup_size[2] = 1;
      nir->info.workgroup_size_variable = false;
      shader->vk.stage = MESA_SHADER_COMPUTE;
      /* Nothing is left of its interface, but what it could not pull. */
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_in | nir_var_shader_out, NULL);
      if (!exec_list_is_empty(&nir->variables)) {
         nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
            result = vk_errorf(dev, VK_ERROR_UNKNOWN, "a shader run as compute reads attributes it cannot pull");
            goto fail;
         }
      }
   }
   /* The signed atomics' loops' variables. */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   optimize(nir);
   /* What is left of 8 and 16 bits, words: memory is by now. */
   bool widened = false;
   NIR_PASS(widened, nir, wvk_nir_widen_small_types);
   if (widened)
      optimize(nir);
   /* And what the optimizations made of 64-bit floats since: a subtraction
    * an addition of the negation, say. */
   lower_float64(wvk_device_physical(dev), nir);
   NIR_PASS(_, nir, nir_shader_alu_pass, saturate_f2i_instr, nir_metadata_control_flow, NULL);
   /* The combined and arrayed originals, now without a use. */
   hash_table_foreach(state.split, he)
      exec_node_remove(&((nir_variable *)he->key)->node);
   if (state.failed) {
      result = vk_errorf(dev, VK_ERROR_UNKNOWN, "a shader's descriptors do not fit its layout");
      goto fail;
   }
   if (!reflect_bindings(nir, info, shader, mem_ctx)) {
      result = vk_errorf(dev, VK_ERROR_UNKNOWN, "a shader uses what WebGPU cannot bind");
      goto fail;
   }
   if (!binds_in_limits(dev, shader)) {
      result = vk_errorf(dev, VK_ERROR_UNKNOWN, "a shader uses more descriptors than WebGPU binds a stage");
      goto fail;
   }
   util_dynarray_foreach(&bgra, uint32_t, at) {
      for (uint32_t i = 0; i < shader->binding_count; ++i) {
         struct wvk_shader_binding *b = &shader->bindings[i];
         if (b->kind == WVK_BINDING_STORAGE_TEXTURE && b->group == *at >> 16 && b->binding == (*at & 0xffff))
            b->format = WGPUTextureFormat_BGRA8Unorm;
      }
   }

   /* The compiler keeps a vertex input's driver_location as its WGSL
    * @location, which for Vulkan is the attribute location. */
   if (stage == MESA_SHADER_VERTEX) {
      /* Optimizations can leave declarations for attributes no instruction
       * reads. ntv still emits those as entrypoint inputs, while inputs_read
       * omits them, producing a WebGPU pipeline missing declared locations.
       * Keep the emitted interface and its reflected layout in agreement. */
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_in, NULL);
      nir_foreach_shader_in_variable(var, nir) {
         if (var->data.location >= VERT_ATTRIB_GENERIC0)
            var->data.driver_location = var->data.location - VERT_ATTRIB_GENERIC0;
      }
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (stage == MESA_SHADER_VERTEX)
      shader->io_mask = (uint32_t)(nir->info.inputs_read >> VERT_ATTRIB_GENERIC0);
   if (stage == MESA_SHADER_FRAGMENT) {
      shader->io_mask = (uint32_t)(nir->info.outputs_written >> FRAG_RESULT_DATA0);
      shader->writes_depth = nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   }
   if (stage == MESA_SHADER_COMPUTE) {
      for (unsigned i = 0; i < 3; ++i)
         shader->workgroup_size[i] = nir->info.workgroup_size[i];
   }

   if (stage == MESA_SHADER_VERTEX)
      record_varyings(nir, nir_var_shader_out, shader->varyings);
   else if (stage == MESA_SHADER_FRAGMENT)
      record_varyings(nir, nir_var_shader_in, shader->varyings);

   NIR_PASS(_, nir, exit_endless_loops);
   if (getenv("WINK_VK_DUMP_NIR"))
      nir_print_shader(nir, stderr);

   shader->strict_math = has_no_contract(nir);

   /* Y is the driver's data's to flip, or not (lower_viewport_transform):
    * a vertex shader is compiled once, for viewports of either sign. */
   struct gex_wgpu_wgsl_info wi;
   char *error = NULL;
   shader->wgsl[WVK_SHADER_FLIPPED] = gex_wgpu_nir_to_wgsl(nir, stage, false, true, &wi, &error);
   nir = NULL;
   if (!shader->wgsl[WVK_SHADER_FLIPPED]) {
      mesa_loge("%s shader compile failed: %s", _mesa_shader_stage_to_string(stage),
                error ? error : "?");
      result = vk_errorf(dev, VK_ERROR_UNKNOWN, "shader compile failed: %s", error ? error : "?");
      free(error);
      goto fail;
   }
   util_dynarray_foreach(&bgra, uint32_t, at) {
      for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i)
         declare_bgra_storage(shader->wgsl[i], *at >> 16, *at & 0xffff);
   }
   if (getenv("WINK_VK_DUMP_WGSL"))
      log_dbg("%s WGSL:\n%s\n", wi.label, shader->wgsl[WVK_SHADER_FLIPPED]);

   for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i) {
      if (shader->wgsl[i] && (result = make_module(dev, shader->wgsl[i], wi.label, shader->strict_math,
                                                   &shader->module[i])))
         goto fail;
   }

   ralloc_free(mem_ctx);
   *shader_out = &shader->vk;
   return VK_SUCCESS;

fail:
   ralloc_free(nir);
   ralloc_free(mem_ctx);
   wvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
   return result;
}

/* WebGPU wants a vertex output interpolated and sampled as the fragment
 * input it feeds is, where Vulkan goes by the fragment shader alone. A
 * pipeline's stages are compiled together, and hashed together, so the
 * vertex shader takes the fragment shader's. */
static void
link_interpolation(nir_shader *producer, nir_shader *fs)
{
   nir_foreach_shader_out_variable(out, producer) {
      if (out->data.location < VARYING_SLOT_VAR0)
         continue;
      const unsigned out_end = out->data.location + glsl_count_attribute_slots(out->type, false);
      nir_foreach_shader_in_variable(in, fs) {
         const unsigned in_end = in->data.location + glsl_count_attribute_slots(in->type, false);
         if (in->data.location >= out_end || out->data.location >= in_end)
            continue;
         out->data.interpolation = in->data.interpolation;
         out->data.centroid = in->data.centroid;
         out->data.sample = in->data.sample;
      }
   }
}

/* A geometry or tessellation shader, which is its variants alone
 * (key.geometry, key.tess): what they are made of, its source, and what the
 * draw needs to know of it. */
static VkResult
geometry_shell(struct wvk_device *dev, struct vk_shader_compile_info *info, const VkAllocationCallbacks *pAllocator,
               struct vk_shader **shader_out)
{
   nir_shader *nir = info->nir;
   struct wvk_shader *shader = vk_shader_zalloc(&dev->vk, &wvk_shader_ops, nir->info.stage, pAllocator,
                                                sizeof(*shader));
   if (!shader) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   shader->id = p_atomic_inc_return(&dev->next_shader_id);
   shader_id_live(dev, shader->id, 1);
   /* gl_PrimitiveShadingRateEXT where its variants record it, which the
    * sizes of its records below are of too. */
   if (nir->info.stage == MESA_SHADER_GEOMETRY || nir->info.stage == MESA_SHADER_MESH) {
      shader->writes_shading_rate =
         nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PRIMITIVE_SHADING_RATE) != NULL;
      shader->shading_rate_location = place_primitive_shading_rate(nir);
   }
   if (nir->info.stage == MESA_SHADER_MESH || nir->info.stage == MESA_SHADER_TASK) {
      /* What a mesh draw's buffers are made for (draw_mesh). */
      if (nir->info.stage == MESA_SHADER_MESH) {
         shader->mesh_vertices = nir->info.mesh.max_vertices_out;
         shader->mesh_primitives = nir->info.mesh.max_primitives_out;
         shader->mesh_primitive = nir->info.mesh.primitive_type;
         shader->record_vars = util_bitcount64(mesh_slots(nir, false));
         shader->prim_vars = util_bitcount64(mesh_slots(nir, true));
         shader->writes_point_size = nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PSIZ);
      }
      /* The payload's size, of its layout (lower_task, lower_mesh). */
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_task_payload, glsl_get_natural_size_align_bytes);
      shader->payload_size = nir->info.task_payload_size;
      for (unsigned i = 0; i < 3; ++i)
         shader->workgroup_size[i] = nir->info.workgroup_size[i];
      ralloc_free(nir);
      *shader_out = &shader->vk;
      return VK_SUCCESS;
   }
   if (nir->info.stage == MESA_SHADER_GEOMETRY) {
      shader->gs_input = nir->info.gs.input_primitive;
      shader->gs_output = nir->info.gs.output_primitive;
      shader->gs_max_vertices = nir->info.gs.vertices_out;
      shader->gs_invocations = MAX2(nir->info.gs.invocations, 1);
      shader->gs_streams = wvk_geometry_streams(nir);
   } else {
      shader->tess_vertices_out = nir->info.tess.tcs_vertices_out;
      shader->tess_domain = nir->info.tess._primitive_mode;
      shader->tess_spacing = nir->info.tess.spacing;
      shader->tess_ccw = nir->info.tess.ccw;
      shader->tess_point_mode = nir->info.tess.point_mode;
      shader->patch_vars = patch_vars(nir, nir_var_shader_out);
   }
   shader->record_vars = record_vars(nir, nir_var_shader_out);
   if (nir->info.stage != MESA_SHADER_TESS_CTRL)
      gather_xfb(shader, nir);
   if (nir->info.stage != MESA_SHADER_TESS_CTRL && cull_distance_var(nir, nir_var_shader_out))
      shader->cull_distances = MIN2(nir->info.cull_distance_array_size, 8);
   /* Points it gives a size, which its draw's are quads of. */
   shader->writes_point_size = nir->info.stage != MESA_SHADER_TESS_CTRL &&
                               nir_find_variable_with_location(nir, nir_var_shader_out, VARYING_SLOT_PSIZ);
   ralloc_free(nir);
   *shader_out = &shader->vk;
   return VK_SUCCESS;
}

/* A varying copied, down to its vectors. */
static void
copy_varying(nir_builder *b, nir_deref_instr *dst, nir_deref_instr *src)
{
   const struct glsl_type *type = dst->type;
   if (glsl_type_is_vector_or_scalar(type)) {
      nir_store_deref(b, dst, nir_load_deref(b, src), ~0);
      return;
   }
   for (unsigned i = 0; i < glsl_get_length(type); ++i) {
      if (glsl_type_is_struct_or_ifc(type))
         copy_varying(b, nir_build_deref_struct(b, dst, i), nir_build_deref_struct(b, src, i));
      else
         copy_varying(b, nir_build_deref_array_imm(b, dst, i), nir_build_deref_array_imm(b, src, i));
   }
}

/* A geometry shader that emits the primitive it is given, for the cull
 * distances of the stage before: of its outputs, in and out. */
static nir_shader *
cull_geometry_nir(const nir_shader *last, enum mesa_prim input)
{
   static const unsigned lists[5][3] = { { 0 }, { 0, 1 }, { 0, 1, 2 }, { 1, 2 }, { 0, 2, 4 } };
   unsigned k, emits;
   enum mesa_prim output;
   switch (input) {
   case MESA_PRIM_POINTS: k = 0, emits = 1, output = MESA_PRIM_POINTS; break;
   case MESA_PRIM_LINES: k = 1, emits = 2, output = MESA_PRIM_LINE_STRIP; break;
   case MESA_PRIM_TRIANGLES: k = 2, emits = 3, output = MESA_PRIM_TRIANGLE_STRIP; break;
   case MESA_PRIM_LINES_ADJACENCY: k = 3, emits = 2, output = MESA_PRIM_LINE_STRIP; break;
   case MESA_PRIM_TRIANGLES_ADJACENCY: k = 4, emits = 3, output = MESA_PRIM_TRIANGLE_STRIP; break;
   default: return NULL;
   }
   const unsigned n = mesa_vertices_per_prim(input);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY, last->options, "wvk cull distances");
   nir_shader *gs = b.shader;
   /* The driver's: its primitives' vertices in their rasterization order
    * (primitive_vertex). */
   gs->info.internal = true;
   gs->info.gs.input_primitive = input;
   gs->info.gs.output_primitive = output;
   gs->info.gs.vertices_in = n;
   gs->info.gs.vertices_out = emits;
   gs->info.gs.invocations = 1;
   gs->info.gs.active_stream_mask = 1;
   struct util_dynarray pairs;
   util_dynarray_init(&pairs, NULL);
   nir_foreach_shader_out_variable(var, (nir_shader *)last) {
      nir_variable *out = nir_variable_clone(var, gs);
      nir_shader_add_variable(gs, out);
      nir_variable *in = nir_variable_clone(var, gs);
      in->data.mode = nir_var_shader_in;
      in->type = glsl_array_type(var->type, n, 0);
      nir_shader_add_variable(gs, in);
      util_dynarray_append(&pairs, in);
      util_dynarray_append(&pairs, out);
   }
   nir_variable **vars = pairs.data;
   const unsigned count = util_dynarray_num_elements(&pairs, nir_variable *) / 2;
   for (unsigned v = 0; v < emits; ++v) {
      for (unsigned i = 0; i < count; ++i)
         copy_varying(&b, nir_build_deref_var(&b, vars[2 * i + 1]),
                      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, vars[2 * i]), lists[k][v]));
      nir_emit_vertex(&b, 0);
   }
   nir_end_primitive(&b, 0);
   util_dynarray_fini(&pairs);
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   /* What transform feedback captures is the stage before's. */
   if (last->xfb_info) {
      const size_t size = nir_xfb_info_size(last->xfb_info->output_count);
      gs->xfb_info = ralloc_size(gs, size);
      memcpy(gs->xfb_info, last->xfb_info, size);
   }
   gs->info.clip_distance_array_size = last->info.clip_distance_array_size;
   gs->info.cull_distance_array_size = last->info.cull_distance_array_size;
   return gs;
}

struct wvk_shader *
wvk_shader_cull_geometry(struct wvk_device *dev, struct wvk_shader *last, unsigned input)
{
   const int k = input == MESA_PRIM_POINTS            ? 0
                 : input == MESA_PRIM_LINES           ? 1
                 : input == MESA_PRIM_TRIANGLES       ? 2
                 : input == MESA_PRIM_LINES_ADJACENCY ? 3
                 : input == MESA_PRIM_TRIANGLES_ADJACENCY ? 4
                                                         : -1;
   if (k < 0 || !last || !last->source)
      return NULL;
   struct wvk_shader_source *src = last->source;
   simple_mtx_lock(&src->lock);
   if (!last->cull_gs[k]) {
      struct blob_reader reader;
      blob_reader_init(&reader, src->nir.data, src->nir.size);
      nir_shader *nir = nir_deserialize(NULL, &wvk_device_physical(dev)->nir_options, &reader);
      nir_shader *gs = nir ? cull_geometry_nir(nir, (enum mesa_prim)input) : NULL;
      ralloc_free(nir);
      struct vk_shader_compile_info info = {
         .stage = MESA_SHADER_GEOMETRY,
         .nir = gs,
      };
      struct wvk_shader_source *gs_src = gs ? source_create(&info) : NULL;
      struct vk_shader *shell = NULL;
      if (gs_src && geometry_shell(dev, &info, NULL, &shell) == VK_SUCCESS) {
         wvk_shader_from_vk(shell)->source = gs_src;
         last->cull_gs[k] = wvk_shader_from_vk(shell);
      } else {
         if (gs_src)
            source_destroy(dev, gs_src);
         else
            ralloc_free(gs);
         mesa_logw_once("cull distances, whose geometry shader could not be made");
      }
   }
   simple_mtx_unlock(&src->lock);
   return last->cull_gs[k];
}

/* Whether a shader may write a storage image without a format, which its
 * draws and dispatches compile variants for (format_storage_images). */
static bool
has_unformatted_images(const nir_shader *nir)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_image) {
      if (var->data.image.format == PIPE_FORMAT_NONE && !(var->data.access & ACCESS_NON_WRITEABLE))
         return true;
   }
   return false;
}

/* Whether a shader has float cubes, which a non-seamless sampler would
 * have a variant sample (key.non_seamless). */
static bool
has_float_cubes(const nir_shader *nir)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform) {
      const struct glsl_type *type = glsl_without_array(var->type);
      if ((glsl_type_is_sampler(type) || glsl_type_is_texture(type)) &&
          glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_CUBE && glsl_get_sampler_result_type(type) == GLSL_TYPE_FLOAT)
         return true;
   }
   return false;
}

/* Whether a shader has 2D textures or storage images, a 2D view of a 3D
 * image could be bound at (key.views_3d). */
static bool
has_flat_views(const nir_shader *nir)
{
   nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image) {
      const struct glsl_type *type = glsl_without_array(var->type);
      if ((glsl_type_is_sampler(type) || glsl_type_is_texture(type) || glsl_type_is_image(type)) &&
          glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_2D && !glsl_sampler_type_is_array(type))
         return true;
   }
   return false;
}

/* The YCbCr conversion of an immutable sampler of the layout's, which
 * sampling through is a sample of each plane (nir_vk_lower_ycbcr_tex). */
static const struct vk_ycbcr_conversion_state *
ycbcr_conversion_lookup(const void *data, uint32_t set, uint32_t binding, uint32_t array_index)
{
   const struct vk_shader_compile_info *info = data;
   if (set >= info->set_layout_count || !info->set_layouts[set])
      return NULL;
   const struct wvk_descriptor_set_layout *layout =
      container_of(info->set_layouts[set], struct wvk_descriptor_set_layout, vk);
   if (binding >= layout->binding_count)
      return NULL;
   const struct wvk_descriptor_set_binding_layout *bl = &layout->bindings[binding];
   if (!bl->immutable_samplers || array_index >= bl->count || !bl->immutable_samplers[array_index])
      return NULL;
   const struct vk_ycbcr_conversion *conversion = bl->immutable_samplers[array_index]->vk.ycbcr_conversion;
   return conversion ? &conversion->state : NULL;
}

static void compile_digest(struct wvk_device *dev, const struct vk_shader_compile_info *info,
                           const struct wvk_shader_source *src, const struct vk_graphics_pipeline_state *state,
                           const struct vk_features *features, blake3_hash out);
static struct wvk_shader *cached_variant(struct wvk_device *dev, const blake3_hash digest);
static void cache_variant(struct wvk_device *dev, const blake3_hash digest, const struct wvk_shader *variant);

/* Whether a shader has as many storage and texel buffers as WebGPU binds
 * at most a stage, with the driver's: a dispatch may merge them into the
 * bindings of their WGPUBuffers (wvk_shader_key.merge_binding), in a
 * variant of its source. */
static bool
many_buffers(const nir_shader *nir)
{
   unsigned count = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ssbo | nir_var_uniform | nir_var_image) {
      const struct glsl_type *type = glsl_without_array(var->type);
      if (var->data.mode == nir_var_mem_ssbo ||
          ((glsl_type_is_texture(type) || glsl_type_is_image(type) || glsl_type_is_sampler(type)) &&
           glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_BUF))
         count += MAX2(glsl_get_aoa_size(var->type), 1);
   }
   return count >= 7;
}

static VkResult
wvk_compile(struct vk_device *vk_dev, uint32_t shader_count, struct vk_shader_compile_info *infos,
            const struct vk_graphics_pipeline_state *state, const struct vk_features *enabled_features,
            const VkAllocationCallbacks *pAllocator, struct vk_shader **shaders_out)
{
   struct wvk_device *dev = container_of(vk_dev, struct wvk_device, vk);
   nir_shader *vs = NULL, *fs = NULL;
   /* The sources first, as the application's shaders are: variants are
    * of those, linked to whatever they are drawn with. */
   struct wvk_shader_source *sources[MESA_VK_MAX_GRAPHICS_PIPELINE_STAGES] = { NULL };
   for (uint32_t i = 0; i < shader_count; ++i) {
      /* Sampling through YCbCr conversions, a plane at a time, before the
       * sources keep it: their layouts have no samplers. */
      NIR_PASS(_, infos[i].nir, nir_vk_lower_ycbcr_tex, ycbcr_conversion_lookup, &infos[i]);
      if (infos[i].stage == MESA_SHADER_VERTEX)
         vs = infos[i].nir;
      else if (infos[i].stage == MESA_SHADER_FRAGMENT)
         fs = infos[i].nir;
      /* And a compute shader's, where its variants are of the formats of
       * storage images it has none for. */
      if ((infos[i].stage == MESA_SHADER_VERTEX || infos[i].stage == MESA_SHADER_FRAGMENT ||
           infos[i].stage == MESA_SHADER_GEOMETRY || infos[i].stage == MESA_SHADER_TESS_CTRL ||
           infos[i].stage == MESA_SHADER_TESS_EVAL || infos[i].stage == MESA_SHADER_MESH ||
           infos[i].stage == MESA_SHADER_TASK || has_unformatted_images(infos[i].nir) ||
           many_buffers(infos[i].nir) ||
           (dev->vk.enabled_features.nonSeamlessCubeMap && has_float_cubes(infos[i].nir)) ||
           ((dev->vk.enabled_features.image2DViewOf3D || dev->vk.enabled_features.sampler2DViewOf3D) &&
            has_flat_views(infos[i].nir))) &&
          i < ARRAY_SIZE(sources))
         sources[i] = source_create(&infos[i]);
   }
   if (vs && fs)
      link_interpolation(vs, fs);
   for (uint32_t i = 0; i < shader_count; ++i) {
      const bool shell = infos[i].stage == MESA_SHADER_GEOMETRY || infos[i].stage == MESA_SHADER_TESS_CTRL ||
                         infos[i].stage == MESA_SHADER_TESS_EVAL || infos[i].stage == MESA_SHADER_MESH ||
                         infos[i].stage == MESA_SHADER_TASK;
      /* A pipeline's shader alike of another's, of the device's cache:
       * the CTS makes pipelines of one pair over and over. */
      blake3_hash digest;
      const bool digested = !shell && i < ARRAY_SIZE(sources) && sources[i] && (!pAllocator || pAllocator == &dev->vk.alloc);
      struct wvk_shader *cached = NULL;
      if (digested) {
         compile_digest(dev, &infos[i], sources[i], state, enabled_features, digest);
         cached = cached_variant(dev, digest);
      }
      VkResult result;
      if (cached) {
         ralloc_free(infos[i].nir);
         shaders_out[i] = &cached->vk;
         result = VK_SUCCESS;
      } else {
         result = shell ? geometry_shell(dev, &infos[i], pAllocator, &shaders_out[i])
                        : compile_one(dev, &infos[i], state, NULL, pAllocator, &shaders_out[i]);
      }
      if (result != VK_SUCCESS) {
         /* compile consumes every NIR, whatever happens. */
         for (uint32_t j = i + 1; j < shader_count; ++j)
            ralloc_free(infos[j].nir);
         for (uint32_t j = 0; j < i; ++j) {
            wvk_shader_destroy(vk_dev, shaders_out[j], pAllocator);
            shaders_out[j] = NULL;
         }
         for (uint32_t j = i; j < shader_count && j < ARRAY_SIZE(sources); ++j) {
            if (sources[j])
               source_destroy(dev, sources[j]);
         }
         return result;
      }
      if (i < ARRAY_SIZE(sources)) {
         struct wvk_shader *shader = wvk_shader_from_vk(shaders_out[i]);
         /* A cached one has its own source, made again with it. */
         if (cached) {
            if (sources[i])
               source_destroy(dev, sources[i]);
         } else {
            shader->source = sources[i];
            if (digested)
               cache_variant(dev, digest, shader);
         }
      }
   }
   return VK_SUCCESS;
}

/* What a pipeline's shader is compiled of, for the device's cache of them
 * (cached_variant): its source -- the layouts, flags, robustness -- its
 * NIR as linked with the others', the push constants, the pipeline state
 * it reads (wvk_hash_state), and its immutable samplers' conversions. */
static void
compile_digest(struct wvk_device *dev, const struct vk_shader_compile_info *info, const struct wvk_shader_source *src,
               const struct vk_graphics_pipeline_state *state, const struct vk_features *features, blake3_hash out)
{
   struct blob blob;
   blob_init(&blob);
   blob_write_uint32(&blob, 0xba5e0000u | info->stage);
   source_serialize(src, &blob);
   nir_serialize(&blob, info->nir, false);
   blob_write_uint32(&blob, info->push_constant_range_count);
   if (info->push_constant_range_count)
      blob_write_bytes(&blob, info->push_constant_ranges,
                       info->push_constant_range_count * sizeof(*info->push_constant_ranges));
   for (uint32_t g = 0; g < info->set_layout_count; ++g) {
      const struct wvk_descriptor_set_layout *l =
         info->set_layouts[g] ? container_of(info->set_layouts[g], struct wvk_descriptor_set_layout, vk) : NULL;
      for (uint32_t b = 0; l && b < l->binding_count; ++b) {
         const struct wvk_descriptor_set_binding_layout *bl = &l->bindings[b];
         for (uint32_t e = 0; bl->immutable_samplers && e < bl->count; ++e) {
            const struct vk_ycbcr_conversion *c = bl->immutable_samplers[e] ? bl->immutable_samplers[e]->vk.ycbcr_conversion
                                                                             : NULL;
            blob_write_uint8(&blob, c != NULL);
            if (c)
               blob_write_bytes(&blob, &c->state, sizeof(c->state));
         }
      }
   }
   blake3_hash state_hash;
   /* Shader objects' compiles are given no features: the device's. */
   wvk_hash_state(&wvk_device_physical(dev)->vk, state, features ? features : &dev->vk.enabled_features,
                  mesa_to_vk_shader_stage(info->stage), state_hash);
   blob_write_bytes(&blob, state_hash, sizeof(state_hash));
   _mesa_blake3_compute(blob.data, blob.size, out);
   blob_finish(&blob);
}

/* A variant of `base` for `key`, compiled from its source. */
static struct wvk_shader *
compile_variant(struct wvk_device *dev, struct wvk_shader *base, const struct wvk_shader_key *key,
                const struct vk_vertex_input_state *vi)
{
   const struct wvk_shader_source *src = base->source;
   const mesa_shader_stage stage = base->vk.stage;
   struct blob_reader reader;
   blob_reader_init(&reader, src->nir.data, src->nir.size);
   nir_shader *nir = nir_deserialize(NULL, &wvk_device_physical(dev)->nir_options, &reader);
   if (!nir)
      return NULL;

   struct vk_multisample_state ms = { 0 };
   struct vk_graphics_pipeline_state state = { 0 };
   if (stage == MESA_SHADER_GEOMETRY || stage == MESA_SHADER_MESH)
      place_primitive_shading_rate(nir);
   /* A geometry shader's draw after it: a vertex shader of its outputs. */
   if ((stage == MESA_SHADER_GEOMETRY && key->geometry == 2) || (stage == MESA_SHADER_TESS_EVAL && key->tess == 2)) {
      geometry_vertex_shader(nir, key);
      if (key->clip_varying)
         write_clip_varyings(nir, key->clip_varying - 1, key->clip_slots);
      match_fragment_inputs(nir, key->fs_inputs);
   }
   /* A mesh shader's: a vertex shader of its records. */
   if (stage == MESA_SHADER_MESH && key->mesh == 2) {
      mesh_vertex_shader(nir, key);
      if (key->clip_varying)
         write_clip_varyings(nir, key->clip_varying - 1, key->clip_slots);
      match_fragment_inputs(nir, key->fs_inputs);
   }
   if (stage == MESA_SHADER_VERTEX) {
      if (key->clip_varying && !key->runs)
         write_clip_varyings(nir, key->clip_varying - 1, key->clip_slots);
      if (key->fsr_varying)
         lower_primitive_shading_rate(nir, key->fsr_varying);
      match_fragment_inputs(nir, key->fs_inputs);
      state.vi = vi;
   } else if (stage == MESA_SHADER_FRAGMENT) {
      ms.rasterization_samples = key->samples ? key->samples : 4;
      ms.alpha_to_one_enable = key->alpha_to_one;
      ms.alpha_to_coverage_enable = key->by_alpha;
      ms.sample_shading_enable = base->per_sample;
      ms.min_sample_shading = base->per_sample ? 1.0f : 0.0f;
      state.ms = &ms;
   }
   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .flags = src->flags,
      .next_stage_mask = src->next_stage_mask,
      .nir = nir,
      .robustness = &src->robustness,
      .set_layout_count = src->set_layout_count,
      .set_layouts = src->vk_layouts,
   };
   struct vk_shader *out;
   if (compile_one(dev, &info, &state, key, NULL, &out) != VK_SUCCESS)
      return NULL;
   struct wvk_shader *variant = wvk_shader_from_vk(out);
   if (stage == MESA_SHADER_VERTEX || key->geometry == 2 || key->tess == 2 || key->mesh == 2)
      memcpy(variant->key.fs_inputs, key->fs_inputs, sizeof(key->fs_inputs));
   return variant;
}

static struct wvk_shader *variant_for(struct wvk_device *dev, struct wvk_shader *shader,
                                      const struct wvk_shader_key *key, const struct vk_vertex_input_state *vi);
static bool key_image_formats(const struct wvk_shader *shader, const struct wvk_bound_views *views,
                              struct wvk_shader_key *key);

struct wvk_shader *
wvk_shader_geometry_variant(struct wvk_device *dev, struct wvk_shader *gs, unsigned kind, unsigned vs_vars,
                            const struct wvk_shader *other, const struct vk_dynamic_graphics_state *dyn,
                            bool after_tess, bool points, uint32_t stats)
{
   (void)dyn;
   if (!gs || !gs->source)
      return NULL;
   struct wvk_shader_key key;
   memset(&key, 0, sizeof(key));
   key.geometry = kind;
   if (kind == 1) {
      key.vs_vars = vs_vars;
      key.after_tess = after_tess;
      key.stats = (stats & (VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT |
                            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
                            BITFIELD_RANGE(WVK_COUNTER_PRIMITIVES(0), 4))) != 0;
      if (key.stats && gs->gs_streams > 1)
         key.raster_stream = MIN2(dyn->rs.rasterization_stream, 3);
      key.provoking_last = dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
   } else if (other) {
      memcpy(key.fs_inputs, other->varyings, sizeof(key.fs_inputs));
      key.primitive_id = other->key.primitive_id;
      key.clip_varying = other->key.clip_varying;
      key.clip_slots = other->key.clip_slots;
      /* And what the fragment shader reads of the primitive's vertices. */
      key.bary = other->key.bary;
      key.bary_uses = other->key.bary ? other->bary_uses : 0;
      key.per_vertex = other->key.per_vertex;
      key.per_vertex_mask = other->key.per_vertex ? other->per_vertex_mask : 0;
      /* Whose lists begin at their last vertex then (lower_geometry). */
      if (key.bary || key.per_vertex)
         key.provoking_last = dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
   }
   /* The draw's varyings, of the stream it rasterizes. */
   if (kind == 2 && gs->gs_streams > 1)
      key.raster_stream = MIN2(dyn->rs.rasterization_stream, 3);
   /* Points as quads of the size it gives them (expand_points). */
   if (kind == 2 && points) {
      key.points = 1;
      key.point_coord = other ? other->key.point_coord : 0;
   }
   struct wvk_shader *variant = variant_for(dev, gs, &key, NULL);
   return variant != gs ? variant : NULL;
}

struct wvk_shader *
wvk_shader_tess_variant(struct wvk_device *dev, struct wvk_shader *shader, unsigned kind, unsigned vs_vars,
                        unsigned patch_vars, unsigned patch_vertices, const struct wvk_shader *other, bool points)
{
   if (!shader || !shader->source)
      return NULL;
   struct wvk_shader_key key;
   memset(&key, 0, sizeof(key));
   key.tess = kind;
   if (kind == 1) {
      key.vs_vars = vs_vars;
      key.patch_vars = patch_vars;
      key.patch_vertices = patch_vertices;
   } else if (other) {
      memcpy(key.fs_inputs, other->varyings, sizeof(key.fs_inputs));
      key.primitive_id = other->key.primitive_id;
      key.clip_varying = other->key.clip_varying;
      key.clip_slots = other->key.clip_slots;
   }
   if (kind == 2 && points) {
      key.points = 1;
      key.point_coord = other ? other->key.point_coord : 0;
   }
   struct wvk_shader *variant = variant_for(dev, shader, &key, NULL);
   return variant != shader ? variant : NULL;
}

struct wvk_shader *
wvk_shader_mesh_variant(struct wvk_device *dev, struct wvk_shader *shader, unsigned kind, bool after_task,
                        const struct wvk_shader *other, const struct vk_dynamic_graphics_state *dyn, uint32_t stats,
                        const struct wvk_bound_views *views)
{
   if (!shader || !shader->source)
      return NULL;
   struct wvk_shader_key key;
   memset(&key, 0, sizeof(key));
   /* The descriptors bound, as a draw's shaders' variants have them. */
   if (views)
      key_image_formats(shader, views, &key);
   if (shader->vk.stage == MESA_SHADER_TASK) {
      key.task = 1;
      key.stats = (stats & VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT) != 0;
   } else if (kind == 1) {
      key.mesh = 1;
      key.after_task = after_task;
      key.stats = (stats & (VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT |
                            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                            VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
                            BITFIELD_BIT(WVK_COUNTER_MESH_PRIMITIVES))) != 0;
   } else {
      key.mesh = 2;
      if (other) {
         memcpy(key.fs_inputs, other->varyings, sizeof(key.fs_inputs));
         key.primitive_id = other->key.primitive_id;
         key.clip_varying = other->key.clip_varying;
         key.clip_slots = other->key.clip_slots;
         /* And what the fragment shader reads of the primitive's vertices. */
         key.bary = other->key.bary;
         key.bary_uses = other->key.bary ? other->bary_uses : 0;
         key.per_vertex = other->key.per_vertex;
         key.per_vertex_mask = other->key.per_vertex ? other->per_vertex_mask : 0;
      }
      key.provoking_last = dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
      /* Points as quads of the size it gives them (expand_points). */
      if (wvk_shader_mesh_quads(shader, dyn->rs.rasterizer_discard_enable)) {
         key.points = 1;
         key.point_coord = other ? other->key.point_coord : 0;
      }
   }
   struct wvk_shader *variant = variant_for(dev, shader, &key, NULL);
   return variant != shader ? variant : NULL;
}

/* The formats of the views bound where the shader has storage images
 * without one into `key`, the shader's own where none is bound; and which
 * of its cubes non-seamless samplers sample. Whether they are the shader's. */
static bool
key_image_formats(const struct wvk_shader *shader, const struct wvk_bound_views *views, struct wvk_shader_key *key)
{
   bool same = true;
   for (uint32_t i = 0; i < shader->unformatted_count; ++i) {
      const uint32_t f = views && views->image_formats[i] ? views->image_formats[i] : shader->key.image_format[i];
      key->image_format[i] = f;
      same &= f == shader->key.image_format[i];
   }
   /* And the cubes non-seamless samplers sample, and the 2D views of 3D
    * images bound. */
   key->non_seamless = views ? views->non_seamless : shader->key.non_seamless;
   same &= key->non_seamless == shader->key.non_seamless;
   key->views_3d = views ? views->views_3d : shader->key.views_3d;
   same &= key->views_3d == shader->key.views_3d;
   /* And whether a sampler bound reduces. */
   key->reduces = views ? views->reduces : shader->key.reduces;
   same &= key->reduces == shader->key.reduces;
   /* And whether a view bound has a minimum LOD. */
   key->min_lods = views ? views->min_lods : shader->key.min_lods;
   same &= key->min_lods == shader->key.min_lods;
   /* And its buffers merged into their WGPUBuffers' bindings. */
   if (views) {
      key->merge_count = views->merge_count;
      memcpy(key->merge_slot, views->merge_slot, sizeof(key->merge_slot));
      memcpy(key->merge_binding, views->merge_binding, sizeof(key->merge_binding));
   } else {
      key->merge_count = shader->key.merge_count;
      memcpy(key->merge_slot, shader->key.merge_slot, sizeof(key->merge_slot));
      memcpy(key->merge_binding, shader->key.merge_binding, sizeof(key->merge_binding));
   }
   same &= key->merge_count == shader->key.merge_count &&
           !memcmp(key->merge_slot, shader->key.merge_slot, sizeof(key->merge_slot)) &&
           !memcmp(key->merge_binding, shader->key.merge_binding, sizeof(key->merge_binding));
   return same;
}

struct wvk_shader *
wvk_shader_draw_variant(struct wvk_device *dev, struct wvk_shader *shader, const struct wvk_shader *other,
                        const struct vk_dynamic_graphics_state *dyn, unsigned samples, bool has_depth,
                        const VkFormat *color_formats, const struct wvk_bound_views *views, enum wvk_draw_shape shape,
                        unsigned runs, uint32_t stats)
{
   bool points = shape == WVK_DRAW_POINTS;
   if (!shader || !shader->source)
      return shader;

   struct wvk_shader_key key;
   memset(&key, 0, sizeof(key));
   const bool images = key_image_formats(shader, views, &key);
   struct vk_vertex_input_state vi;
   if (shader->vk.stage == MESA_SHADER_VERTEX) {
      /* The strides the draw has, which may be dynamic. */
      vi = *dyn->vi;
      u_foreach_bit(b, vi.bindings_valid)
         vi.bindings[b].stride = dyn->vi_binding_strides[b];
      /* Its compute shader doing its storage writes, which reads every
       * attribute itself (run_vertices). */
      if (runs) {
         key.runs = runs;
         key.pulled = pull_key(shader, &vi, true);
         return variant_for(dev, shader, &key, &vi);
      }
      /* Wide lines as quads (expand_lines). */
      if (other) {
         key.clip_varying = other->key.clip_varying;
         key.clip_slots = other->key.clip_slots;
         key.fsr_varying = other->key.fsr_varying;
      }
      if (shape == WVK_DRAW_LINES || shape == WVK_DRAW_LINES_PLACED) {
         key.lines = 1;
         key.line_coord = other ? other->key.line_coord : 0;
         if (other)
            memcpy(key.fs_inputs, other->varyings, sizeof(key.fs_inputs));
         key.pulled = pull_key(shader, &vi, true);
         return variant_for(dev, shader, &key, &vi);
      }
      /* Points as quads where it gives them a size, and gl_PointCoord where
       * the fragment shader reads it (expand_points). */
      points &= shader->writes_point_size;
      if (points) {
         key.points = 1;
         key.point_coord = other ? other->key.point_coord : 0;
      }
      key.pulled = pull_key(shader, &vi, points);
      if (images && key.pulled == shader->key.pulled && !points && !shader->key.points &&
          !key.clip_varying && !key.fsr_varying && varyings_match(shader, other))
         return shader;
      if (other)
         memcpy(key.fs_inputs, other->varyings, sizeof(key.fs_inputs));
   } else if (shader->vk.stage == MESA_SHADER_FRAGMENT) {
      key.alpha_to_one = dyn->ms.alpha_to_one_enable;
      key.by_alpha = dyn->ms.alpha_to_coverage_enable && (key.alpha_to_one || shader->own_mask || samples <= 1);
      key.samples = shader->uses_samples || key.by_alpha ? samples : 0;
      key.no_depth = shader->source_writes_depth && !has_depth;
      key.stats = (stats & VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT) != 0;
      key.occlusion = stats >> 24;
      /* Its colour outputs at their attachments' locations
       * (dynamicRenderingLocalRead), of the attachments the pass has, and
       * which of them it writes. */
      uint32_t outputs = shader->io_mask;
      bool identity = true;
      for (uint32_t i = 0; i < 8; ++i) {
         const bool attached = color_formats && color_formats[i];
         key.color_map[i] = attached ? dyn->cal.color_map[i] : MESA_VK_ATTACHMENT_UNUSED;
         identity &= !attached || key.color_map[i] == i;
      }
      if (identity) {
         memset(key.color_map, 0, sizeof(key.color_map));
      } else {
         key.color_remapped = 1;
         outputs = 0;
         for (uint32_t i = 0; i < 8; ++i) {
            if (key.color_map[i] != MESA_VK_ATTACHMENT_UNUSED && (shader->io_mask & BITFIELD_BIT(key.color_map[i])))
               outputs |= BITFIELD_BIT(i);
         }
      }
      /* The colour attachments it reads as they are, where the device
       * fetches from the framebuffer: those at the locations of its tile
       * image reads, and those the input attachment map has of the input
       * attachments it reads -- the pass's own, which the texture of a
       * copy made before the draw would be else. */
      memset(key.fetch_format, 0, sizeof(key.fetch_format));
      memset(key.fetch_input, 0, sizeof(key.fetch_input));
      if (color_formats && (shader->tile_reads || shader->input_reads) &&
          wvk_physical_device_has_feature(wvk_device_physical(dev), WGPUFeatureName_FramebufferFetch)) {
         for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t location = key.color_remapped ? key.color_map[i] : i;
            const uint8_t input = dyn->ial.color_map[i];
            const bool tile = location < 8 && (shader->tile_reads & BITFIELD_BIT(location));
            const bool read = input < 8 && (shader->input_reads & BITFIELD_BIT(input));
            if (color_formats[i] && (tile || read) && wvk_nir_fetchable(wvk_device_physical(dev), color_formats[i])) {
               key.fetch_format[i] = color_formats[i];
               key.fetch_input[i] = read ? input + 1 : 0;
            }
         }
      }
      /* Coarse shading, where the draw's rate is not 1x1's alone
       * (wvk_nir_fsr.c): not with what the device shades at 1x1 with, of
       * the shader's or the pipeline's -- sample shading, an API sample
       * mask. The primitive's rate a varying: a geometry or mesh shader's
       * where it records it (shading_rate_location), a vertex shader's
       * at the last location free, which the others below are not at. */
      const uint32_t all_samples = BITFIELD_MASK(MAX2(samples, 1));
      const struct vk_features *features = &dev->vk.enabled_features;
      if ((features->pipelineFragmentShadingRate || features->primitiveFragmentShadingRate ||
           features->attachmentFragmentShadingRate) &&
          !vk_fragment_shading_rate_is_disabled(&dyn->fsr) &&
          !shader->fsr_1x1 && !shader->per_sample && (dyn->ms.sample_mask & all_samples) == all_samples) {
         key.fsr = 1;
         if (dyn->fsr.combiner_ops[1] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR && views)
            key.fsr_attachment = views->fsr_attachment;
         if (dyn->fsr.combiner_ops[0] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR && other &&
             other->writes_shading_rate) {
            if (other->vk.stage == MESA_SHADER_VERTEX) {
               for (int i = 30; i >= 0 && !key.fsr_varying; --i) {
                  if (!shader->varyings[i])
                     key.fsr_varying = i + 1;
               }
            } else if ((other->vk.stage == MESA_SHADER_GEOMETRY || other->vk.stage == MESA_SHADER_MESH) &&
                       other->shading_rate_location && !shader->varyings[other->shading_rate_location - 1]) {
               key.fsr_varying = other->shading_rate_location;
            }
         }
      }
      /* After a vertex shader alone, WebGPU's primitive_index where the
       * device has it -- two triangles a point's or line's quad. Not after
       * a tessellation evaluation shader, whose primitives are its
       * patches'. */
      if ((!other || other->vk.stage == MESA_SHADER_VERTEX) && (shader->point_state & 4) &&
          wvk_physical_device_has_feature(wvk_device_physical(dev), WGPUFeatureName_PrimitiveIndex))
         key.primitive_index = shape != WVK_DRAW_PRIMITIVES ? 2 : 1;
      /* After a geometry shader: gl_PrimitiveID a varying, at the first
       * location it has no input at. */
      if (other && (other->vk.stage == MESA_SHADER_GEOMETRY || other->vk.stage == MESA_SHADER_MESH) &&
          (shader->point_state & 4)) {
         for (uint32_t i = 0; i < WVK_MAX_VARYINGS && !key.primitive_id; ++i) {
            if (!shader->varyings[i] && i + 1 != key.fsr_varying)
               key.primitive_id = i + 1;
         }
      }
      /* Its clip and cull distances: vec4 varyings at the first
       * locations it has no input at, in a row. */
      if (shader->clip_inputs) {
         const unsigned slots = DIV_ROUND_UP(shader->clip_inputs, 4);
         for (uint32_t i = 0; i + slots <= WVK_MAX_VARYINGS && !key.clip_varying; ++i) {
            bool free = true;
            for (uint32_t j = 0; j < slots; ++j)
               free &= !shader->varyings[i + j] && i + j + 1 != key.primitive_id && i + j + 1 != key.fsr_varying;
            if (free) {
               key.clip_varying = i + 1;
               key.clip_slots = slots;
            }
         }
      }
      /* A point's quad: gl_PointCoord at the first location it has no
       * input at, and facing front, as a line's does. */
      if (shape != WVK_DRAW_PRIMITIVES && shader->point_state) {
         key.points = 1;
         for (uint32_t i = 0; points && (shader->point_state & 1) && i < WVK_MAX_VARYINGS && !key.point_coord; ++i) {
            if (!shader->varyings[i] && i + 1 != key.primitive_id && i + 1 != key.fsr_varying &&
                (!key.clip_varying || i + 1 < key.clip_varying || i + 1 >= key.clip_varying + key.clip_slots))
               key.point_coord = i + 1;
         }
      }
      /* A line's that is stippled or smooth: where on the line fragments
       * are, at the first location free after those. */
      for (uint32_t i = 0; shape == WVK_DRAW_LINES_PLACED && i < WVK_MAX_VARYINGS && !key.line_coord; ++i) {
         if (!shader->varyings[i] && i + 1 != key.primitive_id && i + 1 != key.point_coord &&
             i + 1 != key.fsr_varying && (!key.clip_varying || i + 1 < key.clip_varying || i + 1 >= key.clip_varying + key.clip_slots))
            key.line_coord = i + 1;
      }
      /* Its barycentric coordinates and inputs of each vertex: at the first
       * locations free after those, in a row each. */
      if (shader->bary_uses || shader->per_vertex_mask) {
         /* Not where it reads each vertex's inputs from, which the vertex
          * shader writes as it is. */
         uint32_t taken = shader->per_vertex_mask;
         for (uint32_t i = 0; i < WVK_MAX_VARYINGS; ++i) {
            if (shader->varyings[i] || i + 1 == key.primitive_id || i + 1 == key.point_coord ||
                i + 1 == key.line_coord || i + 1 == key.fsr_varying ||
                (key.clip_varying && i + 1 >= key.clip_varying && i + 1 < key.clip_varying + key.clip_slots))
               taken |= BITFIELD_BIT(i);
         }
         const unsigned runs[2] = { util_bitcount(shader->bary_uses), 3 * util_bitcount(shader->per_vertex_mask) };
         uint8_t *at[2] = { &key.bary, &key.per_vertex };
         for (unsigned r = 0; r < 2; ++r) {
            for (uint32_t i = 0; runs[r] && i + runs[r] <= WVK_MAX_VARYINGS && !*at[r]; ++i) {
               if (!(taken & BITFIELD_RANGE(i, runs[r]))) {
                  *at[r] = i + 1;
                  taken |= BITFIELD_RANGE(i, runs[r]);
               }
            }
         }
         if ((shader->bary_uses && !key.bary) || (shader->per_vertex_mask && !key.per_vertex))
            mesa_logw_once("barycentric coordinates or inputs of each vertex past the varyings there are");
      }
      /* The logic op, where it changes anything: COPY is the output as it
       * is. On a single-sampled pass, whose attachments are copied texel
       * for texel; a multisampled one would need each sample's. */
      if (dyn->cb.logic_op_enable && dyn->cb.logic_op != VK_LOGIC_OP_COPY && color_formats) {
         if (samples > 1) {
            mesa_logw_once("a logic op on a multisampled pass, which is not done");
         } else {
            for (uint32_t i = 0; i < 8; ++i) {
               if (color_formats[i] && (outputs & BITFIELD_BIT(i)) &&
                   wvk_format_takes_logic_op(color_formats[i])) {
                  key.logic_format[i] = color_formats[i];
                  key.logic_op = dyn->cb.logic_op + 1u;
               }
            }
         }
      }
      /* Blending WebGPU's cannot be, on a single-sampled pass as a logic
       * op: every attachment whose colour factors use CONSTANT_ALPHA
       * where another's (or its own) use CONSTANT_COLOR, which WebGPU's
       * one blend constant cannot both be. */
      /* And every advanced one (VK_EXT_blend_operation_advanced). */
      uint32_t advanced = 0;
      for (uint32_t i = 0; color_formats && !dyn->cb.logic_op_enable && i < MIN2(dyn->cb.attachment_count, 8); ++i) {
         const struct vk_color_blend_attachment_state *a = &dyn->cb.attachments[i];
         if (a->blend_enable && a->write_mask && (outputs & dyn->cb.color_write_enables & BITFIELD_BIT(i)) &&
             a->color_blend_op >= VK_BLEND_OP_ZERO_EXT)
            advanced |= BITFIELD_BIT(i);
      }
      const uint32_t blends = (color_formats && !dyn->cb.logic_op_enable
                                  ? wvk_shader_blend_mask(dyn, outputs & dyn->cb.color_write_enables)
                                  : 0) |
                              advanced;
      if (blends && samples > 1)
         key.samples = samples;
      u_foreach_bit(i, blends) {
         const struct vk_color_blend_attachment_state *a = &dyn->cb.attachments[i];
         if (!color_formats[i])
            continue;
         key.blend_mask |= BITFIELD_BIT(i);
         key.blend_equation[i] =
            (advanced & BITFIELD_BIT(i))
               ? wvk_blend_advanced(vk_advanced_blend_op_to_pipe(a->color_blend_op), a->src_premultiplied,
                                    a->dst_premultiplied, vk_blend_overlap_to_pipe(a->blend_overlap))
               : wvk_blend_equation(a->src_color_blend_factor, a->dst_color_blend_factor, a->color_blend_op,
                                    a->src_alpha_blend_factor, a->dst_alpha_blend_factor, a->alpha_blend_op);
         key.logic_format[i] = color_formats[i];
      }
      /* The discard rectangle test, of the rectangles the draw's data has. */
      key.discard_rects = dyn->dr.enable;
      /* The depth bounds test, where there is depth to test: against a
       * copy of a single-sampled attachment, texel for texel. */
      if (dyn->ds.depth.bounds_test.enable && has_depth) {
         if (samples > 1)
            mesa_logw_once("a depth bounds test on a multisampled pass, which is not done");
         else
            key.depth_bounds = 1;
      }
      if (key_equal(&key, &shader->key))
         return shader;
   } else {
      return shader;
   }
   return variant_for(dev, shader, &key, &vi);
}

/* What a variant of `base` for `key` is of: its source, serialized, the key,
 * and the sample shading its pipeline had. */
static void
variant_digest(struct wvk_shader *base, const struct wvk_shader_key *key, blake3_hash out)
{
   struct wvk_shader_source *src = base->source;
   if (!src->digested) {
      struct blob blob;
      blob_init(&blob);
      source_serialize(src, &blob);
      _mesa_blake3_compute(blob.data, blob.size, src->digest);
      blob_finish(&blob);
      src->digested = true;
   }
   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, src->digest, sizeof(src->digest));
   _mesa_blake3_update(&ctx, key, sizeof(*key));
   const uint8_t more[2] = { base->per_sample, base->vk.stage };
   _mesa_blake3_update(&ctx, more, sizeof(more));
   _mesa_blake3_final(&ctx, out);
}

static VkResult wvk_shader_deserialize(struct vk_device *vk_dev, struct blob_reader *blob, uint32_t binary_version,
                                       const VkAllocationCallbacks *pAllocator, struct vk_shader **shader_out);
static bool wvk_shader_serialize(struct vk_device *vk_dev, const struct vk_shader *vk_shader, struct blob *blob);

/* The device's variant of `digest`, made again of its serialization, with
 * its id; or NULL. */
static struct wvk_shader *
cached_variant(struct wvk_device *dev, const blake3_hash digest)
{
   struct wvk_variant_cache *c = dev->variant_cache;
   if (!c)
      return NULL;
   struct wvk_shader *variant = NULL;
   simple_mtx_lock(&c->lock);
   struct hash_entry *he = _mesa_hash_table_search(c->table, digest);
   if (he) {
      const struct wvk_cached_variant *e = he->data;
      struct blob_reader reader;
      blob_reader_init(&reader, e->data, e->size);
      struct vk_shader *out;
      if (wvk_shader_deserialize(&dev->vk, &reader, WVK_SHADER_BINARY_VERSION, NULL, &out) == VK_SUCCESS) {
         variant = wvk_shader_from_vk(out);
         /* The cached one's id, whose pipelines it has: not its own. */
         shader_id_live(dev, variant->id, -1);
         variant->id = e->id;
         shader_id_live(dev, variant->id, 1);
      }
   }
   simple_mtx_unlock(&c->lock);
   return variant;
}

/* A variant kept for the device, where it can be made again of its
 * serialization: not of a geometry or tessellation stage, which is a
 * source's alone. */
static void
cache_variant(struct wvk_device *dev, const blake3_hash digest, const struct wvk_shader *variant)
{
   struct wvk_variant_cache *c = dev->variant_cache;
   if (!c || (variant->vk.stage != MESA_SHADER_VERTEX && variant->vk.stage != MESA_SHADER_FRAGMENT &&
              variant->vk.stage != MESA_SHADER_COMPUTE))
      return;
   struct blob blob;
   blob_init(&blob);
   if (!wvk_shader_serialize(&dev->vk, &variant->vk, &blob) || blob.out_of_memory) {
      blob_finish(&blob);
      return;
   }
   /* What is evicted, pruned of pipelines after if no live shader has the
    * id either (wvk_shader_destroy). */
   uint64_t evicted[16];
   uint32_t evicted_count = 0;
   simple_mtx_lock(&c->lock);
   if (!_mesa_hash_table_search(c->table, digest)) {
      struct wvk_cached_variant *e = &c->entries[c->next];
      c->next = (c->next + 1) % WVK_VARIANT_CACHE_SIZE;
      if (e->data) {
         _mesa_hash_table_remove_key(c->table, e->digest);
         c->bytes -= e->size;
         free(e->data);
         if (evicted_count < ARRAY_SIZE(evicted))
            evicted[evicted_count++] = e->id;
      }
      memcpy(e->digest, digest, sizeof(e->digest));
      e->id = variant->id;
      blob_finish_get_buffer(&blob, &e->data, &e->size);
      _mesa_hash_table_insert(c->table, e->digest, e);
      c->bytes += e->size;
      /* The oldest, from the next to be overwritten on, while over. */
      for (uint32_t i = 0; c->bytes > c->budget && i + 1 < WVK_VARIANT_CACHE_SIZE; ++i) {
         struct wvk_cached_variant *old = &c->entries[(c->next + i) % WVK_VARIANT_CACHE_SIZE];
         if (old == e || !old->data)
            continue;
         _mesa_hash_table_remove_key(c->table, old->digest);
         c->bytes -= old->size;
         free(old->data);
         old->data = NULL;
         old->size = 0;
         if (evicted_count < ARRAY_SIZE(evicted))
            evicted[evicted_count++] = old->id;
      }
   } else {
      blob_finish(&blob);
   }
   simple_mtx_unlock(&c->lock);
   for (uint32_t i = 0; i < evicted_count; ++i) {
      if (!shader_id_live(dev, evicted[i], 0) && !variant_cache_has(dev, evicted[i]))
         wvk_device_prune_pipelines(dev, evicted[i]);
   }
}

static bool
variant_cache_has(struct wvk_device *dev, uint64_t id)
{
   struct wvk_variant_cache *c = dev->variant_cache;
   if (!c)
      return false;
   bool has = false;
   simple_mtx_lock(&c->lock);
   for (uint32_t i = 0; i < WVK_VARIANT_CACHE_SIZE && !has; ++i)
      has = c->entries[i].data && c->entries[i].id == id;
   simple_mtx_unlock(&c->lock);
   return has;
}

/* The source's variant for `key`: made the first time. */
static struct wvk_shader *
variant_for(struct wvk_device *dev, struct wvk_shader *shader, const struct wvk_shader_key *k_in,
            const struct vk_vertex_input_state *vi)
{
   const struct wvk_shader_key key = *k_in;
   struct wvk_shader_source *src = shader->source;
   simple_mtx_lock(&src->lock);
   struct hash_entry *he = _mesa_hash_table_search(src->variants, &key);
   struct wvk_shader *variant = he ? he->data : NULL;
   if (!he) {
      /* A variant that failed is kept as none, not tried at every draw. */
      if (getenv("WINK_VK_VARIANT_LOG")) {
         const struct wvk_shader_key *own = &shader->key;
         log_dbg("%s shader %" PRIu64 " variant:%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s%s\n",
                 _mesa_shader_stage_to_string(shader->vk.stage), shader->id,
                 key.pulled != own->pulled ? " vertex input" : "",
                 memcmp(key.fs_inputs, own->fs_inputs, sizeof(key.fs_inputs)) ? " varyings" : "",
                 key.alpha_to_one != own->alpha_to_one || key.by_alpha != own->by_alpha ? " alpha" : "",
                 key.samples != own->samples ? " samples" : "",
                 key.no_depth != own->no_depth ? " depth" : "",
                 key.logic_op != own->logic_op || memcmp(key.logic_format, own->logic_format, sizeof(key.logic_format))
                    ? " logic op" : "",
                 key.depth_bounds != own->depth_bounds ? " depth bounds" : "",
                 key.discard_rects != own->discard_rects ? " discard rectangles" : "",
                 key.blend_mask != own->blend_mask ||
                       memcmp(key.blend_equation, own->blend_equation, sizeof(key.blend_equation))
                    ? " blending" : "",
                 memcmp(key.image_format, own->image_format, sizeof(key.image_format)) ? " image formats" : "",
                 key.line_coord != own->line_coord ? " line fragments" : "",
                 key.color_remapped != own->color_remapped ||
                       memcmp(key.color_map, own->color_map, sizeof(key.color_map))
                    ? " attachment locations" : "",
                 key.non_seamless != own->non_seamless ? " non-seamless cubes" : "",
                 key.reduces != own->reduces ? " reductions" : "",
                 key.min_lods != own->min_lods ? " min-lods" : "",
                 memcmp(key.fetch_format, own->fetch_format, sizeof(key.fetch_format)) ||
                       memcmp(key.fetch_input, own->fetch_input, sizeof(key.fetch_input))
                    ? " framebuffer fetch" : "",
                 key.fsr != own->fsr || key.fsr_varying != own->fsr_varying ||
                       key.fsr_attachment != own->fsr_attachment
                    ? " shading rate" : "");
      }
      const int64_t started = os_time_get_nano();
      blake3_hash digest;
      variant_digest(shader, &key, digest);
      variant = cached_variant(dev, digest);
      if (!variant) {
         variant = compile_variant(dev, shader, &key, vi);
         if (variant)
            cache_variant(dev, digest, variant);
      }
      if (getenv("WINK_VK_VARIANT_LOG"))
         log_dbg("variant made in %.2f ms\n", (os_time_get_nano() - started) / 1e6);
      if (!variant)
         mesa_logw_once("a shader's variant for a draw or dispatch failed to compile");
      struct wvk_shader_key *k = ralloc(src->variants, struct wvk_shader_key);
      if (k) {
         *k = key;
         _mesa_hash_table_insert(src->variants, k, variant);
      } else if (variant) {
         variant->vk.ops->destroy(&dev->vk, &variant->vk, NULL);
         variant = NULL;
      }
   }
   simple_mtx_unlock(&src->lock);
   return variant ? variant : shader;
}

struct wvk_shader *
wvk_shader_dispatch_variant(struct wvk_device *dev, struct wvk_shader *shader, const struct wvk_bound_views *views)
{
   if (!shader || !shader->source ||
       (!shader->unformatted_count && !shader->cube_sample_count && !shader->flat_view_count &&
        !shader->reduce_samplers.count && !shader->min_lod_views.count && !(views && views->merge_count)))
      return shader;
   struct wvk_shader_key key = shader->key;
   if (key_image_formats(shader, views, &key))
      return shader;
   return variant_for(dev, shader, &key, NULL);
}

static void
write_string(struct blob *blob, const char *s)
{
   blob_write_uint32(blob, s ? (uint32_t)strlen(s) + 1 : 0);
   if (s)
      blob_write_bytes(blob, s, strlen(s) + 1);
}

static char *
read_string(struct blob_reader *blob)
{
   const uint32_t size = blob_read_uint32(blob);
   if (!size)
      return NULL;
   const char *s = blob_read_bytes(blob, size);
   if (blob->overrun || s[size - 1])
      return NULL;
   return strdup(s);
}

static bool
wvk_shader_serialize(struct vk_device *vk_dev, const struct vk_shader *vk_shader, struct blob *blob)
{
   const struct wvk_shader *shader = container_of(vk_shader, struct wvk_shader, vk);
   blob_write_uint8(blob, shader->vk.stage);
   for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i)
      write_string(blob, shader->wgsl[i]);
   blob_write_uint32(blob, shader->binding_count);
   blob_write_bytes(blob, shader->bindings, shader->binding_count * sizeof(*shader->bindings));
   blob_write_uint32(blob, shader->io_mask);
   blob_write_uint8(blob, shader->logic_op_reads);
   blob_write_uint8(blob, shader->reads_depth_bounds);
   blob_write_uint8(blob, shader->writes_point_size);
   blob_write_uint8(blob, shader->cull_distances);
   blob_write_uint8(blob, shader->clip_inputs);
   blob_write_uint8(blob, shader->xfb_buffers);
   blob_write_bytes(blob, shader->xfb_strides, sizeof(shader->xfb_strides));
   blob_write_bytes(blob, shader->xfb_streams, sizeof(shader->xfb_streams));
   blob_write_uint8(blob, shader->xfb_output_count);
   blob_write_bytes(blob, shader->xfb_outputs, shader->xfb_output_count * sizeof(shader->xfb_outputs[0]));
   blob_write_uint8(blob, shader->writes_storage);
   blob_write_uint8(blob, shader->record_vars);
   blob_write_uint8(blob, shader->gs_input);
   blob_write_uint8(blob, shader->gs_output);
   blob_write_uint16(blob, shader->gs_max_vertices);
   blob_write_uint8(blob, shader->gs_invocations);
   blob_write_uint8(blob, shader->gs_streams);
   blob_write_uint8(blob, shader->tess_vertices_out);
   blob_write_uint8(blob, shader->patch_vars);
   blob_write_uint8(blob, shader->tess_domain);
   blob_write_uint8(blob, shader->tess_spacing);
   blob_write_uint8(blob, shader->tess_ccw);
   blob_write_uint8(blob, shader->tess_point_mode);
   blob_write_uint8(blob, shader->point_state);
   blob_write_uint8(blob, shader->unformatted_count);
   blob_write_bytes(blob, shader->unformatted, sizeof(shader->unformatted));
   blob_write_bytes(blob, &shader->reduce_samplers, sizeof(shader->reduce_samplers));
   blob_write_bytes(blob, &shader->min_lod_views, sizeof(shader->min_lod_views));
   blob_write_uint8(blob, shader->cube_sample_count);
   blob_write_bytes(blob, shader->cube_samples, sizeof(shader->cube_samples));
   blob_write_uint8(blob, shader->flat_view_count);
   blob_write_bytes(blob, shader->flat_views, sizeof(shader->flat_views));
   blob_write_uint8(blob, shader->writes_depth);
   blob_write_uint8(blob, shader->uses_push_constants);
   blob_write_uint8(blob, shader->uses_draw_parameters);
   blob_write_uint8(blob, shader->writes_layer);
   blob_write_uint8(blob, shader->writes_viewport);
   blob_write_uint8(blob, shader->covers_by_alpha);
   blob_write_uint32(blob, shader->records.count);
   blob_write_bytes(blob, shader->records.slots, shader->records.count * sizeof(*shader->records.slots));
   blob_write_uint8(blob, shader->records.vertex);
   blob_write_uint8(blob, shader->pulled_count);
   blob_write_bytes(blob, shader->pulled_bindings, sizeof(shader->pulled_bindings));
   blob_write_bytes(blob, shader->workgroup_size, sizeof(shader->workgroup_size));
   blob_write_bytes(blob, &shader->key, sizeof(shader->key));
   blob_write_bytes(blob, shader->varyings, sizeof(shader->varyings));
   blob_write_uint32(blob, shader->attribs_read);
   blob_write_uint32(blob, shader->attribs_sint);
   blob_write_uint32(blob, shader->attribs_uint);
   blob_write_uint8(blob, shader->per_sample);
   blob_write_uint8(blob, shader->own_mask);
   blob_write_uint8(blob, shader->uses_samples);
   blob_write_uint8(blob, shader->source_writes_depth);
   blob_write_uint8(blob, shader->strict_math);
   blob_write_uint8(blob, shader->bary_uses);
   blob_write_uint32(blob, shader->per_vertex_mask);
   blob_write_uint16(blob, shader->mesh_vertices);
   blob_write_uint16(blob, shader->mesh_primitives);
   blob_write_uint8(blob, shader->mesh_primitive);
   blob_write_uint8(blob, shader->prim_vars);
   blob_write_uint16(blob, shader->payload_size);
   blob_write_uint8(blob, shader->tile_reads);
   blob_write_uint8(blob, shader->input_reads);
   blob_write_uint8(blob, shader->writes_shading_rate);
   blob_write_uint8(blob, shader->fsr_1x1);
   blob_write_uint8(blob, shader->shading_rate_location);
   blob_write_uint8(blob, shader->source != NULL);
   if (shader->source)
      source_serialize(shader->source, blob);
   return !blob->out_of_memory;
}

static VkResult
wvk_shader_deserialize(struct vk_device *vk_dev, struct blob_reader *blob, uint32_t binary_version,
                       const VkAllocationCallbacks *pAllocator, struct vk_shader **shader_out)
{
   struct wvk_device *dev = container_of(vk_dev, struct wvk_device, vk);
   if (binary_version != WVK_SHADER_BINARY_VERSION)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   const mesa_shader_stage stage = blob_read_uint8(blob);
   char *wgsl[WVK_SHADER_VARIANTS];
   for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i)
      wgsl[i] = read_string(blob);
   const uint32_t binding_count = blob_read_uint32(blob);
   const void *bindings = blob_read_bytes(blob, binding_count * sizeof(struct wvk_shader_binding));
   const uint32_t io_mask = blob_read_uint32(blob);
   const uint8_t logic_op_reads = blob_read_uint8(blob);
   const bool reads_depth_bounds = blob_read_uint8(blob);
   const bool writes_point_size = blob_read_uint8(blob);
   const uint8_t cull_distances = blob_read_uint8(blob);
   const uint8_t clip_inputs = blob_read_uint8(blob);
   const uint8_t xfb_buffers = blob_read_uint8(blob);
   uint16_t xfb_strides[4];
   blob_copy_bytes(blob, xfb_strides, sizeof(xfb_strides));
   uint8_t xfb_streams[4];
   blob_copy_bytes(blob, xfb_streams, sizeof(xfb_streams));
   /* Read once: MIN2 would read it twice. */
   const uint8_t xfb_outputs_read = blob_read_uint8(blob);
   const uint8_t xfb_output_count = MIN2(xfb_outputs_read, WVK_MAX_XFB_OUTPUTS);
   struct wvk_xfb_output xfb_outputs[WVK_MAX_XFB_OUTPUTS];
   blob_copy_bytes(blob, xfb_outputs, xfb_output_count * sizeof(xfb_outputs[0]));
   const bool writes_storage = blob_read_uint8(blob);
   const uint8_t record_vars = blob_read_uint8(blob);
   const uint8_t gs_input = blob_read_uint8(blob);
   const uint8_t gs_output = blob_read_uint8(blob);
   const uint16_t gs_max_vertices = blob_read_uint16(blob);
   const uint8_t gs_invocations = blob_read_uint8(blob);
   const uint8_t gs_streams = blob_read_uint8(blob);
   const uint8_t tess_vertices_out = blob_read_uint8(blob);
   const uint8_t tess_patch_vars = blob_read_uint8(blob);
   const uint8_t tess_domain = blob_read_uint8(blob);
   const uint8_t tess_spacing = blob_read_uint8(blob);
   const bool tess_ccw = blob_read_uint8(blob);
   const bool tess_point_mode = blob_read_uint8(blob);
   const uint8_t point_state = blob_read_uint8(blob);
   const uint8_t unformatted_count = blob_read_uint8(blob);
   uint16_t unformatted[WVK_MAX_UNFORMATTED_IMAGES];
   blob_copy_bytes(blob, unformatted, sizeof(unformatted));
   struct wvk_slot_runs reduce_samplers, min_lod_views;
   blob_copy_bytes(blob, &reduce_samplers, sizeof(reduce_samplers));
   blob_copy_bytes(blob, &min_lod_views, sizeof(min_lod_views));
   reduce_samplers.count = MIN2(reduce_samplers.count, WVK_MAX_SLOT_RUNS);
   min_lod_views.count = MIN2(min_lod_views.count, WVK_MAX_SLOT_RUNS);
   const uint8_t cube_sample_count = blob_read_uint8(blob);
   uint32_t cube_samples[WVK_MAX_CUBE_SAMPLES];
   blob_copy_bytes(blob, cube_samples, sizeof(cube_samples));
   const uint8_t flat_view_count = blob_read_uint8(blob);
   uint16_t flat_views[WVK_MAX_FLAT_VIEWS];
   blob_copy_bytes(blob, flat_views, sizeof(flat_views));
   const bool writes_depth = blob_read_uint8(blob);
   const bool uses_push_constants = blob_read_uint8(blob);
   const bool uses_draw_parameters = blob_read_uint8(blob);
   const bool writes_layer = blob_read_uint8(blob);
   const bool writes_viewport = blob_read_uint8(blob);
   const bool covers_by_alpha = blob_read_uint8(blob);
   const uint32_t record_count = blob_read_uint32(blob);
   const uint16_t *record_slots = blob_read_bytes(blob, (size_t)record_count * sizeof(uint16_t));
   const bool records_vertex = blob_read_uint8(blob);
   const uint8_t pulled_count = blob_read_uint8(blob);
   uint8_t pulled_bindings[WVK_MAX_PULLED_BINDINGS];
   blob_copy_bytes(blob, pulled_bindings, sizeof(pulled_bindings));
   uint16_t workgroup_size[3];
   blob_copy_bytes(blob, workgroup_size, sizeof(workgroup_size));
   struct wvk_shader_key key;
   blob_copy_bytes(blob, &key, sizeof(key));
   uint8_t varyings[WVK_MAX_VARYINGS];
   blob_copy_bytes(blob, varyings, sizeof(varyings));
   const uint32_t attribs_read = blob_read_uint32(blob);
   const uint32_t attribs_sint = blob_read_uint32(blob);
   const uint32_t attribs_uint = blob_read_uint32(blob);
   const bool per_sample = blob_read_uint8(blob);
   const bool own_mask = blob_read_uint8(blob);
   const bool uses_samples = blob_read_uint8(blob);
   const bool source_writes_depth = blob_read_uint8(blob);
   const bool strict_math = blob_read_uint8(blob);
   const uint8_t bary_uses = blob_read_uint8(blob);
   const uint32_t per_vertex_mask = blob_read_uint32(blob);
   const uint16_t mesh_vertices = blob_read_uint16(blob);
   const uint16_t mesh_primitives = blob_read_uint16(blob);
   const uint8_t mesh_primitive = blob_read_uint8(blob);
   const uint8_t prim_vars = blob_read_uint8(blob);
   const uint16_t payload_size = blob_read_uint16(blob);
   const uint8_t tile_reads = blob_read_uint8(blob);
   const uint8_t input_reads = blob_read_uint8(blob);
   const bool writes_shading_rate = blob_read_uint8(blob);
   const bool fsr_1x1 = blob_read_uint8(blob);
   const uint8_t shading_rate_location = blob_read_uint8(blob);
   struct wvk_shader_source *source = blob_read_uint8(blob) ? source_deserialize(blob) : NULL;
   /* A geometry or tessellation shader is its source alone (geometry_shell). */
   const bool shell = stage == MESA_SHADER_GEOMETRY || stage == MESA_SHADER_TESS_CTRL ||
                      stage == MESA_SHADER_TESS_EVAL;
   if (blob->overrun || (!wgsl[0] && !shell) || (shell && !source)) {
      for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i)
         free(wgsl[i]);
      if (source)
         source_destroy(dev, source);
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }

   struct wvk_shader *shader = vk_shader_zalloc(&dev->vk, &wvk_shader_ops, stage, pAllocator,
                                                sizeof(*shader));
   if (!shader) {
      for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i)
         free(wgsl[i]);
      if (source)
         source_destroy(dev, source);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   shader->id = p_atomic_inc_return(&dev->next_shader_id);
   shader_id_live(dev, shader->id, 1);
   memcpy(shader->wgsl, wgsl, sizeof(wgsl));
   shader->binding_count = binding_count;
   shader->bindings = calloc(MAX2(binding_count, 1), sizeof(*shader->bindings));
   if (shader->bindings)
      memcpy(shader->bindings, bindings, binding_count * sizeof(*shader->bindings));
   shader->io_mask = io_mask;
   shader->logic_op_reads = logic_op_reads;
   shader->reads_depth_bounds = reads_depth_bounds;
   shader->writes_point_size = writes_point_size;
   shader->cull_distances = cull_distances;
   shader->clip_inputs = clip_inputs;
   shader->xfb_buffers = xfb_buffers;
   memcpy(shader->xfb_strides, xfb_strides, sizeof(xfb_strides));
   memcpy(shader->xfb_streams, xfb_streams, sizeof(xfb_streams));
   shader->xfb_output_count = xfb_output_count;
   memcpy(shader->xfb_outputs, xfb_outputs, xfb_output_count * sizeof(xfb_outputs[0]));
   shader->writes_storage = writes_storage;
   shader->record_vars = record_vars;
   shader->gs_input = gs_input;
   shader->gs_output = gs_output;
   shader->gs_max_vertices = gs_max_vertices;
   shader->gs_invocations = gs_invocations;
   shader->gs_streams = gs_streams;
   shader->tess_vertices_out = tess_vertices_out;
   shader->patch_vars = tess_patch_vars;
   shader->tess_domain = tess_domain;
   shader->tess_spacing = tess_spacing;
   shader->tess_ccw = tess_ccw;
   shader->tess_point_mode = tess_point_mode;
   shader->point_state = point_state;
   shader->unformatted_count = MIN2(unformatted_count, WVK_MAX_UNFORMATTED_IMAGES);
   memcpy(shader->unformatted, unformatted, sizeof(unformatted));
   shader->cube_sample_count = MIN2(cube_sample_count, WVK_MAX_CUBE_SAMPLES);
   memcpy(shader->cube_samples, cube_samples, sizeof(cube_samples));
   shader->flat_view_count = MIN2(flat_view_count, WVK_MAX_FLAT_VIEWS);
   memcpy(shader->flat_views, flat_views, sizeof(flat_views));
   shader->writes_depth = writes_depth;
   shader->uses_push_constants = uses_push_constants;
   shader->uses_draw_parameters = uses_draw_parameters;
   shader->writes_layer = writes_layer;
   shader->writes_viewport = writes_viewport;
   shader->covers_by_alpha = covers_by_alpha;
   shader->records.vertex = records_vertex;
   shader->records.slots = record_count ? malloc(record_count * sizeof(uint16_t)) : NULL;
   if (shader->records.slots) {
      memcpy(shader->records.slots, record_slots, record_count * sizeof(uint16_t));
      shader->records.count = shader->records.capacity = record_count;
   }
   shader->pulled_count = MIN2(pulled_count, WVK_MAX_PULLED_BINDINGS);
   memcpy(shader->pulled_bindings, pulled_bindings, sizeof(pulled_bindings));
   memcpy(shader->workgroup_size, workgroup_size, sizeof(workgroup_size));
   shader->key = key;
   memcpy(shader->varyings, varyings, sizeof(varyings));
   shader->attribs_read = attribs_read;
   shader->attribs_sint = attribs_sint;
   shader->attribs_uint = attribs_uint;
   shader->per_sample = per_sample;
   shader->own_mask = own_mask;
   shader->uses_samples = uses_samples;
   shader->source_writes_depth = source_writes_depth;
   shader->strict_math = strict_math;
   shader->bary_uses = bary_uses;
   shader->per_vertex_mask = per_vertex_mask;
   shader->mesh_vertices = mesh_vertices;
   shader->mesh_primitives = mesh_primitives;
   shader->mesh_primitive = mesh_primitive;
   shader->prim_vars = prim_vars;
   shader->payload_size = payload_size;
   shader->reduce_samplers = reduce_samplers;
   shader->min_lod_views = min_lod_views;
   shader->tile_reads = tile_reads;
   shader->input_reads = input_reads;
   shader->writes_shading_rate = writes_shading_rate;
   shader->fsr_1x1 = fsr_1x1;
   shader->shading_rate_location = shading_rate_location;
   shader->source = source;
   VkResult result = shader->bindings ? VK_SUCCESS : vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   for (uint32_t i = 0; result == VK_SUCCESS && i < WVK_SHADER_VARIANTS; ++i) {
      if (shader->wgsl[i])
         result = make_module(dev, shader->wgsl[i], "cached", shader->strict_math, &shader->module[i]);
   }
   if (result != VK_SUCCESS) {
      wvk_shader_destroy(vk_dev, &shader->vk, pAllocator);
      return result;
   }
   *shader_out = &shader->vk;
   return VK_SUCCESS;
}

/* VK_KHR_pipeline_executable_properties: a shader is one executable, its
 * WGSL, which is what there is to show of it -- the WebGPU implementation
 * compiles it on. */
#define WRITE_STR(field, ...)                                   \
   do {                                                         \
      memset(field, 0, sizeof(field));                          \
      snprintf(field, sizeof(field), __VA_ARGS__);              \
   } while (0)

static VkResult
wvk_shader_get_executable_properties(struct vk_device *device, const struct vk_shader *vk_shader,
                                     uint32_t *executable_count,
                                     VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties, executable_count);
   vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props) {
      props->stages = mesa_to_vk_shader_stage(vk_shader->stage);
      props->subgroupSize = 1;
      WRITE_STR(props->name, "%s", _mesa_shader_stage_to_string(vk_shader->stage));
      WRITE_STR(props->description, "%s shader, as WGSL", _mesa_shader_stage_to_string(vk_shader->stage));
   }
   return vk_outarray_status(&out);
}

static VkResult
wvk_shader_get_executable_statistics(struct vk_device *device, const struct vk_shader *vk_shader,
                                     uint32_t executable_index, uint32_t *statistic_count,
                                     VkPipelineExecutableStatisticKHR *statistics)
{
   const struct wvk_shader *shader = container_of(vk_shader, struct wvk_shader, vk);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out, statistics, statistic_count);
   vk_outarray_append_typed(VkPipelineExecutableStatisticKHR, &out, stat) {
      WRITE_STR(stat->name, "WGSL bytes");
      WRITE_STR(stat->description, "How long the shader's WGSL is");
      stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
      stat->value.u64 = shader->wgsl[WVK_SHADER_FLIPPED] ? strlen(shader->wgsl[WVK_SHADER_FLIPPED]) : 0;
   }
   vk_outarray_append_typed(VkPipelineExecutableStatisticKHR, &out, stat) {
      WRITE_STR(stat->name, "Bindings");
      WRITE_STR(stat->description, "The WebGPU bindings the shader has, the driver's among them");
      stat->format = VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR;
      stat->value.u64 = shader->binding_count;
   }
   return vk_outarray_status(&out);
}

static VkResult
wvk_shader_get_executable_internal_representations(
   struct vk_device *device, const struct vk_shader *vk_shader, uint32_t executable_index,
   uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   const struct wvk_shader *shader = container_of(vk_shader, struct wvk_shader, vk);
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR, out, internal_representations,
                          internal_representation_count);
   bool incomplete = false;
   for (uint32_t i = 0; i < WVK_SHADER_VARIANTS; ++i) {
      const char *text = shader->wgsl[i];
      if (!text)
         continue;
      vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR, &out, ir) {
         WRITE_STR(ir->name, "%s", i == WVK_SHADER_UNFLIPPED ? "WGSL, unflipped" : "WGSL");
         WRITE_STR(ir->description, "%s", i == WVK_SHADER_UNFLIPPED
                                             ? "The shader as WebGPU is given it, for a pass not flipped in y"
                                             : "The shader as WebGPU is given it");
         ir->isText = VK_TRUE;
         const size_t size = strlen(text) + 1;
         if (!ir->pData) {
            ir->dataSize = size;
         } else {
            memcpy(ir->pData, text, MIN2(ir->dataSize, size));
            if (ir->dataSize < size) {
               ((char *)ir->pData)[ir->dataSize - 1] = 0;
               incomplete = true;
            }
            ir->dataSize = MIN2(ir->dataSize, size);
         }
      }
   }
   return incomplete ? VK_INCOMPLETE : vk_outarray_status(&out);
}
#undef WRITE_STR

static const struct vk_shader_ops wvk_shader_ops = {
   .destroy = wvk_shader_destroy,
   .serialize = wvk_shader_serialize,
   .get_executable_properties = wvk_shader_get_executable_properties,
   .get_executable_statistics = wvk_shader_get_executable_statistics,
   .get_executable_internal_representations = wvk_shader_get_executable_internal_representations,
};

/* In wvk_cmd_draw.c. */
void wvk_cmd_bind_shaders(struct vk_command_buffer *cmd, uint32_t stage_count,
                          const mesa_shader_stage *stages, struct vk_shader **const shaders);

const struct vk_device_shader_ops wvk_device_shader_ops = {
   .get_nir_options = wvk_get_nir_options,
   .get_spirv_options = wvk_get_spirv_options,
   .preprocess_nir = wvk_preprocess_nir,
   .hash_state = wvk_hash_state,
   .compile = wvk_compile,
   .deserialize = wvk_shader_deserialize,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = wvk_cmd_bind_shaders,
};
