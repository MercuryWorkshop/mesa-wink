#version 450
#extension GL_EXT_nonuniform_qualifier : require
/* What WebGPU cannot bind: any of the set's textures, by any sampler. */
layout(set = 0, binding = 0) uniform sampler heap_samplers[];
layout(set = 0, binding = 1) uniform texture2D heap_textures[];
layout(push_constant) uniform P { uint which; uint how; };
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;
void main()
{
   o_color = texture(sampler2D(heap_textures[which], heap_samplers[how]), v_uv);
}
