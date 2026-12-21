#version 450
#extension GL_EXT_nonuniform_qualifier : require
/* A set of every descriptor there is, and the shader's own in it by
 * constants, as Iris has them. */
layout(set = 0, binding = 0) uniform sampler heap_samplers[];
layout(set = 0, binding = 1) uniform texture2D heap_textures[];
layout(set = 0, binding = 2) readonly buffer Offsets { vec4 rect; } heap_offsets[];
const uvec2 lift = uvec2(301u, 90u);
layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_lift;
void main()
{
   const vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
   v_uv = corner;
   v_lift = textureLod(sampler2D(heap_textures[lift.x], heap_samplers[lift.y]), vec2(0.5), 0.0);
   const vec4 r = heap_offsets[77].rect;
   gl_Position = vec4(r.xy + corner * r.zw, 0.0, 1.0);
}
