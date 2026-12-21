#version 450
#extension GL_EXT_nonuniform_qualifier : require
/* The vertex shader's texture again, by its view's swizzle: the same red
 * if this stage has its own records, run as compute and drawn after. */
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(set = 0, binding = 0) uniform sampler heap_samplers[];
layout(set = 0, binding = 1) uniform texture2D heap_textures[];
layout(location = 0) in vec2 v_uv[];
layout(location = 1) in vec4 v_lift[];
layout(location = 0) out vec2 g_uv;
layout(location = 1) out vec4 g_lift;
void main()
{
   const vec4 own = textureLod(sampler2D(heap_textures[301], heap_samplers[90]), vec2(0.5), 0.0);
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      g_uv = v_uv[i];
      g_lift = 0.5 * (own + v_lift[i]);
      EmitVertex();
   }
   EndPrimitive();
}
