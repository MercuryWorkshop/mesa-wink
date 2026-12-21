#version 450
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform sampler heap_samplers[];
layout(set = 0, binding = 1) uniform texture2D heap_textures[];
layout(set = 0, binding = 1) uniform utexture2D heap_utextures[];
layout(set = 0, binding = 3) uniform Tint { vec4 tint; } heap_tints[15];
layout(push_constant) uniform P { uint which; };
const uvec2 colortex[4] = uvec2[](uvec2(3u, 100u), uvec2(150u, 100u), uvec2(299u, 101u), uvec2(300u, 101u));
const uvec2 ids = uvec2(200u, 5u);
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_lift;
layout(location = 0) out vec4 o_color;
vec4 fetch(uvec2 t, vec2 uv)
{
   return textureLod(sampler2D(heap_textures[t.x], heap_samplers[t.y]), uv, 0.0);
}
void main()
{
   /* One only known as it runs, of four known ones; and all in a loop. */
   vec4 one = fetch(colortex[which], v_uv);
   vec4 sum = vec4(0.0);
   for (int i = 0; i < 4; ++i)
      sum += fetch(colortex[i], v_uv);
   const uint id = texelFetch(heap_utextures[ids.x], ivec2(0), 0).r;
   o_color = vec4(one.rgb * heap_tints[9].tint.rgb + v_lift.rgb, sum.a * 0.25);
   if (id != 77u || abs(sum.r - 1.0) > 0.02)
      o_color = vec4(1.0, 0.0, 1.0, 0.5);
}
