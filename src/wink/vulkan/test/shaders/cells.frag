#version 450
layout(set = 0, binding = 0) uniform U { vec4 tint; };
layout(set = 0, binding = 1) uniform sampler2D tex;
layout(location = 0) in vec3 v_color;
layout(location = 0) out vec4 o_color;
void main()
{
   o_color = vec4(v_color * tint.rgb, 1.0) * textureLod(tex, vec2(0.5), 0.0);
}
