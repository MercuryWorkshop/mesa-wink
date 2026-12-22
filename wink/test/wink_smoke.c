/* SPDX-License-Identifier: MIT */
/*
 * End-to-end check of a packaged wink, linked the way a consumer links it:
 * plain emcc 3.1.56, the three archives and the --js-library files from
 * manifest.json. For each API (GL ES, core, compatibility) at the highest
 * version there is, it clears the default framebuffer and reads it back --
 * the read is a JSPI suspend, so this also proves the promising/Suspending
 * pairing -- draws a triangle with that API's shading language, swaps,
 * resizes and reads again.
 *
 * Run by wink/test/run-browser.mjs; the result lands in
 * globalThis.__winkResult.
 */
#include <GL/gl.h>
#include <GL/glext.h>
#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/stack.h>
#include <emscripten/threading.h>
#endif
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wink.h"

#define W 64
#define H 48

static int failures;
/* wink_init's flags for this run: 0, or WINK_INIT_GL_ON_MAIN_THREAD. */
static uint32_t init_flags;

static void
note(const char *fmt, ...)
{
   char line[512];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(line, sizeof(line), fmt, ap);
   va_end(ap);
   printf("%s\n", line);
}

#define CHECK(cond, ...) do {                                          \
      if (!(cond)) { ++failures; note("FAIL " __VA_ARGS__); }          \
   } while (0)

/* GL through wink_get_proc_address only: wink exports no gl* symbol. The
 * pointers are p_gl* because GL/gl.h already declares the gl* prototypes. */
#define GL_FUNCS(X)                                                              \
   X(const GLubyte *, GetString, (GLenum))                                       \
   X(const GLubyte *, GetStringi, (GLenum, GLuint))                               \
   X(GLenum, GetError, (void))                                                   \
   X(void, GetIntegerv, (GLenum, GLint *))                                       \
   X(GLsync, FenceSync, (GLenum, GLbitfield))                                    \
   X(GLenum, ClientWaitSync, (GLsync, GLbitfield, GLuint64))                     \
   X(void, WaitSync, (GLsync, GLbitfield, GLuint64))                             \
   X(void, DeleteSync, (GLsync))                                                 \
   X(GLboolean, IsSync, (GLsync))                                                \
   X(void, GetSynciv, (GLsync, GLenum, GLsizei, GLsizei *, GLint *))             \
   X(void, Viewport, (GLint, GLint, GLsizei, GLsizei))                           \
   X(void, ClearColor, (GLfloat, GLfloat, GLfloat, GLfloat))                     \
   X(void, Clear, (GLbitfield))                                                  \
   X(void, ClampColor, (GLenum, GLenum))                                         \
   X(void, ReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *)) \
   X(GLuint, CreateShader, (GLenum))                                             \
   X(void, ShaderSource, (GLuint, GLsizei, const GLchar *const *, const GLint *)) \
   X(void, CompileShader, (GLuint))                                              \
   X(void, GetShaderiv, (GLuint, GLenum, GLint *))                               \
   X(void, GetShaderInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *))             \
   X(GLuint, CreateProgram, (void))                                              \
   X(void, AttachShader, (GLuint, GLuint))                                       \
   X(void, LinkProgram, (GLuint))                                                \
   X(void, GetProgramiv, (GLuint, GLenum, GLint *))                              \
   X(void, GetProgramInfoLog, (GLuint, GLsizei, GLsizei *, GLchar *))            \
   X(void, UseProgram, (GLuint))                                                 \
   X(void, DeleteProgram, (GLuint))                                              \
   X(void, DeleteShader, (GLuint))                                               \
   X(void, GenVertexArrays, (GLsizei, GLuint *))                                 \
   X(void, BindVertexArray, (GLuint))                                            \
   X(void, DeleteVertexArrays, (GLsizei, const GLuint *))                        \
   X(void, GenBuffers, (GLsizei, GLuint *))                                     \
   X(void, BindBuffer, (GLenum, GLuint))                                        \
   X(void, BufferData, (GLenum, GLsizeiptr, const void *, GLenum))               \
   X(void, BufferStorage, (GLenum, GLsizeiptr, const void *, GLbitfield))        \
   X(void *, MapBufferRange, (GLenum, GLintptr, GLsizeiptr, GLbitfield))        \
   X(GLboolean, UnmapBuffer, (GLenum))                                         \
   X(void, Finish, (void))                                                     \
   X(void, DeleteBuffers, (GLsizei, const GLuint *))                            \
   X(void, GetBufferSubData, (GLenum, GLintptr, GLsizeiptr, void *))             \
   X(void, CopyBufferSubData, (GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr))  \
   X(void, BindBufferBase, (GLenum, GLuint, GLuint))                            \
   X(void, DispatchCompute, (GLuint, GLuint, GLuint))                          \
   X(void, BindImageTexture, (GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum)) \
   X(void, MemoryBarrier, (GLbitfield))                                        \
   X(void, EnableVertexAttribArray, (GLuint))                                   \
   X(void, VertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const void *)) \
   X(void, VertexAttribIPointer, (GLuint, GLint, GLenum, GLsizei, const void *)) \
   X(void, DrawArrays, (GLenum, GLint, GLsizei))                                 \
   X(void, DrawArraysInstanced, (GLenum, GLint, GLsizei, GLsizei))               \
   X(void, DrawElementsInstanced, (GLenum, GLsizei, GLenum, const void *, GLsizei)) \
   X(void, DrawElements, (GLenum, GLsizei, GLenum, const void *))               \
   X(void, DrawElementsBaseVertex, (GLenum, GLsizei, GLenum, const void *, GLint)) \
   X(void, BindVertexBuffer, (GLuint, GLuint, GLintptr, GLsizei))                \
   X(void, VertexAttribFormat, (GLuint, GLint, GLenum, GLboolean, GLuint))       \
   X(void, VertexAttribBinding, (GLuint, GLuint))                                \
   X(void, Enable, (GLenum))                                                   \
   X(void, Disable, (GLenum))                                                  \
   X(void, ClearDepth, (GLclampd))                                               \
   X(void, CopyImageSubData, (GLuint, GLenum, GLint, GLint, GLint, GLint,        \
                              GLuint, GLenum, GLint, GLint, GLint, GLint,        \
                              GLsizei, GLsizei, GLsizei))                        \
   X(void, CreateTextures, (GLenum, GLsizei, GLuint *))                          \
   X(void, CreateFramebuffers, (GLsizei, GLuint *))                              \
   X(void, CreateVertexArrays, (GLsizei, GLuint *))                              \
   X(void, CreateSamplers, (GLsizei, GLuint *))                                  \
   X(void, CreateBuffers, (GLsizei, GLuint *))                                   \
   X(void, GenSamplers, (GLsizei, GLuint *))                                     \
   X(void, GenRenderbuffers, (GLsizei, GLuint *))                                \
   X(void, DeleteSamplers, (GLsizei, const GLuint *))                            \
   X(void, DeleteRenderbuffers, (GLsizei, const GLuint *))                       \
   X(GLboolean, IsTexture, (GLuint))                                             \
   X(GLboolean, IsFramebuffer, (GLuint))                                         \
   X(GLboolean, IsVertexArray, (GLuint))                                         \
   X(GLboolean, IsSampler, (GLuint))                                             \
   X(GLboolean, IsBuffer, (GLuint))                                              \
   X(void, GetTexLevelParameteriv, (GLenum, GLint, GLenum, GLint *))             \
   X(void, GenTextures, (GLsizei, GLuint *))                                     \
   X(void, BindTexture, (GLenum, GLuint))                                        \
   X(void, ActiveTexture, (GLenum))                                             \
   X(void, TexParameteri, (GLenum, GLenum, GLint))                               \
   X(void, GenerateMipmap, (GLenum))                                             \
   X(void, TexParameterf, (GLenum, GLenum, GLfloat))                            \
   X(void, TexParameterIiv, (GLenum, GLenum, const GLint *))                    \
   X(void, TexParameterIuiv, (GLenum, GLenum, const GLuint *))                  \
   X(void, TexImage2D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *)) \
   X(void, TexImage3D, (GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *)) \
   X(void, TexSubImage3D, (GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLenum, const void *)) \
   X(void, GenFramebuffers, (GLsizei, GLuint *))                                \
   X(void, BindFramebuffer, (GLenum, GLuint))                                   \
   X(void, FramebufferTexture2D, (GLenum, GLenum, GLenum, GLuint, GLint))       \
   X(void, FramebufferTextureLayer, (GLenum, GLenum, GLuint, GLint, GLint))    \
   X(GLenum, CheckFramebufferStatus, (GLenum))                                 \
   X(void, DeleteFramebuffers, (GLsizei, const GLuint *))                       \
   X(void, DrawBuffers, (GLsizei, const GLenum *))                              \
   X(void, ReadBuffer, (GLenum))                                                \
   X(void, TexStorage2DMultisample, (GLenum, GLsizei, GLenum, GLsizei, GLsizei, GLboolean)) \
   X(void, TexStorage2D, (GLenum, GLsizei, GLenum, GLsizei, GLsizei))          \
   X(void, BlitFramebuffer, (GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum)) \
   X(void, CompressedTexImage2D, (GLenum, GLint, GLenum, GLsizei, GLsizei, GLint, GLsizei, const void *)) \
   X(void, DeleteTextures, (GLsizei, const GLuint *))                             \
   X(void, BufferSubData, (GLenum, GLintptr, GLsizeiptr, const void *))          \
   X(void, Fogi, (GLenum, GLint))                                                \
   X(void, Fogf, (GLenum, GLfloat))                                              \
   X(void, Fogfv, (GLenum, const GLfloat *))                                     \
   X(void, GetFloatv, (GLenum, GLfloat *))                                       \
   X(void, GetBooleanv, (GLenum, GLboolean *))                                   \
   X(GLboolean, IsEnabled, (GLenum))                                             \
   X(void, PixelStorei, (GLenum, GLint))                                         \
   X(void, TexSubImage2D, (GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void *)) \
   X(void, PushAttrib, (GLbitfield))                                             \
   X(void, PopAttrib, (void))                                                    \
   X(void, VertexAttribDivisor, (GLuint, GLuint))                                \
   X(void, UniformMatrix3fv, (GLint, GLsizei, GLboolean, const GLfloat *))       \
   X(void, MultiDrawArrays, (GLenum, const GLint *, const GLsizei *, GLsizei))   \
   X(void, MultiDrawArraysIndirect, (GLenum, const void *, GLsizei, GLsizei))  \
   X(void, MultiDrawElementsIndirect, (GLenum, GLenum, const void *, GLsizei, GLsizei)) \
   X(void, EnableClientState, (GLenum))                                          \
   X(void, DisableClientState, (GLenum))                                         \
   X(void, VertexPointer, (GLint, GLenum, GLsizei, const void *))                \
   X(void, ColorPointer, (GLint, GLenum, GLsizei, const void *))                 \
   X(void, BlendFunc, (GLenum, GLenum))                                          \
   X(GLint, GetUniformLocation, (GLuint, const GLchar *))                        \
   X(GLint, GetAttribLocation, (GLuint, const GLchar *))                         \
   X(void, Uniform1i, (GLint, GLint))                                           \
   X(void, Uniform4fv, (GLint, GLsizei, const GLfloat *))                       \
   X(void, Uniform4f, (GLint, GLfloat, GLfloat, GLfloat, GLfloat))               \
   X(void, ClearTexImage, (GLuint, GLint, GLenum, GLenum, const void *))

#define DECLARE(ret, name, args) static ret (*p_gl##name) args;
GL_FUNCS(DECLARE)
#undef DECLARE

static int
load_gl(void)
{
   int missing = 0;
#define LOAD(ret, name, args)                                           \
   p_gl##name = (ret (*) args)wink_get_proc_address("gl" #name);         \
   if (!p_gl##name) { note("FAIL no gl" #name); ++missing; }
   GL_FUNCS(LOAD)
#undef LOAD
   return missing;
}

static GLuint
compile(GLenum type, const char *src)
{
   GLuint s = p_glCreateShader(type);
   p_glShaderSource(s, 1, &src, NULL);
   p_glCompileShader(s);
   GLint ok = 0;
   p_glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[1024] = "";
      p_glGetShaderInfoLog(s, sizeof(log), NULL, log);
      note("FAIL shader: %s", log);
      ++failures;
   }
   return s;
}

static void
read_center(uint8_t px[4], int w, int h)
{
   memset(px, 0, 4);
   p_glReadPixels(w / 2, h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
}

static int
near(const uint8_t px[4], int r, int g, int b)
{
   return abs(px[0] - r) <= 2 && abs(px[1] - g) <= 2 && abs(px[2] - b) <= 2;
}

static GLuint
link_program(const char *vs_src, const char *fs_src, const char *label)
{
   GLuint v = compile(GL_VERTEX_SHADER, vs_src), f = compile(GL_FRAGMENT_SHADER, fs_src);
   GLuint prog = p_glCreateProgram();
   p_glAttachShader(prog, v);
   p_glAttachShader(prog, f);
   p_glLinkProgram(prog);
   p_glDeleteShader(v);
   p_glDeleteShader(f);
   GLint linked = 0;
   p_glGetProgramiv(prog, GL_LINK_STATUS, &linked);
   if (!linked) {
      char log[1024] = "";
      p_glGetProgramInfoLog(prog, sizeof(log), NULL, log);
      note("FAIL %s: link: %s", label, log);
      ++failures;
   }
   return prog;
}

/* One compressed block, uploaded and sampled by a full-screen draw. The
 * expected colour is what the block decodes to, so this checks the format
 * reached the GPU (or st/mesa's CPU decode) intact, not merely that the
 * upload was accepted. */
static void
sample_block(const char *label, GLenum internal_format, GLsizei width, GLsizei height,
             const void *data, GLsizei size, int r, int g, int b)
{
   static const char *vs =
      "#version 300 es\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "}\n";
   static const char *fs =
      "#version 300 es\n"
      "precision highp float;\n"
      "uniform highp sampler2D tex;\n"
      "out vec4 color;\n"
      "void main() { color = texture(tex, vec2(0.5)); }\n";
   GLuint tex = 0;
   p_glGenTextures(1, &tex);
   p_glBindTexture(GL_TEXTURE_2D, tex);
   p_glCompressedTexImage2D(GL_TEXTURE_2D, 0, internal_format, width, height, 0, size, data);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s: upload error 0x%x", label, err);

   GLuint prog = link_program(vs, fs, label);
   GLuint vao = 0;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glUseProgram(prog);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0, 0, 0, 1);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t px[4];
   read_center(px, W, H);
   CHECK(near(px, r, g, b), "%s: sampled %u,%u,%u,%u, want %d,%d,%d", label,
         px[0], px[1], px[2], px[3], r, g, b);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glDeleteTextures(1, &tex);
}

static void
compressed(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_ES;
   ca.major = 3;
   ca.minor = 2;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: ES 3.2 context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   wink_make_current(ctx, surface, surface);

   /* ASTC 4x4 void-extent block: one constant colour, as UNORM16 RGBA. */
   static const uint8_t astc[16] = {
      0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
      0xff, 0xff, 0x80, 0x80, 0x00, 0x00, 0xff, 0xff,
   };
   char name[64];
   snprintf(name, sizeof(name), "%s astc", label);
   sample_block(name, GL_COMPRESSED_RGBA_ASTC_4x4_KHR, 4, 4, astc, sizeof(astc), 255, 128, 0);

   /* A block size that is not a power of two, on a texture that is not a
    * multiple of it: 7x5 in 6x6 blocks is 2x1 blocks, stored as 12x6. A
    * void-extent block reads the same whatever the block size. */
   uint8_t astc6[32];
   memcpy(astc6, astc, 16);
   memcpy(astc6 + 16, astc, 16);
   snprintf(name, sizeof(name), "%s astc 6x6 on 7x5", label);
   sample_block(name, GL_COMPRESSED_RGBA_ASTC_6x6_KHR, 7, 5, astc6, sizeof(astc6), 255, 128, 0);

   /* ETC2 RGB8 in individual mode: both halves 4-bit (F,8,0), table 0, every
    * pixel index 0 -- which adds 2 to each channel. */
   static const uint8_t etc2[8] = { 0xff, 0x88, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
   snprintf(name, sizeof(name), "%s etc2", label);
   sample_block(name, GL_COMPRESSED_RGB8_ETC2, 4, 4, etc2, sizeof(etc2), 255, 138, 2);

   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

/* The pixel at the middle of each third of the screen, left to right. */
static void
check_thirds(const char *label, const int want[3][3])
{
   for (int t = 0; t < 3; ++t) {
      uint8_t px[4] = {0};
      p_glReadPixels(W * (2 * t + 1) / 6, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      CHECK(near(px, want[t][0], want[t][1], want[t][2]),
            "%s: third %d read %u,%u,%u, want %d,%d,%d", label, t, px[0], px[1], px[2],
            want[t][0], want[t][1], want[t][2]);
   }
}

/* Sodium's terrain path: GL_QUADS through glMultiDrawArraysIndirect, each
 * command taking its tint from an instance-stepped attribute through its
 * baseInstance, with an empty command among them; then glMultiDrawArrays of
 * quads. gex_wgpu draws both against its quad index buffer and records every
 * command after the first as a repeat of it (GEX_WGPU_REPEAT), so a wrong base
 * vertex or base instance shows as a wrong colour in some third. */
static void
multidraw_quads(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_COMPAT;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: compat context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   int api, major, minor;
   wink_context_get_version(ctx, &api, &major, &minor);
   wink_make_current(ctx, surface, surface);
   char name[96];
   if (major * 10 + minor < 43) {
      note("%s: multidraw quads skipped (compat %d.%d)", label, major, minor);
      wink_make_current(NULL, NULL, NULL);
      wink_context_destroy(ctx);
      return;
   }
   static const char *vs =
      "#version 330 core\n"
      "layout(location = 0) in vec2 pos;\n"
      "layout(location = 1) in vec3 tint;\n"
      "out vec3 v_tint;\n"
      "void main() { v_tint = tint; gl_Position = vec4(pos, 0.0, 1.0); }\n";
   static const char *fs =
      "#version 330 core\n"
      "in vec3 v_tint;\n"
      "out vec4 color;\n"
      "void main() { color = vec4(v_tint, 1.0); }\n";
   snprintf(name, sizeof(name), "%s multidraw quads", label);
   GLuint prog = link_program(vs, fs, name);
   /* Quad q covers third q, as four vertices from 4q. */
   float pos[3 * 8];
   for (int q = 0; q < 3; ++q) {
      const float x0 = -1.0f + 2.0f * q / 3.0f, x1 = -1.0f + 2.0f * (q + 1) / 3.0f;
      const float v[8] = { x0, -1.0f, x1, -1.0f, x1, 1.0f, x0, 1.0f };
      memcpy(pos + q * 8, v, sizeof(v));
   }
   static const float tints[4 * 3] = { 1, 0, 0,  0, 1, 0,  0, 0, 1,  1, 1, 0 };
   /* count, instanceCount, first, baseInstance */
   static const GLuint cmds[4 * 4] = {
      4, 1, 0, 2,   /* left: blue */
      0, 1, 0, 3,   /* empty */
      4, 1, 4, 0,   /* middle: red */
      4, 1, 8, 1,   /* right: green */
   };
   GLuint vao = 0, bufs[3] = {0};
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenBuffers(3, bufs);
   p_glBindBuffer(GL_ARRAY_BUFFER, bufs[0]);
   p_glBufferData(GL_ARRAY_BUFFER, sizeof(pos), pos, GL_STATIC_DRAW);
   p_glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
   p_glEnableVertexAttribArray(0);
   p_glBindBuffer(GL_ARRAY_BUFFER, bufs[1]);
   p_glBufferData(GL_ARRAY_BUFFER, sizeof(tints), tints, GL_STATIC_DRAW);
   p_glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, NULL);
   p_glEnableVertexAttribArray(1);
   p_glVertexAttribDivisor(1, 1);
   p_glBindBuffer(GL_DRAW_INDIRECT_BUFFER, bufs[2]);
   p_glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof(cmds), cmds, GL_STATIC_DRAW);
   p_glUseProgram(prog);
   p_glViewport(0, 0, W, H);

   p_glClearColor(0, 0, 0, 1);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glMultiDrawArraysIndirect(GL_QUADS, NULL, 4, 0);
   static const int indirect_want[3][3] = { {0, 0, 255}, {255, 0, 0}, {0, 255, 0} };
   snprintf(name, sizeof(name), "%s quads indirect", label);
   check_thirds(name, indirect_want);

   /* Every sub-draw takes instance 0's tint; the right and left thirds are
    * drawn, in that order, and the middle one's sub-draw is empty. */
   p_glClear(GL_COLOR_BUFFER_BIT);
   static const GLint firsts[3] = { 8, 4, 0 };
   static const GLsizei counts[3] = { 4, 0, 4 };
   p_glMultiDrawArrays(GL_QUADS, firsts, counts, 3);
   static const int multi_want[3][3] = { {255, 0, 0}, {0, 0, 0}, {255, 0, 0} };
   snprintf(name, sizeof(name), "%s quads multidraw", label);
   check_thirds(name, multi_want);

   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s multidraw quads: GL error 0x%x", label, err);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteBuffers(3, bufs);
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

/* Minecraft 26.3's terrain: glMultiDrawElementsIndirect, a command per chunk
 * section, the section's position an instance-stepped attribute fetched
 * through its baseInstance. gex_wgpu draws the first command through the whole
 * path and the rest as its repeats (GEX_WGPU_REPEAT), with a later base passed
 * as firstInstance where the vertex shader does not read gl_InstanceID and the
 * instance-stepped buffer rebound at instance 0 when a base goes down. Bases
 * descending then ascending, an empty command among them; a wrong base shows
 * as a wrong colour in some third, and an instance index that did not count
 * from zero as white. */
static void
indexed_indirect(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_CORE;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: core context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   int api, major, minor;
   wink_context_get_version(ctx, &api, &major, &minor);
   wink_make_current(ctx, surface, surface);
   char name[96];
   if (major * 10 + minor < 43) {
      note("%s: indexed indirect skipped (core %d.%d)", label, major, minor);
      wink_make_current(NULL, NULL, NULL);
      wink_context_destroy(ctx);
      return;
   }
   static const char *vs_plain =
      "#version 330 core\n"
      "layout(location = 0) in vec2 pos;\n"
      "layout(location = 1) in vec3 tint;\n"
      "out vec3 v_tint;\n"
      "void main() { v_tint = tint; gl_Position = vec4(pos, 0.0, 1.0); }\n";
   static const char *vs_id =
      "#version 330 core\n"
      "layout(location = 0) in vec2 pos;\n"
      "layout(location = 1) in vec3 tint;\n"
      "out vec3 v_tint;\n"
      "void main() {\n"
      "   v_tint = gl_InstanceID == 0 ? tint : vec3(1.0);\n"
      "   gl_Position = vec4(pos, 0.0, 1.0);\n"
      "}\n";
   static const char *fs =
      "#version 330 core\n"
      "in vec3 v_tint;\n"
      "out vec4 color;\n"
      "void main() { color = vec4(v_tint, 1.0); }\n";
   snprintf(name, sizeof(name), "%s indexed indirect", label);
   const GLuint progs[2] = { link_program(vs_plain, fs, name),
                             link_program(vs_id, fs, name) };
   /* Quad q covers third q, as four vertices from 4q. */
   float pos[3 * 8];
   for (int q = 0; q < 3; ++q) {
      const float x0 = -1.0f + 2.0f * q / 3.0f, x1 = -1.0f + 2.0f * (q + 1) / 3.0f;
      const float v[8] = { x0, -1.0f, x1, -1.0f, x1, 1.0f, x0, 1.0f };
      memcpy(pos + q * 8, v, sizeof(v));
   }
   static const float tints[4 * 3] = { 1, 0, 0,  0, 1, 0,  0, 0, 1,  1, 1, 0 };
   static const GLushort quad[6] = { 0, 1, 2, 0, 2, 3 };
   /* count, instanceCount, firstIndex, baseVertex, baseInstance */
   static const GLuint cmds[2][4 * 5] = {
      { 6, 1, 0, 8, 2,     /* right: blue */
        0, 1, 0, 0, 3,     /* empty */
        6, 1, 0, 4, 1,     /* middle: green */
        6, 1, 0, 0, 0 },   /* left: red */
      { 6, 1, 0, 0, 0,     /* left: red */
        6, 1, 0, 4, 1,     /* middle: green */
        0, 1, 0, 0, 2,     /* empty */
        6, 1, 0, 8, 3 },   /* right: yellow */
   };
   static const int want[2][3][3] = {
      { {255, 0, 0}, {0, 255, 0}, {0, 0, 255} },
      { {255, 0, 0}, {0, 255, 0}, {255, 255, 0} },
   };
   GLuint vao = 0, bufs[4] = {0};
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenBuffers(4, bufs);
   p_glBindBuffer(GL_ARRAY_BUFFER, bufs[0]);
   p_glBufferData(GL_ARRAY_BUFFER, sizeof(pos), pos, GL_STATIC_DRAW);
   p_glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
   p_glEnableVertexAttribArray(0);
   p_glBindBuffer(GL_ARRAY_BUFFER, bufs[1]);
   p_glBufferData(GL_ARRAY_BUFFER, sizeof(tints), tints, GL_STATIC_DRAW);
   p_glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, NULL);
   p_glEnableVertexAttribArray(1);
   p_glVertexAttribDivisor(1, 1);
   p_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bufs[2]);
   p_glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
   p_glBindBuffer(GL_DRAW_INDIRECT_BUFFER, bufs[3]);
   p_glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof(cmds), cmds, GL_STATIC_DRAW);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0, 0, 0, 1);
   for (int p = 0; p < 2; ++p) {
      for (int c = 0; c < 2; ++c) {
         p_glUseProgram(progs[p]);
         p_glClear(GL_COLOR_BUFFER_BIT);
         p_glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT,
                                       (const void *)(uintptr_t)(sizeof(cmds[0]) * c),
                                       4, 0);
         snprintf(name, sizeof(name), "%s indexed indirect %s%s", label,
                  c ? "ascending" : "descending", p ? " gl_InstanceID" : "");
         check_thirds(name, want[c]);
      }
   }
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s indexed indirect: GL error 0x%x", label, err);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteBuffers(4, bufs);
   p_glUseProgram(0);
   p_glDeleteProgram(progs[0]);
   p_glDeleteProgram(progs[1]);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

/* Slices of one buffer, each bound with glBindVertexBuffer at its own offset
 * before its draw (renderpearl, Minecraft 26.x, binds a draw's vertex slice
 * so), indexed, not, and through a base vertex, with and without a vertex
 * shader that reads gl_VertexID. The buffer starts with 8 bytes of padding, so
 * no slice is at a whole number of vertices. A wrong fetch shows as a wrong
 * colour in some third, and a gl_VertexID that did not count from the base
 * vertex as white. */
static void client_quad(float *v, int t, float r, float g, float b);

static void
vertex_offsets(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_CORE;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: core context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   int api, major, minor;
   wink_context_get_version(ctx, &api, &major, &minor);
   wink_make_current(ctx, surface, surface);
   char name[96];
   if (major * 10 + minor < 43) {
      note("%s: vertex offsets skipped (core %d.%d)", label, major, minor);
      wink_make_current(NULL, NULL, NULL);
      wink_context_destroy(ctx);
      return;
   }
   static const char *vs_plain =
      "#version 330 core\n"
      "layout(location = 0) in vec2 pos;\n"
      "layout(location = 1) in vec3 tint;\n"
      "out vec3 v_tint;\n"
      "void main() { v_tint = tint; gl_Position = vec4(pos, 0.0, 1.0); }\n";
   /* GL's gl_VertexID counts from the base vertex, which is 0 or 4 below. */
   static const char *vs_id =
      "#version 330 core\n"
      "layout(location = 0) in vec2 pos;\n"
      "layout(location = 1) in vec3 tint;\n"
      "out vec3 v_tint;\n"
      "void main() {\n"
      "   v_tint = gl_VertexID < 4 ? tint : vec3(1.0);\n"
      "   gl_Position = vec4(pos, 0.0, 1.0);\n"
      "}\n";
   static const char *fs =
      "#version 330 core\n"
      "in vec3 v_tint;\n"
      "out vec4 color;\n"
      "void main() { color = vec4(v_tint, 1.0); }\n";
   snprintf(name, sizeof(name), "%s vertex offsets", label);
   const GLuint progs[2] = { link_program(vs_plain, fs, name),
                             link_program(vs_id, fs, name) };
   /* 8 bytes of padding, 5 white vertices (enough for the base-vertex case
    * to bind 4 vertices before slice 0), then a quad per slice: slice k
    * covers third `third[k]` in colour k. */
   enum { STRIDE = 5 * sizeof(float), PAD = 8, LEAD = 5 };
   static const int third[3] = { 2, 0, 1 };
   static const float colour[3][3] = { {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };
   uint8_t data[PAD + (LEAD + 12) * STRIDE];
   memset(data, 0, sizeof(data));
   float *v = (float *)(data + PAD);
   for (int i = 0; i < LEAD * 5; ++i)
      v[i] = 1.0f;
   for (int k = 0; k < 3; ++k)
      client_quad(v + (LEAD + 4 * k) * 5, third[k], colour[k][0],
                  colour[k][1], colour[k][2]);
   static const GLushort quad[6] = { 0, 1, 2, 0, 2, 3 };
   GLuint vao = 0, bufs[2] = {0};
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenBuffers(2, bufs);
   p_glBindBuffer(GL_ARRAY_BUFFER, bufs[0]);
   p_glBufferData(GL_ARRAY_BUFFER, sizeof(data), data, GL_STATIC_DRAW);
   p_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bufs[1]);
   p_glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
   p_glVertexAttribFormat(0, 2, GL_FLOAT, GL_FALSE, 0);
   p_glVertexAttribFormat(1, 3, GL_FLOAT, GL_FALSE, 2 * sizeof(float));
   p_glVertexAttribBinding(0, 0);
   p_glVertexAttribBinding(1, 0);
   p_glEnableVertexAttribArray(0);
   p_glEnableVertexAttribArray(1);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0, 0, 0, 1);
   /* third t's colour: the slice that covers it */
   static const int want[3][3] = { {0, 255, 0}, {0, 0, 255}, {255, 0, 0} };
   static const char *const how[3] = { "drawElements", "drawArrays",
                                       "drawElementsBaseVertex" };
   for (int p = 0; p < 2; ++p) {
      for (int d = 0; d < 3; ++d) {
         p_glUseProgram(progs[p]);
         p_glClear(GL_COLOR_BUFFER_BIT);
         for (int k = 0; k < 3; ++k) {
            const GLintptr at = PAD + (GLintptr)(LEAD + 4 * k) * STRIDE;
            if (d == 2) {
               /* Four vertices earlier, and a base vertex of 4. */
               p_glBindVertexBuffer(0, bufs[0], at - 4 * STRIDE, STRIDE);
               p_glDrawElementsBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT,
                                          NULL, 4);
            } else {
               p_glBindVertexBuffer(0, bufs[0], at, STRIDE);
               if (d == 0)
                  p_glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL);
               else
                  p_glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
            }
         }
         /* gl_VertexID is 4..7 with a base vertex of 4: white by design. */
         if (p == 1 && d == 2)
            continue;
         snprintf(name, sizeof(name), "%s vertex offsets %s%s", label, how[d],
                  p ? " gl_VertexID" : "");
         check_thirds(name, want);
      }
   }
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s vertex offsets: GL error 0x%x", label, err);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteBuffers(2, bufs);
   p_glUseProgram(0);
   p_glDeleteProgram(progs[0]);
   p_glDeleteProgram(progs[1]);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

/* One quad over third `t`, as four interleaved (x, y, r, g, b) vertices. */
static void
client_quad(float *v, int t, float r, float g, float b)
{
   const float x0 = -1.0f + 2.0f * t / 3.0f, x1 = -1.0f + 2.0f * (t + 1) / 3.0f;
   const float xy[8] = { x0, -1.0f, x1, -1.0f, x1, 1.0f, x0, 1.0f };
   for (int i = 0; i < 4; ++i) {
      v[i * 5 + 0] = xy[i * 2];
      v[i * 5 + 1] = xy[i * 2 + 1];
      v[i * 5 + 2] = r;
      v[i * 5 + 3] = g;
      v[i * 5 + 4] = b;
   }
}

/* Fixed-function draws from client arrays, the way Minecraft 1.16 draws its
 * entities, text and GUI. With GL on the main thread the driver reads these
 * arrays later, on another thread, so each draw either waits for it or takes
 * a copy of what it reads (glthread's draw_arrays_remote_copy) -- and the
 * application rewrites the array the moment the call returns, as here. A copy
 * taken late, or a wait that did not happen, draws the overwritten quad. */
static void
client_arrays(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_COMPAT;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: compat context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   wink_make_current(ctx, surface, surface);
   char name[96];
   static float v[8 * 5];
   p_glUseProgram(0);
   p_glBindVertexArray(0);
   p_glBindBuffer(GL_ARRAY_BUFFER, 0);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0, 0, 0, 1);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glEnableClientState(GL_VERTEX_ARRAY);
   p_glEnableClientState(GL_COLOR_ARRAY);
   p_glVertexPointer(2, GL_FLOAT, 5 * sizeof(float), v);
   p_glColorPointer(3, GL_FLOAT, 5 * sizeof(float), v + 2);

   client_quad(v, 0, 1, 0, 0);
   p_glDrawArrays(GL_QUADS, 0, 4);
   client_quad(v, 2, 0, 1, 0);
   p_glDrawArrays(GL_QUADS, 0, 4);
   client_quad(v, 1, 0, 0, 1);   /* never drawn */
   static const int want[3][3] = { {255, 0, 0}, {0, 0, 0}, {0, 255, 0} };
   snprintf(name, sizeof(name), "%s client arrays", label);
   check_thirds(name, want);

   /* A non-zero first: the draw reads vertices 4..7 only. */
   p_glClear(GL_COLOR_BUFFER_BIT);
   client_quad(v, 0, 1, 1, 0);
   client_quad(v + 4 * 5, 1, 0, 1, 1);
   p_glDrawArrays(GL_QUADS, 4, 4);
   client_quad(v + 4 * 5, 2, 1, 0, 1);   /* never drawn */
   static const int want_first[3][3] = { {0, 0, 0}, {0, 255, 255}, {0, 0, 0} };
   snprintf(name, sizeof(name), "%s client arrays from 4", label);
   check_thirds(name, want_first);

   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s client arrays: GL error 0x%x", label, err);
   p_glDisableClientState(GL_COLOR_ARRAY);
   p_glDisableClientState(GL_VERTEX_ARRAY);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

static void
vertex_input_types(void)
{
   static const char *vs =
      "#version 330 core\n"
      "layout(location=3) in vec2 value;\n"
      "out vec2 data;\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "  data = value;\n"
      "}\n";
   static const char *fs =
      "#version 330 core\n"
      "in vec2 data; out vec4 color;\n"
      "void main() { color = vec4(data, 0.0, 1.0); }\n";
   GLuint prog = link_program(vs, fs, "vertex input types");
   GLuint vao, buffer;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenBuffers(1, &buffer);
   p_glBindBuffer(GL_ARRAY_BUFFER, buffer);
   p_glEnableVertexAttribArray(3);
   p_glUseProgram(prog);

   /* Iris uses glVertexAttribIPointer for a float input. GL leaves that
    * value undefined; this tests our raw-bit policy and, especially, that
    * the mismatch does not invalidate WebGPU or poison subsequent draws.
    * Switch the same shader back to ordinary floats to exercise its cache. */
   const GLenum types[] = {GL_FLOAT, GL_INT, GL_UNSIGNED_INT, GL_SHORT,
                          GL_UNSIGNED_SHORT, GL_FLOAT};
   const uint32_t float_bits[6] = {0x3f800000, 0x3f000000, 0x3f800000,
                                  0x3f000000, 0x3f800000, 0x3f000000};
   const uint16_t zeros[6] = {0};
   for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
      const bool short_type = types[i] == GL_SHORT || types[i] == GL_UNSIGNED_SHORT;
      p_glBufferData(GL_ARRAY_BUFFER, short_type ? sizeof(zeros) : sizeof(float_bits),
                     short_type ? (const void *)zeros : (const void *)float_bits,
                     GL_STATIC_DRAW);
      if (types[i] == GL_FLOAT)
         p_glVertexAttribPointer(3, 2, types[i], GL_FALSE, 8, NULL);
      else
         p_glVertexAttribIPointer(3, 2, types[i], short_type ? 4 : 8, NULL);
      p_glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
      p_glClear(GL_COLOR_BUFFER_BIT);
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
      uint8_t px[4];
      read_center(px, W, H);
      CHECK(near(px, short_type ? 0 : 255, short_type ? 0 : 128, 0),
            "vertex type 0x%x: read %u,%u,%u,%u", types[i], px[0], px[1], px[2], px[3]);
      CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(),
            "vertex type 0x%x: context failed", types[i]);
   }
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteBuffers(1, &buffer);
}

static void
snorm_attachments(void)
{
   const GLenum internal[] = {GL_R8_SNORM, GL_RG8_SNORM, GL_RGB8_SNORM, GL_RGBA8_SNORM};
   const GLenum format[] = {GL_RED, GL_RG, GL_RGB, GL_RGBA};
   GLuint texture, framebuffer;
   p_glGenTextures(1, &texture);
   p_glBindTexture(GL_TEXTURE_2D, texture);
   p_glGenFramebuffers(1, &framebuffer);
   p_glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   p_glClampColor(GL_CLAMP_READ_COLOR, GL_FALSE);
   for (unsigned i = 0; i < 4; ++i) {
      p_glTexImage2D(GL_TEXTURE_2D, 0, internal[i], 4, 4, 0, format[i], GL_BYTE, NULL);
      p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
      GLenum status = p_glCheckFramebufferStatus(GL_FRAMEBUFFER);
      CHECK(status == GL_FRAMEBUFFER_COMPLETE, "snorm 0x%x: framebuffer 0x%x", internal[i], status);
      if (status != GL_FRAMEBUFFER_COMPLETE)
         continue;
      p_glClearColor(-1.0f, -0.5f, 0.25f, 0.75f);
      p_glClear(GL_COLOR_BUFFER_BIT);
      float px[4] = {0};
      p_glReadPixels(2, 2, 1, 1, GL_RGBA, GL_FLOAT, px);
      const float expected[4] = {-1.0f, i >= 1 ? -0.5f : 0.0f,
                                 i >= 2 ? 0.25f : 0.0f, i >= 3 ? 0.75f : 1.0f};
      for (unsigned c = 0; c < 4; ++c)
         CHECK(fabsf(px[c] - expected[c]) < 0.01f,
               "snorm 0x%x: component %u read %f expected %f", internal[i], c, px[c], expected[c]);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "snorm attachments: context failed");
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
   p_glClampColor(GL_CLAMP_READ_COLOR, GL_FIXED_ONLY);
   p_glDeleteFramebuffers(1, &framebuffer);
   p_glDeleteTextures(1, &texture);
}

static void
norm16_filtering(void)
{
   static const char *vs =
      "#version 330 core\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "}\n";
   static const char *fs =
      "#version 330 core\n"
      "uniform sampler2D tex; out vec4 color;\n"
      "void main() { color = texture(tex, vec2(0.5)); }\n";
   GLuint prog = link_program(vs, fs, "norm16 filtering");
   GLuint vao, texture;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenTextures(1, &texture);
   p_glBindTexture(GL_TEXTURE_2D, texture);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
   const uint16_t unorm[8] = {0, 65535, 32768, 65535, 65535, 0, 32768, 65535};
   const int16_t snorm[8] = {-32767, 32767, 0, 32767, 32767, -32767, 0, 32767};
   p_glUseProgram(prog);
   for (unsigned i = 0; i < 2; ++i) {
      p_glTexImage2D(GL_TEXTURE_2D, 0, i ? GL_RGBA16_SNORM : GL_RGBA16,
                    2, 1, 0, GL_RGBA, i ? GL_SHORT : GL_UNSIGNED_SHORT,
                    i ? (const void *)snorm : (const void *)unorm);
      p_glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
      p_glClear(GL_COLOR_BUFFER_BIT);
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
      uint8_t px[4];
      read_center(px, W, H);
      CHECK(near(px, i ? 0 : 128, i ? 0 : 128, i ? 0 : 128),
            "%snorm16 linear filtering: read %u,%u,%u,%u", i ? "s" : "u", px[0], px[1], px[2], px[3]);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "norm16 filtering: context failed");
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteTextures(1, &texture);
}

/* What a draw leaves in a 16-bit normalized target is a normalized number,
 * also where the driver keeps the texels as floats: between 0 or -1 and 1,
 * and zero for NaN, which a pack that blends each frame into the last would
 * never be rid of. A float target, drawn to by the same program, keeps what
 * it is given. */
static void
norm16_attachments(void)
{
   static const char *vs =
      "#version 330 core\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "}\n";
   static const char *write_fs =
      "#version 330 core\n"
      "uniform int nan_bits; out vec4 color;\n"
      "void main() { color = vec4(intBitsToFloat(nan_bits), 2.0, -2.0, 0.25); }\n";
   static const char *read_fs =
      "#version 330 core\n"
      "uniform sampler2D tex; uniform vec4 expected; out vec4 color;\n"
      "void main() {\n"
      "  vec4 t = texelFetch(tex, ivec2(0), 0);\n"
      "  bool number = (floatBitsToInt(t.x) & 0x7fffffff) <= 0x7f800000;\n"
      "  bool x = expected.x > 8.0 ? !number : number && abs(t.x - expected.x) < 1e-3;\n"
      "  color = vec4(x, all(lessThan(abs(t.yz - expected.yz), vec2(1e-3))), abs(t.w - expected.w) < 1e-3, 1.0);\n"
      "}\n";
   /* And imageStore, to a format the shader names and one it leaves open. */
   static const char *store_cs =
      "#version 430 core\n"
      "layout(local_size_x = 1) in;\n"
      "layout(%s) uniform writeonly image2D image; uniform int nan_bits;\n"
      "void main() { imageStore(image, ivec2(0), vec4(intBitsToFloat(nan_bits), 2.0, -2.0, 0.25)); }\n";
   static const struct { GLenum format; const char *name, *layout; float expected[4]; } cases[] = {
      { GL_RGBA16, "unorm16", NULL, { 0, 1, 0, 0.25f } },
      { GL_RGBA32F, "float32", NULL, { 9, 2, -2, 0.25f } },
      { GL_RGBA16_SNORM, "snorm16", NULL, { 0, 1, -1, 0.25f } },
      { GL_RGBA16, "unorm16 again", NULL, { 0, 1, 0, 0.25f } },
      { GL_RGBA16, "unorm16 image", "rgba16", { 0, 1, 0, 0.25f } },
      { GL_RGBA32F, "float32 image", "rgba32f", { 9, 2, -2, 0.25f } },
      { GL_RGBA16_SNORM, "snorm16 image", "rgba16_snorm", { 0, 1, -1, 0.25f } },
      { GL_RGBA16, "open unorm16 image", "", { 0, 1, 0, 0.25f } },
   };
   GLuint write_prog = link_program(vs, write_fs, "norm16 attachments write");
   GLuint read_prog = link_program(vs, read_fs, "norm16 attachments read");
   GLuint vao, fbo;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenFramebuffers(1, &fbo);
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      GLuint texture;
      p_glGenTextures(1, &texture);
      p_glBindTexture(GL_TEXTURE_2D, texture);
      p_glTexImage2D(GL_TEXTURE_2D, 0, cases[i].format, 1, 1, 0, GL_RGBA, GL_FLOAT, NULL);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      GLuint store_prog = 0;
      if (cases[i].layout) {
         char source[512], *open = NULL;
         snprintf(source, sizeof(source), store_cs, cases[i].layout);
         if (!cases[i].layout[0] && (open = strstr(source, "layout() ")))
            memset(open, ' ', strlen("layout() "));
         GLuint shader = compile(GL_COMPUTE_SHADER, source);
         store_prog = p_glCreateProgram();
         p_glAttachShader(store_prog, shader);
         p_glLinkProgram(store_prog);
         p_glDeleteShader(shader);
         p_glUseProgram(store_prog);
         p_glUniform1i(p_glGetUniformLocation(store_prog, "nan_bits"), 0x7fc00000);
         p_glBindImageTexture(0, texture, 0, GL_FALSE, 0, GL_WRITE_ONLY, cases[i].format);
         p_glDispatchCompute(1, 1, 1);
         p_glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
      } else {
         p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
         p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
         p_glViewport(0, 0, 1, 1);
         p_glUseProgram(write_prog);
         p_glUniform1i(p_glGetUniformLocation(write_prog, "nan_bits"), 0x7fc00000);
         p_glDrawArrays(GL_TRIANGLES, 0, 3);
         p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
         p_glViewport(0, 0, W, H);
      }
      p_glUseProgram(read_prog);
      p_glUniform4fv(p_glGetUniformLocation(read_prog, "expected"), 1, cases[i].expected);
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
      uint8_t px[4];
      read_center(px, W, H);
      p_glDeleteProgram(store_prog);
      CHECK(near(px, 255, 255, 255), "%s: NaN %s, 2 and -2 %s, 0.25 %s", cases[i].name,
            px[0] ? "right" : "wrong", px[1] ? "right" : "wrong", px[2] ? "right" : "wrong");
      p_glDeleteTextures(1, &texture);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "norm16 attachments: context failed");
   p_glUseProgram(0);
   p_glDeleteProgram(write_prog);
   p_glDeleteProgram(read_prog);
   p_glDeleteFramebuffers(1, &fbo);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
}

/* What a shader stores the next one reads after glMemoryBarrier, with nothing
 * else between them: draw to draw in one render target, by a buffer and by an
 * image (r32f, and r8 that WebGPU can't store to), and draw to dispatch to
 * draw. Each step adds one, so a step that read too early shows. */
static void
shader_barriers(void)
{
   static const char *vs =
      "#version 430 core\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "}\n";
#define BARRIER_DECLS                                                        \
      "layout(std430, binding=0) buffer Data { uint count; };\n"             \
      "layout(r32f, binding=0) uniform image2D image;\n"                     \
      "layout(r8, binding=1) uniform writeonly image2D small;\n"             \
      "uniform sampler2D small_tex;\n"
#define BARRIER_STEP                                                         \
      "  float was = imageLoad(image, ivec2(0)).r;\n"                        \
      "  uint small_was = uint(round(texelFetch(small_tex, ivec2(0), 0).r * 255.0));\n" \
      "  if (was == float(count) && small_was == count) {\n"                 \
      "    imageStore(image, ivec2(0), vec4(was + 1.0));\n"                  \
      "    imageStore(small, ivec2(0), vec4(float(small_was + 1u) / 255.0));\n" \
      "    count = count + 1u;\n"                                            \
      "  }\n"
   static const char *step_fs =
      "#version 430 core\n" BARRIER_DECLS "out vec4 color;\n"
      "void main() {\n" BARRIER_STEP "  color = vec4(0.0);\n}\n";
   static const char *step_cs =
      "#version 430 core\nlayout(local_size_x=1) in;\n" BARRIER_DECLS
      "void main() {\n" BARRIER_STEP "}\n";
   static const char *show_fs =
      "#version 430 core\n"
      "layout(std430, binding=0) buffer Data { uint count; }; out vec4 color;\n"
      "void main() { color = vec4(float(count) / 255.0, 0.0, 0.0, 1.0); }\n";
   GLuint step = link_program(vs, step_fs, "shader barriers draw");
   GLuint show = link_program(vs, show_fs, "shader barriers show");
   GLuint shader = compile(GL_COMPUTE_SHADER, step_cs), dispatch = p_glCreateProgram();
   p_glAttachShader(dispatch, shader);
   p_glLinkProgram(dispatch);
   p_glDeleteShader(shader);
   GLuint vao, buffer, textures[2], target, fbo;
   const uint32_t zero = 0;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenBuffers(1, &buffer);
   p_glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
   p_glBufferData(GL_SHADER_STORAGE_BUFFER, 4, &zero, GL_DYNAMIC_DRAW);
   p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
   p_glGenTextures(2, textures);
   for (unsigned i = 0; i < 2; ++i) {
      const float none = 0;
      p_glBindTexture(GL_TEXTURE_2D, textures[i]);
      p_glTexImage2D(GL_TEXTURE_2D, 0, i ? GL_R8 : GL_R32F, 1, 1, 0, GL_RED, GL_FLOAT, &none);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      p_glBindImageTexture(i, textures[i], 0, GL_FALSE, 0, i ? GL_WRITE_ONLY : GL_READ_WRITE, i ? GL_R8 : GL_R32F);
   }
   p_glGenTextures(1, &target);
   p_glBindTexture(GL_TEXTURE_2D, target);
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
   p_glGenFramebuffers(1, &fbo);
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
   p_glBindTexture(GL_TEXTURE_2D, textures[1]);
   p_glViewport(0, 0, 1, 1);
   const GLbitfield bits = GL_SHADER_STORAGE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                           GL_TEXTURE_FETCH_BARRIER_BIT;
   unsigned want = 0;
   for (unsigned i = 0; i < 12; ++i, ++want) {
      if (i % 4 == 3) {
         p_glUseProgram(dispatch);
         p_glDispatchCompute(1, 1, 1);
      } else {
         p_glUseProgram(step);
         p_glDrawArrays(GL_TRIANGLES, 0, 3);
      }
      p_glMemoryBarrier(bits);
   }
   p_glUseProgram(show);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t px[4];
   p_glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
   CHECK(px[0] == want, "shader barriers: %u of %u steps saw the one before", px[0], want);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "shader barriers: context failed");
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
   p_glViewport(0, 0, W, H);
   p_glUseProgram(0);
   p_glDeleteProgram(step);
   p_glDeleteProgram(show);
   p_glDeleteProgram(dispatch);
   p_glDeleteFramebuffers(1, &fbo);
   p_glDeleteTextures(2, textures);
   p_glDeleteTextures(1, &target);
   p_glDeleteBuffers(1, &buffer);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
}

/* An unlimited frame rate is that of the frames drawn, not of the frames
 * asked for: a swap that waits for no animation frame still has to wait for
 * the GPU, or the picture falls further behind with each one. Draw frames
 * that take it a while, then see how much of the work is left. */
static double
now_ms(void)
{
   struct timespec t;
   clock_gettime(CLOCK_MONOTONIC, &t);
   return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void
unlimited_frames(wink_surface *surface)
{
   static const char *vs =
      "#version 330 core\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "}\n";
   static const char *fs =
      "#version 330 core\n"
      "uniform int turns; out vec4 color;\n"
      "void main() {\n"
      "  float x = gl_FragCoord.x * 0.01;\n"
      "  for (int i = 0; i < turns; ++i) x = sin(x * 1.7 + gl_FragCoord.y);\n"
      "  color = vec4(x);\n"
      "}\n";
   enum { SIZE = 1024, FRAMES = 40 };
   GLuint prog = link_program(vs, fs, "unlimited frames");
   GLuint vao, texture, fbo;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenTextures(1, &texture);
   p_glBindTexture(GL_TEXTURE_2D, texture);
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SIZE, SIZE, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
   p_glGenFramebuffers(1, &fbo);
   p_glUseProgram(prog);
   uint8_t px[4];
   /* Find a cost of some 8 ms a frame, whatever the GPU. */
   int turns = 16;
   for (;; turns *= 2) {
      p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
      p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
      p_glViewport(0, 0, SIZE, SIZE);
      p_glUniform1i(p_glGetUniformLocation(prog, "turns"), turns);
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
      p_glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      const double start = now_ms();
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
      p_glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      if (now_ms() - start > 8 || turns >= 1 << 14)
         break;
   }
   wink_swap_interval(surface, 0);
   const double start = now_ms();
   for (unsigned i = 0; i < FRAMES; ++i) {
      p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
      p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
      p_glClear(GL_COLOR_BUFFER_BIT);
      wink_swap_buffers(surface);
   }
   const double drawn = now_ms();
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
   const double end = now_ms(), frame = (end - start) / FRAMES;
   note("unlimited frames: %.1f ms each with %d turns, the GPU %.1f ms behind", frame, turns, end - drawn);
   CHECK(end - drawn < 6 * frame, "unlimited frames: the GPU was %.1f frames behind after %u",
         (end - drawn) / frame, (unsigned)FRAMES);
   wink_swap_interval(surface, (init_flags & WINK_INIT_GL_ON_MAIN_THREAD) ? 1 : WINK_SWAP_UNPACED);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "unlimited frames: context failed");
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
   p_glViewport(0, 0, W, H);
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glDeleteFramebuffers(1, &fbo);
   p_glDeleteTextures(1, &texture);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
}

/* A comparison-enabled depth texture is still read as raw depth by
 * texelFetch: this operation has no sampler. */
static void
raw_shadow_depth(void)
{
   const char *vs = "#version 330 core\n"
      "void main() { vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
      "gl_Position=vec4(p*2.0-1.0,0,1); }\n";
   const char *fs = "#version 330 core\n"
      "uniform sampler2D depth; out vec4 color;"
      "void main() { color=vec4(texelFetch(depth,ivec2(0),0).r,0,0,1); }\n";
   GLuint tex, vao;
   const float depth = 0.25f;
   p_glGenTextures(1, &tex);
   p_glBindTexture(GL_TEXTURE_2D, tex);
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT16, 1, 1, 0,
                 GL_DEPTH_COMPONENT, GL_FLOAT, &depth);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
   GLuint prog = link_program(vs, fs, "raw shadow depth");
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glUseProgram(prog);
   p_glClearColor(0, 0, 0, 1);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t px[4];
   read_center(px, W, H);
   CHECK(near(px, 64, 0, 0), "raw shadow depth: read %u,%u,%u,%u", px[0], px[1], px[2], px[3]);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "raw shadow depth: context failed");
   p_glUseProgram(0);
   p_glBindVertexArray(0);
   p_glDeleteProgram(prog);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteTextures(1, &tex);
}

static void
external_image(wink_context *original, wink_surface *surface)
{
   const GLenum external = 0x8D65; /* GL_TEXTURE_EXTERNAL_OES */
   typedef void (*Import)(GLenum, void *);
   Import import = (Import)wink_get_proc_address("glEGLImageTargetTexture2DOES");
   CHECK(import != NULL, "external image import entry point");
   if (!import)
      return;
   int status;
   CHECK(!wink_image_create_texture_2d(0, &status) && status == WINK_ERROR_BAD_ATTRIBUTE,
         "external image rejects missing texture");
   GLuint source, fbo;
   p_glGenTextures(1, &source);
   p_glActiveTexture(GL_TEXTURE0);
   p_glBindTexture(GL_TEXTURE_2D, source);
   const uint8_t red[] = {255, 0, 0, 255}, blue[] = {0, 0, 255, 255};
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   wink_image *image = wink_image_create_texture_2d(source, &status);
   CHECK(image && status == WINK_OK, "external image export: %d", status);
   if (!image) {
      p_glDeleteTextures(1, &source);
      return;
   }
   /* A GPU write after export must be visible to the imported sibling. */
   p_glGenFramebuffers(1, &fbo);
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, source, 0);
   p_glClearColor(0, 1, 0, 1);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
   p_glDeleteFramebuffers(1, &fbo);
   /* Redefinition and deletion must not change or free the exported storage. */
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, blue);
   p_glDeleteTextures(1, &source);

   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_ES;
   ca.major = 3;
   ca.minor = 0;
   wink_context *other = wink_context_create(&ca, &status);
   CHECK(other && status == WINK_OK, "external image independent context: %d", status);
   if (!other) {
      wink_image_destroy(image);
      return;
   }
   CHECK(wink_make_current(other, surface, surface) == WINK_OK,
         "external image make independent context current");
   GLuint texture, vao;
   p_glGenTextures(1, &texture);
   p_glBindTexture(external, texture);
   import(external, image);
   /* No GL readback between import and destroy: in remote mode the import
    * may still be queued on glthread when the handle is released. */
   wink_image_destroy(image);
   CHECK(p_glGetError() == GL_NO_ERROR, "external image import");
   /* Destroying the handle releases only its ownership, not the sibling's. */
   import(external, image);
   CHECK(p_glGetError() == GL_INVALID_VALUE, "external image rejects destroyed handle");
   wink_image_destroy(image);
   const char *vs = "#version 300 es\n"
      "void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
      "gl_Position=vec4(p*2.0-1.0,0,1);}";
   const char *fs = "#version 300 es\n"
      "#extension GL_OES_EGL_image_external_essl3 : require\n"
      "precision highp float; uniform samplerExternalOES image; out vec4 color;"
      "void main(){color=texture(image,vec2(0.5));}";
   GLuint prog = link_program(vs, fs, "external image");
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glUseProgram(prog);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0, 0, 0, 1);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t px[4];
   read_center(px, W, H);
   CHECK(near(px, 0, 255, 0), "external image retained GPU write: %u,%u,%u,%u",
         px[0], px[1], px[2], px[3]);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "external image context failed");
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glDeleteTextures(1, &texture);
   p_glDeleteVertexArrays(1, &vao);
   CHECK(wink_make_current(original, surface, surface) == WINK_OK,
         "external image restore context");
   wink_context_destroy(other);
}

static void
buffer_read_sources(void)
{
   const uint32_t original[4] = {3, 11, 29, 47};
   uint32_t data[4] = {0};
   GLuint buffers[3];
   p_glGenBuffers(3, buffers);
   p_glBindBuffer(GL_COPY_READ_BUFFER, buffers[0]);
   p_glBufferData(GL_COPY_READ_BUFFER, sizeof(original), original, GL_STATIC_DRAW);
   p_glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof(data), data);
   CHECK(memcmp(data, original, sizeof(data)) == 0, "CPU-authored buffer read");

   p_glBindBuffer(GL_COPY_WRITE_BUFFER, buffers[1]);
   p_glBufferData(GL_COPY_WRITE_BUFFER, sizeof(data), NULL, GL_STATIC_DRAW);
   p_glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizeof(data));
   p_glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(data), data);
   CHECK(memcmp(data, original, sizeof(data)) == 0, "GPU-copied buffer read");
   p_glBindBuffer(GL_COPY_READ_BUFFER, buffers[1]);
   p_glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 12, 4);
   p_glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(data), data);
   CHECK(data[0] == 3 && data[1] == 11 && data[2] == 29 && data[3] == 3,
         "CPU-authored self-copy preserved other bytes");
   p_glBindBuffer(GL_COPY_READ_BUFFER, buffers[0]);
   p_glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizeof(data));
   p_glBindBuffer(GL_COPY_WRITE_BUFFER, buffers[2]);
   p_glBufferData(GL_COPY_WRITE_BUFFER, sizeof(data), original, GL_STATIC_DRAW);
   p_glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 12, 4);
   p_glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(data), data);
   CHECK(data[0] == 3 && data[1] == 11 && data[2] == 29 && data[3] == 3,
         "partial copy preserved an unread destination");
   p_glBindBuffer(GL_COPY_WRITE_BUFFER, buffers[1]);

   static const char *cs =
      "#version 430 core\n"
      "layout(local_size_x=1) in;\n"
      "layout(std430, binding=0) buffer Data { uint values[]; };\n"
      "void main() { values[gl_GlobalInvocationID.x] += 17u; }\n";
   GLuint shader = compile(GL_COMPUTE_SHADER, cs), prog = p_glCreateProgram();
   p_glAttachShader(prog, shader);
   p_glLinkProgram(prog);
   GLint linked = 0;
   p_glGetProgramiv(prog, GL_LINK_STATUS, &linked);
   CHECK(linked, "buffer read compute program linked");
   p_glUseProgram(prog);
   p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffers[1]);
   p_glDispatchCompute(4, 1, 1);
   p_glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
   p_glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(data), data);
   for (unsigned i = 0; i < 4; ++i)
      CHECK(data[i] == original[i] + 17, "GPU-written buffer read %u: %u", i, data[i]);

   GLuint persistent;
   p_glGenBuffers(1, &persistent);
   p_glBindBuffer(GL_COPY_READ_BUFFER, persistent);
   const GLbitfield flags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT |
                            GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
   p_glBufferStorage(GL_COPY_READ_BUFFER, sizeof(data), original, flags);
   uint32_t *mapped = p_glMapBufferRange(GL_COPY_READ_BUFFER, 0, sizeof(data), flags);
   CHECK(mapped && memcmp(mapped, original, sizeof(data)) == 0, "CPU-authored persistent read");
   if (mapped) {
      p_glBindBuffer(GL_COPY_READ_BUFFER, buffers[1]);
      p_glBindBuffer(GL_COPY_WRITE_BUFFER, persistent);
      p_glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, sizeof(data));
      p_glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
      p_glFinish();
      for (unsigned i = 0; i < 4; ++i)
         CHECK(mapped[i] == original[i] + 17, "GPU-copied persistent read %u: %u", i, mapped[i]);
      mapped[0] = 123;
      p_glFinish();
      p_glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof(data), data);
      CHECK(data[0] == 123 && data[3] == original[3] + 17,
            "persistent CPU write preserved GPU data: %u, %u", data[0], data[3]);
      p_glUnmapBuffer(GL_COPY_WRITE_BUFFER);
   }
   p_glDeleteBuffers(1, &persistent);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "buffer reads: context failed");
   p_glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glDeleteShader(shader);
   p_glDeleteBuffers(3, buffers);
}

/* Texture copies and blits among clears, uploads and each other, with nothing
 * read until the end: each has to see what was written before it and nothing
 * written after. Then a depth texture, copied and sampled through a blit. */
extern uint64_t gex_wgpu_copies_in_batch;

static void
batched_copies(void)
{
   enum { N = 16, COUNT = 7 };
   GLuint tex[COUNT], fbo[COUNT], depth[2], depth_fbo[2];
   p_glGenTextures(COUNT, tex);
   p_glGenFramebuffers(COUNT, fbo);
   for (int i = 0; i < COUNT; ++i) {
      p_glBindTexture(GL_TEXTURE_2D, tex[i]);
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, N, N, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      p_glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
      p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
   }
   p_glFinish();
   const uint64_t before = gex_wgpu_copies_in_batch;
#define FILL(i, r, g, b)                                                     \
   (p_glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]), p_glClearColor(r, g, b, 1), \
    p_glClear(GL_COLOR_BUFFER_BIT))
#define COPY(from, to)                                                       \
   p_glCopyImageSubData(tex[from], GL_TEXTURE_2D, 0, 0, 0, 0, tex[to],       \
                        GL_TEXTURE_2D, 0, 0, 0, 0, N, N, 1)
#define BLIT(from, to, x1)                                                   \
   (p_glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[from]),                     \
    p_glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[to]),                       \
    p_glBlitFramebuffer(0, 0, x1, N, 0, 0, N, N, GL_COLOR_BUFFER_BIT, GL_NEAREST))
   FILL(0, 1, 0, 0);
   COPY(0, 1);                   /* 1 red */
   FILL(0, 0, 1, 0);
   BLIT(0, 2, N);                /* 2 green */
   BLIT(1, 3, N / 2);            /* 3 red, scaled */
   uint8_t blue[N * N * 4];
   for (int i = 0; i < N * N; ++i)
      memcpy(blue + i * 4, (const uint8_t[4]){0, 0, 255, 255}, 4);
   p_glBindTexture(GL_TEXTURE_2D, tex[0]);
   p_glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, N, N, GL_RGBA, GL_UNSIGNED_BYTE, blue);
   COPY(0, 4);                   /* 4 blue */
   COPY(3, 5);                   /* 5 red */
   FILL(1, 1, 1, 0);
   FILL(3, 1, 1, 0);
   COPY(4, 6);
   COPY(5, 6);                   /* 6 red, over blue */
   const uint64_t batched = gex_wgpu_copies_in_batch - before;
   static const int want[COUNT][3] = {
      {0, 0, 255}, {255, 255, 0}, {0, 255, 0}, {255, 255, 0},
      {0, 0, 255}, {255, 0, 0}, {255, 0, 0},
   };
   for (int i = 0; i < COUNT; ++i) {
      uint8_t px[4];
      p_glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
      read_center(px, N, N);
      CHECK(near(px, want[i][0], want[i][1], want[i][2]),
            "batched copies: texture %d is %u,%u,%u", i, px[0], px[1], px[2]);
   }
   /* A remote context may not have run them until the reads above. */
   p_glFinish();
   CHECK(batched || gex_wgpu_copies_in_batch > before, "batched copies: none was");
#undef FILL
#undef COPY
#undef BLIT

   p_glGenTextures(2, depth);
   p_glGenFramebuffers(2, depth_fbo);
   for (int i = 0; i < 2; ++i) {
      p_glBindTexture(GL_TEXTURE_2D, depth[i]);
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, N, N, 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      p_glBindFramebuffer(GL_FRAMEBUFFER, depth_fbo[i]);
      p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth[i], 0);
      p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
   }
   p_glBindFramebuffer(GL_FRAMEBUFFER, depth_fbo[0]);
   p_glClearDepth(0.25);
   p_glClear(GL_DEPTH_BUFFER_BIT);
   p_glCopyImageSubData(depth[0], GL_TEXTURE_2D, 0, 0, 0, 0, depth[1],
                        GL_TEXTURE_2D, 0, 0, 0, 0, N, N, 1);
   p_glClearDepth(1.0);
   p_glClear(GL_DEPTH_BUFFER_BIT);
   p_glBindFramebuffer(GL_FRAMEBUFFER, depth_fbo[1]);
   float z = 0;
   p_glReadPixels(N / 2, N / 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &z);
   CHECK(fabsf(z - 0.25f) < 0.001f, "batched copies: depth %f", z);

   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "batched copies: GL error 0x%x", err);
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
   p_glBindTexture(GL_TEXTURE_2D, 0);
   p_glDeleteFramebuffers(COUNT, fbo);
   p_glDeleteFramebuffers(2, depth_fbo);
   p_glDeleteTextures(COUNT, tex);
   p_glDeleteTextures(2, depth);
}

/* Names from glGen* and glCreate* of each kind, few and many at a time, with
 * some deleted in between and some deleted that were never given: each name in
 * use once, and only glCreate*'s with an object. */
static void
object_names(void)
{
   if (!p_glCreateTextures) {
      note("object names: no direct state access, skipped");
      return;
   }
#define NAMES(gen, create, del, is)                                          \
   {                                                                         \
      GLuint live[600] = {0};                                                \
      unsigned n = 0, bad = 0;                                               \
      for (unsigned round = 0; round < 30; ++round) {                        \
         const GLsizei want = round % 7 == 6 ? 40 : 1 + round % 5;           \
         GLuint made[2][40];                                                 \
         gen(want, made[0]);                                                 \
         create(want, made[1]);                                              \
         for (unsigned k = 0; k < 2; ++k) {                                  \
            for (GLsizei i = 0; i < want; ++i) {                             \
               bad += !made[k][i];                                           \
               for (unsigned j = 0; j < n; ++j)                              \
                  bad += live[j] == made[k][i];                              \
               live[n++] = made[k][i];                                       \
            }                                                                \
         }                                                                   \
         bad += is(made[0][0]) != GL_FALSE;                                  \
         bad += is(made[1][0]) != GL_TRUE;                                   \
         if (round % 3 == 2) {                                               \
            del(2, live + n - 2);                                            \
            n -= 2;                                                          \
            /* the next ones, reserved or not */                             \
            GLuint next[8];                                                  \
            unsigned others = 0;                                             \
            for (GLuint i = 1; i <= 8; ++i) {                                \
               bool mine = false;                                            \
               for (unsigned j = 0; j < n; ++j)                              \
                  mine |= live[j] == live[n - 1] + i;                        \
               if (!mine)                                                    \
                  next[others++] = live[n - 1] + i;                          \
            }                                                                \
            del(others, next);                                               \
         }                                                                   \
      }                                                                      \
      CHECK(!bad, "object names: %u wrong from " #gen " and " #create, bad);  \
      del(n, live);                                                          \
   }
#define CREATE_2D(n, names) p_glCreateTextures(GL_TEXTURE_2D, n, names)
#define CREATE_CUBE(n, names) p_glCreateTextures(GL_TEXTURE_CUBE_MAP, n, names)
   NAMES(p_glGenTextures, CREATE_2D, p_glDeleteTextures, p_glIsTexture)
   NAMES(p_glGenTextures, CREATE_CUBE, p_glDeleteTextures, p_glIsTexture)
   NAMES(p_glGenFramebuffers, p_glCreateFramebuffers, p_glDeleteFramebuffers,
         p_glIsFramebuffer)
   NAMES(p_glGenVertexArrays, p_glCreateVertexArrays, p_glDeleteVertexArrays,
         p_glIsVertexArray)
   NAMES(p_glGenBuffers, p_glCreateBuffers, p_glDeleteBuffers, p_glIsBuffer)
#undef NAMES
   /* glGenSamplers' names have objects already. */
   GLuint samplers[100], textures[2];
   for (unsigned i = 0; i < 50; ++i) {
      p_glGenSamplers(1, samplers + 2 * i);
      p_glCreateSamplers(1, samplers + 2 * i + 1);
   }
   unsigned bad = 0;
   for (unsigned i = 0; i < 100; ++i) {
      bad += !p_glIsSampler(samplers[i]);
      for (unsigned j = 0; j < i; ++j)
         bad += samplers[i] == samplers[j];
   }
   CHECK(!bad, "object names: %u wrong samplers", bad);
   p_glDeleteSamplers(100, samplers);
   /* Each its own kind of texture. */
   p_glCreateTextures(GL_TEXTURE_2D, 1, textures);
   p_glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, textures + 1);
   p_glBindTexture(GL_TEXTURE_2D, textures[0]);
   p_glBindTexture(GL_TEXTURE_CUBE_MAP, textures[1]);
   p_glBindTexture(GL_TEXTURE_2D, 0);
   p_glBindTexture(GL_TEXTURE_CUBE_MAP, 0);
   p_glDeleteTextures(2, textures);
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "object names: GL error 0x%x", err);
}

/* Outside the core profile an application may bind a name it made up, also
 * one the driver was about to give out. Each name must stay one object:
 * textures of different sizes tell. */
static void
made_up_names(void)
{
   enum { N = 24 };
   GLuint names[3 * N];
   unsigned n = 0, bad = 0;
   for (unsigned i = 0; i < N; ++i)
      p_glGenTextures(1, &names[n++]);
   for (unsigned i = 0; i < N; ++i) /* the next ones, never asked for */
      names[n++] = names[N - 1] + 1 + i;
   for (unsigned i = N; i < n; ++i) {
      p_glBindTexture(GL_TEXTURE_2D, names[i]);
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1 + i, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
   }
   for (unsigned i = 0; i < N; ++i) {
      p_glGenTextures(1, &names[n]);
      for (unsigned j = 0; j < n; ++j)
         bad += names[j] == names[n];
      p_glBindTexture(GL_TEXTURE_2D, names[n]);
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1 + n, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
      ++n;
   }
   CHECK(!bad, "made-up names: glGenTextures gave out %u that were in use", bad);
   for (unsigned i = N; i < n; ++i) {
      GLint width = 0;
      p_glBindTexture(GL_TEXTURE_2D, names[i]);
      p_glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &width);
      bad += width != (GLint)(1 + i);
   }
   CHECK(!bad, "made-up names: %u textures are not the ones made", bad);
   p_glBindTexture(GL_TEXTURE_2D, 0);
   p_glDeleteTextures(n, names);
   CHECK(p_glGetError() == GL_NO_ERROR, "made-up names: GL error");
}

/* GL's provoking vertex is the last of a triangle and WGSL's the first: the
 * driver turns the indices, of each draw and then of the whole buffer. Every
 * vertex but the provoking ones is white. Drawn often enough to get to the
 * second, from an offset that is no multiple of three, and after a write that
 * makes other vertices provoking. Then a varying that is the same at every
 * vertex, which must cost no reordering. */
extern uint64_t gex_wgpu_provoking_draws, gex_wgpu_provoking_whole;

static void
flat_varyings(void)
{
   static const char *vs =
      "#version 330 core\n"
      "layout(location = 0) in vec2 pos;\n"
      "layout(location = 1) in vec3 tint;\n"
      "flat out vec3 v_tint;\n"
      "void main() { v_tint = tint; gl_Position = vec4(pos, 0.0, 1.0); }\n";
   static const char *fs =
      "#version 330 core\n"
      "flat in vec3 v_tint;\n"
      "out vec4 color;\n"
      "void main() { color = vec4(v_tint, 1.0); }\n";
   static const char *vs_same =
      "#version 330 core\n"
      "layout(location = 0) in vec2 pos;\n"
      "uniform mat3 turn;\n"
      "out vec3 v_tint;\n"
      "void main() {\n"
      "   v_tint = normalize(turn * vec3(0.0, 1.0, 0.0));\n"
      "   gl_Position = vec4(pos, 0.0, 1.0);\n"
      "}\n";
   static const char *fs_same =
      "#version 330 core\n"
      "in vec3 v_tint;\n"
      "out vec4 color;\n"
      "void main() { color = vec4(v_tint, 1.0); }\n";
   static const int rgb[3][3] = { {255, 0, 0}, {0, 255, 0}, {0, 0, 255} };
   static const int white[3][3] = { {255, 255, 255}, {255, 255, 255}, {255, 255, 255} };
   static const int green[3][3] = { {0, 255, 0}, {0, 255, 0}, {0, 255, 0} };
   float v[3 * 4 * 5];
   for (int q = 0; q < 3; ++q) {
      const float x0 = -1.0f + 2.0f * q / 3.0f, x1 = -1.0f + 2.0f * (q + 1) / 3.0f;
      const float xy[8] = { x0, -1.0f, x1, -1.0f, x1, 1.0f, x0, 1.0f };
      for (int i = 0; i < 4; ++i) {
         float *o = v + (q * 4 + i) * 5;
         o[0] = xy[i * 2];
         o[1] = xy[i * 2 + 1];
         for (int c = 0; c < 3; ++c)
            o[2 + c] = i < 2 ? 1.0f : rgb[q][c] / 255.0f;
      }
   }
   /* From 0, and the same from 7; then with vertices 0 and 1 last. */
   static const GLushort idx[13] = { 0, 1, 2, 0, 2, 3, 9, 0, 1, 2, 0, 2, 3 };
   static const GLushort other[13] = { 1, 2, 0, 2, 3, 0, 9, 1, 2, 0, 2, 3, 0 };
   GLuint cmds[2][3 * 5];
   for (int c = 0; c < 2; ++c)
      for (int q = 0; q < 3; ++q) {
         const GLuint cmd[5] = { 6, 1, c ? 7 : 0, q * 4, 0 };
         memcpy(cmds[c] + q * 5, cmd, sizeof(cmd));
      }
   const GLuint flat = link_program(vs, fs, "flat varyings");
   const GLuint same = link_program(vs_same, fs_same, "convergent varying");
   GLuint vao = 0, bufs[3] = {0};
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenBuffers(3, bufs);
   p_glBindBuffer(GL_ARRAY_BUFFER, bufs[0]);
   p_glBufferData(GL_ARRAY_BUFFER, sizeof(v), v, GL_STATIC_DRAW);
   p_glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 20, NULL);
   p_glEnableVertexAttribArray(0);
   p_glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 20, (const void *)8);
   p_glEnableVertexAttribArray(1);
   p_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bufs[1]);
   p_glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);
   p_glBindBuffer(GL_DRAW_INDIRECT_BUFFER, bufs[2]);
   p_glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof(cmds), cmds, GL_STATIC_DRAW);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0, 0, 0, 1);
   p_glUseProgram(flat);
   char name[96];
   for (int i = 0; i < 10; ++i) {
      if (i == 5)
         p_glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof(other), other);
      for (int c = 0; c < 2; ++c) {
         p_glClear(GL_COLOR_BUFFER_BIT);
         p_glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT,
                                       (const void *)(uintptr_t)(sizeof(cmds[0]) * c),
                                       3, 0);
         snprintf(name, sizeof(name), "flat varyings draw %d from %d", i, c ? 7 : 0);
         check_thirds(name, i < 5 ? rgb : white);
      }
   }
   CHECK(gex_wgpu_provoking_draws > gex_wgpu_provoking_whole &&
            gex_wgpu_provoking_whole,
         "flat varyings: %d draws reordered, %d from a whole buffer",
         (int)gex_wgpu_provoking_draws, (int)gex_wgpu_provoking_whole);
   const uint64_t before = gex_wgpu_provoking_draws;
   static const float identity[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
   p_glUseProgram(same);
   p_glUniformMatrix3fv(p_glGetUniformLocation(same, "turn"), 1, GL_FALSE, identity);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, 3, 0);
   check_thirds("convergent varying", green);
   CHECK(gex_wgpu_provoking_draws == before, "convergent varying: %d draws reordered",
         (int)(gex_wgpu_provoking_draws - before));
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "flat varyings: GL error 0x%x", err);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteBuffers(3, bufs);
   p_glUseProgram(0);
   p_glDeleteProgram(flat);
   p_glDeleteProgram(same);
}

/* A buffer past WebGPU's default maxBufferSize of 256 MiB, which Sodium's
 * vertex arenas are with a shader pack, takes copies at its far end; and one
 * no device takes is GL_OUT_OF_MEMORY, with the context as it was. The big
 * one is read through a small one: a read of it would copy it whole. */
static void
large_buffers(void)
{
   const GLsizeiptr size = 440611920;
   GLint most = 0;
   p_glGetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &most);
   if (most < size) {
      note("large buffers: the device binds %d bytes, skipped", most);
      return;
   }
   const uint32_t original[4] = {5, 13, 31, 53};
   uint32_t data[4] = {0};
   GLuint buffers[3];
   p_glGenBuffers(3, buffers);
   p_glBindBuffer(GL_COPY_READ_BUFFER, buffers[0]);
   p_glBufferData(GL_COPY_READ_BUFFER, sizeof(original), original, GL_STATIC_DRAW);
   p_glBindBuffer(GL_COPY_WRITE_BUFFER, buffers[1]);
   p_glBufferStorage(GL_COPY_WRITE_BUFFER, size, NULL, 0);
   GLenum error = p_glGetError();
   CHECK(error == GL_NO_ERROR, "large buffer: error 0x%x", error);
   p_glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, size - 16, 16);
   p_glBufferData(GL_COPY_READ_BUFFER, sizeof(original), NULL, GL_STATIC_DRAW);
   p_glCopyBufferSubData(GL_COPY_WRITE_BUFFER, GL_COPY_READ_BUFFER, size - 16, 0, 16);
   p_glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof(data), data);
   CHECK(memcmp(data, original, sizeof(data)) == 0, "large buffer copy: %u %u %u %u",
         data[0], data[1], data[2], data[3]);

   p_glBindBuffer(GL_COPY_WRITE_BUFFER, buffers[2]);
   p_glBufferStorage(GL_COPY_WRITE_BUFFER, 0x7ffffff8, NULL, 0);
   error = p_glGetError();
   CHECK(error == GL_OUT_OF_MEMORY, "too large a buffer: error 0x%x", error);
   p_glDeleteBuffers(3, buffers);
   p_glFinish();
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "large buffers: context failed");
}

/* Repeated triangles in a single draw must read earlier primitives' writes.
 * Three increments distinguish coherent fetch from a once-per-draw snapshot. */
static void
norm16_readback(void)
{
   GLuint fbo, textures[2];
   p_glGenFramebuffers(1, &fbo);
   p_glGenTextures(2, textures);
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
   for (unsigned i = 0; i < 2; ++i) {
      const GLenum type = i ? GL_SHORT : GL_UNSIGNED_SHORT;
      p_glBindTexture(GL_TEXTURE_2D, textures[i]);
      p_glTexImage2D(GL_TEXTURE_2D, 0, i ? GL_RG16_SNORM : GL_RG16,
                    1, 1, 0, GL_RG, type, NULL);
      p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[i], 0);
      CHECK(p_glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
            "RG16 read framebuffer, signed=%u", i);
      GLint format = 0, read_type = 0;
      p_glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_FORMAT, &format);
      p_glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_TYPE, &read_type);
      CHECK(format == GL_RG && (GLenum)read_type == type,
            "RG16 preferred read pair, signed=%u: %x/%x", i, format, read_type);
      p_glClearColor(0.25f, 0.75f, 0.0f, 1.0f);
      p_glClear(GL_COLOR_BUFFER_BIT);
      uint16_t pixel[2] = { 0, 0 };
      p_glReadPixels(0, 0, 1, 1, GL_RG, type, pixel);
      const int max = i ? 32767 : 65535;
      CHECK(abs((int)pixel[0] - (int)lroundf(0.25f * max)) <= 1 &&
            abs((int)pixel[1] - (int)lroundf(0.75f * max)) <= 1,
            "RG16 read values, signed=%u: %u/%u", i, pixel[0], pixel[1]);
      CHECK(p_glGetError() == GL_NO_ERROR, "RG16 read GL error, signed=%u", i);
   }
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
   p_glDeleteFramebuffers(1, &fbo);
   p_glDeleteTextures(2, textures);
}

static void
mipmap_full_image(void)
{
   const struct {
      unsigned width, height;
      uint8_t level1[4];
      int level2;
   } cases[] = {
      {5, 3, {50, 150}, 100},
      {3, 1, {40}, -1},
      {1, 3, {20}, -1},
      {4, 4, {30, 110, 70, 150}, 90},
   };
   GLuint fbo;
   p_glGenFramebuffers(1, &fbo);
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
   p_glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
   p_glActiveTexture(GL_TEXTURE0);
   for (unsigned c = 0; c < sizeof(cases)/sizeof(cases[0]); ++c) {
      GLuint texture;
      p_glGenTextures(1, &texture);
      p_glBindTexture(GL_TEXTURE_2D, texture);
      uint8_t pixels[5 * 4 * 4];
      for (unsigned y = 0; y < cases[c].height; ++y) {
         for (unsigned x = 0; x < cases[c].width; ++x) {
            const unsigned i = 4 * (y * cases[c].width + x);
            pixels[i] = 40 * x + 20 * y;
            pixels[i+1] = 20; pixels[i+2] = 80; pixels[i+3] = 255;
         }
      }
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, cases[c].width, cases[c].height,
                    0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
      p_glGenerateMipmap(GL_TEXTURE_2D);
      for (unsigned level = 1; level <= (cases[c].level2 < 0 ? 1u : 2u); ++level) {
         const unsigned count = level == 1
            ? (cases[c].width > 1 ? cases[c].width / 2 : 1) *
              (cases[c].height > 1 ? cases[c].height / 2 : 1) : 1;
         p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                                 texture, level);
         CHECK(p_glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
               "mipmap full image framebuffer case=%u level=%u", c, level);
         uint8_t result[4 * 4];
         p_glReadPixels(0, 0, level == 1 && cases[c].width >= 4 ? 2 : 1,
                        level == 1 && cases[c].height >= 4 ? 2 : 1,
                        GL_RGBA, GL_UNSIGNED_BYTE, result);
         for (unsigned i = 0; i < count; ++i) {
            const int red = level == 1 ? cases[c].level1[i] : cases[c].level2;
            CHECK(near(result + 4*i, red, 20, 80) && result[4*i+3] == 255,
                  "mipmap full image case=%u level=%u texel=%u: %u,%u,%u,%u",
                  c, level, i, result[4*i], result[4*i+1], result[4*i+2], result[4*i+3]);
         }
      }
      p_glDeleteTextures(1, &texture);
   }
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
   p_glDeleteFramebuffers(1, &fbo);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "mipmap full image context failed");
}

/* Anisotropy must still filter within a level when mipmapping is disabled.
 * The phase puts isotropic samples on black stripes; a 16-texel anisotropic
 * footprint averages black and white. A green mip catches accidental mip
 * interpolation when WebGPU's required linear mip filter is enabled. */
static void
base_level_anisotropy(void)
{
   const char *vs = "#version 300 es\nvoid main(){"
      "vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
      "gl_Position=vec4(p*2.0-1.0,0,1);}";
   GLuint vao, texture;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenTextures(1, &texture);
   p_glActiveTexture(GL_TEXTURE0);
   p_glBindTexture(GL_TEXTURE_2D, texture);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1);
   p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
   p_glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
   for (unsigned axis = 0; axis < 2; ++axis) {
      uint8_t pixels[64 * 32 * 4];
      for (unsigned y = 0; y < 32; ++y) {
         for (unsigned x = 0; x < 64; ++x) {
            unsigned i = 4 * (y * 64 + x);
            pixels[i] = ((axis ? y : x) & 1) * 255;
            pixels[i+1] = 20; pixels[i+2] = 80; pixels[i+3] = 255;
         }
      }
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 32, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, pixels);
      for (unsigned i = 0; i < 32 * 16; ++i) {
         pixels[4*i] = 0; pixels[4*i+1] = 255;
         pixels[4*i+2] = 0; pixels[4*i+3] = 255;
      }
      p_glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 16, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, pixels);
      unsigned width = axis ? 64 : 4, height = axis ? 2 : 32;
      char fs[512];
      snprintf(fs, sizeof(fs), "#version 300 es\nprecision highp float;"
         "uniform sampler2D tex; out vec4 color; void main(){"
         "color=texture(tex,gl_FragCoord.xy/vec2(%u,%u)+vec2(%s));}",
         width, height, axis ? "0.0,0.5/32.0" : "0.5/64.0,0.0");
      GLuint prog = link_program(vs, fs, "base level anisotropy");
      p_glUseProgram(prog);
      p_glUniform1i(p_glGetUniformLocation(prog, "tex"), 0);
      p_glViewport(0, 0, width, height);
      const unsigned anisotropy[] = {1, 16, 1};
      for (unsigned i = 0; i < 3; ++i) {
         p_glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, anisotropy[i]);
         p_glDrawArrays(GL_TRIANGLES, 0, 3);
         uint8_t pixel[4]; read_center(pixel, width, height);
         CHECK(abs((int)pixel[0] - (anisotropy[i] > 1 ? 128 : 0)) <= 8 &&
               abs((int)pixel[1] - 20) <= 1 && abs((int)pixel[2] - 80) <= 1 &&
               pixel[3] == 255,
               "base level anisotropy axis=%u aniso=%u: %u,%u,%u,%u",
               axis, anisotropy[i], pixel[0], pixel[1], pixel[2], pixel[3]);
      }
      p_glUseProgram(0);
      p_glDeleteProgram(prog);
   }
   p_glViewport(0, 0, W, H);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteTextures(1, &texture);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(),
         "base level anisotropy context failed");
}

static void
integer_cube_lod(void)
{
   static const float axes[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
   const char *vs = "#version 320 es\nvoid main(){int i=gl_VertexID%3;"
      "gl_Position=vec4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1);}";
   const char *samples[] = {
      "texture(tex,dir)", "texture(tex,dir,params.w)",
      "textureGrad(tex,dir,0.5*u,0.5*v)", "textureLod(tex,params.xyz,2.0)"
   };
   for (unsigned sign = 0; sign < 2; ++sign) {
      GLuint texture;
      p_glGenTextures(1, &texture);
      p_glActiveTexture(GL_TEXTURE0);
      p_glBindTexture(GL_TEXTURE_CUBE_MAP, texture);
      p_glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
      p_glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      p_glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAX_LEVEL, 3);
      p_glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      p_glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      p_glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
      for (unsigned level = 0; level < 4; ++level) {
         const unsigned size = 8 >> level;
         for (unsigned face = 0; face < 6; ++face) {
            uint8_t pixels[8 * 8 * 4];
            for (unsigned p = 0; p < size * size; ++p) {
               pixels[p * 4] = sign ? -80 + level * 20 + face * 3 : 20 + level * 40 + face * 3;
               pixels[p * 4 + 1] = 7 + face * 19;
               pixels[p * 4 + 2] = 5 + level * 31;
               pixels[p * 4 + 3] = sign ? 127 : 255;
            }
            p_glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, level,
               sign ? GL_RGBA8I : GL_RGBA8UI, size, size, 0, GL_RGBA_INTEGER,
               sign ? GL_BYTE : GL_UNSIGNED_BYTE, pixels);
         }
      }
      for (unsigned mode = 0; mode < 4; ++mode) {
         char fs[1400];
         snprintf(fs, sizeof(fs), "#version 320 es\nprecision highp float; precision highp int;"
            "uniform highp %ssamplerCube tex; uniform vec4 params; layout(location=0) out vec4 color;"
            "void main(){vec3 u=abs(params.x)>0.5?vec3(0,1,0):vec3(1,0,0);"
            "vec3 v=abs(params.z)>0.5?vec3(0,1,0):vec3(0,0,1);"
            "vec2 p=(gl_FragCoord.xy-vec2(32.5,24.5))*0.5;"
            "vec3 dir=params.xyz+p.x*u+p.y*v; %svec4 c=%s;"
            "color=vec4((vec3(c.rgb)+vec3(%u,0,0))/255.0,1);"
            "if(any(notEqual(textureSize(tex,0),ivec2(8)))||"
            "any(notEqual(textureSize(tex,2),ivec2(2)))) color=vec4(1,0,1,1);}",
            sign ? "i" : "u", sign ? "i" : "u", samples[mode], sign ? 128 : 0);
         GLuint prog = link_program(vs, fs, "integer cube LOD");
         p_glUseProgram(prog);
         p_glUniform1i(p_glGetUniformLocation(prog, "tex"), 0);
         GLint params = p_glGetUniformLocation(prog, "params");
         for (unsigned face = 0; face < 6; ++face) {
            p_glUniform4f(params, axes[face][0], axes[face][1], axes[face][2], 1.0f);
            p_glDrawArrays(GL_TRIANGLES, 0, 3);
            uint8_t pixel[4]; read_center(pixel, W, H);
            const unsigned level = mode == 1 || mode == 3 ? 2 : 1;
            const unsigned red = sign ? 48 + level * 20 + face * 3 : 20 + level * 40 + face * 3;
            CHECK(near(pixel, red, 7 + face * 19, 5 + level * 31),
                  "integer cube LOD sign=%u mode=%u face=%u: %u,%u,%u,%u",
                  sign, mode, face, pixel[0], pixel[1], pixel[2], pixel[3]);
         }
         CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "integer cube LOD context failed");
         p_glUseProgram(0);
         p_glDeleteProgram(prog);
      }
      p_glDeleteTextures(1, &texture);
   }
}

static void
integer_texture_offsets(void)
{
   const char *vs = "#version 320 es\n"
      "void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
      "gl_Position=vec4(p*2.0-1.0,0,1);}";
   const char *samples[] = {
      "textureOffset(tex,p,ivec2(2,-1))",
      "textureLodOffset(tex,p,1.0,ivec2(2,-1))",
      "textureGradOffset(tex,p,vec2(0.25,0),vec2(0,0.25),ivec2(2,-1))",
      "textureProjOffset(tex,vec3(p*2.0,2.0),ivec2(2,-1))",
      "textureProjLodOffset(tex,vec3(p*2.0,2.0),1.0,ivec2(2,-1))",
      "textureProjGradOffset(tex,vec3(p*2.0,2.0),vec2(0.25,0),vec2(0,0.25),ivec2(2,-1))",
   };
   const GLenum wraps[] = {GL_REPEAT, GL_MIRRORED_REPEAT, GL_CLAMP_TO_EDGE, GL_CLAMP_TO_BORDER};
   const float coords[][2] = {{0.875f,0.125f}, {1.125f,1.125f}, {-0.125f,0.875f}};
   const unsigned expected[][4] = {{14,3,4,17}, {15,14,16,17}, {10,10,10,10}};
   GLuint vao;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glActiveTexture(GL_TEXTURE0);
   for (unsigned sign = 0; sign < 2; ++sign) {
      GLuint texture;
      p_glGenTextures(1, &texture);
      p_glBindTexture(GL_TEXTURE_2D, texture);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      const GLint signed_border[] = {-15,0,0,127};
      const GLuint unsigned_border[] = {17,0,0,255};
      if (sign)
         p_glTexParameterIiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, signed_border);
      else
         p_glTexParameterIuiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, unsigned_border);
      for (unsigned level = 0; level < 4; ++level) {
         const unsigned size = 8 >> level;
         uint8_t pixels[8 * 8 * 4];
         for (unsigned p = 0; p < size * size; ++p) {
            pixels[4*p] = (level == 1 ? p + 1 : 0) - (sign ? 32 : 0);
            pixels[4*p+1] = pixels[4*p+2] = 0;
            pixels[4*p+3] = sign ? 127 : 255;
         }
         p_glTexImage2D(GL_TEXTURE_2D, level, sign ? GL_RGBA8I : GL_RGBA8UI,
                       size, size, 0, GL_RGBA_INTEGER, sign ? GL_BYTE : GL_UNSIGNED_BYTE, pixels);
      }
      for (unsigned mode = 0; mode < sizeof(samples)/sizeof(samples[0]); ++mode) {
         char fs[900];
         snprintf(fs, sizeof(fs), "#version 320 es\nprecision highp float; precision highp int;"
            "uniform highp %ssampler2D tex; uniform vec4 coords; out vec4 color;"
            "void main(){vec2 p=coords.xy+(gl_FragCoord.xy-vec2(32.5,24.5))*0.25;"
            "color=vec4(float(%s.r+%s)*10.0/255.0,0,0,1);}",
            sign ? "i" : "u", samples[mode], sign ? "32" : "0u");
         GLuint prog = link_program(vs, fs, "integer texture offset");
         p_glUseProgram(prog);
         p_glUniform1i(p_glGetUniformLocation(prog, "tex"), 0);
         GLint location = p_glGetUniformLocation(prog, "coords");
         for (unsigned wrap = 0; wrap < 4; ++wrap) {
            p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wraps[wrap]);
            p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wraps[wrap]);
            for (unsigned pos = 0; pos < 3; ++pos) {
               p_glUniform4f(location, coords[pos][0], coords[pos][1], 0, 0);
               p_glDrawArrays(GL_TRIANGLES, 0, 3);
               uint8_t pixel[4]; read_center(pixel, W, H);
               CHECK(near(pixel, expected[pos][wrap]*10, 0, 0),
                     "integer offset sign=%u mode=%u wrap=%u pos=%u: %u,%u,%u,%u",
                     sign, mode, wrap, pos, pixel[0], pixel[1], pixel[2], pixel[3]);
            }
         }
         p_glUseProgram(0);
         p_glDeleteProgram(prog);
      }
      p_glDeleteTextures(1, &texture);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "integer texture offset context failed");
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
}

static void
integer_mip_view_changes(void)
{
   GLuint vao;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glActiveTexture(GL_TEXTURE0);
   for (unsigned sign = 0; sign < 2; ++sign) {
      GLuint texture;
      p_glGenTextures(1, &texture);
      p_glBindTexture(GL_TEXTURE_2D, texture);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      for (unsigned level = 0; level < 3; ++level) {
         const unsigned size = 4 >> level;
         uint8_t pixels[4 * 4 * 4];
         for (unsigned p = 0; p < size * size; ++p) {
            pixels[4*p] = (level + 1) * 50 - (sign ? 128 : 0);
            pixels[4*p+1] = pixels[4*p+2] = 0;
            pixels[4*p+3] = sign ? 127 : 255;
         }
         p_glTexImage2D(GL_TEXTURE_2D, level, sign ? GL_RGBA8I : GL_RGBA8UI,
                       size, size, 0, GL_RGBA_INTEGER, sign ? GL_BYTE : GL_UNSIGNED_BYTE, pixels);
      }
      for (unsigned vertex = 0; vertex < 2; ++vertex) {
         char vs[800], fs[800], expression[150];
         snprintf(expression, sizeof(expression), "float(textureLod(tex,vec2(0.5),9.0).r+%s)/255.0",
                  sign ? "128" : "0u");
         const char *header = "#version 320 es\nprecision highp float; precision highp int;";
         snprintf(vs, sizeof(vs), "%s uniform highp %ssampler2D tex; out vec4 sampled;"
            "void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
            "gl_Position=vec4(p*2.0-1.0,0,1);sampled=vec4(%s,0,0,1);}",
            header, sign ? "i" : "u", vertex ? expression : "0.0");
         snprintf(fs, sizeof(fs), "%s uniform highp %ssampler2D tex; in vec4 sampled; out vec4 color;"
            "void main(){color=vec4(%s,0,0,1);}", header, sign ? "i" : "u",
            vertex ? "sampled.r" : expression);
         GLuint prog = link_program(vs, fs, "integer mip view changes");
         p_glUseProgram(prog);
         p_glUniform1i(p_glGetUniformLocation(prog, "tex"), 0);
         /* Reuse the program and sampler while both narrowing and expanding
          * the exposed mip range. The first draw exposes only one level. */
         const unsigned ranges[][2] = {{0,0}, {0,2}, {0,1}, {0,2}, {1,2}, {1,1}, {0,2}};
         for (unsigned i = 0; i < sizeof(ranges)/sizeof(ranges[0]); ++i) {
            p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, ranges[i][0]);
            p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, ranges[i][1]);
            p_glDrawArrays(GL_TRIANGLES, 0, 3);
            uint8_t pixel[4]; read_center(pixel, W, H);
            CHECK(near(pixel, (ranges[i][1] + 1) * 50, 0, 0),
                  "integer mip view sign=%u vertex=%u base=%u max=%u: %u,%u,%u,%u",
                  sign, vertex, ranges[i][0], ranges[i][1], pixel[0], pixel[1], pixel[2], pixel[3]);
         }
         p_glUseProgram(0);
         p_glDeleteProgram(prog);
      }
      p_glDeleteTextures(1, &texture);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "integer mip view context failed");
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
}

static void
mip_border_filtering_target(unsigned shape)
{
   const GLenum target = shape == 0 ? GL_TEXTURE_2D : shape == 1 ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_3D;
   const char *vs = "#version 320 es\n"
      "void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
      "gl_Position=vec4(p*2.0-1.0,0,1);}";
   const char *samples_2d[] = {"textureLod(tex,p,params.z)",
      "textureGrad(tex,p,vec2(params.w,0),vec2(0,params.w))", "texture(tex,p)",
      "textureLodOffset(tex,p,params.z,ivec2(1,0))"};
   const char *samples_array[] = {"textureLod(tex,q,params.z)",
      "textureGrad(tex,q,vec2(params.w,0),vec2(0,params.w))", "texture(tex,q)",
      "textureLodOffset(tex,q,params.z,ivec2(1,0))"};
   const char *samples_3d[] = {"textureLod(tex,q,params.z)",
      "textureGrad(tex,q,vec3(params.w,0,0),vec3(0,params.w,0))", "texture(tex,q)",
      "textureLodOffset(tex,q,params.z,ivec3(1,0,0))"};
   const char **samples = shape == 0 ? samples_2d : shape == 1 ? samples_array : samples_3d;
   const struct { float x,y,lod,min_lod,max_lod; unsigned r,g,b,a; } cases[] = {
      {0.125f,0.5f,0.5f,0,2,128,96,0,223},
      {0.125f,0.5f,1.5f,0,2,0,96,80,175},
      {-0.125f,0.5f,0.5f,0,2,0,32,0,32},
      {0.125f,0.125f,0.5f,0,2,128,72,0,199},
      {0.125f,0.5f,0,0.25f,2,191,48,0,239},
      {0.125f,0.5f,2,0,1.25f,0,143,40,183},
      {1e20f,0.5f,0.5f,0,2,0,0,0,0},
      {-1e20f,0.5f,0.5f,0,2,0,0,0,0},
   };
   GLuint vao, texture;
   p_glGenVertexArrays(1, &vao); p_glBindVertexArray(vao);
   p_glGenTextures(1, &texture); p_glActiveTexture(GL_TEXTURE0);
   p_glBindTexture(target, texture);
   p_glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
   p_glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
   p_glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
   p_glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
   p_glTexParameteri(target, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_BORDER);
   for (unsigned level = 0; level < 3; ++level) {
      const unsigned size = 4 >> level;
      const unsigned depth = shape == 0 ? 1 : shape == 1 ? 2 : size;
      uint8_t pixels[4*4*4*4];
      for (unsigned p = 0; p < size*size*depth; ++p) {
         for (unsigned c = 0; c < 3; ++c)
            pixels[4*p+c] = c == level && !(shape == 1 && p < size*size) ? 255 : 0;
         pixels[4*p+3] = 255;
      }
      if (shape == 0)
         p_glTexImage2D(target, level, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
      else
         p_glTexImage3D(target, level, GL_RGBA8, size, size, depth, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
   }
   for (unsigned mode = 0; mode < 4; ++mode) {
      char fs[650];
      snprintf(fs, sizeof(fs), "#version 320 es\nprecision highp float;"
         "uniform highp sampler%s tex; uniform vec4 params; uniform vec4 extra; out vec4 color;"
         "void main(){vec2 p=params.xy+(gl_FragCoord.xy-vec2(32.5,24.5))*params.w;"
         "vec3 q=vec3(p,extra.x); color=%s;}",
         shape == 0 ? "2D" : shape == 1 ? "2DArray" : "3D", samples[mode]);
      GLuint prog = link_program(vs, fs, "mip border filtering");
      p_glUseProgram(prog);
      p_glUniform1i(p_glGetUniformLocation(prog, "tex"), 0);
      GLint params = p_glGetUniformLocation(prog, "params");
      GLint extra = p_glGetUniformLocation(prog, "extra");
      p_glUniform4f(extra, shape == 1 ? 2.0f : 0.5f, 0, 0, 0);
      for (unsigned c = 0; c < (mode == 3 ? 1u : sizeof(cases)/sizeof(cases[0])); ++c) {
         p_glTexParameterf(target, GL_TEXTURE_MIN_LOD, cases[c].min_lod);
         p_glTexParameterf(target, GL_TEXTURE_MAX_LOD, cases[c].max_lod);
         p_glUniform4f(params, mode == 3 ? -0.125f : cases[c].x, cases[c].y,
                       cases[c].lod, exp2f(cases[c].lod)/4);
         p_glDrawArrays(GL_TRIANGLES, 0, 3);
         uint8_t pixel[4]; read_center(pixel, W, H);
         const unsigned r = mode == 3 ? 128 : cases[c].r;
         const unsigned g = mode == 3 ? 128 : cases[c].g;
         const unsigned a = mode == 3 ? 255 : cases[c].a;
         CHECK(near(pixel, r, g, cases[c].b) && abs((int)pixel[3]-(int)a) <= 2,
               "mip border shape=%u mode=%u case=%u: %u,%u,%u,%u", shape, mode, c,
               pixel[0], pixel[1], pixel[2], pixel[3]);
      }
      if (mode == 0) {
         p_glTexParameterf(target, GL_TEXTURE_MIN_LOD, 0);
         p_glTexParameterf(target, GL_TEXTURE_MAX_LOD, 2);
         p_glUniform4f(params, 0.5f, 0.5f, 2, 0);
         for (unsigned last = 1; last <= 2; ++last) {
            p_glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, last);
            p_glDrawArrays(GL_TRIANGLES, 0, 3);
            uint8_t pixel[4]; read_center(pixel, W, H);
            CHECK(near(pixel, 0, last == 1 ? 255 : 0, last == 2 ? 255 : 0),
                  "mip border changed view range last=%u: %u,%u,%u,%u",
                  last, pixel[0], pixel[1], pixel[2], pixel[3]);
         }
      }
      if (shape == 2) {
         p_glTexParameterf(target, GL_TEXTURE_MIN_LOD, 0);
         p_glTexParameterf(target, GL_TEXTURE_MAX_LOD, 2);
         p_glUniform4f(extra, 0.125f, 0, 0, 0);
         p_glUniform4f(params, 0.5f, 0.5f, 0.5f, exp2f(0.5f)/4);
         p_glDrawArrays(GL_TRIANGLES, 0, 3);
         uint8_t pixel[4]; read_center(pixel, W, H);
         /* Offset mode also crosses the x edge of mip one, halving its
          * contribution before interpolation with the z border footprint. */
         CHECK(near(pixel, 128, mode == 3 ? 48 : 96, 0) &&
               abs((int)pixel[3]-(mode == 3 ? 175 : 223)) <= 2,
               "mip border third axis mode=%u: %u,%u,%u,%u", mode,
               pixel[0], pixel[1], pixel[2], pixel[3]);
      }
      if (mode < 3) {
         p_glUniform4f(extra, shape == 1 ? 2.0f : 0.5f, 0, 0, 0);
         p_glTexParameterf(target, GL_TEXTURE_MIN_LOD, 0);
         p_glTexParameterf(target, GL_TEXTURE_MAX_LOD, 2);
         for (unsigned filter = 0; filter < 2; ++filter) {
            p_glTexParameteri(target, GL_TEXTURE_MIN_FILTER,
               filter ? GL_LINEAR_MIPMAP_NEAREST : GL_NEAREST_MIPMAP_LINEAR);
            p_glTexParameteri(target, GL_TEXTURE_MAG_FILTER, filter ? GL_LINEAR : GL_NEAREST);
            const float lod = filter ? 0.75f : 0.5f;
            p_glUniform4f(params, 0.125f, 0.5f, lod, exp2f(lod)/4);
            p_glDrawArrays(GL_TRIANGLES, 0, 3);
            uint8_t pixel[4]; read_center(pixel, W, H);
            CHECK(near(pixel, filter ? 0 : 128, filter ? 191 : 128, 0) &&
                  abs((int)pixel[3]-(filter ? 191 : 255)) <= 2,
                  "mip border shape=%u mode=%u filter=%u: %u,%u,%u,%u",
                  shape, mode, filter, pixel[0], pixel[1], pixel[2], pixel[3]);
         }
         p_glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
         p_glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      }
      p_glUseProgram(0); p_glDeleteProgram(prog);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "mip border context failed");
   p_glDeleteTextures(1, &texture);
   p_glBindVertexArray(0); p_glDeleteVertexArrays(1, &vao);
}

static void
mip_border_filtering(void)
{
   for (unsigned shape = 0; shape < 3; ++shape)
      mip_border_filtering_target(shape);
}

static void
texture_query_variants(void)
{
   const char *vs = "#version 320 es\nprecision highp float; precision highp int;"
      "uniform highp isampler2D integerTex; uniform highp sampler2DShadow depthTex;"
      "uniform highp sampler2D colorTex; flat out vec3 result;"
      "void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);"
      "gl_Position=vec4(p*2.0-1.0,0,1); ivec2 a=textureSize(integerTex,1);"
      "result=vec3(vec2(a),float(textureSize(depthTex,0).x)+"
      "textureLod(colorTex,vec2(0.5),0.0).r*4.0);}";
   const char *fs = "#version 320 es\nprecision highp float; precision highp int;"
      "uniform highp isampler2D integerTex; uniform highp sampler2DShadow depthTex;"
      "flat in vec3 result; out vec4 color;"
      "void main(){ivec2 a=textureSize(integerTex,1); ivec2 b=textureSize(depthTex,0);"
      "color=vec4(result/255.0,1); if(any(notEqual(ivec2(result.xy),a))||"
      "abs(result.z-float(b.x)-1.0)>0.01)color=vec4(1,0,1,1);}";
   GLuint prog = link_program(vs, fs, "texture query variants"), vao, textures[3];
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glUseProgram(prog);
   p_glUniform1i(p_glGetUniformLocation(prog, "integerTex"), 0);
   p_glUniform1i(p_glGetUniformLocation(prog, "depthTex"), 1);
   p_glUniform1i(p_glGetUniformLocation(prog, "colorTex"), 2);
   p_glGenTextures(3, textures);
   for (unsigned i = 0; i < 3; ++i) {
      p_glActiveTexture(GL_TEXTURE0+i);
      p_glBindTexture(GL_TEXTURE_2D, textures[i]);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   }
   const uint8_t color[] = {64,0,0,255};
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, color);
   const unsigned widths[] = {8,16,8};
   for (unsigned draw = 0; draw < 3; ++draw) {
      const unsigned w = widths[draw];
      p_glActiveTexture(GL_TEXTURE0);
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8I, w, w/2, 0, GL_RGBA_INTEGER, GL_BYTE, NULL);
      p_glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8I, w/2, w/4, 0, GL_RGBA_INTEGER, GL_BYTE, NULL);
      p_glActiveTexture(GL_TEXTURE1);
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT16, w+2, 3, 0,
                    GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, NULL);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
      uint8_t pixel[4]; read_center(pixel, W, H);
      CHECK(near(pixel, w/2, w/4, w+3),
            "texture query variants draw=%u: %u,%u,%u,%u", draw,
            pixel[0], pixel[1], pixel[2], pixel[3]);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "texture query variants context failed");
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glDeleteTextures(3, textures);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glActiveTexture(GL_TEXTURE0);
}

static void
independent_samplers(void)
{
   GLint units = 0;
   p_glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &units);
   CHECK(units >= 16 && units <= 32, "fragment sampler unit count: %d", units);
   if (units < 16 || units > 32)
      return;
   char fs[4096];
   int at = snprintf(fs, sizeof(fs), "#version 320 es\nprecision highp float;"
      "uniform sampler2D tex[%d]; layout(location=0) out vec4 color;"
      "void main(){color=vec4(0);", units);
   for (int i = 0; i < units; ++i)
      at += snprintf(fs + at, sizeof(fs) - at,
         "color+=texture(tex[%d],vec2(0.5))/%d.0;", i, units);
   snprintf(fs + at, sizeof(fs) - at, "}");
   const char *vs = "#version 320 es\nvoid main(){int i=gl_VertexID%3;"
      "gl_Position=vec4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1);}";
   GLuint prog = link_program(vs, fs, "independent samplers"), textures[32];
   p_glUseProgram(prog);
   p_glGenTextures(units, textures);
   const GLenum wraps[] = { GL_REPEAT, GL_CLAMP_TO_EDGE, GL_MIRRORED_REPEAT };
   int sum[3] = {0};
   for (int i = 0; i < units; ++i) {
      p_glActiveTexture(GL_TEXTURE0 + i);
      p_glBindTexture(GL_TEXTURE_2D, textures[i]);
      const uint8_t color[] = { 8 + i * 7, 247 - i * 7, i * 5, 255 };
      for (unsigned c = 0; c < 3; ++c) sum[c] += color[c];
      p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, color);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, (i / 9) & 1 ? GL_LINEAR : GL_NEAREST);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, (i / 18) & 1 ? GL_LINEAR : GL_NEAREST);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wraps[i % 3]);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wraps[(i / 3) % 3]);
      p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_R, wraps[(i / 9) % 3]);
      char name[24]; snprintf(name, sizeof(name), "tex[%d]", i);
      p_glUniform1i(p_glGetUniformLocation(prog, name), i);
   }
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t px[4]; read_center(px, W, H);
   CHECK(near(px, (sum[0] + units / 2) / units, (sum[1] + units / 2) / units,
              (sum[2] + units / 2) / units),
         "independent samplers (%d): %u,%u,%u,%u", units, px[0], px[1], px[2], px[3]);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "independent samplers: context failed");
   p_glDeleteTextures(units, textures);
   p_glActiveTexture(GL_TEXTURE0);
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
}

static void
layered_pbo_upload(void)
{
   enum { width = 11, height = 11, layers = 12, slice = width * height * 4 };
   uint8_t source[slice * layers], result[slice];
   const GLenum targets[] = { GL_TEXTURE_3D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP_ARRAY };
   GLuint pbo, fbo, textures[3];
   p_glGenBuffers(1, &pbo);
   p_glGenFramebuffers(1, &fbo);
   p_glGenTextures(3, textures);
   p_glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
   for (unsigned t = 0; t < 3; ++t) {
      p_glBindTexture(targets[t], textures[t]);
      for (unsigned round = 0; round < 2; ++round) {
         for (unsigned z = 0; z < layers; ++z)
            for (unsigned y = 0; y < height; ++y)
               for (unsigned x = 0; x < width; ++x) {
                  uint8_t *p = source + z * slice + (y * width + x) * 4;
                  p[0] = 13 + z * 17;
                  p[1] = 211 - z * 7;
                  p[2] = (x * 19 + y * 11) & 255;
                  p[3] = 255;
                  if (round) { uint8_t tmp = p[0]; p[0] = p[2]; p[2] = tmp; }
               }
         p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
         p_glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof(source), source, GL_STATIC_DRAW);
         if (!round)
            p_glTexImage3D(targets[t], 0, GL_RGBA8, width, height, layers, 0,
                           GL_RGBA, GL_UNSIGNED_BYTE, NULL);
         else
            p_glTexSubImage3D(targets[t], 0, 0, 0, 0, width, height, layers,
                              GL_RGBA, GL_UNSIGNED_BYTE, NULL);
         p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
         p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
         for (unsigned z = 0; z < layers; ++z) {
            p_glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, textures[t], 0, z);
            CHECK(p_glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
                  "PBO layer framebuffer target=%x layer=%u", targets[t], z);
            memset(result, 0, sizeof(result));
            p_glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, result);
            CHECK(memcmp(result, source + z * slice, slice) == 0,
                  "PBO layer data target=%x layer=%u round=%u", targets[t], z, round);
         }
         p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
         CHECK(p_glGetError() == GL_NO_ERROR, "PBO upload GL error target=%x round=%u", targets[t], round);
      }
   }
   p_glDeleteTextures(3, textures);
   p_glDeleteFramebuffers(1, &fbo);
   p_glDeleteBuffers(1, &pbo);
}

/* A one-pixel point: its quad's other lanes are helpers. dFdx/dFdy may be
 * coarse (one row/column of the quad for all four lanes), so which of them
 * sees the live lane depends on where in its quad the pixel lies; the point
 * is drawn at all four quad positions, and the live lane must never read as
 * a helper while some position must see a helper through a derivative.
 */
static void
helper_invocation(void)
{
   const char *fs = "#version 320 es\n"
      "precision highp float; layout(location=0) out vec4 color;"
      "void main(){ float h=gl_HelperInvocation?1.0:0.0;"
      "color=vec4(abs(dFdx(h)),h,abs(dFdy(h)),1); }\n";
   unsigned seen = 0;
   for (int q = 0; q < 4; q++) {
      int x = 32 + (q & 1), y = 24 + (q >> 1);
      char vs[256];
      snprintf(vs, sizeof(vs), "#version 320 es\n"
               "void main(){ gl_Position=vec4(%.9f,%.9f,0,1); gl_PointSize=1.0; }\n",
               (x + 0.5) / 32.0 - 1.0, (y + 0.5) / 24.0 - 1.0);
      GLuint prog = link_program(vs, fs, "helper invocation");
      p_glUseProgram(prog);
      p_glDisable(GL_BLEND);
      p_glClearColor(0, 0, 0, 1);
      p_glClear(GL_COLOR_BUFFER_BIT);
      p_glDrawArrays(GL_POINTS, 0, 1);
      uint8_t px[4] = {0};
      p_glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      CHECK(px[1] < 8 && px[3] == 255, "helper invocation: live lane at %d,%d reads %u,%u,%u,%u",
            x, y, px[0], px[1], px[2], px[3]);
      seen |= px[0] > 247 || px[2] > 247;
      CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "helper invocation: context failed");
      p_glUseProgram(0);
      p_glDeleteProgram(prog);
   }
   CHECK(seen, "helper invocation derivative: no quad position sees a helper lane");
}

static void
legacy_framebuffer_fetch(void)
{
   const char *vs = "#version 100\nattribute vec2 pos;"
      "void main(){gl_Position=vec4(pos,0,1);}";
   const char *fs = "#version 100\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; void main(){"
      "gl_FragColor=gl_LastFragData[0]+vec4(0.125,0,0,0);}";
   GLuint prog = link_program(vs, fs, "legacy framebuffer fetch"), vao, vbo;
   GLint old_vao = 0, old_vbo = 0;
   p_glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &old_vao);
   p_glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &old_vbo);
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenBuffers(1, &vbo);
   p_glBindBuffer(GL_ARRAY_BUFFER, vbo);
   const float vertices[] = {-1, -1, 3, -1, -1, 3};
   p_glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
   GLint pos = p_glGetAttribLocation(prog, "pos");
   CHECK(pos >= 0, "legacy framebuffer fetch position attribute");
   if (pos >= 0) {
      p_glEnableVertexAttribArray(pos);
      p_glVertexAttribPointer(pos, 2, GL_FLOAT, GL_FALSE, 0, NULL);
      p_glUseProgram(prog);
      p_glClearColor(0, 0, 0, 1);
      p_glClear(GL_COLOR_BUFFER_BIT);
      for (unsigned draw = 0; draw < 3; ++draw)
         p_glDrawArrays(GL_TRIANGLES, 0, 3);
      uint8_t px[4]; read_center(px, W, H);
      CHECK(near(px, 96, 0, 0), "legacy framebuffer fetch: %u,%u,%u,%u", px[0],px[1],px[2],px[3]);
   }
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "legacy framebuffer fetch: context failed");
   p_glUseProgram(0);
   p_glBindVertexArray(old_vao);
   p_glBindBuffer(GL_ARRAY_BUFFER, old_vbo);
   p_glDeleteBuffers(1, &vbo);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteProgram(prog);
}

static void
framebuffer_fetch(void)
{
   GLint n = 0;
   bool supported = false;
   p_glGetIntegerv(GL_NUM_EXTENSIONS, &n);
   for (GLint i = 0; i < n; ++i)
      supported |= strcmp((const char *)p_glGetStringi(GL_EXTENSIONS, i),
                          "GL_EXT_shader_framebuffer_fetch") == 0;
   if (!supported) {
      note("coherent framebuffer fetch: unavailable");
      return;
   }
   legacy_framebuffer_fetch();
   const char *vs = "#version 300 es\n"
      "void main(){ int i=gl_VertexID%3; vec2 p=vec2(i==1?3.0:-1.0,i==2?3.0:-1.0);"
      "gl_Position=vec4(p,0,1); }\n";
   const char *fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; layout(location=0) inout vec4 color;"
      "void main(){ color += vec4(0.125,0.0,0.0,0.0); }\n";
   GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
   GLuint prog = p_glCreateProgram();
   p_glAttachShader(prog, v); p_glAttachShader(prog, f); p_glLinkProgram(prog);
   GLint linked = 0; p_glGetProgramiv(prog, GL_LINK_STATUS, &linked);
   CHECK(linked, "framebuffer fetch: link failed");
   p_glUseProgram(prog);
   p_glClearColor(0, 0, 0, 1); p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawArrays(GL_TRIANGLES, 0, 9);
   uint8_t px[4]; read_center(px, W, H);
   CHECK(near(px, 96, 0, 0), "coherent framebuffer fetch: %u,%u,%u,%u", px[0],px[1],px[2],px[3]);
   CHECK(p_glGetError() == GL_NO_ERROR && !wink_device_lost(), "framebuffer fetch: context failed");
   p_glDeleteProgram(prog); p_glDeleteShader(f);
   const char *mrt = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; layout(location=0) inout vec4 c0;"
      "layout(location=1) inout vec4 c1;"
      "void main(){ c0+=vec4(0.125,0,0,0); c1+=vec4(0,0.25,0,0); }\n";
   f = compile(GL_FRAGMENT_SHADER, mrt);
   prog = p_glCreateProgram(); p_glAttachShader(prog,v); p_glAttachShader(prog,f); p_glLinkProgram(prog);
   p_glGetProgramiv(prog,GL_LINK_STATUS,&linked); CHECK(linked,"MRT fetch: link failed");
   p_glUseProgram(prog);
   const char *array_fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; layout(location=0) inout vec4 c[2];"
      "void main(){ int i=int(gl_FragCoord.x)&1; c[i]+=i==0?vec4(0.125,0,0,0):vec4(0,0.25,0,0); }";
   GLuint array_prog=link_program(vs,array_fs,"array fetch");
   const char *sample_vs = "#version 320 es\n"
      "void main(){ int i=gl_VertexID%3; gl_Position=vec4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); }";
   const char *sample_fs = "#version 320 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; layout(location=0) inout vec4 c;"
      "void main(){ c.r+=float(gl_SampleID+1)*0.125; }";
   GLuint sample_prog=link_program(sample_vs,sample_fs,"per-sample fetch");
   const char *readonly_fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; layout(location=0) inout vec4 source;"
      "layout(location=1) out vec4 destination; void main(){ destination=source+vec4(0.125,0,0,0); }";
   GLuint readonly_prog=link_program(vs,readonly_fs,"readonly fetch");
   const GLenum buffers[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
   GLuint fb[2], tex[3]; p_glGenFramebuffers(2,fb); p_glGenTextures(3,tex);
   p_glBindFramebuffer(GL_FRAMEBUFFER,fb[1]);
   p_glBindTexture(GL_TEXTURE_2D,tex[2]);
   /* Resolve into level zero of a mipmapped texture, not a default view of
    * all its levels. Pixel checks below also catch a discarded invalid pass. */
   unsigned levels = 1;
   for (unsigned size = W > H ? W : H; size > 1; size >>= 1) ++levels;
   p_glTexStorage2D(GL_TEXTURE_2D,levels,GL_RGBA8,W,H);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex[2],0);
   for (unsigned samples = 1; samples <= 4; samples += 3) {
      const GLenum target = samples == 1 ? GL_TEXTURE_2D : GL_TEXTURE_2D_MULTISAMPLE;
      p_glBindFramebuffer(GL_FRAMEBUFFER,fb[0]);
      for (unsigned i=0;i<2;++i) {
         p_glBindTexture(target,tex[i]);
         if (samples == 1)
            p_glTexImage2D(target,0,GL_RGBA8,W,H,0,GL_RGBA,GL_UNSIGNED_BYTE,NULL);
         else
            p_glTexStorage2DMultisample(target,4,GL_RGBA8,W,H,GL_TRUE);
         p_glFramebufferTexture2D(GL_FRAMEBUFFER,buffers[i],target,tex[i],0);
      }
      p_glDrawBuffers(2,buffers);
      CHECK(p_glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE,"MRT fetch framebuffer");
      p_glClear(GL_COLOR_BUFFER_BIT); p_glDrawArrays(GL_TRIANGLES,0,9);
      for (unsigned i=0;i<2;++i) {
         p_glReadBuffer(buffers[i]);
         if (samples == 4) {
            p_glBindFramebuffer(GL_DRAW_FRAMEBUFFER,fb[1]);
            p_glBlitFramebuffer(0,0,W,H,0,0,W,H,GL_COLOR_BUFFER_BIT,GL_NEAREST);
            p_glBindFramebuffer(GL_READ_FRAMEBUFFER,fb[1]);
         }
         read_center(px,W,H);
         CHECK(near(px,i==0?96:0,i==1?192:0,0),"MRT fetch %ux RT%u: %u,%u,%u,%u",
               samples,i,px[0],px[1],px[2],px[3]);
         p_glBindFramebuffer(GL_FRAMEBUFFER,fb[0]);
      }
      if (samples==1) {
         p_glUseProgram(readonly_prog); p_glClearColor(0.25,0,0,1); p_glClear(GL_COLOR_BUFFER_BIT);
         p_glDrawArrays(GL_TRIANGLES,0,9);
         for (unsigned i=0;i<2;++i) {
            p_glReadBuffer(buffers[i]); read_center(px,W,H);
            CHECK(near(px,i==0?64:96,0,0),"readonly fetch RT%u: %u,%u,%u,%u",
                  i,px[0],px[1],px[2],px[3]);
         }
         p_glClearColor(0,0,0,1);
         p_glUseProgram(array_prog); p_glClear(GL_COLOR_BUFFER_BIT);
         p_glDrawArrays(GL_TRIANGLES,0,9);
         for (unsigned i=0;i<2;++i) {
            p_glReadBuffer(buffers[i]);
            p_glReadPixels(W/2+i,H/2,1,1,GL_RGBA,GL_UNSIGNED_BYTE,px);
            CHECK(near(px,i==0?96:0,i==1?192:0,0),"array fetch RT%u: %u,%u,%u,%u",
                  i,px[0],px[1],px[2],px[3]);
         }
         p_glUseProgram(prog);
      } else {
         p_glUseProgram(sample_prog); p_glClear(GL_COLOR_BUFFER_BIT);
         p_glDrawArrays(GL_TRIANGLES,0,9);
         p_glReadBuffer(GL_COLOR_ATTACHMENT0); p_glBindFramebuffer(GL_DRAW_FRAMEBUFFER,fb[1]);
         p_glBlitFramebuffer(0,0,W,H,0,0,W,H,GL_COLOR_BUFFER_BIT,GL_NEAREST);
         p_glBindFramebuffer(GL_READ_FRAMEBUFFER,fb[1]); read_center(px,W,H);
         CHECK(near(px,200,0,0),"per-sample fetch: %u,%u,%u,%u",px[0],px[1],px[2],px[3]);
         p_glBindFramebuffer(GL_FRAMEBUFFER,fb[0]); p_glUseProgram(prog);
      }
      p_glBindTexture(target,0);
      // A texture's target is immutable; make new objects for the MSAA pass.
      if (samples == 1) { p_glDeleteTextures(2,tex); p_glGenTextures(2,tex); }
   }
   p_glBindFramebuffer(GL_FRAMEBUFFER,0);
   p_glDeleteFramebuffers(2,fb); p_glDeleteTextures(3,tex);
   CHECK(p_glGetError()==GL_NO_ERROR && !wink_device_lost(),"MRT fetch context failed");
   p_glUseProgram(0); p_glDeleteProgram(prog); p_glDeleteShader(v); p_glDeleteShader(f);
   p_glDeleteProgram(array_prog);
   p_glDeleteProgram(sample_prog);
   p_glDeleteProgram(readonly_prog);

   const char *inst_vs = "#version 300 es\n"
      "flat out int instance; void main(){ int i=gl_VertexID%3;"
      "gl_Position=vec4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); instance=gl_InstanceID; }";
   const char *inst_fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; flat in int instance; layout(location=0) inout vec4 c;"
      "void main(){ c.r=c.r*0.5+float(instance+1)*0.125; }";
   prog = link_program(inst_vs, inst_fs, "instanced fetch");
   p_glUseProgram(prog); p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawArraysInstanced(GL_TRIANGLES,3,3,3); read_center(px,W,H);
   CHECK(near(px,136,0,0),"instanced fetch: %u,%u,%u,%u",px[0],px[1],px[2],px[3]);
   GLuint indices; const uint16_t elements[] = {3,4,5};
   p_glGenBuffers(1,&indices); p_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,indices);
   p_glBufferData(GL_ELEMENT_ARRAY_BUFFER,sizeof(elements),elements,GL_STATIC_DRAW);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawElementsInstanced(GL_TRIANGLES,3,GL_UNSIGNED_SHORT,NULL,3); read_center(px,W,H);
   CHECK(near(px,136,0,0),"indexed instanced fetch: %u,%u,%u,%u",px[0],px[1],px[2],px[3]);
   p_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,0); p_glDeleteBuffers(1,&indices);
   p_glDeleteProgram(prog);
   const char *strip_fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; layout(location=0) inout vec4 c;"
      "void main(){ c+=gl_FrontFacing?vec4(0.125,0,0,0):vec4(0,0,0.125,0); }";
   prog = link_program(vs,strip_fs,"strip fetch"); p_glUseProgram(prog);
   p_glClear(GL_COLOR_BUFFER_BIT); p_glDrawArrays(GL_TRIANGLE_STRIP,0,6); read_center(px,W,H);
   CHECK(near(px,64,0,64),"strip fetch winding: %u,%u,%u,%u",px[0],px[1],px[2],px[3]);
   p_glClear(GL_COLOR_BUFFER_BIT); p_glEnable(GL_CULL_FACE);
   p_glDrawArrays(GL_TRIANGLE_STRIP,0,6); p_glDisable(GL_CULL_FACE); read_center(px,W,H);
   CHECK(near(px,64,0,0),"strip fetch culling: %u,%u,%u,%u",px[0],px[1],px[2],px[3]);
   p_glDeleteProgram(prog);

   uint8_t gradient[W*H*4];
   for (unsigned y=0;y<H;++y) for(unsigned x=0;x<W;++x) {
      unsigned at=(y*W+x)*4;
      gradient[at]=(y%4)*32; gradient[at+1]=(x%4)*32;
      gradient[at+2]=0; gradient[at+3]=255;
   }
   p_glGenTextures(1,tex); p_glGenFramebuffers(1,fb);
   p_glBindTexture(GL_TEXTURE_2D,tex[0]);
   p_glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,W,H,0,GL_RGBA,GL_UNSIGNED_BYTE,gradient);
   p_glBindFramebuffer(GL_FRAMEBUFFER,fb[0]);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex[0],0);
   prog=link_program(vs,fs,"coordinate fetch"); p_glUseProgram(prog);
   p_glDrawArrays(GL_TRIANGLES,0,9);
   p_glReadPixels(9,10,1,1,GL_RGBA,GL_UNSIGNED_BYTE,px);
   CHECK(near(px,160,32,0),"fetch coordinates: %u,%u,%u,%u",px[0],px[1],px[2],px[3]);
   p_glDeleteProgram(prog);
   /* Application texture-unit swizzles must not affect the driver's
    * destination snapshot. Skia samples alpha masks and YUV planes while
    * using framebuffer fetch for advanced blending. */
   const char *swizzled_sample_fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; uniform sampler2D tex; layout(location=0) inout vec4 c;"
      "void main(){ c+=vec4(0,texture(tex,vec2(0.5)).r*0.25,0,0); }";
   GLuint sampled;
   const uint8_t half_red = 128;
   p_glGenTextures(1,&sampled); p_glBindTexture(GL_TEXTURE_2D,sampled);
   p_glTexImage2D(GL_TEXTURE_2D,0,GL_R8,1,1,0,GL_RED,GL_UNSIGNED_BYTE,&half_red);
   p_glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
   p_glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
   prog=link_program(vs,swizzled_sample_fs,"fetch with swizzled sampler"); p_glUseProgram(prog);
   p_glUniform1i(p_glGetUniformLocation(prog,"tex"),0);
   for (unsigned remap=0;remap<2;++remap) {
      p_glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_SWIZZLE_G,remap?GL_ZERO:GL_RED);
      p_glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_SWIZZLE_B,remap?GL_ONE:GL_RED);
      p_glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_SWIZZLE_A,remap?GL_RED:GL_ONE);
      p_glClearColor(0.25,0.5,0.75,1); p_glClear(GL_COLOR_BUFFER_BIT);
      p_glDrawArrays(GL_TRIANGLES,0,3); read_center(px,W,H);
      CHECK(near(px,64,160,191) && px[3]==255,
            "fetch with sampler swizzle %u: %u,%u,%u,%u",remap,px[0],px[1],px[2],px[3]);
   }
   p_glClearColor(0,0,0,1);
   p_glDeleteProgram(prog); p_glDeleteTextures(1,&sampled);
   p_glBindTexture(GL_TEXTURE_2D,tex[0]);
   const char *uint_fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; precision highp int; layout(location=0) inout uvec4 c;"
      "void main(){ c.r+=1u; }";
   uint32_t initial[W*H];
   for (unsigned i=0;i<W*H;++i) initial[i]=1;
   p_glTexImage2D(GL_TEXTURE_2D,0,GL_R32UI,W,H,0,GL_RED_INTEGER,GL_UNSIGNED_INT,initial);
   prog=link_program(vs,uint_fs,"integer fetch"); p_glUseProgram(prog);
   p_glDrawArrays(GL_TRIANGLES,0,9);
   uint32_t integer=0; p_glReadPixels(9,10,1,1,GL_RED_INTEGER,GL_UNSIGNED_INT,&integer);
   CHECK(integer==4,"integer fetch: %u, want 4",integer);
   p_glDeleteProgram(prog);
   uint8_t red[W*H]={0};
   p_glTexImage2D(GL_TEXTURE_2D,0,GL_R8,W,H,0,GL_RED,GL_UNSIGNED_BYTE,red);
   const char *red_fs = "#version 300 es\n"
      "#extension GL_EXT_shader_framebuffer_fetch : require\n"
      "precision highp float; layout(location=0) inout vec4 c;"
      "void main(){ c.r=(c.g==0.0&&c.b==0.0&&c.a==1.0)?c.r+0.125:0.0; }";
   prog=link_program(vs,red_fs,"single channel fetch"); p_glUseProgram(prog);
   p_glDrawArrays(GL_TRIANGLES,0,9); read_center(px,W,H);
   CHECK(near(px,96,0,0),"single channel fetch: %u,%u,%u,%u",px[0],px[1],px[2],px[3]);
   p_glBindFramebuffer(GL_FRAMEBUFFER,0); p_glDeleteFramebuffers(1,fb); p_glDeleteTextures(1,tex);
   p_glUseProgram(0); p_glDeleteProgram(prog);
   CHECK(p_glGetError()==GL_NO_ERROR && !wink_device_lost(),"ordered fetch context failed");
}

/* Buffer uploads bigger than one glthread command (8 KiB): with GL on the main
 * thread they are sent along as a copy, and the application rewrites its memory
 * the moment each call returns, as here. A 64 KiB vertex buffer filled with
 * glBufferData (left and right quads), drawn; then a 20 KiB glBufferSubData
 * that also places a middle quad at vertex 1000, drawn again. */
static void
big_uploads(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_COMPAT;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: compat context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   wink_make_current(ctx, surface, surface);
   char name[96];
   enum { N = 64 * 1024 / (5 * sizeof(float)) };
   const size_t bytes = N * 5 * sizeof(float);
   float *v = calloc(N * 5, sizeof(float));
   GLuint buf = 0;
   p_glUseProgram(0);
   p_glBindVertexArray(0);
   p_glGenBuffers(1, &buf);
   p_glBindBuffer(GL_ARRAY_BUFFER, buf);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0, 0, 0, 1);
   p_glEnableClientState(GL_VERTEX_ARRAY);
   p_glEnableClientState(GL_COLOR_ARRAY);
   p_glVertexPointer(2, GL_FLOAT, 5 * sizeof(float), (const void *)0);
   p_glColorPointer(3, GL_FLOAT, 5 * sizeof(float),
                    (const void *)(2 * sizeof(float)));

   client_quad(v, 0, 1, 0, 0);          /* vertices 0..3: left, red */
   client_quad(v + 4 * 5, 2, 0, 1, 0);  /* 4..7: right, green */
   p_glBufferData(GL_ARRAY_BUFFER, bytes, v, GL_STREAM_DRAW);
   memset(v, 0xff, bytes);              /* rewritten after the call */
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawArrays(GL_QUADS, 0, 8);
   static const int want_data[3][3] = { {255, 0, 0}, {0, 0, 0}, {0, 255, 0} };
   snprintf(name, sizeof(name), "%s big BufferData", label);
   check_thirds(name, want_data);

   memset(v, 0, bytes);
   client_quad(v, 0, 1, 0, 0);
   client_quad(v + 4 * 5, 2, 0, 1, 0);
   client_quad(v + 1000 * 5, 1, 1, 1, 0);   /* 1000..1003: middle, yellow */
   p_glBufferSubData(GL_ARRAY_BUFFER, 0, 1004 * 5 * sizeof(float), v);
   memset(v, 0xff, bytes);                  /* rewritten after the call */
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glDrawArrays(GL_QUADS, 0, 8);
   p_glDrawArrays(GL_QUADS, 1000, 4);
   static const int want_sub[3][3] = { {255, 0, 0}, {255, 255, 0}, {0, 255, 0} };
   snprintf(name, sizeof(name), "%s big BufferSubData", label);
   check_thirds(name, want_sub);

   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s big uploads: GL error 0x%x", label, err);
   p_glDisableClientState(GL_COLOR_ARRAY);
   p_glDisableClientState(GL_VERTEX_ARRAY);
   p_glBindBuffer(GL_ARRAY_BUFFER, 0);
   p_glDeleteBuffers(1, &buf);
   free(v);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

/* State glthread answers itself rather than asking the driver thread: with GL
 * on the main thread a wrong answer here is a wrong cached value, not a wait. */
static void
glthread_queries(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_COMPAT;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: compat context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   wink_make_current(ctx, surface, surface);
   GLint v = -1;
   p_glGetIntegerv(GL_FOG_MODE, &v);
   CHECK(v == GL_EXP, "%s: initial fog mode 0x%x", label, v);
   p_glFogi(GL_FOG_MODE, GL_LINEAR);
   p_glGetIntegerv(GL_FOG_MODE, &v);
   CHECK(v == GL_LINEAR, "%s: fog mode 0x%x after glFogi", label, v);
   p_glPushAttrib(GL_FOG_BIT);
   p_glFogi(GL_FOG_MODE, GL_EXP2);
   p_glGetIntegerv(GL_FOG_MODE, &v);
   CHECK(v == GL_EXP2, "%s: fog mode 0x%x inside push", label, v);
   p_glPopAttrib();
   p_glGetIntegerv(GL_FOG_MODE, &v);
   CHECK(v == GL_LINEAR, "%s: fog mode 0x%x after pop", label, v);

   /* The parameters and the enable Sodium reads every pass. */
   GLfloat f[4] = {0};
   GLboolean b = GL_TRUE;
   p_glGetBooleanv(GL_FOG, &b);
   CHECK(b == GL_FALSE && !p_glIsEnabled(GL_FOG), "%s: fog enabled at start", label);
   static const GLfloat color[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
   p_glEnable(GL_FOG);
   p_glFogf(GL_FOG_START, 16.0f);
   p_glFogf(GL_FOG_END, 192.0f);
   p_glFogfv(GL_FOG_COLOR, color);
   p_glGetBooleanv(GL_FOG, &b);
   CHECK(b == GL_TRUE && p_glIsEnabled(GL_FOG), "%s: fog not enabled after glEnable", label);
   p_glGetFloatv(GL_FOG_START, f);
   CHECK(f[0] == 16.0f, "%s: fog start %f", label, f[0]);
   p_glGetFloatv(GL_FOG_END, f);
   CHECK(f[0] == 192.0f, "%s: fog end %f", label, f[0]);
   p_glGetFloatv(GL_FOG_COLOR, f);
   CHECK(f[0] == 0.25f && f[1] == 0.5f && f[2] == 0.75f && f[3] == 1.0f,
         "%s: fog color %f,%f,%f,%f", label, f[0], f[1], f[2], f[3]);
   p_glPushAttrib(GL_FOG_BIT);
   p_glDisable(GL_FOG);
   p_glFogf(GL_FOG_END, 8.0f);
   p_glPopAttrib();
   p_glGetFloatv(GL_FOG_END, f);
   CHECK(f[0] == 192.0f && p_glIsEnabled(GL_FOG), "%s: fog end %f / enable after pop", label, f[0]);
   p_glDisable(GL_FOG);
   GLuint vao = 0;
   p_glGenVertexArrays(1, &vao);
   p_glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &v);
   CHECK(v == 0, "%s: vertex array binding %d, want 0", label, v);
   p_glBindVertexArray(vao);
   p_glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &v);
   CHECK(v == (GLint)vao, "%s: vertex array binding %d, want %u", label, v, vao);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s glthread queries: GL error 0x%x", label, err);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

/* Sync objects the way Minecraft 26.2's GlCommandEncoder uses them -- a fence a
 * frame, waited on two frames later with FLUSH_COMMANDS_BIT and no timeout, and
 * a timeout-0 poll -- plus the calls that stay synchronous. With GL on the main
 * thread FenceSync and ClientWaitSync are answered on this thread
 * (WINK_ASYNC_FENCE, glthread.c); the answers must be what GL allows, and the
 * objects must stay valid until deleted. */
static void
sync_objects(const char *label, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_CORE;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: core context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   wink_make_current(ctx, surface, surface);
   GLsync fences[6] = {0};
   for (unsigned frame = 0; frame < 6; ++frame) {
      p_glClearColor(frame / 6.0f, 0.0f, 0.0f, 1.0f);
      p_glClear(GL_COLOR_BUFFER_BIT);
      fences[frame] = p_glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
      CHECK(fences[frame], "%s sync: FenceSync returned 0 (frame %u)", label, frame);
      CHECK(p_glIsSync(fences[frame]), "%s sync: IsSync false (frame %u)", label, frame);
      GLenum poll = p_glClientWaitSync(fences[frame], 0, 0);
      CHECK(poll == GL_ALREADY_SIGNALED || poll == GL_TIMEOUT_EXPIRED,
            "%s sync: timeout-0 poll 0x%x (frame %u)", label, poll, frame);
      if (frame >= 2) {
         GLenum r = p_glClientWaitSync(fences[frame - 2], GL_SYNC_FLUSH_COMMANDS_BIT,
                                       GL_TIMEOUT_IGNORED);
         CHECK(r == GL_ALREADY_SIGNALED || r == GL_CONDITION_SATISFIED,
               "%s sync: wait answered 0x%x (frame %u)", label, r, frame);
         p_glDeleteSync(fences[frame - 2]);
         fences[frame - 2] = 0;
      }
   }
   /* Waited for, it is signalled from then on; a finite timeout too. */
   GLenum r = p_glClientWaitSync(fences[5], GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ull);
   CHECK(r == GL_ALREADY_SIGNALED || r == GL_CONDITION_SATISFIED,
         "%s sync: finite wait answered 0x%x", label, r);
   r = p_glClientWaitSync(fences[5], 0, 0);
   CHECK(r == GL_ALREADY_SIGNALED, "%s sync: after a wait, a poll answered 0x%x", label, r);
   GLint value = 0;
   GLsizei length = 0;
   p_glGetSynciv(fences[5], GL_SYNC_STATUS, 1, &length, &value);
   CHECK(length == 1 && value == GL_SIGNALED, "%s sync: SYNC_STATUS %d (%d values)", label, value, length);
   p_glWaitSync(fences[4], 0, GL_TIMEOUT_IGNORED);
   p_glDeleteSync(fences[4]);
   p_glDeleteSync(fences[5]);
   CHECK(!p_glIsSync(fences[5]), "%s sync: IsSync true after DeleteSync", label);
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s sync: GL error 0x%x", label, err);
   /* An invalid name gets the synchronous path's error. */
   r = p_glClientWaitSync((GLsync)(uintptr_t)0x10, 0, 0);
   err = p_glGetError();
   CHECK(r == GL_WAIT_FAILED && err == GL_INVALID_VALUE,
         "%s sync: bad name answered 0x%x, error 0x%x", label, r, err);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

/* Texture uploads from client memory, the way Minecraft uploads its animated
 * sprites and lightmap: with GL on the main thread they are sent along as a
 * copy, and the application rewrites its pixels the moment each call returns.
 * A row length and skip make the copied span differ from the image. */
static void
client_textures(const char *label, wink_surface *surface)
{
   static const char *vs =
      "#version 330 core\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "}\n";
   static const char *fs =
      "#version 330 core\n"
      "uniform sampler2D tex;\n"
      "out vec4 color;\n"
      "void main() { color = texture(tex, vec2(0.5)); }\n";
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_COMPAT;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: compat context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   wink_make_current(ctx, surface, surface);
   char name[96];
   GLuint prog = link_program(vs, fs, label);
   GLuint vao = 0, tex = 0;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenTextures(1, &tex);
   p_glBindTexture(GL_TEXTURE_2D, tex);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   p_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   p_glUseProgram(prog);
   p_glViewport(0, 0, W, H);
   /* 8x8 RGBA, every texel the same colour. */
   static uint8_t px[16 * 16 * 4];
   for (int i = 0; i < 8 * 8; ++i) {
      px[i * 4 + 0] = 255; px[i * 4 + 1] = 0; px[i * 4 + 2] = 0; px[i * 4 + 3] = 255;
   }
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
   memset(px, 0x80, sizeof(px));             /* rewritten after the call */
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t got[4];
   read_center(got, W, H);
   snprintf(name, sizeof(name), "%s client TexImage2D", label);
   CHECK(near(got, 255, 0, 0), "%s read %u,%u,%u, want 255,0,0", name, got[0], got[1], got[2]);

   /* A 16-wide source, skipping 4 rows and 2 texels, into the whole texture. */
   for (int i = 0; i < 16 * 16; ++i) {
      px[i * 4 + 0] = 0; px[i * 4 + 1] = 255; px[i * 4 + 2] = 0; px[i * 4 + 3] = 255;
   }
   p_glPixelStorei(GL_UNPACK_ROW_LENGTH, 16);
   p_glPixelStorei(GL_UNPACK_SKIP_ROWS, 4);
   p_glPixelStorei(GL_UNPACK_SKIP_PIXELS, 2);
   p_glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, px);
   memset(px, 0x80, sizeof(px));             /* rewritten after the call */
   p_glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
   p_glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
   p_glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   read_center(got, W, H);
   snprintf(name, sizeof(name), "%s client TexSubImage2D", label);
   CHECK(near(got, 0, 255, 0), "%s read %u,%u,%u, want 0,255,0", name, got[0], got[1], got[2]);

   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s client textures: GL error 0x%x", label, err);
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteTextures(1, &tex);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

#ifdef __EMSCRIPTEN__
/* library_wink_test.js: WebGPU errors so far, which no GL call reports. */
int wink_test_webgpu_errors(void);
#else
static int wink_test_webgpu_errors(void) { return 0; }
#endif

/* Targets without alpha, as wined3d uses them: a GL_RGB8 colour buffer is an
 * RGBX format, stored as RGBA because WebGPU has none without alpha, and GL
 * says its destination alpha reads as one whatever the bytes hold. A draw
 * with alpha 0 and no blending fills the stored alpha with zero; a draw
 * blended by GL_DST_ALPHA must still come out at full strength. (st/mesa
 * rewrites the factors itself for a base format without alpha, so this
 * holds today; it is here so it keeps holding.)
 *
 * And glClearTexImage on a multisampled texture, which wined3d does to its
 * 1x1 dummy textures: WebGPU copies into no multisampled texture, so a clear
 * done as an upload is a validation error that no GL call reports. */
static void
alphaless_targets(const char *label, wink_surface *surface)
{
   static const char *vs =
      "#version 330 core\n"
      "void main() {\n"
      "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
      "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
      "}\n";
   static const char *fs =
      "#version 330 core\n"
      "uniform vec4 c;\n"
      "out vec4 color;\n"
      "void main() { color = c; }\n";
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_CORE;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: core context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   wink_make_current(ctx, surface, surface);
   const int errors_before = wink_test_webgpu_errors();
   GLuint prog = link_program(vs, fs, label);
   const GLint c = p_glGetUniformLocation(prog, "c");
   GLuint vao = 0, tex = 0, fbo = 0;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glGenTextures(1, &tex);
   p_glBindTexture(GL_TEXTURE_2D, tex);
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, W, H, 0, GL_RGB, GL_UNSIGNED_BYTE, NULL);
   p_glGenFramebuffers(1, &fbo);
   p_glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
   CHECK(p_glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
         "%s: RGB8 framebuffer incomplete", label);
   p_glViewport(0, 0, W, H);
   p_glUseProgram(prog);
   p_glDisable(GL_BLEND);
   p_glUniform4f(c, 0.0f, 0.0f, 1.0f, 0.0f);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   p_glEnable(GL_BLEND);
   p_glBlendFunc(GL_DST_ALPHA, GL_ZERO);
   p_glUniform4f(c, 1.0f, 0.5f, 0.25f, 1.0f);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t got[4];
   read_center(got, W, H);
   CHECK(near(got, 255, 128, 64), "%s: RGB8 target blended by GL_DST_ALPHA read %u,%u,%u, want 255,128,64",
         label, got[0], got[1], got[2]);
   /* ONE_MINUS_DST_ALPHA is zero there: the colour is kept as it was. */
   p_glBlendFunc(GL_ONE_MINUS_DST_ALPHA, GL_ONE);
   p_glUniform4f(c, 0.0f, 1.0f, 0.0f, 1.0f);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   read_center(got, W, H);
   CHECK(near(got, 255, 128, 64), "%s: RGB8 target blended by GL_ONE_MINUS_DST_ALPHA read %u,%u,%u, want 255,128,64",
         label, got[0], got[1], got[2]);
   p_glDisable(GL_BLEND);
   p_glBindFramebuffer(GL_FRAMEBUFFER, 0);

   GLuint ms = 0;
   p_glGenTextures(1, &ms);
   p_glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
   p_glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 1, 1, GL_TRUE);
   static const uint8_t black[4] = {0, 0, 0, 255};
   p_glClearTexImage(ms, 0, GL_RGBA, GL_UNSIGNED_BYTE, black);
   /* A readback, not glFinish: it waits for the GPU on the event loop, which
    * is where the error event is delivered. */
   read_center(got, W, H);
   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s: alpha-less targets: GL error 0x%x", label, err);
   const int errors = wink_test_webgpu_errors() - errors_before;
   CHECK(errors == 0, "%s: glClearTexImage of a multisampled texture: %d WebGPU errors", label, errors);

   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glDeleteFramebuffers(1, &fbo);
   p_glDeleteTextures(1, &tex);
   p_glDeleteTextures(1, &ms);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

static void
exercise(const char *label, int api, wink_surface *surface)
{
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = api;
   int status = 0;
   wink_context *ctx = wink_context_create(&ca, &status);
   CHECK(ctx, "%s: context: %s", label, wink_status_string(status));
   if (!ctx)
      return;
   int got_api, major, minor;
   wink_context_get_version(ctx, &got_api, &major, &minor);
   status = wink_make_current(ctx, surface, surface);
   CHECK(status == WINK_OK, "%s: make current: %s", label, wink_status_string(status));

   const char *version = (const char *)p_glGetString(GL_VERSION);
   const char *renderer = (const char *)p_glGetString(GL_RENDERER);
   note("%s: %d.%d -- %s -- %s", label, major, minor, version ? version : "?", renderer ? renderer : "?");
   /* What applications look for: Minecraft wants the vendor to be Mesa
    * exactly, warns of a GL_VERSION with Metal in it, and gives up persistent
    * mappings for a GL_RENDERER with NVIDIA in it. */
   char want[64];
   snprintf(want, sizeof(want), "wink OpenGL%s %d.%d on WebGPU (", api == WINK_API_OPENGL_ES ? " ES" : "",
            major, minor);
   CHECK(renderer && !strncmp(renderer, want, strlen(want)) && !strstr(renderer, "nvidia"),
         "%s: GL_RENDERER is not \"%s...\"", label, want);
   CHECK(!strcmp((const char *)p_glGetString(GL_VENDOR), "Mesa") && !strstr(version, "Metal"),
         "%s: GL_VENDOR or GL_VERSION", label);

   /* Clear and read back: the read suspends until the GPU is done. */
   p_glViewport(0, 0, W, H);
   p_glClearColor(0.25f, 0.5f, 0.75f, 1.0f);
   p_glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
   uint8_t px[4];
   read_center(px, W, H);
   CHECK(near(px, 64, 128, 191), "%s: clear read %u,%u,%u,%u", label, px[0], px[1], px[2], px[3]);

   /* A full-screen triangle in this API's shading language. */
   const int es = api == WINK_API_OPENGL_ES;
   const char *header = es ? (major * 10 + minor >= 32 ? "#version 320 es\nprecision highp float;\n"
                                                        : "#version 300 es\nprecision highp float;\n")
                           : "#version 330 core\n";
   char vs[512], fs[512];
   snprintf(vs, sizeof(vs), "%s"
            "void main() {\n"
            "  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));\n"
            "  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
            "}\n", header);
   snprintf(fs, sizeof(fs), "%s"
            "out vec4 color;\n"
            "void main() { color = vec4(1.0, 0.5, 0.0, 1.0); }\n", header);
   GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
   GLuint prog = p_glCreateProgram();
   p_glAttachShader(prog, v);
   p_glAttachShader(prog, f);
   p_glLinkProgram(prog);
   GLint linked = 0;
   p_glGetProgramiv(prog, GL_LINK_STATUS, &linked);
   if (!linked) {
      char log[1024] = "";
      p_glGetProgramInfoLog(prog, sizeof(log), NULL, log);
      note("FAIL %s: link: %s", label, log);
      ++failures;
   }
   GLuint vao = 0;
   p_glGenVertexArrays(1, &vao);
   p_glBindVertexArray(vao);
   p_glUseProgram(prog);
   p_glDrawArrays(GL_TRIANGLES, 0, 3);
   read_center(px, W, H);
   CHECK(near(px, 255, 128, 0), "%s: draw read %u,%u,%u,%u", label, px[0], px[1], px[2], px[3]);

   /* One paced swap each way: a turn of the event loop, then a frame. */
   wink_swap_interval(surface, 0);
   status = wink_swap_buffers(surface);
   CHECK(status == WINK_OK, "%s: swap: %s", label, wink_status_string(status));
   wink_swap_interval(surface, 1);

   /* Resize: the default framebuffer is rebuilt at the new size. */
   wink_surface_resize(surface, W / 2, H / 2);
   GLint vp[4] = {0};
   p_glViewport(0, 0, W / 2, H / 2);
   p_glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
   p_glClear(GL_COLOR_BUFFER_BIT);
   read_center(px, W / 2, H / 2);
   CHECK(near(px, 0, 255, 0), "%s: resized read %u,%u,%u,%u", label, px[0], px[1], px[2], px[3]);
   p_glGetIntegerv(GL_VIEWPORT, vp);
   wink_swap_buffers(surface);
   wink_swap_interval(surface, (init_flags & WINK_INIT_GL_ON_MAIN_THREAD) ? 1 : WINK_SWAP_UNPACED);

   /* And back up, past the old size: a pixel there exists only if the
    * default framebuffer really was rebuilt. */
   wink_surface_resize(surface, W, H);
   p_glViewport(0, 0, W, H);
   p_glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
   p_glClear(GL_COLOR_BUFFER_BIT);
   p_glReadPixels(W - 2, H - 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
   CHECK(near(px, 0, 0, 255), "%s: regrown read %u,%u,%u,%u", label, px[0], px[1], px[2], px[3]);

   GLenum err = p_glGetError();
   CHECK(err == GL_NO_ERROR, "%s: GL error 0x%x", label, err);

   if (api == WINK_API_OPENGL_ES) {
      norm16_readback();
      layered_pbo_upload();
      helper_invocation();
      independent_samplers();
      mipmap_full_image();
      base_level_anisotropy();
      integer_cube_lod();
      integer_texture_offsets();
      integer_mip_view_changes();
      texture_query_variants();
      mip_border_filtering();
      framebuffer_fetch();
      external_image(ctx, surface);
   }

   if (api == WINK_API_OPENGL_CORE) {
      vertex_input_types();
      snorm_attachments();
      norm16_filtering();
      norm16_attachments();
      raw_shadow_depth();
      buffer_read_sources();
      large_buffers();
      flat_varyings();
      object_names();
      batched_copies();
      shader_barriers();
      unlimited_frames(surface);
   }

   if (api == WINK_API_OPENGL_COMPAT) {
      object_names();
      made_up_names();
   }

   p_glBindVertexArray(0);
   p_glDeleteVertexArrays(1, &vao);
   p_glUseProgram(0);
   p_glDeleteProgram(prog);
   p_glDeleteShader(v);
   p_glDeleteShader(f);
   wink_make_current(NULL, NULL, NULL);
   wink_context_destroy(ctx);
}

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
/* Linked with -Wl,--wrap=pthread_create in the st build: Mesa must never
 * try to start a thread there, and a stub that fails quietly would hide it. */
int __real_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
int
__wrap_pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg)
{
   (void)t; (void)a; (void)fn; (void)arg;
   ++failures;
   note("FAIL a thread was started in the single-threaded build");
   return 11; /* EAGAIN */
}
#endif

/* library_wink_test.js: linking this in is what publishes the raw export. */
void wink_test_publish(void);

static int
run_pass(const char *label)
{
   wink_init_attribs ia;
   wink_init_attribs_default(&ia);
   ia.flags = init_flags;
   int status = wink_init(&ia);
   if (status != WINK_OK) {
      note("FAIL %s: init: %s", label, wink_status_string(status));
      return 1;
   }
   note("-- %s", label);
   CHECK(load_gl() == 0, "GL lookup");
   CHECK(wink_get_proc_address("glPolygonOffsetClampEXT"), "no glPolygonOffsetClampEXT");
   CHECK(wink_get_proc_address("glBlendBarrierKHR"), "no glBlendBarrierKHR");
   CHECK(!wink_get_proc_address("eglGetDisplay"), "eglGetDisplay resolved");

   int core = 0, compat = 0, es = 0;
   wink_query_versions(&core, &compat, &es);
   note("versions: core %d, compat %d, es %d", core, compat, es);
   CHECK(core >= 33 && es >= 32, "versions too low");

   wink_surface_attribs sa;
   wink_surface_attribs_default(&sa);
   sa.canvas = "#canvas";
   sa.width = W;
   sa.height = H;
   sa.manage_canvas_size = 1;
#ifndef __EMSCRIPTEN__
   sa.offscreen = 1;
#endif
   wink_surface *surface = wink_surface_create(&sa, &status);
   CHECK(surface, "surface: %s", wink_status_string(status));
   if (!surface)
      return 1;

   /* Pacing: unpaced by default in the ordinary mode; a paced swap and a
    * bare yield both suspend on this thread and come back. */
   if (!(init_flags & WINK_INIT_GL_ON_MAIN_THREAD)) {
      wink_yield_frames(0);
      wink_yield_frames(1);
   }
   CHECK(wink_swap_interval(surface, -2) == WINK_ERROR_BAD_ATTRIBUTE, "swap interval -2 accepted");

   exercise("es", WINK_API_OPENGL_ES, surface);
   exercise("core", WINK_API_OPENGL_CORE, surface);
   exercise("compat", WINK_API_OPENGL_COMPAT, surface);
   compressed(label, surface);
   multidraw_quads(label, surface);
   vertex_offsets(label, surface);
   indexed_indirect(label, surface);
   client_arrays(label, surface);
   big_uploads(label, surface);
   glthread_queries(label, surface);
   sync_objects(label, surface);
   client_textures(label, surface);
   alphaless_targets(label, surface);

   /* A version that does not exist is refused, not quietly lowered. */
   wink_context_attribs ca;
   wink_context_attribs_default(&ca);
   ca.api = WINK_API_OPENGL_CORE;
   ca.major = 9;
   wink_context *none = wink_context_create(&ca, &status);
   CHECK(!none && status == WINK_ERROR_BAD_VERSION, "core 9.0 was not refused");

   wink_surface_destroy(surface);
   wink_shutdown();
   return 0;
}

static int
run_all(void)
{
   run_pass("native compression");
   /* And again from a fresh device with ASTC and ETC2 hidden from the
    * driver: st/mesa must still expose GL ES 3.2, decoding on the CPU. */
   wink_setenv("GEX_WGPU_NO_ASTC", "1");
   wink_setenv("GEX_WGPU_NO_ETC2", "1");
   run_pass("cpu-decoded compression");
   wink_setenv("GEX_WGPU_NO_ASTC", NULL);
   wink_setenv("GEX_WGPU_NO_ETC2", NULL);
   note(failures ? "FAILED %d" : "PASS", failures);
   return failures;
}

#ifdef __EMSCRIPTEN__
/* How deep this thread's C stack went, which is what the manifest's
 * STACK_SIZE and a GL thread's stack are sized by: what is below the
 * stack pointer marked first, and what was written over found after. */
#define STACK_MARK 0xa5
static void
mark_stack(void)
{
   const uintptr_t end = emscripten_stack_get_end(), here = emscripten_stack_get_current();
   if (here > end + 8192)
      memset((void *)end, STACK_MARK, here - end - 4096);
}

static void
note_stack(void)
{
   const uintptr_t end = emscripten_stack_get_end(), base = emscripten_stack_get_base();
   const uint8_t *p = (const uint8_t *)end;
   while ((uintptr_t)p < base && *p == STACK_MARK)
      ++p;
   note("stack: %u KiB deep of %u KiB", (unsigned)((base - (uintptr_t)p) >> 10),
        (unsigned)((base - end) >> 10));
}

EMSCRIPTEN_KEEPALIVE int
wink_smoke_main(void)
{
   wink_test_publish();
   mark_stack();
   const int failed = run_all();
   note_stack();
   return failed;
}
#else
int
main(void)
{
   return run_all();
}
#endif

#ifdef __EMSCRIPTEN_PTHREADS__
/* The same suite from a worker, with GL executed on the main thread: this
 * returns at once, so the main thread stays free to be the driver thread,
 * and the result arrives through Module.winkSmokeDone. */
static void *
smoke_thread(void *arg)
{
   (void)arg;
   init_flags = WINK_INIT_GL_ON_MAIN_THREAD;
   int rc = run_all();
   MAIN_THREAD_ASYNC_EM_ASM({ Module['winkSmokeDone']($0); }, rc);
   return NULL;
}

EMSCRIPTEN_KEEPALIVE int
wink_smoke_start_worker(void)
{
   pthread_t thread;
   if (pthread_create(&thread, NULL, smoke_thread, NULL) != 0)
      return 1;
   pthread_detach(thread);
   return 0;
}

/* library_wink_test.js: on this thread's event loop, call the named export
 * through WebAssembly.promising, as the .NET runtime enters its exports. */
void wink_test_run_promising(const char *export_name);

/* The same suite again, on a worker that owns the canvas: wink in its
 * ordinary mode, with the device, the OffscreenCanvas and JSPI all on the
 * worker. The body is entered through promising from the worker's event
 * loop -- pthread entry points are not -- and reports to the main thread. */
EMSCRIPTEN_KEEPALIVE int
wink_smoke_offscreen_body(void)
{
   init_flags = 0;
   CHECK(!emscripten_is_main_browser_thread(), "offscreen body on the main thread");
   int rc = run_all();
   MAIN_THREAD_ASYNC_EM_ASM({ Module['winkSmokeDone']($0); }, rc);
   emscripten_runtime_keepalive_pop();
   return rc;
}

static void *
offscreen_thread(void *arg)
{
   (void)arg;
   /* Return from the entry point, but keep the worker for the body. */
   emscripten_runtime_keepalive_push();
   wink_test_run_promising("wink_smoke_offscreen_body");
   return NULL;
}

EMSCRIPTEN_KEEPALIVE int
wink_smoke_start_offscreen(void)
{
   pthread_attr_t attr;
   pthread_attr_init(&attr);
   /* "#canvas" is Module.canvas; it arrives as an OffscreenCanvas. */
   emscripten_pthread_attr_settransferredcanvases(&attr, "#canvas");
   pthread_t thread;
   int rc = pthread_create(&thread, &attr, offscreen_thread, NULL);
   pthread_attr_destroy(&attr);
   if (rc != 0)
      return 1;
   pthread_detach(thread);
   return 0;
}
#endif
