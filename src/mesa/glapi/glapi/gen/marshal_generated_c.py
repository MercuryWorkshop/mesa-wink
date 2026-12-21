
# Copyright (C) 2012 Intel Corporation
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice (including the next
# paragraph) shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.

import contextlib
import gl_XML
import license
import marshal_XML
import re
import sys
import collections
import apiexec

header = """
#include "context.h"
#include "glthread_marshal.h"
#include "bufferobj.h"
#include "dispatch.h"

#define COMPAT (!_mesa_is_desktop_gl_core(ctx))

UNUSED static inline int safe_mul(int a, int b)
{
    if (a < 0 || b < 0) return -1;
    if (a == 0 || b == 0) return 0;
    if (a > INT_MAX / b) return -1;
    return a * b;
}
"""


file_index = 0
file_count = 1
current_indent = 0


def out(str):
    if str:
        print(' '*current_indent + str)
    else:
        print('')


@contextlib.contextmanager
def indent(delta = 3):
    global current_indent
    current_indent += delta
    yield
    current_indent -= delta


# glthread.c, WINK_ASYNC_NAMES: what hands out reserved names, and what may
# delete one.
remote_names = {
    'GenTextures': 'GLTHREAD_GEN_TEXTURES',
    'GenVertexArrays': 'GLTHREAD_GEN_VERTEX_ARRAYS',
    'GenFramebuffers': 'GLTHREAD_GEN_FRAMEBUFFERS',
    'GenRenderbuffers': 'GLTHREAD_GEN_RENDERBUFFERS',
    'GenSamplers': 'GLTHREAD_GEN_SAMPLERS',
    'CreateVertexArrays': 'GLTHREAD_NEW_VERTEX_ARRAYS',
    'CreateFramebuffers': 'GLTHREAD_NEW_FRAMEBUFFERS',
    'CreateSamplers': 'GLTHREAD_NEW_SAMPLERS',
}
remote_deletes = {
    'DeleteTextures': ['GEN_TEXTURES', 'NEW_TEXTURES_2D', 'NEW_TEXTURES_2D_ARRAY',
                       'NEW_TEXTURES_3D', 'NEW_TEXTURES_CUBE'],
    'DeleteVertexArrays': ['GEN_VERTEX_ARRAYS', 'NEW_VERTEX_ARRAYS'],
    'DeleteFramebuffers': ['GEN_FRAMEBUFFERS', 'NEW_FRAMEBUFFERS'],
    'DeleteRenderbuffers': ['GEN_RENDERBUFFERS'],
    'DeleteSamplers': ['GEN_SAMPLERS', 'NEW_SAMPLERS'],
}
# What may make an object of a name the application made up: binding it, and
# EXT_direct_state_access.
remote_uses = re.compile(r'Bind(Texture|Framebuffer|Renderbuffer)$|.*EXT$')
remote_name_spaces = {
    'texture': 'GLTHREAD_TEXTURE_NAMES',
    'framebuffer': 'GLTHREAD_FRAMEBUFFER_NAMES',
    'renderbuffer': 'GLTHREAD_RENDERBUFFER_NAMES',
}
# What makes storage, for WINK_GETERROR_NOWAIT.
remote_storage = re.compile(
    r'(Compressed)?(Multi)?Tex(ture)?(Image|Storage)[123]D(Multisample)?(EXT)?$|'
    r'(Named)?RenderbufferStorage(Multisample)?(EXT)?$')


class PrintCode(gl_XML.gl_print_base):
    def __init__(self):
        super(PrintCode, self).__init__()

        self.name = 'marshal_generated_c.py'
        self.license = license.bsd_license_template % (
            'Copyright (C) 2012 Intel Corporation', 'INTEL CORPORATION')

    def printRealHeader(self):
        print(header)

    def printRealFooter(self):
        pass

    def print_call(self, func, unmarshal=0):
        ret = 'return ' if func.return_type != 'void' and not unmarshal else '';
        call = 'CALL_{0}(ctx->Dispatch.Current, ({1}))'.format(
            func.name, func.get_called_parameter_string())
        out('{0}{1};'.format(ret, call))
        if func.marshal_call_after and ret == '' and not unmarshal:
            out(func.marshal_call_after);

    def print_remote_call(self, func):
        # MESA_GLTHREAD_REMOTE: this context's driver may only be called on
        # its glthread executor, so a call glthread would make here, on the
        # application thread, is made there instead (_mesa_glthread_call).
        args = func.get_called_parameter_string()
        call = '_mesa_glthread_call_{0}(ctx{1})'.format(
            func.name, ', ' + args if args else '')
        out('#if MESA_GLTHREAD_REMOTE')
        out('if (unlikely(ctx->GLThread.remote)) {')
        with indent():
            # A client-memory image upload is sent along as a copy when it can
            # be (glthread.c); only what that cannot take waits.
            if func.name in ('TexImage2D', 'TexSubImage2D'):
                out('if (_mesa_glthread_remote_{0}(ctx, {1}))'.format(func.name, args))
                out('   return;')
            # A fence made, and waited on, without a round trip (WINK_ASYNC_FENCE,
            # glthread.c); what that does not take falls through to the wait.
            if func.name == 'FenceSync':
                out('{')
                with indent():
                    out('GLsync s = _mesa_glthread_remote_FenceSync(ctx, {0});'.format(args))
                    out('if (s)')
                    out('   return s;')
                out('}')
            # WINK_LOCAL_GETERROR and WINK_ASYNC_BUFFERS (glthread.c).
            if func.name == 'GetError':
                out('{')
                with indent():
                    out('GLenum r;')
                    out('if (_mesa_glthread_remote_GetError(ctx, &r))')
                    out('   return r;')
                out('}')
            # WINK_ASYNC_NAMES (glthread.c).
            if func.name in remote_names:
                out('if (_mesa_glthread_remote_names(ctx, {0}, {1})) {{'.format(
                    remote_names[func.name], args))
                with indent():
                    if func.marshal_call_after:
                        out(func.marshal_call_after)
                    out('return;')
                out('}')
            if func.name == 'CreateTextures':
                out('if (_mesa_glthread_remote_CreateTextures(ctx, {0}))'.format(args))
                out('   return;')
            if func.name == 'CreateBuffers':
                out('if (_mesa_glthread_remote_CreateBuffers(ctx, {0}))'.format(args))
                out('   return;')
            if func.name in ('BufferStorage', 'NamedBufferStorage'):
                out('if (_mesa_glthread_remote_BufferStorage(ctx, {0}, {1}))'.format(
                    args, 'true' if func.name == 'NamedBufferStorage' else 'false'))
                out('   return;')
            if func.name == 'NamedBufferStorageEXT':
                out('_mesa_glthread_remote_forget_buffers(ctx, 1, &buffer);')
            # WINK_ASYNC_MAP (glthread.c).
            if func.name == 'MapNamedBufferRange':
                out('{')
                with indent():
                    out('void *r;')
                    out('if (_mesa_glthread_remote_MapNamedBufferRange(ctx, {0}, &r))'.format(args))
                    out('   return r;')
                out('}')
            if func.name == 'ClientWaitSync':
                out('{')
                with indent():
                    out('GLenum r;')
                    out('if (_mesa_glthread_remote_ClientWaitSync(ctx, {0}, &r))'.format(args))
                    out('   return r;')
                out('}')
            # Named for _mesa_glthread_remote_census: every wait is one round
            # trip through the driver thread, and which calls make them is the
            # question the census answers -- by pname where there is one.
            if any(p.name == 'pname' and p.type_string() == 'GLenum'
                   for p in func.parameters):
                out('ctx->GLThread.sync_why = _mesa_glthread_remote_pname_name("{0}", pname);'.format(func.name))
            else:
                out('ctx->GLThread.sync_why = "{0}";'.format(func.name))
            if func.return_type != 'void':
                out('return {0};'.format(call))
            else:
                out('{0};'.format(call))
                if func.name in remote_names:
                    out('_mesa_glthread_remote_given_names(ctx, {0}, {1});'.format(
                        remote_names[func.name], args))
                if func.name == 'CreateTextures':
                    out('_mesa_glthread_remote_given_names(ctx, GLTHREAD_NEW_TEXTURES_2D, n, textures);')
                if func.marshal_call_after:
                    out(func.marshal_call_after)
                out('return;')
        out('}')
        out('#endif')

    def print_remote_notes(self, func):
        # Ahead of the call itself, however it goes to the driver thread.
        notes = []
        params = [p.name for p in func.parameterIterator() if not p.is_padding]
        if func.name in remote_deletes:
            notes.append('_mesa_glthread_remote_forget_names(ctx, {0}, {1}, {2});'.format(
                ' | '.join('BITFIELD_BIT(GLTHREAD_{0})'.format(k)
                           for k in remote_deletes[func.name]),
                params[0], params[1]))
        if remote_uses.match(func.name):
            for p in func.parameterIterator():
                if p.name in remote_name_spaces and p.type_string() == 'GLuint':
                    notes.append('_mesa_glthread_remote_use_name(ctx, {0}, {1});'.format(
                        remote_name_spaces[p.name], p.name))
        if remote_storage.match(func.name):
            notes.append('_mesa_glthread_remote_note_texture(ctx, {0});'.format(
                ', '.join(p if p in params else '1' for p in ('width', 'height', 'depth'))))
        if not notes:
            return
        out('#if MESA_GLTHREAD_REMOTE')
        out('if (unlikely(ctx->GLThread.remote)) {')
        with indent():
            for n in notes:
                out(n)
        out('}')
        out('#endif')

    def print_remote_helper(self, func):
        params = [p for p in func.parameterIterator() if not p.is_padding]
        void = func.return_type == 'void'
        name = func.name
        out('#if MESA_GLTHREAD_REMOTE')
        out('struct glthread_call_{0} {{'.format(name))
        with indent():
            for p in params:
                out('{0};'.format(p.string()))
            if not void:
                out('{0} ret;'.format(func.return_type))
            if not params and void:
                out('char unused;')
        out('};')
        out('')
        out('static void')
        out('glthread_call_{0}_run(struct gl_context *ctx, void *data)'.format(name))
        out('{')
        with indent():
            out('UNUSED struct glthread_call_{0} *a = data;'.format(name))
            call = 'CALL_{0}(ctx->Dispatch.Current, ({1}))'.format(
                name, ', '.join('a->' + p.name for p in params))
            out('{0}{1};'.format('' if void else 'a->ret = ', call))
        out('}')
        out('')
        out('{0}'.format(func.return_type))
        out('_mesa_glthread_call_{0}(struct gl_context *ctx{1})'.format(
            name, ', ' + func.get_parameter_string() if params else ''))
        out('{')
        with indent():
            # Not `a`: that is a GL parameter name (glColorMaski's alpha).
            if params:
                out('struct glthread_call_{0} call_args = {{ {1} }};'.format(
                    name, ', '.join(p.name for p in params)))
            else:
                out('struct glthread_call_{0} call_args = {{ 0 }};'.format(name))
            out('_mesa_glthread_call(ctx, glthread_call_{0}_run, &call_args);'.format(name))
            if not void:
                out('return call_args.ret;')
        out('}')
        out('#endif')
        out('')

    def print_sync_body(self, func):
        out('/* {0}: marshalled synchronously */'.format(func.name))
        out('{0}{1} GLAPIENTRY'.format('static ' if func.marshal_is_static() else '', func.return_type))
        out('_mesa_marshal_{0}({1})'.format(func.name, func.get_parameter_string()))
        out('{')
        with indent():
            out('GET_CURRENT_CONTEXT(ctx);')
            if func.marshal_call_before:
                out(func.marshal_call_before);
            self.print_remote_notes(func)
            self.print_remote_call(func)
            out('_mesa_glthread_finish_before(ctx, "{0}");'.format(func.name))
            self.print_call(func)
        out('}')
        out('')
        out('')

    def print_unmarshal_func(self, func, is_packed=False):
        func.print_unmarshal_prototype(is_packed=is_packed)
        out('{')
        with indent():
            for p in func.fixed_params:
                type = func.get_marshal_type(p)

                if p.count:
                    p_decl = '{0} *{1} = cmd->{1};'.format(
                            p.get_base_type_string(), p.name)
                elif is_packed and func.packed_param_name == p.name:
                    if func.packed_param_size == 0:
                        p_decl = '{0} {1} = ({0})(uintptr_t)0;'.format(type, p.name)
                    else:
                        p_decl = '{0} {1} = ({0})(uintptr_t)cmd->{1};'.format(type, p.name)
                else:
                    p_decl = '{0} {1} = cmd->{1};'.format(type, p.name)

                if not p_decl.startswith('const ') and p.count:
                    # Declare all local function variables as const, even if
                    # the original parameter is not const.
                    p_decl = 'const ' + p_decl

                out(p_decl)

            if func.variable_params:
                for p in func.variable_params:
                    out('{0} *{1};'.format(
                            p.get_base_type_string(), p.name))
                out('const char *variable_data = (const char *) (cmd + 1);')
                i = 1
                for p in func.variable_params:
                    out('{0} = ({1} *) variable_data;'.format(
                            p.name, p.get_base_type_string()))

                    if p.img_null_flag:
                        out('if (cmd->{0}_null)'.format(p.name))
                        with indent():
                            out('{0} = NULL;'.format(p.name))
                        if i < len(func.variable_params):
                            out('else')
                            with indent():
                                out('variable_data += {0};'.format(p.size_string(False, marshal=1)))
                    elif i < len(func.variable_params):
                        out('variable_data += {0};'.format(p.size_string(False, marshal=1)))
                    i += 1

            self.print_call(func, unmarshal=1)
            if func.variable_params:
                out('return cmd->num_slots;')
            else:
                out('return align(sizeof({0}), 8) / 8;'.format(func.get_marshal_struct_name(is_packed)))
        out('}')

        if not is_packed and func.packed_fixed_params:
            self.print_unmarshal_func(func, is_packed=True)

    def print_marshal_async_code(self, func, is_packed=False):
        struct = func.get_marshal_struct_name(is_packed)

        if func.marshal_sync:
            out('int cmd_size = sizeof({0});'.format(struct))

            out('if ({0}) {{'.format(func.marshal_sync))
            with indent():
                self.print_remote_call(func)
                out('_mesa_glthread_finish_before(ctx, "{0}");'.format(func.name))
                self.print_call(func)
                out('return;')
            out('}')
        else:
            size_terms = ['sizeof({0})'.format(struct)]
            for p in func.variable_params:
                out('int {0}_size = {1};'.format(p.name, p.size_string(marshal=1)))
                if p.img_null_flag:
                    size_terms.append('({0} ? {0}_size : 0)'.format(p.name))
                else:
                    size_terms.append('{0}_size'.format(p.name))

            out('int cmd_size = {0};'.format(' + '.join(size_terms)))

            # Fall back to syncing if variable-length sizes can't be handled.
            #
            # Check that any counts for variable-length arguments might be < 0, in
            # which case the command alloc or the memcpy would blow up before we
            # get to the validation in Mesa core.
            list = []
            assert_size = False
            for p in func.parameters:
                if p.is_variable_length():
                    if p.marshal_count:
                        assert_size = True
                    else:
                        list.append('{0}_size < 0'.format(p.name))
                        list.append('({0}_size > 0 && !{0})'.format(p.name))

            if len(list) != 0:
                list.append('(unsigned)cmd_size > MARSHAL_MAX_CMD_SIZE')

                out('if (unlikely({0})) {{'.format(' || '.join(list)))
                with indent():
                    self.print_remote_call(func)
                    out('_mesa_glthread_finish_before(ctx, "{0}");'.format(func.name))
                    self.print_call(func)
                    out('return;')
                out('}')
            elif assert_size:
                out('assert(cmd_size >= 0 && cmd_size <= MARSHAL_MAX_CMD_SIZE);')

        # Add the call into the batch.
        dispatch_cmd = 'DISPATCH_CMD_{0}{1}'.format(func.name, '_packed' if is_packed else '')
        if func.get_fixed_params(is_packed) or func.variable_params:
            out('{0} *cmd = _mesa_glthread_allocate_command(ctx, {1}, cmd_size);'
                .format(struct, dispatch_cmd))
        else:
            out('_mesa_glthread_allocate_command(ctx, {0}, cmd_size);'.format(dispatch_cmd))

        if func.variable_params:
            out('cmd->num_slots = align(cmd_size, 8) / 8;')

        for p in func.get_fixed_params(is_packed):
            type = func.get_marshal_type(p)

            if p.count:
                out('memcpy(cmd->{0}, {0}, {1});'.format(
                        p.name, p.size_string()))
            elif is_packed and p.name == func.packed_param_name:
                out('cmd->{0} = (uintptr_t){0}; /* truncated */'.format(p.name))
            elif type == 'GLenum8':
                out('cmd->{0} = MIN2({0}, 0xff); /* clamped to 0xff (invalid enum) */'.format(p.name))
            elif type == 'GLenum16':
                out('cmd->{0} = MIN2({0}, 0xffff); /* clamped to 0xffff (invalid enum) */'.format(p.name))
            elif type == 'GLclamped16i':
                out('cmd->{0} = CLAMP({0}, INT16_MIN, INT16_MAX);'.format(p.name))
            elif type == 'GLpacked16i':
                out('cmd->{0} = {0} < 0 ? UINT16_MAX : MIN2({0}, UINT16_MAX);'.format(p.name))
            else:
                out('cmd->{0} = {0};'.format(p.name))

        if func.variable_params:
            out('char *variable_data = (char *) (cmd + 1);')
            i = 1
            for p in func.variable_params:
                if p.img_null_flag:
                    out('cmd->{0}_null = !{0};'.format(p.name))
                    out('if (!cmd->{0}_null) {{'.format(p.name))
                    with indent():
                        out(('memcpy(variable_data, {0}, {0}_size);').format(p.name))
                        if i < len(func.variable_params):
                            out('variable_data += {0}_size;'.format(p.name))
                    out('}')
                else:
                    out(('memcpy(variable_data, {0}, {0}_size);').format(p.name))
                    if i < len(func.variable_params):
                        out('variable_data += {0}_size;'.format(p.name))
                i += 1

    def print_async_body(self, func):
        out('/* {0}: marshalled asynchronously */'.format(func.name))
        func.print_struct()
        self.print_unmarshal_func(func)

        out('{0}{1} GLAPIENTRY'.format('static ' if func.marshal_is_static() else '', func.return_type))
        out('_mesa_marshal_{0}({1})'.format(
                func.name, func.get_parameter_string()))
        out('{')
        with indent():
            out('GET_CURRENT_CONTEXT(ctx);')
            if func.marshal_call_before:
                out(func.marshal_call_before);
            self.print_remote_notes(func)

            if func.packed_fixed_params:
                if func.packed_param_size > 0:
                    out('if (((uintptr_t){0} & 0x{1}) == (uintptr_t){0}) {{'
                        .format(func.packed_param_name,
                                'ff' * func.packed_param_size))
                else:
                    out('if (!{0}) {{'.format(func.packed_param_name))

                with indent():
                    self.print_marshal_async_code(func, is_packed=True)
                out('} else {')
                with indent():
                    self.print_marshal_async_code(func)
                out('}')
            else:
                self.print_marshal_async_code(func)

            if func.marshal_call_after:
                out(func.marshal_call_after)

            # Uncomment this if you want to call _mesa_glthread_finish for debugging
            #out('_mesa_glthread_finish(ctx);')

            if func.return_type == 'GLboolean':
                out('return GL_TRUE;')  # for glUnmapBuffer
        out('}')
        out('')
        out('')

    def print_init_marshal_table(self, functions):
        out('void')
        out('_mesa_glthread_init_dispatch%u(struct gl_context *ctx, '
                                           'struct _glapi_table *table)' % file_index)
        out('{')
        with indent():
            # Collect SET_* calls by the condition under which they should
            # be called.
            settings_by_condition = collections.defaultdict(lambda: [])

            for func in functions:
                condition = apiexec.get_api_condition(func)
                if not condition:
                    continue

                if func.marshal_no_error:
                    no_error_condition = '_mesa_is_no_error_enabled(ctx) && ({0})'.format(condition)
                    error_condition = '!_mesa_is_no_error_enabled(ctx) && ({0})'.format(condition)
                    settings_by_condition[no_error_condition].append(
                        'SET_{0}(table, _mesa_marshal_{0}_no_error);'.format(func.name))
                    settings_by_condition[error_condition].append(
                        'SET_{0}(table, _mesa_marshal_{0});'.format(func.name))
                else:
                    settings_by_condition[condition].append(
                        'SET_{0}(table, _mesa_marshal_{0});'.format(func.name))

            # Print out an if statement for each unique condition, with
            # the SET_* calls nested inside it.
            for condition in sorted(settings_by_condition.keys()):
                out('if ({0}) {{'.format(condition))
                with indent():
                    for setting in sorted(settings_by_condition[condition]):
                        for line in setting.split('\n'):
                            out(line)
                out('}')
        out('}')

    def printBody(self, api):
        # Don't generate marshal/unmarshal functions for skipped and custom functions
        functions = [func for func in api.functionIterateAll()
                     if func.marshal_flavor() not in ('skip', 'custom')]
        # Divide the functions between files
        func_per_file = len(functions) // file_count + 1
        functions = functions[file_index*func_per_file:(file_index+1)*func_per_file]

        # The hand-written marshal functions call these too.
        if file_index == 0:
            for func in api.functionIterateAll():
                if func.marshal_flavor() == 'custom':
                    self.print_remote_helper(func)

        for func in functions:
            self.print_remote_helper(func)
            flavor = func.marshal_flavor()
            if flavor == 'async':
                self.print_async_body(func)
            elif flavor == 'sync':
                self.print_sync_body(func)
            else:
                assert False

        # The first file will also set custom functions
        if file_index == 0:
            functions += [func for func in api.functionIterateAll()
                          if func.marshal_flavor() == 'custom']

        self.print_init_marshal_table(functions)


def show_usage():
    print('Usage: %s [file_name] [file_index] [total file count]' % sys.argv[0])
    sys.exit(1)


if __name__ == '__main__':
    try:
        file_name = sys.argv[1]
        file_index = int(sys.argv[2])
        file_count = int(sys.argv[3])
        pointer_size = int(sys.argv[4])
    except Exception:
        show_usage()

    printer = PrintCode()

    assert pointer_size != 0
    api = gl_XML.parse_GL_API(file_name, marshal_XML.marshal_item_factory(), pointer_size)
    printer.Print(api)
