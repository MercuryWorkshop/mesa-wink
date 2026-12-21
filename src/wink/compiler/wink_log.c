/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 */
#include "wink_log.h"

#include "util/macros.h"

#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The start of a line whose end has not come yet. */
static _Thread_local char *pending;
static _Thread_local size_t pending_len;
/* The most severe of its parts'. */
static _Thread_local enum mesa_log_level pending_level;

void
wink_log(enum mesa_log_level level, const char *tag, const char *format, ...)
{
   char local[1024];
   char *text = local;
   va_list va;
   va_start(va, format);
   const int need = vsnprintf(local, sizeof(local), format, va);
   va_end(va);
   if (need < 0)
      return;
   size_t len = (size_t)need;
   if (len >= sizeof(local)) {
      text = malloc(len + 1);
      if (text) {
         va_start(va, format);
         vsnprintf(text, len + 1, format, va);
         va_end(va);
      } else {
         text = local;
         len = sizeof(local) - 1;
      }
   }

   const bool ends = len && text[len - 1] == '\n';
   if (ends && !pending_len) {
      text[len - 1] = '\0';
      mesa_log(level, tag, "%s", text);
   } else {
      pending_level = pending_len ? MIN2(pending_level, level) : level;
      char *joined = realloc(pending, pending_len + len + 1);
      if (joined) {
         memcpy(joined + pending_len, text, len + 1);
         pending = joined;
         pending_len += len;
         if (ends) {
            pending[pending_len - 1] = '\0';
            mesa_log(pending_level, tag, "%s", pending);
         }
      }
      if (ends) {
         free(pending);
         pending = NULL;
         pending_len = 0;
      }
   }
   if (text != local)
      free(text);
}
