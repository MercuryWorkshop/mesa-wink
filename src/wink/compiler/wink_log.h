/*
 * Copyright 2026 wink contributors
 * SPDX-License-Identifier: MIT
 *
 * wink's messages, through Mesa's logger (util/log.h): stderr natively, and
 * in a browser the console method of the message's level.
 *
 *   log_dbg  what the driver is doing: censuses, limits, timings, notes
 *   log_wrn  something the application asked for was refused or degraded
 *   log_err  something broke: a shader WebGPU would not take, a lost device
 *
 * Unlike mesa_logd, log_dbg is in release builds too: whether it is printed
 * is MESA_LOG_LEVEL's to say. A message may be made of several calls, and is
 * printed at its newline.
 */
#ifndef WINK_LOG_H
#define WINK_LOG_H

#include "util/log.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A file says whose messages it has before including this. */
#ifndef WINK_LOG_TAG
#define WINK_LOG_TAG "wink"
#endif

void PRINTFLIKE(3, 4)
wink_log(enum mesa_log_level level, const char *tag, const char *format, ...);

#define log_dbg(...) wink_log(MESA_LOG_DEBUG, WINK_LOG_TAG, __VA_ARGS__)
#define log_wrn(...) wink_log(MESA_LOG_WARN, WINK_LOG_TAG, __VA_ARGS__)
#define log_err(...) wink_log(MESA_LOG_ERROR, WINK_LOG_TAG, __VA_ARGS__)

#ifdef __cplusplus
}
#endif

#endif
