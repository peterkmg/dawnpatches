#pragma once
#include <windows.h>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace ep {

void init_log(HMODULE self_module, bool is_wine);
void set_verbose_logging(bool enabled);
void set_log_stderr(bool enabled);
bool verbose_logging();
const char* log_path();
void log_msg(const char* tag, const char* fmt, ...);
void log_verbose(const char* tag, const char* fmt, ...);
void flush_log();

} // namespace ep
