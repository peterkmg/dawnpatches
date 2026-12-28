#pragma once
#include <windows.h>

namespace ep {

void init_diagnostics(DWORD main_tid);
void poll_diagnostics();

} // namespace ep
