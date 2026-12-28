#include "runtime/diagnostics.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"

namespace ep {

namespace {
DWORD g_main_tid = 0;
} // namespace

void init_diagnostics(DWORD main_tid) {
  g_main_tid = main_tid;
}

void poll_diagnostics() {
  bool verbose = config_toggle("Diagnostics", "VerboseLogging", ToggleValue::Off) == ToggleValue::On;
  set_verbose_logging(verbose);
}

} // namespace ep
