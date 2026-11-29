import sys

p = sys.argv[1]
src = open(p).read()
if "g_persistent_overflow_buf" in src:
    print("Already patched")
    sys.exit(0)

helper = """
static void* g_persistent_overflow_buf = nullptr;
static inline void* GetPersistentOverflowBuf() {
    if (__builtin_expect(g_persistent_overflow_buf == nullptr, 0)) {
        AllocAscendMemDevice(&g_persistent_overflow_buf, 64);
    }
    return g_persistent_overflow_buf;
}
"""
src = src.replace("namespace Adx {", helper + "\nnamespace Adx {", 1)
src = src.replace(
    "AllocAscendMemDevice(&(__ascendc_args.__ascendc_overflow), __ascendc_overflow_status_size);",
    "__ascendc_args.__ascendc_overflow = GetPersistentOverflowBuf();"
)
src = src.replace(
    "FreeAscendMemDevice(__ascendc_args.__ascendc_overflow);",
    "(void)0;"
)
open(p, "w").write(src)
print("Patched fresh host_stub.cpp for ZERO-ALLOC kernel launches!")
