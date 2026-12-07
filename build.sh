#!/bin/sh
# Dependency-free build. Works anywhere a C compiler and an assembler exist.
set -e
CC="${CC:-cc}"
BUILD="${BUILD:-build}"
# Only build/ (or a directory inside it) may hold generated files, so refuse a
# BUILD that escapes the tree or names a directory nobody should be writing
# objects into. `BUILD=/ ./build.sh` would otherwise litter the filesystem root,
# and `BUILD=..` would put objects next to the sources, which R1 forbids.
case "$BUILD" in
    ""|.|/|/*|..|../*|*/../*)
        echo "build.sh: refusing BUILD='$BUILD' (use build/ or build/<name>)" >&2
        exit 2 ;;
esac
mkdir -p "$BUILD"

# ARCH can be overridden for cross-compilation. `uname -m` reports the host, so
# a cross build (CC=riscv64-linux-gnu-gcc on an x86 box) would otherwise pick the
# host's assembly and fail. ARCH=riscv64 ./build.sh is the correct invocation.
ARCH="${ARCH:-$(uname -m 2>/dev/null || echo unknown)}"
ASM=""
# The fallback rungs (SSE2, and AVX2 without FMA) are x86 instructions and live
# in their own file, because the aarch64 build must not even try to assemble
# them. Two files, two rungs: the main one holds AVX2+FMA and AVX-512, the
# fallback one holds the rungs a machine without FMA or without AVX2 needs.
ASM_FALLBACK=""
case "$ARCH" in
    x86_64|amd64)  ASM=src/kernels_x86_64.S; ASM_FALLBACK=src/kernels_x86_fallback.S ;;
    aarch64|arm64) ASM=src/kernels_aarch64.S ;;
    *)
        # Unknown architecture is not an error. It means scalar kernels only:
        # correct, just slow. Never assemble AVX2 for an arch that cannot run it.
        echo "  --  no assembly kernels for $ARCH: building scalar-only" ;;
esac

CFLAGS="${CFLAGS:--O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -fno-strict-aliasing}"
CFLAGS="$CFLAGS -D_FILE_OFFSET_BITS=64"

# Tell the C which assembly it can actually reference. Without this, dispatch.c
# and main.c name AVX2/AVX-512 symbols unconditionally and the link fails on any
# machine whose assembly was not built. The macro is defined ONLY when the
# matching .S file is in the link, so "is this kernel available" is a build
# fact, not a guess.
ASM_DEFS=""
if [ -n "$ASM" ]; then
    case "$ARCH" in
        x86_64|amd64)  ASM_DEFS="-DQW4_HAVE_ASM_X86" ;;
        aarch64|arm64) ASM_DEFS="-DQW4_HAVE_ASM_ARM" ;;
    esac
fi
# Same rule for the fallback file: the macro exists only when that file is in
# the link, so "is this kernel available" stays a build fact.
if [ -n "$ASM_FALLBACK" ] && [ -f "$ASM_FALLBACK" ]; then
    ASM_DEFS="$ASM_DEFS -DQW4_HAVE_ASM_X86_FALLBACK"
fi
CFLAGS="$CFLAGS $ASM_DEFS"
LIBS=""
case "$(uname -s 2>/dev/null)" in
    Linux|Darwin) LIBS="-lm -ldl" ;;  # dlopen for the optional GPU backend
    MINGW*|MSYS*|CYGWIN*) LIBS="-lws2_32" ;;
esac

CORE="src/sys.c src/hw.c src/plan.c src/dispatch.c src/kernels_scalar.c \
src/container.c src/tokenizer.c src/model.c src/moe_cache.c src/sample.c \
src/hyper.c src/selftest.c"

# The HTTP harness. Linked into the qw4 binary ONLY, never into the tools: a
# conversion tool that drags in Winsock is a tool that fails to link on a bare
# build host for no reason. This is also why it is a separate list rather than
# an addition to CORE.
SERVE="src/serve.c src/http.c src/json.c"

# Sources that are landing in parallel with the rest of the work. They are
# compiled and linked when present, and skipped with a printed note when not, so
# the tree stays green between commits instead of breaking for everyone until
# every file exists.
#
# This is NOT the silent-skip trap: a missing *required* source still fails the
# build, because CORE is unconditional. An optional module that is absent simply
# has no symbols, and any reference to one becomes a loud undefined-symbol error
# at link time.
OPT_C="src/gguf_dequant.c src/gpu_opencl.c src/gpu_accel.c"
OPT_ASM="src/kernels_gguf_x86_64.S"

OBJS=""
for f in $CORE src/main.c; do
    o="$BUILD/$(basename "$f" .c).o"
    echo "  CC  $f"
    $CC $CFLAGS -Isrc -c "$f" -o "$o"
    OBJS="$OBJS $o"
done
OPT_OBJS=""
for f in $OPT_C; do
    if [ ! -f "$f" ]; then
        echo "  --  $f not present: skipping"
        continue
    fi
    o="$BUILD/$(basename "$f" .c).o"
    echo "  CC  $f"
    $CC $CFLAGS -Isrc -c "$f" -o "$o"
    OBJS="$OBJS $o"
    OPT_OBJS="$OPT_OBJS $o"
done

ASM_OBJ=""
if [ -n "$ASM" ]; then
    echo "  AS  $ASM"
    $CC -Isrc -c "$ASM" -o "$BUILD/kernels.o"
    ASM_OBJ="$BUILD/kernels.o"
fi
if [ -n "$ASM_FALLBACK" ] && [ -f "$ASM_FALLBACK" ]; then
    echo "  AS  $ASM_FALLBACK"
    $CC -Isrc -c "$ASM_FALLBACK" -o "$BUILD/kernels_fallback.o"
    ASM_OBJ="$ASM_OBJ $BUILD/kernels_fallback.o"
fi
for f in $OPT_ASM; do
    if [ ! -f "$f" ]; then
        echo "  --  $f not present: skipping"
        continue
    fi
    o="$BUILD/$(basename "$f" .S).o"
    echo "  AS  $f"
    $CC -Isrc -c "$f" -o "$o"
    ASM_OBJ="$ASM_OBJ $o"
done

SERVE_OBJ=""
for f in $SERVE; do
    o="$BUILD/$(basename "$f" .c).o"
    echo "  CC  $f"
    $CC $CFLAGS -Isrc -c "$f" -o "$o"
    SERVE_OBJ="$SERVE_OBJ $o"
done

echo "  LD  qw4"
$CC $CFLAGS -o "$BUILD/qw4" $OBJS $SERVE_OBJ $ASM_OBJ $LIBS

CORE_NO_MAIN=""
for f in $CORE; do CORE_NO_MAIN="$CORE_NO_MAIN $BUILD/$(basename "$f" .c).o"; done
CORE_NO_MAIN="$CORE_NO_MAIN $OPT_OBJS"

for tool in mkfixture gguf2qw4 ppcheck benchrun expertwalk directread qw4tok gemmbench; do
    if [ ! -f "tools/$tool.c" ]; then
        echo "  --  tools/$tool.c not present: skipping qw4-$tool"
        continue
    fi
    echo "  CC  tools/$tool.c"
    $CC $CFLAGS -Isrc -c "tools/$tool.c" -o "$BUILD/tool_$tool.o"
    echo "  LD  qw4-$tool"
    $CC $CFLAGS -o "$BUILD/qw4-$tool" "$BUILD/tool_$tool.o" $CORE_NO_MAIN $ASM_OBJ $LIBS
done

# safetensors2qw4 links the shared writer (tools/qw4out.c) as a second TU,
# so it does not go through the single-file loop above.
if [ -f tools/safetensors2qw4.c ] && [ -f tools/qw4out.c ]; then
    echo "  CC  tools/qw4out.c"
    $CC $CFLAGS -Isrc -c tools/qw4out.c -o "$BUILD/tool_qw4out.o"
    echo "  CC  tools/safetensors2qw4.c"
    $CC $CFLAGS -Isrc -c tools/safetensors2qw4.c -o "$BUILD/tool_safetensors2qw4.o"
    echo "  LD  qw4-safetensors2qw4"
    $CC $CFLAGS -o "$BUILD/qw4-safetensors2qw4" "$BUILD/tool_safetensors2qw4.o" "$BUILD/tool_qw4out.o" $CORE_NO_MAIN $ASM_OBJ $LIBS
fi

# qw4-requant links the shared writer too (container -> container rewrite).
if [ -f tools/qw4-requant.c ] && [ -f tools/qw4out.c ]; then
    echo "  CC  tools/qw4-requant.c"
    $CC $CFLAGS -Isrc -c tools/qw4-requant.c -o "$BUILD/tool_qw4-requant.o"
    echo "  LD  qw4-requant"
    $CC $CFLAGS -o "$BUILD/qw4-requant" "$BUILD/tool_qw4-requant.o" "$BUILD/tool_qw4out.o" $CORE_NO_MAIN $ASM_OBJ $LIBS
fi

# sysguard-launch is deliberately standalone (no CORE objects): it must
# impose a memory ceiling on arbitrary commands, including ones that
# need no qw4 code at all.
if [ -f tools/sysguard-launch.c ]; then
    echo "  CC  tools/sysguard-launch.c"
    $CC $CFLAGS -o "$BUILD/qw4-sysguard-launch" tools/sysguard-launch.c
fi

# The bench lock is a script, not a binary, but it has to live next to the
# engine for qw4-benchrun to find it by default.
if [ -f tools/benchlock.sh ]; then
    echo "  CP  tools/benchlock.sh"
    cp tools/benchlock.sh "$BUILD/benchlock.sh"
fi
if [ -f tools/sysguard.sh ]; then
    echo "  CP  tools/sysguard.sh"
    cp tools/sysguard.sh "$BUILD/sysguard.sh"
fi

echo "built into $BUILD/"
