# QW4 - portable inference engine for Qwen4-35B-A3B
# No third-party dependencies. C11 + hand written assembly kernels.

CC      ?= cc
BUILD   ?= build
PREFIX  ?= /usr/local

ifeq ($(OS),Windows_NT)
  EXE   := .exe
  RM    := rm -rf
  MKDIR := mkdir -p
else
  EXE   :=
  RM    := rm -rf
  MKDIR := mkdir -p
endif

ARCH    := $(shell uname -m 2>/dev/null || echo unknown)

CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -fno-strict-aliasing
CPPFLAGS += -Isrc -D_FILE_OFFSET_BITS=64
LDFLAGS ?=
ifneq ($(OS),Windows_NT)
  LDLIBS := -lm -ldl   # dlopen for the optional GPU backend
else
  # The HTTP harness needs Winsock, which is not part of libc on Windows.
  LDLIBS := -lws2_32
endif

CORE_SRC := src/sys.c src/hw.c src/plan.c src/dispatch.c src/kernels_scalar.c \
            src/moe_cache.c src/container.c src/tokenizer.c src/model.c \
            src/sample.c src/main.c src/hyper.c src/selftest.c

# The HTTP harness. Linked into the qw4 binary only, never into the tools, so a
# conversion tool does not drag in Winsock. Mirrors SERVE in build.sh.
SERVE_SRC := src/serve.c src/http.c src/json.c

# Keep this list identical to CORE in build.sh. A source file that is in one
# build path and not the other is a link error waiting for the next person.
ifeq ($(ARCH),aarch64)
  ASM_SRC := src/kernels_aarch64.S
  ASM_DEFS := -DQW4_HAVE_ASM_ARM
else ifeq ($(ARCH),arm64)
  ASM_SRC := src/kernels_aarch64.S
  ASM_DEFS := -DQW4_HAVE_ASM_ARM
else ifeq ($(filter x86_64 amd64,$(ARCH)),$(ARCH))
  # Two assembly files: the main one holds AVX2+FMA and AVX-512, the fallback
  # one holds the SSE2 and AVX2-without-FMA rungs. Both are x86 instructions,
  # so neither is ever assembled on aarch64.
  ASM_SRC := src/kernels_x86_64.S src/kernels_x86_fallback.S
  ASM_DEFS := -DQW4_HAVE_ASM_X86 -DQW4_HAVE_ASM_X86_FALLBACK
else
  # Unknown architecture: no assembly, scalar kernels only. The build must
  # still succeed -- a slow machine is a supported machine.
  ASM_SRC :=
  ASM_DEFS :=
  $(warning no assembly kernels for ARCH=$(ARCH): building scalar-only)
endif

# Must match ASM_DEFS in build.sh: the C may only name kernel symbols that the
# build actually produced.
CPPFLAGS += $(ASM_DEFS)

# Optional modules landing in parallel with the rest of the work. Picked up by
# wildcard when they exist, ignored when they do not, so the tree stays green
# between commits. Keep in step with OPT_C / OPT_ASM in build.sh.
#
# Not a silent-skip trap: CORE_SRC is unconditional, so a missing required
# source still fails; an absent optional module just has no symbols, and any
# reference to one is a loud undefined-symbol error at link time.
OPT_C_SRC   := $(wildcard src/gguf_dequant.c) $(wildcard src/gpu_opencl.c) $(wildcard src/gpu_accel.c)
OPT_ASM_SRC := $(if $(filter x86_64 amd64,$(ARCH)),$(wildcard src/kernels_gguf_x86_64.S))

CORE_OBJ := $(patsubst src/%.c,$(BUILD)/%.o,$(CORE_SRC) $(OPT_C_SRC))
SERVE_OBJ := $(patsubst src/%.c,$(BUILD)/%.o,$(SERVE_SRC))
ASM_OBJ  := $(patsubst src/%.S,$(BUILD)/%.o,$(ASM_SRC) $(OPT_ASM_SRC))
CORE_OBJ_NO_MAIN := $(filter-out $(BUILD)/main.o,$(CORE_OBJ))
LINK_LIBS := $(LDLIBS)

TARGET   := $(BUILD)/qw4$(EXE)
TARGETS  := $(TARGET) $(BUILD)/qw4-mkfixture$(EXE)

# build.sh skips a tool whose source is absent, so only add the target when the
# source is here. A target for a missing source would make `make` fail where
# build.sh succeeds, which is the drift this list exists to prevent.
ifneq ($(wildcard tools/gguf2qw4.c),)
  TARGETS += $(BUILD)/qw4-gguf2qw4$(EXE)
endif
ifneq ($(wildcard tools/ppcheck.c),)
  TARGETS += $(BUILD)/qw4-ppcheck$(EXE)
endif
ifneq ($(wildcard tools/benchrun.c),)
  TARGETS += $(BUILD)/qw4-benchrun$(EXE)
endif
ifneq ($(wildcard tools/expertwalk.c),)
  TARGETS += $(BUILD)/qw4-expertwalk$(EXE)
endif
ifneq ($(wildcard tools/directread.c),)
  TARGETS += $(BUILD)/qw4-directread$(EXE)
endif
ifneq ($(wildcard tools/gemmbench.c),)
  TARGETS += $(BUILD)/qw4-gemmbench$(EXE)
endif
ifneq ($(wildcard tools/safetensors2qw4.c),)
  TARGETS += $(BUILD)/qw4-safetensors2qw4$(EXE)
endif
ifneq ($(wildcard tools/qw4-requant.c),)
  TARGETS += $(BUILD)/qw4-requant$(EXE)
endif
ifneq ($(wildcard tools/qw4tok.c),)
  TARGETS += $(BUILD)/qw4-tok$(EXE)
endif
ifneq ($(wildcard tools/sysguard-launch.c),)
  TARGETS += $(BUILD)/qw4-sysguard-launch$(EXE)
endif

.PHONY: all clean check bench install

all: $(TARGETS)

$(TARGET): $(CORE_OBJ) $(SERVE_OBJ) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)

$(BUILD)/qw4-mkfixture$(EXE): $(BUILD)/tools_mkfixture.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)

$(BUILD)/qw4-gguf2qw4$(EXE): $(BUILD)/tools_gguf2qw4.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)

$(BUILD)/qw4-ppcheck$(EXE): $(BUILD)/tools_ppcheck.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)

$(BUILD)/qw4-benchrun$(EXE): $(BUILD)/tools_benchrun.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)
$(BUILD)/qw4-expertwalk$(EXE): $(BUILD)/tools_expertwalk.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)
$(BUILD)/qw4-directread$(EXE): $(BUILD)/tools_directread.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)
$(BUILD)/qw4-gemmbench$(EXE): $(BUILD)/tools_gemmbench.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)
$(BUILD)/qw4-tok$(EXE): $(BUILD)/tools_qw4tok.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)

$(BUILD)/qw4-safetensors2qw4$(EXE): $(BUILD)/tools_safetensors2qw4.o $(BUILD)/tools_qw4out.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)
$(BUILD)/qw4-requant$(EXE): $(BUILD)/tools_qw4-requant.o $(BUILD)/tools_qw4out.o $(CORE_OBJ_NO_MAIN) $(ASM_OBJ)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)

# Standalone by design (no CORE objects): mirrors build.sh.
$(BUILD)/qw4-sysguard-launch$(EXE): $(BUILD)/tools_sysguard-launch.o
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(LINK_LIBS)



$(BUILD)/main.o: src/main.c
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c -o $@ $<

$(BUILD)/tools_%.o: tools/%.c
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c -o $@ $<

$(BUILD)/%.o: src/%.c
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) $(CPPFLAGS) -c -o $@ $<

$(BUILD)/%.o: src/%.S
	@$(MKDIR) $(dir $@)
	$(CC) $(CPPFLAGS) -c -o $@ $<

# The correctness + regression gate. Kept free of text tools (grep/sed) so it
# runs on a bare Windows box as well as a POSIX one. The determinism check needs
# a pipe, so it lives in AGENTS.md instead of here.
check: $(TARGETS)
	$(TARGET) selftest
	$(BUILD)/qw4-mkfixture$(EXE) $(BUILD)/fixture.qw4 tiny
	$(TARGET) inspect $(BUILD)/fixture.qw4
	$(TARGET) plan $(BUILD)/fixture.qw4
	$(TARGET) run $(BUILD)/fixture.qw4 --tokens 32 --prompt "hello world"
	$(TARGET) bench

bench: $(TARGET)
	$(TARGET) bench

# `clean` removes what this Makefile built, never the directory.
#
# BUILD is shared scratch: on a working machine it holds 30+ GB of weight files
# that take half an hour to regenerate, and another person's run may be using
# it right now. AGENTS R1 forbids destroying it, and `rm -rf $(BUILD)` also
# turns `make BUILD=.. clean` into a tree-wide delete. Delete artefacts only.
clean:
	@test -n "$(strip $(BUILD))" || { echo "clean: BUILD is empty, refusing"; exit 1; }
	@case "$(BUILD)" in /|.|..|*/..) echo "clean: refusing BUILD='$(BUILD)'"; exit 1;; esac
	$(RM) $(CORE_OBJ) $(SERVE_OBJ) $(ASM_OBJ)
	$(RM) $(BUILD)/tools_mkfixture.o $(BUILD)/tools_gguf2qw4.o $(BUILD)/tools_ppcheck.o $(BUILD)/tools_benchrun.o $(BUILD)/tools_expertwalk.o $(BUILD)/tools_directread.o $(BUILD)/tools_safetensors2qw4.o $(BUILD)/tools_qw4out.o $(BUILD)/tools_qw4-requant.o $(BUILD)/tools_gemmbench.o $(BUILD)/tools_sysguard-launch.o
	$(RM) $(TARGETS)

install: $(TARGET)
	install -d $(DESTDIR)$(PREFIX)/bin
	install -m 0755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/qw4
