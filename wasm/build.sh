#!/bin/sh
# Build static/exact.wasm. Needs clang with the wasm32 target, and wasm-ld.
#
# -ffp-contract=off as everywhere else in this repository: a fused
# multiply-add would change p_up in its last bit, and with it the samples.
set -e
cd "$(dirname "$0")"
build() {
  out=$1; shift
  clang --target=wasm32 -O3 -msimd128 -mbulk-memory -ffp-contract=off \
    -std=c11 -ffreestanding -nostdlib -Iinclude \
    -Wall -Wno-unknown-pragmas -Wno-unused-function \
    -Wl,--no-entry -Wl,--strip-all -Wl,-z,stack-size=65536 \
    "$@" -o "../static/$out" kernel.c
}
build exact.wasm
# The same with threads, for browsers that allow a page shared memory. Every
# instance runs on a stack of its own, set through __stack_pointer.
build exact-mt.wasm -DVT_THREADS -matomics -mmutable-globals \
  -Wl,--shared-memory,--import-memory,--max-memory=268435456 \
  -Wl,--export=__stack_pointer
# Lets tests/test_wasm.py notice a source edited without a rebuild.
cat kernel.c lazy.c sequential.c tally.c stochastic.c team.c bands.c crew.c ../sixvertex/_sweep2.c ../sixvertex/_aztec.c \
  ../sixvertex/_bits.c ../sixvertex/_loops.c ../sixvertex/_seed.h \
  | sha256sum | cut -d' ' -f1 > sources.sha256
