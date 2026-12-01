#!/usr/bin/env bash
# Testbenches for TRN-1. Needs Icarus Verilog 12+ and python (conda base is fine, no extra packages).
#   ./run_tests.sh              regenerate vectors, run both benches
#   ./run_tests.sh fp32_add     adder unit test only
#   ./run_tests.sh top          tiled-accumulation top-level test only
#   SA_K=8 ./run_tests.sh top   different chunk depth (RTL rebuilt with -DSA_K)
set -euo pipefail

cd "$(dirname "$0")/../tb"   # works from any directory
SA_K=${SA_K:-16}
PY=${PY:-python}
RTL=../rtl
FLAGS="-g2012 -DSA_K=$SA_K -I$RTL"
mkdir -p build vectors
what=${1:-all}

if [[ $what == all || $what == fp32_add ]]; then
    $PY gen_fp32_add_vectors.py vectors/fp32_add_rne.txt
    iverilog $FLAGS -o build/fp32_add.vvp $RTL/fp32_add.sv tb_fp32_add.sv 2> >(grep -v "constant selects" >&2)
    vvp -n build/fp32_add.vvp +VEC=vectors/fp32_add_rne.txt
fi

if [[ $what == all || $what == top ]]; then
    $PY gen_top_vectors.py vectors/top_jobs_k$SA_K.txt "$SA_K"
    iverilog $FLAGS -o build/top_k$SA_K.vvp \
        $RTL/sa_pkg.sv $RTL/reset_sync.sv $RTL/bf16_mul.sv $RTL/fp32_add.sv \
        $RTL/mul_add_register.sv $RTL/processing_element.sv $RTL/array.sv \
        $RTL/mem_interface.sv $RTL/controller.sv $RTL/systolic_array_top.sv \
        tb_systolic_array_top.sv 2> >(grep -v "constant selects" >&2)
    vvp -n build/top_k$SA_K.vvp +VEC=vectors/top_jobs_k$SA_K.txt
fi
