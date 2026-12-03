#!/usr/bin/env bash
# Testbenches for TRN-1. Needs Icarus Verilog 12+ and python (conda base is fine, no extra packages).
#   ./run_tests.sh              regenerate vectors, run both benches
#   ./run_tests.sh fp32_add     adder unit test only
#   ./run_tests.sh top          tiled-accumulation top-level test only
#   SA_K=8 ./run_tests.sh top   different chunk depth (RTL rebuilt with -DSA_K)
#   ./run_tests.sh gemm         GEMM engine: T1, T2, ... T7, then T9 (all parts, perf gated)
#   ./run_tests.sh gemm t4      one suite (t1..t7, t8 = all parts, t9 = all parts + perf)
#   SIM=verilator ./run_tests.sh gemm   build with Verilator --binary instead of Icarus
#   ARGS="+INREADY=spec +MAXERR=20" ./run_tests.sh gemm t3   extra plusargs
#   gemm vectors are made once (python gen_gemm_vectors.py); delete vectors/gemm to remake them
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

if [[ $what == all || $what == gemm ]]; then
    SIM=${SIM:-icarus}
    GEMM_SRC="$RTL/sa_pkg.sv $RTL/gemm_pkg.sv $RTL/reset_sync.sv $RTL/bf16_mul.sv $RTL/fp32_add.sv \
        $RTL/mul_add_register.sv $RTL/processing_element.sv $RTL/array.sv \
        $RTL/mem_interface.sv $RTL/controller.sv $RTL/systolic_array_top.sv \
        $RTL/tb_only_gemm_block_ram.sv $RTL/gemm_engine.sv tb_only_gemm_block_ram.sv tb_gemm_engine.sv"
    [[ -f vectors/gemm/index.txt ]] || $PY gen_gemm_vectors.py
    if [[ $SIM == verilator ]]; then
        verilator --binary --timing -j 0 -Wno-fatal -Wno-lint -Wno-style -DSA_K=$SA_K -I$RTL \
            --top-module tb_gemm_engine -Mdir build/gemm_obj -o tb_gemm_engine $GEMM_SRC > build/gemm_verilator.log
        GEMM_RUN="build/gemm_obj/tb_gemm_engine"
    else
        iverilog $FLAGS -o build/gemm_engine.vvp $GEMM_SRC 2> >(grep -v "constant selects" >&2)
        GEMM_RUN="vvp -n build/gemm_engine.vvp"
    fi
    suites=${2:-"t1 t2 t3 t4 t5 t6 t7 t9"}
    for s in $suites; do
        echo "---- gemm $s"
        $GEMM_RUN +SUITE=$s ${ARGS:-} | grep -v '\$finish'
    done
fi
