#!/usr/bin/env bash
# Run with an ESP Rust toolchain, espflash, and ESP-EMU 1.3.0 on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."

target=xtensa-esp32s3-espidf
elf="${CARGO_TARGET_DIR:-target}/$target/release/ruvllm-esp32"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Use absolute paths so esp-idf-sys can find the defaults even with a separate
# Cargo build directory. Model the reported board with UART0 for the test.
ESP_IDF_SDKCONFIG_DEFAULTS="$PWD/sdkconfig.defaults" \
ESP_IDF_SDKCONFIG="$PWD/tests/sdkconfig.n16r8" \
RUVLLM_VARIANT=esp32s3 RUVLLM_ROLE=drafter RUVLLM_CHIP_ID=0 \
    cargo build --locked --release --target "$target"
espflash save-image --skip-update-check --chip esp32s3 --flash-size 16mb --merge "$elf" "$tmp/flash.bin"

case_name=esp32s3_n16r8_boots_to_cli
echo "Running $case_name"
esp-emu --chip esp32s3 --psram-size 8M --console uart0 --firmware "$tmp/flash.bin" \
    --elf "$elf" --timeout 10s --log-file "$tmp/emulator.log" \
    --inject-on "[ready]" --inject 'role\n' --exit-on 'role: SpeculativeDrafter' \
    2>&1 | tee "$tmp/console.log"

for expected in 'Calling app_main()' '=== ruvllm-esp32 tiny-agent (ADR-165) ===' \
    'variant=esp32s3 role=SpeculativeDrafter chip_id=0 sram_kb=512' \
    "[ready] type 'help' for commands" 'role: SpeculativeDrafter'; do
    if ! grep -Fq "$expected" "$tmp/console.log"; then
        echo "FAIL $case_name: missing console output: $expected" >&2
        if [[ -f "$tmp/emulator.log" ]]; then
            tail -n 25 "$tmp/emulator.log" >&2
        fi
        exit 1
    fi
done
echo "PASS $case_name"
