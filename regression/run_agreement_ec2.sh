#!/bin/bash
# Run eval_agreement for three model variants and save results.
# Designed for EC2 c7a.12xlarge (32 vCPU). Should take 10-15 min total.
#
# Usage: bash regression/run_agreement_ec2.sh [samples] [seed]
#   samples: default 100
#   seed:    default 7

set -euo pipefail

SAMPLES="${1:-100}"
SEED="${2:-7}"
EVAL_PATH="crates/hearts-core/src/solver/eval.rs"
RESULTS_DIR="regression/agreement_results"
mkdir -p "$RESULTS_DIR"

# Save the current eval.rs so we can restore it at the end
cp "$EVAL_PATH" "/tmp/eval_original_$$.rs"

run_variant() {
    local name="$1"
    local variant_path="$2"

    echo ""
    echo "========================================"
    echo "=== Variant: $name ==="
    echo "========================================"

    cp "$variant_path" "$EVAL_PATH"
    cargo build --release --bin eval_agreement 2>&1 | tail -3
    ./target/release/eval_agreement --samples "$SAMPLES" --seed "$SEED" \
        > "$RESULTS_DIR/agreement_${name}.txt" 2>&1
    echo "-- Last lines of $name result:"
    tr '\r' '\n' < "$RESULTS_DIR/agreement_${name}.txt" | grep -E "Agreement|Mean|Median|Max|Zero|Position|Forced|Disagree" | tail -15
}

run_variant old_linear regression/eval_variants/eval_old_linear.rs
run_variant broken_combo regression/eval_variants/eval_broken_combo.rs
run_variant fixed_combo regression/eval_variants/eval_fixed_combo.rs

# Restore
cp "/tmp/eval_original_$$.rs" "$EVAL_PATH"
rm -f "/tmp/eval_original_$$.rs"

echo ""
echo "========================================"
echo "All three runs complete."
echo "Results: $RESULTS_DIR/"
ls -la "$RESULTS_DIR/"
echo ""
echo "To transfer to your laptop:"
echo "  tar czf /tmp/agreement_results.tar.gz $RESULTS_DIR/"
echo "  cd /tmp && python3 -m http.server 8080"
echo "Then on your Mac: curl -O http://<ec2-public-ip>:8080/agreement_results.tar.gz"
