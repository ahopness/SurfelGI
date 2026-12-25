#!/usr/bin/env bash
set -euo pipefail

output_dir="${1:-Compiled}"
mkdir -p -- "$output_dir"

SHADERCROSS="$(command -v shadercross || true)"
if [[ -z "$SHADERCROSS" && -x "$HOME/.local/bin/shadercross" ]]; then
    SHADERCROSS="$HOME/.local/bin/shadercross"
fi
if [[ -z "$SHADERCROSS" ]]; then
    echo "Error: shadercross not found in PATH or ~/.local/bin/shadercross" >&2
    exit 1
fi

shopt -s nullglob
shaders=(*.vert.hlsl *.frag.hlsl *.comp.hlsl)
for filename in "${shaders[@]}"; do
    base="${filename%.hlsl}"
    case "$filename" in
        *.vert.hlsl) stage="vertex" ;;
        *.frag.hlsl) stage="fragment" ;;
        *.comp.hlsl) stage="compute" ;;
        *) echo "Unknown shader stage for $filename" >&2; exit 1 ;;
    esac

    for format in spv msl dxil; do
        output="$output_dir/${base}.${format}"
        echo "Compiling $filename -> $output"
        "$SHADERCROSS" "$filename" -s HLSL -t "$stage" -I Common -e main -o "$output"
    done

    json_out="$output_dir/${base}.json"
    echo "Reflecting $filename -> $json_out"
    "$SHADERCROSS" "$filename" -s HLSL -d JSON -t "$stage" -I Common -e main -o "$json_out"
done
