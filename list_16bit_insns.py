#!/usr/bin/env python3
"""
List all 16-bit instructions in the riscv-unified-db.

A 16-bit instruction is identified by having a 16-character encoding match
pattern in its YAML definition. This covers all extensions, not just Zc*.

By default only instructions valid in RV64 are listed. Pass --rv32 to list
instructions valid in RV32 instead.

Usage:
    python3 list_16bit_insns.py [--db-path PATH] [--rv32]
"""

import argparse
import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("Error: PyYAML not installed. Run: pip install pyyaml", file=sys.stderr)
    sys.exit(1)

MATCH_16BIT = re.compile(r'^[01\-]{16}$')


def extract_ext_names(ext):
    """Extract a list of extension name strings from an 'extension' value.

    Handles:
      {name: Foo}                         -> ['Foo']
      {allOf: [{name: Foo}, {name: Bar}]} -> ['Foo', 'Bar']
      {anyOf: [{name: Foo}, {name: Bar}]} -> ['Foo', 'Bar']
    """
    if not isinstance(ext, dict):
        return []
    if "name" in ext:
        return [ext["name"]]
    names = []
    for key in ("allOf", "anyOf"):
        if key in ext:
            for item in ext[key]:
                if isinstance(item, dict) and "name" in item:
                    names.append(item["name"])
    return names


def parse_defined_by(node, assume_xlen=64, ext_xlen_map=None):
    """Recursively parse a definedBy node and return (extensions, xlen_constraint).

    extensions       : list of extension name strings compatible with assume_xlen
    xlen_constraint  : int (32 or 64) or None

    Handles all observed patterns:
      {extension: {name: Foo}}
      {extension: {allOf: [{name: Foo}, {name: Bar}]}}
      {allOf: [{xlen: 64}, {extension: {...}}]}
      {anyOf: [{allOf: [{xlen: 64}, {extension: ...}]}, {extension: ...}]}
    """
    if not isinstance(node, dict):
        return [], None

    exts = []
    xlen = None

    # Direct extension key
    if "extension" in node:
        exts.extend(extract_ext_names(node["extension"]))

    # xlen constraint at this level
    if "xlen" in node:
        xlen = node["xlen"]

    # allOf: collect from all children, merge xlen.
    # If the merged xlen is incompatible with assume_xlen, signal by returning xlen alone.
    if "allOf" in node:
        for item in node["allOf"]:
            child_exts, child_xlen = parse_defined_by(item, assume_xlen, ext_xlen_map)
            exts.extend(child_exts)
            if child_xlen is not None:
                xlen = child_xlen
        if xlen is not None and xlen != assume_xlen:
            return [], xlen  # this branch is incompatible

    # anyOf: collect only branches compatible with assume_xlen
    if "anyOf" in node:
        other_xlen = 64 if assume_xlen == 32 else 32
        for item in node["anyOf"]:
            child_exts, child_xlen = parse_defined_by(item, assume_xlen, ext_xlen_map)
            # Include this branch if it has no xlen constraint or matches assume_xlen
            if child_xlen is None or child_xlen == assume_xlen:
                # Skip this branch if all its extensions are known to require other_xlen
                if (ext_xlen_map and child_exts
                        and all(ext_xlen_map.get(e) == other_xlen for e in child_exts)):
                    continue
                exts.extend(child_exts)

    return exts, xlen


def format_defined_by_str(node, assume_xlen, ext_xlen_map=None):
    """Return a display string for a definedBy node.

    Uses '+' for allOf (all required) and '/' for anyOf (any one sufficient).
    Returns None if the node is entirely incompatible with assume_xlen.
    Returns "" for xlen-only constraint nodes that contribute no extension names.
    """
    if not isinstance(node, dict):
        return ""

    other_xlen = 64 if assume_xlen == 32 else 32

    if "xlen" in node:
        return None if node["xlen"] == other_xlen else ""

    if "name" in node:
        return node["name"]

    if "extension" in node:
        return format_defined_by_str(node["extension"], assume_xlen, ext_xlen_map)

    if "allOf" in node:
        parts = []
        for item in node["allOf"]:
            s = format_defined_by_str(item, assume_xlen, ext_xlen_map)
            if s is None:
                return None  # whole allOf branch is incompatible
            if s:
                parts.append(s)
        return "+".join(parts) if parts else ""

    if "anyOf" in node:
        parts = []
        for item in node["anyOf"]:
            s = format_defined_by_str(item, assume_xlen, ext_xlen_map)
            if s is not None and s:
                # Skip this branch if all its extensions are known to require other_xlen
                branch_exts, _ = parse_defined_by(item, assume_xlen, ext_xlen_map)
                if (ext_xlen_map and branch_exts
                        and all(ext_xlen_map.get(e) == other_xlen for e in branch_exts)):
                    continue
                parts.append(s)
        return "/".join(parts) if parts else ""

    return ""


def get_defined_by(data, assume_xlen=64, ext_xlen_map=None):
    """Return (human_readable_str, xlen_constraint, ext_names) for the definedBy field.

    xlen_constraint is 32, 64, or None.
    ext_names is the list of extension name strings compatible with assume_xlen.
    The human-readable string uses '+' for allOf and '/' for anyOf.
    """
    db = data.get("definedBy")
    if db is None:
        return "", None, []
    exts, xlen = parse_defined_by(db, assume_xlen, ext_xlen_map)
    db_str = format_defined_by_str(db, assume_xlen, ext_xlen_map)
    if not db_str:
        db_str = "+".join(exts) if exts else str(db)
    return db_str, xlen, exts


def extract_required_xlen(node):
    """Return the single xlen (32 or 64) that a requirements node exclusively requires.

    Returns None if the node has no xlen constraint or if it is conditional (e.g. anyOf
    with mixed xlens), meaning the extension may be valid in multiple XLEN contexts.
    """
    if not isinstance(node, dict):
        return None
    if "xlen" in node:
        return node["xlen"]
    if "allOf" in node:
        for item in node["allOf"]:
            x = extract_required_xlen(item)
            if x is not None:
                return x
    # anyOf / oneOf / not: too ambiguous to assign a single xlen
    return None


def load_ext_xlen_map(ext_dir):
    """Parse all extension YAMLs and return {ext_name: required_xlen_or_None}."""
    ext_xlen = {}
    for yaml_file in sorted(ext_dir.glob("*.yaml")):
        try:
            with open(yaml_file) as f:
                data = yaml.safe_load(f)
        except Exception:
            continue
        if not isinstance(data, dict) or data.get("kind") != "extension":
            continue
        name = data.get("name")
        if name:
            ext_xlen[name] = extract_required_xlen(data.get("requirements"))
    return ext_xlen


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db-path", default=Path(__file__).parent,
                        type=Path, help="Path to riscv-unified-db root (default: script directory)")
    parser.add_argument("--include-zcmp-zcmt", action="store_true",
                        help="Include Zcmp and Zcmt instructions (excluded by default)")
    parser.add_argument("--rv32", action="store_true",
                        help="List RV32 instructions instead of RV64 (default: RV64)")
    args = parser.parse_args()

    assume_xlen = 32 if args.rv32 else 64
    other_xlen = 64 if assume_xlen == 32 else 32

    inst_dir = args.db_path / "spec" / "std" / "isa" / "inst"
    if not inst_dir.is_dir():
        print(f"Error: inst directory not found at {inst_dir}", file=sys.stderr)
        sys.exit(1)

    ext_dir = args.db_path / "spec" / "std" / "isa" / "ext"
    ext_xlen_map = load_ext_xlen_map(ext_dir) if ext_dir.is_dir() else {}

    results = []

    for yaml_file in sorted(inst_dir.rglob("*.yaml")):
        try:
            with open(yaml_file) as f:
                data = yaml.safe_load(f)
        except Exception as e:
            print(f"Warning: could not parse {yaml_file}: {e}", file=sys.stderr)
            continue

        if not isinstance(data, dict):
            continue
        if data.get("kind") != "instruction":
            continue

        encoding = data.get("encoding", {})
        if not isinstance(encoding, dict):
            continue

        name = data.get("name", yaml_file.stem)
        long_name = data.get("long_name", "")
        ext_dir_name = yaml_file.parent.name
        defined_by, def_xlen, def_exts = get_defined_by(data, assume_xlen, ext_xlen_map)

        # Skip instructions whose definedBy carries an explicit incompatible xlen.
        if def_xlen == other_xlen:
            continue

        # Skip instructions where every referenced extension is restricted to the
        # other XLEN (e.g. Zcf instructions in RV64 mode).
        if def_exts and all(ext_xlen_map.get(e) == other_xlen for e in def_exts):
            continue

        if not args.include_zcmp_zcmt and yaml_file.parent.name in ("Zcmp", "Zcmt"):
            continue

        # Collect match strings. Encoding is either:
        #   {match: ...}  — applies to all xlens
        #   {RV32: {match: ...}, RV64: {match: ...}}  — per-xlen variants
        xlen_key = "RV32" if assume_xlen == 32 else "RV64"
        if "match" in encoding:
            matches = [encoding["match"]]
        elif xlen_key in encoding:
            matches = [encoding[xlen_key].get("match", "")]
        else:
            continue  # no encoding for the target XLEN

        for match in matches:
            if not isinstance(match, str):
                continue
            match = match.strip('"').strip("'")
            if not MATCH_16BIT.match(match):
                continue
            results.append((name, long_name, ext_dir_name, defined_by, match))

    # Print results
    print(f"{'Instruction':<20} {'Dir':<12} {'Defined By':<24} {'Encoding':<18} Long Name")
    print("-" * 96)
    for name, long_name, ext_dir_name, defined_by, match in results:
        print(f"{name:<20} {ext_dir_name:<12} {defined_by:<24} {match:<18} {long_name}")

    print(f"\nTotal: {len(results)} 16-bit instructions")


if __name__ == "__main__":
    main()
