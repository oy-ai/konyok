# Unicode tables of the Laya preprocessing

`unicode_runs.bin` (per-codepoint flags) and `unicode_lower.bin` (lowercase replacements), computed by
Python's own `unicodedata` (Unicode 15.0.0) inside the reference image, so that the Rust port reads
text the way the Python original does.

- Generator: `../tools/gen_pyunicode.py` (its header documents the record layout).
- Decoded by: `../src/py/unicode_data.rs`.
- License of the underlying Unicode data: Unicode-3.0 (https://www.unicode.org/license.txt).
