# Rust fontconv backend

P-Plotter can optionally run the hot pixel stages of the font-conversion
pipeline (`src/tools/ttf_import/engine/common/skeleton.py`) in a single native
library built from this crate. The adapter (`pipeline/rust_native.py`) loads
`p_plotter_fontconv.dll` once; font parsing, dots, graph routing, normalization
and LFF/GFont/SVG writing stay in Python.

## Unified C API

| Export | Stage | Source |
|---|---|---|
| `pfontconv_abi_version` | ABI guard (currently `1`) | — |
| `pfontconv_zs_thin` | Zhang–Suen thinning | `centerline-trace` crate (ready code) |
| `pfontconv_zs_thin_protected` | Zhang–Suen with protected pixels | exact port of Python active-set (no crate supports protected thinning) |
| `pfontconv_chamfer_dt` | float sqrt(2) chamfer distance transform | exact port (`imageproc` uses integer Borgefors weights → not bit-equal) |
| `pfontconv_grassfire_ridge` | grassfire ridge detector | exact port |
| `pfontconv_fill_holes` | 7/8-neighbour pinhole filler | exact port |

All functions take row-major `uint8` buffers (`width * height`, non-zero =
ink) plus an output buffer and return a status code (0 ok, 1 invalid args,
2 panic). `pfontconv_chamfer_dt` writes `f64`; `pfontconv_grassfire_ridge`
consumes that `f64` field.

Build on Windows, from the project root:

```powershell
cargo build --release --locked --manifest-path native/fontconv/Cargo.toml
$env:P_PLOTTER_RUST_FONTCONV = 'auto'
.\venv\Scripts\python.exe -m plotter_font --help
```

`auto` locates the release library in the source tree, or the bundled library
when running a frozen EXE (PyInstaller bundles it when it was built before
packaging). An explicit path fails hard if the library is missing or the ABI
version differs. The legacy variable `P_PLOTTER_RUST_CENTERLINE` is still
honoured as an alias. Without either variable every stage uses the Python
implementation.

With the variable set, the native backend covers: plain and protected
Zhang–Suen thinning (so `zs` and `grassfire` skeleton modes), the chamfer
distance transform, the grassfire ridge and `_fill_holes`. `gd` mode still
runs its ridge-snap routing in Python; `outline` conversion is unaffected.

