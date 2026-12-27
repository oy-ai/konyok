# konyok-exec

The execution engine of the `konyok-*` stack: it takes a resolved model definition
from `konyok-mdf`, builds a typed graph (`konyok-ir`) and runs that graph as registered
kernels.

Kernels come in three kinds: single-brick kernels (`src/k/`), composites lifted
unchanged from a reference implementation (`src/f/`), and per-family plan
kernels for the Metal and CubeCL device backends. `GraphModel` exposes any
resolved definition as a causal language model, and a host reference interpreter
evaluates the same graph on the CPU backend.

## Features

- `cuda`: build the CUDA device backend (development and testing only).