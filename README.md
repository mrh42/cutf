# cutf

Trial factoring for Mersenne numbers (`2^p - 1`) on NVIDIA GPUs with CUDA.

This is a clean-room rewrite of an earlier Vulkan/Go trial-factoring program,
targeting modern NVIDIA hardware (developed and tested on RTX PRO 6000
Blackwell, `sm_120`).

## Design

Trial factoring tests candidate factors of the form

```
Q = 2 * P * K + 1
```

for a prime exponent `P`, checking whether `2^P ≡ 1 (mod Q)`.

The program works in blocks of `K` aligned to

```
M = 4 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23 = 446,185,740
```

and uses a two-stage sieve:

1. **Host sieve (once per exponent):** eliminates candidates divisible by
   small primes up to 23 and by the mod-8 test, producing 72,990,720
   survivor offsets per `M`-block. Also builds bitsets (`Xx`) for 26 groups
   of larger primes up to 487.
2. **GPU sieve 2 (per `M`-block):** filters the survivors using the `Xx`
   bitsets, leaving ~40.1M candidates (~9.2% of `M`).
3. **GPU trial factoring (per `M`-block):** tests each survivor with a
   specialized 128-bit Montgomery exponentiation kernel. Only squares and
   doublings are used; no general modular multiply.

Only one trial-factoring kernel is used (128-bit Montgomery, 64-bit limbs).
This covers all practical Prime95 TF ranges while keeping the code simple
and auditable.

## Files

```
sieve.h / sieve.cpp      Host sieve-table generation and chunk filtering
kernels.cu               GPU sieve2 and trial-factoring kernels
main.cu                  Driver: CLI, worktodo, checkpoints, JSON output
test_sieve.cpp           Host sieve test against __int128 brute force
test_kernels.cu          GPU kernel test against CPU reference
```

## Requirements

- CUDA Toolkit (tested with `nvcc` and `sm_120`)
- C++17 compiler
- Linux

## Build

```bash
make            # build ./cutf
make test       # build and run the host sieve test (slow, ~15 min)
make test-kernels
make all-tests
make clean
```

## Usage

Run a single range by bit level:

```bash
./cutf -exponent 4112322971 -bitlo 60 -bithi 80
```

Run by starting `K`:

```bash
./cutf -exponent 4112322971 -k1 1 -bithi 72
```

Enable per-chunk checkpoints:

```bash
./cutf -exponent 4112322971 -bitlo 60 -bithi 80 -checkpoint
```

Checkpoints are stored in `<exponent>.ckp` and written atomically at each
`M`-block boundary. Re-running with `-checkpoint` resumes from the last
completed block.

Process a Prime95-style work file:

```bash
./cutf -worktodo worktodo.txt -checkpoint
```

Supported entry format:

```
Factor=<exponent>,<bitlo>,<bithi>
```

Completed entries are removed from the work file only after the result is
written. Results are printed to stdout and appended to `results.txt` in
Prime95-compatible JSON format.

Other options:

```
-devn N       CUDA device number (default 0)
-username U   Username for JSON output
-host H       Hostname for JSON output
-h            Show usage
```

## Limits

- `Q = 2*P*K + 1` must fit in 128 bits. The driver rejects ranges that
  exceed this limit.
- One GPU per process. Run multiple processes for multi-GPU workstations.
- v1 uses one CUDA stream and synchronizes per `M`-block; sieve2/TF
  pipelining is a planned follow-on.

## Performance notes

On an RTX PRO 6000 Blackwell (300 W), the current code achieves
roughly **1,660 GHz-days/day** in the 60–80-bit range. Per `M`-chunk
timing is approximately (P=31202533):

```
sieve2:  2.82 ms/chunk (32%)
tf:      6.14 ms/chunk (68%)
```

## Testing

`test_sieve` validates the host sieve against direct `__int128` modular
arithmetic for several exponents, including edge cases where `P` itself is
a small sieving prime.

`test_kernels` validates `sieve2_kernel` against the host `filterChunk`
and `tf_kernel` against a CPU `powmod` reference, including a large
`1 << 90` base-`K` case.

Both test suites should pass before using a modified kernel in production
runs.