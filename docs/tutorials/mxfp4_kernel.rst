MXFP4 Kernel Tutorial
=====================

This tutorial demonstrates how to create and use MXFP4 (Microscale FP4) kernels
with the AITER library on AMD GPUs.

.. note::
   MXFP4 kernels require an AMD GPU with CDNA4 architecture (gfx950, MI350X or later).
   Use :func:`aiter.ops.triton.utils._triton.arch_info.is_fp4_avail` to check availability
   at runtime.

What is MXFP4?
--------------

MXFP4 is a **Microscaling FP4** format defined in the OCP MX specification. Each value
uses 4 bits in E2M1 format (1 sign bit, 2 exponent bits, 1 mantissa bit), and every
group of 32 consecutive values along the reduction (K) dimension shares a single
8-bit E8M0 block scale. This yields a representable range of ±6.0.

+--------+-------+-------------------+--------------------------------------------+
| Format | Bits  | Representable Max | Notes                                      |
+========+=======+===================+============================================+
| E2M1   | 4     | ±6.0              | MXFP4 element type                        |
+--------+-------+-------------------+--------------------------------------------+
| E8M0   | 8     | 2^127             | Block scale, one per 32 elements in K dim  |
+--------+-------+-------------------+--------------------------------------------+

Two adjacent 4-bit values are packed into a single ``uint8`` byte, so a matrix of
shape ``(M, K)`` is stored as ``uint8`` of shape ``(M, K//2)``.

Overview of the MXFP4 GEMM Pipeline
------------------------------------

A typical MXFP4 matrix-multiplication workflow involves three stages:

1. **Quantize** the input activations and weight matrix from BF16/FP16 to MXFP4 +
   E8M0 block scales.
2. **(Optional) Pre-shuffle** the weight matrix and its scales into the layout
   expected by the optimized kernel path.
3. **Run the GEMM kernel** to compute the output in BF16 or FP16.

.. code-block:: text

   BF16 activation (M, K)   ──► per_1x32_f4_quant ──► x_fp4 (M, K//2) + x_scales (M, K//32)
   BF16 weight    (N, K)   ──► per_1x32_f4_quant ──► w_fp4 (N, K//2) + w_scales (N, K//32)
                                                           │
                                                           ▼
                                              gemm_a4w4 / gemm_afp4wfp4
                                                           │
                                                           ▼
                                              BF16 output (M, N)

Step 1: Quantize Inputs to MXFP4
---------------------------------

AITER provides several quantization helpers. The simplest is
:func:`aiter.per_1x32_f4_quant`, which works on any PyTorch device without
requiring a hardware FP4 unit.

.. code-block:: python

   import torch
   import aiter
   from aiter import dtypes

   torch.set_default_device("cuda")

   M, N, K = 128, 256, 512   # matrix dimensions; K must be a multiple of 32

   # Create BF16 activation and weight matrices
   x = torch.randn((M, K), dtype=torch.bfloat16)
   w = torch.randn((N, K), dtype=torch.bfloat16)

   # Quantize to MXFP4 (without pre-shuffling)
   x_fp4, x_scales = aiter.per_1x32_f4_quant(x, shuffle=False)
   w_fp4, w_scales = aiter.per_1x32_f4_quant(w, shuffle=False)

   print(f"x_fp4  shape: {x_fp4.shape}  dtype: {x_fp4.dtype}")    # (M, K//2) uint8
   print(f"x_scales shape: {x_scales.shape} dtype: {x_scales.dtype}")  # (M, K//32) fp8_e8m0

The ``shuffle=True`` variant produces a pre-shuffled layout that is required by
the optimized ``gemm_afp4wfp4_preshuffle`` kernel path (described below).

You can also use the Triton-based quantizer, which is faster on large matrices:

.. code-block:: python

   from aiter.ops.triton.quant import dynamic_mxfp4_quant

   # Triton-based dynamic quantization (BF16 input, 2D tensor)
   x_fp4_triton, x_scales_triton = dynamic_mxfp4_quant(x)

Step 2: Run the MXFP4 GEMM Kernel
----------------------------------

High-Level API: ``aiter.gemm_a4w4``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :func:`aiter.gemm_a4w4` function is the recommended entry point. It
automatically selects the best hardware backend (ASM kernel for gfx950,
Triton otherwise) and handles padding internally.

.. code-block:: python

   import torch
   import aiter
   from aiter import dtypes
   from aiter.ops.shuffle import shuffle_weight

   torch.set_default_device("cuda")

   M, N, K = 128, 256, 512

   x = torch.randn((M, K), dtype=torch.bfloat16)
   w = torch.randn((N, K), dtype=torch.bfloat16)

   # Quantize with shuffling enabled (required for gemm_a4w4)
   quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
   x_fp4, x_scales = quant_func(x, shuffle=True)
   w_fp4, w_scales = quant_func(w, shuffle=True)

   # Shuffle the weight matrix into the CK/ASM kernel layout
   w_shuffled = shuffle_weight(w_fp4, layout=(16, 16))

   # Run the GEMM (output shape: (M, N), dtype: bfloat16)
   out = aiter.gemm_a4w4(
       x_fp4,
       w_shuffled,
       x_scales,
       w_scales,
       bpreshuffle=True,
   )
   print(f"Output shape: {out.shape}")  # torch.Size([128, 256])

Low-Level Triton API: ``gemm_afp4wfp4``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For direct Triton kernel access (e.g., to pass a custom kernel configuration or
to experiment with layouts), import the Triton wrapper directly.

.. code-block:: python

   import torch
   import aiter
   from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4

   torch.set_default_device("cuda")

   M, N, K = 128, 256, 512

   x = torch.randn((M, K), dtype=torch.bfloat16)
   w = torch.randn((N, K), dtype=torch.bfloat16)

   # Quantize without shuffling for the standard triton path
   x_fp4, x_scales = aiter.per_1x32_f4_quant(x, shuffle=False)
   w_fp4, w_scales = aiter.per_1x32_f4_quant(w, shuffle=False)

   # x_scales / w_scales are fp8_e8m0; cast to uint8 for the Triton kernel
   x_scales_u8 = x_scales.view(torch.uint8)
   w_scales_u8 = w_scales.view(torch.uint8)

   # Allocate output
   out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

   # Run the Triton MXFP4 GEMM
   gemm_afp4wfp4(x_fp4, w_fp4, x_scales_u8, w_scales_u8, torch.bfloat16, out)
   print(f"Output shape: {out.shape}")  # torch.Size([128, 256])

Using the Pre-Shuffled Kernel Path
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For static weights (e.g., model weights loaded from disk), pre-shuffling
the weights and their scales *once* at load time and then using the optimized
``gemm_afp4wfp4_preshuffle`` path gives the best inference throughput.

.. code-block:: python

   import torch
   import aiter
   from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4_preshuffle
   from aiter.ops.shuffle import shuffle_weight

   torch.set_default_device("cuda")

   M, N, K = 128, 256, 512   # K must be a multiple of 256, N must be a multiple of 32

   x = torch.randn((M, K), dtype=torch.bfloat16)
   w = torch.randn((N, K), dtype=torch.bfloat16)

   # Quantize with shuffling enabled
   x_fp4, x_scales = aiter.per_1x32_f4_quant(x, shuffle=True)
   w_fp4, w_scales = aiter.per_1x32_f4_quant(w, shuffle=True)

   # Shuffle the weight values into the kernel layout
   w_shuffled = shuffle_weight(w_fp4, layout=(16, 16))

   # Pre-allocated output
   out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")

   # Run the pre-shuffled GEMM kernel
   result = gemm_afp4wfp4_preshuffle(
       x_fp4,
       w_shuffled,
       x_scales,
       w_scales,
       torch.bfloat16,
       out,
   )
   print(f"Output shape: {result.shape}")

Step 3: Verify Correctness
---------------------------

Use the reference PyTorch implementation to verify the MXFP4 GEMM output.

.. code-block:: python

   import torch
   import aiter
   from aiter.utility import fp4_utils

   torch.set_default_device("cuda")

   SCALE_GROUP_SIZE = 32
   M, N, K = 64, 128, 256

   x = torch.randn((M, K), dtype=torch.bfloat16)
   w = torch.randn((N, K), dtype=torch.bfloat16)

   # Quantize (no shuffle so we can use the raw scales for the reference)
   x_fp4, x_scales = aiter.per_1x32_f4_quant(x, shuffle=False)
   w_fp4, w_scales = aiter.per_1x32_f4_quant(w, shuffle=False)
   x_scales_u8 = x_scales.view(torch.uint8)
   w_scales_u8 = w_scales.view(torch.uint8)

   # --- Reference implementation in pure PyTorch ---
   x_f32 = fp4_utils.mxfp4_to_f32(x_fp4)
   w_f32 = fp4_utils.mxfp4_to_f32(w_fp4)

   x_scales_f32 = fp4_utils.e8m0_to_f32(
       x_scales_u8.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
   )
   w_scales_f32 = fp4_utils.e8m0_to_f32(
       w_scales_u8.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
   )
   ref_out = torch.mm(x_f32 * x_scales_f32, (w_f32 * w_scales_f32).T).to(torch.bfloat16)

   # --- AITER Triton GEMM ---
   from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4

   out = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
   gemm_afp4wfp4(x_fp4, w_fp4, x_scales_u8, w_scales_u8, torch.bfloat16, out)

   # Compare outputs
   torch.testing.assert_close(out, ref_out, rtol=1e-1, atol=1e-1)
   print("MXFP4 GEMM output matches reference ✓")

Fused RMSNorm + MXFP4 Quantization
------------------------------------

For LLM inference, AITER provides a fused kernel that applies RMSNorm and
quantizes the result to MXFP4 in a single pass, avoiding extra memory traffic.

.. code-block:: python

   import torch
   from aiter.ops.triton.quant import fused_rms_mxfp4_quant

   torch.set_default_device("cuda")

   M, N = 128, 4096   # (tokens, hidden_dim)

   x = torch.randn((M, N), dtype=torch.bfloat16)
   weight = torch.ones(N, dtype=torch.bfloat16)   # RMSNorm weight

   # Fused RMSNorm + MXFP4 quantization
   (out_fp4, out_scales), out_unquantized, _, _ = fused_rms_mxfp4_quant(
       x1=x,
       x1_weight=weight,
       x1_epsilon=1e-6,
   )

   print(f"Quantized output shape : {out_fp4.shape}")   # (M, N//2)
   print(f"Block scales shape     : {out_scales.shape}")  # (M, N//32)

Batched MXFP4 GEMM
-------------------

For batched inference (e.g., attention projections across multiple batches),
use the batched variant:

.. code-block:: python

   import torch
   from aiter.ops.triton.gemm.batched.batched_gemm_afp4wfp4 import (
       batched_gemm_afp4wfp4,
   )

   torch.set_default_device("cuda")

   B, M, N, K = 4, 64, 128, 256   # batch, rows, cols, reduction

   x_batch = torch.randint(0, 256, (B, M, K // 2), dtype=torch.uint8)
   w_batch = torch.randint(0, 256, (B, N, K // 2), dtype=torch.uint8)

   x_scales = torch.full((B, M, K // 32), 127, dtype=torch.uint8)
   w_scales = torch.full((B, N, K // 32), 127, dtype=torch.uint8)

   out = batched_gemm_afp4wfp4(
       x_batch, w_batch, x_scales, w_scales, dtype=torch.bfloat16
   )
   print(f"Batched output shape: {out.shape}")   # (B, M, N)

Architecture Requirements
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - GPU Architecture
     - gfx Target
     - MXFP4 Support
   * - CDNA 2
     - gfx90a (MI250X)
     - ❌ Not supported
   * - CDNA 3
     - gfx942 (MI300X)
     - ❌ Not supported
   * - CDNA 4
     - gfx950 (MI350X)
     - ✅ Native hardware support

Check hardware availability at runtime:

.. code-block:: python

   import aiter.ops.triton.utils._triton.arch_info as arch_info

   if arch_info.is_fp4_avail():
       print("Hardware MXFP4 is available — using native kernel path")
   else:
       print("Hardware MXFP4 not available — Triton emulation path will be used")

Performance Tips
----------------

1. **Pre-shuffle weights once**: Call :func:`aiter.ops.shuffle.shuffle_weight`
   and :func:`aiter.per_1x32_f4_quant` with ``shuffle=True`` at model load time
   so every forward pass uses the fast pre-shuffled kernel path.

2. **Align K to 256 and N to 32**: The pre-shuffled kernel path requires these
   alignments.  Pad if necessary.

3. **Use ``dynamic_mxfp4_quant`` for dynamic inputs**: For activations that
   change every forward pass, the Triton dynamic quantizer is faster than the
   pure-PyTorch :func:`aiter.per_1x32_f4_quant`.

4. **Fuse normalization**: Replace separate RMSNorm + quantize calls with
   :func:`aiter.ops.triton.quant.fused_rms_mxfp4_quant` to halve memory reads.

5. **Pick the right output dtype**: BF16 is slightly faster than FP16 on CDNA4
   due to native accumulator support.

Complete Example: LLM Linear Layer
------------------------------------

The following is a self-contained example of an MXFP4-quantized linear layer as
it would appear inside an LLM forward pass:

.. code-block:: python

   import torch
   import aiter
   from aiter import dtypes
   from aiter.ops.shuffle import shuffle_weight
   from aiter.ops.triton.quant import dynamic_mxfp4_quant

   torch.set_default_device("cuda")


   class MXFP4Linear(torch.nn.Module):
       """Linear layer with MXFP4-quantized weights (pre-shuffled at init time)."""

       def __init__(self, in_features: int, out_features: int):
           super().__init__()
           # Store BF16 weights for quantization
           w_bf16 = torch.randn(out_features, in_features, dtype=torch.bfloat16)
           quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
           w_fp4, w_scales = quant_func(w_bf16, shuffle=True)
           self.register_buffer("w_shuffled", shuffle_weight(w_fp4, layout=(16, 16)))
           self.register_buffer("w_scales", w_scales)

       def forward(self, x: torch.Tensor) -> torch.Tensor:
           # Quantize activation on-the-fly
           quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
           x_fp4, x_scales = quant_func(x, shuffle=True)
           return aiter.gemm_a4w4(
               x_fp4,
               self.w_shuffled,
               x_scales,
               self.w_scales,
               bpreshuffle=True,
           )


   # Usage
   layer = MXFP4Linear(in_features=8192, out_features=4096)
   tokens = torch.randn(64, 8192, dtype=torch.bfloat16)
   output = layer(tokens)
   print(f"Output shape: {output.shape}")  # torch.Size([64, 4096])

Next Steps
----------

* :doc:`add_new_op` - Learn how to write a custom operator from scratch
* :doc:`basic_usage` - Other AITER operators (Flash Attention, RMSNorm, …)
* :doc:`../api/gemm` - GEMM API reference
* ``op_tests/test_gemm_a4w4.py`` — Benchmarks and correctness tests
* ``op_tests/triton_tests/gemm/basic/test_gemm_afp4wfp4.py`` — Unit tests
