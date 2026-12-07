// Copyright © 2024 Apple Inc.

import Cmlx

public enum MLXFast {

    /// Chunked gated delta network forward pass.
    ///
    /// - Parameters:
    ///   - queries: shape (B, T, Hk, Dk)
    ///   - keys: shape (B, T, Hk, Dk)
    ///   - values: shape (B, T, Hv, Dv)
    ///   - gamma: decay rate in linear space (B, T, Hv)
    ///   - beta: delta update rates (B, T, Hv)
    ///   - initialState: initial hidden state (B, Hv, Dv, Dk), zeros if not given
    ///   - mask: optional boolean mask (B, T); masked steps leave the state unchanged
    ///   - stream: stream or device to evaluate on
    /// - Returns: `output` (B, T, Hv, Dv) and the final `state` (B, Hv, Dv, Dk)
    public static func gatedDeltaUpdate(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        gamma: MLXArray,
        beta: MLXArray,
        initialState: MLXArray? = nil,
        mask: MLXArray? = nil,
        stream: StreamOrDevice = .default
    ) -> (output: MLXArray, state: MLXArray) {
        var result = mlx_vector_array_new()
        defer { mlx_vector_array_free(result) }
        mlx_fast_gated_delta_update(
            &result,
            queries.ctx, keys.ctx, values.ctx,
            gamma.ctx, beta.ctx,
            (initialState ?? .mlxNone).ctx,
            (mask ?? .mlxNone).ctx,
            stream.ctx)

        let tuple = mlx_vector_array_values(result)
        return (output: tuple[0], state: tuple[1])
    }

    /// Optimized implementation of `NN.RoPE`.
    ///
    /// Used like this:
    ///
    /// ```swift
    /// let x: MLXArray
    /// let dimensions: Int
    /// let traditional: Bool
    /// let base: Float
    /// let scale: Float
    /// let offset: Int
    ///
    /// let shape = x.shape
    /// var x = x.reshaped(-1, x.dim(-2), x.dim(-1))
    /// x = MLXFast.RoPE(x, dimensions: dimensions, traditional: traditional, base: base, scale: scale, offset: offset)
    /// return x.reshaped(shape)
    /// ```
    ///
    /// > Note: `MLXNN.RoPE` uses this implementation internally.
    public static func RoPE(
        _ array: MLXArray, dimensions: Int, traditional: Bool, base: Float?, scale: Float,
        offset: Int,
        freqs: MLXArray? = nil, stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        let base = mlx_optional_float(value: base ?? 0, has_value: base != nil)
        mlx_fast_rope(
            &result,
            array.ctx, Int32(dimensions), traditional, base, scale, Int32(offset),
            (freqs ?? .mlxNone).ctx, stream.ctx)
        return MLXArray(result)
    }

    /// Optimized implementation of `NN.RoPE` with array offset for batched inference.
    ///
    /// This overload accepts an array offset, allowing different position offsets for each
    /// sequence in a batch. The offset can be a scalar array or a vector with length
    /// matching the batch size.
    ///
    /// - Parameters:
    ///   - array: input array
    ///   - dimensions: The feature dimensions to be rotated. If the input feature is larger
    ///     than dims then the rest is left unchanged.
    ///   - traditional: If `true` choose the traditional implementation which is slightly less efficient.
    ///   - base: The base used to compute angular frequency for each dimension in the positional encodings.
    ///   - scale: The scale used to scale the positions.
    ///   - offset: The position offset as an array. Can be a scalar or a vector of offsets for each batch element.
    ///   - freqs: Optional frequencies to use with RoPE.
    ///   - stream: stream or device to evaluate on
    /// - Returns: The input with rotary positional encoding applied.
    public static func RoPE(
        _ array: MLXArray,
        dimensions: Int,
        traditional: Bool,
        base: Float?,
        scale: Float,
        offset: MLXArray,
        freqs: MLXArray? = nil,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        let base = mlx_optional_float(value: base ?? 0, has_value: base != nil)
        let offset = offset
        mlx_fast_rope_dynamic(
            &result,
            array.ctx, Int32(dimensions), traditional, base, scale, offset.ctx,
            (freqs ?? .mlxNone).ctx, stream.ctx)
        return MLXArray(result)
    }

    /// A fast implementation of multi-head attention: `O = softmax(Q @ K.T, dim=-1) @ V`
    ///
    /// Supports [Multi-Head Attention](https://arxiv.org/abs/1706.03762), [Grouped Query Attention](https://arxiv.org/abs/2305.13245), and [Multi-Query Attention](https://arxiv.org/abs/1911.02150).
    ///
    /// This function will dispatch to an optimized Metal kernel when the query sequence length is 1. It handles other cases with regular MLX operations.
    ///
    /// > Note: The softmax operation is performed in float32 precision regardless of input precision (float16 or float32).
    ///
    /// > Note: For Grouped Query Attention and Multi-Query Attention, the input arrays for `key` and `value` should not be pre-tiled to match the `query` array.
    ///
    /// Specifically this implements:
    ///
    /// ```swift
    /// var scores = (queries * self.scale).matmul(keys.transposed(0, 1, 3, 2))
    /// if let mask {
    ///     scores = scores + mask
    /// }
    ///
    /// scores = softMax(scores.asType(.float32), axis: -1).asType(scores.dtype)
    ///
    /// return matmul(scores, values).transposed(0, 2, 1, 3)
    /// ```
    ///
    /// In the following the dimensions are given by:
    ///
    /// * `B`: The batch size.
    /// * `N_q`: The number of query heads.
    /// * `N_kv`: The number of key and value heads.
    /// * `T_q`: The number of queries per example.
    /// * `T_kv`: The number of keys and values per example.
    /// * `D`: The per-head dimension.
    ///
    /// - Parameters:
    ///   - queries: queries with shape `[B, N_q, T_q, D]`
    ///   - keys: keys with shape `[B, N_kv, T_kv, D]`
    ///   - values: values with shape `[B, N_kv, T_kv, D]`
    ///   - scale: scale for queries, typically `1 / sqrt(q.dim(-1))`
    ///   - mask: mask array
    ///   - sinks: optional array of attention sinks
    ///   - memoryEfficientThreshold: unused
    ///   - forceFused: If `true` use a fused kernel regardless of the heuristic choice.  This
    ///     can result in slower kernels in some case but can also reduce memory consumption
    ///   - stream: stream to evaluate on
    public static func scaledDotProductAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, mask: MLXArray?,
        sinks: MLXArray? = nil,
        memoryEfficientThreshold: Int? = nil,
        forceFused: Bool = false,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()

        mlx_fast_scaled_dot_product_attention(
            &result,
            queries.ctx, keys.ctx, values.ctx, scale,
            "", mask?.ctx ?? MLXArray.mlxNone.ctx,
            (sinks ?? .mlxNone).ctx,
            forceFused,
            stream.ctx)
        return MLXArray(result)
    }

    public enum ScaledDotProductAttentionMaskMode {
        case none
        case array(MLXArray)

        @available(*, deprecated, message: "Use .array instead")
        case arrays([MLXArray])
        case causal

        public var mask: MLXArray? {
            switch self {
            case .none: return nil
            case .array(let array): return array
            case .arrays(let arrays):
                precondition(arrays.count <= 1, "Only a single array is allowed")
                return arrays.first
            case .causal: return nil
            }
        }

        public var mode: String {
            switch self {
            case .none: ""
            case .array: ""
            case .arrays: ""
            case .causal: "causal"
            }
        }
    }

    /// A fast implementation of multi-head attention: `O = softmax(Q @ K.T, dim=-1) @ V`
    ///
    /// Supports [Multi-Head Attention](https://arxiv.org/abs/1706.03762), [Grouped Query Attention](https://arxiv.org/abs/2305.13245), and [Multi-Query Attention](https://arxiv.org/abs/1911.02150).
    ///
    /// This function will dispatch to an optimized Metal kernel when the query sequence length is 1. It handles other cases with regular MLX operations.
    ///
    /// > Note: The softmax operation is performed in float32 precision regardless of input precision (float16 or float32).
    ///
    /// > Note: For Grouped Query Attention and Multi-Query Attention, the input arrays for `key` and `value` should not be pre-tiled to match the `query` array.
    ///
    /// Specifically this implements:
    ///
    /// ```swift
    /// var scores = (queries * self.scale).matmul(keys.transposed(0, 1, 3, 2))
    /// if let mask {
    ///     scores = scores + mask
    /// }
    ///
    /// scores = softMax(scores.asType(.float32), axis: -1).asType(scores.dtype)
    ///
    /// return matmul(scores, values).transposed(0, 2, 1, 3)
    /// ```
    ///
    /// In the following the dimensions are given by:
    ///
    /// * `B`: The batch size.
    /// * `N_q`: The number of query heads.
    /// * `N_kv`: The number of key and value heads.
    /// * `T_q`: The number of queries per example.
    /// * `T_kv`: The number of keys and values per example.
    /// * `D`: The per-head dimension.
    ///
    /// - Parameters:
    ///   - queries: queries with shape `[B, N_q, T_q, D]`
    ///   - keys: keys with shape `[B, N_kv, T_kv, D]`
    ///   - values: values with shape `[B, N_kv, T_kv, D]`
    ///   - scale: scale for queries, typically `1 / sqrt(q.dim(-1))`
    ///   - mask: a ``ScaledDotProductAttentionMaskMode``
    ///   - sinks: optional array of attention sinks
    ///   - forceFused: If `true` use a fused kernel regardless of the heuristic choice.  This
    ///     can result in slower kernels in some case but can also reduce memory consumption
    ///   - stream: stream to evaluate on
    public static func scaledDotProductAttention(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: ScaledDotProductAttentionMaskMode,
        sinks: MLXArray? = nil,
        forceFused: Bool = false,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()

        mlx_fast_scaled_dot_product_attention(
            &result,
            queries.ctx, keys.ctx, values.ctx, scale,
            mask.mode, mask.mask?.ctx ?? MLXArray.mlxNone.ctx,
            (sinks ?? .mlxNone).ctx,
            forceFused,
            stream.ctx)
        return MLXArray(result)
    }

    /// Root Mean Square normalization (RMS norm).
    ///
    /// The normalization is with respect to the last axis of the input `x`.
    ///
    /// - Parameters:
    ///   - x: input array
    ///   - weight: A multiplicative weight to scale the result by. The `weight` should be one-dimensional
    ///     with the same size as the last axis of `x`.
    ///   - eps: A small additive constant for numerical stability
    ///   - stream: stream or device to evaluate on
    public static func rmsNorm(
        _ x: MLXArray, weight: MLXArray, eps: Float, stream: StreamOrDevice = .default
    )
        -> MLXArray
    {
        var result = mlx_array_new()
        mlx_fast_rms_norm(&result, x.ctx, weight.ctx, eps, stream.ctx)
        return MLXArray(result)
    }

    /// Layer normalization.
    ///
    /// The normalization is with respect to the last axis of the input `x`.
    ///
    /// - Parameters:
    ///   - x: input array
    ///   - weight: A multiplicative weight to scale the result by. The `weight` should be one-dimensional
    ///     with the same size as the last axis of `x`.  If not given no scaling will occur.
    ///   - bias: An additive offset to be added to the result. The `bias` should be one-dimensional
    ///     with the same size as the last axis of `x`.  It not given no offset will occur.
    ///   - eps: A small additive constant for numerical stability
    ///   - stream: stream or device to evaluate on
    public static func layerNorm(
        _ x: MLXArray, weight: MLXArray? = nil, bias: MLXArray? = nil, eps: Float,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        mlx_fast_layer_norm(
            &result, x.ctx, (weight ?? .mlxNone).ctx, (bias ?? .mlxNone).ctx, eps, stream.ctx)
        return MLXArray(result)
    }

    public static func turboQuantEncode(
        keys: MLXArray, values: MLXArray, bits: Int = 3, stream: StreamOrDevice = .default
    ) -> ((MLXArray, MLXArray), (MLXArray, MLXArray)) {
        var resPolarK = mlx_array_new()
        var resPolarV = mlx_array_new()
        var resResidualK = mlx_array_new()
        var resResidualV = mlx_array_new()

        mlx_fast_turbo_encode(
            &resPolarK, &resPolarV, &resResidualK, &resResidualV,
            keys.ctx, values.ctx, Int32(bits),
            stream.ctx
        )
        
        let kTuple = (MLXArray(resPolarK), MLXArray(resResidualK))
        let vTuple = (MLXArray(resPolarV), MLXArray(resResidualV))
        return (kTuple, vTuple)
    }

    /// Batch-decode TurboKV compressed key history (packed uint8) back to float32.
    ///
    /// - Parameter packed: `[..., 68]` uint8 for D=128, or `[..., 136]` for D=256
    /// - Returns: `[..., headDim]` float32 — caller casts to model dtype as needed
    public static func turboDecodeK(
        packed: MLXArray, stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        mlx_fast_turbo_decode_k(&result, packed.ctx, stream.ctx)
        return MLXArray(result)
    }

    /// Batch-decode TurboKV compressed value history (packed uint8) back to float32.
    ///
    /// - Parameter packed: `[..., 50]` uint8 for D=128, or `[..., 100]` for D=256
    /// - Returns: `[..., headDim]` float32 — caller casts to model dtype as needed
    public static func turboDecodeV(
        packed: MLXArray, stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        mlx_fast_turbo_decode_v(&result, packed.ctx, stream.ctx)
        return MLXArray(result)
    }

    // ── SSD Flash-Stream Metrics ──────────────────────────────────────────────

    /// Snapshot of cumulative SSD streaming throughput stats.
    /// Safe to call from any thread at any time.
    public struct SSDMetricsSnapshot: Sendable {
        /// Rolling average throughput over the last 10-second window (MB/s).
        /// Zero until the first 10 s window has elapsed.
        public let throughputMBperS: Double
        /// Lifetime bytes loaded from SSD since process start.
        public let totalBytesRead:   UInt64
        /// Lifetime expert chunks loaded from SSD since process start.
        public let totalChunks:      UInt64
        /// Lifetime average latency per expert chunk (ms).
        public let avgChunkLatencyMS: Double
    }

    /// Read the current SSD Flash-Stream metrics without resetting any counters.
    public static func ssdMetricsSnapshot() -> SSDMetricsSnapshot {
        var raw = MlxSSDMetricsSnapshot()
        mlx_ssd_metrics_snapshot(&raw)
        return SSDMetricsSnapshot(
            throughputMBperS:  raw.throughput_mb_per_s,
            totalBytesRead:    raw.total_bytes_read,
            totalChunks:       raw.total_chunks,
            avgChunkLatencyMS: raw.avg_chunk_latency_ms
        )
    }

    public static func streamedGatherMM(
        x: MLXArray, wShape: MLXArray, activeExpert: UInt32, safetensorsPath: String, tensorName: String, stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        
        safetensorsPath.withCString { pathPtr in
            tensorName.withCString { namePtr in
                mlx_fast_streamed_gather_mm(
                    &result,
                    x.ctx,
                    wShape.ctx,
                    activeExpert,
                    pathPtr,
                    namePtr,
                    stream.ctx
                )
            }
        }

        return MLXArray(result)
    }

    /// Explicitly page-faults the underlying memory buffer on the CPU thread.
    /// Used during heavy SSD swap evaluation to bypass GPU Watchdog timeouts.
    public static func prefault(_ x: MLXArray) {
        mlx_fast_prefault(x.ctx)
    }

    /// Overwrites an already-evaluated MLX array's buffer by pread()-ing
    /// the given expert's bytes directly from a safetensors file.
    /// Gives full NVMe sequential read throughput (~5 GB/s).
    /// The array MUST already be evaluated before calling this.
    @discardableResult
    public static func preadInto(
        _ dst: MLXArray,
        safetensorsPath: String,
        tensorName: String,
        expertIndex: UInt32
    ) -> Int32 {
        safetensorsPath.withCString { pathPtr in
            tensorName.withCString { namePtr in
                mlx_fast_pread_into(dst.ctx, pathPtr, namePtr, expertIndex)
            }
        }
    }

    /// Like `preadInto`, but writes the expert's bytes into the destination at
    /// byte-offset `dstOffset`. Reads exactly `bytes_per_expert` bytes (the
    /// safetensors entry's per-expert slab size), NOT the whole dst.
    ///
    /// Use when you have a stacked `[N_slots, ..., ...]` MLXArray and want to
    /// populate slot `k` via `dstOffset = k * bytesPerExpert`. Lets a single
    /// `gatherQuantizedMM` call replace a per-expert loop, eliminating both
    /// the per-expert kernel-launch overhead and the `MLX.concatenated` Metal
    /// copy that would otherwise be needed to fuse N independent buffers.
    @discardableResult
    public static func preadIntoOffset(
        _ dst: MLXArray,
        safetensorsPath: String,
        tensorName: String,
        expertIndex: UInt32,
        dstOffset: Int
    ) -> Int32 {
        precondition(dstOffset >= 0, "dstOffset must be non-negative")
        return safetensorsPath.withCString { pathPtr in
            tensorName.withCString { namePtr in
                mlx_fast_pread_into_offset(dst.ctx, pathPtr, namePtr, expertIndex, dstOffset)
            }
        }
    }

    /// Submits an asynchronous background prefetch for a specific expert's weights.
    /// The fetch is handled by a persistent C++ background thread and placed in a unified memory arena.
    public static func pappsPrefetch(
        safetensorsPath: String,
        tensorName: String,
        expertIndex: UInt32
    ) {
        safetensorsPath.withCString { pathPtr in
            tensorName.withCString { namePtr in
                mlx_fast_submit_prefetch(pathPtr, namePtr, expertIndex)
            }
        }
    }

    /// Dynamically toggles the allocation and evaluation of the background SSD 16-worker thread pool.
    public static func setPrefetchEnabled(_ enabled: Bool) {
        mlx_fast_set_prefetch_enabled(enabled)
    }

    /// Convert an array of raw FP8 E4M3 bytes (stored as uint8 by safetensors loader)
    /// to the specified floating point dtype using proper FP8 E4M3 semantics.
    ///
    /// MLX's safetensors loader maps `F8_E4M3` → `uint8` (raw bit patterns).
    /// Use this before applying block-wise scale_inv to dequantize FP8 weights correctly.
    ///
    /// - Parameters:
    ///   - x: uint8 array containing raw FP8 E4M3 bit patterns
    ///   - dtype: target floating-point dtype (e.g. `.bfloat16`, `.float16`, `.float32`)
    ///   - stream: stream or device to evaluate on
    /// - Returns: Array in the requested dtype with correctly converted FP8 values
    public static func fromFp8(
        _ x: MLXArray, dtype: DType = .bfloat16, stream: StreamOrDevice = .default
    ) -> MLXArray {
        precondition(x.dtype == .uint8, "FP8 input must be uint8 bit patterns")
        precondition(dtype == .bfloat16 || dtype == .float16 || dtype == .float32, "Target dtype must be a floating point type")
        var result = mlx_array_new()
        mlx_from_fp8(&result, x.ctx, dtype.cmlxDtype, stream.ctx)
        return MLXArray(result)
    }

    /// Cross entropy loss with class indices as targets.
    ///
    /// - Parameters:
    ///   - logits: The unnormalized logits. The loss is computed over the last axis.
    ///   - targets: Class indices. The shape should match the shape of `logits` with the last axis removed.
    ///     The indices must be in `0 ..< logits.dim(-1)`.
    ///   - stream: stream or device to evaluate on
    public static func crossEntropy(
        logits: MLXArray, targets: MLXArray,
        stream: StreamOrDevice = .default
    ) -> MLXArray {
        var result = mlx_array_new()
        mlx_fast_cross_entropy(
            &result, logits.ctx, targets.ctx, stream.ctx)
        return MLXArray(result)
    }
}

/// Optimized implementation of `NN.RoPE`.
///
/// Used like this:
///
/// ```swift
/// let x: MLXArray
/// let dimensions: Int
/// let traditional: Bool
/// let base: Float
/// let scale: Float
/// let offset: Int
///
/// let shape = x.shape
/// var x = x.reshaped(-1, x.dim(-2), x.dim(-1))
/// x = MLXFast.RoPE(x, dimensions: dimensions, traditional: traditional, base: base, scale: scale, offset: offset)
/// return x.reshaped(shape)
/// ```
///
/// > Note: `MLXNN.RoPE` uses this implementation internally.
public func RoPE(
    _ array: MLXArray, dimensions: Int, traditional: Bool, base: Float?, scale: Float, offset: Int,
    freqs: MLXArray? = nil, stream: StreamOrDevice = .default
) -> MLXArray {
    return MLXFast.RoPE(
        array, dimensions: dimensions, traditional: traditional, base: base, scale: scale,
        offset: offset, freqs: freqs, stream: stream)
}

/// Optimized implementation of `NN.RoPE` with array offset for batched inference.
///
/// > Note: `MLXNN.RoPE` uses this implementation internally.
public func RoPE(
    _ array: MLXArray, dimensions: Int, traditional: Bool, base: Float?, scale: Float,
    offset: MLXArray,
    freqs: MLXArray? = nil, stream: StreamOrDevice = .default
) -> MLXArray {
    return MLXFast.RoPE(
        array, dimensions: dimensions, traditional: traditional, base: base, scale: scale,
        offset: offset, freqs: freqs, stream: stream)
}

/// A fast implementation of multi-head attention: `O = softmax(Q @ K.T, dim=-1) @ V`
///
/// Supports [Multi-Head Attention](https://arxiv.org/abs/1706.03762), [Grouped Query Attention](https://arxiv.org/abs/2305.13245), and [Multi-Query Attention](https://arxiv.org/abs/1911.02150).
///
/// This function will dispatch to an optimized Metal kernel when the query sequence length is 1. It handles other cases with regular MLX operations.
///
/// > Note: The softmax operation is performed in float32 precision regardless of input precision (float16 or float32).
///
/// > Note: For Grouped Query Attention and Multi-Query Attention, the input arrays for `key` and `value` should not be pre-tiled to match the `query` array.
///
/// Specifically this implements:
///
/// ```swift
/// var scores = (queries * self.scale).matmul(keys.transposed(0, 1, 3, 2))
/// if let mask {
///     scores = scores + mask
/// }
///
/// scores = softMax(scores.asType(.float32), axis: -1).asType(scores.dtype)
///
/// return matmul(scores, values).transposed(0, 2, 1, 3)
/// ```
public func scaledDotProductAttention(
    queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float, mask: MLXArray?,
    memoryEfficientThreshold: Int? = nil, stream: StreamOrDevice = .default
) -> MLXArray {
    return MLXFast.scaledDotProductAttention(
        queries: queries, keys: keys, values: values, scale: scale, mask: mask,
        memoryEfficientThreshold: memoryEfficientThreshold, stream: stream)
}

/// Root Mean Square normalization (RMS norm).
///
/// The normalization is with respect to the last axis of the input `x`.
///
/// - Parameters:
///   - x: input array
///   - weight: A multiplicative weight to scale the result by. The `weight` should be one-dimensional
///     with the same size as the last axis of `x`.
///   - eps: A small additive constant for numerical stability
///   - stream: stream or device to evaluate on
public func rmsNorm(_ x: MLXArray, weight: MLXArray, eps: Float, stream: StreamOrDevice = .default)
    -> MLXArray
{
    return MLXFast.rmsNorm(x, weight: weight, eps: eps, stream: stream)
}

/// Layer normalization.
///
/// The normalization is with respect to the last axis of the input `x`.
///
/// - Parameters:
///   - x: input array
///   - weight: A multiplicative weight to scale the result by. The `weight` should be one-dimensional
///     with the same size as the last axis of `x`.  If not given no scaling will occur.
///   - bias: An additive offset to be added to the result. The `bias` should be one-dimensional
///     with the same size as the last axis of `x`.  It not given no offset will occur.
///   - eps: A small additive constant for numerical stability
///   - stream: stream or device to evaluate on
public func layerNorm(
    _ x: MLXArray, weight: MLXArray? = nil, bias: MLXArray? = nil, eps: Float,
    stream: StreamOrDevice = .default
) -> MLXArray {
    return MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps, stream: stream)
}



// Note: crossEntropy() requires MLXFast.crossEntropy() to avoid collision with MLXNN
