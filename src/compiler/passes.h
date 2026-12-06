// SPDX-License-Identifier: MIT
/// @file
/// Graph transformation passes. Every pass preserves results (up to floating-point tolerance) — tests check this by
/// executing graphs before and after each pass.
#pragma once

#include <ii/function_ref.h>
#include <ii/status.h>

#include "backend/backend.h"
#include "ir/graph.h"

#include <cstddef>
#include <span>

namespace ii::compiler {

/// Removes nodes whose results are not needed by graph outputs or state updates, and unused constants.
/// Returns the number of removed nodes.
std::size_t eliminate_dead_code(ir::Graph& graph);

struct FoldOptions {
    /// Results larger than this many bytes (and larger than the node's constant inputs together) are not folded,
    /// so that folding never inflates a model (e.g. `expand` of a scalar to a huge tensor).
    std::size_t max_result_bytes = std::size_t{1} << 20;
};

/// Evaluates nodes whose inputs are all constants with `evaluator` and replaces their outputs by constants.
/// Random and creation operations are never folded. Returns the number of folded nodes.
Result<std::size_t> fold_constants(ir::Graph& graph, const backend::Backend& evaluator,
                                   const FoldOptions& options = {});

/// Executes one node whose inputs are all constants (with static output shapes) and returns its results.
Result<std::vector<Tensor>> evaluate_node(const ir::Node& node, const backend::Backend& evaluator);

/// Replaces composite nodes for which `predicate` is true by their decompositions, repeatedly (decompositions may
/// produce further composites). Returns the number of decomposed nodes.
Result<std::size_t> decompose(ir::Graph& graph, FunctionRef<bool(const ir::Node&)> predicate);

/// Decomposes a single composite node.
Status decompose_node(ir::Graph& graph, ir::Node& node);

/// Replaces nodes that repeat an earlier node (same operation, inputs and attributes) by that node. Random
/// operations are never merged. Returns the number of removed nodes.
std::size_t eliminate_common_subexpressions(ir::Graph& graph);

/// Rewrites known subgraphs into composite operations that backends implement natively:
///   add(matmul(x, w), bias)  =>  linear(x, w, bias)   (2-D weight, 1-D bias over the output features)
/// Returns the number of rewrites.
Result<std::size_t> fuse_patterns(ir::Graph& graph);

/// Merges a convolution with the elementwise operations applied to its result (an activation, a residual addition,
/// a fused elementwise chain) into `fused_conv`, so that backends can apply them to each output block while it is in
/// cache. Extra inputs of the epilogue must have the shape of the result, one value per channel, or be scalars.
/// Returns the number of fused convolutions.
Result<std::size_t> fuse_conv_epilogue(ir::Graph& graph);

/// Merges the linear products of a transformer layer into `fused_linear` nodes, so that a backend can compute them in
/// fewer passes (decoding runs one kernel per node, and the time of short kernels is mostly their launch):
///   - `linear` nodes of one input (q, k and v; gate and up) become one node with several products;
///   - an rms_norm over the last dimension whose result only feeds them is computed by the node (the norm before
///     the projections);
///   - an elementwise operation (or fused chain) that alone reads all products becomes the node's epilogue (a
///     residual addition after the output projection, silu(gate) * up), when its other inputs have the products'
///     shape, one value per feature or are scalars.
/// Only f32 inputs. The pass runs after planning: `accept(replaced, fused)` decides whether a fusion is kept (the
/// replaced nodes run on one backend that implements the fused node); a rejected node is removed again. Returns the
/// number of fused_linear nodes created.
using LinearFusionAccept = FunctionRef<bool(std::span<ir::Node* const> replaced, ir::Node& fused)>;
Result<std::size_t> fuse_linear(ir::Graph& graph, LinearFusionAccept accept);

/// Merges the writes into KV caches with the operations producing what they write: slice_update(cache,
/// cast(permute(rope(x)))) (each of rope, permute and cast optional, each result read only there) becomes
/// `fused_cache_update`, one kernel instead of up to four. Runs after planning, like fuse_linear (`accept` decides).
/// Returns the number of nodes created.
Result<std::size_t> fuse_cache_updates(ir::Graph& graph, LinearFusionAccept accept);

struct ElementwiseFusionOptions {
    int max_nodes = 24;   ///< operations per fused node
    int max_inputs = 12;  ///< distinct inputs per fused node
};

/// Groups chains of elementwise operations (float and bool tensors of one shape) into `fused_elementwise` nodes, so
/// that backends can evaluate a chain in one pass over memory. Backends without a fused kernel get the chain back
/// through the decomposition of `fused_elementwise`. Returns the number of fused nodes created.
Result<std::size_t> fuse_elementwise(ir::Graph& graph, const ElementwiseFusionOptions& options = {});

}  // namespace ii::compiler
