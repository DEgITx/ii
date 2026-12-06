// SPDX-License-Identifier: MIT
// ii-cuda fused_linear: the products of a transformer layer that share an input. Decoding (few rows of x) runs them in
// one fused matrix-vector kernel per weight type, with the rms norm of x and a residual addition or a gated
// activation folded in (weight_gemv_fused). Longer inputs normalize x first, run every product on the kernels of
// `linear`, and apply the epilogue as a generated elementwise kernel.
#include "backends/cuda/gemm.h"

#include "ops/fused.h"

#include <algorithm>
#include <array>
#include <optional>
#include <vector>

namespace ii::cuda {

namespace {

/// How the epilogue is computed while decoding: by the fused kernel, or as a generated kernel afterwards.
struct EpiloguePlan {
    GemvEpilogue kind = GemvEpilogue::kNone;
    bool generic = false;  ///< the products go to temporaries and the generated kernel computes the result
    int gate = 0;          ///< gated: the product that is the gate (the other one is up)
};

/// Recognizes the epilogues the fused kernel computes itself: add(c0, e0) with e0 of the result's shape, and
/// mul(silu(gate), up) or mul(gelu_tanh(gate), up).
EpiloguePlan plan_epilogue(const ir::Node& node, const ops::FusedLinearLayout& layout, const ir::Graph* program) {
    EpiloguePlan plan;
    if (program == nullptr) {
        return plan;
    }
    plan.generic = true;
    const auto& nodes = program->nodes();
    const auto& inputs = program->inputs();
    auto input_index = [&](const ir::Value* value) {
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i] == value) {
                return static_cast<int>(i);
            }
        }
        return -1;
    };
    if (layout.count == 1 && layout.extras == 1 && nodes.size() == 1 && nodes[0]->op_name() == "add" &&
        node.input(layout.extra(0))->type() == node.output()->type()) {
        const int a = input_index(nodes[0]->input(0));
        const int b = input_index(nodes[0]->input(1));
        if ((a == 0 && b == 1) || (a == 1 && b == 0)) {
            plan.kind = GemvEpilogue::kAdd;
            plan.generic = false;
        }
        return plan;
    }
    if (layout.count == 2 && layout.extras == 0 && nodes.size() == 2 && nodes[1]->op_name() == "mul") {
        const ir::Node& act = *nodes[0];
        const bool silu = act.op_name() == "silu";
        const bool gelu = act.op_name() == "gelu" && act.attrs().get_string("approximate", "none") == "tanh";
        const int gate = input_index(act.input(0));
        if (!(silu || gelu) || gate < 0) {
            return plan;
        }
        const ir::Value* a = nodes[1]->input(0);
        const ir::Value* b = nodes[1]->input(1);
        const ir::Value* other = a == act.output() ? b : (b == act.output() ? a : nullptr);
        const int up = other != nullptr ? input_index(other) : -1;
        if (up >= 0 && up != gate) {
            plan.kind = silu ? GemvEpilogue::kSiluMul : GemvEpilogue::kGeluMul;
            plan.gate = gate;
            plan.generic = false;
        }
    }
    return plan;
}

class FusedLinearKernel final : public Kernel {
public:
    bool can_record() const override { return true; }  // only enqueues work on the stream

    FusedLinearKernel(const CudaDevice& device, ops::FusedLinearLayout layout) : device_(device), layout_(layout) {}

    /// Product i's kernel, its weights' layout (when the fused kernels decode it) and whether long inputs multiply it
    /// on int8 tensor cores (weight_mmq, x quantized once for all such products).
    void add_product(std::unique_ptr<Kernel> kernel, std::optional<WeightType> type, bool mmq) {
        products_.push_back(std::move(kernel));
        types_.push_back(type);
        mmq_.push_back(mmq);
    }

    /// Every product has weights the fused matrix-vector kernel decodes.
    void set_gemv(bool gemv) { gemv_ = gemv; }

    void set_epilogue(const ElementwiseModule* module, EpiloguePlan plan) {
        module_ = module;
        epilogue_ = plan;
    }

    std::size_t workspace_size(std::span<const Shape> inputs, std::span<const Shape> outputs) const override {
        (void)outputs;
        const Geometry g = geometry([&](int i) -> const Shape& { return inputs[static_cast<std::size_t>(i)]; });
        std::size_t size = 0;
        if (layout_.epilogue && (!fused(g) || epilogue_.generic)) {
            for (int i = 0; i < layout_.count; ++i) {
                size += region_bytes(DType::kF32, g.rows * g.n[static_cast<std::size_t>(i)]);
            }
        }
        if (fused(g)) {
            return size;
        }
        if (layout_.norm) {
            size += region_bytes(DType::kF32, g.rows * g.k);
        }
        if (std::find(mmq_.begin(), mmq_.end(), true) != mmq_.end()) {
            std::size_t partial = 0;
            for (int i = 0; i < layout_.count; ++i) {
                partial = std::max(partial, mmq_partial_workspace(g.rows, g.n[static_cast<std::size_t>(i)], g.k));
            }
            size += mmq_workspace(g.rows, g.k) + partial;
        }
        std::size_t sub = 0;
        for (int i = 0; i < layout_.count; ++i) {
            Shape out = inputs[0];
            out[out.rank() - 1] = g.n[static_cast<std::size_t>(i)];
            const std::size_t bias = static_cast<std::size_t>(layout_.bias(i));
            const Shape product_inputs[] = {inputs[0], inputs[static_cast<std::size_t>(layout_.weight(i))],
                                            bias < inputs.size() ? inputs[bias] : Shape()};
            const Shape product_outputs[] = {out};
            sub =
                std::max(sub, products_[static_cast<std::size_t>(i)]->workspace_size(product_inputs, product_outputs));
        }
        return size + sub + kAlign;
    }

    Status run(const KernelContext& context) const override {
        II_TRY(device_.activate());
        const cudaStream_t stream = stream_of(context);
        const Geometry g = geometry([&](int i) -> const Shape& { return context.input(i).shape; });
        if (g.rows == 0) {
            return ok_status();
        }
        std::byte* cursor = context.workspace.data();
        // Products: into the outputs, or into temporaries for a generated epilogue.
        std::array<float*, 16> results{};
        const bool temporaries = layout_.epilogue && (!fused(g) || epilogue_.generic);
        for (int i = 0; i < layout_.count; ++i) {
            if (temporaries) {
                cursor = align_up(cursor);
                results[static_cast<std::size_t>(i)] = reinterpret_cast<float*>(cursor);
                cursor += storage_size(DType::kF32, g.rows * g.n[static_cast<std::size_t>(i)]);
            } else if (!layout_.epilogue) {
                results[static_cast<std::size_t>(i)] = context.output(i).as<float>();
            }
        }
        if (fused(g)) {
            II_TRY(run_fused(context, g, results, stream));
        } else {
            II_TRY(run_products(context, g, results, cursor, stream));
        }
        if (!temporaries) {
            return ok_status();
        }
        std::array<TensorView, 16> inputs;
        Shape product_shape = context.input(0).shape;
        product_shape[product_shape.rank() - 1] = g.n[0];
        for (int i = 0; i < layout_.count; ++i) {
            inputs[static_cast<std::size_t>(i)] =
                TensorView{results[static_cast<std::size_t>(i)], DType::kF32, product_shape};
        }
        for (int j = 0; j < layout_.extras; ++j) {
            inputs[static_cast<std::size_t>(layout_.count + j)] = context.input(layout_.extra(j));
        }
        return launch_elementwise(
            *module_,
            std::span<const TensorView>(inputs.data(), static_cast<std::size_t>(layout_.count + layout_.extras)),
            context.output(0), stream);
    }

private:
    struct Geometry {
        std::int64_t rows = 0;
        std::int64_t k = 0;
        std::array<std::int64_t, 16> n{};
    };

    template <class ShapeOf>
    Geometry geometry(const ShapeOf& shape) const {
        Geometry g;
        const Shape& x = shape(0);
        g.k = x[x.rank() - 1];
        g.rows = 1;
        for (int d = 0; d + 1 < x.rank(); ++d) {
            g.rows *= x[d];
        }
        for (int i = 0; i < layout_.count; ++i) {
            const Shape& w = shape(layout_.weight(i));
            g.n[static_cast<std::size_t>(i)] = layout_.transpose_w ? w[0] : w[1];
        }
        return g;
    }

    /// Few rows with weights the fused matrix-vector kernel decodes.
    bool fused(const Geometry& g) const { return gemv_ && g.rows <= kGemvRows && g.k % 32 == 0; }

    /// The fused kernel: one launch per weight type (at most kGemvMatrices matrices each), or one gated launch.
    Status run_fused(const KernelContext& context, const Geometry& g, const std::array<float*, 16>& results,
                     cudaStream_t stream) const {
        GemvParams base;
        base.x = context.input(0).as<const float>();
        base.rows = static_cast<int>(g.rows);
        base.k = g.k;
        base.norm = layout_.norm;
        if (layout_.norm && context.input(layout_.scale()).present()) {
            base.scale = context.input(layout_.scale()).as<const float>();
        }
        base.epsilon = static_cast<float>(layout_.epsilon);
        auto matrix = [&](int i) {
            GemvMatrix m;
            m.w = context.input(layout_.weight(i)).data;
            const TensorView& bias = context.input(layout_.bias(i));
            m.bias = bias.present() ? bias.as<const float>() : nullptr;
            m.y = results[static_cast<std::size_t>(i)];
            m.n = g.n[static_cast<std::size_t>(i)];
            return m;
        };
        if (!epilogue_.generic &&
            (epilogue_.kind == GemvEpilogue::kSiluMul || epilogue_.kind == GemvEpilogue::kGeluMul)) {
            GemvParams p = base;
            p.count = 2;
            p.matrices[0] = matrix(epilogue_.gate);
            p.matrices[1] = matrix(1 - epilogue_.gate);
            p.epilogue = epilogue_.kind;
            p.out = context.output(0).as<float>();
            return launched(weight_gemv_fused(p, *types_[0], stream), "weight_gemv_fused");
        }
        if (!epilogue_.generic && epilogue_.kind == GemvEpilogue::kAdd) {
            GemvParams p = base;
            p.count = 1;
            p.matrices[0] = matrix(0);
            p.epilogue = GemvEpilogue::kAdd;
            p.residual = context.input(layout_.extra(0)).as<const float>();
            p.out = context.output(0).as<float>();
            return launched(weight_gemv_fused(p, *types_[0], stream), "weight_gemv_fused");
        }
        // Plain products: matrices of one type together.
        std::array<bool, 16> done{};
        for (int i = 0; i < layout_.count; ++i) {
            if (done[static_cast<std::size_t>(i)]) {
                continue;
            }
            GemvParams p = base;
            for (int j = i; j < layout_.count && p.count < kGemvMatrices; ++j) {
                if (!done[static_cast<std::size_t>(j)] &&
                    types_[static_cast<std::size_t>(j)] == types_[static_cast<std::size_t>(i)]) {
                    p.matrices[p.count++] = matrix(j);
                    done[static_cast<std::size_t>(j)] = true;
                }
            }
            II_TRY(launched(weight_gemv_fused(p, *types_[static_cast<std::size_t>(i)], stream), "weight_gemv_fused"));
        }
        return ok_status();
    }

    /// Longer inputs: the norm, then every product on its own kernel.
    Status run_products(const KernelContext& context, const Geometry& g, const std::array<float*, 16>& results,
                        std::byte* cursor, cudaStream_t stream) const {
        TensorView x = context.input(0);
        if (layout_.norm) {
            cursor = align_up(cursor);
            float* normalized = reinterpret_cast<float*>(cursor);
            cursor += storage_size(DType::kF32, g.rows * g.k);
            const TensorView& scale = context.input(layout_.scale());
            II_TRY(launched(normalize(normalized, x.data, scale.present() ? scale.data : nullptr, nullptr, Scalar::kF32,
                                      g.rows, g.k, static_cast<float>(layout_.epsilon), true, stream),
                            "normalize"));
            x.data = normalized;
        }
        // x quantized once for the products on int8 tensor cores.
        std::int8_t* q = nullptr;
        float* scales = nullptr;
        float* sums = nullptr;
        float* partial = nullptr;
        if (std::find(mmq_.begin(), mmq_.end(), true) != mmq_.end() && g.k % 32 == 0) {
            q = reinterpret_cast<std::int8_t*>(align_up(cursor));
            scales = reinterpret_cast<float*>(align_up(reinterpret_cast<std::byte*>(q) + g.rows * g.k));
            sums = scales + g.rows * (g.k / 32);
            cursor = reinterpret_cast<std::byte*>(sums + g.rows * (g.k / 32));
            partial = reinterpret_cast<float*>(align_up(cursor));
            std::size_t bytes = 0;
            for (int i = 0; i < layout_.count; ++i) {
                bytes = std::max(bytes, mmq_partial_workspace(g.rows, g.n[static_cast<std::size_t>(i)], g.k));
            }
            cursor = reinterpret_cast<std::byte*>(partial) + bytes;
            II_TRY(launched(quantize_q8(q, scales, sums, x.as<const float>(), g.rows, g.k, stream), "quantize_q8"));
        }
        cursor = align_up(cursor);
        const std::span<std::byte> sub_workspace(cursor, context.workspace.data() + context.workspace.size());
        for (int i = 0; i < layout_.count; ++i) {
            Shape out_shape = x.shape;
            out_shape[out_shape.rank() - 1] = g.n[static_cast<std::size_t>(i)];
            float* result = results[static_cast<std::size_t>(i)];
            if (result == nullptr) {
                result = context.output(0).as<float>();  // the epilogue is fused: not reached (temporaries)
            }
            if (q != nullptr && mmq_[static_cast<std::size_t>(i)]) {
                const TensorView& bias = context.input(layout_.bias(i));
                II_TRY(launched(weight_mmq(result, g.n[static_cast<std::size_t>(i)], q, scales, sums,
                                           context.input(layout_.weight(i)).data, *types_[static_cast<std::size_t>(i)],
                                           bias.present() ? bias.as<const float>() : nullptr, g.rows,
                                           g.n[static_cast<std::size_t>(i)], g.k, partial, stream),
                                "weight_mmq"));
                continue;
            }
            const TensorView views[] = {x, context.input(layout_.weight(i)), context.input(layout_.bias(i))};
            const TensorView out{result, DType::kF32, out_shape};
            KernelContext sub = context;
            sub.inputs = std::span<const TensorView>(views, 3);
            sub.outputs = std::span<const TensorView>(&out, 1);
            sub.workspace = sub_workspace;
            II_TRY(products_[static_cast<std::size_t>(i)]->run(sub));
        }
        return ok_status();
    }

    const CudaDevice& device_;
    ops::FusedLinearLayout layout_;
    std::vector<std::unique_ptr<Kernel>> products_;
    std::vector<std::optional<WeightType>> types_;
    std::vector<bool> mmq_;
    const ElementwiseModule* module_ = nullptr;
    EpiloguePlan epilogue_;
    bool gemv_ = false;
};

/// The product kernels' view of product i: whether its weights go to the weight product kernel.
bool weight_product(const ir::Node& node, const ops::FusedLinearLayout& layout, int i) {
    return layout.transpose_w && is_weight_dtype(DType::kF32, node.input(layout.weight(i))->dtype());
}

Status check_fused_linear(const ir::Node& node) {
    II_ASSIGN_OR_RETURN(const ops::FusedLinearLayout layout, ops::fused_linear_layout(node.attrs(), node.num_inputs()));
    if (node.input(0)->dtype() != DType::kF32 || node.input(0)->rank() > kMaxRank) {
        return errors::unsupported("'fused_linear' of {} x", to_string(node.input(0)->dtype()));
    }
    if (layout.norm && node.input(layout.scale()) != nullptr && node.input(layout.scale())->dtype() != DType::kF32) {
        return errors::unsupported("'fused_linear' with a {} norm scale",
                                   to_string(node.input(layout.scale())->dtype()));
    }
    for (int i = 0; i < layout.count; ++i) {
        const ir::Value* w = node.input(layout.weight(i));
        const ir::Value* bias = node.input(layout.bias(i));
        if (bias != nullptr && bias->dtype() != DType::kF32) {
            return errors::unsupported("'fused_linear' with a {} bias", to_string(bias->dtype()));
        }
        if (weight_product(node, layout, i)) {
            const Dim& k = w->shape()[1];
            if (is_block_quantized(w->dtype()) && (!k.is_constant() || k.value() % 32 != 0)) {
                return errors::unsupported("block-quantized weights with rows of {} elements", k.to_string());
            }
        } else if (is_block_quantized(w->dtype()) || w->rank() != 2 ||
                   (w->dtype() != DType::kF32 && w->dtype() != DType::kF16 && w->dtype() != DType::kBF16)) {
            return errors::unsupported("'fused_linear' with {} weights", w->type().to_string());
        }
    }
    if (layout.epilogue) {
        if (layout.count + layout.extras > 16) {
            return errors::unsupported("'fused_linear' epilogue with more than 16 inputs");
        }
        II_ASSIGN_OR_RETURN(const ElementwiseModule* module, compile_linear_epilogue(node, nullptr));
        (void)module;
    }
    return ok_status();
}

Result<std::unique_ptr<Kernel>> create_fused_linear(const ir::Node& node, const CudaDevice& device) {
    II_ASSIGN_OR_RETURN(const ops::FusedLinearLayout layout, ops::fused_linear_layout(node.attrs(), node.num_inputs()));
    auto kernel = std::make_unique<FusedLinearKernel>(device, layout);
    bool gemv = layout.count <= 16;
    for (int i = 0; i < layout.count; ++i) {
        const DType weights = node.input(layout.weight(i))->dtype();
        if (weight_product(node, layout, i)) {
            const bool mmq = device.options().mmq && is_block_quantized(weights) &&
                             mmq_supported(*weight_type_of(weights), device.kernel_arch());
            kernel->add_product(make_weight_product_kernel(device, weights), weight_type_of(weights), mmq);
        } else {
            kernel->add_product(make_linear_kernel(device, weights != DType::kF32, layout.transpose_w), std::nullopt,
                                false);
            gemv = false;
        }
    }
    EpiloguePlan plan;
    if (layout.epilogue) {
        II_ASSIGN_OR_RETURN(const std::unique_ptr<ir::Graph> program, ops::parse_linear_epilogue(node));
        plan = plan_epilogue(node, layout, program.get());
        if (plan.kind == GemvEpilogue::kSiluMul || plan.kind == GemvEpilogue::kGeluMul) {
            // Gate and up in one kernel need one weight type.
            if (node.input(layout.weight(0))->dtype() != node.input(layout.weight(1))->dtype()) {
                plan = EpiloguePlan{GemvEpilogue::kNone, true, 0};
            }
        }
        II_ASSIGN_OR_RETURN(const ElementwiseModule* module, compile_linear_epilogue(node, &device));
        kernel->set_epilogue(module, plan);
    }
    kernel->set_gemv(gemv);
    return std::unique_ptr<Kernel>(std::move(kernel));
}

}  // namespace

void register_fused_linear_kernels(CudaBackend& backend) {
    backend.add_kernel(ops::kFusedLinear, create_fused_linear, check_fused_linear);
}

}  // namespace ii::cuda
