// SPDX-License-Identifier: MIT
// ii-cpu fused_linear: the optional rms norm of x, the linear products (the kernels of `linear`), then the optional
// elementwise epilogue over the products, row by row.
#include "backends/cpu/cpu_backend.h"
#include "backends/cpu/kernel_table.h"

#include "ops/fused.h"

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace ii::cpu {

namespace {

constexpr int kMaxEpilogueInputs = 16;

/// Where an extra input of the epilogue is read for each row of products [rows, n].
enum class ExtraKind { kFull, kFeature, kScalar };

class FusedLinearKernel final : public Kernel {
public:
    FusedLinearKernel(const CpuConfig& config, ops::FusedLinearLayout layout) : config_(config), layout_(layout) {}

    Status add_product(std::unique_ptr<Kernel> kernel) {
        products_.push_back(std::move(kernel));
        return ok_status();
    }

    void set_epilogue(CompiledElementwise epilogue, std::vector<ExtraKind> extras) {
        epilogue_ = std::move(epilogue);
        program_ = EwProgram{epilogue_.code.data(), static_cast<int>(epilogue_.code.size()), epilogue_.result,
                             epilogue_.out_elem};
        extra_kinds_ = std::move(extras);
    }

    std::size_t workspace_size(std::span<const Shape> inputs, std::span<const Shape> outputs) const override {
        const Geometry g = geometry([&](int i) -> const Shape& { return inputs[static_cast<std::size_t>(i)]; });
        std::size_t size = region(g.rows * g.k * (layout_.norm ? 1 : 0));
        if (layout_.epilogue) {
            for (int i = 0; i < layout_.count; ++i) {
                size += region(g.rows * g.n[static_cast<std::size_t>(i)]);
            }
        }
        std::size_t sub = 0;
        std::array<Shape, 3> product_inputs;
        std::array<Shape, 1> product_output;
        for (int i = 0; i < layout_.count; ++i) {
            product_shapes(inputs, g, i, product_inputs, product_output);
            sub = std::max(sub, products_[static_cast<std::size_t>(i)]->workspace_size(product_inputs, product_output));
        }
        (void)outputs;
        return size + sub;
    }

    Status run(const KernelContext& context) const override {
        const Geometry g = geometry([&](int i) -> const Shape& { return context.input(i).shape; });
        if (g.rows == 0) {
            return ok_status();
        }
        std::byte* cursor = context.workspace.data();
        TensorView x = context.input(0);
        if (layout_.norm) {
            auto* normalized = reinterpret_cast<float*>(cursor);
            cursor += region(g.rows * g.k);
            const TensorView& scale = context.input(layout_.scale());
            const float* in = x.as<const float>();
            const float* gamma = scale.present() ? scale.as<const float>() : nullptr;
            const KernelTable* table = config_.table;
            const float epsilon = static_cast<float>(layout_.epsilon);
            const std::int64_t k = g.k;
            parallel_range(context, g.rows, static_cast<double>(k) * 3, [&](std::int64_t begin, std::int64_t end) {
                table->rms_norm(in + begin * k, gamma, normalized + begin * k, end - begin, k, epsilon);
            });
            x.data = normalized;
        }
        // Products: into the outputs, or into the workspace when an epilogue combines them.
        std::array<float*, 16> results{};
        for (int i = 0; i < layout_.count; ++i) {
            const std::int64_t n = g.n[static_cast<std::size_t>(i)];
            if (layout_.epilogue) {
                results[static_cast<std::size_t>(i)] = reinterpret_cast<float*>(cursor);
                cursor += region(g.rows * n);
            } else {
                results[static_cast<std::size_t>(i)] = context.output(i).as<float>();
            }
        }
        const std::span<std::byte> sub_workspace(cursor, context.workspace.data() + context.workspace.size());
        for (int i = 0; i < layout_.count; ++i) {
            const std::int64_t n = g.n[static_cast<std::size_t>(i)];
            Shape out_shape = x.shape;
            out_shape[out_shape.rank() - 1] = n;
            const TensorView views[] = {x, context.input(layout_.weight(i)), context.input(layout_.bias(i))};
            const TensorView out{results[static_cast<std::size_t>(i)], DType::kF32, out_shape};
            KernelContext sub = context;
            sub.inputs = std::span<const TensorView>(views, 3);
            sub.outputs = std::span<const TensorView>(&out, 1);
            sub.workspace = sub_workspace;
            II_TRY(products_[static_cast<std::size_t>(i)]->run(sub));
        }
        if (!layout_.epilogue) {
            return ok_status();
        }
        const std::int64_t n = g.n[0];
        float* y = context.output(0).as<float>();
        const KernelTable* table = config_.table;
        parallel_range(context, g.rows, static_cast<double>(n) * static_cast<double>(epilogue_.code.size() + 1),
                       [&](std::int64_t begin, std::int64_t end) {
                           EwInput ins[kMaxEpilogueInputs];
                           for (std::int64_t row = begin; row < end; ++row) {
                               for (int i = 0; i < layout_.count; ++i) {
                                   ins[i] = EwInput{results[static_cast<std::size_t>(i)] + row * n, Elem::kF32, false};
                               }
                               for (int j = 0; j < layout_.extras; ++j) {
                                   const TensorView& extra = context.input(layout_.extra(j));
                                   const Elem elem = epilogue_.input_elems[static_cast<std::size_t>(layout_.count) +
                                                                           static_cast<std::size_t>(j)];
                                   const std::int64_t size = elem == Elem::kF32 ? 4 : elem == Elem::kBool ? 1 : 2;
                                   const auto* base = static_cast<const std::uint8_t*>(extra.data);
                                   switch (extra_kinds_[static_cast<std::size_t>(j)]) {
                                   case ExtraKind::kFull:
                                       ins[layout_.count + j] = EwInput{base + row * n * size, elem, false};
                                       break;
                                   case ExtraKind::kFeature:
                                       ins[layout_.count + j] = EwInput{base, elem, false};
                                       break;
                                   case ExtraKind::kScalar:
                                       ins[layout_.count + j] = EwInput{base, elem, true};
                                       break;
                                   }
                               }
                               table->ew_run(program_, ins, y + row * n, n);
                           }
                       });
        return ok_status();
    }

private:
    struct Geometry {
        std::int64_t rows = 0;
        std::int64_t k = 0;
        std::array<std::int64_t, 16> n{};
    };

    static std::size_t region(std::int64_t floats) { return static_cast<std::size_t>((floats * 4 + 63) / 64 * 64); }

    /// Rows of x, its features and the products' features; `shape(i)` is the shape of input i.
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

    void product_shapes(std::span<const Shape> inputs, const Geometry& g, int i, std::array<Shape, 3>& in,
                        std::array<Shape, 1>& out) const {
        in[0] = inputs[0];
        in[1] = inputs[static_cast<std::size_t>(layout_.weight(i))];
        const std::size_t bias = static_cast<std::size_t>(layout_.bias(i));
        in[2] = bias < inputs.size() ? inputs[bias] : Shape();
        out[0] = inputs[0];
        out[0][out[0].rank() - 1] = g.n[static_cast<std::size_t>(i)];
    }

    CpuConfig config_;
    ops::FusedLinearLayout layout_;
    std::vector<std::unique_ptr<Kernel>> products_;
    CompiledElementwise epilogue_;
    EwProgram program_{};
    std::vector<ExtraKind> extra_kinds_;
};

/// A graph holding one `linear` node for product i of a fused_linear node: x (an input of the node's x type),
/// the weight and the bias (constants stay constants, sharing their data, so that the kernel can prepack them).
struct ProductGraph {
    std::unique_ptr<ir::Graph> graph;
    ir::Node* linear = nullptr;
};

Result<ProductGraph> product_graph(const ir::Node& node, const ops::FusedLinearLayout& layout, int i) {
    ProductGraph result;
    result.graph = std::make_unique<ir::Graph>();
    ir::Graph& graph = *result.graph;
    auto operand = [&](const ir::Value* value, const char* name) -> ir::Value* {
        if (value == nullptr) {
            return nullptr;
        }
        if (value->kind() == ir::ValueKind::kConstant) {
            return graph.add_constant(value->data(), name);
        }
        return graph.add_input(name, value->type());
    };
    std::vector<ir::Value*> inputs = {graph.add_input("x", node.input(0)->type()),
                                      operand(node.input(layout.weight(i)), "w")};
    if (ir::Value* bias = operand(node.input(layout.bias(i)), "bias")) {
        inputs.push_back(bias);
    }
    Attributes attrs;
    attrs.set("transpose_w", layout.transpose_w);
    // The product's type: x's dtype and shape with the weight's output features.
    Dims shape = node.input(0)->shape();
    const Dims& w = node.input(layout.weight(i))->shape();
    shape.back() = layout.transpose_w ? w[0] : w[1];
    const std::vector<ir::TensorType> types = {ir::TensorType{node.input(0)->dtype(), std::move(shape)}};
    result.linear = graph.create_node(ir::builtin_op("linear"), std::move(inputs), std::move(attrs), types);
    return result;
}

Status check_fused_linear(const ir::Node& node) {
    II_ASSIGN_OR_RETURN(const ops::FusedLinearLayout layout, ops::fused_linear_layout(node.attrs(), node.num_inputs()));
    if (node.input(0)->dtype() != DType::kF32 || layout.count > 16) {
        return errors::unsupported("'fused_linear' of {} x", to_string(node.input(0)->dtype()));
    }
    for (int i = 0; i < layout.count; ++i) {
        II_ASSIGN_OR_RETURN(const ProductGraph product, product_graph(node, layout, i));
        II_TRY(check_linear_node(*product.linear));
    }
    if (layout.epilogue) {
        if (layout.count + layout.extras > kMaxEpilogueInputs || node.output()->dtype() != DType::kF32) {
            return errors::unsupported("'fused_linear' epilogue with {} inputs", layout.count + layout.extras);
        }
        II_ASSIGN_OR_RETURN(const std::unique_ptr<ir::Graph> program, ops::parse_linear_epilogue(node));
        II_ASSIGN_OR_RETURN(const CompiledElementwise compiled, compile_elementwise_graph(*program));
        (void)compiled;
    }
    return ok_status();
}

Result<std::unique_ptr<Kernel>> create_fused_linear(const ir::Node& node, const CpuConfig& config) {
    II_ASSIGN_OR_RETURN(const ops::FusedLinearLayout layout, ops::fused_linear_layout(node.attrs(), node.num_inputs()));
    auto kernel = std::make_unique<FusedLinearKernel>(config, layout);
    for (int i = 0; i < layout.count; ++i) {
        II_ASSIGN_OR_RETURN(const ProductGraph product, product_graph(node, layout, i));
        II_ASSIGN_OR_RETURN(std::unique_ptr<Kernel> sub, create_linear_node(*product.linear, config));
        II_TRY(kernel->add_product(std::move(sub)));
    }
    if (layout.epilogue) {
        II_ASSIGN_OR_RETURN(const std::unique_ptr<ir::Graph> program, ops::parse_linear_epilogue(node));
        II_ASSIGN_OR_RETURN(CompiledElementwise compiled, compile_elementwise_graph(*program));
        const Dims& shape = node.output()->shape();
        std::vector<ExtraKind> kinds;
        for (int j = 0; j < layout.extras; ++j) {
            const Dims& extra = node.input(layout.extra(j))->shape();
            kinds.push_back(extra == shape ? ExtraKind::kFull
                                           : (extra.empty() ? ExtraKind::kScalar : ExtraKind::kFeature));
        }
        kernel->set_epilogue(std::move(compiled), std::move(kinds));
    }
    return std::unique_ptr<Kernel>(std::move(kernel));
}

}  // namespace

void register_fused_linear_kernels(CpuBackend& backend) {
    backend.add_kernel(ops::kFusedLinear, create_fused_linear, check_fused_linear);
}

}  // namespace ii::cpu
