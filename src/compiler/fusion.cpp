// SPDX-License-Identifier: MIT
// Graph optimizations that merge nodes: common subexpression elimination, pattern fusion and elementwise fusion.
#include "compiler/passes.h"

#include "ir/builder.h"
#include "ir/op_schema.h"
#include "ops/fused.h"

#include <algorithm>
#include <format>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ii::compiler {

// ---------------------------------------------------------------------------------------------------------------------
// Common subexpression elimination

std::size_t eliminate_common_subexpressions(ir::Graph& graph) {
    // Nodes are visited in topological order, so the inputs of a node are already canonical when it is looked up.
    std::multimap<std::pair<const ir::OpSchema*, std::vector<const ir::Value*>>, ir::Node*> seen;
    std::vector<ir::Node*> duplicates;
    for (const auto& node : graph.nodes()) {
        if (node->op().has_flag(ir::kOpRandom)) {
            continue;  // every random node draws its own numbers
        }
        std::pair<const ir::OpSchema*, std::vector<const ir::Value*>> key{&node->op(), {}};
        for (const ir::Value* input : node->inputs()) {
            key.second.push_back(input);
        }
        ir::Node* original = nullptr;
        const auto [first, last] = seen.equal_range(key);
        for (auto it = first; it != last; ++it) {
            if (it->second->attrs() == node->attrs() && it->second->num_outputs() == node->num_outputs()) {
                original = it->second;
                break;
            }
        }
        if (original == nullptr) {
            seen.emplace(std::move(key), node.get());
            continue;
        }
        for (int i = 0; i < node->num_outputs(); ++i) {
            graph.replace_all_uses(node->output(i), original->output(i));
        }
        duplicates.push_back(node.get());
    }
    graph.erase_nodes(duplicates);
    return duplicates.size();
}

// ---------------------------------------------------------------------------------------------------------------------
// Pattern fusion

namespace {

bool single_use(const ir::Graph& graph, const ir::Value* value) {
    return value->uses().size() == 1 && !graph.is_graph_result(value);
}

/// add(matmul(x, w), bias) with a 2-D weight and a 1-D bias over the output features => linear(x, w, bias).
Result<bool> try_fuse_linear(ir::Graph& graph, ir::Node& add) {
    for (int side = 0; side < 2; ++side) {
        ir::Value* product = add.input(side);
        ir::Value* bias = add.input(1 - side);
        ir::Node* matmul = product->producer();
        if (matmul == nullptr || matmul->op_name() != "matmul" || !single_use(graph, product)) {
            continue;
        }
        ir::Value* x = matmul->input(0);
        ir::Value* w = matmul->input(1);
        if (matmul->attrs().get_bool("transpose_a") || w->rank() != 2 || !is_float(x->dtype()) ||
            is_block_quantized(w->dtype()) || bias->rank() != 1 || bias->dtype() != product->dtype() ||
            product->rank() == 0 || !(bias->shape()[0] == product->shape().back()) ||
            !(add.output()->type() == product->type())) {
            continue;
        }
        ir::Builder builder(graph);
        builder.set_insertion_point(&add);
        Attributes attrs;
        attrs.set("transpose_w", matmul->attrs().get_bool("transpose_b"));
        II_ASSIGN_OR_RETURN(ir::Node * linear, builder.create_node("linear", {x, w, bias}, std::move(attrs)));
        if (!(linear->output()->type() == add.output()->type())) {
            ir::Node* doomed[] = {linear};
            graph.erase_nodes(doomed);
            continue;
        }
        if (!add.output()->name().empty()) {
            linear->output()->set_name(add.output()->name());
        }
        graph.replace_all_uses(add.output(), linear->output());
        ir::Node* doomed[] = {&add, matmul};
        graph.erase_nodes(doomed);
        return true;
    }
    return false;
}

}  // namespace

Result<std::size_t> fuse_patterns(ir::Graph& graph) {
    std::size_t fused = 0;
    std::vector<ir::Node*> adds;
    for (const auto& node : graph.nodes()) {
        if (node->op_name() == "add") {
            adds.push_back(node.get());
        }
    }
    for (ir::Node* add : adds) {
        II_ASSIGN_OR_RETURN(const bool changed, try_fuse_linear(graph, *add));
        fused += changed ? 1 : 0;
    }
    return fused;
}

// ---------------------------------------------------------------------------------------------------------------------
// Elementwise fusion

namespace {

bool fusable_dtype(DType dtype) {
    return dtype == DType::kF32 || dtype == DType::kF16 || dtype == DType::kBF16 || dtype == DType::kBool;
}

bool fusable(const ir::Node& node) {
    const ir::OpSchema& op = node.op();
    if (!op.has_flag(ir::kOpElementwise) || op.has_flag(ir::kOpInternal) || op.has_flag(ir::kOpRandom) ||
        node.num_outputs() != 1 || !fusable_dtype(node.output()->dtype())) {
        return false;
    }
    for (const ir::Value* input : node.inputs()) {
        if (input == nullptr || !fusable_dtype(input->dtype())) {
            return false;
        }
    }
    return true;
}

}  // namespace

Result<std::size_t> fuse_elementwise(ir::Graph& graph, const ElementwiseFusionOptions& options) {
    std::unordered_map<const ir::Node*, int> order;
    std::vector<ir::Node*> nodes;
    for (const auto& node : graph.nodes()) {
        order.emplace(node.get(), static_cast<int>(nodes.size()));
        nodes.push_back(node.get());
    }
    std::unordered_set<const ir::Node*> assigned;
    std::size_t created = 0;
    const ir::OpSchema& fused_op = ir::builtin_op(ops::kFusedElementwise);

    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        ir::Node* root = *it;
        if (assigned.contains(root) || !fusable(*root)) {
            continue;
        }
        // Grow the group backwards through producers whose results are used only inside the group and have the
        // group's shape (no broadcasting inside the group, so nothing is recomputed).
        std::vector<ir::Node*> group = {root};
        std::unordered_set<const ir::Node*> members = {root};
        const Dims& shape = root->output()->shape();
        auto external_inputs = [&] {
            std::vector<ir::Value*> inputs;
            for (const ir::Node* member : group) {
                for (ir::Value* value : member->inputs()) {
                    if (!members.contains(value->producer()) &&
                        std::find(inputs.begin(), inputs.end(), value) == inputs.end()) {
                        inputs.push_back(value);
                    }
                }
            }
            return inputs;
        };
        for (bool grew = true; grew && static_cast<int>(group.size()) < options.max_nodes;) {
            grew = false;
            for (std::size_t g = 0; g < group.size() && !grew; ++g) {
                for (ir::Value* value : group[g]->inputs()) {
                    ir::Node* producer = value->producer();
                    if (producer == nullptr || members.contains(producer) || assigned.contains(producer) ||
                        !fusable(*producer) || graph.is_graph_result(value) || !(value->shape() == shape)) {
                        continue;
                    }
                    bool all_inside = true;
                    for (const ir::Use& use : value->uses()) {
                        all_inside = all_inside && members.contains(use.node);
                    }
                    if (!all_inside) {
                        continue;
                    }
                    members.insert(producer);
                    group.push_back(producer);
                    if (static_cast<int>(external_inputs().size()) > options.max_inputs) {
                        members.erase(producer);
                        group.pop_back();
                        continue;
                    }
                    grew = true;
                    break;
                }
            }
        }
        if (group.size() < 2) {
            continue;
        }
        std::sort(group.begin(), group.end(),
                  [&](const ir::Node* a, const ir::Node* b) { return order.at(a) < order.at(b); });
        const std::vector<ir::Value*> inputs = external_inputs();

        // The program: a standalone graph with one input per external value.
        ir::Graph program;
        program.set_name("fused");
        std::unordered_map<const ir::Value*, ir::Value*> mapping;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            mapping.emplace(inputs[i], program.add_input(std::format("x{}", i), inputs[i]->type()));
        }
        for (const ir::Node* member : group) {
            std::vector<ir::Value*> member_inputs;
            for (const ir::Value* value : member->inputs()) {
                member_inputs.push_back(mapping.at(value));
            }
            const ir::TensorType type = member->output()->type();
            ir::Node* copy = program.create_node(member->op(), std::move(member_inputs), member->attrs(),
                                                 std::span<const ir::TensorType>(&type, 1));
            mapping.emplace(member->output(), copy->output());
        }
        program.add_output("y", mapping.at(root->output()));

        Attributes attrs;
        attrs.set("program", program.to_text(ir::PrintOptions{-1}));
        attrs.set("dtype", root->output()->dtype());
        const ir::TensorType type = root->output()->type();
        ir::Node* fused =
            graph.create_node(fused_op, inputs, std::move(attrs), std::span<const ir::TensorType>(&type, 1), root);
        if (!root->output()->name().empty()) {
            fused->output()->set_name(root->output()->name());
        }
        if (!root->name().empty()) {
            fused->set_name(root->name());
        }
        graph.replace_all_uses(root->output(), fused->output());
        for (const ir::Node* member : group) {
            assigned.insert(member);
        }
        graph.erase_nodes(group);
        ++created;
    }
    return created;
}

// ---------------------------------------------------------------------------------------------------------------------
// Convolution epilogues

namespace {

/// True when `extra` can be read per output row of a convolution result of `shape` ([N, C, spatial...]): the same
/// shape, one value per channel, or a scalar (after numpy alignment, with batch broadcasting allowed).
bool epilogue_operand(const Dims& shape, const Dims& extra) {
    if (extra.size() > shape.size()) {
        return false;
    }
    const std::size_t offset = shape.size() - extra.size();
    // Per pixel: every spatial dimension present and equal (contiguous pixels); per row: all spatial dimensions 1.
    bool spatial_full = true;
    bool spatial_one = true;
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        const bool present = axis >= offset;
        const Dim e = present ? extra[axis - offset] : Dim(1);
        if (!(e == Dim(1)) && !(e == shape[axis])) {
            return false;
        }
        if (axis >= 2) {
            spatial_full = spatial_full && present && e == shape[axis];
            spatial_one = spatial_one && e == Dim(1);
        }
    }
    return spatial_full || spatial_one;
}

Result<bool> try_fuse_conv(ir::Graph& graph, ir::Node& conv) {
    ir::Value* result = conv.output();
    if (!single_use(graph, result) || result->dtype() != DType::kF32) {
        return false;
    }
    ir::Node* user = result->uses().front().node;
    const bool chain = user->op_name() == ops::kFusedElementwise;
    const ir::OpSchema& op = user->op();
    if (!chain && (!op.has_flag(ir::kOpElementwise) || op.has_flag(ir::kOpInternal) || op.has_flag(ir::kOpRandom) ||
                   user->num_outputs() != 1)) {
        return false;
    }
    if (!(user->output()->shape() == result->shape()) || user->output()->dtype() != DType::kF32) {
        return false;
    }
    std::vector<ir::Value*> extras;
    for (ir::Value* input : user->inputs()) {
        if (input == nullptr) {
            return false;
        }
        if (input != result && std::find(extras.begin(), extras.end(), input) == extras.end()) {
            if (!epilogue_operand(result->shape(), input->shape())) {
                return false;
            }
            extras.push_back(input);
        }
    }

    // The epilogue program: input 0 is the convolution result, then the extra inputs.
    ir::Graph program;
    program.set_name("epilogue");
    std::unordered_map<const ir::Value*, ir::Value*> mapping;
    ir::Value* c = program.add_input("c", result->type());
    for (std::size_t i = 0; i < extras.size(); ++i) {
        mapping.emplace(extras[i], program.add_input(std::format("e{}", i), extras[i]->type()));
    }
    ir::Value* program_result = nullptr;
    if (chain) {
        II_ASSIGN_OR_RETURN(const std::unique_ptr<ir::Graph> body, ops::parse_fused_program(*user));
        std::unordered_map<const ir::Value*, ir::Value*> inner;
        for (int i = 0; i < user->num_inputs(); ++i) {
            const ir::Value* outer = user->input(i);
            inner.emplace(body->inputs()[static_cast<std::size_t>(i)], outer == result ? c : mapping.at(outer));
        }
        for (const auto& node : body->nodes()) {
            std::vector<ir::Value*> inputs;
            for (const ir::Value* value : node->inputs()) {
                inputs.push_back(inner.at(value));
            }
            const ir::TensorType type = node->output()->type();
            ir::Node* copy = program.create_node(node->op(), std::move(inputs), node->attrs(),
                                                 std::span<const ir::TensorType>(&type, 1));
            inner.emplace(node->output(), copy->output());
        }
        program_result = inner.at(body->outputs()[0].value);
    } else {
        std::vector<ir::Value*> inputs;
        for (const ir::Value* value : user->inputs()) {
            inputs.push_back(value == result ? c : mapping.at(value));
        }
        const ir::TensorType type = user->output()->type();
        program_result =
            program
                .create_node(user->op(), std::move(inputs), user->attrs(), std::span<const ir::TensorType>(&type, 1))
                ->output();
    }
    program.add_output("y", program_result);

    Attributes attrs = conv.attrs();
    attrs.set("program", program.to_text(ir::PrintOptions{-1}));
    attrs.set("dtype", DType::kF32);
    std::vector<ir::Value*> inputs = {conv.input(0), conv.input(1), conv.input(2)};
    inputs.insert(inputs.end(), extras.begin(), extras.end());
    ir::Builder builder(graph);
    builder.set_insertion_point(user);
    II_ASSIGN_OR_RETURN(ir::Node * fused, builder.create_node(ops::kFusedConv, std::move(inputs), std::move(attrs)));
    if (!(fused->output()->type() == user->output()->type())) {
        ir::Node* doomed[] = {fused};
        graph.erase_nodes(doomed);
        return false;
    }
    fused->set_name(conv.name());
    if (!user->output()->name().empty()) {
        fused->output()->set_name(user->output()->name());
    }
    graph.replace_all_uses(user->output(), fused->output());
    ir::Node* doomed[] = {user, &conv};
    graph.erase_nodes(doomed);
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Linear products

namespace {

bool f32_linear(const ir::Node& node) {
    return node.op_name() == "linear" && node.input(0)->dtype() == DType::kF32 && node.output()->dtype() == DType::kF32;
}

/// True when the value is a constant, a graph input or a state, or is produced before position `limit` (nodes
/// created by the pass itself have no position: not available).
bool available_before(const ir::Value* value, const std::unordered_map<const ir::Node*, int>& order, int limit) {
    if (value == nullptr || value->producer() == nullptr) {
        return true;
    }
    const auto it = order.find(value->producer());
    return it != order.end() && it->second < limit;
}

/// An extra input of a linear epilogue: the products' shape, one value per feature, or a scalar.
bool linear_epilogue_operand(const Dims& shape, const Dims& extra) {
    return extra == shape || extra.empty() || (extra.size() == 1 && !shape.empty() && extra[0] == shape.back());
}

/// The elementwise node that alone reads all `products` (each of them only there), with the products' shape and an
/// f32 result, or nullptr.
ir::Node* linear_epilogue_user(const ir::Graph& graph, const std::vector<ir::Value*>& products) {
    ir::Node* user = nullptr;
    for (const ir::Value* product : products) {
        if (graph.is_graph_result(product) || product->uses().empty() ||
            !(product->shape() == products.front()->shape())) {
            return nullptr;
        }
        for (const ir::Use& use : product->uses()) {
            if (user != nullptr && use.node != user) {
                return nullptr;
            }
            user = use.node;
        }
    }
    const ir::OpSchema& op = user->op();
    const bool chain = user->op_name() == ops::kFusedElementwise;
    if ((!chain && (!op.has_flag(ir::kOpElementwise) || op.has_flag(ir::kOpInternal) || op.has_flag(ir::kOpRandom))) ||
        user->num_outputs() != 1 || user->output()->dtype() != DType::kF32 ||
        !(user->output()->shape() == products.front()->shape())) {
        return nullptr;
    }
    for (const ir::Value* input : user->inputs()) {
        if (input == nullptr) {
            return nullptr;
        }
        if (std::find(products.begin(), products.end(), input) == products.end() &&
            !linear_epilogue_operand(products.front()->shape(), input->shape())) {
            return nullptr;
        }
    }
    return user;
}

/// The epilogue program of `user`: inputs c_0 ... (the products), then the extra inputs (`extras`, filled here).
Result<std::string> linear_epilogue_program(const ir::Node& user, const std::vector<ir::Value*>& products,
                                            std::vector<ir::Value*>& extras) {
    for (ir::Value* input : user.inputs()) {
        if (std::find(products.begin(), products.end(), input) == products.end() &&
            std::find(extras.begin(), extras.end(), input) == extras.end()) {
            extras.push_back(input);
        }
    }
    ir::Graph program;
    program.set_name("epilogue");
    std::unordered_map<const ir::Value*, ir::Value*> mapping;
    for (std::size_t i = 0; i < products.size(); ++i) {
        mapping.emplace(products[i], program.add_input(std::format("c{}", i), products[i]->type()));
    }
    for (std::size_t j = 0; j < extras.size(); ++j) {
        mapping.emplace(extras[j], program.add_input(std::format("e{}", j), extras[j]->type()));
    }
    ir::Value* result = nullptr;
    if (user.op_name() == ops::kFusedElementwise) {
        II_ASSIGN_OR_RETURN(const std::unique_ptr<ir::Graph> body, ops::parse_fused_program(user));
        std::unordered_map<const ir::Value*, ir::Value*> inner;
        for (int i = 0; i < user.num_inputs(); ++i) {
            inner.emplace(body->inputs()[static_cast<std::size_t>(i)], mapping.at(user.input(i)));
        }
        for (const auto& node : body->nodes()) {
            std::vector<ir::Value*> inputs;
            for (const ir::Value* value : node->inputs()) {
                inputs.push_back(inner.at(value));
            }
            const ir::TensorType type = node->output()->type();
            ir::Node* copy = program.create_node(node->op(), std::move(inputs), node->attrs(),
                                                 std::span<const ir::TensorType>(&type, 1));
            inner.emplace(node->output(), copy->output());
        }
        result = inner.at(body->outputs()[0].value);
    } else {
        std::vector<ir::Value*> inputs;
        for (const ir::Value* value : user.inputs()) {
            inputs.push_back(mapping.at(value));
        }
        const ir::TensorType type = user.output()->type();
        result =
            program.create_node(user.op(), std::move(inputs), user.attrs(), std::span<const ir::TensorType>(&type, 1))
                ->output();
    }
    program.add_output("y", result);
    return program.to_text(ir::PrintOptions{-1});
}

}  // namespace

Result<std::size_t> fuse_linear(ir::Graph& graph, LinearFusionAccept accept) {
    std::unordered_map<const ir::Node*, int> order;
    for (const auto& node : graph.nodes()) {
        order.emplace(node.get(), static_cast<int>(order.size()));
    }
    // Groups of f32 linear nodes reading one input with one weight layout, in graph order.
    std::vector<std::vector<ir::Node*>> groups;
    {
        std::map<std::pair<const ir::Value*, bool>, std::size_t> index;
        for (const auto& node : graph.nodes()) {
            if (!f32_linear(*node)) {
                continue;
            }
            const auto key =
                std::make_pair(static_cast<const ir::Value*>(node->input(0)), node->attrs().get_bool("transpose_w"));
            const auto [it, inserted] = index.emplace(key, groups.size());
            if (inserted) {
                groups.emplace_back();
            }
            groups[it->second].push_back(node.get());
        }
    }
    std::size_t created = 0;
    for (std::vector<ir::Node*>& members : groups) {
        // The node goes where the first product was: every operand must be available there (weights and biases are
        // normally constants). Members whose operands come later stay apart.
        const int first = order.at(members.front());
        std::erase_if(members, [&](const ir::Node* member) {
            for (int i = 1; i < member->num_inputs(); ++i) {
                if (!available_before(member->input(i), order, first)) {
                    return true;
                }
            }
            return false;
        });
        if (members.size() > 16) {
            members.resize(16);
        }
        if (members.empty()) {
            continue;
        }
        ir::Value* x = members.front()->input(0);
        std::vector<ir::Value*> products;
        for (ir::Node* member : members) {
            products.push_back(member->output());
        }

        // The norm before the products: rms_norm over the last dimension whose result only they read.
        ir::Node* norm = nullptr;
        if (ir::Node* producer = x->producer();
            producer != nullptr && producer->op_name() == "rms_norm" && !graph.is_graph_result(x) && x->rank() >= 1) {
            const std::int64_t axis = producer->attrs().get_int("axis", -1);
            bool only_members = true;
            for (const ir::Use& use : x->uses()) {
                only_members = only_members && std::find(members.begin(), members.end(), use.node) != members.end();
            }
            if ((axis == -1 || axis == x->rank() - 1) && only_members && x->uses().size() == members.size() &&
                producer->input(0)->dtype() == DType::kF32) {
                norm = producer;
            }
        }
        ir::Node* user = linear_epilogue_user(graph, products);
        if (members.size() < 2 && norm == nullptr && user == nullptr) {
            continue;
        }

        Attributes attrs;
        attrs.set("count", static_cast<std::int64_t>(members.size()));
        attrs.set("transpose_w", members.front()->attrs().get_bool("transpose_w"));
        attrs.set("dtype", DType::kF32);
        std::vector<ir::Value*> inputs = {norm != nullptr ? norm->input(0) : x};
        if (norm != nullptr) {
            attrs.set("norm", std::string("rms"));
            attrs.set("epsilon", norm->attrs().get_float("epsilon", 1e-6));
            inputs.push_back(norm->input(1));
        }
        for (ir::Node* member : members) {
            inputs.push_back(member->input(1));
            inputs.push_back(member->input(2));
        }
        std::vector<ir::Value*> extras;
        if (user != nullptr) {
            II_ASSIGN_OR_RETURN(std::string program, linear_epilogue_program(*user, products, extras));
            attrs.set("program", std::move(program));
            inputs.insert(inputs.end(), extras.begin(), extras.end());
        }
        // With an epilogue the node replaces the epilogue's node (its extra inputs may come after the products);
        // without one it goes where the first product was.
        ir::Node* position = user != nullptr ? user : members.front();
        std::vector<ir::TensorType> types;
        types.reserve(products.size());
        if (user != nullptr) {
            types.push_back(user->output()->type());
        } else {
            for (const ir::Value* product : products) {
                types.push_back(product->type());
            }
        }
        II_TRY(ir::canonicalize_attributes(ir::builtin_op(ops::kFusedLinear), attrs));
        ir::Node* fused =
            graph.create_node(ir::builtin_op(ops::kFusedLinear), std::move(inputs), std::move(attrs), types, position);
        fused->set_name(members.front()->name());
        std::vector<ir::Node*> doomed(members.begin(), members.end());
        if (user != nullptr) {
            doomed.push_back(user);
        }
        if (norm != nullptr) {
            doomed.push_back(norm);
        }
        if (!accept(doomed, *fused)) {
            ir::Node* unused[] = {fused};
            graph.erase_nodes(unused);
            continue;
        }
        if (user != nullptr) {
            if (!user->output()->name().empty()) {
                fused->output()->set_name(user->output()->name());
            }
            graph.replace_all_uses(user->output(), fused->output());
        } else {
            for (std::size_t i = 0; i < products.size(); ++i) {
                if (!products[i]->name().empty()) {
                    fused->output(static_cast<int>(i))->set_name(products[i]->name());
                }
                graph.replace_all_uses(products[i], fused->output(static_cast<int>(i)));
            }
        }
        // Erased nodes leave `order`: a node created later at one of their addresses must have no position.
        for (const ir::Node* node : doomed) {
            order.erase(node);
        }
        graph.erase_nodes(doomed);
        ++created;
    }
    return created;
}

Result<std::size_t> fuse_cache_updates(ir::Graph& graph, LinearFusionAccept accept) {
    std::vector<ir::Node*> writes;
    for (const auto& node : graph.nodes()) {
        if (node->op_name() == "slice_update" && is_float(node->input(0)->dtype())) {
            writes.push_back(node.get());
        }
    }
    std::size_t created = 0;
    for (ir::Node* write : writes) {
        // The producers of the update, from the last: cast, permute, rope (each optional, each read only here).
        ir::Value* x = write->input(1);
        auto single_producer = [&](const ir::Value* value, std::string_view op) -> ir::Node* {
            ir::Node* producer = value->producer();
            return producer != nullptr && producer->op_name() == op && single_use(graph, value) ? producer : nullptr;
        };
        std::vector<ir::Node*> replaced;
        ir::Node* cast = single_producer(x, "cast");
        if (cast != nullptr && is_float(cast->input(0)->dtype())) {
            replaced.push_back(cast);
            x = cast->input(0);
        }
        ir::Node* permute = single_producer(x, "permute");
        if (permute != nullptr) {
            replaced.push_back(permute);
            x = permute->input(0);
        }
        ir::Node* rope = single_producer(x, "rope");
        if (rope != nullptr) {
            replaced.push_back(rope);
            x = rope->input(0);
        }
        if (replaced.empty() || !is_float(x->dtype())) {
            continue;
        }
        Attributes attrs;
        attrs.set("axis", write->attrs().get_int("axis"));
        if (permute != nullptr) {
            attrs.set("perm", permute->attrs().get_ints("perm"));
        }
        std::vector<ir::Value*> inputs = {write->input(0), x, write->input(2)};
        if (rope != nullptr) {
            attrs.set("rope", true);
            attrs.set("interleaved", rope->attrs().get_bool("interleaved"));
            inputs.push_back(rope->input(1));
            inputs.push_back(rope->input(2));
        }
        II_TRY(ir::canonicalize_attributes(ir::builtin_op(ops::kFusedCacheUpdate), attrs));
        const ir::TensorType type = write->output()->type();
        ir::Node* fused = graph.create_node(ir::builtin_op(ops::kFusedCacheUpdate), std::move(inputs), std::move(attrs),
                                            std::span<const ir::TensorType>(&type, 1), write);
        fused->set_name(write->name());
        replaced.push_back(write);
        if (!accept(replaced, *fused)) {
            ir::Node* unused[] = {fused};
            graph.erase_nodes(unused);
            continue;
        }
        if (!write->output()->name().empty()) {
            fused->output()->set_name(write->output()->name());
        }
        graph.replace_all_uses(write->output(), fused->output());
        graph.erase_nodes(replaced);
        ++created;
    }
    return created;
}

Result<std::size_t> fuse_conv_epilogue(ir::Graph& graph) {
    std::vector<ir::Node*> convs;
    for (const auto& node : graph.nodes()) {
        if (node->op_name() == "conv") {
            convs.push_back(node.get());
        }
    }
    std::size_t fused = 0;
    for (ir::Node* conv : convs) {
        II_ASSIGN_OR_RETURN(const bool changed, try_fuse_conv(graph, *conv));
        fused += changed ? 1 : 0;
    }
    return fused;
}

}  // namespace ii::compiler
