// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "continuous_batching/paged_attention_transformations.hpp"

#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"

namespace ov {
namespace genai {
namespace utils {

void apply_paged_attention_transformations(std::shared_ptr<ov::Model> model, bool per_layer_cache_control, bool allow_cache_rotation, bool allow_xattention) {
    const ov::op::util::VariableVector& variables = model->get_variables();
    OPENVINO_ASSERT(!variables.empty(), "Model is supposed to be stateful");

    std::cerr << "[PA Transform] Checking model with " << variables.size() << " variables..." << std::endl;

    // Check for hybrid attention models (e.g., Qwen3-Next with linear attention)
    // These models have non-KV-cache state variables that also use beam_idx,
    // which SDPAToPagedAttention cannot handle properly.
    bool has_linear_attention_states = false;
    for (const auto& var : variables) {
        const auto& name = var->get_info().variable_id;
        // Linear attention uses states like "linear_states.N.conv" or "linear_states.N.recurrent"
        if (name.find("linear_states.") != std::string::npos ||
            name.find(".conv") != std::string::npos ||
            name.find(".recurrent") != std::string::npos) {
            std::cerr << "[PA Transform] Found linear attention state: " << name << std::endl;
            has_linear_attention_states = true;
            break;
        }
    }

    if (has_linear_attention_states) {
        std::cerr << "[PA Transform] REJECTING: hybrid attention model not supported for PA" << std::endl;
        OPENVINO_THROW("PagedAttention transformation is not supported for hybrid attention models "
                       "(models with both SDPA and linear attention layers). "
                       "The model contains linear attention states that use beam_idx for reordering, "
                       "which cannot be handled by SDPAToPagedAttention pass.");
    }

    std::cerr << "[PA Transform] Proceeding with SDPAToPagedAttention pass..." << std::endl;

    // Collect per-layer sliding_window intent from v13::SDPA rt_info, in
    // topological order. The pass below destroys the v13::SDPA nodes, so we
    // capture the intent first and re-apply after.  Modeling code (e.g.
    // Gemma-4 attention) annotates each SDPA with rt_info["sliding_window"]
    // when the layer is a sliding-window attention; SDPAToPagedAttention
    // otherwise only recognizes Phi-3 / GPT-OSS mask patterns and would set
    // the PA's sliding_window input to 0, making PA run full-causal attention
    // on SWA layers (the root cause of Gemma-4 BUG B 2K garbage).
    std::vector<int32_t> per_layer_sliding_window;
    for (const auto& op : model->get_ordered_ops()) {
        if (std::dynamic_pointer_cast<ov::op::v13::ScaledDotProductAttention>(op)) {
            const auto& rt = op->get_rt_info();
            int32_t window = 0;
            auto it = rt.find("sliding_window");
            if (it != rt.end()) {
                window = it->second.as<int32_t>();
            }
            per_layer_sliding_window.push_back(window);
        }
    }
    std::cerr << "[PA Transform] Collected sliding_window intent for "
              << per_layer_sliding_window.size() << " SDPA layers." << std::endl;

    bool use_block_indices_inputs = per_layer_cache_control;
    bool use_score_outputs = per_layer_cache_control;
    ov::pass::SDPAToPagedAttention(use_block_indices_inputs, use_score_outputs, /* allow_score_aggregation = */ true, allow_cache_rotation, allow_xattention).run_on_model(model);

    std::map<std::string, std::shared_ptr<ov::op::v0::Parameter>> key_cache_params, value_cache_params;
    for (const auto& param_ptr : model->get_parameters()) {
        const auto& name = param_ptr->get_friendly_name();
        if (name.find("key_cache.") == 0) {
            key_cache_params[name] = param_ptr;
        } else if (name.find("value_cache.") == 0) {
            value_cache_params[name] = param_ptr;
        }
    }

    OPENVINO_ASSERT(key_cache_params.size() == value_cache_params.size() && key_cache_params.size() > 0,
        "Expected key_cache/value_cache parameters from SDPAToPagedAttention, got key_cache=", 
        key_cache_params.size(), ", value_cache=", value_cache_params.size());

    size_t num_decoder_layers = key_cache_params.size();
    for (size_t idx = 0; idx < num_decoder_layers; idx++) {
        auto k = key_cache_params[std::string("key_cache.") + std::to_string(idx)];
        auto key_shape = k->get_partial_shape();
        size_t num_k_heads = key_shape[1].get_length();
        size_t k_head_size = key_shape[2].get_length();

        auto v = value_cache_params[std::string("value_cache.") + std::to_string(idx)];
        auto value_shape = v->get_partial_shape();
        size_t num_v_heads = value_shape[1].get_length();
        size_t v_head_size = value_shape[2].get_length();

        // reset information in KV cache parameters and set PagedAttention's rt_info
        // allow a plugin to automatically set KV cache precisions
        k->set_element_type(ov::element::dynamic);
        v->set_element_type(ov::element::dynamic);

        // order of dimensions within shapes are not required for plugin during compilation
        k->set_partial_shape(ov::PartialShape::dynamic(4));
        v->set_partial_shape(ov::PartialShape::dynamic(4));

        // set KV cache parameters as rt_info for PagedAttention op, so plugins can apply
        // model compile-time optimizations based on them
        auto pa_op = k->get_output_target_inputs(0).begin()->get_node();
        pa_op->get_rt_info()["num_k_heads"] = num_k_heads;
        pa_op->get_rt_info()["k_head_size"] = k_head_size;
        pa_op->get_rt_info()["num_v_heads"] = num_v_heads;
        pa_op->get_rt_info()["v_head_size"] = v_head_size;
    }

    // Re-apply per-layer sliding_window collected from v13::SDPA rt_info.
    // PagedAttentionExtension input 10 is the sliding_window Constant (i32
    // scalar). SDPAToPagedAttention created it as Constant(0) for every
    // layer. We rewrite it here using the ordered intent captured above.
    // PA nodes in topological order correspond 1:1 with SDPA nodes in
    // original topological order (the pass replaces 1-to-1 per layer).
    {
        std::vector<std::shared_ptr<ov::Node>> pa_nodes_ordered;
        for (const auto& op : model->get_ordered_ops()) {
            if (std::dynamic_pointer_cast<ov::op::PagedAttentionExtension>(op)) {
                pa_nodes_ordered.push_back(op);
            }
        }
        OPENVINO_ASSERT(
            pa_nodes_ordered.size() == per_layer_sliding_window.size(),
            "Mismatch between collected v13::SDPA count (",
            per_layer_sliding_window.size(),
            ") and PagedAttention count after rewrite (",
            pa_nodes_ordered.size(),
            "). SWA sliding_window patch cannot be applied safely.");

        size_t patched = 0;
        for (size_t i = 0; i < pa_nodes_ordered.size(); ++i) {
            const int32_t window = per_layer_sliding_window[i];
            if (window <= 0) continue;  // full-attention layer, leave Constant(0)
            auto& pa = pa_nodes_ordered[i];
            const size_t kSlidingWindowInputIdx = 10;
            OPENVINO_ASSERT(pa->get_input_size() > kSlidingWindowInputIdx,
                            "PagedAttentionExtension has < 11 inputs, cannot patch sliding_window");
            auto new_const = ov::op::v0::Constant::create(
                ov::element::i32, ov::Shape{}, std::vector<int32_t>{window});
            pa->input(kSlidingWindowInputIdx).replace_source_output(new_const->output(0));
            ++patched;
        }
        std::cerr << "[PA Transform] Patched sliding_window on " << patched
                  << " / " << pa_nodes_ordered.size() << " PagedAttention nodes." << std::endl;
    }

    model->validate_nodes_and_infer_types();
}

}  // namespace utils
}  // namespace genai
}  // namespace ov
