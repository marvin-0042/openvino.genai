// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>
#include <openvino/openvino.hpp>

#include "modeling/builder_context.hpp"
#include "modeling/models/gemma4/modeling_gemma4.hpp"
#include "modeling/tests/test_utils.hpp"
#include "modeling/weights/weight_loader.hpp"

namespace test_utils = ov::genai::modeling::tests;

// Tiny dimensions for fast test compilation and execution
static constexpr size_t kBatch = 1;
static constexpr size_t kSeqLen = 3;
static constexpr size_t kVocab = 16;
static constexpr size_t kHidden = 8;
static constexpr size_t kNumHeads = 2;
static constexpr size_t kNumKvHeads = 2;
static constexpr size_t kHeadDim = 4;        // sliding
static constexpr size_t kGlobalHeadDim = 4;  // full (same for test simplicity)
static constexpr size_t kGlobalKvHeads = 1;
static constexpr size_t kIntermediate = 12;
static constexpr size_t kMoeIntermediate = 6;
static constexpr size_t kNumExperts = 4;
static constexpr size_t kTopK = 2;
static constexpr size_t kNumLayers = 2;  // 1 sliding + 1 full

static ov::genai::modeling::models::Gemma4TextConfig make_test_config() {
    ov::genai::modeling::models::Gemma4TextConfig cfg;
    cfg.hidden_size = kHidden;
    cfg.num_attention_heads = kNumHeads;
    cfg.num_key_value_heads = kNumKvHeads;
    cfg.num_global_key_value_heads = kGlobalKvHeads;
    cfg.head_dim = kHeadDim;
    cfg.global_head_dim = kGlobalHeadDim;
    cfg.intermediate_size = kIntermediate;
    cfg.num_hidden_layers = kNumLayers;
    cfg.vocab_size = kVocab;
    cfg.rms_norm_eps = 1e-5f;
    cfg.hidden_act = "gelu_pytorch_tanh";
    cfg.attention_bias = false;
    cfg.tie_word_embeddings = true;
    cfg.sliding_rope_theta = 10000.0f;
    cfg.full_rope_theta = 1000000.0f;
    cfg.full_partial_rotary_factor = 0.5f;  // rotate half of head_dim
    cfg.attention_k_eq_v = true;
    cfg.enable_moe_block = true;
    cfg.num_experts = kNumExperts;
    cfg.top_k_experts = kTopK;
    cfg.moe_intermediate_size = kMoeIntermediate;
    cfg.final_logit_softcapping = 30.0f;
    cfg.sliding_window = 512;
    // Layer 0: sliding, Layer 1: full
    cfg.layer_types = {"sliding_attention", "full_attention"};
    return cfg;
}

static void add_layer_weights(test_utils::DummyWeightSource& weights,
                               size_t layer_idx,
                               const ov::genai::modeling::models::Gemma4TextConfig& cfg) {
    const std::string p = "model.layers[" + std::to_string(layer_idx) + "].";
    const float off = static_cast<float>(layer_idx) * 0.1f;

    const size_t hd = static_cast<size_t>(cfg.layer_head_dim(static_cast<int32_t>(layer_idx)));
    const size_t nkv = static_cast<size_t>(cfg.layer_num_kv_heads(static_cast<int32_t>(layer_idx)));
    const bool is_full = cfg.is_full_attention(static_cast<int32_t>(layer_idx));

    auto make_w = [&](size_t rows, size_t cols) {
        return test_utils::make_tensor(
            test_utils::make_seq(rows * cols, off + 0.001f, 0.001f),
            {rows, cols});
    };
    auto make_norm = [](size_t dim) {
        return test_utils::make_tensor(std::vector<float>(dim, 1.0f), {dim});
    };
    auto make_scalar = [](float val) {
        return test_utils::make_tensor(std::vector<float>{val}, {1});
    };

    // Attention
    weights.add(p + "self_attn.q_proj.weight", make_w(kNumHeads * hd, kHidden));
    weights.add(p + "self_attn.k_proj.weight", make_w(nkv * hd, kHidden));
    if (!is_full || !cfg.attention_k_eq_v) {
        weights.add(p + "self_attn.v_proj.weight", make_w(nkv * hd, kHidden));
    }
    weights.add(p + "self_attn.o_proj.weight", make_w(kHidden, kNumHeads * hd));
    weights.add(p + "self_attn.q_norm.weight", make_norm(hd));
    weights.add(p + "self_attn.k_norm.weight", make_norm(hd));

    // Layer norms (6 for MoE layers)
    weights.add(p + "input_layernorm.weight", make_norm(kHidden));
    weights.add(p + "post_attention_layernorm.weight", make_norm(kHidden));
    weights.add(p + "pre_feedforward_layernorm.weight", make_norm(kHidden));
    weights.add(p + "post_feedforward_layernorm.weight", make_norm(kHidden));

    // Dense MLP
    weights.add(p + "mlp.gate_proj.weight", make_w(kIntermediate, kHidden));
    weights.add(p + "mlp.up_proj.weight", make_w(kIntermediate, kHidden));
    weights.add(p + "mlp.down_proj.weight", make_w(kHidden, kIntermediate));

    // Layer scalar
    weights.add(p + "layer_scalar", make_scalar(1.0f));

    // MoE components
    if (cfg.enable_moe_block) {
        weights.add(p + "post_feedforward_layernorm_1.weight", make_norm(kHidden));
        weights.add(p + "pre_feedforward_layernorm_2.weight", make_norm(kHidden));
        weights.add(p + "post_feedforward_layernorm_2.weight", make_norm(kHidden));

        // Router
        weights.add(p + "router.proj.weight", make_w(kNumExperts, kHidden));
        weights.add(p + "router.scale",
                     test_utils::make_tensor(std::vector<float>(kHidden, 1.0f), {kHidden}));
        weights.add(p + "router.per_expert_scale",
                     test_utils::make_tensor(std::vector<float>(kNumExperts, 1.0f), {kNumExperts}));

        // Experts: gate_up_proj [E, 2*inter, H], down_proj [E, H, inter]
        weights.add(p + "experts.gate_up_proj",
                     test_utils::make_tensor(
                         test_utils::make_seq(kNumExperts * 2 * kMoeIntermediate * kHidden, off + 0.01f, 0.001f),
                         {kNumExperts, 2 * kMoeIntermediate, kHidden}));
        weights.add(p + "experts.down_proj",
                     test_utils::make_tensor(
                         test_utils::make_seq(kNumExperts * kHidden * kMoeIntermediate, off + 0.02f, 0.001f),
                         {kNumExperts, kHidden, kMoeIntermediate}));
    }
}

TEST(Gemma4Dummy, BuildsAndRuns) {
    ov::genai::modeling::BuilderContext ctx;
    auto cfg = make_test_config();

    test_utils::DummyWeightSource weights;
    test_utils::DummyWeightFinalizer finalizer;

    // Global weights
    weights.add("model.embed_tokens.weight",
                test_utils::make_tensor(
                    test_utils::make_seq(kVocab * kHidden, 0.1f, 0.01f),
                    {kVocab, kHidden}));
    weights.add("model.norm.weight",
                test_utils::make_tensor(std::vector<float>(kHidden, 1.0f), {kHidden}));

    // Per-layer weights
    for (size_t i = 0; i < kNumLayers; ++i) {
        add_layer_weights(weights, i, cfg);
    }

    // Build model
    ov::genai::modeling::models::Gemma4ForCausalLM model(ctx, cfg);
    ov::genai::modeling::weights::load_model(model, weights, finalizer);

    // Create inputs
    auto input_ids = ctx.parameter("input_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto attention_mask = ctx.parameter("attention_mask", ov::element::i64, ov::PartialShape{-1, -1});
    auto position_ids = ctx.parameter("position_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto beam_idx = ctx.parameter("beam_idx", ov::element::i32, ov::PartialShape{-1});

    auto logits = model.forward(input_ids, position_ids, beam_idx, attention_mask);
    auto ov_model = ctx.build_model({logits.output()});

    // Compile on CPU for test
    ov::Core core;
    auto compiled = core.compile_model(ov_model, "CPU");
    auto request = compiled.create_infer_request();

    // Set inputs
    ov::Tensor input_ids_t(ov::element::i64, {kBatch, kSeqLen});
    auto* ids = input_ids_t.data<int64_t>();
    ids[0] = 1; ids[1] = 5; ids[2] = 10;

    ov::Tensor attn_mask_t(ov::element::i64, {kBatch, kSeqLen});
    auto* mask = attn_mask_t.data<int64_t>();
    mask[0] = 1; mask[1] = 1; mask[2] = 1;

    ov::Tensor pos_ids_t(ov::element::i64, {kBatch, kSeqLen});
    auto* pos = pos_ids_t.data<int64_t>();
    pos[0] = 0; pos[1] = 1; pos[2] = 2;

    ov::Tensor beam_t(ov::element::i32, {kBatch});
    beam_t.data<int32_t>()[0] = 0;

    request.set_tensor("input_ids", input_ids_t);
    request.set_tensor("attention_mask", attn_mask_t);
    request.set_tensor("position_ids", pos_ids_t);
    request.set_tensor("beam_idx", beam_t);

    // Infer
    request.infer();

    // Verify output shape: [batch, seq_len, vocab]
    auto output = request.get_output_tensor();
    EXPECT_EQ(output.get_shape(), (ov::Shape{kBatch, kSeqLen, kVocab}));

    // Verify no NaN/Inf
    auto* out_data = output.data<float>();
    bool has_nan = false, has_inf = false;
    for (size_t i = 0; i < output.get_size(); ++i) {
        if (std::isnan(out_data[i])) has_nan = true;
        if (std::isinf(out_data[i])) has_inf = true;
    }
    EXPECT_FALSE(has_nan) << "Output contains NaN values";
    EXPECT_FALSE(has_inf) << "Output contains Inf values";
}

TEST(Gemma4Dummy, NoMoE) {
    // Test without MoE to verify the basic transformer path
    ov::genai::modeling::BuilderContext ctx;
    auto cfg = make_test_config();
    cfg.enable_moe_block = false;

    test_utils::DummyWeightSource weights;
    test_utils::DummyWeightFinalizer finalizer;

    weights.add("model.embed_tokens.weight",
                test_utils::make_tensor(
                    test_utils::make_seq(kVocab * kHidden, 0.1f, 0.01f),
                    {kVocab, kHidden}));
    weights.add("model.norm.weight",
                test_utils::make_tensor(std::vector<float>(kHidden, 1.0f), {kHidden}));

    for (size_t i = 0; i < kNumLayers; ++i) {
        add_layer_weights(weights, i, cfg);
    }

    ov::genai::modeling::models::Gemma4ForCausalLM model(ctx, cfg);
    ov::genai::modeling::weights::load_model(model, weights, finalizer);

    auto input_ids = ctx.parameter("input_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto attention_mask = ctx.parameter("attention_mask", ov::element::i64, ov::PartialShape{-1, -1});
    auto position_ids = ctx.parameter("position_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto beam_idx = ctx.parameter("beam_idx", ov::element::i32, ov::PartialShape{-1});

    auto logits = model.forward(input_ids, position_ids, beam_idx, attention_mask);
    auto ov_model = ctx.build_model({logits.output()});

    ov::Core core;
    auto compiled = core.compile_model(ov_model, "CPU");
    auto request = compiled.create_infer_request();

    ov::Tensor input_ids_t(ov::element::i64, {kBatch, kSeqLen});
    auto* ids = input_ids_t.data<int64_t>();
    ids[0] = 0; ids[1] = 3; ids[2] = 7;

    ov::Tensor attn_mask_t(ov::element::i64, {kBatch, kSeqLen});
    std::fill_n(attn_mask_t.data<int64_t>(), kSeqLen, 1);

    ov::Tensor pos_ids_t(ov::element::i64, {kBatch, kSeqLen});
    auto* pos = pos_ids_t.data<int64_t>();
    pos[0] = 0; pos[1] = 1; pos[2] = 2;

    ov::Tensor beam_t(ov::element::i32, {kBatch});
    beam_t.data<int32_t>()[0] = 0;

    request.set_tensor("input_ids", input_ids_t);
    request.set_tensor("attention_mask", attn_mask_t);
    request.set_tensor("position_ids", pos_ids_t);
    request.set_tensor("beam_idx", beam_t);

    request.infer();

    auto output = request.get_output_tensor();
    EXPECT_EQ(output.get_shape(), (ov::Shape{kBatch, kSeqLen, kVocab}));

    auto* out_data = output.data<float>();
    for (size_t i = 0; i < output.get_size(); ++i) {
        EXPECT_FALSE(std::isnan(out_data[i])) << "NaN at index " << i;
        EXPECT_FALSE(std::isinf(out_data[i])) << "Inf at index " << i;
    }
}
