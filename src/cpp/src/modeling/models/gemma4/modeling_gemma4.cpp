// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "modeling/models/gemma4/modeling_gemma4.hpp"

#include <cmath>
#include <string>
#include <vector>

#include <openvino/opsets/opset13.hpp>

#include "modeling/ops/kv_cache.hpp"
#include "modeling/ops/llm.hpp"
#include "modeling/ops/nn.hpp"
#include "modeling/ops/ops.hpp"
#include "modeling/ops/shape.hpp"
#include "modeling/ops/tensor_ops.hpp"
#include "modeling/weights/weight_loader.hpp"

namespace ov {
namespace genai {
namespace modeling {
namespace models {

namespace {
class InMemoryWeightSource : public weights::WeightSource {
public:
    void add(const std::string& name, ov::Tensor tensor) { tensors_[name] = std::move(tensor); }
    std::vector<std::string> keys() const override {
        std::vector<std::string> k;
        for (const auto& p : tensors_) k.push_back(p.first);
        return k;
    }
    bool has(const std::string& name) const override { return tensors_.count(name) > 0; }
    const ov::Tensor& get_tensor(const std::string& name) const override {
        return tensors_.at(name);
    }
private:
    std::unordered_map<std::string, ov::Tensor> tensors_;
};
}  // namespace

// ===========================================================================
// Gemma4RMSNorm
// ===========================================================================

Gemma4RMSNorm::Gemma4RMSNorm(BuilderContext& ctx, const std::string& name,
                               float eps, Module* parent, bool with_scale)
    : Module(name, ctx, parent), eps_(eps), with_scale_(with_scale) {
    if (with_scale_) {
        weight_param_ = &register_parameter("weight");
    }
}

Tensor Gemma4RMSNorm::forward(const Tensor& x) const {
    if (with_scale_) {
        // Ensure weight dtype matches input to avoid bf16 * f32 mismatch
        auto w = weight().to(x.dtype());
        return ops::rms(x, w, eps_);
    }
    // No-scale variant: just normalize without weight
    auto x_f32 = x.to(ov::element::f32);
    auto mean_sq = ops::reduce_mean(x_f32 * x_f32, -1, true);
    auto eps_t = Tensor(ops::const_scalar(x.context(), eps_), x.context());
    auto rsqrt = (mean_sq + eps_t).rsqrt();
    auto normed = x_f32 * rsqrt;
    return normed.to(x.dtype());
}

// ===========================================================================
// Gemma4Attention
// ===========================================================================

Gemma4Attention::Gemma4Attention(BuilderContext& ctx, const std::string& name,
                                   const Gemma4TextConfig& cfg, int32_t layer_idx,
                                   Module* parent)
    : Module(name, ctx, parent),
      num_heads_(cfg.num_attention_heads),
      num_kv_heads_(cfg.layer_num_kv_heads(layer_idx)),
      head_dim_(cfg.layer_head_dim(layer_idx)),
      hidden_size_(cfg.hidden_size),
      rotary_ndims_(cfg.layer_rotary_ndims(layer_idx)),
      sliding_window_(cfg.is_full_attention(layer_idx) ? 0 : cfg.sliding_window),
      is_full_attention_(cfg.is_full_attention(layer_idx)),
      k_eq_v_(is_full_attention_ && cfg.attention_k_eq_v),
      q_norm_(ctx, "q_norm", cfg.rms_norm_eps, this, true),
      k_norm_(ctx, "k_norm", cfg.rms_norm_eps, this, true),
      v_norm_eps_(cfg.rms_norm_eps) {
    q_proj_param_ = &register_parameter("q_proj.weight");
    k_proj_param_ = &register_parameter("k_proj.weight");
    if (!k_eq_v_) {
        v_proj_param_ = &register_parameter("v_proj.weight");
    }
    o_proj_param_ = &register_parameter("o_proj.weight");
}

Tensor Gemma4Attention::forward(const Tensor& hidden_states,
                                 const Tensor& beam_idx,
                                 const Tensor& rope_cos,
                                 const Tensor& rope_sin,
                                 const Tensor& attention_mask) const {
    auto* ctx_ptr = hidden_states.context();
    auto* policy = &ctx().op_policy();

    // 1. Projections
    auto q = ops::linear(hidden_states, q_proj_weight());
    auto k = ops::linear(hidden_states, k_proj_weight());

    // 2. Reshape to heads: [B, S, num_heads * head_dim] -> [B, num_heads, S, head_dim]
    auto q_heads = q.reshape({0, 0, num_heads_, head_dim_}).permute({0, 2, 1, 3});
    auto k_heads = k.reshape({0, 0, num_kv_heads_, head_dim_}).permute({0, 2, 1, 3});

    // 3. Per-head Q/K norms (learned scale)
    q_heads = q_norm_.forward(q_heads);
    k_heads = k_norm_.forward(k_heads);

    // 4. Apply RoPE (with partial rotary for full-attention layers)
    auto q_rot = ops::llm::apply_rope(q_heads, rope_cos, rope_sin,
                                       rotary_ndims_, policy, head_dim_);
    auto k_rot = ops::llm::apply_rope(k_heads, rope_cos, rope_sin,
                                       rotary_ndims_, policy, head_dim_);

    // 5. V projection (or reuse K for K=V sharing)
    Tensor v_heads;
    if (k_eq_v_) {
        // V = K (before RoPE was applied, use the normed k_heads before rope)
        // Actually K=V means V reuses the k_proj output, then applies v_norm
        // Re-read: in HF code, when k_eq_v, value_states = key_states (the projected k)
        // v_norm is applied to it. But key_states already went through k_norm + rope.
        // Let's re-examine: HF does k_proj -> reshape -> k_norm -> rope -> cache
        // For v: value_states = key_states (after k_proj, before k_norm)
        // Then v_norm(value_states). Let me re-check...
        // Actually: key_states = k_proj(x); if v_proj is None: value_states = key_states
        // Then: key_states = k_norm(key_states); key_states = apply_rope(key_states)
        //        value_states = v_norm(value_states)
        // So V uses k_proj output BEFORE k_norm and BEFORE rope.
        // We need the pre-norm, pre-rope k.
        auto v_pre = k.reshape({0, 0, num_kv_heads_, head_dim_}).permute({0, 2, 1, 3});
        // v_norm: no weight, just normalize
        auto v_f32 = v_pre.to(ov::element::f32);
        auto v_mean_sq = ops::reduce_mean(v_f32 * v_f32, -1, true);
        auto eps_t = Tensor(ops::const_scalar(ctx_ptr, v_norm_eps_), ctx_ptr);
        auto v_rsqrt = (v_mean_sq + eps_t).rsqrt();
        v_heads = (v_f32 * v_rsqrt).to(v_pre.dtype());
    } else {
        auto v = ops::linear(hidden_states, v_proj_weight());
        auto v_pre = v.reshape({0, 0, num_kv_heads_, head_dim_}).permute({0, 2, 1, 3});
        // v_norm: no weight, just normalize
        auto v_f32 = v_pre.to(ov::element::f32);
        auto v_mean_sq = ops::reduce_mean(v_f32 * v_f32, -1, true);
        auto eps_t = Tensor(ops::const_scalar(ctx_ptr, v_norm_eps_), ctx_ptr);
        auto v_rsqrt = (v_mean_sq + eps_t).rsqrt();
        v_heads = (v_f32 * v_rsqrt).to(v_pre.dtype());
    }

    // 6. KV cache
    const std::string cache_prefix = full_path().empty() ? name() : full_path();
    auto cached = ops::append_kv_cache(k_rot, v_heads, beam_idx,
                                        num_kv_heads_, head_dim_, cache_prefix, ctx());

    // 7. GQA expansion
    auto k_expanded = ops::llm::repeat_kv(cached.first, num_heads_, num_kv_heads_, head_dim_);
    auto v_expanded = ops::llm::repeat_kv(cached.second, num_heads_, num_kv_heads_, head_dim_);

    // 8. Attention mask + SDPA (scaling = 1.0, not 1/sqrt(d))
    auto mask = ops::llm::build_kv_causal_mask_with_attention(q_rot, k_expanded, attention_mask);

    // Apply sliding window: mask out positions beyond the window
    if (sliding_window_ > 0) {
        // mask is [B, 1, q_len, kv_len] additive mask (0=attend, -65504=mask)
        // For sliding window: also mask where (kv_pos < q_pos - window + 1)
        // Build row indices [0..q_len-1] and col indices [0..kv_len-1]
        // In KV-cache mode: q_pos = kv_len - q_len + i, so the condition becomes
        // col < kv_len - q_len + row - window + 1
        // This is equivalent to: col - row < kv_len - q_len - window + 1
        // Simplify: we add -65504 where the standard causal mask already handles
        // "future" masking; we additionally mask "too-old" positions.
        // The causal mask from build_kv_causal_mask_with_attention already handles
        // the upper triangle. We need to add lower-left masking for the sliding window.
        // shape::dim returns [1]-shaped gather output; squeeze to scalar for Range
        auto q_len_s = Tensor(shape::dim(q_rot, 2), ctx_ptr).squeeze(0);      // scalar
        auto kv_len_s = Tensor(shape::dim(k_expanded, 2), ctx_ptr).squeeze(0); // scalar

        // Build position index tensors
        auto kv_range = ops::range(kv_len_s, int64_t(0), int64_t(1), ov::element::i64);  // [kv_len]
        auto q_range = ops::range(q_len_s, int64_t(0), int64_t(1), ov::element::i64);    // [q_len]

        // q_pos in global KV-cache terms: kv_len - q_len + q_local_idx
        auto kv_minus_q = kv_len_s - q_len_s;
        auto q_global = q_range + kv_minus_q;  // [q_len]

        // lower_bound = q_global - (window - 1)
        auto window_const = Tensor(ops::const_scalar(ctx_ptr, static_cast<int64_t>(sliding_window_ - 1)), ctx_ptr);
        auto lower_bound = q_global - window_const;  // [q_len]

        // Broadcast: kv_range[kv] >= lower_bound[q]
        auto kv_4d = kv_range.reshape({1, 1, 1, -1});   // [1, 1, 1, kv_len]
        auto lb_4d = lower_bound.reshape({1, 1, -1, 1}); // [1, 1, q_len, 1]
        auto in_window = ops::greater_equal(kv_4d, lb_4d);  // [1, 1, q_len, kv_len]

        // Additive mask: 0 where in window, -65504 where outside
        auto neg_inf = Tensor(ops::const_scalar(ctx_ptr, -65504.0f), ctx_ptr);
        auto zero_f = Tensor(ops::const_scalar(ctx_ptr, 0.0f), ctx_ptr);
        auto swa_mask = ops::where(in_window, zero_f, neg_inf);

        mask = mask + swa_mask.to(mask.dtype());
    }

    auto attn_out = ops::llm::sdpa(q_rot, k_expanded, v_expanded,
                                    1.0f, 3, &mask, false, policy);

    // 9. Merge heads and output projection
    const int64_t attn_out_dim = static_cast<int64_t>(num_heads_) * head_dim_;
    auto merged = attn_out.permute({0, 2, 1, 3}).reshape({0, 0, attn_out_dim});
    return ops::linear(merged, o_proj_weight());
}

// ===========================================================================
// Gemma4MLP
// ===========================================================================

Gemma4MLP::Gemma4MLP(BuilderContext& ctx, const std::string& name,
                       const Gemma4TextConfig& cfg, Module* parent)
    : Module(name, ctx, parent) {
    gate_proj_param_ = &register_parameter("gate_proj.weight");
    up_proj_param_ = &register_parameter("up_proj.weight");
    down_proj_param_ = &register_parameter("down_proj.weight");
}

Tensor Gemma4MLP::forward(const Tensor& x) const {
    auto gate = ops::linear(x, gate_proj_weight());
    auto up = ops::linear(x, up_proj_weight());
    auto gated = ops::nn::gelu(gate, true) * up;  // gelu_pytorch_tanh
    return ops::linear(gated, down_proj_weight());
}

// ===========================================================================
// Gemma4Router
// ===========================================================================

Gemma4Router::Gemma4Router(BuilderContext& ctx, const std::string& name,
                             const Gemma4TextConfig& cfg, Module* parent)
    : Module(name, ctx, parent),
      hidden_size_(cfg.hidden_size),
      num_experts_(cfg.num_experts),
      top_k_(cfg.top_k_experts),
      rms_norm_eps_(cfg.rms_norm_eps),
      scalar_root_size_(1.0f / std::sqrt(static_cast<float>(cfg.hidden_size))) {
    proj_param_ = &register_parameter("proj.weight");
    scale_param_ = &register_parameter("scale");
    per_expert_scale_param_ = &register_parameter("per_expert_scale");
}

std::pair<Tensor, Tensor> Gemma4Router::forward(const Tensor& hidden_states) const {
    auto* op_ctx = hidden_states.context();

    // 1. RMSNorm without scale
    auto x_f32 = hidden_states.to(ov::element::f32);
    auto mean_sq = ops::reduce_mean(x_f32 * x_f32, -1, true);
    auto eps_t = Tensor(ops::const_scalar(op_ctx, rms_norm_eps_), op_ctx);
    auto normed = x_f32 * (mean_sq + eps_t).rsqrt();

    // 2. Apply learned scale * scalar_root_size
    auto root_size_t = Tensor(ops::const_scalar(op_ctx, scalar_root_size_), op_ctx);
    normed = normed * scale().to(ov::element::f32) * root_size_t;

    // 3. Project to expert logits
    auto logits = ops::linear(normed, proj_weight().to(ov::element::f32));  // [T, E]

    // 4. Softmax over all experts
    auto scores = logits.softmax(1);  // [T, E]

    // 5. TopK
    auto k_node = ops::const_scalar(op_ctx, static_cast<int64_t>(top_k_));
    auto topk = std::make_shared<ov::op::v11::TopK>(
        scores.output(), k_node, -1,
        ov::op::v11::TopK::Mode::MAX,
        ov::op::v11::TopK::SortType::SORT_VALUES,
        ov::element::i64);
    Tensor topk_vals(topk->output(0), op_ctx);   // [T, K]
    Tensor topk_idx(topk->output(1), op_ctx);     // [T, K]

    // 6. Renormalize top-k weights
    auto sum_axis = ops::const_vec(op_ctx, std::vector<int64_t>{-1});
    auto topk_sum = std::make_shared<ov::op::v1::ReduceSum>(
        topk_vals.output(), sum_axis, true);
    Tensor topk_sum_t(topk_sum, op_ctx);
    topk_vals = topk_vals / topk_sum_t;

    // 7. Apply per_expert_scale[topk_idx]
    auto expert_scales = ops::gather(per_expert_scale().to(ov::element::f32), topk_idx, 0);
    topk_vals = topk_vals * expert_scales;

    return {topk_vals, topk_idx};
}

// ===========================================================================
// Gemma4Experts — batched matmul fallback (all experts)
// ===========================================================================

Gemma4Experts::Gemma4Experts(BuilderContext& ctx, const std::string& name,
                               const Gemma4TextConfig& cfg, Module* parent)
    : Module(name, ctx, parent),
      hidden_size_(cfg.hidden_size),
      moe_intermediate_size_(cfg.moe_intermediate_size),
      num_experts_(cfg.num_experts),
      top_k_(cfg.top_k_experts) {
    // Register both fused 3D format (original HF) and per-expert 2D format (unfused).
    // The weight loader will bind whichever format exists in the safetensors.
    // Per-expert 2D weights enable GPU INT4 FullyConnected fusion (~6GB vs 45GB bf16).

    // Fused format: experts.gate_up_proj [E, 2*inter, H], experts.down_proj [E, H, inter]
    gate_up_proj_param_ = &register_parameter("gate_up_proj");
    down_proj_param_ = &register_parameter("down_proj");

    // Per-expert format: experts.{i}.gate_proj.weight [inter, H], etc.
    for (int32_t e = 0; e < num_experts_; ++e) {
        std::string ep = std::to_string(e);
        gate_params_.push_back(&register_parameter(ep + ".gate_proj.weight"));
        up_params_.push_back(&register_parameter(ep + ".up_proj.weight"));
        down_params_.push_back(&register_parameter(ep + ".down_proj.weight"));
    }
}

Tensor Gemma4Experts::forward(const Tensor& hidden_states,
                                const Tensor& topk_indices,
                                const Tensor& topk_weights) const {
    auto* op_ctx = hidden_states.context();

    // Build [T, E] sparse routing matrix from topk
    auto flat_shape_node = std::make_shared<ov::op::v3::ShapeOf>(hidden_states.output(), ov::element::i64);
    auto t_idx = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto gather_axis_0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto t_dim_node = std::make_shared<ov::op::v8::Gather>(flat_shape_node, t_idx, gather_axis_0);
    auto e_dim_node = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1},
                                                     {static_cast<int64_t>(num_experts_)});
    auto target_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{t_dim_node->output(0), e_dim_node->output(0)}, 0);
    auto zero_scalar = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
    auto zeros_node = std::make_shared<ov::op::v3::Broadcast>(zero_scalar, target_shape);
    Tensor zeros(zeros_node->output(0), op_ctx);

    auto scatter_axis_node = ops::const_scalar(op_ctx, static_cast<int64_t>(1));
    auto scatter = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        zeros.output(), topk_indices.output(), topk_weights.output(), scatter_axis_node);
    Tensor routing(scatter, op_ctx);  // [T, E]

    // Check which format is loaded (per-expert 2D or fused 3D)
    bool use_per_expert = gate_params_[0]->is_bound();

    if (use_per_expert) {
        // Per-expert 2D format: each expert uses ops::linear (GPU INT4 FC fusion)
        // Accumulate weighted expert outputs
        Tensor result;
        for (int32_t e = 0; e < num_experts_; ++e) {
            size_t eu = static_cast<size_t>(e);
            // Extract routing weight for this expert: routing[:, e] -> [T, 1]
            auto w_e = ops::slice(routing, static_cast<int64_t>(e),
                                  static_cast<int64_t>(e + 1), int64_t(1), int64_t(1));

            // Expert MLP: gate + up -> gelu -> down
            auto gate = ops::linear(hidden_states, gate_params_[eu]->value());
            auto up = ops::linear(hidden_states, up_params_[eu]->value());
            auto act = ops::nn::gelu(gate, true) * up;
            auto down = ops::linear(act, down_params_[eu]->value());

            // Weight by routing
            auto weighted = down * w_e.to(down.dtype());

            if (e == 0) {
                result = weighted;
            } else {
                result = result + weighted;
            }
        }
        return result;
    }

    // Fused 3D format: batched matmul over all experts
    auto perm = ops::const_vec(op_ctx, std::vector<int64_t>{1, 0});
    auto routing_t = Tensor(std::make_shared<ov::op::v1::Transpose>(routing.output(), perm), op_ctx);
    auto routing_3d = routing_t.unsqueeze(-1);

    auto flat_3d = hidden_states.unsqueeze(0);
    auto tiled = ops::tensor::tile(flat_3d, {static_cast<int64_t>(num_experts_), 1, 1});

    auto gate_up_w = gate_up_proj_param_->value();
    auto down_w = down_proj_param_->value();
    auto tiled_cast = tiled.to(gate_up_w.dtype());

    auto gate_up_bmm = ops::matmul(tiled_cast, gate_up_w, false, true);
    auto gate_bmm = ops::slice(gate_up_bmm, int64_t(0),
                                static_cast<int64_t>(moe_intermediate_size_), int64_t(1), int64_t(2));
    auto up_bmm = ops::slice(gate_up_bmm, static_cast<int64_t>(moe_intermediate_size_),
                              static_cast<int64_t>(2 * moe_intermediate_size_), int64_t(1), int64_t(2));
    auto activated = ops::nn::gelu(gate_bmm, true) * up_bmm;
    auto down_bmm = ops::matmul(activated, down_w, false, true);

    auto weighted = down_bmm * routing_3d.to(down_bmm.dtype());
    auto reduce_axis = ops::const_vec(op_ctx, std::vector<int64_t>{0});
    auto reduced = std::make_shared<ov::op::v1::ReduceSum>(weighted.output(), reduce_axis, false);
    return Tensor(reduced, op_ctx);
}

// ===========================================================================
// Gemma4DecoderLayer
// ===========================================================================

Gemma4DecoderLayer::Gemma4DecoderLayer(BuilderContext& ctx, const std::string& name,
                                         const Gemma4TextConfig& cfg, int32_t layer_idx,
                                         Module* parent)
    : Module(name, ctx, parent),
      enable_moe_block_(cfg.enable_moe_block),
      hidden_size_(cfg.hidden_size),
      self_attn_(ctx, "self_attn", cfg, layer_idx, this),
      input_layernorm_(ctx, "input_layernorm", cfg.rms_norm_eps, this),
      post_attention_layernorm_(ctx, "post_attention_layernorm", cfg.rms_norm_eps, this),
      pre_feedforward_layernorm_(ctx, "pre_feedforward_layernorm", cfg.rms_norm_eps, this),
      mlp_(ctx, "mlp", cfg, this),
      post_feedforward_layernorm_(ctx, "post_feedforward_layernorm", cfg.rms_norm_eps, this) {
    // Layer scalar
    layer_scalar_param_ = &register_parameter("layer_scalar");

    // MoE components
    if (enable_moe_block_) {
        post_feedforward_layernorm_1_ = std::make_unique<Gemma4RMSNorm>(
            ctx, "post_feedforward_layernorm_1", cfg.rms_norm_eps, this);
        router_ = std::make_unique<Gemma4Router>(ctx, "router", cfg, this);
        pre_feedforward_layernorm_2_ = std::make_unique<Gemma4RMSNorm>(
            ctx, "pre_feedforward_layernorm_2", cfg.rms_norm_eps, this);
        experts_ = std::make_unique<Gemma4Experts>(ctx, "experts", cfg, this);
        post_feedforward_layernorm_2_ = std::make_unique<Gemma4RMSNorm>(
            ctx, "post_feedforward_layernorm_2", cfg.rms_norm_eps, this);
    }
}

Tensor Gemma4DecoderLayer::forward(const Tensor& hidden_states,
                                     const Tensor& beam_idx,
                                     const Tensor& rope_cos,
                                     const Tensor& rope_sin,
                                     const Tensor& attention_mask) const {
    // Use consistent dtype throughout — match input hidden_states
    auto target_dtype = hidden_states.dtype();

    // ===== ATTENTION BLOCK =====
    auto residual = hidden_states;
    auto normed = input_layernorm_.forward(hidden_states);
    auto attn_out = self_attn_.forward(normed, beam_idx, rope_cos, rope_sin, attention_mask);
    auto post_attn = post_attention_layernorm_.forward(attn_out);
    auto after_attn = residual + post_attn.to(target_dtype);

    // ===== FEEDFORWARD BLOCK =====
    residual = after_attn;
    auto ff_normed = pre_feedforward_layernorm_.forward(after_attn);
    auto mlp_out = mlp_.forward(ff_normed);

    Tensor ff_out;
    if (enable_moe_block_) {
        // Branch 1: dense MLP with post-norm
        auto dense_normed = post_feedforward_layernorm_1_->forward(mlp_out);

        // Branch 2: MoE (input is residual, not MLP output)
        auto flat_residual = residual.reshape({-1, static_cast<int64_t>(hidden_size_)});
        auto [topk_weights, topk_indices] = router_->forward(flat_residual);
        auto moe_input = pre_feedforward_layernorm_2_->forward(flat_residual);
        auto moe_out = experts_->forward(moe_input, topk_indices, topk_weights);
        // Reshape back to [B, S, H]
        auto residual_shape = std::make_shared<ov::op::v3::ShapeOf>(residual.output(), ov::element::i64);
        moe_out = Tensor(std::make_shared<ov::op::v1::Reshape>(
            moe_out.output(), residual_shape->output(0), false), moe_out.context());
        auto moe_normed = post_feedforward_layernorm_2_->forward(moe_out);

        // Ensure matching dtypes before addition
        ff_out = dense_normed.to(target_dtype) + moe_normed.to(target_dtype);
    } else {
        ff_out = mlp_out;
    }

    auto post_ff = post_feedforward_layernorm_.forward(ff_out);
    auto after_ff = residual + post_ff.to(target_dtype);

    // Layer scalar
    auto scalar = layer_scalar().to(target_dtype);
    return after_ff * scalar;
}

// ===========================================================================
// Gemma4Model
// ===========================================================================

Gemma4Model::Gemma4Model(BuilderContext& ctx, const Gemma4TextConfig& cfg, Module* parent)
    : Module("model", ctx, parent),
      cfg_(cfg),
      embed_tokens_(ctx, "embed_tokens", this),
      norm_(ctx, "norm", cfg.rms_norm_eps, this),
      embed_scale_(std::sqrt(static_cast<float>(cfg.hidden_size))) {
    layers_.reserve(cfg.num_hidden_layers);
    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.emplace_back(ctx, "layers[" + std::to_string(i) + "]", cfg, i, this);
    }
}

Tensor Gemma4Model::forward(const Tensor& input_ids, const Tensor& position_ids,
                              const Tensor& beam_idx, const Tensor& attention_mask) {
    auto* policy = &ctx().op_policy();

    // Embed + scale by sqrt(hidden_size)
    auto hidden_states = embed_tokens_.forward(input_ids);
    auto scale_t = Tensor(ops::const_scalar(hidden_states.context(), embed_scale_),
                           hidden_states.context()).to(hidden_states.dtype());
    hidden_states = hidden_states * scale_t;

    // Process each layer
    for (int32_t i = 0; i < static_cast<int32_t>(layers_.size()); ++i) {
        // Compute RoPE for this layer's specific config
        auto head_dim_i = cfg_.layer_head_dim(i);
        auto rotary_ndims_i = cfg_.layer_rotary_ndims(i);
        auto rope_theta_i = cfg_.layer_rope_theta(i);

        // For partial rotary (full-attention layers):
        // HF computes inv_freq = 1/(theta^(arange(0, 2*rotary_dim, 2) / HEAD_DIM))
        // where HEAD_DIM=512 is the denominator, generating rotary_dim/2=64 frequencies.
        // rope_cos_sin(pos, dim, theta) computes 1/(theta^(2i/dim)) for i in [0, dim/2).
        // To match HF, we must pass head_dim (512) so the exponent denominator is correct,
        // then slice to only keep the first rotary_ndims/2 frequencies.
        auto cos_sin = ops::llm::rope_cos_sin(position_ids, head_dim_i, rope_theta_i, policy);
        if (rotary_ndims_i < head_dim_i) {
            // Slice cos/sin from [B, S, head_dim/2] to [B, S, rotary_ndims/2]
            int64_t half_rotary = static_cast<int64_t>(rotary_ndims_i) / 2;
            cos_sin.first = ops::slice(cos_sin.first, int64_t(0), half_rotary, int64_t(1), int64_t(2));
            cos_sin.second = ops::slice(cos_sin.second, int64_t(0), half_rotary, int64_t(1), int64_t(2));
        }

        hidden_states = layers_[static_cast<size_t>(i)].forward(
            hidden_states, beam_idx, cos_sin.first, cos_sin.second, attention_mask);
    }

    hidden_states = norm_.forward(hidden_states);
    return hidden_states;
}

// ===========================================================================
// Gemma4ForCausalLM
// ===========================================================================

Gemma4ForCausalLM::Gemma4ForCausalLM(BuilderContext& ctx, const Gemma4TextConfig& cfg,
                                       Module* parent)
    : Module("", ctx, parent),
      cfg_(cfg),
      model_(ctx, cfg, this),
      lm_head_(ctx, "lm_head", this) {
    if (cfg_.tie_word_embeddings) {
        lm_head_.tie_to(model_.embed_tokens().weight_param());
    }
}

Tensor Gemma4ForCausalLM::forward(const Tensor& input_ids, const Tensor& position_ids,
                                    const Tensor& beam_idx, const Tensor& attention_mask) {
    auto hidden_states = model_.forward(input_ids, position_ids, beam_idx, attention_mask);
    auto logits = lm_head_.forward(hidden_states);

    // Final logit softcapping: tanh(logits / cap) * cap
    if (cfg_.final_logit_softcapping > 0.0f) {
        auto logits_f32 = logits.to(ov::element::f32);
        auto* op_ctx = logits_f32.context();
        auto cap = Tensor(ops::const_scalar(op_ctx, cfg_.final_logit_softcapping), op_ctx);
        auto inv_cap = Tensor(ops::const_scalar(op_ctx, 1.0f / cfg_.final_logit_softcapping), op_ctx);
        logits = (logits_f32 * inv_cap).tanh() * cap;
    }

    return logits;
}

// ===========================================================================
// Factory function
// ===========================================================================

std::shared_ptr<ov::Model> create_gemma4_text_model(
    const Gemma4TextConfig& cfg,
    weights::WeightSource& source,
    weights::WeightFinalizer& finalizer) {
    BuilderContext ctx;
    Gemma4ForCausalLM model(ctx, cfg);

    // PackedMapping: remap HF weight paths to module paths
    // Per-layer rules first (higher priority) — convert layers.N. to layers[N].
    for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string idx = std::to_string(i);
        model.packed_mapping().rules.push_back(
            {"model.language_model.layers." + idx + ".",
             "model.layers[" + idx + "].", 0});
        model.packed_mapping().rules.push_back(
            {"language_model.layers." + idx + ".",
             "model.layers[" + idx + "].", 0});
    }
    // Generic prefix rules
    model.packed_mapping().rules.push_back({"model.language_model.", "model.", 0});
    model.packed_mapping().rules.push_back({"language_model.", "model.", 0});

    // Load weights
    weights::LoadOptions options;
    options.allow_missing = true;  // per-expert OR fused format — one set will be missing
    options.allow_unmatched = true;  // ignore vision weights
    options.report_missing = true;
    options.report_unmatched = false;
    (void)weights::load_model(model, source, finalizer, options);

    // Create input parameters
    auto input_ids = ctx.parameter("input_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto attention_mask = ctx.parameter("attention_mask", ov::element::i64, ov::PartialShape{-1, -1});
    auto position_ids = ctx.parameter("position_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto beam_idx = ctx.parameter("beam_idx", ov::element::i32, ov::PartialShape{-1});

    // Build graph
    auto logits = model.forward(input_ids, position_ids, beam_idx, attention_mask);

    // Create OV model
    auto result = std::make_shared<ov::op::v0::Result>(logits.output());
    result->output(0).set_names({"logits"});
    result->set_friendly_name("logits");
    auto ov_model = ctx.build_model({result->output(0)});
    ov_model->set_rt_info(ov::element::f16, {"runtime_options", ov::hint::kv_cache_precision.name()});
    // MoE expert weights are 1GB+ — request large USM allocations on GPU
    ov_model->set_rt_info("YES", {"runtime_options", "GPU_ENABLE_LARGE_ALLOCATIONS"});
    return ov_model;
}

}  // namespace models
}  // namespace modeling
}  // namespace genai
}  // namespace ov
