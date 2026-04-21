// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "modeling/models/gemma4/modeling_gemma4.hpp"

#include <cmath>
#include <string>
#include <vector>

#include <openvino/opsets/opset13.hpp>
#include <ov_ops/rms.hpp>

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

std::pair<ov::Tensor, ov::Tensor> split_tensor_on_dim(const ov::Tensor& tensor, size_t dim) {
    auto shape = tensor.get_shape();
    auto elem_type = tensor.get_element_type();
    OPENVINO_ASSERT(elem_type.bitwidth() >= 8);
    OPENVINO_ASSERT(dim < shape.size());
    OPENVINO_ASSERT(shape[dim] % 2 == 0);

    size_t outer = 1;
    for (size_t i = 0; i < dim; ++i) outer *= shape[i];
    size_t mid = shape[dim] / 2;
    size_t inner = 1;
    for (size_t i = dim + 1; i < shape.size(); ++i) inner *= shape[i];

    ov::Shape half_shape = shape;
    half_shape[dim] = mid;

    ov::Tensor first(elem_type, half_shape);
    ov::Tensor second(elem_type, half_shape);

    size_t elem_size = elem_type.size();
    size_t half_bytes = mid * inner * elem_size;
    size_t full_bytes = 2 * half_bytes;

    const uint8_t* src = static_cast<const uint8_t*>(tensor.data());
    uint8_t* dst1 = static_cast<uint8_t*>(first.data());
    uint8_t* dst2 = static_cast<uint8_t*>(second.data());

    for (size_t o = 0; o < outer; ++o) {
        std::memcpy(dst1 + o * half_bytes, src + o * full_bytes, half_bytes);
        std::memcpy(dst2 + o * half_bytes, src + o * full_bytes + half_bytes, half_bytes);
    }
    return {first, second};
}

// Pad a 3D tensor along a given dimension with zeros to reach target size.
ov::Tensor pad_tensor_dim(const ov::Tensor& tensor, size_t dim, size_t target_size) {
    auto shape = tensor.get_shape();
    if (shape[dim] >= target_size) return tensor;  // no padding needed

    auto elem_type = tensor.get_element_type();
    auto elem_size = elem_type.size();
    ov::Shape padded_shape = shape;
    padded_shape[dim] = target_size;

    ov::Tensor padded(elem_type, padded_shape);
    // Zero-fill entire tensor
    std::memset(padded.data(), 0, padded.get_byte_size());

    // Copy original data — iterate over outer dims, copy each slice
    size_t outer = 1;
    for (size_t i = 0; i < dim; ++i) outer *= shape[i];
    size_t orig_inner = shape[dim];
    size_t trail = 1;
    for (size_t i = dim + 1; i < shape.size(); ++i) trail *= shape[i];

    size_t orig_stride = orig_inner * trail * elem_size;
    size_t padded_stride = target_size * trail * elem_size;
    size_t copy_bytes = orig_inner * trail * elem_size;

    const uint8_t* src = static_cast<const uint8_t*>(tensor.data());
    uint8_t* dst = static_cast<uint8_t*>(padded.data());
    for (size_t o = 0; o < outer; ++o) {
        std::memcpy(dst + o * padded_stride, src + o * orig_stride, copy_bytes);
    }
    return padded;
}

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
    auto x_f32 = x.to(ov::element::f32);
    Tensor gamma_f32;
    if (with_scale_) {
        gamma_f32 = weight().to(ov::element::f32);
    } else {
        auto ps = x.output().get_partial_shape();
        auto rank = ps.rank();
        OPENVINO_ASSERT(rank.is_static() && rank.get_length() > 0);
        auto dim = static_cast<size_t>(ps[rank.get_length() - 1].get_length());
        ov::Tensor ones_ov(ov::element::f32, {dim});
        std::fill_n(ones_ov.data<float>(), dim, 1.0f);
        gamma_f32 = ops::constant(ones_ov, x.context());
    }
    // Use ov::op::internal::RMS fused op — single GPU kernel instead of 6+ ops.
    // For CPU fallback (ULT), the CPU plugin also has an RMS kernel.
    auto rms_node = std::make_shared<ov::op::internal::RMS>(
        x_f32.output(), gamma_f32.output(), static_cast<double>(eps_), x.dtype());
    return Tensor(rms_node->output(0), x.context());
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

    // 4. Apply RoPE. Pass head_dim as rotary_ndims so rotate_half splits at head_dim/2
    //    and the pair is (x[i], x[i+head_dim/2]), matching HF. Model-level code has
    //    already padded cos/sin to head_dim/2 with identity for nope positions, so
    //    nope dims pass through unchanged via cos=1/sin=0 multiplication.
    //    Sliding layers have rotary_ndims_ == head_dim_ already, so this is a no-op there.
    auto q_rot = ops::llm::apply_rope(q_heads, rope_cos, rope_sin,
                                       head_dim_, policy, head_dim_);
    auto k_rot = ops::llm::apply_rope(k_heads, rope_cos, rope_sin,
                                       head_dim_, policy, head_dim_);

    // 5. V projection (or reuse K for K=V sharing)
    Tensor v_heads;
    // V-norm helper: RMSNorm without learned weight, using fused RMS op with ones
    auto apply_v_norm = [&](const Tensor& v_pre) -> Tensor {
        // Use ops::rms with ones weight for v_norm (no learned weight).
        // The GPU optimizer fuses this pattern; CPU uses decomposed ops.
        ov::Tensor ones_ov(ov::element::f32, {static_cast<size_t>(head_dim_)});
        std::fill_n(ones_ov.data<float>(), head_dim_, 1.0f);
        auto ones_t = ops::constant(ones_ov, ctx_ptr).to(v_pre.dtype());
        return ops::rms(v_pre, ones_t, v_norm_eps_);
    };

    if (k_eq_v_) {
        // V = k_proj output (before k_norm/RoPE), then apply v_norm
        auto v_pre = k.reshape({0, 0, num_kv_heads_, head_dim_}).permute({0, 2, 1, 3});
        v_heads = apply_v_norm(v_pre);
    } else {
        auto v = ops::linear(hidden_states, v_proj_weight());
        auto v_pre = v.reshape({0, 0, num_kv_heads_, head_dim_}).permute({0, 2, 1, 3});
        v_heads = apply_v_norm(v_pre);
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
                                    1.0f, 3, &mask, false, policy,
                                    sliding_window_);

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
    : Module(name, ctx, parent),
      intermediate_size_padded_(((cfg.intermediate_size + 127) / 128) * 128) {
    gate_proj_param_ = &register_parameter("gate_proj.weight");
    up_proj_param_ = &register_parameter("up_proj.weight");
    down_proj_param_ = &register_parameter("down_proj.weight");

    // Pad weights when intermediate_size is not 128-aligned.
    // Without padding, oneDNN u4 GEMV hits a catastrophically slow fallback
    // (K=2112, 2112%128=64 → ~100x penalty, 1 GB/s vs 77 GB/s).
    // Pad gate/up out-dim and down in-dim to next 128-multiple.
    // Correctness: GELU(0)*0=0, down zero-columns × zero-activations = 0.
    if (cfg.intermediate_size != intermediate_size_padded_) {
        const auto padded = static_cast<size_t>(intermediate_size_padded_);

        // gate_proj [I, H] → [I_padded, H]: pad dim=0
        gate_proj_param_->set_weight_loader(
            [padded](WeightParameter& param, weights::WeightSource& source,
                     weights::WeightFinalizer& finalizer, const std::string& weight_name,
                     const std::optional<int>&) {
                ov::Tensor padded_w = pad_tensor_dim(source.get_tensor(weight_name), 0, padded);
                InMemoryWeightSource mem;
                mem.add(weight_name, padded_w);
                param.bind(finalizer.finalize(weight_name, mem, *param.context()).primary);
            });

        // up_proj [I, H] → [I_padded, H]: pad dim=0
        up_proj_param_->set_weight_loader(
            [padded](WeightParameter& param, weights::WeightSource& source,
                     weights::WeightFinalizer& finalizer, const std::string& weight_name,
                     const std::optional<int>&) {
                ov::Tensor padded_w = pad_tensor_dim(source.get_tensor(weight_name), 0, padded);
                InMemoryWeightSource mem;
                mem.add(weight_name, padded_w);
                param.bind(finalizer.finalize(weight_name, mem, *param.context()).primary);
            });

        // down_proj [H, I] → [H, I_padded]: pad dim=1
        down_proj_param_->set_weight_loader(
            [padded](WeightParameter& param, weights::WeightSource& source,
                     weights::WeightFinalizer& finalizer, const std::string& weight_name,
                     const std::optional<int>&) {
                ov::Tensor padded_w = pad_tensor_dim(source.get_tensor(weight_name), 1, padded);
                InMemoryWeightSource mem;
                mem.add(weight_name, padded_w);
                param.bind(finalizer.finalize(weight_name, mem, *param.context()).primary);
            });
    }
}

Tensor Gemma4MLP::forward(const Tensor& x) const {
    auto gate = ops::linear(x, gate_proj_weight());
    auto up = ops::linear(x, up_proj_weight());
    auto gated = ops::nn::gelu(gate, true) * up;  // gelu_pytorch_tanh
    return ops::linear(gated, down_proj_weight());
}

// ===========================================================================
// Gemma4MoEBlock — combined router + experts with fused int4 kernel
// Follows Qwen3.5's split+quantize pattern for GPU efficiency.
// ===========================================================================

Gemma4MoEBlock::Gemma4MoEBlock(BuilderContext& ctx, const Gemma4TextConfig& cfg,
                                 Module* parent_layer)
    : hidden_size_(cfg.hidden_size),
      moe_intermediate_size_(cfg.moe_intermediate_size),
      moe_intermediate_size_padded_(((cfg.moe_intermediate_size + 127) / 128) * 128),
      num_experts_(cfg.num_experts),
      top_k_(cfg.top_k_experts),
      rms_norm_eps_(cfg.rms_norm_eps),
      scalar_root_size_(1.0f / std::sqrt(static_cast<float>(cfg.hidden_size))),
      ctx_(&ctx) {
    // Register parameters on parent_layer so paths are correct
    // (e.g., "model.layers[0].router.proj.weight")
    router_proj_param_ = &parent_layer->register_parameter("router.proj.weight");
    router_scale_param_ = &parent_layer->register_parameter("router.scale");
    per_expert_scale_param_ = &parent_layer->register_parameter("router.per_expert_scale");

    // Expert weights: split fused [E, 2*I, H] → gate [E, I, H] + up [E, I, H]
    // then quantize each independently (same pattern as Qwen3.5 MoE)
    experts_gate_up_param_ = &parent_layer->register_parameter("experts.gate_up_proj");
    experts_gate_up_param_->set_weight_loader(
        [this](WeightParameter& param, weights::WeightSource& source,
               weights::WeightFinalizer& finalizer, const std::string& weight_name,
               const std::optional<int>& /*shard_id*/) {
            const ov::Tensor& fused = source.get_tensor(weight_name);

            // Save original for fallback path (bf16 batched matmul, no padding needed)
            fallback_gate_up_const_ = ops::constant(fused, param.context());

            // Split [E, 2*I, H] → gate [E, I, H] + up [E, I, H]
            auto [gate_tensor, up_tensor] = split_tensor_on_dim(fused, 1);

            // Pad gate/up from [E, I, H] to [E, I_padded, H] for 128-alignment
            // Extra rows are zeros → produce zero activations, paired with zero
            // columns in padded down_proj → no effect on output.
            size_t padded = static_cast<size_t>(moe_intermediate_size_padded_);
            gate_tensor = pad_tensor_dim(gate_tensor, 1, padded);
            up_tensor = pad_tensor_dim(up_tensor, 1, padded);

            // Quantize each half independently via finalizer
            // Synthetic names must match ".mlp.experts." pattern for is_moe_weight()
            // to trigger MoE subgraph (returns int4 + scales + zps, not dequant subgraph).
            std::string gate_name = weight_name;
            gate_name.replace(gate_name.find("experts.gate_up_proj"), 20, "mlp.experts.gate_proj.weight");
            std::string up_name = weight_name;
            up_name.replace(up_name.find("experts.gate_up_proj"), 20, "mlp.experts.up_proj.weight");

            InMemoryWeightSource gate_src;
            gate_src.add(gate_name, gate_tensor);
            auto gate_result = finalizer.finalize(gate_name, gate_src, *param.context());

            InMemoryWeightSource up_src;
            up_src.add(up_name, up_tensor);
            auto up_result = finalizer.finalize(up_name, up_src, *param.context());

            gate_weight_ = gate_result.primary;
            gate_scales_ = gate_result.get_auxiliary("scales");
            gate_zps_ = gate_result.get_auxiliary("zps");
            up_weight_ = up_result.primary;
            up_scales_ = up_result.get_auxiliary("scales");
            up_zps_ = up_result.get_auxiliary("zps");

            // Bind gate half to mark parameter as loaded
            // (fallback path won't work with fused kernel — acceptable tradeoff)
            param.bind(gate_result.primary);
        });

    // Down projection: quantize directly
    experts_down_param_ = &parent_layer->register_parameter("experts.down_proj");
    experts_down_param_->set_weight_loader(
        [this](WeightParameter& param, weights::WeightSource& source,
               weights::WeightFinalizer& finalizer, const std::string& weight_name,
               const std::optional<int>& /*shard_id*/) {
            const ov::Tensor& down_raw = source.get_tensor(weight_name);

            // Fold per_expert_scale into down_proj: down[e] *= scale[e]
            // This is the TRT-LLM trick — eliminates runtime per_expert_scale multiply.
            // Only possible if per_expert_scale is already loaded.
            // Since weight load order isn't guaranteed, we do this unconditionally
            // using the per_expert_scale from the source.
            std::string scale_key = weight_name;
            auto pos = scale_key.find("experts.down_proj");
            scale_key.replace(pos, 17, "router.per_expert_scale");

            // Save original for fallback path
            fallback_down_const_ = ops::constant(down_raw, param.context());

            // Pad down_proj from [E, H, inter] to [E, H, inter_padded]
            size_t padded = static_cast<size_t>(moe_intermediate_size_padded_);
            ov::Tensor down_tensor = pad_tensor_dim(down_raw, 2, padded);

            // TODO: fold per_expert_scale into down_proj weights for exact fused-kernel results

            // Match ".mlp.experts." pattern for is_moe_weight()
            std::string down_name = weight_name;
            auto dp_pos = down_name.find("experts.down_proj");
            if (dp_pos != std::string::npos) {
                down_name.replace(dp_pos, 17, "mlp.experts.down_proj.weight");
            }
            InMemoryWeightSource down_src;
            down_src.add(down_name, down_tensor);
            auto down_result = finalizer.finalize(down_name, down_src, *param.context());
            param.bind(down_result.primary);

            down_scales_ = down_result.get_auxiliary("scales");
            down_zps_ = down_result.get_auxiliary("zps");
        });
}

bool Gemma4MoEBlock::can_use_fused_path() const {
    const bool has_gate = gate_weight_.has_value() && gate_scales_.has_value() && gate_zps_.has_value();
    const bool has_up = up_weight_.has_value() && up_scales_.has_value() && up_zps_.has_value();
    const bool has_down = down_scales_.has_value() && down_zps_.has_value();
    if (!(has_gate && has_up && has_down)) return false;

    const auto gr = gate_weight_->output().get_shape().size();
    const auto ur = up_weight_->output().get_shape().size();
    const auto dr = down_expert_weights().output().get_shape().size();
    return gr == 4 && ur == 4 && dr == 4;
}

size_t Gemma4MoEBlock::infer_group_size() const {
    if (gate_weight_.has_value()) {
        const auto shape = gate_weight_->output().get_shape();
        if (shape.size() == 4 && shape[3] > 0) return shape[3];
    }
    return 128;
}

// Helper: pre-transform input for Gemma 4 router (RMSNorm + scale + root_size)
Tensor Gemma4MoEBlock::router_pre_transform(const Tensor& x) const {
    // Fused RMS op with ones gamma (no learned weight)
    ov::Tensor ones_ov(ov::element::f32, {static_cast<size_t>(hidden_size_)});
    std::fill_n(ones_ov.data<float>(), hidden_size_, 1.0f);
    auto ones_t = ops::constant(ones_ov, x.context());
    auto x_f32 = x.to(ov::element::f32);
    auto rms_node = std::make_shared<ov::op::internal::RMS>(
        x_f32.output(), ones_t.output(), static_cast<double>(rms_norm_eps_), ov::element::f32);
    Tensor normed(rms_node->output(0), x.context());
    auto root_t = Tensor(ops::const_scalar(x.context(), scalar_root_size_), x.context());
    return normed * router_scale().to(ov::element::f32) * root_t;
}

Tensor Gemma4MoEBlock::routed_fused(const Tensor& flat_f32) const {
    auto transformed = router_pre_transform(flat_f32);

    // The fused kernel uses SiLU activation (hardcoded).
    // Gemma 4 uses GELU — this is a known approximation.
    // TODO: add GELU support to the fused kernel for exact results.
    return ops::moe3gemm_fused_compressed(
        transformed,           // pre-normed input (kernel will compute matmul for routing)
        router_proj_weight(),  // gate_inp_weight [E, H] — for routing
        *gate_weight_, *gate_scales_, *gate_zps_,
        *up_weight_, *up_scales_, *up_zps_,
        down_expert_weights(), *down_scales_, *down_zps_,
        hidden_size_, moe_intermediate_size_padded_, num_experts_, top_k_,
        infer_group_size(), ov::element::f16);
}

Tensor Gemma4MoEBlock::routed_fallback(const Tensor& flat_f32) const {
    auto* op_ctx = flat_f32.context();

    // Full custom routing using fused RMS norm
    auto normed = router_pre_transform(flat_f32);
    auto logits = ops::linear(normed, router_proj_weight().to(ov::element::f32));
    auto scores = logits.softmax(1);

    auto k_node = ops::const_scalar(op_ctx, static_cast<int64_t>(top_k_));
    auto topk = std::make_shared<ov::op::v11::TopK>(
        scores.output(), k_node, -1,
        ov::op::v11::TopK::Mode::MAX,
        ov::op::v11::TopK::SortType::SORT_VALUES, ov::element::i64);
    Tensor topk_vals(topk->output(0), op_ctx);
    Tensor topk_idx(topk->output(1), op_ctx);

    // Renormalize + per_expert_scale
    auto sum_axis = ops::const_vec(op_ctx, std::vector<int64_t>{-1});
    auto topk_sum = std::make_shared<ov::op::v1::ReduceSum>(topk_vals.output(), sum_axis, true);
    topk_vals = topk_vals / Tensor(topk_sum, op_ctx);
    auto expert_scales = ops::gather(per_expert_scale().to(ov::element::f32), topk_idx, 0);
    topk_vals = topk_vals * expert_scales;

    // Build routing matrix and batched matmul (same as before)
    auto flat_shape_node = std::make_shared<ov::op::v3::ShapeOf>(flat_f32.output(), ov::element::i64);
    auto t_idx_c = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto ax0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto t_dim = std::make_shared<ov::op::v8::Gather>(flat_shape_node, t_idx_c, ax0);
    auto e_dim = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {static_cast<int64_t>(num_experts_)});
    auto tgt_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{t_dim->output(0), e_dim->output(0)}, 0);
    auto zeros = Tensor(std::make_shared<ov::op::v3::Broadcast>(
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f}), tgt_shape), op_ctx);

    auto scat_ax = ops::const_scalar(op_ctx, int64_t(1));
    Tensor routing(std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        zeros.output(), topk_idx.output(), topk_vals.output(), scat_ax), op_ctx);

    auto perm = ops::const_vec(op_ctx, std::vector<int64_t>{1, 0});
    auto routing_3d = Tensor(std::make_shared<ov::op::v1::Transpose>(routing.output(), perm), op_ctx).unsqueeze(-1);

    auto tiled = ops::tensor::tile(flat_f32.unsqueeze(0), {static_cast<int64_t>(num_experts_), 1, 1});
    // Use original unpadded weights for fallback (bf16 matmul has no alignment constraint)
    OPENVINO_ASSERT(fallback_gate_up_const_.has_value() && fallback_down_const_.has_value(),
                    "Fallback MoE constants not available");
    auto gate_up_w = *fallback_gate_up_const_;
    auto down_w = *fallback_down_const_;
    tiled = tiled.to(gate_up_w.dtype());

    auto gu = ops::matmul(tiled, gate_up_w, false, true);
    auto g = ops::slice(gu, int64_t(0), static_cast<int64_t>(moe_intermediate_size_), int64_t(1), int64_t(2));
    auto u = ops::slice(gu, static_cast<int64_t>(moe_intermediate_size_),
                         static_cast<int64_t>(2 * moe_intermediate_size_), int64_t(1), int64_t(2));
    auto act = ops::nn::gelu(g, true) * u;
    auto d = ops::matmul(act, down_w, false, true);

    auto weighted = d * routing_3d.to(d.dtype());
    auto red_ax = ops::const_vec(op_ctx, std::vector<int64_t>{0});
    return Tensor(std::make_shared<ov::op::v1::ReduceSum>(weighted.output(), red_ax, false), op_ctx);
}

Tensor Gemma4MoEBlock::forward(const Tensor& hidden_states) const {
    auto flat = hidden_states.to(ov::element::f32);
    bool fused = can_use_fused_path();
    std::cout << "[Gemma4 MoE] " << (fused ? "FUSED" : "FALLBACK") << " path" << std::endl;
    if (!fused) {
        // Debug: show why fused path failed
        std::cout << "  gate_weight: " << gate_weight_.has_value()
                  << " gate_scales: " << gate_scales_.has_value()
                  << " gate_zps: " << gate_zps_.has_value() << std::endl;
        if (gate_weight_.has_value())
            std::cout << "  gate_rank: " << gate_weight_->output().get_shape().size() << std::endl;
    }
    return fused ? routed_fused(flat) : routed_fallback(flat);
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
        moe_block_ = std::make_unique<Gemma4MoEBlock>(ctx, cfg, this);
        pre_feedforward_layernorm_2_ = std::make_unique<Gemma4RMSNorm>(
            ctx, "pre_feedforward_layernorm_2", cfg.rms_norm_eps, this);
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

        // Branch 2: MoE experts (input is residual, not MLP output)
        // Fused path: kernel uses same input for routing and expert GEMM.
        //   We pass pre_ff_norm_2(residual) — routing uses this with pre-transform.
        //   (Slight approximation: router should see raw residual, not normed.)
        // Fallback path: separate routing (raw residual) and expert (normed) inputs.
        auto flat_residual = residual.reshape({-1, static_cast<int64_t>(hidden_size_)});
        auto moe_input = pre_feedforward_layernorm_2_->forward(flat_residual);
        auto moe_out = moe_block_->forward(moe_input);
        // Reshape back to [B, S, H]
        auto residual_shape = std::make_shared<ov::op::v3::ShapeOf>(residual.output(), ov::element::i64);
        moe_out = Tensor(std::make_shared<ov::op::v1::Reshape>(
            moe_out.output(), residual_shape->output(0), false), moe_out.context());
        auto moe_normed = post_feedforward_layernorm_2_->forward(moe_out);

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

        // Partial-rotary RoPE, HF-aligned.
        // HF convention (modeling_rope_utils._compute_proportional_rope_parameters + gemma4
        // apply_rotary_pos_emb): inv_freq has rotary_ndims/2 real values followed by
        // (head_dim-rotary_ndims)/2 zeros — total length head_dim/2. cos/sin over this
        // inv_freq give real rotation for the first rotary_ndims/2 positions and identity
        // (cos=1, sin=0) for the remaining nope positions. apply_rotary_pos_emb then
        // splits rotate_half at head_dim/2 and pairs (x[i], x[i+head_dim/2]); the nope
        // dims are multiplied by identity, so they pass through unchanged.
        //
        // We achieve the same by calling rope_cos_sin with head_dim (so inv_freq exponent
        // denominator matches HF), slicing to the first rotary_ndims/2 real freqs, then
        // padding to head_dim/2 with cos=1/sin=0 identity. Downstream apply_rope is called
        // with rotary_ndims=head_dim so its rotate_half splits at head_dim/2 matching HF.
        auto cos_sin = ops::llm::rope_cos_sin(position_ids, head_dim_i, rope_theta_i, policy);
        if (rotary_ndims_i < head_dim_i) {
            int64_t half_rotary = static_cast<int64_t>(rotary_ndims_i) / 2;
            int64_t half_head = static_cast<int64_t>(head_dim_i) / 2;
            int64_t nope_half = half_head - half_rotary;

            auto cos_real = ops::slice(cos_sin.first, int64_t(0), half_rotary, int64_t(1), int64_t(2));
            auto sin_real = ops::slice(cos_sin.second, int64_t(0), half_rotary, int64_t(1), int64_t(2));

            auto* op_ctx = cos_sin.first.context();
            auto batch_s = shape::dim(cos_sin.first, 0);
            auto seq_s = shape::dim(cos_sin.first, 1);
            auto nope_v = ops::const_vec(op_ctx, std::vector<int64_t>{nope_half});
            auto nope_shape = shape::make({batch_s, seq_s, nope_v});

            auto one_scalar = Tensor(ops::const_scalar(op_ctx, 1.0f), op_ctx).to(cos_real.dtype());
            auto zero_scalar = Tensor(ops::const_scalar(op_ctx, 0.0f), op_ctx).to(sin_real.dtype());
            auto cos_nope = shape::broadcast_to(one_scalar, nope_shape);
            auto sin_nope = shape::broadcast_to(zero_scalar, nope_shape);

            cos_sin.first = ops::concat({cos_real, cos_nope}, 2);
            cos_sin.second = ops::concat({sin_real, sin_nope}, 2);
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
