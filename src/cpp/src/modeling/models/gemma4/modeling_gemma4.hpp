// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ov {
class Model;
}  // namespace ov

namespace ov {
namespace genai {
namespace modeling {
namespace weights {
class WeightFinalizer;
class WeightSource;
}  // namespace weights
}  // namespace modeling
}  // namespace genai
}  // namespace ov

#include "modeling/builder_context.hpp"
#include "modeling/layers/lm_head.hpp"
#include "modeling/layers/vocab_embedding.hpp"
#include "modeling/module.hpp"
#include "modeling/ops/tensor.hpp"

namespace ov {
namespace genai {
namespace modeling {
namespace models {

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

struct Gemma4TextConfig {
    std::string architecture = "gemma4";
    int32_t hidden_size = 2816;
    int32_t num_attention_heads = 16;
    int32_t num_key_value_heads = 8;
    int32_t num_global_key_value_heads = 2;
    int32_t head_dim = 256;
    int32_t global_head_dim = 512;
    int32_t intermediate_size = 2112;
    int32_t num_hidden_layers = 30;
    int32_t vocab_size = 262144;
    float rms_norm_eps = 1e-6f;
    std::string hidden_act = "gelu_pytorch_tanh";
    bool attention_bias = false;
    bool tie_word_embeddings = true;

    // ISWA
    std::vector<std::string> layer_types;
    int32_t sliding_window = 1024;

    // Dual RoPE
    float sliding_rope_theta = 10000.0f;
    float full_rope_theta = 1000000.0f;
    float full_partial_rotary_factor = 0.25f;

    // K=V sharing for full-attention layers
    bool attention_k_eq_v = true;

    // MoE
    bool enable_moe_block = true;
    int32_t num_experts = 128;
    int32_t top_k_experts = 8;
    int32_t moe_intermediate_size = 704;

    // Logit softcapping
    float final_logit_softcapping = 30.0f;

    // Quantization
    int32_t group_size = 128;

    // Helpers
    bool is_full_attention(int32_t layer_idx) const {
        if (layer_idx < 0 || layer_idx >= static_cast<int32_t>(layer_types.size()))
            return false;
        return layer_types[static_cast<size_t>(layer_idx)] == "full_attention";
    }

    int32_t layer_head_dim(int32_t layer_idx) const {
        return is_full_attention(layer_idx) ? global_head_dim : head_dim;
    }

    int32_t layer_num_kv_heads(int32_t layer_idx) const {
        return is_full_attention(layer_idx) ? num_global_key_value_heads : num_key_value_heads;
    }

    float layer_rope_theta(int32_t layer_idx) const {
        return is_full_attention(layer_idx) ? full_rope_theta : sliding_rope_theta;
    }

    int32_t layer_rotary_ndims(int32_t layer_idx) const {
        if (is_full_attention(layer_idx)) {
            return static_cast<int32_t>(
                static_cast<float>(global_head_dim) * full_partial_rotary_factor);
        }
        return head_dim;
    }
};

// ---------------------------------------------------------------------------
// Gemma4RMSNorm
// ---------------------------------------------------------------------------

class Gemma4RMSNorm : public Module {
public:
    Gemma4RMSNorm(BuilderContext& ctx, const std::string& name, float eps,
                  Module* parent, bool with_scale = true);

    Tensor forward(const Tensor& x) const;

private:
    float eps_;
    bool with_scale_;
    WeightParameter* weight_param_ = nullptr;

    const Tensor& weight() const { return weight_param_->value(); }
};

// ---------------------------------------------------------------------------
// Gemma4Attention
// ---------------------------------------------------------------------------

class Gemma4Attention : public Module {
public:
    Gemma4Attention(BuilderContext& ctx, const std::string& name,
                    const Gemma4TextConfig& cfg, int32_t layer_idx,
                    Module* parent);

    Tensor forward(const Tensor& hidden_states, const Tensor& beam_idx,
                   const Tensor& rope_cos, const Tensor& rope_sin,
                   const Tensor& attention_mask) const;

private:
    int32_t num_heads_;
    int32_t num_kv_heads_;
    int32_t head_dim_;
    int32_t hidden_size_;
    int32_t rotary_ndims_;
    int32_t sliding_window_;  // 0 = full attention (no window limit)
    bool is_full_attention_;
    bool k_eq_v_;

    WeightParameter* q_proj_param_ = nullptr;
    WeightParameter* k_proj_param_ = nullptr;
    WeightParameter* v_proj_param_ = nullptr;
    WeightParameter* o_proj_param_ = nullptr;

    Gemma4RMSNorm q_norm_;
    Gemma4RMSNorm k_norm_;
    float v_norm_eps_;

    const Tensor& q_proj_weight() const { return q_proj_param_->value(); }
    const Tensor& k_proj_weight() const { return k_proj_param_->value(); }
    const Tensor& v_proj_weight() const { return v_proj_param_->value(); }
    const Tensor& o_proj_weight() const { return o_proj_param_->value(); }
};

// ---------------------------------------------------------------------------
// Gemma4MLP
// ---------------------------------------------------------------------------

class Gemma4MLP : public Module {
public:
    Gemma4MLP(BuilderContext& ctx, const std::string& name,
              const Gemma4TextConfig& cfg, Module* parent);

    Tensor forward(const Tensor& x) const;

private:
    int32_t intermediate_size_padded_;  // 128-aligned for oneDNN u4 GEMV

    WeightParameter* gate_proj_param_ = nullptr;
    WeightParameter* up_proj_param_ = nullptr;
    WeightParameter* down_proj_param_ = nullptr;

    const Tensor& gate_proj_weight() const { return gate_proj_param_->value(); }
    const Tensor& up_proj_weight() const { return up_proj_param_->value(); }
    const Tensor& down_proj_weight() const { return down_proj_param_->value(); }
};

// ---------------------------------------------------------------------------
// Gemma4Router
// ---------------------------------------------------------------------------

// Gemma4MoEBlock — combined router + experts, uses fused int4 kernel
// NOT a Module subclass — parameters are registered on the parent DecoderLayer
// to avoid empty-name path issues.
class Gemma4MoEBlock {
public:
    Gemma4MoEBlock(BuilderContext& ctx, const Gemma4TextConfig& cfg,
                   Module* parent_layer);

    // hidden_states: [B*S, H] (flattened)
    Tensor forward(const Tensor& hidden_states) const;

private:
    int32_t hidden_size_;
    int32_t moe_intermediate_size_;       // original (704)
    int32_t moe_intermediate_size_padded_; // padded to 128-aligned (768)
    int32_t num_experts_;
    int32_t top_k_;
    float rms_norm_eps_;
    float scalar_root_size_;

    // Router weights
    WeightParameter* router_proj_param_ = nullptr;   // "router.proj.weight" [E, H]
    WeightParameter* router_scale_param_ = nullptr;   // "router.scale" [H]
    WeightParameter* per_expert_scale_param_ = nullptr; // "router.per_expert_scale" [E]

    // Expert weights — fused 3D from HF, split+quantized at load time
    WeightParameter* experts_gate_up_param_ = nullptr;  // "experts.gate_up_proj"
    WeightParameter* experts_down_param_ = nullptr;      // "experts.down_proj"

    // Quantized expert weight storage (populated by custom weight loaders)
    // Fused path: int4 packed 4D weights from split+pad+quantize
    std::optional<Tensor> gate_weight_, gate_scales_, gate_zps_;
    std::optional<Tensor> up_weight_, up_scales_, up_zps_;
    std::optional<Tensor> down_scales_, down_zps_;

    // Fallback path: original unsplit bf16 constant (no padding)
    std::optional<Tensor> fallback_gate_up_const_;
    std::optional<Tensor> fallback_down_const_;

    BuilderContext* ctx_;

    bool can_use_fused_path() const;
    size_t infer_group_size() const;
    Tensor router_pre_transform(const Tensor& x) const;
    Tensor routed_fused(const Tensor& flat_f32) const;
    Tensor routed_fallback(const Tensor& flat_f32) const;

    const Tensor& router_proj_weight() const { return router_proj_param_->value(); }
    const Tensor& router_scale() const { return router_scale_param_->value(); }
    const Tensor& per_expert_scale() const { return per_expert_scale_param_->value(); }
    const Tensor& down_expert_weights() const { return experts_down_param_->value(); }
};

// ---------------------------------------------------------------------------
// Gemma4DecoderLayer
// ---------------------------------------------------------------------------

class Gemma4DecoderLayer : public Module {
public:
    Gemma4DecoderLayer(BuilderContext& ctx, const std::string& name,
                       const Gemma4TextConfig& cfg, int32_t layer_idx,
                       Module* parent);

    Tensor forward(const Tensor& hidden_states, const Tensor& beam_idx,
                   const Tensor& rope_cos, const Tensor& rope_sin,
                   const Tensor& attention_mask) const;

private:
    bool enable_moe_block_;
    int32_t hidden_size_;

    Gemma4Attention self_attn_;
    Gemma4RMSNorm input_layernorm_;
    Gemma4RMSNorm post_attention_layernorm_;

    Gemma4RMSNorm pre_feedforward_layernorm_;
    Gemma4MLP mlp_;
    Gemma4RMSNorm post_feedforward_layernorm_;

    std::unique_ptr<Gemma4RMSNorm> post_feedforward_layernorm_1_;
    std::unique_ptr<Gemma4MoEBlock> moe_block_;
    std::unique_ptr<Gemma4RMSNorm> pre_feedforward_layernorm_2_;
    std::unique_ptr<Gemma4RMSNorm> post_feedforward_layernorm_2_;

    WeightParameter* layer_scalar_param_ = nullptr;
    const Tensor& layer_scalar() const { return layer_scalar_param_->value(); }
};

// ---------------------------------------------------------------------------
// Gemma4Model
// ---------------------------------------------------------------------------

class Gemma4Model : public Module {
public:
    Gemma4Model(BuilderContext& ctx, const Gemma4TextConfig& cfg, Module* parent);

    Tensor forward(const Tensor& input_ids, const Tensor& position_ids,
                   const Tensor& beam_idx, const Tensor& attention_mask);

    VocabEmbedding& embed_tokens() { return embed_tokens_; }
    const VocabEmbedding& embed_tokens() const { return embed_tokens_; }

private:
    Gemma4TextConfig cfg_;
    VocabEmbedding embed_tokens_;
    std::vector<Gemma4DecoderLayer> layers_;
    Gemma4RMSNorm norm_;
    float embed_scale_;
};

// ---------------------------------------------------------------------------
// Gemma4ForCausalLM
// ---------------------------------------------------------------------------

class Gemma4ForCausalLM : public Module {
public:
    Gemma4ForCausalLM(BuilderContext& ctx, const Gemma4TextConfig& cfg,
                      Module* parent = nullptr);

    Tensor forward(const Tensor& input_ids, const Tensor& position_ids,
                   const Tensor& beam_idx, const Tensor& attention_mask);

private:
    Gemma4TextConfig cfg_;
    Gemma4Model model_;
    LMHead lm_head_;
};

// ---------------------------------------------------------------------------
// Factory function
// ---------------------------------------------------------------------------

std::shared_ptr<ov::Model> create_gemma4_text_model(
    const Gemma4TextConfig& cfg,
    weights::WeightSource& source,
    weights::WeightFinalizer& finalizer);

}  // namespace models
}  // namespace modeling
}  // namespace genai
}  // namespace ov
