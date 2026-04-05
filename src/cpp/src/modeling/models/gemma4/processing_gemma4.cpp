// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "modeling/models/gemma4/processing_gemma4.hpp"

#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "json_utils.hpp"

namespace ov {
namespace genai {
namespace modeling {
namespace models {

namespace {

void read_config_json_file(const std::filesystem::path& path, nlohmann::json& data) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open config file: " + path.string());
    }
    data = nlohmann::json::parse(file);
}

void parse_text_config(const nlohmann::json& data, Gemma4TextConfig& cfg) {
    using ov::genai::utils::read_json_param;

    read_json_param(data, "hidden_size", cfg.hidden_size);
    read_json_param(data, "num_attention_heads", cfg.num_attention_heads);
    read_json_param(data, "num_key_value_heads", cfg.num_key_value_heads);
    read_json_param(data, "num_global_key_value_heads", cfg.num_global_key_value_heads);
    read_json_param(data, "head_dim", cfg.head_dim);
    read_json_param(data, "global_head_dim", cfg.global_head_dim);
    read_json_param(data, "intermediate_size", cfg.intermediate_size);
    read_json_param(data, "num_hidden_layers", cfg.num_hidden_layers);
    read_json_param(data, "vocab_size", cfg.vocab_size);
    read_json_param(data, "rms_norm_eps", cfg.rms_norm_eps);
    read_json_param(data, "hidden_activation", cfg.hidden_act);
    read_json_param(data, "attention_bias", cfg.attention_bias);
    read_json_param(data, "sliding_window", cfg.sliding_window);
    read_json_param(data, "attention_k_eq_v", cfg.attention_k_eq_v);
    read_json_param(data, "layer_types", cfg.layer_types);

    // MoE
    read_json_param(data, "enable_moe_block", cfg.enable_moe_block);
    read_json_param(data, "num_experts", cfg.num_experts);
    read_json_param(data, "top_k_experts", cfg.top_k_experts);
    read_json_param(data, "moe_intermediate_size", cfg.moe_intermediate_size);

    // Logit softcapping
    read_json_param(data, "final_logit_softcapping", cfg.final_logit_softcapping);

    // Dual RoPE parameters
    if (data.contains("rope_parameters")) {
        const auto& rope = data.at("rope_parameters");
        if (rope.contains("sliding_attention")) {
            read_json_param(rope.at("sliding_attention"), "rope_theta", cfg.sliding_rope_theta);
        }
        if (rope.contains("full_attention")) {
            read_json_param(rope.at("full_attention"), "rope_theta", cfg.full_rope_theta);
            read_json_param(rope.at("full_attention"), "partial_rotary_factor",
                            cfg.full_partial_rotary_factor);
        }
    }
}

}  // namespace

Gemma4Config Gemma4Config::from_json_file(const std::filesystem::path& model_dir) {
    auto config_path = model_dir;
    if (std::filesystem::is_directory(config_path)) {
        config_path = config_path / "config.json";
    }

    nlohmann::json data;
    read_config_json_file(config_path, data);

    Gemma4Config cfg;
    using ov::genai::utils::read_json_param;

    read_json_param(data, "model_type", cfg.model_type);
    read_json_param(data, "tie_word_embeddings", cfg.tie_word_embeddings);
    read_json_param(data, "image_token_id", cfg.image_token_id);

    // Parse nested text_config
    if (data.contains("text_config")) {
        parse_text_config(data.at("text_config"), cfg.text);
    } else {
        // Flat config (text-only model)
        parse_text_config(data, cfg.text);
    }

    // Propagate tie_word_embeddings
    cfg.text.tie_word_embeddings = cfg.tie_word_embeddings;

    // Allow disabling MoE for memory-constrained GPUs (runs dense-only)
    const char* disable_moe = std::getenv("OV_GENAI_DISABLE_MOE");
    if (disable_moe && std::string(disable_moe) == "1") {
        cfg.text.enable_moe_block = false;
    }

    return cfg;
}

}  // namespace models
}  // namespace modeling
}  // namespace genai
}  // namespace ov
