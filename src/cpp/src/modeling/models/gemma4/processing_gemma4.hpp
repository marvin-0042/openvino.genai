// Copyright (C) 2023-2025 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string>

#include "modeling/models/gemma4/modeling_gemma4.hpp"

namespace ov {
namespace genai {
namespace modeling {
namespace models {

struct Gemma4Config {
    Gemma4TextConfig text;
    std::string model_type;
    bool tie_word_embeddings = true;
    int32_t image_token_id = 258880;

    static Gemma4Config from_json_file(const std::filesystem::path& model_dir);
};

}  // namespace models
}  // namespace modeling
}  // namespace genai
}  // namespace ov
