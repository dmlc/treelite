/*!
 * Copyright (c) 2023 by Contributors
 * \file config.cc
 * \author Hyunsu Cho
 * \brief Configuration handling logic for GTIL
 */
#include <string>

#include <treelite/gtil.h>
#include <treelite/logging.h>

#include <rapidjson/document.h>

namespace treelite::gtil {

Configuration::Configuration(std::string const& config_json) {
  rapidjson::Document parsed_config;
  parsed_config.Parse(config_json);

  if (parsed_config.IsObject()) {
    auto itr = parsed_config.FindMember("predict_type");
    if (itr != parsed_config.MemberEnd() && itr->value.IsString()) {
      auto value = std::string(itr->value.GetString());
      if (value == "default") {
        this->pred_kind = PredictKind::kPredictDefault;
      } else if (value == "raw") {
        this->pred_kind = PredictKind::kPredictRaw;
      } else if (value == "leaf_id") {
        this->pred_kind = PredictKind::kPredictLeafID;
      } else if (value == "score_per_tree") {
        this->pred_kind = PredictKind::kPredictPerTree;
      } else {
        TREELITE_LOG(FATAL) << "Unknown prediction type: " << value;
      }
    } else {
      TREELITE_LOG(FATAL) << "The field \"predict_type\" must be specified";
    }
    itr = parsed_config.FindMember("nthread");
    if (itr != parsed_config.MemberEnd()) {
      TREELITE_CHECK(itr->value.IsInt()) << "nthread must be an integer";
      this->nthread = itr->value.GetInt();
    }
    itr = parsed_config.FindMember("sparse_as_zero");
    if (itr != parsed_config.MemberEnd()) {
      TREELITE_CHECK(itr->value.IsBool()) << "sparse_as_zero must be a boolean";
      this->sparse_as_zero = itr->value.GetBool();
    }
  } else {
    TREELITE_LOG(FATAL) << "The JSON string must be a valid JSON object";
  }
}

}  // namespace treelite::gtil
