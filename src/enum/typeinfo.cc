/*!
 * Copyright (c) 2017-2023 by Contributors
 * \file typeinfo.cc
 * \author Hyunsu Cho
 * \brief Utilities for TypeInfo enum
 */

#include <string>

#include <treelite/enum/typeinfo.h>
#include <treelite/logging.h>

namespace treelite {

std::string TypeInfoToString(TypeInfo info) {
  switch (info) {
  case TypeInfo::kInvalid:
    return "invalid";
  case TypeInfo::kFloat32:
    return "float32";
  case TypeInfo::kFloat64:
    return "float64";
  case TypeInfo::kUInt8:
    return "uint8";
  case TypeInfo::kUInt16:
    return "uint16";
  case TypeInfo::kUInt32:
  case TypeInfo::kUInt32Deprecated:
    return "uint32";
  case TypeInfo::kUInt64:
    return "uint64";
  case TypeInfo::kInt8:
    return "int8";
  case TypeInfo::kInt16:
    return "int16";
  case TypeInfo::kInt32:
    return "int32";
  case TypeInfo::kInt64:
    return "int64";
  default:
    TREELITE_LOG(FATAL) << "Unrecognized type";
    return "";
  }
}

TypeInfo TypeInfoFromString(std::string const& str) {
  if (str == "float32") {
    return TypeInfo::kFloat32;
  } else if (str == "float64") {
    return TypeInfo::kFloat64;
  } else if (str == "uint8") {
    return TypeInfo::kUInt8;
  } else if (str == "uint16") {
    return TypeInfo::kUInt16;
  } else if (str == "uint32") {
    return TypeInfo::kUInt32;
  } else if (str == "uint64") {
    return TypeInfo::kUInt64;
  } else if (str == "int8") {
    return TypeInfo::kInt8;
  } else if (str == "int16") {
    return TypeInfo::kInt16;
  } else if (str == "int32") {
    return TypeInfo::kInt32;
  } else if (str == "int64") {
    return TypeInfo::kInt64;
  } else {
    TREELITE_LOG(FATAL) << "Unrecognized type: " << str;
    return TypeInfo::kInvalid;
  }
}

}  // namespace treelite
