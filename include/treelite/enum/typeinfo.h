/*!
 * Copyright (c) 2017-2026 by Contributors
 * \file typeinfo.h
 * \brief Defines enum type TypeInfo
 * \author Hyunsu Cho
 */

#ifndef TREELITE_ENUM_TYPEINFO_H_
#define TREELITE_ENUM_TYPEINFO_H_

#include <cstdint>
#include <string>
#include <type_traits>
#include <typeinfo>

#include <treelite/logging.h>

namespace treelite {

/*! \brief Types used by thresholds and leaf outputs */
enum class TypeInfo : std::uint8_t {
  kInvalid = 0,
  kUInt32Deprecated = 1,
  kFloat32 = 2,
  kFloat64 = 3,
  kUInt8 = 4,
  kUInt16 = 5,
  kUInt32 = 6,
  kUInt64 = 7,
  kInt8 = 8,
  kInt16 = 9,
  kInt32 = 10,
  kInt64 = 11,
};

/*! \brief Get string representation of TypeInfo */
std::string TypeInfoToString(treelite::TypeInfo info);

/*! \brief Get TypeInfo from string */
TypeInfo TypeInfoFromString(std::string const& str);

/*!
 * \brief Convert a template type into a type info
 * \tparam template type to be converted
 * \return TypeInfo corresponding to the template type arg
 */
template <typename T>
inline TypeInfo TypeInfoFromType() {
  if constexpr (std::is_same_v<T, float>) {
    return TypeInfo::kFloat32;
  } else if constexpr (std::is_same_v<T, double>) {
    return TypeInfo::kFloat64;
  } else if constexpr (std::is_same_v<T, std::uint8_t>) {
    return TypeInfo::kUInt8;
  } else if constexpr (std::is_same_v<T, std::uint16_t>) {
    return TypeInfo::kUInt16;
  } else if constexpr (std::is_same_v<T, std::uint32_t>) {
    return TypeInfo::kUInt32;
  } else if constexpr (std::is_same_v<T, std::uint64_t>) {
    return TypeInfo::kUInt64;
  } else if constexpr (std::is_same_v<T, std::int8_t>) {
    return TypeInfo::kInt8;
  } else if constexpr (std::is_same_v<T, std::int16_t>) {
    return TypeInfo::kInt16;
  } else if constexpr (std::is_same_v<T, std::int32_t>) {
    return TypeInfo::kInt32;
  } else if constexpr (std::is_same_v<T, std::int64_t>) {
    return TypeInfo::kInt64;
  } else {
    return TypeInfo::kInvalid;
  }
}

}  // namespace treelite

#endif  // TREELITE_ENUM_TYPEINFO_H_
