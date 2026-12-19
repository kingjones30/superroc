#ifndef SUPERROC_CORE_DIAGNOSTICS_BUILD_INFO_HPP_
#define SUPERROC_CORE_DIAGNOSTICS_BUILD_INFO_HPP_

#include <string_view>

// The source revision this binary was configured from. CMake records the
// commit at configure time (SUPERROC_REVISION); a direct compiler invocation
// without that definition reports "unknown" rather than a made-up version.
#ifndef SUPERROC_REVISION
#define SUPERROC_REVISION "unknown"
#endif

// The release version this binary was configured from, the same string the
// --version output prints (a direct compiler invocation without the
// definition reports "development").
#ifndef SUPERROC_RELEASE_VERSION
#define SUPERROC_RELEASE_VERSION "development"
#endif

namespace superroc::diagnostics {

inline constexpr std::string_view kEngineRevision{SUPERROC_REVISION};

inline constexpr std::string_view kEngineReleaseVersion{
    SUPERROC_RELEASE_VERSION};

}  // namespace superroc::diagnostics

#endif  // SUPERROC_CORE_DIAGNOSTICS_BUILD_INFO_HPP_
