#!/bin/bash
# Builds the app and runs its tests in the simulator that is running, or the
# one named.
set -euo pipefail
cd "$(dirname "$0")"
sim="${1:-booted}"
out="${STOOP_IOS_BUILD:-$PWD/build}"
xcodegen generate --quiet
xcodebuild -quiet -project Stoop.xcodeproj -scheme Stoop -destination "generic/platform=iOS Simulator" -derivedDataPath "$out" ARCHS=arm64 build-for-testing
dev="$(xcode-select -p)/Platforms/iPhoneSimulator.platform/Developer"
SIMCTL_CHILD_DYLD_FRAMEWORK_PATH="$dev/Library/Frameworks:$dev/Library/PrivateFrameworks" SIMCTL_CHILD_DYLD_LIBRARY_PATH="$dev/usr/lib" \
  xcrun simctl spawn "$sim" "$dev/Library/Xcode/Agents/xctest" "$out/Build/Products/Debug-iphonesimulator/Tests.xctest"
