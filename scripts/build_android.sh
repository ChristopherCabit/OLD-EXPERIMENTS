#!/usr/bin/env bash
# Build the Mirage Android APK without Gradle.
# Needs: Rust + aarch64-linux-android target, Android SDK (build-tools 35, platform 35),
# NDK r27+, JDK 17+.  Result: dist/mirage-debug.apk (arm64-v8a, Vulkan only).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

: "${ANDROID_HOME:?set ANDROID_HOME to the Android SDK}"
NDK="${ANDROID_NDK_HOME:-$(ls -d "$ANDROID_HOME"/ndk/* 2>/dev/null | sort -V | tail -1)}"
: "${NDK:?set ANDROID_NDK_HOME or install an NDK under \$ANDROID_HOME/ndk}"
BT_VERSION="${BUILD_TOOLS_VERSION:-35.0.0}"
BT="$ANDROID_HOME/build-tools/$BT_VERSION"
API_LEVEL="${API_LEVEL:-35}"
ANDROID_JAR="$ANDROID_HOME/platforms/android-$API_LEVEL/android.jar"
MIN_SDK="${MIN_SDK:-28}"
TARGET_SDK="${TARGET_SDK:-34}"
TOOLCHAIN="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
CLANG="$TOOLCHAIN/aarch64-linux-android$MIN_SDK-clang"
JAVA_BIN="${JAVA_HOME:+$JAVA_HOME/bin/}"

BUILD="$ROOT/target/android-apk"
DIST="$ROOT/dist"
rm -rf "$BUILD"
mkdir -p "$BUILD/classes" "$BUILD/dex" "$DIST"

echo "== 1/6 Rust library (arm64-v8a, release) =="
export CC_aarch64_linux_android="$CLANG"
export CXX_aarch64_linux_android="$CLANG++"
export AR_aarch64_linux_android="$TOOLCHAIN/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG"
# 16 KB page size alignment (Android 15+ devices with 16 KB pages).
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384"
cargo build --release --lib --no-default-features --target aarch64-linux-android
SO="$ROOT/target/aarch64-linux-android/release/libmirage.so"

echo "== 2/6 Java (MainActivity: NativeActivity + file picker) =="
"${JAVA_BIN}javac" -source 8 -target 8 -Xlint:-options -classpath "$ANDROID_JAR" \
    -d "$BUILD/classes" \
    android/java/com/mirage/engine/MainActivity.java
"$BT/d8" --release --lib "$ANDROID_JAR" --output "$BUILD/dex" \
    "$BUILD"/classes/com/mirage/engine/*.class

echo "== 3/6 Manifest + resources (aapt2) =="
"$BT/aapt2" link -o "$BUILD/base.apk" \
    -I "$ANDROID_JAR" \
    --manifest android/AndroidManifest.xml \
    -A assets \
    --min-sdk-version "$MIN_SDK" --target-sdk-version "$TARGET_SDK" \
    --version-code 1 --version-name 0.1.0 \
    --auto-add-overlay

echo "== 4/6 Add dex + native library =="
cp "$BUILD/base.apk" "$BUILD/unsigned.apk"
mkdir -p "$BUILD/lib/arm64-v8a"
cp "$BUILD/dex/classes.dex" "$BUILD/classes.dex"
cp "$SO" "$BUILD/lib/arm64-v8a/libmirage.so"
# Store dex and the native library uncompressed (required on Android 11+);
# zipalign then aligns them, with 16 KB pages for the .so.
(cd "$BUILD" && zip -q -X -0 "unsigned.apk" classes.dex "lib/arm64-v8a/libmirage.so")

echo "== 5/6 zipalign (16 KB) =="
"$BT/zipalign" -P 16 -f 4 "$BUILD/unsigned.apk" "$BUILD/aligned.apk"

echo "== 6/6 Sign (debug key) =="
KS="${MIRAGE_KEYSTORE:-$ROOT/android/debug.keystore}"
if [ ! -f "$KS" ]; then
    "${JAVA_BIN}keytool" -genkeypair -keystore "$KS" -alias androiddebugkey \
        -storepass android -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
        -dname "CN=Android Debug,O=Android,C=US"
fi
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
    --ks-key-alias androiddebugkey --out "$DIST/mirage-debug.apk" "$BUILD/aligned.apk"
"$BT/apksigner" verify --verbose "$DIST/mirage-debug.apk" | head -6
echo "APK: $DIST/mirage-debug.apk"
ls -la "$DIST/mirage-debug.apk"
