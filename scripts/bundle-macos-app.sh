#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="${ROOT_DIR}/target/release/Pewter.app"

cd "${ROOT_DIR}"
cargo build --release -p pewter-metal -p pewter-gui

rm -rf "${APP_DIR}"
mkdir -p "${APP_DIR}/Contents/MacOS" "${APP_DIR}/Contents/Resources"

cp "${ROOT_DIR}/target/release/pewter-gui" "${APP_DIR}/Contents/MacOS/pewter-gui"
cp "${ROOT_DIR}/target/release/pewter" "${APP_DIR}/Contents/MacOS/pewter"
cp "${ROOT_DIR}/gui/bundle/Info.plist" "${APP_DIR}/Contents/Info.plist"
cp "${ROOT_DIR}/gui/assets/Pewter.icns" "${APP_DIR}/Contents/Resources/Pewter.icns"

echo "Built macOS app bundle: ${APP_DIR}"
echo "Launch with: open \"${APP_DIR}\""
