//! Runtime macOS Dock & Application Switcher icon + embedded brand mark bytes.

/// 1024x1024 macOS HIG squircle app icon (PNG) embedded in the binary so even
/// direct CLI launches (`pewter gui` / `pewter-gui`) show the Pewter Dock icon.
pub const APP_ICON_PNG: &[u8] = include_bytes!("../assets/app-icon.png");

/// 128x128 crisp squircle brand icon for the in-app header bar.
pub const BRAND_ICON_PNG: &[u8] = include_bytes!("../assets/app-icon-128.png");

/// Install the Pewter app icon on the running `NSApplication` instance.
///
/// Must be called on the macOS main thread after GPUI has initialized `NSApp`.
#[cfg(target_os = "macos")]
pub fn install_macos_dock_icon() {
    use objc2::{AnyThread, MainThreadMarker};
    use objc2_app_kit::{NSApplication, NSImage};
    use objc2_foundation::NSData;

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let data = NSData::with_bytes(APP_ICON_PNG);
    if let Some(image) = NSImage::initWithData(NSImage::alloc(), &data) {
        let app = NSApplication::sharedApplication(mtm);
        unsafe {
            app.setApplicationIconImage(Some(&image));
        }
    }
}

#[cfg(not(target_os = "macos"))]
pub fn install_macos_dock_icon() {}
