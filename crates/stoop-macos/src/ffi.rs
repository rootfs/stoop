//! Thin, audited wrappers over the C APIs this crate needs. Every `unsafe`
//! block in the crate that is not tied to a specific subsystem lives here.
#![allow(unsafe_code)]

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2_application_services::{AXError, AXUIElement, AXValue, AXValueType};
use objc2_core_foundation::{CFRange, 
    CFArray, CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType, CFURL, CGPoint,
    CGRect, CGSize,
};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageAlphaInfo,
    CGImageByteOrderInfo, CGInterpolationQuality, kCGColorSpaceSRGB,
};

// ---------------------------------------------------------------- system state

#[link(name = "Carbon", kind = "framework")]
unsafe extern "C" {
    fn IsSecureEventInputEnabled() -> u8;
}

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOHIDCheckAccess(request_type: u32) -> u32;
    fn IOServiceMatching(name: *const std::ffi::c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> u32;
    fn IORegistryEntryCreateCFProperty(entry: u32, key: &CFString, allocator: *const c_void, options: u32) -> *mut CFType;
    fn IOObjectRelease(object: u32) -> i32;
    fn IOPMAssertionDeclareUserActivity(name: &CFString, kind: u32, id: *mut u32) -> i32;
}

/// Whether a laptop's lid is closed. False where there is none.
pub(crate) fn lid_closed() -> bool {
    // SAFETY: the matching dictionary is consumed by the lookup; the service
    // is released after its one use; the property is owned by us (Create).
    unsafe {
        let service = IOServiceGetMatchingService(0, IOServiceMatching(c"IOPMrootDomain".as_ptr()));
        if service == 0 {
            return false;
        }
        let v = IORegistryEntryCreateCFProperty(service, &CFString::from_static_str("AppleClamshellState"), std::ptr::null(), 0);
        IOObjectRelease(service);
        let Some(v) = NonNull::new(v) else { return false };
        CFRetained::from_raw(v).downcast_ref::<CFBoolean>().is_some_and(CFBoolean::as_bool)
    }
}

/// Whether this user's screen is locked.
pub(crate) fn session_locked() -> bool {
    let Some(d) = objc2_core_graphics::CGSessionCopyCurrentDictionary() else { return false };
    // SAFETY: the dictionary has string keys and object values.
    let d = unsafe { CFRetained::cast_unchecked::<CFDictionary<CFString, CFType>>(d) };
    d.get(&CFString::from_static_str("CGSSessionScreenIsLocked")).is_some_and(|v| v.downcast_ref::<CFBoolean>().is_some_and(CFBoolean::as_bool))
}

pub(crate) fn display_asleep() -> bool {
    objc2_core_graphics::CGDisplayIsAsleep(objc2_core_graphics::CGMainDisplayID())
}

/// Lights the display, as a key press would.
pub(crate) fn declare_user_active() {
    let mut id = 0;
    // SAFETY: a valid name and a place for the assertion's id; it ends by
    // itself.
    unsafe { IOPMAssertionDeclareUserActivity(&CFString::from_static_str("Stoop was asked for something"), 0, &raw mut id) };
}

/// True while any process has secure keyboard entry enabled.
pub(crate) fn secure_input_enabled() -> bool {
    // SAFETY: Takes no arguments and only reads global HIToolbox state.
    unsafe { IsSecureEventInputEnabled() != 0 }
}

/// `IOHIDCheckAccess` results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HidAccess {
    Granted,
    Denied,
    Unknown,
}

/// Checks Input Monitoring (`listen == true`) or event posting access
/// without prompting.
pub(crate) fn hid_access(listen: bool) -> HidAccess {
    const POST_EVENT: u32 = 0;
    const LISTEN_EVENT: u32 = 1;
    // SAFETY: Plain value in, plain value out; the request type is one of the
    // two documented `IOHIDRequestType` constants.
    let r = unsafe { IOHIDCheckAccess(if listen { LISTEN_EVENT } else { POST_EVENT }) };
    match r {
        0 => HidAccess::Granted,
        1 => HidAccess::Denied,
        _ => HidAccess::Unknown,
    }
}

pub(crate) fn ax_trusted() -> bool {
    // SAFETY: No arguments; reads this process's TCC state.
    unsafe { objc2_application_services::AXIsProcessTrusted() }
}

/// Like [`ax_trusted`] but asks the system to show its Accessibility prompt
/// (and list this process in System Settings) when not yet trusted.
pub(crate) fn ax_trusted_with_prompt() -> bool {
    // SAFETY: `kAXTrustedCheckOptionPrompt` is an immutable framework constant.
    let key: &CFString = unsafe { objc2_application_services::kAXTrustedCheckOptionPrompt };
    let value: &CFType = CFBoolean::new(true).as_ref();
    let opts = CFDictionary::<CFType, CFType>::from_slices(&[key.as_ref()], &[value]);
    // SAFETY: `opts` is a valid CFDictionary with a CFString key and CFBoolean
    // value, as the API documents.
    unsafe { objc2_application_services::AXIsProcessTrustedWithOptions(Some(opts.as_opaque())) }
}

/// Parent process id, via `proc_pidinfo(PROC_PIDT_SHORTBSDINFO)`, which
/// also works for processes owned by other users (e.g. `login`).
pub(crate) fn parent_pid(pid: i32) -> Option<i32> {
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdshortinfo>::zeroed();
    let size = std::mem::size_of::<libc::proc_bsdshortinfo>() as i32;
    // SAFETY: `info` points to writable memory of exactly `size` bytes, as
    // `proc_pidinfo` requires for `PROC_PIDT_SHORTBSDINFO`.
    let n = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDT_SHORTBSDINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    if n != size {
        return None;
    }
    // SAFETY: `proc_pidinfo` filled all `size` bytes (checked above); the
    // struct is plain data valid for any bit pattern.
    let info = unsafe { info.assume_init() };
    i32::try_from(info.pbsi_ppid).ok().filter(|p| *p > 0)
}

/// Ids of all active displays.
pub(crate) fn active_display_ids() -> Vec<u32> {
    const MAX: usize = 32;
    let mut ids = [0u32; MAX];
    let mut count: u32 = 0;
    // SAFETY: `ids` has room for `MAX` display ids and `count` is a valid
    // out-pointer; CoreGraphics writes at most `MAX` entries.
    let err = unsafe {
        objc2_core_graphics::CGGetActiveDisplayList(MAX as u32, ids.as_mut_ptr(), &mut count)
    };
    if err != objc2_core_graphics::CGError::Success {
        return Vec::new();
    }
    ids[..(count as usize).min(MAX)].to_vec()
}

// ---------------------------------------------------------------- CoreFoundation

/// Elements of a CFArray as generic CF objects.
pub(crate) fn array_items(arr: CFRetained<CFArray>) -> Vec<CFRetained<CFType>> {
    // SAFETY: Every element of a CFArray is a CF object, so viewing the array
    // as `CFArray<CFType>` is valid.
    let typed: CFRetained<CFArray<CFType>> = unsafe { CFRetained::cast_unchecked(arr) };
    typed.to_vec()
}

/// Looks up `key` in a dictionary with CFString keys.
pub(crate) fn dict_get(dict: &CFDictionary, key: &CFString) -> Option<CFRetained<CFType>> {
    // SAFETY: `dict` is a valid dictionary; we take our own reference.
    let owned: CFRetained<CFDictionary> = unsafe { CFRetained::retain(NonNull::from(dict)) };
    // SAFETY: Keys are only compared through CFEqual/CFHash, which are valid
    // for any CF object, and every value is a CF object.
    let typed: CFRetained<CFDictionary<CFString, CFType>> =
        unsafe { CFRetained::cast_unchecked(owned) };
    typed.get(key)
}

/// `kCGWindowLayer`, `kCGWindowOwnerPID`, `kCGWindowAlpha`, `kCGWindowBounds`.
pub(crate) fn window_info_keys() -> [&'static CFString; 6] {
    use objc2_core_graphics::{
        kCGWindowAlpha, kCGWindowBounds, kCGWindowLayer, kCGWindowName, kCGWindowNumber, kCGWindowOwnerPID,
    };
    // SAFETY: Immutable CFString constants exported by CoreGraphics.
    unsafe {
        [
            kCGWindowLayer,
            kCGWindowOwnerPID,
            kCGWindowAlpha,
            kCGWindowBounds,
            kCGWindowName,
            kCGWindowNumber,
        ]
    }
}

/// Localized description of an `NSError*` handed to a completion block.
pub(crate) fn nserror_message(err: *mut objc2_foundation::NSError) -> Option<String> {
    // SAFETY: Framework completion handlers pass either null or a valid
    // NSError that lives for the duration of the callback.
    unsafe { err.as_ref() }.map(|e| e.localizedDescription().to_string())
}

/// Error code of an `NSError*` handed to a completion block.
pub(crate) fn nserror_code(err: *mut objc2_foundation::NSError) -> Option<isize> {
    // SAFETY: As in `nserror_message`.
    unsafe { err.as_ref() }.map(|e| e.code())
}

pub(crate) fn as_string(v: &CFType) -> Option<String> {
    if let Some(s) = v.downcast_ref::<CFString>() {
        return Some(s.to_string());
    }
    v.downcast_ref::<CFURL>().map(|u| u.string().to_string())
}

pub(crate) fn as_bool(v: &CFType) -> Option<bool> {
    if let Some(b) = v.downcast_ref::<CFBoolean>() {
        return Some(b.as_bool());
    }
    v.downcast_ref::<CFNumber>()
        .and_then(|n| n.as_i64())
        .map(|n| n != 0)
}

pub(crate) fn as_f64(v: &CFType) -> Option<f64> {
    v.downcast_ref::<CFNumber>().and_then(|n| n.as_f64())
}

/// A scalar value (string, number or boolean) rendered as text.
pub(crate) fn as_display_value(v: &CFType) -> Option<String> {
    if let Some(s) = as_string(v) {
        return Some(s);
    }
    if let Some(b) = v.downcast_ref::<CFBoolean>() {
        return Some(b.as_bool().to_string());
    }
    let n = v.downcast_ref::<CFNumber>()?;
    match n.as_i64() {
        Some(i) if n.as_f64().is_none_or(|f| f.fract() == 0.0) => Some(i.to_string()),
        _ => n.as_f64().map(|f| format!("{f}")),
    }
}

fn ax_value<T: Default>(v: &CFType, ty: AXValueType) -> Option<T> {
    let v = v.downcast_ref::<AXValue>()?;
    // SAFETY: `AXValueGetType` only reads the value's tag.
    if unsafe { v.r#type() } != ty {
        return None;
    }
    let mut out = T::default();
    // SAFETY: The tag was checked above, so `T` is the exact C struct
    // (`CGPoint`/`CGSize`/`CGRect`) the value holds; `out` is valid for writes.
    let ok = unsafe { v.value(ty, NonNull::from(&mut out).cast()) };
    ok.then_some(out)
}

pub(crate) fn as_point(v: &CFType) -> Option<CGPoint> {
    ax_value(v, AXValueType::CGPoint)
}

pub(crate) fn as_size(v: &CFType) -> Option<CGSize> {
    ax_value(v, AXValueType::CGSize)
}

/// True for the placeholder AX uses for a failed attribute inside a
/// multiple-attribute fetch.
fn is_ax_error_value(v: &CFType) -> bool {
    const AX_ERROR_TYPE: AXValueType = AXValueType(5);
    v.downcast_ref::<AXValue>()
        // SAFETY: `AXValueGetType` only reads the value's tag.
        .is_some_and(|x| unsafe { x.r#type() } == AX_ERROR_TYPE)
}

// ---------------------------------------------------------------- AXUIElement

pub(crate) fn ax_application(pid: i32) -> CFRetained<AXUIElement> {
    // SAFETY: Creating an application element only records the pid; any pid
    // value is accepted (invalid ones produce stale-element errors later).
    unsafe { AXUIElement::new_application(pid) }
}

/// The process that has the keyboard, as accessibility tells it now. What
/// `NSWorkspace` says can be old in a program without a run loop.
pub(crate) fn active_pid() -> Option<i32> {
    let system = ax_system_wide();
    ax_set_timeout(&system, 0.25);
    let app = ax_attr(&system, "AXFocusedApplication").ok().flatten().and_then(ax_element)?;
    ax_pid(&app)
}

/// The process an element belongs to.
pub(crate) fn ax_pid(el: &AXUIElement) -> Option<i32> {
    let mut pid = 0;
    // SAFETY: `pid` is a valid out-pointer for the call.
    let err = unsafe { el.pid(NonNull::from(&mut pid)) };
    (err == AXError::Success && pid > 0).then_some(pid)
}

pub(crate) fn ax_system_wide() -> CFRetained<AXUIElement> {
    // SAFETY: No arguments.
    unsafe { AXUIElement::new_system_wide() }
}

/// Bounds how long any AX request to another app may block.
pub(crate) fn ax_set_timeout(el: &AXUIElement, seconds: f32) {
    // SAFETY: `el` is a valid element; the timeout is a plain float.
    let _ = unsafe { el.set_messaging_timeout(seconds) };
}

/// Reads one attribute. `Ok(None)` when the element has no value for it.
pub(crate) fn ax_attr(el: &AXUIElement, name: &str) -> Result<Option<CFRetained<CFType>>, AXError> {
    let name = CFString::from_str(name);
    let mut out: *const CFType = std::ptr::null();
    // SAFETY: `out` is a valid out-pointer; on success it receives a +1
    // reference (Copy rule) that we take ownership of below.
    let err = unsafe { el.copy_attribute_value(&name, NonNull::from(&mut out)) };
    match err {
        AXError::Success => Ok(NonNull::new(out.cast_mut()).map(|p| {
            // SAFETY: Non-null +1 reference returned by a Copy function.
            unsafe { CFRetained::from_raw(p) }
        })),
        AXError::NoValue | AXError::AttributeUnsupported => Ok(None),
        e => Err(e),
    }
}

/// Reads several attributes in one IPC round trip. Missing or failed
/// attributes come back as `None`. Fails as a whole only for errors that
/// concern the element itself (e.g. it no longer exists).
pub(crate) fn ax_attrs(
    el: &AXUIElement,
    names: &CFArray<CFString>,
) -> Result<Vec<Option<CFRetained<CFType>>>, AXError> {
    let mut out: *const CFArray = std::ptr::null();
    // SAFETY: `names` is a CFArray of CFStrings as required; `out` is a valid
    // out-pointer receiving a +1 CFArray on success.
    let err = unsafe {
        el.copy_multiple_attribute_values(
            names.as_opaque(),
            objc2_application_services::AXCopyMultipleAttributeOptions(0),
            NonNull::from(&mut out),
        )
    };
    if err != AXError::Success {
        return Err(err);
    }
    let Some(ptr) = NonNull::new(out.cast_mut()) else {
        return Ok(vec![None; names.len()]);
    };
    // SAFETY: Non-null +1 reference returned by a Copy function.
    let arr: CFRetained<CFArray> = unsafe { CFRetained::from_raw(ptr) };
    let mut values: Vec<Option<CFRetained<CFType>>> = array_items(arr)
        .into_iter()
        .map(|v| {
            (!is_ax_error_value(&v) && v.downcast_ref::<objc2_core_foundation::CFNull>().is_none())
                .then_some(v)
        })
        .collect();
    values.resize(names.len(), None);
    Ok(values)
}

pub(crate) fn ax_children(v: &CFType) -> Vec<CFRetained<AXUIElement>> {
    let Some(arr) = v.downcast_ref::<CFArray>() else {
        return Vec::new();
    };
    // SAFETY: `arr` is a valid CFArray (checked by the downcast); `retain`
    // gives us our own reference to hand to `array_items`.
    let arr = unsafe { CFRetained::retain(NonNull::from(arr)) };
    array_items(arr)
        .into_iter()
        .filter_map(|c| c.downcast::<AXUIElement>().ok())
        .collect()
}

pub(crate) fn ax_element(v: CFRetained<CFType>) -> Option<CFRetained<AXUIElement>> {
    v.downcast::<AXUIElement>().ok()
}

pub(crate) fn ax_action_names(el: &AXUIElement) -> Vec<String> {
    let mut out: *const CFArray = std::ptr::null();
    // SAFETY: `out` is a valid out-pointer receiving a +1 CFArray on success.
    let err = unsafe { el.copy_action_names(NonNull::from(&mut out)) };
    if err != AXError::Success {
        return Vec::new();
    }
    let Some(ptr) = NonNull::new(out.cast_mut()) else {
        return Vec::new();
    };
    // SAFETY: Non-null +1 reference returned by a Copy function.
    let arr: CFRetained<CFArray> = unsafe { CFRetained::from_raw(ptr) };
    array_items(arr)
        .iter()
        .filter_map(|v| as_string(v))
        .collect()
}

/// The element of `app` drawn at a point of the screen.
pub(crate) fn ax_element_at(app: &AXUIElement, x: f64, y: f64) -> Option<CFRetained<AXUIElement>> {
    let mut out: *const AXUIElement = std::ptr::null();
    // SAFETY: `out` is a valid out-pointer; on success it receives a +1
    // reference (Copy rule) that is taken ownership of below.
    let err = unsafe { app.copy_element_at_position(x as f32, y as f32, NonNull::from(&mut out)) };
    if err != AXError::Success {
        return None;
    }
    // SAFETY: Non-null +1 reference returned by a Copy function.
    NonNull::new(out.cast_mut()).map(|p| unsafe { CFRetained::from_raw(p) })
}

/// The same for two references to one element.
pub(crate) fn ax_hash(el: &AXUIElement) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    el.hash(&mut h);
    h.finish()
}

pub(crate) fn ax_set_bool(el: &AXUIElement, name: &str, value: bool) -> Result<(), AXError> {
    let name = CFString::from_str(name);
    let v: &CFType = CFBoolean::new(value).as_ref();
    // SAFETY: `name` and `v` are valid CF objects for the duration of the call.
    let err = unsafe { el.set_attribute_value(&name, v) };
    if err == AXError::Success {
        Ok(())
    } else {
        Err(err)
    }
}

fn ax_set(el: &AXUIElement, name: &str, value: &CFType) -> Result<(), AXError> {
    let name = CFString::from_str(name);
    // SAFETY: `name` and `value` are valid CF objects for the duration of the
    // call.
    let err = unsafe { el.set_attribute_value(&name, value) };
    if err == AXError::Success { Ok(()) } else { Err(err) }
}

pub(crate) fn ax_set_string(el: &AXUIElement, name: &str, value: &str) -> Result<(), AXError> {
    ax_set(el, name, CFString::from_str(value).as_ref())
}

/// Sets a range attribute, in UTF-16 units.
pub(crate) fn ax_set_range(el: &AXUIElement, name: &str, location: usize, length: usize) -> Result<(), AXError> {
    let (Ok(location), Ok(length)) = (isize::try_from(location), isize::try_from(length)) else {
        return Err(AXError::IllegalArgument);
    };
    let range = CFRange { location, length };
    // SAFETY: `range` is a CFRange, as the type says, and is copied.
    let value = unsafe { AXValue::new(AXValueType::CFRange, NonNull::from(&range).cast()) }.ok_or(AXError::Failure)?;
    ax_set(el, name, value.as_ref())
}

pub(crate) fn ax_perform(el: &AXUIElement, action: &str) -> Result<(), AXError> {
    let action = CFString::from_str(action);
    // SAFETY: `action` is a valid CFString for the duration of the call.
    let err = unsafe { el.perform_action(&action) };
    if err == AXError::Success {
        Ok(())
    } else {
        Err(err)
    }
}

// ---------------------------------------------------------------- images

/// Renders `image` into a tightly packed sRGB RGBA8 buffer of `w × h`
/// pixels, scaling with high-quality interpolation. Memory only.
pub(crate) fn render_rgba(image: &CGImage, w: usize, h: usize) -> Option<Vec<u8>> {
    let bytes_per_row = w.checked_mul(4)?;
    let mut buf = vec![0u8; bytes_per_row.checked_mul(h)?];
    // SAFETY: `kCGColorSpaceSRGB` is an immutable framework constant.
    let space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))?;
    let info = CGImageAlphaInfo::PremultipliedLast.0 | CGImageByteOrderInfo::Order32Big.0;
    // SAFETY: `buf` holds exactly `bytes_per_row * h` bytes for a w×h RGBA8
    // bitmap and outlives `ctx`, which is dropped at the end of this function
    // before `buf` is returned.
    let ctx: CFRetained<CGContext> = unsafe {
        CGBitmapContextCreate(
            buf.as_mut_ptr().cast::<c_void>(),
            w,
            h,
            8,
            bytes_per_row,
            Some(&space),
            info,
        )
    }?;
    CGContext::set_interpolation_quality(Some(&ctx), CGInterpolationQuality::High);
    let rect = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(w as f64, h as f64));
    CGContext::draw_image(Some(&ctx), rect, Some(image));
    drop(ctx);
    Some(buf)
}

/// Attaches UTF-16 text to a keyboard event.
pub(crate) fn set_unicode_string(event: &objc2_core_graphics::CGEvent, units: &[u16]) {
    // SAFETY: `units` is a valid slice of `units.len()` UTF-16 code units
    // that CoreGraphics copies before returning.
    unsafe {
        objc2_core_graphics::CGEvent::keyboard_set_unicode_string(
            Some(event),
            units.len() as _,
            units.as_ptr(),
        );
    }
}
