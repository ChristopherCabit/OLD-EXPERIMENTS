//! Platform paths. The model inbox is a plain folder the user can copy files
//! into (via USB, a file manager, or the Android in-app picker on the phone).

use std::path::PathBuf;

pub fn default_models_dir() -> PathBuf {
    #[cfg(target_os = "android")]
    {
        for base in [
            "/storage/emulated/0/Android/data/com.mirage.engine/files/Mirage",
            "/sdcard/Android/data/com.mirage.engine/files/Mirage",
            "/data/user/0/com.mirage.engine/files/Mirage",
        ] {
            let p = PathBuf::from(base);
            if std::fs::create_dir_all(&p).is_ok() {
                return p;
            }
        }
        PathBuf::from("/data/local/tmp")
    }
    #[cfg(not(target_os = "android"))]
    {
        if let Ok(dir) = std::env::var("MIRAGE_MODELS") {
            let p = PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&p);
            return p;
        }
        if let Ok(cwd) = std::env::current_dir() {
            let p = cwd.join("models");
            if std::fs::create_dir_all(&p).is_ok() {
                return p;
            }
        }
        PathBuf::from("models")
    }
}

/// Android: ask MainActivity to open the system document picker and return a
/// channel that receives the chosen file's name and bytes.
#[cfg(target_os = "android")]
pub fn pick_file() -> Result<std::sync::mpsc::Receiver<Result<(String, Vec<u8>), String>>, String> {
    use jni::objects::{JObject, JValue};
    let ctx = ndk_context::android_context();
    let vm = unsafe { jni::JavaVM::from_raw(ctx.vm().cast()) }
        .map_err(|e| format!("JavaVM: {e}"))?;
    let (tx, rx) = std::sync::mpsc::channel();
    let activity_ptr = ctx.context() as usize;
    std::thread::spawn(move || {
        fn read_field(env: &mut jni::JNIEnv, field: &str) -> Option<String> {
            let v = env
                .get_static_field("com/mirage/engine/MainActivity", field, "Ljava/lang/String;")
                .ok()?;
            let o = v.l().ok()?;
            let js = jni::objects::JString::from(o);
            let s = env.get_string(&js).ok()?;
            Some(s.to_string_lossy().into_owned())
        }
        let res = (|| -> Result<(String, Vec<u8>), String> {
            let mut env = vm
                .attach_current_thread()
                .map_err(|e| format!("JNI attach: {e}"))?;
            let activity = unsafe { JObject::from_raw(activity_ptr as *mut jni::sys::_jobject) };
            env.call_static_method(
                "com/mirage/engine/MainActivity",
                "pick",
                "(Landroid/app/Activity;)V",
                &[JValue::Object(&activity)],
            )
            .map_err(|e| format!("pick call: {e}"))?;
            // Poll the static result fields set by onActivityResult.
            for _ in 0..1800 {
                std::thread::sleep(std::time::Duration::from_millis(100));
                let pending = env
                    .get_static_field(
                        "com/mirage/engine/MainActivity",
                        "pending",
                        "I",
                    )
                    .and_then(|v| v.i())
                    .unwrap_or(0);
                if pending == 0 {
                    continue;
                }
                if let Ok(fid) = env.get_static_field_id("com/mirage/engine/MainActivity", "pending", "I") {
                    let _ = env.set_static_field("com/mirage/engine/MainActivity", fid, JValue::Int(0));
                }
                if pending != 1 {
                    let err = read_field(&mut env, "error")
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "No file chosen".into());
                    return Err(err);
                }
                let name = read_field(&mut env, "resultName")
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "model.glb".into());
                let arr = env
                    .get_static_field("com/mirage/engine/MainActivity", "resultData", "[B")
                    .map_err(|e| format!("resultData: {e}"))?
                    .l()
                    .map_err(|e| format!("resultData object: {e}"))?;
                let jbytes = jni::objects::JByteArray::from(arr);
                let bytes = env
                    .convert_byte_array(&jbytes)
                    .map_err(|e| format!("convert bytes: {e}"))?;
                return Ok((name, bytes));
            }
            Err("Timed out waiting for the file picker".into())
        })();
        let _ = tx.send(res);
    });
    Ok(rx)
}
