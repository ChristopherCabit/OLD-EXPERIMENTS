package com.mirage.engine;

import android.app.Activity;
import android.app.NativeActivity;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;

/**
 * NativeActivity that runs the Rust and Vulkan code (libmirage.so, android_main).
 * It also gives the Rust side a system file picker so the user can import a
 * .glb / .gltf / .obj model from Downloads, USB storage or a file manager.
 */
public class MainActivity extends NativeActivity {
    // Read by Rust in src/platform.rs (JNI static fields).
    public static volatile int pending = 0; // 0 = waiting, 1 = file ready, 2 = error
    public static volatile String resultName = "";
    public static volatile byte[] resultData = null;
    public static volatile String error = "";

    private static final int REQ_PICK = 4242;

    /** Called from Rust on the UI thread request: open the document picker. */
    public static void pick(final Activity act) {
        act.runOnUiThread(new Runnable() {
            @Override
            public void run() {
                try {
                    Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                    i.addCategory(Intent.CATEGORY_OPENABLE);
                    i.setType("*/*");
                    i.putExtra(Intent.EXTRA_MIME_TYPES, new String[] {
                        "model/gltf-binary", "model/gltf+json",
                        "application/octet-stream", "text/plain"
                    });
                    act.startActivityForResult(i, REQ_PICK);
                } catch (Exception e) {
                    error = "picker: " + e;
                    pending = 2;
                }
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_PICK) {
            return;
        }
        error = "";
        resultName = "";
        resultData = null;
        if (resultCode != RESULT_OK || data == null || data.getData() == null) {
            error = "No file chosen";
            pending = 2;
            return;
        }
        try {
            Uri uri = data.getData();
            String name = "model.glb";
            Cursor c = getContentResolver().query(uri, null, null, null, null);
            if (c != null) {
                int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0 && c.moveToFirst()) {
                    String n = c.getString(idx);
                    if (n != null && n.length() > 0) {
                        name = n;
                    }
                }
                c.close();
            }
            InputStream in = getContentResolver().openInputStream(uri);
            if (in == null) {
                error = "Cannot open the file";
                pending = 2;
                return;
            }
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) {
                bos.write(buf, 0, n);
            }
            in.close();
            resultName = name;
            resultData = bos.toByteArray();
            pending = 1;
        } catch (Exception e) {
            error = "read: " + e;
            pending = 2;
        }
    }
}
