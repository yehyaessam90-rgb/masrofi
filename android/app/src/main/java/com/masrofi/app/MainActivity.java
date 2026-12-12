package com.masrofi.app;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.res.AssetFileDescriptor;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.Settings;
import android.util.Log;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;

import androidx.webkit.WebViewAssetLoader;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "Masrofi";
    private static final String MODEL_ASSET = "models/ggml-model.bin";
    private static final int REQ_MIC = 1, REQ_FILE = 2, REQ_SAVE = 3;
    private static final int RATE = 16000;
    private static final String PROMPT =
            "عيش وفول بـ 35 جنيه. بنزين بـ 300. كارت شحن بـ 50. فراخ بـ 250. دكتور بـ 400. خضار بـ 120. إيجار 3000.";

    private WebView web;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private volatile long model = 0;
    private volatile boolean modelFailed = false;
    private volatile boolean recording = false;
    private Thread recThread;
    private ValueCallback<Uri[]> fileCallback;
    private String pendingSave;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        web = new WebView(this);
        setContentView(web);

        final WebViewAssetLoader loader = new WebViewAssetLoader.Builder()
                .addPathHandler("/assets/", new WebViewAssetLoader.AssetsPathHandler(this))
                .build();
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setAllowFileAccess(false);
        s.setMediaPlaybackRequiresUserGesture(true);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest r) {
                return loader.shouldInterceptRequest(r.getUrl());
            }
            @Override
            public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
                Uri u = r.getUrl();
                if ("appassets.androidplatform.net".equals(u.getHost())) return false;
                try { startActivity(new Intent(Intent.ACTION_VIEW, u)); } catch (Exception ignored) {}
                return true;
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> cb, FileChooserParams p) {
                if (fileCallback != null) fileCallback.onReceiveValue(null);
                fileCallback = cb;
                try {
                    Intent i = new Intent(Intent.ACTION_GET_CONTENT);
                    i.addCategory(Intent.CATEGORY_OPENABLE);
                    i.setType("*/*");
                    startActivityForResult(i, REQ_FILE);
                } catch (Exception e) {
                    fileCallback = null;
                    return false;
                }
                return true;
            }
        });
        web.addJavascriptInterface(new Bridge(), "MasrofiNative");
        if (b != null) web.restoreState(b);
        else web.loadUrl("https://appassets.androidplatform.net/assets/www/index.html");

        worker.submit(this::loadModel);
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        web.saveState(out);
    }

    @Override
    public void onBackPressed() {
        if (web.canGoBack()) web.goBack(); else super.onBackPressed();
    }

    @Override
    protected void onPause() {
        super.onPause();
        recording = false;
    }

    // ---------- model ----------
    private void loadModel() {
        try {
            File f = new File(getFilesDir(), "ggml-model.bin");
            long size;
            try (AssetFileDescriptor fd = getAssets().openFd(MODEL_ASSET)) { size = fd.getLength(); }
            if (!f.exists() || f.length() != size) {
                File tmp = new File(getFilesDir(), "ggml-model.tmp");
                try (InputStream in = getAssets().open(MODEL_ASSET); OutputStream out = new FileOutputStream(tmp)) {
                    byte[] buf = new byte[1 << 16];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
                if (!tmp.renameTo(f)) throw new RuntimeException("rename failed");
            }
            model = Whisper.init(f.getAbsolutePath());
            if (model == 0) modelFailed = true;
        } catch (Throwable t) {
            Log.e(TAG, "model load", t);
            modelFailed = true;
        }
    }

    // ---------- JS callbacks ----------
    private void js(String type, String data) {
        final String code = "window.__nativeSpeech&&window.__nativeSpeech(" + JSONObject.quote(type) + "," + JSONObject.quote(data == null ? "" : data) + ")";
        ui.post(() -> web.evaluateJavascript(code, null));
    }

    // ---------- recording ----------
    private void startRecording() {
        if (recording) return;
        recording = true;
        recThread = new Thread(this::recordLoop, "rec");
        recThread.start();
    }

    private void recordLoop() {
        int minBuf = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        AudioRecord rec;
        try {
            rec = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE,
                    AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(minBuf, RATE));
            if (rec.getState() != AudioRecord.STATE_INITIALIZED) throw new IllegalStateException("init");
            rec.startRecording();
        } catch (Throwable t) {
            recording = false;
            js("err", "مش قادر أفتح المايك. اقفل أي تطبيق تاني بيستخدمه وجرّب تاني.");
            return;
        }
        js("start", "");
        final int frame = 480; // 30ms
        short[] buf = new short[frame];
        short[] all = new short[RATE * 16];
        int len = 0, frames = 0, silentFrames = 0;
        double noise = 0;
        boolean speech = false;
        int maxLen = RATE * 15;
        while (recording && len + frame <= maxLen) {
            int n = rec.read(buf, 0, frame);
            if (n <= 0) continue;
            System.arraycopy(buf, 0, all, len, n);
            len += n;
            frames++;
            double sum = 0;
            for (int i = 0; i < n; i++) sum += (double) buf[i] * buf[i];
            double rms = Math.sqrt(sum / n);
            if (frames <= 10) { noise = Math.max(noise, rms); continue; }
            double thr = Math.max(noise * 2.5, 400);
            if (rms > thr) { speech = true; silentFrames = 0; }
            else {
                silentFrames++;
                if (speech && silentFrames > 50) break;            // ~1.5s silence after speaking
                if (!speech && frames > 230) break;                // ~7s with nothing said
            }
        }
        recording = false;
        try { rec.stop(); } catch (Throwable ignored) {}
        rec.release();
        if (!speech) { js("err", "مسمعتش حاجة، جرّب تاني وقرّب الموبايل شوية."); return; }
        js("proc", "");
        final int total = len;
        final short[] pcm = all;
        worker.submit(() -> transcribe(pcm, total));
    }

    private void transcribe(short[] pcm, int len) {
        if (model == 0) {
            js("err", modelFailed ? "موديل الصوت مش شغال على الموبايل ده. اكتب بالكيبورد." : "لسه بيجهز، جرّب تاني.");
            return;
        }
        int pad = RATE / 2;
        int n = Math.max(len + pad, RATE * 2);
        float[] f = new float[n];
        for (int i = 0; i < len; i++) f[i] = pcm[i] / 32768f;
        int threads = Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors()));
        try {
            byte[] out = Whisper.transcribe(model, f, threads, PROMPT);
            String text = out == null ? "" : new String(out, StandardCharsets.UTF_8).trim();
            text = clean(text);
            if (text.isEmpty()) js("err", "مفهمتش، قول تاني بوضوح.");
            else js("text", text);
        } catch (Throwable t) {
            Log.e(TAG, "transcribe", t);
            js("err", "حصلت مشكلة في الصوت، جرّب تاني.");
        }
    }

    private static String clean(String t) {
        String[] junk = {"ترجمة نانسي قنقر", "نانسي قنقر", "اشتركوا في القناة", "اشترك في القناة", "شكرا للمشاهدة", "شكراً للمشاهدة", "موسيقى", "[موسيقى]", "(موسيقى)"};
        for (String j : junk) t = t.replace(j, "");
        t = t.replace("�", "");
        if (t.startsWith(PROMPT.substring(0, 10))) t = "";
        return t.replaceAll("\\s+", " ").trim();
    }

    // ---------- results ----------
    @Override
    public void onRequestPermissionsResult(int code, String[] perms, int[] res) {
        if (code != REQ_MIC) return;
        if (res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED) startRecording();
        else if (!shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO))
            js("err", "المايك مقفول للتطبيق. افتح الإعدادات ← التطبيقات ← مصروفي ← الأذونات واسمح بالميكروفون.");
        else js("err", "لازم تسمح للمايك عشان تسجل بالصوت.");
    }

    @Override
    protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (code == REQ_FILE) {
            if (fileCallback != null) {
                Uri u = (result == RESULT_OK && data != null) ? data.getData() : null;
                fileCallback.onReceiveValue(u == null ? null : new Uri[]{u});
                fileCallback = null;
            }
        } else if (code == REQ_SAVE) {
            boolean ok = false;
            if (result == RESULT_OK && data != null && data.getData() != null && pendingSave != null) {
                try (OutputStream out = getContentResolver().openOutputStream(data.getData())) {
                    out.write(pendingSave.getBytes(StandardCharsets.UTF_8));
                    ok = true;
                } catch (Exception e) { Log.e(TAG, "save", e); }
            }
            pendingSave = null;
            final String c = "window.__nativeSaved&&window.__nativeSaved(" + ok + ")";
            ui.post(() -> web.evaluateJavascript(c, null));
        }
    }

    // ---------- bridge ----------
    private class Bridge {
        @JavascriptInterface
        public void startListening() {
            ui.post(() -> {
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) startRecording();
                else requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, REQ_MIC);
            });
        }

        @JavascriptInterface
        public void stopListening() { recording = false; }

        @JavascriptInterface
        public void saveFile(String name, String content, String mime) {
            ui.post(() -> {
                pendingSave = content;
                Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
                i.addCategory(Intent.CATEGORY_OPENABLE);
                i.setType(mime == null || mime.isEmpty() ? "application/octet-stream" : mime);
                i.putExtra(Intent.EXTRA_TITLE, name);
                try { startActivityForResult(i, REQ_SAVE); } catch (Exception e) { pendingSave = null; }
            });
        }

        @JavascriptInterface
        public void openAppSettings() {
            ui.post(() -> {
                try {
                    startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + getPackageName())));
                } catch (Exception ignored) {}
            });
        }
    }
}
