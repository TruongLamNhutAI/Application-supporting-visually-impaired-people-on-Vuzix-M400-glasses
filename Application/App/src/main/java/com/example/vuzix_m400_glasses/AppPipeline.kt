package com.example.vuzix_m400_glasses

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Rect
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import androidx.camera.core.ImageProxy
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

enum class AppMode(val serverValue: String) {
    SAFETY("safety"),
    MONEY("money"),
    SCENE("scene")
}

data class VisionResult(
    val displayText: String,
    val fps: Float,
    val box: RectFBox? = null,
    val mode: AppMode = AppMode.SAFETY,
    val audioBytes: ByteArray? = null,
    val audioMime: String? = null,
    val audioId: String? = null,
    val audioSampleRate: Int = 16000,
    val audioChannels: Int = 1,
    val audioEncoding: String = "pcm16"
)

data class RectFBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val conf: Float,
    val clsIdx: Int = 0,
    val clsName: String = "object"
)

private data class ServerSnapshot(
    val text: String = "waiting server",
    val box: RectFBox? = null,
    val updatedAtMs: Long = 0L,
    val audioBytes: ByteArray? = null,
    val audioMime: String? = null,
    val audioId: String? = null,
    val audioSampleRate: Int = 24000,
    val audioChannels: Int = 1,
    val audioEncoding: String = "pcm16"
)

class AppPipeline(
    private val context: Context,
) {
    // SỬA IP SERVER CHO ĐÚNG MÁY TÍNH CỦA BẠN
    private val serverUrl = "http://10.157.190.112:8000/infer"
    private val clientId = "m400_01"

    private val sendEveryN = 2
    private val sendWidth = 640
    private val sendHeight = 360
    private val jpegQuality = 80
    private val staleResultMs = 20000L

    private val converter = YuvToRgbConverter(context)
    private var cameraBitmap: Bitmap? = null
    private var sendBitmap: Bitmap? = null
    private var sendCanvas: Canvas? = null

    private val http = OkHttpClient.Builder()
        .connectTimeout(3, TimeUnit.SECONDS)
        .readTimeout(25, TimeUnit.SECONDS)
        .writeTimeout(25, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .build()

    private val inFlight = AtomicBoolean(false)
    private val forceSceneRefresh = AtomicBoolean(false)

    @Volatile
    private var currentMode: AppMode = AppMode.SAFETY

    @Volatile
    private var snapshot = ServerSnapshot(text = "Safety Mode")

    private var frameCount = 0
    private var lastTimeMs = 0L
    private var fps = 0f

    fun getMode(): AppMode = currentMode

    fun setMode(mode: AppMode) {
        if (currentMode == mode) return
        currentMode = mode
        inFlight.set(false)
        forceSceneRefresh.set(false)
        snapshot = ServerSnapshot(
            text = when (mode) {
                AppMode.SAFETY -> "Safety Mode"
                AppMode.MONEY -> "Money Mode"
                AppMode.SCENE -> "Scene Description Mode"
            }
        )
    }

    fun backToSafetyMode() {
        setMode(AppMode.SAFETY)
    }

    fun requestSceneRefresh() {
        if (currentMode == AppMode.SCENE) {
            forceSceneRefresh.set(true)
            snapshot = snapshot.copy(text = "Dang mo ta lai...")
        }
    }

    fun reset() {
        frameCount = 0
        lastTimeMs = 0L
        fps = 0f
        inFlight.set(false)
        forceSceneRefresh.set(false)
        snapshot = ServerSnapshot(
            text = when (currentMode) {
                AppMode.SAFETY -> "Safety Mode reset"
                AppMode.MONEY -> "Money Mode reset"
                AppMode.SCENE -> "Scene Description Mode reset"
            }
        )
    }

    fun close() {
        http.dispatcher.executorService.shutdown()
        http.connectionPool.evictAll()
    }

    fun processFrame(imageProxy: ImageProxy): VisionResult {
        val nowMs = SystemClock.elapsedRealtime()
        updateFps(nowMs)
        frameCount++

        val modeNow = currentMode

        val frameBmp = getOrCreateCameraBitmap(imageProxy.width, imageProxy.height)
        converter.yuvToRgb(imageProxy, frameBmp)

        if (frameCount % sendEveryN == 0 && inFlight.compareAndSet(false, true)) {
            try {
                val scaled = getOrCreateSendBitmap()
                val canvas = sendCanvas
                if (canvas != null) {
                    canvas.drawBitmap(frameBmp, null, Rect(0, 0, sendWidth, sendHeight), null)
                    val jpegBytes = bitmapToJpeg(scaled, jpegQuality)
                    postFrameAsync(jpegBytes, modeNow)
                } else {
                    inFlight.set(false)
                }
            } catch (t: Throwable) {
                inFlight.set(false)
                snapshot = snapshot.copy(text = "prepare failed: ${t.message ?: "unknown"}")
                Log.e("AppPipeline", "prepare frame failed", t)
            }
        }

        val cur = snapshot
        val isStale = cur.updatedAtMs > 0L && (nowMs - cur.updatedAtMs > staleResultMs)

        val text = if (isStale) {
            when (modeNow) {
                AppMode.SAFETY -> "Safety server timeout"
                AppMode.MONEY -> "Money server timeout"
                AppMode.SCENE -> "Scene server timeout"
            }
        } else {
            cur.text
        }

        return VisionResult(
            displayText = text,
            fps = fps,
            box = if (isStale) null else cur.box,
            mode = modeNow,
            audioBytes = if (isStale) null else cur.audioBytes,
            audioMime = if (isStale) null else cur.audioMime,
            audioId = if (isStale) null else cur.audioId,
            audioSampleRate = cur.audioSampleRate,
            audioChannels = cur.audioChannels,
            audioEncoding = cur.audioEncoding
        )
    }

    private fun postFrameAsync(jpegBytes: ByteArray, mode: AppMode) {
        val shouldForceSceneRefresh = if (mode == AppMode.SCENE) {
            forceSceneRefresh.getAndSet(false)
        } else {
            false
        }

        val bodyBuilder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("client_id", clientId)
            .addFormDataPart("mode", mode.serverValue)
            .addFormDataPart(
                "image",
                "frame.jpg",
                jpegBytes.toRequestBody("image/jpeg".toMediaType())
            )

        if (mode == AppMode.SCENE) {
            bodyBuilder.addFormDataPart(
                "force_refresh",
                if (shouldForceSceneRefresh) "1" else "0"
            )
        }

        val request = Request.Builder()
            .url(serverUrl)
            .post(bodyBuilder.build())
            .build()

        http.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                inFlight.set(false)
                snapshot = snapshot.copy(text = "server err: ${e.message ?: "io"}")
                Log.e("AppPipeline", "server call failed", e)
            }

            override fun onResponse(call: Call, response: Response) {
                inFlight.set(false)
                response.use {
                    if (!response.isSuccessful) {
                        snapshot = snapshot.copy(text = "server http ${response.code}")
                        return
                    }

                    val bodyString = response.body?.string()
                    if (bodyString.isNullOrBlank()) {
                        snapshot = snapshot.copy(text = "empty server response")
                        return
                    }

                    try {
                        val json = JSONObject(bodyString)

                        val text = json.optString("text", "no text")
                        val detConf = json.optDouble("det_conf", 0.0).toFloat()
                        val clsConf = json.optDouble("cls_conf", 0.0).toFloat()
                        val label = json.optString("label", "object")

                        val boxJson = json.optJSONObject("bbox")
                        val box = if (boxJson != null && mode == AppMode.MONEY) {
                            RectFBox(
                                x1 = boxJson.optDouble("x1", 0.0).toFloat(),
                                y1 = boxJson.optDouble("y1", 0.0).toFloat(),
                                x2 = boxJson.optDouble("x2", 0.0).toFloat(),
                                y2 = boxJson.optDouble("y2", 0.0).toFloat(),
                                conf = detConf,
                                clsName = label
                            )
                        } else {
                            null
                        }

                        val audioBase64 = json.optString("audio_base64", "")
                        val audioMime = json.optString("audio_mime", "")
                        val audioId = json.optString("audio_id", "")
                        val audioSampleRate = json.optInt("audio_sample_rate", 24000)
                        val audioChannels = json.optInt("audio_channels", 1)
                        val audioEncoding = json.optString("audio_encoding", "pcm16")

                        val audioBytes = if (audioBase64.isNotBlank() && audioId.isNotBlank()) {
                            try {
                                Base64.decode(audioBase64, Base64.DEFAULT)
                            } catch (e: Exception) {
                                Log.e("AppPipeline", "audio base64 decode failed", e)
                                null
                            }
                        } else {
                            null
                        }

                        val finalText = when (mode) {
                            AppMode.MONEY -> {
                                "$text | det=${"%.2f".format(detConf)} cls=${"%.2f".format(clsConf)}"
                            }
                            AppMode.SAFETY -> text
                            AppMode.SCENE -> text
                        }

                        snapshot = ServerSnapshot(
                            text = finalText,
                            box = box,
                            updatedAtMs = SystemClock.elapsedRealtime(),
                            audioBytes = audioBytes,
                            audioMime = if (audioMime.isBlank()) null else audioMime,
                            audioId = if (audioId.isBlank()) null else audioId,
                            audioSampleRate = audioSampleRate,
                            audioChannels = audioChannels,
                            audioEncoding = if (audioEncoding.isBlank()) "pcm16" else audioEncoding
                        )
                    } catch (t: Throwable) {
                        snapshot = snapshot.copy(text = "parse err: ${t.message ?: "json"}")
                        Log.e("AppPipeline", "parse response failed", t)
                    }
                }
            }
        })
    }

    private fun getOrCreateCameraBitmap(w: Int, h: Int): Bitmap {
        val cur = cameraBitmap
        if (cur == null || cur.width != w || cur.height != h) {
            cameraBitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        }
        return cameraBitmap!!
    }

    private fun getOrCreateSendBitmap(): Bitmap {
        val cur = sendBitmap
        if (cur == null || cur.width != sendWidth || cur.height != sendHeight) {
            sendBitmap = Bitmap.createBitmap(sendWidth, sendHeight, Bitmap.Config.ARGB_8888)
            sendCanvas = Canvas(sendBitmap!!)
        }
        return sendBitmap!!
    }

    private fun bitmapToJpeg(bitmap: Bitmap, quality: Int): ByteArray {
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, quality, out)
        return out.toByteArray()
    }

    private fun updateFps(nowMs: Long) {
        if (lastTimeMs != 0L) {
            val dt = (nowMs - lastTimeMs).coerceAtLeast(1L)
            val inst = 1000f / dt
            fps = if (fps == 0f) inst else (0.9f * fps + 0.1f * inst)
        }
        lastTimeMs = nowMs
    }
}