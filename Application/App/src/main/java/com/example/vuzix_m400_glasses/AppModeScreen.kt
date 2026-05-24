package com.example.vuzix_m400_glasses

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.util.Log
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsFocusedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.wrapContentSize
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size as ComposeSize
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

private val NormalButtonColor = Color(0xFF7E57C2)
private val FocusedButtonColor = Color(0xFFD32F2F)

@Composable
fun AppModeScreen(
    pipeline: AppPipeline,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var statusText by remember { mutableStateOf("Starting...") }
    var fps by remember { mutableFloatStateOf(0f) }
    var detBox by remember { mutableStateOf<RectFBox?>(null) }
    var currentMode by remember { mutableStateOf(pipeline.getMode()) }
    var audioBytes by remember { mutableStateOf<ByteArray?>(null) }
    var audioMime by remember { mutableStateOf<String?>(null) }
    var audioId by remember { mutableStateOf<String?>(null) }
    var audioSampleRate by remember { mutableStateOf(24000) }
    var audioChannels by remember { mutableStateOf(1) }
    var audioEncoding by remember { mutableStateOf("pcm16") }
    var lastPlayedAudioId by remember { mutableStateOf("") }

    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }
    val mainExecutor = remember(context) { ContextCompat.getMainExecutor(context) }

    val sourceAspect = 16f / 9f

    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.PERFORMANCE
        }
    }

    val audioTrackHolder = remember { mutableStateOf<AudioTrack?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            cameraExecutor.shutdown()
            audioTrackHolder.value?.runCatching {
                stop()
                flush()
                release()
            }
            audioTrackHolder.value = null
        }
    }

    LaunchedEffect(previewView, lifecycleOwner) {
        startCamera(
            context = context,
            previewView = previewView,
            lifecycleOwner = lifecycleOwner,
            cameraExecutor = cameraExecutor,
            onFrame = { imageProxy ->
                val result = pipeline.processFrame(imageProxy)
                mainExecutor.execute {
                    statusText = result.displayText
                    fps = result.fps
                    detBox = result.box
                    currentMode = result.mode
                    audioBytes = result.audioBytes
                    audioMime = result.audioMime
                    audioId = result.audioId
                    audioSampleRate = result.audioSampleRate
                    audioChannels = result.audioChannels
                    audioEncoding = result.audioEncoding
                }
            }
        )
    }

    LaunchedEffect(audioId, audioBytes, audioEncoding, audioSampleRate, audioChannels) {
        val id = audioId ?: return@LaunchedEffect
        val bytes = audioBytes ?: return@LaunchedEffect
        val enc = audioEncoding

        if (id.isBlank()) return@LaunchedEffect
        if (id == lastPlayedAudioId) return@LaunchedEffect
        if (enc.isBlank()) return@LaunchedEffect
        if (bytes.isEmpty()) return@LaunchedEffect

        val ok = withContext(Dispatchers.IO) {
            playPcmAudio(
                audioBytes = bytes,
                sampleRate = audioSampleRate,
                channels = audioChannels,
                encoding = enc,
                holder = audioTrackHolder
            )
        }

        if (ok) {
            lastPlayedAudioId = id
        } else {
            Log.e("AUDIO_PCM", "Play PCM failed for audioId=$id")
        }
    }

    Column(Modifier.fillMaxSize()) {
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
        ) {
            AndroidView(
                factory = { previewView },
                modifier = Modifier.fillMaxSize()
            )

            Canvas(modifier = Modifier.fillMaxSize()) {
                val box = detBox
                if (box != null && currentMode == AppMode.MONEY) {
                    val viewW = size.width
                    val viewH = size.height
                    val viewAspect = viewW / viewH

                    val scaledW: Float
                    val scaledH: Float
                    val cropX: Float
                    val cropY: Float

                    if (viewAspect > sourceAspect) {
                        scaledW = viewW
                        scaledH = viewW / sourceAspect
                        cropX = 0f
                        cropY = (scaledH - viewH) / 2f
                    } else {
                        scaledH = viewH
                        scaledW = viewH * sourceAspect
                        cropY = 0f
                        cropX = (scaledW - viewW) / 2f
                    }

                    val left = box.x1 * scaledW - cropX
                    val top = box.y1 * scaledH - cropY
                    val right = box.x2 * scaledW - cropX
                    val bottom = box.y2 * scaledH - cropY

                    val drawLeft = left.coerceIn(0f, viewW)
                    val drawTop = top.coerceIn(0f, viewH)
                    val drawRight = right.coerceIn(0f, viewW)
                    val drawBottom = bottom.coerceIn(0f, viewH)

                    val w = drawRight - drawLeft
                    val h = drawBottom - drawTop

                    if (w > 1f && h > 1f) {
                        drawRect(
                            color = Color.Green,
                            topLeft = Offset(drawLeft, drawTop),
                            size = ComposeSize(w, h),
                            style = Stroke(width = 4f)
                        )
                    }
                }
            }

            Column(
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(12.dp)
            ) {
                Surface(tonalElevation = 4.dp) {
                    Text(
                        text = "FPS: ${String.format(Locale.US, "%.1f", fps)}",
                        modifier = Modifier.padding(8.dp)
                    )
                }

                Surface(
                    tonalElevation = 4.dp,
                    modifier = Modifier.padding(top = 8.dp)
                ) {
                    Text(
                        text = when (currentMode) {
                            AppMode.SAFETY -> "Mode: Safety"
                            AppMode.MONEY -> "Mode: Money"
                            AppMode.SCENE -> "Mode: Scene Description"
                        },
                        modifier = Modifier.padding(8.dp)
                    )
                }

                Surface(
                    tonalElevation = 4.dp,
                    modifier = Modifier.padding(top = 8.dp)
                ) {
                    Text(
                        text = statusText,
                        modifier = Modifier.padding(8.dp)
                    )
                }
            }

            Surface(
                tonalElevation = 4.dp,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(12.dp)
                    .wrapContentSize()
            ) {
                Text(
                    text = "V-Assist",
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                )
            }
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(12.dp)
        ) {
            when (currentMode) {
                AppMode.SAFETY -> {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        FocusColorButton(
                            text = "Money Mode",
                            onClick = {
                                pipeline.setMode(AppMode.MONEY)
                                currentMode = AppMode.MONEY
                                detBox = null
                                statusText = "Money Mode"
                            }
                        )

                        FocusColorButton(
                            text = "Scene Mode",
                            onClick = {
                                pipeline.setMode(AppMode.SCENE)
                                currentMode = AppMode.SCENE
                                detBox = null
                                statusText = "Scene Description Mode"
                            }
                        )
                    }
                }

                AppMode.MONEY -> {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        FocusColorButton(
                            text = "Finish -> Safety",
                            onClick = {
                                pipeline.backToSafetyMode()
                                currentMode = AppMode.SAFETY
                                detBox = null
                                statusText = "Back to Safety Mode"
                            }
                        )

                        FocusColorButton(
                            text = "Reset",
                            onClick = {
                                pipeline.reset()
                                fps = 0f
                                detBox = null
                                statusText = "reset"
                            }
                        )
                    }
                }

                AppMode.SCENE -> {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        FocusColorButton(
                            text = "Finish -> Safety",
                            onClick = {
                                pipeline.backToSafetyMode()
                                currentMode = AppMode.SAFETY
                                detBox = null
                                statusText = "Back to Safety Mode"
                            }
                        )

                        FocusColorButton(
                            text = "Describe Again",
                            onClick = {
                                pipeline.requestSceneRefresh()
                                detBox = null
                                statusText = "Dang mo ta lai..."
                            }
                        )

                        FocusColorButton(
                            text = "Reset",
                            onClick = {
                                pipeline.reset()
                                fps = 0f
                                detBox = null
                                statusText = "reset"
                            }
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun FocusColorButton(
    text: String,
    onClick: () -> Unit
) {
    val interactionSource = remember { MutableInteractionSource() }
    val isFocused by interactionSource.collectIsFocusedAsState()

    Button(
        onClick = onClick,
        interactionSource = interactionSource,
        colors = ButtonDefaults.buttonColors(
            containerColor = if (isFocused) FocusedButtonColor else NormalButtonColor,
            contentColor = Color.White
        ),
        border = BorderStroke(
            width = if (isFocused) 2.dp else 0.dp,
            color = if (isFocused) Color.White else Color.Transparent
        )
    ) {
        Text(text)
    }
}

private fun playPcmAudio(
    audioBytes: ByteArray,
    sampleRate: Int,
    channels: Int,
    encoding: String?,
    holder: MutableState<AudioTrack?>
): Boolean {
    return try {
        if (audioBytes.isEmpty()) {
            Log.e("AUDIO_PCM", "audioBytes is empty")
            return false
        }

        if (encoding == null || encoding.lowercase(Locale.ROOT) != "pcm16") {
            Log.e("AUDIO_PCM", "Unsupported encoding=$encoding")
            return false
        }

        val channelConfig = when (channels) {
            1 -> AudioFormat.CHANNEL_OUT_MONO
            2 -> AudioFormat.CHANNEL_OUT_STEREO
            else -> {
                Log.e("AUDIO_PCM", "Unsupported channels=$channels")
                return false
            }
        }

        val minBufferSize = AudioTrack.getMinBufferSize(
            sampleRate,
            channelConfig,
            AudioFormat.ENCODING_PCM_16BIT
        )

        if (minBufferSize == AudioTrack.ERROR || minBufferSize == AudioTrack.ERROR_BAD_VALUE) {
            Log.e("AUDIO_PCM", "getMinBufferSize failed, sampleRate=$sampleRate channels=$channels")
            return false
        }

        holder.value?.runCatching {
            stop()
            flush()
            release()
        }
        holder.value = null

        val track = AudioTrack(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                .build(),
            AudioFormat.Builder()
                .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                .setSampleRate(sampleRate)
                .setChannelMask(channelConfig)
                .build(),
            minBufferSize,
            AudioTrack.MODE_STREAM,
            AudioManager.AUDIO_SESSION_ID_GENERATE
        )

        if (track.state != AudioTrack.STATE_INITIALIZED) {
            Log.e("AUDIO_PCM", "AudioTrack init failed, sampleRate=$sampleRate minBufferSize=$minBufferSize")
            track.release()
            return false
        }

        holder.value = track
        track.play()

        var offset = 0
        while (offset < audioBytes.size) {
            val written = track.write(audioBytes, offset, audioBytes.size - offset)
            if (written < 0) {
                Log.e("AUDIO_PCM", "AudioTrack write failed, written=$written")
                track.stop()
                track.flush()
                track.release()
                holder.value = null
                return false
            }
            offset += written
        }

        track.stop()
        track.flush()
        track.release()
        holder.value = null
        true
    } catch (e: Exception) {
        Log.e("AUDIO_PCM", "playPcmAudio failed", e)
        false
    }
}

private fun startCamera(
    context: Context,
    previewView: PreviewView,
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
    cameraExecutor: ExecutorService,
    onFrame: (ImageProxy) -> Unit
) {
    val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
    cameraProviderFuture.addListener({
        val cameraProvider = cameraProviderFuture.get()

        val preview = Preview.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_16_9)
            .build()
            .also { it.setSurfaceProvider(previewView.surfaceProvider) }

        val analyzer = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_16_9)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
            .also {
                it.setAnalyzer(cameraExecutor) { imageProxy ->
                    try {
                        onFrame(imageProxy)
                    } finally {
                        imageProxy.close()
                    }
                }
            }

        val selector = CameraSelector.DEFAULT_BACK_CAMERA
        cameraProvider.unbindAll()
        cameraProvider.bindToLifecycle(lifecycleOwner, selector, preview, analyzer)
    }, ContextCompat.getMainExecutor(context))
}