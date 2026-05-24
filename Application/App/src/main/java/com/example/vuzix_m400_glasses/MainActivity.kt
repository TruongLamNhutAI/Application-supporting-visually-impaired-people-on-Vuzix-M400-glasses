package com.example.vuzix_m400_glasses

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.Text
import androidx.compose.runtime.mutableStateOf
import androidx.core.content.ContextCompat

class MainActivity : ComponentActivity() {

    private lateinit var pipeline: AppPipeline
    private val cameraGranted = mutableStateOf(false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        pipeline = AppPipeline(this)

        val requestCameraPermission = registerForActivityResult(
            ActivityResultContracts.RequestPermission()
        ) { granted ->
            cameraGranted.value = granted
        }

        cameraGranted.value = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED

        if (!cameraGranted.value) {
            requestCameraPermission.launch(Manifest.permission.CAMERA)
        }

        setContent {
            if (cameraGranted.value) {
                AppModeScreen(pipeline = pipeline)
            } else {
                Text("Need CAMERA permission")
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        pipeline.close()
    }
}