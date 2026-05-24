package com.example.vuzix_m400_glasses

import android.content.Context
import android.graphics.Bitmap
import android.renderscript.Allocation
import android.renderscript.Element
import android.renderscript.RenderScript
import android.renderscript.ScriptIntrinsicYuvToRGB
import androidx.camera.core.ImageProxy

class YuvToRgbConverter(context: Context) {

    private val rs: RenderScript = RenderScript.create(context)
    private val scriptYuvToRgb: ScriptIntrinsicYuvToRGB =
        ScriptIntrinsicYuvToRGB.create(rs, Element.U8_4(rs))

    private var yuvBuffer: ByteArray? = null
    private var inputAllocation: Allocation? = null
    private var outputAllocation: Allocation? = null

    fun yuvToRgb(image: ImageProxy, output: Bitmap) {
        val yuvBytes = imageToNv21(image)

        if (inputAllocation == null || inputAllocation!!.bytesSize != yuvBytes.size) {
            inputAllocation = Allocation.createSized(rs, Element.U8(rs), yuvBytes.size)
        }

        if (outputAllocation == null || outputAllocation!!.type.x != output.width || outputAllocation!!.type.y != output.height) {
            outputAllocation = Allocation.createFromBitmap(rs, output)
        }

        inputAllocation!!.copyFrom(yuvBytes)
        scriptYuvToRgb.setInput(inputAllocation)
        scriptYuvToRgb.forEach(outputAllocation)
        outputAllocation!!.copyTo(output)
    }

    private fun imageToNv21(image: ImageProxy): ByteArray {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()

        val out = yuvBuffer
        val nv21 = if (out == null || out.size != ySize + uSize + vSize) {
            ByteArray(ySize + uSize + vSize).also { yuvBuffer = it }
        } else out

        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)

        return nv21
    }
}