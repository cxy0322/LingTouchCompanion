package com.lingtouch.companion

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.BitmapFactory
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Android inference and JPEG decoding used by the native FindView worker. */
class FindRuntime {
    private val environment by lazy { OrtEnvironment.getEnvironment() }
    private var session: OrtSession? = null

    fun load(path: String, threads: Int) {
        close()
        OrtSession.SessionOptions().use { options ->
            if (threads > 0) options.setIntraOpNumThreads(threads)
            session = environment.createSession(path, options)
        }
    }

    fun predict(bytes: ByteArray, shape: LongArray): Array<Any> {
        val loaded = checkNotNull(session)
        val input = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer()
        OnnxTensor.createTensor(environment, input, shape).use { tensor ->
            loaded.run(mapOf(loaded.inputNames.single() to tensor)).use { result ->
                val output = result[0] as OnnxTensor
                val values = output.floatBuffer
                val data = ByteBuffer.allocate(values.remaining() * Float.SIZE_BYTES)
                    .order(ByteOrder.nativeOrder())
                data.asFloatBuffer().put(values)
                return arrayOf(output.info.shape, data.array())
            }
        }
    }

    fun decode(jpeg: ByteArray, width: Int, height: Int): ByteArray {
        val bitmap = checkNotNull(BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size))
        try {
            check(bitmap.width == width && bitmap.height == height)
            val pixels = IntArray(width * height)
            bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
            val rgba = ByteArray(pixels.size * 4)
            pixels.forEachIndexed { index, pixel ->
                rgba[index * 4] = (pixel ushr 16).toByte()
                rgba[index * 4 + 1] = (pixel ushr 8).toByte()
                rgba[index * 4 + 2] = pixel.toByte()
                rgba[index * 4 + 3] = 0xff.toByte()
            }
            return rgba
        } finally {
            bitmap.recycle()
        }
    }

    fun close() {
        session?.close()
        session = null
    }
}
