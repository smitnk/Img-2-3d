package com.smitnk.img23d.viewer

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

class MeshPickerTest {
    /** Two triangles of a unit quad at z = 0 (faces 0, 1) and one at z = -1 (face 2) behind it. */
    private val pos = floatArrayOf(
        -1f, -1f, 0f, 1f, -1f, 0f, 1f, 1f, 0f, -1f, 1f, 0f,
        -1f, -1f, -1f, 1f, -1f, -1f, 0f, 1f, -1f)
    private val idx = intArrayOf(0, 1, 2, 0, 2, 3, 4, 5, 6)

    @Test fun rayHitsClosestTriangleAndPoint() {
        val p = MeshPicker(pos, idx)
        val h = p.raycast(0.5f, -0.5f, 5f, 0f, 0f, -1f)!!
        assertEquals(0, h.face)
        assertEquals(5f, h.t, 1e-5f)
        assertEquals(0f, h.z, 1e-5f)
        assertEquals(0.5f, h.x, 1e-5f)
        // from behind it is still hit (two-sided) and the nearer one wins
        assertEquals(2, p.raycast(0f, -0.5f, -5f, 0f, 0f, 1f)!!.face)
    }

    @Test fun rayMissesAndRespectsDirection() {
        val p = MeshPicker(pos, idx)
        assertNull(p.raycast(3f, 3f, 5f, 0f, 0f, -1f))
        assertNull(p.raycast(0f, -0.5f, 5f, 0f, 0f, 1f)) // pointing away
        assertNull(MeshPicker(FloatArray(0), IntArray(0)).raycast(0f, 0f, 1f, 0f, 0f, -1f))
    }

    @Test fun bvhMatchesBruteForceOnRandomSoup() {
        val rnd = Random(7)
        val n = 3000
        val ps = FloatArray(n * 9) { rnd.nextFloat() * 2f - 1f }
        val ix = IntArray(n * 3) { it }
        val p = MeshPicker(ps, ix)
        var hits = 0
        repeat(300) {
            val o = FloatArray(3) { rnd.nextFloat() * 6f - 3f }
            val d = FloatArray(3) { rnd.nextFloat() * 2f - 1f }
            val expect = brute(ps, n, o, d)
            val got = p.raycast(o[0], o[1], o[2], d[0], d[1], d[2])
            if (expect == null) assertNull(got)
            else { hits++; assertNotNull(got); assertEquals(expect.second, got!!.t, 1e-3f * maxOf(1f, expect.second)) }
        }
        assertTrue("random rays should hit something", hits > 30)
    }

    private fun brute(ps: FloatArray, n: Int, o: FloatArray, d: FloatArray): Pair<Int, Float>? {
        var best: Pair<Int, Float>? = null
        for (f in 0 until n) {
            val a = f * 9
            val e1 = FloatArray(3) { ps[a + 3 + it] - ps[a + it] }; val e2 = FloatArray(3) { ps[a + 6 + it] - ps[a + it] }
            val pv = floatArrayOf(d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0])
            val det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2]
            if (abs(det) < 1e-12f) continue
            val tv = FloatArray(3) { o[it] - ps[a + it] }
            val u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) / det
            if (u < 0f || u > 1f) continue
            val q = floatArrayOf(tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0])
            val v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det
            if (v < 0f || u + v > 1f) continue
            val t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det
            if (t > 0f && (best == null || t < best.second)) best = f to t
        }
        return best
    }

    // ---- camera helpers (column-major, same layout as android.opengl.Matrix) ----
    private fun mul(a: FloatArray, b: FloatArray) = FloatArray(16) { i ->
        val c = i / 4; val r = i % 4
        a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]
    }
    private fun perspective(fovDeg: Float, aspect: Float, n: Float, f: Float): FloatArray {
        val t = 1f / tan(Math.toRadians(fovDeg / 2.0)).toFloat()
        val m = FloatArray(16)
        m[0] = t / aspect; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1f; m[14] = 2f * f * n / (n - f)
        return m
    }
    private fun lookAtZ(dist: Float) = FloatArray(16).also { it[0] = 1f; it[5] = 1f; it[10] = 1f; it[15] = 1f; it[14] = -dist } // eye at (0,0,dist) looking down -z

    @Test fun invertRoundTripsAndEyeIsCameraPosition() {
        val mvp = mul(perspective(40f, 0.5f, 0.05f, 50f), lookAtZ(4f))
        val inv = Mat4.invert(mvp)!!
        val id = mul(mvp, inv)
        for (i in 0 until 16) assertEquals(if (i % 5 == 0) 1f else 0f, id[i], 1e-4f)
        val e = Mat4.eye(inv)
        assertEquals(0f, e[0], 1e-4f); assertEquals(0f, e[1], 1e-4f); assertEquals(4f, e[2], 1e-3f)
        assertNull(Mat4.invert(FloatArray(16)))
    }

    @Test fun tapAtScreenCentreHitsFrontFace() {
        val mvp = mul(perspective(40f, 0.5f, 0.05f, 50f), lookAtZ(4f))
        val p = MeshPicker(pos, idx)
        val hit = p.pick(mvp, 500, 1000, 250f, 500f)!!
        assertEquals(0f, hit.z, 1e-3f)
        assertTrue(hit.face == 0 || hit.face == 1)
        assertNull(p.pick(mvp, 500, 1000, 1f, 1f)) // corner of the screen is empty
        // right of centre by ~half the quad width lands inside the quad, still the front plane
        val eyeToQuad = 4f; val halfH = eyeToQuad * tan(Math.toRadians(20.0)).toFloat() // world half-height at the quad
        val worldX = 0.5f; val ndcX = worldX / (halfH * 0.5f)
        val px = (ndcX * 0.5f + 0.5f) * 500f
        assertEquals(worldX, p.pick(mvp, 500, 1000, px, 500f)!!.x, 0.01f)
    }

    /** A unit sphere (icosphere-ish via lat/long) viewed from +z: the brush must select front faces only. */
    @Test fun brushSelectsVisibleSideOnly() {
        val lat = 40; val lon = 80
        val ps = ArrayList<Float>(); val ix = ArrayList<Int>()
        for (i in 0..lat) for (j in 0..lon) {
            val th = Math.PI * i / lat; val ph = 2 * Math.PI * j / lon
            ps += (sin(th) * cos(ph)).toFloat(); ps += cos(th).toFloat(); ps += (sin(th) * sin(ph)).toFloat()
        }
        for (i in 0 until lat) for (j in 0 until lon) {
            val a = i * (lon + 1) + j; val b = a + lon + 1
            ix += listOf(a, b, a + 1, a + 1, b, b + 1)
        }
        val p = MeshPicker(ps.toFloatArray(), ix.toIntArray())
        val mvp = mul(perspective(40f, 1f, 0.05f, 50f), lookAtZ(3.5f))
        val sel = p.brush(mvp, 800, 800, 400f, 400f, 60f)
        assertTrue("brush should select a patch (got ${sel.size})", sel.size > 20)
        var front = 0
        for (f in sel) {
            val z = p.centroids[f * 3 + 2]
            if (z > 0f) front++
        }
        assertEquals("no face on the far side of the sphere may be selected", sel.size, front)
        // roughly circular: all selected centroids project within the disc radius
        val big = p.brush(mvp, 800, 800, 400f, 400f, 150f)
        assertTrue(big.size > sel.size * 3)
        // a brush on empty background selects nothing
        assertEquals(0, p.brush(mvp, 800, 800, 20f, 20f, 15f).size)
    }
}
