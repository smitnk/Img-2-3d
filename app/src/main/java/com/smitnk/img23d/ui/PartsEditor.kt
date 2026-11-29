package com.smitnk.img23d.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import com.smitnk.img23d.AppViewModel
import com.smitnk.img23d.data.Model
import com.smitnk.img23d.parts.EditMode
import com.smitnk.img23d.parts.PartsPhase
import com.smitnk.img23d.viewer.ModelView

/**
 * Select parts (tap): the model in the 3D viewer with a per-triangle colour overlay. Tap AI (tap a spot, pick small / medium / large,
 * Add as part), Brush add / remove, a parts list (bottom sheet) and Split. Editing state lives in [AppViewModel.partsEditor].
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PartsEditorScreen(m: Model, vm: AppViewModel, cb: AppCallbacks) {
    val ctl = vm.partsEditor
    val ui by ctl.ui.collectAsState()
    LaunchedEffect(m.id) { ctl.open(m) }
    var view by remember { mutableStateOf<ModelView?>(null) }
    var cursor by remember { mutableStateOf<Offset?>(null) }
    var sheet by rememberSaveable { mutableStateOf(false) }
    var splitDlg by rememberSaveable { mutableStateOf(false) }
    var pegs by rememberSaveable { mutableStateOf(true) }
    var pegSize by rememberSaveable { mutableStateOf(0.4f) }
    val density = LocalDensity.current
    val cs = MaterialTheme.colorScheme
    DisposableEffect(view) {
        val v = view
        if (v != null) ctl.overlaySink = { v.setFaceColors(it) }
        onDispose { ctl.overlaySink = null }
    }
    val ready = ui.phase == PartsPhase.Ready

    Column(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f).fillMaxWidth().padding(horizontal = 12.dp).clip(MaterialTheme.shapes.extraLarge)
            .background(androidx.compose.ui.graphics.Brush.verticalGradient(listOf(cs.surfaceContainerHigh, cs.surfaceContainerLowest)))) {
            val g = if (ui.faceCount > 0) ctl.mesh else null
            if (g == null) {
                if (ui.phase !is PartsPhase.Failed) CircularProgressIndicator(Modifier.align(Alignment.Center))
            } else {
                AndroidView(
                    factory = { ctx ->
                        ModelView(ctx).apply {
                            faceOverlay = true; doubleTapReset = false
                            load(g); picker = ctl.picker
                            view = this
                        }
                    },
                    update = { v ->
                        v.picker = ctl.picker
                        v.brushMode = ready && ui.mode != EditMode.TAP_AI
                        v.brushRadiusPx = with(density) { ui.brushDp.dp.toPx() }
                        v.onPick = { hit -> ctl.tap(hit) }
                        v.onBrush = { faces -> ctl.brush(faces) }
                        v.onBrushEnd = { ctl.endStroke() }
                        v.onBrushCursor = { x, y -> cursor = if (x.isNaN()) null else Offset(x, y) }
                    },
                    modifier = Modifier.fillMaxSize(),
                )
            }
            cursor?.let { c ->
                val r = with(density) { ui.brushDp.dp.toPx() }
                Canvas(Modifier.fillMaxSize()) { drawCircle(Color.White, r, c, style = Stroke(2.dp.toPx())) }
            }
            when (val ph = ui.phase) {
                is PartsPhase.Encoding -> Card(Modifier.align(Alignment.Center).padding(24.dp)) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Preparing the AI for this model (once)", style = MaterialTheme.typography.titleSmall)
                        if (ph.total > 0) LinearProgressIndicator(progress = { ph.step.toFloat() / ph.total }, Modifier.fillMaxWidth())
                        else LinearProgressIndicator(Modifier.fillMaxWidth())
                        Text(ph.text, style = MaterialTheme.typography.bodySmall)
                        Text("About a minute or two. You can look around the model meanwhile.", style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant)
                    }
                }
                is PartsPhase.Failed -> Card(Modifier.align(Alignment.Center).padding(24.dp)) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("Select parts failed", style = MaterialTheme.typography.titleSmall, color = cs.error)
                        Text(ph.message, style = MaterialTheme.typography.bodySmall, maxLines = 12, overflow = TextOverflow.Ellipsis)
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Button(onClick = { if (ui.faceCount > 0) ctl.retry() else ctl.open(m) }) { Text("Try again") }
                            TextButton(onClick = { cb.copy("Select parts error", ph.message) }) { Text("Copy") }
                        }
                    }
                }
                else -> Unit
            }
            if (ui.prompting) Row(Modifier.align(Alignment.TopStart).padding(12.dp).clip(MaterialTheme.shapes.large).background(cs.surfaceContainerHighest).padding(horizontal = 12.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                Spacer(Modifier.width(8.dp)); Text("AI is finding the part…", style = MaterialTheme.typography.labelMedium)
            }
            val hint = ui.notice ?: when {
                !ready -> null
                ui.mode == EditMode.TAP_AI && ui.candidates.isEmpty() && !ui.prompting -> "Tap a part of the model · drag to rotate · pinch to zoom"
                ui.mode == EditMode.BRUSH_ADD -> "Drag to paint into ${currentName(ui)} · two fingers rotate / zoom"
                ui.mode == EditMode.BRUSH_REMOVE -> "Drag to erase from ${currentName(ui)} · two fingers rotate / zoom"
                else -> null
            }
            if (hint != null) Text(hint, Modifier.align(Alignment.BottomCenter).padding(8.dp).clip(MaterialTheme.shapes.medium).background(cs.surface.copy(alpha = 0.7f))
                .clickable { ctl.dismissNotice() }.padding(horizontal = 10.dp, vertical = 4.dp),
                style = MaterialTheme.typography.labelSmall, color = if (ui.notice != null) cs.error else cs.onSurfaceVariant)
        }

        Column(Modifier.padding(horizontal = 12.dp, vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                EditMode.entries.forEach { mode ->
                    FilterChip(selected = ui.mode == mode, onClick = { ctl.setMode(mode) }, label = { Text(mode.label) }, enabled = ready)
                }
            }
            if (ui.mode == EditMode.TAP_AI && ui.candidates.isNotEmpty()) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(Modifier.weight(1f).horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ui.candidates.forEachIndexed { i, c ->
                        FilterChip(selected = ui.candidate == i, onClick = { ctl.chooseCandidate(i) }, label = { Text("${c.label} · ${"%,d".format(c.faces)}") })
                    }
                }
                Button(onClick = ctl::addCandidate) { Text("Add as part") }
                IconButton(onClick = ctl::clearCandidates) { Icon(Icons.Rounded.Close, "Discard") }
            }
            if (ui.mode != EditMode.TAP_AI) LabeledSlider("Brush size", ui.brushDp, 8f..80f, "%.0f dp") { ctl.setBrushDp(it) }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                OutlinedButton(onClick = ctl::undo, enabled = ui.canUndo, modifier = Modifier.heightIn(min = 48.dp)) { Text("Undo") }
                FilledTonalButton(onClick = { sheet = true }, enabled = ready, modifier = Modifier.weight(1f).heightIn(min = 48.dp)) { Text("Parts (${ui.parts.size})") }
                Button(onClick = { splitDlg = true }, enabled = ready && !ui.prompting && ui.parts.any { it.faces > 0 }, modifier = Modifier.heightIn(min = 48.dp)) { Text("Split") }
            }
        }
    }

    if (sheet) {
        ModalBottomSheet(onDismissRequest = { sheet = false }, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
            val checked = remember { mutableStateListOf<Int>() }
            checked.removeAll { id -> ui.parts.none { it.id == id } }
            Column(Modifier.navigationBarsPadding().padding(horizontal = 16.dp, vertical = 4.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Parts", style = MaterialTheme.typography.titleLarge)
                if (ui.parts.isEmpty()) Text("No parts yet. Tap the model (Tap AI) or paint with a brush.", style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
                LazyColumn(Modifier.heightIn(max = 420.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    items(ui.parts, key = { it.id }) { p ->
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Box(Modifier.size(36.dp).clip(CircleShape).background(Color(p.color))
                                .border(if (p.id == ui.current) BorderStroke(3.dp, cs.onSurface) else BorderStroke(0.dp, Color.Transparent), CircleShape)
                                .clickable(onClickLabel = "Edit ${p.name} with the brush") { ctl.select(p.id) })
                            var text by remember(p.id) { mutableStateOf(p.name) }
                            OutlinedTextField(text, { text = it.take(40); ctl.rename(p.id, text) }, Modifier.weight(1f), singleLine = true,
                                textStyle = MaterialTheme.typography.bodyMedium, supportingText = { Text("%,d faces${if (p.id == ui.current) " · editing" else ""}".format(p.faces)) })
                            Checkbox(checked = p.id in checked, onCheckedChange = { on -> if (on) checked.add(p.id) else checked.remove(p.id) })
                            IconButton(onClick = { ctl.delete(p.id) }) { Icon(Icons.Rounded.Delete, "Delete ${p.name}", tint = cs.error) }
                        }
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilledTonalButton(onClick = { val (a, b) = checked.toList(); ctl.merge(a, b); checked.clear() }, enabled = checked.size == 2, modifier = Modifier.heightIn(min = 48.dp)) {
                        Text("Merge selected (${checked.size}/2)")
                    }
                    TextButton(onClick = { sheet = false }) { Text("Done") }
                }
                Spacer(Modifier.size(8.dp))
            }
        }
    }

    if (splitDlg) AlertDialog(
        onDismissRequest = { splitDlg = false }, title = { Text("Split into parts") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                val total = ui.parts.sumOf { it.faces }
                Text("${ui.parts.count { it.faces > 0 }} parts picked, ${"%.0f".format(100.0 * total / ui.faceCount.coerceAtLeast(1))}% of the model. Saved as a new model, \"${m.name} parts\", " +
                    "with a ZIP of one closed (watertight) GLB per part. This model is not changed.", style = MaterialTheme.typography.bodySmall)
                ToggleRow("Add pegs", "A peg on the smaller part and a matching hole in its neighbour, at the biggest joints", pegs) { pegs = it }
                if (pegs) LabeledSlider("Peg size (of the joint)", pegSize, 0.2f..0.6f, "%.2f", steps = 7) { pegSize = it }
            }
        },
        confirmButton = { TextButton(onClick = { splitDlg = false; ctl.labelsJson()?.let { vm.splitParts(m, it, pegs, pegSize) } }) { Text("Split") } },
        dismissButton = { TextButton(onClick = { splitDlg = false }) { Text("Cancel") } },
    )
}

private fun currentName(ui: com.smitnk.img23d.parts.PartsUi) = ui.parts.firstOrNull { it.id == ui.current }?.name ?: "a new part"
