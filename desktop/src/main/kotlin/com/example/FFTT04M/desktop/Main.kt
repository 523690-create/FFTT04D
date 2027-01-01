package com.example.FFTT04M.desktop

import com.example.FFTT04M.desktop.cough.CoughEvent
import com.example.FFTT04M.desktop.fractionation.*
import javax.swing.*
import javax.swing.filechooser.FileNameExtensionFilter
import java.awt.*
import java.io.File
import kotlin.concurrent.thread

fun main() {
    SwingUtilities.invokeLater {
        AnalyzerWindow().isVisible = true
    }
}

class AnalyzerWindow : JFrame("Cough Analysis Desktop") {
    private var selectedDataset: Dataset? = null
    private var datasetPath = ""
    private var isAnalyzing = false
    private val recordings = mutableListOf<AudioRecording>()
    private val engine = ParallelCoughAnalyzer()
    private var lastResults: List<ParallelCoughAnalyzer.ClipResult> = emptyList()

    private val statusLabel = JLabel("Ready")
    private val recordingsList = JList<String>(DefaultListModel())
    private val recordingsGrid = RecordingsGridPanel()
    private lateinit var recordingsHostPanel: JPanel   // where the grid docks in the main window
    private var recordingsPopout: JFrame? = null
    private val breakouts = mutableListOf<JFrame>()    // independent recordings windows (ALLDATA vs downloaded, side by side)
    // Active tasks each get their own bar stacked here, so concurrent passes don't fight one bar.
    private val progressStack = JPanel().apply { layout = BoxLayout(this, BoxLayout.Y_AXIS) }
    private val analysisResultsArea = JTextArea(10, 60)

    private lateinit var buildAllDataButton: JButton
    @Volatile private var buildingAllData = false

    private lateinit var fftButton: JButton
    private lateinit var cwtCpuButton: JButton
    private lateinit var cwtGpuButton: JButton
    // Per-button cancel flags: each image pass runs independently so CPU and GPU CWT (and FFT) can
    // run concurrently — the GPU offloads its FFTs while the CPU cores keep working on the others.
    private val imagingTokens =
        java.util.concurrent.ConcurrentHashMap<JButton, java.util.concurrent.atomic.AtomicBoolean>()

    private lateinit var isolateButton: JButton
    @Volatile private var isolating = false
    private val isolatingToken = java.util.concurrent.atomic.AtomicBoolean(false)

    private lateinit var squiggleButton: JButton
    @Volatile private var sweeping = false
    private val sweepToken = java.util.concurrent.atomic.AtomicBoolean(false)

    private val fractionateTokens =
        java.util.concurrent.ConcurrentHashMap<JButton, java.util.concurrent.atomic.AtomicBoolean>()

    init {
        defaultCloseOperation = EXIT_ON_CLOSE
        size = Dimension(1000, 700)
        setLocationRelativeTo(null)

        val panel = JPanel(BorderLayout(10, 10))
        panel.border = BorderFactory.createEmptyBorder(10, 10, 10, 10)

        // Title row: name on the left, the per-build version letter right-adjusted (magenta, to
        // match the mobile launcher-icon letter — see BuildInfo / generateVersionLetter).
        val titleBar = JPanel(BorderLayout())
        val titleLabel = JLabel("Cough Analysis Desktop — Tier-1 DSP, ${engine.workers} cores")
        titleLabel.font = Font("Dialog", Font.BOLD, 24)
        titleBar.add(titleLabel, BorderLayout.WEST)
        BuildInfo.versionLetter.takeIf { it.isNotEmpty() }?.let { letter ->
            val letterLabel = JLabel(letter)
            letterLabel.font = Font("Dialog", Font.BOLD, 24)
            letterLabel.foreground = Color(0xFF, 0x00, 0xFF)   // magenta, like the launcher letter
            letterLabel.border = BorderFactory.createEmptyBorder(0, 12, 0, 8)
            letterLabel.toolTipText = "Build version letter"
            titleBar.add(letterLabel, BorderLayout.EAST)
        }
        panel.add(titleBar, BorderLayout.NORTH)

        // Central panel with split view
        val centerPanel = JSplitPane(JSplitPane.HORIZONTAL_SPLIT)

        // Left: Controls and list
        val leftPanel = JPanel(BorderLayout(5, 5))

        // Dataset selection buttons
        // GridLayout (not FlowLayout): a BorderLayout NORTH region only grants a component its
        // preferred height, and FlowLayout reports a single row — extra wrapped buttons get clipped.
        // GridLayout's preferred height counts every row, so all buttons stay visible.
        val buttonPanel = JPanel(GridLayout(0, 2, 6, 6))
        buttonPanel.add(createButton("Load Cough Dataset 1") {
            val dir = pickDirectory("Select Cough Dataset 1 folder (holds public_dataset\\)",
                "coughDataset1", "H:\\cough dataset 1") ?: return@createButton
            datasetPath = dir.absolutePath
            selectedDataset = Dataset.COUGH_DATASET_1
            loadDataset()
        })
        buttonPanel.add(createButton("Load ESC-50") {
            val dir = pickDirectory("Select ESC-50 folder (holds audio\\ and meta\\esc50.csv)",
                "esc50", "H:\\ESC-50-master") ?: return@createButton
            datasetPath = dir.absolutePath
            selectedDataset = Dataset.ESC_50
            loadDataset()
        })
        buttonPanel.add(createButton("Load Coswara") {
            val dir = pickDirectory("Select Coswara folder (holds YYYYMMDD date folders)",
                "coswara", "H:\\Coswara-Data-master") ?: return@createButton
            datasetPath = dir.absolutePath
            selectedDataset = Dataset.COSWARA
            loadDataset()
        })
        buttonPanel.add(createButton("Request from USB Device") {
            loadFromUsb()
        })
        // Ingest USB-imported manual-comment clips into the training corpus, then auto-retrain the
        // gold-standard codebook (HuBERT K=256, codebook-only so it's fast).
        buttonPanel.add(createButton("Ingest → Retrain") {
            ingestAndRetrain()
        })
        // Load the consolidated ALLDATA corpus (metadata.csv-aware) — the input for the joint codebook.
        buttonPanel.add(createButton("Load ALLDATA") {
            val dir = pickDirectory("Select the ALLDATA folder (built via Build ALLDATA)",
                "allDataIn", Workspace.repoRoot?.resolve("ALLDATA")?.absolutePath ?: "ALLDATA") ?: return@createButton
            loadAllDataFolder(dir)
        })
        // Load any folder of WAVs (e.g. mobile/USB device recordings) so they run through the SAME
        // fractionation/analysis pipeline as ALLDATA — for direct comparison. Defaults to the
        // device-import location; recurses; picks up <base>.json / <base>.txt sidecars if present.
        buttonPanel.add(createButton("Load Folder (device)…") {
            val dir = pickDirectory("Select a folder of recordings (e.g. device/USB import) to analyze",
                "loadFolder", Workspace.dir("usb_import").absolutePath) ?: return@createButton
            val list = DatasetLoader.loadFolder(dir, "device:${dir.name}")
            if (list.isEmpty()) { showStatus("No .wav files found under ${dir.name}"); return@createButton }
            recordings.clear(); recordings.addAll(list); updateRecordingsList()
            showStatus("Loaded ${list.size} recording(s) from ${dir.name} — run any analysis to compare with ALLDATA")
        })
        // Open a collection in its OWN window (so ALLDATA and downloaded clips can sit side by side).
        buttonPanel.add(createButton("ALLDATA ⇱ window") {
            val dir = pickDirectory("Select the ALLDATA folder to open in its own window",
                "allDataIn", Workspace.repoRoot?.resolve("ALLDATA")?.absolutePath ?: "ALLDATA") ?: return@createButton
            thread {
                showStatus("Loading ALLDATA into a new window…")
                val list = DatasetLoader.loadAllData(dir)
                if (list.isEmpty()) { showStatus("No metadata.csv/WAVs under ${dir.name}"); return@thread }
                openBreakout("ALLDATA — ${list.size} clips", list)
                showStatus("ALLDATA opened in its own window (${list.size} clips)")
            }
        })
        buttonPanel.add(createButton("Folder ⇱ window…") {
            val dir = pickDirectory("Select a folder (e.g. downloaded clips) to open in its own window",
                "breakoutFolder", Workspace.dir("usb_import").absolutePath) ?: return@createButton
            thread {
                showStatus("Loading ${dir.name} into a new window…")
                val list = DatasetLoader.loadFolder(dir, "win:${dir.name}")
                if (list.isEmpty()) { showStatus("No .wav files found under ${dir.name}"); return@thread }
                openBreakout("${dir.name} — ${list.size} clips", list)
                showStatus("${dir.name} opened in its own window (${list.size} clips)")
            }
        })
        // Third breakout: our harvested cough SEGMENTS. Pops a bucket chooser so ONE bucket opens per
        // window, each loaded NON-recursively — so "found_in_other (kept)" shows only the verified coughs,
        // not the 50k+ in its _rejected_lowP subfolder (offered as its own bucket).
        buttonPanel.add(createButton("Harvest ⇱ window") { openHarvestBucket() })
        // Phoneme-FFT atlas: each codebook phoneme's average FFT spectrum + exemplar spectrogram, by class.
        buttonPanel.add(createButton("Phoneme FFT ⇱ window") { PhonemeFftAtlas.show(this) })
        buildAllDataButton = createButton("Build ALLDATA") { onBuildAllData() }
        buttonPanel.add(buildAllDataButton)
        // Secondary image passes over a ready ALLDATA folder (resumable; skip clips already imaged).
        // The separate CPU/GPU wavelet buttons double as a live CPU-vs-GPU benchmark.
        fftButton = createButton(ImageBatch.Mode.FFT.button) { onGenerateImages(ImageBatch.Mode.FFT, fftButton) }
        cwtCpuButton = createButton(ImageBatch.Mode.CWT_CPU.button) { onGenerateImages(ImageBatch.Mode.CWT_CPU, cwtCpuButton) }
        cwtGpuButton = createButton(ImageBatch.Mode.CWT_GPU.button) { onGenerateImages(ImageBatch.Mode.CWT_GPU, cwtGpuButton) }
        buttonPanel.add(fftButton)
        buttonPanel.add(cwtCpuButton)
        buttonPanel.add(cwtGpuButton)
        // Trim cough WAVs down to the detected cough (ALLDATA + extras, picked at runtime).
        isolateButton = createButton("ISOLATE COUGHS") { onIsolateCoughs() }
        buttonPanel.add(isolateButton)
        // Sweep a corpus for 300–1000 Hz ridge "squiggles" → G:\squiggles + own breakout window.
        squiggleButton = createButton("Squiggle Sweep ⇱") { onSquiggleSweep() }
        buttonPanel.add(squiggleButton)
        // Open the whole G:\squiggles library any time (sort · category · min-R² · paging).
        buttonPanel.add(createButton("Squiggle Atlas ⇱") { SquiggleAtlas.show(this@AnalyzerWindow, File("G:\\squiggles")) })
        // Cloud meta-analysis: measure your own (extras) recordings against ALLDATA clouds.
        buttonPanel.add(createButton("Cloud Match (extras)") { onCloudMatch() })
        leftPanel.add(buttonPanel, BorderLayout.NORTH)

        // Recordings grid (✓ multi-select | FFT thumbnail | comments | MFCC map)
        val listLabel = JLabel("Loaded Recordings:")
        listLabel.font = Font("Dialog", Font.BOLD, 12)
        val popOutBtn = JButton("⇱ Pop out")
        popOutBtn.toolTipText = "Detach the recordings grid into its own resizable window"
        popOutBtn.addActionListener { toggleRecordingsPopout(popOutBtn) }
        val listHeader = JPanel(BorderLayout())
        listHeader.add(listLabel, BorderLayout.WEST)
        listHeader.add(popOutBtn, BorderLayout.EAST)
        val listPanel = JPanel(BorderLayout(5, 5))
        recordingsHostPanel = listPanel
        listPanel.add(listHeader, BorderLayout.NORTH)
        recordingsGrid.onRecordingsChanged = { surviving ->
            recordings.clear(); recordings.addAll(surviving); updateRecordingsList()
        }
        listPanel.add(recordingsGrid, BorderLayout.CENTER)
        leftPanel.add(listPanel, BorderLayout.CENTER)

        // Analysis controls
        val analysisPanel = JPanel(GridLayout(0, 2, 6, 6))
        val startButton = createButton("Analyze All") { analyzeAll() }
        val exportButton = createButton("Export segments.jsonl") {
            exportJsonl()
        }
        val metaButton = createButton("Meta-Analysis (Tensor)") {
            metaAnalysis()
        }
        val codebookButton = createButton("Discover Codebook") {
            discoverCodebook()
        }
        val matchRefButton = createButton("Export Match Ref (M app)") {
            exportMatchRef()
        }
        analysisPanel.add(startButton)
        analysisPanel.add(metaButton)
        analysisPanel.add(exportButton)
        analysisPanel.add(codebookButton)
        analysisPanel.add(matchRefButton)

        // Fractionation controls
        val fracPanel = JPanel(GridLayout(0, 2, 6, 6))
        fracPanel.border = BorderFactory.createTitledBorder("Fractionate ▾")
        val fracMethods: List<Pair<String, Fractionator>> = listOf(
            "Energy Onset" to EnergyOnset(),
            "Spectral Flux" to SpectralFluxOnset(),
            "Syllable Nucleus" to SyllableNucleus(),
            "Cough Phases" to CoughPhasesFractionator(),
            "Feature Changepoint" to FeatureChangepoint(),
            "Feature Clusters" to FeatureClusterBoundaries(),
            "HuBERT K-Means" to HubertKMeansUnits,
        )
        for ((label, frac) in fracMethods) {
            val btn = createButton(label) {}
            btn.addActionListener { onFractionate(frac, btn) }
            fracPanel.add(btn)
        }
        fracPanel.add(createButton("Recommended Workflows") { showWorkflowsDialog() })

        val southPanel = JPanel().apply { layout = BoxLayout(this, BoxLayout.Y_AXIS) }
        southPanel.add(analysisPanel)
        southPanel.add(Box.createVerticalStrut(6))
        southPanel.add(fracPanel)
        leftPanel.add(southPanel, BorderLayout.SOUTH)

        // Right: Results display
        val rightPanel = JPanel(BorderLayout(5, 5))
        val resultsLabel = JLabel("Analysis Results:")
        resultsLabel.font = Font("Dialog", Font.BOLD, 12)
        rightPanel.add(resultsLabel, BorderLayout.NORTH)

        analysisResultsArea.isEditable = false
        analysisResultsArea.font = Font("Monospaced", Font.PLAIN, 14)   // larger for readability
        rightPanel.add(JScrollPane(analysisResultsArea), BorderLayout.CENTER)

        centerPanel.leftComponent = leftPanel
        centerPanel.rightComponent = rightPanel
        centerPanel.dividerLocation = 400
        panel.add(centerPanel, BorderLayout.CENTER)

        // Bottom panel: stacked per-task progress bars + status
        val bottomPanel = JPanel(BorderLayout(0, 5))
        bottomPanel.add(progressStack, BorderLayout.NORTH)
        statusLabel.border = BorderFactory.createEmptyBorder(5, 5, 5, 5)
        bottomPanel.add(statusLabel, BorderLayout.SOUTH)
        panel.add(bottomPanel, BorderLayout.SOUTH)

        contentPane = panel
    }

    /** Load the consolidated ALLDATA corpus (metadata.csv-aware) for the joint codebook. */
    private fun loadAllDataFolder(dir: File) {
        if (isAnalyzing) { showStatus("Busy…"); return }
        thread {
            showStatus("Loading ALLDATA from ${dir.name}…")
            val list = DatasetLoader.loadAllData(dir)
            if (list.isEmpty()) { showStatus("No metadata.csv/WAVs under ${dir.absolutePath} (build ALLDATA first)"); return@thread }
            recordings.clear(); recordings.addAll(list)
            selectedDataset = null
            updateRecordingsList()
            showStatus("ALLDATA: ${recordings.size} clips loaded — now click Discover Codebook")
        }
    }

    private fun loadDataset() {
        thread {
            showStatus("Loading ${selectedDataset?.displayName}...")
            recordings.clear()
            val list = when (selectedDataset) {
                Dataset.COUGH_DATASET_1 -> DatasetLoader.loadCoughDataset1(datasetPath)
                Dataset.ESC_50 -> DatasetLoader.loadESC50(datasetPath)
                Dataset.COSWARA -> DatasetLoader.loadCoswara(datasetPath)
                else -> emptyList()
            }
            recordings.addAll(list)
            updateRecordingsList()
            showStatus(
                if (recordings.isEmpty())
                    "No recordings found in $datasetPath — expected ${selectedDataset?.structureHint}"
                else
                    "Loaded ${recordings.size} recordings from ${selectedDataset?.displayName}"
            )
        }
    }

    /** Pull recordings + metadata off a USB-connected Android device (legacy or modern) via adb. */
    private fun loadFromUsb() {
        if (isAnalyzing) { showStatus("Busy analyzing…"); return }
        // Ask where to land the pulled recordings (on the EDT, before the worker thread starts).
        val importRoot = pickDirectory("Choose folder to import USB recordings into",
            "usbImport", Workspace.dir("usb_import").absolutePath)
            ?: run { showStatus("USB import cancelled"); return }
        thread {
            if (!UsbImporter.adbAvailable()) {
                SwingUtilities.invokeLater {
                    JOptionPane.showMessageDialog(this,
                        "adb not found. Install Android platform-tools, or set ANDROID_HOME.",
                        "USB import", JOptionPane.WARNING_MESSAGE)
                }
                showStatus("adb not found"); return@thread
            }
            showStatus("Scanning for USB devices…")
            val devices = UsbImporter.listDevices()
            if (devices.isEmpty()) {
                SwingUtilities.invokeLater {
                    JOptionPane.showMessageDialog(this,
                        "No authorized device found.\nConnect via USB, enable USB debugging, and accept the prompt.",
                        "USB import", JOptionPane.INFORMATION_MESSAGE)
                }
                showStatus("No USB device"); return@thread
            }
            // Pick the device (auto if one, else ask on the EDT).
            val device = if (devices.size == 1) devices[0] else {
                val labels = devices.map { "${it.model} (${it.serial})" }.toTypedArray()
                val picked = arrayOfNulls<String>(1)
                SwingUtilities.invokeAndWait {
                    picked[0] = JOptionPane.showInputDialog(this, "Select device to import from:", "USB import",
                        JOptionPane.QUESTION_MESSAGE, null, labels, null) as String?
                }
                val choice = picked[0] ?: run { showStatus("USB import cancelled"); return@thread }
                devices[labels.indexOf(choice).coerceAtLeast(0)]
            }

            // Cooperative handshake: did the phone publish an offer (SHARE → "Offer to desktop")?
            showStatus("Checking ${device.model} for an offer…")
            val offer = UsbImporter.readOffer(device)
            if (offer != null) {
                val ageMin = if (offer.createdMs > 0)
                    ((System.currentTimeMillis() - offer.createdMs) / 60000).coerceAtLeast(0) else -1L
                val whenStr = if (ageMin in 0..600) "offered ${ageMin}m ago" else "offer pending"
                val accept = arrayOf<Int>(0)
                SwingUtilities.invokeAndWait {
                    accept[0] = JOptionPane.showConfirmDialog(this,
                        "${offer.deviceModel} is offering ${offer.count} recording(s) ($whenStr).\nAccept and import?",
                        "USB offer", JOptionPane.YES_NO_OPTION, JOptionPane.QUESTION_MESSAGE)
                }
                if (accept[0] != JOptionPane.YES_OPTION) { showStatus("USB offer declined"); return@thread }
            } else {
                val proceed = arrayOf<Int>(0)
                SwingUtilities.invokeAndWait {
                    proceed[0] = JOptionPane.showConfirmDialog(this,
                        "No active offer from ${device.model}.\nTip: on the phone tap SHARE → \"Offer recordings to desktop (USB)\".\n\nPull whatever is already staged anyway?",
                        "USB import", JOptionPane.YES_NO_OPTION, JOptionPane.QUESTION_MESSAGE)
                }
                if (proceed[0] != JOptionPane.YES_OPTION) { showStatus("USB import cancelled"); return@thread }
            }

            showStatus("Pulling recordings from ${device.model} via USB…")
            val tp = TaskProgress("USB pull")
            tp.update(0, 0, "Pulling from ${device.model}…")   // indeterminate during the adb pull
            SwingUtilities.invokeLater {
                analysisResultsArea.append("=== USB IMPORT from ${device.model} (${device.serial}) ===\n")
                analysisResultsArea.append("destination: ${importRoot.absolutePath}\n")
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
            }
            val res = UsbImporter.pull(device, importRoot)
            tp.finish()
            if (!res.ok) {
                SwingUtilities.invokeLater {
                    analysisResultsArea.append("FAILED: ${res.message}\n\n")
                    JOptionPane.showMessageDialog(this, res.message, "USB import", JOptionPane.WARNING_MESSAGE)
                }
                showStatus(res.message); return@thread
            }
            // Verbose per-file transfer log so the desktop end shows exactly what came across.
            SwingUtilities.invokeLater {
                analysisResultsArea.append("source on device: ${res.srcDir}\n")
                analysisResultsArea.append("pulled ${res.wavCount} file(s) · ${UsbImporter.humanBytes(res.totalBytes)}\n")
                res.files.sortedBy { it.name }.forEach { f ->
                    analysisResultsArea.append(
                        String.format("  %-52s %10s%n", f.name.take(52), UsbImporter.humanBytes(f.length())))
                }
                analysisResultsArea.append("\n")
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
            }
            recordings.clear()
            recordings.addAll(DatasetLoader.loadDeviceImport(res.dir, device.model))
            selectedDataset = null
            updateRecordingsList()
            // Acknowledge back to the phone so its Offer dialog confirms the transfer (and, on the
            // phone, unlocks the option to delete the now-safely-copied recordings — the phone decides).
            // Ack the count of THIS OFFER'S clips that landed — NOT res.wavCount (the import folder
            // accumulates across sessions, so its total over-reports what the phone just sent and made
            // the phone's "received N" wildly high).
            val pulledBases = res.files.map { it.nameWithoutExtension }.toSet()
            val receivedCount = when {
                offer != null && offer.recordings.isNotEmpty() -> offer.recordings.count { it in pulledBases }
                offer != null && offer.count > 0 -> minOf(offer.count, res.wavCount)
                else -> res.wavCount
            }
            val acked = UsbImporter.sendAck(device, receivedCount)
            SwingUtilities.invokeLater {
                analysisResultsArea.append(
                    if (acked) "acknowledged $receivedCount offered clip(s) to phone (import folder now holds ${res.wavCount} total; it may offer to delete its copies)\n"
                    else "WARNING: could not write ack back to phone; it won't offer to delete its copies\n")
                analysisResultsArea.append("\n▶ Next: 'Analyze All' → choose 'USB import folder' to run the DSP engine.\n\n")
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
            }
            showStatus("USB: imported ${recordings.size} from ${device.model}" +
                if (acked) " · acknowledged to phone" else "")
        }
    }

    /** Ingest manual-comment clips from a USB-import folder into the training corpus, then auto-retrain
     *  the gold-standard codebook (HuBERT K=256, codebook-only) as a fresh gradle subprocess. */
    private fun ingestAndRetrain() {
        if (isAnalyzing) { showStatus("Busy analyzing…"); return }
        val src = pickDirectory("Select the USB-import folder to ingest (clips with manual comments)",
            "usbImport", Workspace.dir("usb_import").absolutePath) ?: run { showStatus("Ingest cancelled"); return }
        thread {
            showStatus("Ingesting manual-comment clips…")
            val r = Ingester.ingest(src)
            if (!r.saved) { showStatus("Ingest: labels could NOT be saved to manual_comments.json; retrain skipped"); return@thread }
            SwingUtilities.invokeLater {
                analysisResultsArea.append("=== INGEST → RETRAIN ===\n")
                analysisResultsArea.append("scanned ${r.scanned} wav(s); ingested ${r.ingested} with manual comments → ${r.ingestDir.absolutePath}\n")
                analysisResultsArea.append("manual_comments.json now holds ${r.totalComments} label(s)\n")
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
            }
            if (r.ingested == 0) { showStatus("No manual-comment clips found to ingest"); return@thread }

            showStatus("Retraining codebook (HuBERT K=256, codebook-only)…")
            val repo = Workspace.repoRoot
            val gradlew = repo?.let { File(it, "FFTT04D/gradlew.bat") }
            val retrainArgs = listOf(":desktop:phonemeCodebookCli", "-Dhubert.feat=true",
                "-Dcodebook.k=256", "-Dpurify.mixed=true", "-Dcodebook.only=true", "-PuseOnnxGpu", "-q")
            if (repo == null || gradlew?.isFile != true) {
                SwingUtilities.invokeLater {
                    analysisResultsArea.append("Could not locate gradlew — run the retrain manually from FFTT04D:\n  gradlew " +
                        retrainArgs.joinToString(" ") + "\n\n")
                    analysisResultsArea.caretPosition = analysisResultsArea.document.length
                }
                showStatus("Ingested ${r.ingested}; retrain skipped (gradlew not found)"); return@thread
            }
            val code = runStreaming(File(repo, "FFTT04D"), listOf(gradlew.absolutePath) + retrainArgs)
            SwingUtilities.invokeLater {
                analysisResultsArea.append(if (code == 0) "\n✓ Retrain complete — codebook updated (data/codebooks).\n\n"
                                           else "\n⚠ Retrain exited with code $code.\n\n")
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
            }
            showStatus(if (code == 0) "Ingested ${r.ingested} clip(s) + retrained ✓" else "Ingested ${r.ingested}; retrain failed ($code)")
        }
    }

    /** Run a subprocess in [dir], streaming its merged stdout/stderr into the results pane. */
    private fun runStreaming(dir: File, cmd: List<String>): Int = try {
        val p = ProcessBuilder(cmd).directory(dir).redirectErrorStream(true).start()
        p.inputStream.bufferedReader().useLines { lines ->
            lines.forEach { line ->
                SwingUtilities.invokeLater {
                    analysisResultsArea.append(line + "\n")
                    analysisResultsArea.caretPosition = analysisResultsArea.document.length
                }
            }
        }
        p.waitFor()
    } catch (e: Exception) {
        SwingUtilities.invokeLater { analysisResultsArea.append("retrain error: ${e.message}\n") }
        -1
    }

    /**
     * Consolidate every dataset under a sources root into one ALLDATA folder: all clips
     * transcoded to WAV, all metadata merged into one metadata.csv. Runs in the background;
     * the button toggles to "Cancel ALLDATA build" while running.
     */
    private fun onBuildAllData() {
        if (buildingAllData) { AllDataBuilder.cancel(); showStatus("Cancelling ALLDATA build…"); return }
        if (isAnalyzing) { showStatus("Busy analyzing…"); return }

        val sourcesRoot = pickDirectory(
            "Select the folder that CONTAINS the datasets (Coswara, ESC-50, coughvid, …)",
            "allDataSources", "C:\\AndroidStudio") ?: return
        val outDir = pickDirectory("Select the output ALLDATA folder",
            "allDataOut", "C:\\AndroidStudio\\ALLDATA") ?: return

        if (!AudioDecoder.ffmpegAvailable()) {
            JOptionPane.showMessageDialog(this,
                "ffmpeg not found. Install it (winget install Gyan.FFmpeg) and reopen.",
                "Build ALLDATA", JOptionPane.WARNING_MESSAGE)
            return
        }

        // Image rendering is the slow part, so it stays out of the WAV/metadata pass by default and
        // starts on its own once metadata.csv is written: FFT + CWT (GPU when cuFFT is active) run as
        // the same resumable second pass as the image buttons, each cancellable from its button.
        val imgOptions = arrayOf("After build (recommended)", "Inline, per clip", "No images", "Cancel")
        val imgChoice = JOptionPane.showOptionDialog(this,
            "When should the 512×512 FFT (PNG) + Morlet-CWT (JPEG) images be rendered?\n\n" +
            "After build — WAV + metadata first, then the FFT and CWT image passes start\n" +
            "automatically (CWT on the GPU when available). Same as clicking the image buttons.\n" +
            "Inline — render per clip during the build (slower build).\n" +
            "No images — use the image buttons later.",
            "Build ALLDATA — images", JOptionPane.DEFAULT_OPTION, JOptionPane.QUESTION_MESSAGE,
            null, imgOptions, imgOptions[0])
        if (imgChoice !in 0..2) return
        AllDataBuilder.generateImages = (imgChoice == 1)
        val imagesAfter = (imgChoice == 0)

        buildingAllData = true
        val tp = TaskProgress("Build ALLDATA")
        SwingUtilities.invokeLater {
            buildAllDataButton.text = "Cancel ALLDATA build"
            analysisResultsArea.text = "Building ALLDATA from ${sourcesRoot.absolutePath}\n -> ${outDir.absolutePath}\n\n"
        }
        logLine("Build ALLDATA started — sources: ${sourcesRoot.absolutePath} → out: ${outDir.absolutePath} (images: ${imgOptions[imgChoice].lowercase()})")
        thread {
            val startNs = System.nanoTime()
            var lastPhase = ""
            val summary = AllDataBuilder.build(sourcesRoot, outDir) { p ->
                tp.update(p.done, p.total, p.message)
                // Log dataset/scan/obstacle milestones to the results pane (not every per-clip tick).
                if (p.phase != lastPhase || p.phase in NOTABLE_PHASES) { logLine(p.message); lastPhase = p.phase }
            }
            val elapsedS = (System.nanoTime() - startNs) / 1e9
            val sb = StringBuilder()
            sb.append(if (summary.cancelled) "=== ALLDATA build CANCELLED ===\n" else "=== ALLDATA build complete ===\n")
            sb.append(String.format("%d rows · %d converted · %d reused · %d failed · %d images · %.1fs%n",
                summary.rows, summary.converted, summary.reused, summary.failed, summary.images, elapsedS))
            if (summary.noAudio > 0) sb.append("${summary.noAudio} clips left out: source recording holds no audio\n")
            if (summary.damagedArchives.isNotEmpty())
                sb.append("⚠ damaged Coswara archives (clips missing): ${summary.damagedArchives.joinToString(", ")}\n")
            if (summary.csvPath.isNotEmpty()) sb.append("metadata: ${summary.csvPath}\n")
            sb.append("\nby source:\n")
            summary.bySource.forEach { (s, n) -> sb.append("  ${s.padEnd(16)} $n\n") }
            val report = sb.toString()
            SwingUtilities.invokeLater {
                analysisResultsArea.append(report)
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
                buildAllDataButton.text = "Build ALLDATA"
                statusLabel.text = if (summary.cancelled)
                    "ALLDATA cancelled — ${summary.rows} rows written"
                else
                    "ALLDATA: ${summary.rows} clips, ${summary.failed} failed, in ${"%.1f".format(elapsedS)}s"
                // Not on cancel: the user stopped the build, so don't start more work behind it.
                if (imagesAfter && !summary.cancelled && summary.csvPath.isNotEmpty()) {
                    analysisResultsArea.append("\nmetadata.csv written — starting image passes automatically\n")
                    startImagePass(ImageBatch.Mode.FFT, fftButton, outDir)
                    if (GpuFft.available()) startImagePass(ImageBatch.Mode.CWT_GPU, cwtGpuButton, outDir)
                    else startImagePass(ImageBatch.Mode.CWT_CPU, cwtCpuButton, outDir)
                }
            }
            tp.finish()
            buildingAllData = false
        }
    }

    /**
     * Second-pass image generation over a ready ALLDATA folder. Each mode renders only the clips
     * that don't already have its image (resumable). Passes run **concurrently and independently**:
     * the clicked button toggles to "Cancel …" and owns its own cancel flag, so CPU and GPU CWT (and
     * FFT) can run at the same time — the GPU offloads its FFTs while the cores work the others.
     * Reports device + clips/s so CPU and GPU can be raced on real data.
     */
    private fun onGenerateImages(mode: ImageBatch.Mode, button: JButton) {
        // Already running on this button → cancel that pass.
        imagingTokens[button]?.let { it.set(true); showStatus("Cancelling ${mode.button}…"); return }

        if (mode == ImageBatch.Mode.CWT_GPU && !GpuFft.available()) {
            val why = GpuFft.unavailableReason()?.let { "Reason: $it\n\n" } ?: ""
            val go = JOptionPane.showConfirmDialog(this,
                "GPU (cuFFT) acceleration is not active — this CWT pass will run on the CPU instead.\n\n" +
                why +
                "This is fine: only the SPEED of CWT image generation changes, the output images are\n" +
                "identical. The CPU path is perfectly usable for typical dataset sizes (it is just slower\n" +
                "on very large batches).\n\n" +
                "If you DO have an NVIDIA GPU: the bundled CUDA DLLs (desktop/native/cuda) must be found.\n" +
                "Launch via CoughAnalyzer.bat / the desktop icon, or set FFTT04D_CUDA_DIR to that folder.\n\n" +
                "Run this pass on the CPU now?",
                "GPU wavelets", JOptionPane.OK_CANCEL_OPTION, JOptionPane.INFORMATION_MESSAGE)
            if (go != JOptionPane.OK_OPTION) return
        }
        // Defaults to the ALLDATA output folder used by Build ALLDATA (same pref key).
        val folder = pickDirectory("Select the ALLDATA folder (holds the .wav files)",
            "allDataOut", "C:\\AndroidStudio\\ALLDATA") ?: return
        startImagePass(mode, button, folder)
    }

    /** Runs one image pass over [folder] in the background; [button] becomes its Cancel. EDT only. */
    private fun startImagePass(mode: ImageBatch.Mode, button: JButton, folder: File) {
        if (imagingTokens.containsKey(button)) return // already running (e.g. clicked before auto-start)
        val token = java.util.concurrent.atomic.AtomicBoolean(false)
        imagingTokens[button] = token
        val tp = TaskProgress(mode.button)
        SwingUtilities.invokeLater {
            button.text = "Cancel ${mode.button}"
            analysisResultsArea.append("\n${mode.label} over ${folder.absolutePath}\n")
            analysisResultsArea.caretPosition = analysisResultsArea.document.length
        }
        thread {
            logLine("${mode.button}: started over ${folder.name}")
            var nextLog = 0
            val summary = ImageBatch.run(folder, mode, token) { p ->
                tp.update(p.done, p.total, p.message)
                if (p.done >= nextLog || p.done == p.total) {
                    logLine("${mode.button}: ${p.message}"); nextLog = p.done + (p.total / 10).coerceAtLeast(50)
                }
            }
            val cps = if (summary.elapsedS > 0) summary.rendered / summary.elapsedS else 0.0
            val report = buildString {
                append(if (summary.cancelled) "=== image pass CANCELLED ===\n" else "=== image pass complete ===\n")
                append("${mode.label}  ·  device: ${summary.device}\n")
                append(String.format(
                    "%d rendered · %d skipped (already imaged) · %d failed · %.1fs · %.1f clips/s%n",
                    summary.rendered, summary.skipped, summary.failed, summary.elapsedS, cps))
            }
            SwingUtilities.invokeLater {
                analysisResultsArea.append(report)
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
                button.text = mode.button
                statusLabel.text = if (summary.cancelled)
                    "Image pass cancelled — ${summary.rendered} rendered"
                else
                    "${mode.button}: ${summary.rendered} in ${"%.1f".format(summary.elapsedS)}s · " +
                    "${"%.1f".format(cps)} clips/s · ${summary.device}"
            }
            tp.finish()
            imagingTokens.remove(button)
        }
    }

    /**
     * ISOLATE COUGHS — trim every cough WAV in the chosen folders down to the detected cough span
     * (cutting before/after), overwriting each file under its original name and deleting its
     * .png/.jpg (recomputed from the shorter clip). Folders (ALLDATA + extras/USB) are picked at
     * runtime and remembered; non-cough clips are skipped; clips with no detected cough are left
     * untouched.
     */
    private fun onIsolateCoughs() {
        if (isolating) { isolatingToken.set(true); showStatus("Cancelling ISOLATE…"); return }

        val allData = pickDirectory("ISOLATE: ALLDATA folder (Cancel to skip it)",
            "allDataOut", "C:\\AndroidStudio\\ALLDATA")
        val extras = pickDirectory("ISOLATE: extras / USB recordings folder (Cancel to skip it)",
            "usbImport", Workspace.dir("usb_import").absolutePath)
        val folders = listOfNotNull(allData, extras)
        if (folders.isEmpty()) { showStatus("ISOLATE cancelled — no folder chosen"); return }

        val confirm = JOptionPane.showConfirmDialog(this,
            "Trim every cough WAV in:\n  ${folders.joinToString("\n  ") { it.absolutePath }}\n\n" +
            "down to the detected cough (cutting before/after), OVERWRITING each file in place and\n" +
            "deleting its .png/.jpg. Non-cough clips are skipped; this app does not keep the originals.\n\nProceed?",
            "ISOLATE COUGHS", JOptionPane.OK_CANCEL_OPTION, JOptionPane.WARNING_MESSAGE)
        if (confirm != JOptionPane.OK_OPTION) return

        isolating = true
        isolatingToken.set(false)
        val tp = TaskProgress("ISOLATE COUGHS")
        SwingUtilities.invokeLater {
            isolateButton.text = "Cancel ISOLATE"
            analysisResultsArea.append("\nISOLATE COUGHS over:\n  ${folders.joinToString("\n  ") { it.absolutePath }}\n")
            analysisResultsArea.caretPosition = analysisResultsArea.document.length
        }
        thread {
            logLine("ISOLATE COUGHS: started over ${folders.size} folder(s)")
            var nextLog = 0
            val s = CoughIsolator.run(folders, isolatingToken) { p ->
                tp.update(p.done, p.total, p.message)
                if (p.done >= nextLog || p.done == p.total) {
                    logLine("ISOLATE: ${p.message}"); nextLog = p.done + (p.total / 10).coerceAtLeast(50)
                }
            }
            val report = buildString {
                append(if (s.cancelled) "=== ISOLATE COUGHS cancelled ===\n" else "=== ISOLATE COUGHS complete ===\n")
                append(String.format(
                    "%d trimmed · %d non-cough skipped · %d no-cough-detected · %d failed · %d images deleted · %.1fs%n",
                    s.trimmed, s.skippedNonCough, s.noDetect, s.failed, s.imagesDeleted, s.elapsedS))
            }
            SwingUtilities.invokeLater {
                analysisResultsArea.append(report)
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
                isolateButton.text = "ISOLATE COUGHS"
                statusLabel.text = if (s.cancelled)
                    "ISOLATE cancelled — ${s.trimmed} trimmed"
                else
                    "ISOLATE: ${s.trimmed} trimmed, ${s.noDetect} no-detect, ${s.imagesDeleted} images removed in ${"%.1f".format(s.elapsedS)}s"
            }
            tp.finish()
            isolating = false
        }
    }

    /**
     * Squiggle sweep: scan a chosen corpus of complete clips for 300–1000 Hz ridge "squiggles"
     * ([MultiRidgeExtractor]), extract each into G:\squiggles (params in the filename + a manifest),
     * render a CWT scalogram per squiggle, then open the results in their own breakout window (FFT +
     * MFCC are rendered live by the grid). Background thread; the button toggles to Cancel.
     */
    private fun onSquiggleSweep() {
        if (sweeping) { sweepToken.set(true); showStatus("Cancelling squiggle sweep…"); return }

        val source = pickDirectory("Squiggle sweep: folder of complete clips to scan",
            "allDataOut", "C:\\AndroidStudio\\ALLDATA") ?: return
        val outDir = File("G:\\squiggles")
        val cwtChoice = JOptionPane.showConfirmDialog(this,
            "Also render a Morlet-CWT scalogram (<wav>.jpg) per squiggle so the Wavelet column shows?\n\n" +
            "Yes = render now on the CPU (all cores). FFT + MFCC always show (rendered live from the WAV).\n" +
            "No  = skip scalograms now; you can run \"CWT images (GPU)\" on G:\\squiggles later for speed.",
            "Squiggle Sweep — scalograms", JOptionPane.YES_NO_CANCEL_OPTION, JOptionPane.QUESTION_MESSAGE)
        if (cwtChoice == JOptionPane.CANCEL_OPTION || cwtChoice == JOptionPane.CLOSED_OPTION) return
        val doCwt = cwtChoice == JOptionPane.YES_OPTION

        sweeping = true
        sweepToken.set(false)
        val tp = TaskProgress("Squiggle Sweep")
        SwingUtilities.invokeLater {
            squiggleButton.text = "Cancel Squiggle Sweep"
            analysisResultsArea.append("\nSquiggle sweep: ${source.absolutePath}\n  -> ${outDir.absolutePath} (scalograms: ${if (doCwt) "yes" else "no"})\n")
            analysisResultsArea.caretPosition = analysisResultsArea.document.length
        }
        thread {
            logLine("Squiggle sweep: started over ${source.absolutePath}")
            var nextLog = 0
            val s = SquiggleSweep.run(source, outDir, doCwt, sweepToken) { p ->
                tp.update(p.done, p.total, p.message)
                if (p.done >= nextLog || p.done == p.total) {
                    logLine("Squiggle: ${p.message}"); nextLog = p.done + (p.total / 10).coerceAtLeast(50)
                }
            }
            val report = buildString {
                append(if (s.cancelled) "=== Squiggle sweep cancelled ===\n" else "=== Squiggle sweep complete ===\n")
                append(String.format(
                    "%d clips · %d with squiggles · %d squiggles · %d no-detect · %d failed · %d scalograms · %.1fs%n",
                    s.totalClips, s.clipsWithSquiggles, s.squiggles, s.noDetect, s.failed, s.cwtRendered, s.elapsedS))
                append("out: ${s.outDir.absolutePath}\nmanifest: ${File(s.outDir, "squiggles_manifest.csv").absolutePath}\n")
            }
            SwingUtilities.invokeLater {
                analysisResultsArea.append(report)
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
                squiggleButton.text = "Squiggle Sweep ⇱"
                statusLabel.text = if (s.cancelled)
                    "Squiggle sweep cancelled — ${s.squiggles} squiggles"
                else
                    "Squiggle sweep: ${s.squiggles} squiggles from ${s.clipsWithSquiggles} clips in ${"%.1f".format(s.elapsedS)}s"
            }
            tp.finish()
            sweeping = false
            if (!s.cancelled && s.squiggles > 0) SquiggleAtlas.show(this@AnalyzerWindow, outDir)
        }
    }

    /**
     * Cloud meta-analysis: build the labeled cloud pool from ALLDATA, then measure each of the user's
     * own (extras/USB) recordings against it by k-NN — nearest sound cloud + qualifier votes — and
     * tag each with its CoughClassifier probability. Writes a report + CSV + 2D PCA map.
     */
    private fun onCloudMatch() {
        if (isAnalyzing || buildingAllData) { showStatus("Busy…"); return }
        val allData = pickDirectory("Cloud Match: ALLDATA folder (the cloud reference)",
            "allDataOut", "C:\\AndroidStudio\\ALLDATA") ?: return
        val extras = pickDirectory("Cloud Match: YOUR extras / USB recordings folder",
            "usbImport", Workspace.dir("usb_import").absolutePath) ?: return
        val maxPool = (JOptionPane.showInputDialog(this,
            "Cloud pool size (recordings sampled from ALLDATA; more = slower, richer):", "6000")
            ?: return).trim().toIntOrNull()?.coerceIn(200, 61184) ?: 6000
        JOptionPane.showInputDialog(this,
            "Cough detector threshold 0–1 (blank = model default ${"%.2f".format(CoughClassifier.threshold())}):", "")
            ?.takeIf { it.isNotBlank() }?.trim()?.toDoubleOrNull()?.let { CoughClassifier.thresholdOverride = it.coerceIn(0.0, 1.0) }

        isAnalyzing = true
        val token = java.util.concurrent.atomic.AtomicBoolean(false)
        val tp = TaskProgress("Cloud Match")
        SwingUtilities.invokeLater {
            analysisResultsArea.text = "Cloud meta-analysis\n ALLDATA: ${allData.absolutePath}\n extras: ${extras.absolutePath}\n\n"
        }
        thread {
            val startNs = System.nanoTime()
            val model = CloudAnalysis.buildModel(allData, maxPool, token) { p -> tp.update(p.done, p.total, p.msg) }
            val recs = DatasetLoader.loadFolder(extras, "extras")
            val results = ArrayList<Triple<String, Double, CloudAnalysis.Match>>()
            val extraVecs = ArrayList<Pair<String, DoubleArray>>()
            for ((i, r) in recs.withIndex()) {
                val pcm = AudioDecoder.decode(r.audioFile) ?: continue
                if (pcm.isEmpty()) continue
                val v = CloudAnalysis.vectorFor(pcm)
                if (!v.all { it.isFinite() }) continue
                results.add(Triple(r.id, CoughClassifier.coughProb(pcm, 44100), CloudAnalysis.match(model, v)))
                extraVecs.add(r.id to v)
                tp.update(i + 1, recs.size, "Matching extras: ${i + 1}/${recs.size}")
            }
            val thr = CoughClassifier.threshold()
            val sb = StringBuilder()
            sb.append("=== CLOUD MATCH: ${results.size} extras vs ${model.pool.size}-recording pool ===\n")
            sb.append("cough threshold ${"%.2f".format(thr)} · ${model.labelCounts.count { it.value >= 20 }} clouds\n\n")
            for ((id, cp, m) in results) {
                sb.append("• ${id.take(48)}  coughProb=${"%.2f".format(cp)} ${if (cp >= thr) "[COUGH]" else "[not-cough]"}\n")
                sb.append("    nearest sound: ${m.sounds.take(2).joinToString { it.first }}\n")
                if (m.quals.isNotEmpty()) sb.append("    qualifiers: ${m.quals.take(4).joinToString { it.first }}\n")
            }
            val csv = File(extras, "cloud_match.csv")
            runCatching {
                csv.writeText(buildString {
                    append("id,cough_prob,is_cough,nearest_sound,top_qualifiers,nearest_neighbor,nn_distance\n")
                    for ((id, cp, m) in results) append(
                        "\"$id\",${"%.3f".format(cp)},${cp >= thr},\"${m.sounds.firstOrNull()?.first ?: ""}\"," +
                        "\"${m.quals.take(4).joinToString(";") { it.first }}\",\"${m.neighbors.firstOrNull()?.first ?: ""}\"," +
                        "${"%.3f".format(m.neighbors.firstOrNull()?.second ?: 0.0)}\n")
                })
            }
            val png = File(extras, "cloud_pca.png")
            runCatching { if (extraVecs.isNotEmpty()) CloudAnalysis.pcaScatter(model, extraVecs, png) }
            val elapsed = (System.nanoTime() - startNs) / 1e9
            sb.append("\nCSV: ${csv.path}\n2D map: ${png.path}\n${"%.1f".format(elapsed)}s\n")
            val report = sb.toString()
            SwingUtilities.invokeLater {
                analysisResultsArea.append(report); analysisResultsArea.caretPosition = analysisResultsArea.document.length
                statusLabel.text = "Cloud Match: ${results.size} extras vs ${model.pool.size} pool in ${"%.1f".format(elapsed)}s"
            }
            tp.finish(); isAnalyzing = false
        }
    }

    /** Max rows shown in the list; the full [recordings] set is still analyzed (ALLDATA is ~61k). */
    private val MAX_LIST_DISPLAY = 2000

    private fun updateRecordingsList() {
        SwingUtilities.invokeLater {
            val model = recordingsList.model as DefaultListModel<String>
            model.clear()
            val shown = recordings.take(MAX_LIST_DISPLAY)
            shown.forEach { rec -> model.addElement("${rec.id}: ${rec.label() ?: "unknown"}") }
            if (recordings.size > shown.size)
                model.addElement("… and ${recordings.size - shown.size} more (all will be analyzed)")
            recordingsGrid.setRecordings(recordings.toList())   // grid virtualizes; show all loaded
        }
    }

    /** Bucket chooser for the harvested-cough segments: pick one bucket under `cough_harvest\` and open it
     *  (loaded non-recursively) in its own breakout window, so found_in_other's 50k+ _rejected_lowP clips
     *  don't get dragged in unless you explicitly pick that bucket. */
    private fun openHarvestBucket() {
        val root = Workspace.repoRoot?.resolve("cough_harvest")?.takeIf { it.isDirectory }
            ?: pickDirectory("Locate the cough_harvest folder", "harvestBreakout", null) ?: return
        val fio = File(root, "cough_found_in_other")
        // (display name, folder). Non-recursive, so cough_found_in_other excludes its _rejected_lowP subdir.
        val candidates = listOf(
            "cough_confirmed" to File(root, "cough_confirmed"),
            "found_in_other — kept coughs" to fio,
            "found_in_other — rejected (low P)" to File(fio, "_rejected_lowP"),
            "cough_unknown" to File(root, "cough_unknown"),
        )
        val buckets = candidates.mapNotNull { (name, d) ->
            if (!d.isDirectory) return@mapNotNull null
            val n = d.list { _, fn -> fn.endsWith(".wav", true) }?.size ?: 0
            if (n == 0) null else Triple(name, d, n)
        }
        if (buckets.isEmpty()) { showStatus("No harvested WAVs under ${root.name}"); return }
        val labels = buckets.map { (name, _, n) -> "$name  ($n)" }.toTypedArray()
        val choice = JOptionPane.showInputDialog(this, "Which harvested bucket to open?",
            "Harvest breakout", JOptionPane.QUESTION_MESSAGE, null, labels, labels[0]) as? String ?: return
        val (name, dir, _) = buckets[labels.indexOf(choice)]
        thread {
            showStatus("Loading $name into a new window…")
            val list = DatasetLoader.loadFolder(dir, "harvest:${dir.name}", recursive = false)
            if (list.isEmpty()) { showStatus("No .wav segments in ${dir.name}"); return@thread }
            openBreakout("Harvest: $name — ${list.size} segments", list)
            showStatus("$name opened in its own window (${list.size} segments)")
        }
    }

    /** Open a fully-independent recordings window — its own grid + toolbar (Find/Legend/decodes/etc.).
     *  Lets you view two collections at once (e.g. ALLDATA vs downloaded clips) side by side. The windows
     *  are "basically equal": they share only the global manual-comment / decode / codebook stores, so a
     *  comment or decode shows the same in every window. */
    private fun openBreakout(title: String, list: List<AudioRecording>) {
        SwingUtilities.invokeLater {
            val grid = RecordingsGridPanel()
            grid.setRecordings(list)
            val f = JFrame(title)
            f.size = Dimension(1100, 800)
            f.setLocationByPlatform(true)
            f.contentPane.add(grid)
            f.defaultCloseOperation = JFrame.DISPOSE_ON_CLOSE
            f.addWindowListener(object : java.awt.event.WindowAdapter() {
                override fun windowClosed(e: java.awt.event.WindowEvent?) { breakouts.remove(f) }
            })
            f.isVisible = true
            breakouts.add(f)
        }
    }

    /** Detach the recordings grid into its own resizable window, or dock it back if already out. */
    private fun toggleRecordingsPopout(btn: JButton) {
        if (recordingsPopout == null) {
            recordingsHostPanel.remove(recordingsGrid)
            recordingsHostPanel.revalidate(); recordingsHostPanel.repaint()
            recordingsPopout = JFrame("Loaded Recordings").apply {
                size = Dimension(760, 640)
                setLocationRelativeTo(this@AnalyzerWindow)
                contentPane.add(recordingsGrid)
                defaultCloseOperation = JFrame.DO_NOTHING_ON_CLOSE   // dock back instead of disposing
                addWindowListener(object : java.awt.event.WindowAdapter() {
                    override fun windowClosing(e: java.awt.event.WindowEvent?) = dockRecordings(btn)
                })
                isVisible = true
            }
            btn.text = "⇲ Dock"
        } else {
            dockRecordings(btn)
        }
    }

    private fun dockRecordings(btn: JButton) {
        recordingsPopout?.let { f -> f.contentPane.remove(recordingsGrid); f.dispose() }
        recordingsPopout = null
        recordingsHostPanel.add(recordingsGrid, BorderLayout.CENTER)
        recordingsHostPanel.revalidate(); recordingsHostPanel.repaint()
        btn.text = "⇱ Pop out"
    }

    /**
     * Analyze a chosen source: the currently loaded list, the **ALLDATA** output folder, the
     * **USB import** folder, or both folders combined. Folder choices are loaded (recursively) into
     * [recordings] before the Tier-1 engine fans out across cores.
     */
    private fun analyzeAll() {
        if (isAnalyzing) { showStatus("Busy analyzing…"); return }
        if (buildingAllData) { showStatus("Busy…"); return }

        val options = buildList {
            if (recordings.isNotEmpty()) add("Loaded recordings (${recordings.size})")
            add("ALLDATA folder")
            add("USB import folder")
            add("ALLDATA + USB import (combined)")
        }
        val choice = JOptionPane.showInputDialog(this, "Analyze which source?", "Analyze All",
            JOptionPane.QUESTION_MESSAGE, null, options.toTypedArray(), options.first()) as String?
            ?: return

        // Resolve folder pickers here on the EDT; remember choices via the same prefs the other
        // features use (allDataOut / usbImport) so they default to where you built / imported.
        val wantAllData = choice.startsWith("ALLDATA")
        val wantUsb = choice.contains("USB")
        val allDataDir = if (wantAllData) pickDirectory("Select the ALLDATA folder to analyze",
            "allDataOut", "C:\\AndroidStudio\\ALLDATA") ?: return else null
        val usbDir = if (wantUsb) pickDirectory("Select the USB import folder to analyze",
            "usbImport", Workspace.dir("usb_import").absolutePath)
            ?: return else null

        isAnalyzing = true
        thread {
            if (wantAllData || wantUsb) {
                showStatus("Scanning folder(s) for WAVs…")
                val loaded = mutableListOf<AudioRecording>()
                allDataDir?.let { loaded.addAll(DatasetLoader.loadFolder(it, "ALLDATA")) }
                usbDir?.let { loaded.addAll(DatasetLoader.loadFolder(it, "USB")) }
                recordings.clear()
                recordings.addAll(loaded)
                selectedDataset = null
                updateRecordingsList()
            }
            if (recordings.isEmpty()) {
                showStatus("No recordings found to analyze")
                isAnalyzing = false
                return@thread
            }
            runAnalysis()
            isAnalyzing = false
        }
    }

    /** Run the Tier-1 engine over the current [recordings] (assumes a populated list). */
    private fun runAnalysis() {
        run {
            SwingUtilities.invokeLater { analysisResultsArea.text = "" }
            val tp = TaskProgress("Analyze")
            val n = recordings.size
            val startNs = System.nanoTime()
            showStatus("Analyzing $n recordings on ${engine.workers} cores (full Tier-1 DSP)...")

            // Fan the full Tier-1 cough engine across every CPU core.
            val results = engine.analyzeAll(recordings) { doneCount, total ->
                tp.update(doneCount, total, "Analyzed $doneCount/$total")
                if (doneCount % 5 == 0 || doneCount == total) {
                    showStatus("Analyzed $doneCount/$total on ${engine.workers} cores...")
                }
            }
            lastResults = results

            val elapsedS = (System.nanoTime() - startNs) / 1e9
            val analyzed = results.count { it.analysis != null }
            val skipped = results.size - analyzed
            val totalEvents = results.sumOf { it.analysis?.events?.size ?: 0 }
            val totalCoughs = results.sumOf { it.analysis?.coughCount ?: 0 }

            val sb = StringBuilder()
            sb.append("=== Tier-1 DSP ANALYSIS (${engine.workers} cores) ===\n")
            sb.append(String.format("%d clips in %.1fs  ·  %.1f clips/s\n", n, elapsedS,
                if (elapsedS > 0) n / elapsedS else 0.0))
            sb.append("$totalEvents events detected · $totalCoughs cough-like · $skipped skipped\n")
            sb.append("(cough-like = passed the speech/noise rejector; skipped = unreadable/too short)\n")
            sb.append("\n▶ Next steps:\n")
            sb.append("   • 'Meta-Analysis (Tensor)' builds the z-scored feature matrix + exports a training CSV.\n")
            sb.append("   • 'Discover Codebook' clusters events into acoustic units (codebook.json).\n")
            sb.append("   • 'Export segments.jsonl' for the per-event segments. Per-clip detail follows below.\n\n")
            for (r in results) sb.append(formatResult(r))
            val out = sb.toString()
            SwingUtilities.invokeLater { analysisResultsArea.text = out; analysisResultsArea.caretPosition = 0 }

            showStatus(String.format(
                "Done: %d analyzed, %d skipped, %d events in %.1fs on %d cores",
                analyzed, skipped, totalEvents, elapsedS, engine.workers))
            tp.finish()
        }
    }

    /** Render one clip's full feature set (mirrors the blue_sky on-device analysis text). */
    private fun formatResult(r: ParallelCoughAnalyzer.ClipResult): String {
        val sb = StringBuilder()
        sb.append("${r.recording.id}")
        r.recording.label()?.let { sb.append("  [$it]") }
        sb.append("\n")
        if (r.analysis == null) {
            sb.append("  (${r.error ?: "no analysis"})\n\n")
            return sb.toString()
        }
        val a = r.analysis!!
        sb.append(String.format("  %.2fs · %d event(s) · %d cough-like\n",
            r.durationSec, a.events.size, a.coughCount))
        for (e in a.events) sb.append(formatEvent(e))
        sb.append("\n")
        return sb.toString()
    }

    private fun formatEvent(e: CoughEvent): String {
        val sb = StringBuilder()
        sb.append(String.format("    #%d  %.2f–%.2fs\n", e.index, e.segment.startSec, e.segment.endSec))
        sb.append(String.format("      FFT   Q=%.2f  Fmax=%.0fHz\n", e.fft.qRatio, e.fft.fmaxHz))
        if (e.ridge.valid) {
            sb.append(String.format("      Ridge f0=%.0fHz  curv=%.0f  slope=%.0f  R²=%.2f\n",
                e.ridge.centerFreqHz, e.ridge.curvature, e.ridge.slope, e.ridge.rSquared))
        } else {
            sb.append("      Ridge (insufficient points)\n")
        }
        e.phases?.let { sb.append(String.format("      Phase T1=%.3fs T2=%.3fs T3=%.3fs\n", it.t1Sec, it.t2Sec, it.t3Sec)) }
        e.mfcc?.let {
            val c = it.mean.take(4).joinToString(", ") { v -> String.format("%.1f", v) }
            sb.append("      MFCC[$c, ...]\n")
        }
        sb.append(String.format("      %s (speech-likelihood %.2f, flatness %.2f, pitch %.2f)\n",
            if (e.speech.isLikelyCough) "COUGH" else "not-cough",
            e.speech.speechLikelihood, e.speech.spectralFlatness, e.speech.pitchStrength))
        return sb.toString()
    }

    private val exportPrefs = java.util.prefs.Preferences.userRoot().node("FFTT04D/export")
    private val dirPrefs = java.util.prefs.Preferences.userRoot().node("FFTT04D/dirs")

    /**
     * Directory chooser that remembers the last choice per [prefKey] across runs.
     * Starts at the remembered dir, else [fallback] (the old fixed path) if it exists, else home.
     * A typed-in directory that doesn't exist yet is created. Returns null on cancel.
     */
    private fun pickDirectory(title: String, prefKey: String, fallback: String? = null): File? {
        val start = dirPrefs.get(prefKey, null)?.let { File(it) }?.takeIf { it.isDirectory }
            ?: fallback?.let { File(it) }?.takeIf { it.isDirectory }
            ?: File(System.getProperty("user.home"))
        val chooser = JFileChooser(start).apply {
            dialogTitle = title
            fileSelectionMode = JFileChooser.DIRECTORIES_ONLY
            selectedFile = start   // OK without browsing reuses the remembered/default dir
        }
        if (chooser.showOpenDialog(this) != JFileChooser.APPROVE_OPTION) return null
        val dir = chooser.selectedFile ?: return null
        if (!dir.isDirectory && !dir.mkdirs()) { showStatus("Cannot use folder: $dir"); return null }
        dirPrefs.put(prefKey, dir.absolutePath)
        return dir
    }

    private fun exportJsonl() {
        if (lastResults.isEmpty()) { showStatus("Nothing to export — run Analyze All first"); return }

        // Remember the last-used directory across runs (defaults to Documents the first time).
        val lastDir = exportPrefs.get("dir", null)?.let { File(it) }?.takeIf { it.isDirectory }
            ?: File(System.getProperty("user.home"), "Documents")

        val chooser = JFileChooser(lastDir).apply {
            dialogTitle = "Export segments.jsonl"
            // Suggest the next non-colliding name so existing exports are never overwritten.
            selectedFile = nextFreeFile(lastDir, "segments", "jsonl")
            fileFilter = FileNameExtensionFilter("JSON Lines (*.jsonl)", "jsonl")
        }
        if (chooser.showSaveDialog(this) != JFileChooser.APPROVE_OPTION) return

        var target = chooser.selectedFile
        if (target.extension.lowercase() != "jsonl") target = File(target.parentFile, target.name + ".jsonl")
        // Even if the user kept/typed an existing name, bump to the next free index — never overwrite.
        target = incrementUntilFree(target)
        target.parentFile?.let { exportPrefs.put("dir", it.absolutePath) }

        val out = target
        thread {
            try {
                val jsonl = engine.toSegmentsJsonl(lastResults)
                out.writeText(jsonl)
                val lines = jsonl.count { it == '\n' }
                showStatus("Exported $lines segment rows -> ${out.name}  (in ${out.parent})")
            } catch (e: Exception) {
                showStatus("Export failed: ${e.message}")
            }
        }
    }

    /**
     * Build the big cough feature tensor over all analysed events, z-score it, measure Euclidean
     * distances (nearest neighbours + pairwise stats), show a report, and offer a CSV export.
     */
    private fun metaAnalysis() {
        if (lastResults.isEmpty()) { showStatus("Run Analyze All first, then Meta-Analysis"); return }
        if (isAnalyzing) { showStatus("Busy analyzing…"); return }
        val tp = TaskProgress("Meta-Analysis")
        thread {
            showStatus("Building cough tensor…")
            tp.update(0, 0, "Building tensor over ${lastResults.size} clips…")   // indeterminate
            val tensor = MetaAnalyzer.buildTensor(lastResults)
            if (tensor.n == 0) { tp.finish(); showStatus("No cough events to tensorize"); return@thread }
            tp.update(0, 0, "Measuring distances over ${tensor.n} events…")
            val s = MetaAnalyzer.analyze(tensor)

            val sb = StringBuilder()
            sb.append("=== META-ANALYSIS: cough tensor ===\n")
            sb.append("tensor shape: ${s.n} events × ${s.dim} features  (${lastResults.size} clips analysed)\n")
            sb.append("cough-like events: ${s.coughCount} / ${s.n} (${pct(s.coughCount, s.n)})\n")
            sb.append("values are z-scored per column (mean 0, sd 1) so all features weigh equally in distance.\n\n")

            // Per-feature raw mean ± sd (the standardization basis) — shows each feature's natural range.
            sb.append("feature                 raw mean       raw sd\n")
            for (i in MetaAnalyzer.featureNames.indices) {
                sb.append(String.format("  %-20s %12.4g %12.4g%n",
                    MetaAnalyzer.featureNames[i], tensor.mean.getOrElse(i) { 0.0 }, tensor.std.getOrElse(i) { 0.0 }))
            }

            // Demographic / provenance breakdown parsed from clip ids (kept out of the feature vector).
            fun tally(label: String, sel: (MetaAnalyzer.Row) -> String) {
                val counts = tensor.rows.groupingBy { sel(it).ifBlank { "(unknown)" } }.eachCount()
                    .entries.sortedByDescending { it.value }
                sb.append("\nby $label: ")
                sb.append(counts.joinToString("  ") { "${it.key}=${it.value}" }.take(160))
                sb.append("\n")
            }
            tally("source") { it.meta.source }
            tally("health") { it.meta.health }
            tally("gender") { it.meta.gender }

            sb.append("\n")
            if (s.pairwiseComputed) {
                sb.append(String.format("pairwise Euclidean distance — mean %.3f, min %.3f, max %.3f%n",
                    s.meanDist, s.minDist, s.maxDist))
                sb.append("(small min vs large max = the set spans near-duplicates through very different coughs)\n")
            } else {
                sb.append("(>3000 events: skipped full pairwise matrix; nearest-neighbours below)\n")
            }
            sb.append("\nnearest neighbour (most similar cough) — sampled:\n")
            for ((a, b, d) in s.nnExamples) sb.append(String.format("  %-28s ~ %-28s  d=%.3f%n", a, b, d))

            sb.append("\n▶ Next steps:\n")
            sb.append("   • Export the standardized tensor CSV (dialog opening now) to train a model.\n")
            sb.append("   • 'Discover Codebook' to cluster these events into acoustic units.\n")
            sb.append("   • 'Build ALLDATA' / image buttons to generate spectrogram training images.\n")
            val report = sb.toString()
            SwingUtilities.invokeLater { analysisResultsArea.text = report; analysisResultsArea.caretPosition = 0 }
            tp.finish()
            showStatus("Tensor: ${s.n}×${s.dim}. Export tensor CSV? use the dialog…")

            // Offer to save the standardized tensor as CSV.
            SwingUtilities.invokeLater { maybeExportTensor(tensor) }
        }
    }

    private fun maybeExportTensor(tensor: MetaAnalyzer.Tensor) {
        val lastDir = exportPrefs.get("dir", null)?.let { File(it) }?.takeIf { it.isDirectory }
            ?: File(System.getProperty("user.home"), "Documents")
        val chooser = JFileChooser(lastDir).apply {
            dialogTitle = "Export cough tensor (CSV) — Cancel to skip"
            selectedFile = nextFreeFile(lastDir, "cough_tensor", "csv")
            fileFilter = FileNameExtensionFilter("CSV (*.csv)", "csv")
        }
        if (chooser.showSaveDialog(this) != JFileChooser.APPROVE_OPTION) { showStatus("Tensor not exported"); return }
        var target = chooser.selectedFile
        if (target.extension.lowercase() != "csv") target = File(target.parentFile, target.name + ".csv")
        target = incrementUntilFree(target)
        target.parentFile?.let { exportPrefs.put("dir", it.absolutePath) }
        val out = target
        thread {
            try {
                out.writeText(MetaAnalyzer.tensorCsv(tensor))
                showStatus("Tensor exported: ${out.name} (${tensor.n}×${tensor.dim}) in ${out.parent}")
            } catch (e: Exception) { showStatus("Tensor export failed: ${e.message}") }
        }
    }

    /**
     * Build the compact `cough_ref.json` the M app bundles for on-device nearest-match auto-labeling.
     * Requires a prior Analyze All (uses the same tensor as Meta-Analysis). Defaults the save dialog
     * to the M app's assets folder if it can be located beside this project, so the next M build
     * bundles it automatically.
     */
    private fun exportMatchRef() {
        if (lastResults.isEmpty()) { showStatus("Run Analyze All first, then Export Match Ref"); return }
        if (isAnalyzing) { showStatus("Busy analyzing…"); return }
        thread {
            showStatus("Building match reference…")
            val tensor = MetaAnalyzer.buildTensor(lastResults)
            if (tensor.n == 0) { showStatus("No cough events to build a reference from"); return@thread }
            // Prefer the sibling M assets dir (…/FFTT04M/app/src/main/assets) so it lands where it ships.
            val mAssets = sequenceOf(
                Workspace.repoRoot?.let { File(it, "FFTT04M/app/src/main/assets") },
                File(System.getProperty("user.dir")).parentFile?.let { File(it, "FFTT04M/app/src/main/assets") },
            ).filterNotNull().firstOrNull { it.isDirectory }
            val lastDir = mAssets ?: exportPrefs.get("dir", null)?.let { File(it) }?.takeIf { it.isDirectory }
                ?: File(System.getProperty("user.home"), "Documents")
            val pick = arrayOfNulls<File>(1)
            SwingUtilities.invokeAndWait {
                val chooser = JFileChooser(lastDir).apply {
                    dialogTitle = "Export cough_ref.json for the M app — Cancel to skip"
                    selectedFile = File(lastDir, "cough_ref.json")
                    fileFilter = FileNameExtensionFilter("JSON (*.json)", "json")
                }
                if (chooser.showSaveDialog(this) == JFileChooser.APPROVE_OPTION) pick[0] = chooser.selectedFile
            }
            var out = pick[0] ?: run { showStatus("Match ref not exported"); return@thread }
            if (out.extension.lowercase() != "json") out = File(out.parentFile, out.name + ".json")
            out.parentFile?.let { exportPrefs.put("dir", it.absolutePath) }
            try {
                val (n, buckets) = MatchRefExporter.write(tensor, out)
                showStatus("Match ref: $n refs from $buckets classes → ${out.name} (in ${out.parent})")
                SwingUtilities.invokeLater {
                    analysisResultsArea.append("\n=== MATCH REF for M app ===\n")
                    analysisResultsArea.append("wrote $n reference vectors ($buckets source|sound|health classes) + mean/std\n")
                    analysisResultsArea.append("file: ${out.absolutePath}\n")
                    analysisResultsArea.append("▶ Next: rebuild the M app so it bundles this asset; on-device clips get auto-match comments.\n")
                    analysisResultsArea.caretPosition = analysisResultsArea.document.length
                }
            } catch (e: Exception) { showStatus("Match ref export failed: ${e.message}") }
        }
    }

    /**
     * Acoustic Unit Discovery: cluster the loaded sound DB into one joint codebook of "phonemes"
     * (WholeClipFeatures → z-score → k-means → group-tagged units) and export codebook.json — the
     * artifact the M apps load to keep RESPIRATORY tokens and reject SPEECH/NOISE.
     */
    private fun discoverCodebook() {
        if (recordings.isEmpty()) { showStatus("Load a dataset first, then Discover Codebook"); return }
        if (isAnalyzing) { showStatus("Busy…"); return }
        val kStr = JOptionPane.showInputDialog(this,
            "Number of acoustic units (K) to cluster the sound DB into.\n\n" +
            "K is how many distinct \"acoustic phonemes\" k-means will learn across all loaded clips —\n" +
            "the vocabulary the M/L apps load (codebook.json) to keep RESPIRATORY tokens and reject\n" +
            "speech/noise. More units = finer detail but needs more clips per unit; 64–256 is typical.\n" +
            "Must be ≥2 and ≤ the number of loaded clips (${recordings.size}).",
            "64") ?: return
        val k = kStr.trim().toIntOrNull()?.coerceIn(2, 1024)
            ?: run { showStatus("Invalid K"); return }
        if (k > recordings.size) { showStatus("K ($k) exceeds clips (${recordings.size})"); return }
        isAnalyzing = true
        val tp = TaskProgress("Codebook")
        thread {
            try {
                showStatus("Discovering codebook (K=$k) over ${recordings.size} clips on ${engine.workers} cores…")
                val res = AcousticUnitDiscovery.discover(recordings, k) { d, t ->
                    tp.update(d, t, "Featurising $d/$t")
                    if (d % 25 == 0 || d == t) showStatus("Featurising $d/$t…")
                }
                val cb = res.codebook
                val sb = StringBuilder()
                sb.append("=== CODEBOOK (K=$k) ===\n")
                sb.append("${cb.units.size} units · ${cb.event_count} events · mean purity ${String.format("%.2f", res.meanPurity)}\n")
                sb.append("group event-counts: ${res.groupCounts}\n")
                sb.append("(purity = fraction of each unit's events sharing its dominant group; higher is cleaner)\n\n")
                for (u in cb.units) sb.append(String.format("  %-16s [%-11s] n=%-4d purity=%.2f%n", u.id, u.group, u.size, u.purity))

                val lastDir = exportPrefs.get("dir", null)?.let { File(it) }?.takeIf { it.isDirectory }
                    ?: File(System.getProperty("user.home"), "Documents")
                val out = incrementUntilFree(nextFreeFile(lastDir, "codebook", "json"))
                AcousticUnitDiscovery.write(cb, out)
                out.parentFile?.let { exportPrefs.put("dir", it.absolutePath) }
                sb.append("\nsaved: ${out.absolutePath}\n")
                sb.append("\n▶ Next steps:\n")
                sb.append("   • Copy codebook.json into the M/L app assets to update its RESPIRATORY token set.\n")
                sb.append("   • Low mean purity? raise K or load more/cleaner clips, then re-run.\n")
                sb.append("   • 'Meta-Analysis (Tensor)' to inspect the per-event feature matrix.\n")
                val report = sb.toString()
                SwingUtilities.invokeLater { analysisResultsArea.text = report; analysisResultsArea.caretPosition = 0 }
                showStatus("Codebook: ${cb.units.size} units -> ${out.name} (in ${out.parent})")
            } catch (e: Exception) {
                showStatus("Codebook discovery failed: ${e.message}")
            } finally {
                tp.finish()
                isAnalyzing = false
            }
        }
    }

    /** `<base>.<ext>` if free, else the first free `<base>_NNN.<ext>` in [dir]. */
    private fun nextFreeFile(dir: File, base: String, ext: String): File =
        incrementUntilFree(File(dir, "$base.$ext"))

    /** Returns [file] if it doesn't exist, else `<stem>_NNN.<ext>` with the lowest free NNN. */
    private fun incrementUntilFree(file: File): File {
        if (!file.exists()) return file
        val dir = file.parentFile
        val name = file.name
        val dot = name.lastIndexOf('.')
        val stem = if (dot > 0) name.substring(0, dot) else name
        val ext = if (dot > 0) name.substring(dot) else ""
        var i = 1
        while (true) {
            val cand = File(dir, String.format("%s_%03d%s", stem, i, ext))
            if (!cand.exists()) return cand
            i++
        }
    }

    private fun showStatus(message: String) {
        SwingUtilities.invokeLater {
            statusLabel.text = message
        }
    }

    /** Percentage helper for verbose reports. */
    private fun pct(n: Int, total: Int): String =
        if (total <= 0) "0%" else String.format("%.0f%%", 100.0 * n / total)

    /** Build-progress phases worth logging verbatim to the results log (vs. the high-frequency
     *  per-clip conversion ticks, which only update the progress bar). */
    private val NOTABLE_PHASES = setOf("scan", "found", "warn", "done", "error", "csv")

    /** Append a timestamped line to the analysis-results log (autoscroll, size-capped). */
    private fun logLine(msg: String) = SwingUtilities.invokeLater {
        analysisResultsArea.append("[${java.time.LocalTime.now().withNano(0)}] $msg\n")
        val len = analysisResultsArea.document.length
        if (len > 400_000) analysisResultsArea.replaceRange("", 0, len - 300_000)
        analysisResultsArea.caretPosition = analysisResultsArea.document.length
    }

    /**
     * One stacked progress row (label + bar) for a single running task. Multiple can coexist, so
     * concurrent passes (e.g. CPU + GPU CWT) each show their own bar instead of overwriting one.
     * Removes itself from the stack when the task finishes.
     */
    inner class TaskProgress(title: String) {
        private val bar = JProgressBar(0, 100).apply { isStringPainted = true; string = title }
        private val row = JPanel(BorderLayout(8, 0)).apply {
            maximumSize = Dimension(Int.MAX_VALUE, 24)
            add(JLabel(title).apply { preferredSize = Dimension(150, 0) }, BorderLayout.WEST)
            add(bar, BorderLayout.CENTER)
        }
        init { SwingUtilities.invokeLater { progressStack.add(row); progressStack.revalidate(); progressStack.repaint() } }

        fun update(done: Int, total: Int, msg: String?) = SwingUtilities.invokeLater {
            if (total > 0) { bar.isIndeterminate = false; bar.value = (done * 100 / total).coerceIn(0, 100) }
            else bar.isIndeterminate = true
            if (msg != null) bar.string = msg
        }

        fun finish() = SwingUtilities.invokeLater {
            progressStack.remove(row); progressStack.revalidate(); progressStack.repaint()
        }
    }

    private fun createButton(text: String, action: () -> Unit): JButton {
        return JButton(text).apply {
            addActionListener { action() }
        }
    }

    /** Tag for the loaded collection — its dominant parent-folder name — so each dataset's
     *  fractionation output lands in its own subfolder (ALLDATA vs a device collection vs …). */
    private fun datasetTagFor(recs: List<AudioRecording>): String {
        val raw = recs.asSequence().mapNotNull { it.audioFile.parentFile?.name }
            .groupingBy { it }.eachCount().maxByOrNull { it.value }?.key ?: "loaded"
        return raw.replace(Regex("[^A-Za-z0-9._-]"), "_").take(40).ifEmpty { "loaded" }
    }

    private fun onFractionate(frac: Fractionator, button: JButton) {
        // Already running → cancel
        fractionateTokens[button]?.let { it.set(true); showStatus("Cancelling ${frac.name}…"); return }

        if (frac is HubertKMeansUnits && !HubertKMeansUnits.available) {
            JOptionPane.showMessageDialog(this,
                HubertKMeansUnits.unavailableReason,
                "HuBERT K-Means Units", JOptionPane.INFORMATION_MESSAGE)
            return
        }

        if (recordings.isEmpty()) {
            showStatus("Load a dataset first (no recordings loaded)")
            return
        }

        val token = java.util.concurrent.atomic.AtomicBoolean(false)
        fractionateTokens[button] = token
        val origText = button.text
        val tp = TaskProgress(frac.name)
        SwingUtilities.invokeLater {
            button.text = "Cancel ${frac.name}"
            analysisResultsArea.append("\n=== ${frac.name} over ${recordings.size} clip(s) ===\n")
            analysisResultsArea.caretPosition = analysisResultsArea.document.length
        }

        thread {
            logLine("${frac.name}: started on ${recordings.size} clip(s)")
            val totalSegsC = java.util.concurrent.atomic.AtomicInteger(0)
            val doneC = java.util.concurrent.atomic.AtomicInteger(0)
            val failedC = java.util.concurrent.atomic.AtomicInteger(0)
            val segLines = StringBuilder()
            val snapshot = recordings.toList()
            val total = snapshot.size
            val showDetail = total <= 5

            // Resume: skip clips already in the output file and APPEND new results incrementally, so a
            // close/crash/cancel preserves progress — re-running continues instead of restarting at 0.
            // To force a clean re-run, delete the method's *_segments.jsonl first.
            // Output is dataset-aware: each loaded collection's results go to their own subfolder
            // (data/fractionation/<dataset>/) so ALLDATA and device collections stay separate.
            val outDir = File(Workspace.dir("fractionation"), datasetTagFor(snapshot))
            outDir.mkdirs()
            val outFile = File(outDir, "${frac.name.replace(" ", "_")}_segments.jsonl")
            val idRegex = Regex("\"id\":\"([^\"]*)\"")
            val doneIds: HashSet<String> = if (outFile.isFile)
                outFile.bufferedReader().useLines { ls ->
                    ls.mapNotNullTo(HashSet()) { idRegex.find(it)?.groupValues?.get(1) }
                } else HashSet()
            val todo = snapshot.filter { it.id !in doneIds }
            val alreadyDone = total - todo.size
            val processedC = java.util.concurrent.atomic.AtomicInteger(alreadyDone)
            if (alreadyDone > 0)
                logLine("${frac.name}: resuming — $alreadyDone already done, ${todo.size} to go")
            val writer = java.io.PrintWriter(java.io.BufferedWriter(java.io.FileWriter(outFile, true)))  // append

            // Process clips across a worker pool so per-clip CPU work (decode/resample/k-means)
            // overlaps and the GPU stays fed (ONNX run() is thread-safe). HuBERT-on-CUDA is capped
            // low: ONNX's GPU memory arena grows to the concurrent peak and never shrinks, so too
            // many in-flight inferences exhaust VRAM on an 8 GB card (clips can be 20-30 s) and the
            // run stutters. The GPU serialises kernels anyway, so 3 in flight keeps it busy. The
            // pure-Kotlin methods (CPU-bound) keep full parallelism.
            val poolSize = when {
                frac is HubertKMeansUnits && HubertKMeansUnits.provider == "CUDA" -> 3
                else -> minOf(engine.workers, 8).coerceAtLeast(1)
            }
            val pool = java.util.concurrent.Executors.newFixedThreadPool(poolSize)
            for (rec in todo) {
                pool.submit {
                    if (token.get()) return@submit
                    try {
                        val pcm = AudioDecoder.decode(rec.audioFile)
                        if (pcm == null) failedC.incrementAndGet()
                        else {
                            val segs = frac.fractionate(pcm, rec.sampleRate)
                            totalSegsC.addAndGet(segs.size)
                            synchronized(writer) {                 // append this clip's lines + flush (durable resume)
                                for (s in segs) {
                                    val lbl = s.label?.let { "\"$it\"" } ?: "null"
                                    val cid = s.clusterId?.toString() ?: "null"
                                    writer.println("""{"id":"${rec.id}","file":"${rec.audioFile.name}","method":"${frac.name}","startMs":${s.startMs},"endMs":${s.endMs},"label":$lbl,"clusterId":$cid}""")
                                }
                                writer.flush()
                            }
                            doneC.incrementAndGet()
                            if (showDetail) synchronized(segLines) {
                                segLines.append("  ${rec.audioFile.name}: ${segs.size} segment(s)\n")
                                for (s in segs) {
                                    val lbl = buildString {
                                        if (s.label != null) append("[${s.label}] ")
                                        if (s.clusterId != null) append("#${s.clusterId} ")
                                    }
                                    segLines.append("    ${lbl}${s.startMs}ms – ${s.endMs}ms (${s.endMs - s.startMs}ms)\n")
                                }
                            }
                        }
                    } catch (e: Exception) {
                        failedC.incrementAndGet()
                        logLine("${frac.name}: error on ${rec.audioFile.name}: ${e.message}")
                    } finally {
                        val p = processedC.incrementAndGet()
                        if (p % 8 == 0 || p == total) tp.update(p, total, "${frac.name} $p/$total")
                    }
                }
            }
            pool.shutdown()
            while (!pool.awaitTermination(250, java.util.concurrent.TimeUnit.MILLISECONDS)) {
                if (token.get()) { pool.shutdownNow(); break }
            }
            try { writer.flush(); writer.close() } catch (e: Exception) { logLine("${frac.name}: JSONL close: ${e.message}") }
            val cancelled = token.get()
            val done = doneC.get(); val failed = failedC.get(); val totalSegs = totalSegsC.get()

            val summary = buildString {
                append(if (cancelled) "=== ${frac.name} CANCELLED ===\n" else "=== ${frac.name} complete ===\n")
                append("$done clip(s) processed · $failed failed · $totalSegs segments total\n")
                if (alreadyDone > 0) append("(resumed: $alreadyDone already done were skipped)\n")
                if (segLines.isNotEmpty()) append(segLines)
                if (!cancelled) append("Segments exported → ${outFile.absolutePath}\n")
            }
            SwingUtilities.invokeLater {
                analysisResultsArea.append(summary)
                analysisResultsArea.caretPosition = analysisResultsArea.document.length
                button.text = origText
                showStatus(if (cancelled) "${frac.name} cancelled" else "${frac.name}: $totalSegs segments from $done clips")
            }
            tp.finish()
            fractionateTokens.remove(button)
        }
    }

    private fun showWorkflowsDialog() {
        val text = """
            Recommended Fractionation Workflows
            ====================================

            1. Cough-Only Fast Triage
               Energy Onset (sensitivity ~2.0, min-interval 200 ms)
               → then Cough Phases within each hit.
               Fast yes/no triage: find loud transients, confirm burst→voiced structure.

            2. Build a Phoneme Codebook (pure-Kotlin)
               Feature Cluster Boundaries (or Feature Changepoint for boundaries)
               across the whole DB → per-segment 14-dim vector →
               feed existing AcousticUnitDiscovery k-means at sub-segment granularity
               → export codebook. Low-risk first end-to-end path; reuses current code.

            3. Build a Phoneme Codebook (high-precision)
               HuBERT K-Means Units for boundaries + embeddings → k-means codebook.
               Best quality; needs ONNX. Use once #2 is validated and ONNX is wired.

            4. Separate Speech vs Cough vs Ambient
               Spectral Flux Onset to cut events → per-event features →
               classify each via RespiratoryTaxonomy group (RESPIRATORY/SPEECH/NOISE).
               Produces typing/horn = NOISE tokens, speech tokens distinct from cough.

            5. High-Precision Research Segmentation
               Spectral Flux Onset (coarse)
               → Feature Changepoint (refine boundaries)
               → Cough Phases / Syllable Nucleus (label sub-structure).
               For careful manual dataset construction.
        """.trimIndent()

        val area = JTextArea(text, 28, 60)
        area.isEditable = false
        area.font = Font("Monospaced", Font.PLAIN, 12)
        area.lineWrap = false
        JOptionPane.showMessageDialog(this, JScrollPane(area),
            "Recommended Workflows", JOptionPane.INFORMATION_MESSAGE)
    }
}

enum class Dataset(val displayName: String, val structureHint: String) {
    COUGH_DATASET_1("Cough Dataset 1", "public_dataset\\*.webm|ogg|wav with <uuid>.json sidecars"),
    ESC_50("ESC-50", "audio\\*.wav plus meta\\esc50.csv"),
    COSWARA("Coswara", "YYYYMMDD date folders with <date>.csv and tar.gz parts"),
}
