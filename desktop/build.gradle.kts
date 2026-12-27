plugins {
    kotlin("jvm")
    application
}

java {
    sourceCompatibility = JavaVersion.VERSION_1_8
    targetCompatibility = JavaVersion.VERSION_1_8
}

kotlin {
    jvmToolchain(8)
}

dependencies {
    // Kotlin stdlib
    implementation(kotlin("stdlib"))

    // Audio decoding
    // javax.sound.sampled is included in JDK

    // JSON
    implementation("com.google.code.gson:gson:2.10.1")

    // TAR/GZIP support for Coswara dataset extraction
    implementation("org.apache.commons:commons-compress:1.24.0")

    // Optional HuBERT acoustic-unit inference (fractionation method 6). Code is gated at runtime by
    // HubertKMeansUnits.available (a model-file probe, mirroring the GpuFft pattern): when
    // desktop/native/hubert/hubert_base.onnx is absent the method is an inert no-op, so this jar is
    // only exercised once a model is dropped in.
    //
    // CPU by default (onnxruntime, pinned to a Java 8-runtime-compatible release). Build with
    // -PuseOnnxGpu to swap in the CUDA-12 GPU build instead — a much larger jar (~400 MB provider
    // DLL) that also needs cuDNN 9 + CUDA-12 cuBLAS on the native search path. The ORT jars are built
    // on Java 11 but RUN on Java 8+, so both satisfy the Java 8 toolchain above. The CUDA-12 Java
    // path is only correct on recent ORT (see microsoft/onnxruntime#19960), hence the newer GPU pin.
    // Presence of -PuseOnnxGpu enables it; -PuseOnnxGpu=false disables. (A bare -PuseOnnxGpu sets the
    // value to "" — treat empty as "on" so the flag works without =true.)
    val useOnnxGpuProp = project.findProperty("useOnnxGpu")?.toString()?.lowercase()
    val useOnnxGpu = useOnnxGpuProp != null && useOnnxGpuProp !in listOf("false", "0", "no")
    if (useOnnxGpu) {
        implementation("com.microsoft.onnxruntime:onnxruntime_gpu:1.20.0")
    } else {
        implementation("com.microsoft.onnxruntime:onnxruntime:1.16.3")
    }

    // Optional GPU acceleration (NVIDIA): JCuda runtime + cuFFT, with Windows x86_64 natives.
    // The natives jars bundle the CUDA runtime/cuFFT libs, so only an NVIDIA driver is required
    // (no CUDA toolkit install). GpuFft falls back to the CPU FFT if any of this fails to load.
    val jcudaVer = "12.6.0"
    val jcudaClassifier = "windows-x86_64"
    implementation("org.jcuda:jcuda:$jcudaVer") { isTransitive = false }
    implementation("org.jcuda:jcufft:$jcudaVer") { isTransitive = false }
    implementation("org.jcuda:jcuda-natives:$jcudaVer:$jcudaClassifier")
    implementation("org.jcuda:jcufft-natives:$jcudaVer:$jcudaClassifier")

    // Testing
    testImplementation(kotlin("test"))
    testImplementation("junit:junit:4.13.2")
}

application {
    mainClass.set("com.example.FFTT04M.desktop.MainKt")
}

// Headless validation runner for the fractionation methods (SOUND_FRACTIONATION.md §3).
// Usage: ./gradlew :desktop:fractionateCli --args="D:\AndroidProjects\true_cough"
tasks.register<JavaExec>("fractionateCli") {
    group = "application"
    description = "Run all pure-Kotlin fractionation methods over a folder; dump JSONL + overlay PNGs."
    mainClass.set("com.example.FFTT04M.desktop.FractionateCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
}

// Supervised fragment-level phoneme codebook + decode (PHONEME_CODEBOOK.md).
tasks.register<JavaExec>("phonemeCodebookCli") {
    group = "application"
    description = "Build a per-label phoneme codebook from labelled clips, then decode all clips."
    mainClass.set("com.example.FFTT04M.desktop.PhonemeCodebookCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("hubert.feat", System.getProperty("hubert.feat") ?: "")   // -Dhubert.feat=true → HuBERT window features
    systemProperty("single.alphabet", System.getProperty("single.alphabet") ?: "")   // -Dsingle.alphabet=true → one global hex alphabet
    systemProperty("codebook.k", System.getProperty("codebook.k") ?: "")   // -Dcodebook.k=256 → 256 phonemes
    systemProperty("purify.mixed", System.getProperty("purify.mixed") ?: "")   // -Dpurify.mixed=true → route bg windows out of cough-tag clips
    systemProperty("codebook.only", System.getProperty("codebook.only") ?: "")   // -Dcodebook.only=true → build codebook, skip decode-all
    systemProperty("segedit.weight", System.getProperty("segedit.weight") ?: "")   // -Dsegedit.weight=N → Tier-B exemplar duplicate-weight (default 8)
    systemProperty("auto.win", System.getProperty("auto.win") ?: "")   // -Dauto.win=N → windows taken per AUTO-labelled clip
    systemProperty("impulse.cap", System.getProperty("impulse.cap") ?: "")   // -Dimpulse.cap=N → own fragment budget for impulsive auto clips
    systemProperty("exclude.ids", System.getProperty("exclude.ids") ?: "")   // -Dexclude.ids=<file> → clip ids held out of TRAINING
    systemProperty("cough.lambda", System.getProperty("cough.lambda") ?: "")   // -Dcough.lambda=X → other-not-cough weight in coughScore (default 0.4)
    // HARD heap cap: a monster clip's O(T^2) HuBERT attention OOMs this forked JVM instead of the machine.
    maxHeapSize = "3g"
}

// One-off: visualise the bronchitis typical→recovering progression as a HuBERT PCA cloud.
tasks.register<JavaExec>("bronchitisCloud") {
    group = "application"
    description = "Render BT (typical) vs DH (recovering) bronchitis clips as a HuBERT PCA-2D cloud PNG."
    mainClass.set("com.example.FFTT04M.desktop.BronchitisCloud")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
}

// Unsupervised cluster discovery over whole-clip HuBERT embeddings (labels used only for scoring).
tasks.register<JavaExec>("unsupervisedCluster") {
    group = "application"
    description = "Cluster HuBERT whole-clip embeddings unsupervised; score vs labels (purity/NMI/ARI) + PCA PNG."
    mainClass.set("com.example.FFTT04M.desktop.UnsupervisedCluster")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("cluster.corpus", System.getProperty("cluster.corpus") ?: "")   // -Dcluster.corpus=p3|ALLDATA
    systemProperty("cluster.ks", System.getProperty("cluster.ks") ?: "")            // -Dcluster.ks=5,8,10,12
    systemProperty("cluster.max", System.getProperty("cluster.max") ?: "")          // -Dcluster.max=30000 sample cap
    systemProperty("cluster.exclude", System.getProperty("cluster.exclude") ?: "")  // -Dcluster.exclude=voice,noise
    systemProperty("cluster.embedOnly", System.getProperty("cluster.embedOnly") ?: "")  // -Dcluster.embedOnly=true → fill clipemb cache, stop
    systemProperty("cluster.binary", System.getProperty("cluster.binary") ?: "")    // -Dcluster.binary=true → cough/not-cough eval
    systemProperty("cluster.segbinary", System.getProperty("cluster.segbinary") ?: "")  // -Dcluster.segbinary=true → segment-level
    systemProperty("cluster.probe", System.getProperty("cluster.probe") ?: "")          // -Dcluster.probe=true → run head on clips
    systemProperty("cluster.wavelet", System.getProperty("cluster.wavelet") ?: "")   // -Dcluster.wavelet=true → CWT-image classifier
    systemProperty("cluster.wavgrid", System.getProperty("cluster.wavgrid") ?: "")   // -Dcluster.wavgrid=48 image size
    for (p in listOf("cluster.wavmlp","cluster.mlp.hidden","cluster.mlp.iters")) systemProperty(p, System.getProperty(p) ?: "")
    for (p in listOf("seg.max", "seg.win", "seg.hop", "seg.maxwin")) systemProperty(p, System.getProperty(p) ?: "")
    // HARD heap cap: a runaway allocation OOMs this forked JVM instead of thrashing the whole machine.
    maxHeapSize = "3g"
}

// Non-destructive cough harvester: isolate + extract likely coughs from a corpus into a bucketed review
// folder + manifest (all cores, DSP-only). Usage: -Dharvest.source=D:\AndroidProjects\ALLDATA
tasks.register<JavaExec>("harvestCoughs") {
    group = "application"
    description = "Isolate + extract likely coughs from a corpus into a review folder, bucketed by metadata."
    mainClass.set("com.example.FFTT04M.desktop.HarvestCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("harvest.source", System.getProperty("harvest.source") ?: "")
    systemProperty("harvest.out", System.getProperty("harvest.out") ?: "")
    maxHeapSize = "3g"
}

// Verify harvested coughs with the trained head (P(cough)); low-P → _rejected_lowP/. -PuseOnnxGpu.
tasks.register<JavaExec>("verifyHarvest") {
    group = "application"
    description = "Run the cough head over harvested segments; move likely non-coughs into _rejected_lowP/."
    mainClass.set("com.example.FFTT04M.desktop.HarvestVerify")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("verify.dir", System.getProperty("verify.dir") ?: "")
    systemProperty("verify.threshold", System.getProperty("verify.threshold") ?: "")
    systemProperty("verify.scoreOnly", System.getProperty("verify.scoreOnly") ?: "")  // rescore all, move nothing
    maxHeapSize = "3g"
}

// Decode the whole harvest with the exported hallmark codebook + fuse with head+wavelet consensus (triage).
tasks.register<JavaExec>("hallmarkDecode") {
    group = "application"
    description = "Hallmark-hit decode every harvested segment; fuse with head+wavelet to shrink the review pile."
    mainClass.set("com.example.FFTT04M.desktop.HallmarkDecodeCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("hd.harvest", System.getProperty("hd.harvest") ?: "")
    maxHeapSize = "3g"
}

// Discover cough-HALLMARK HuBERT units from consensus-labelled harvest segments (cough-specific phonemes).
tasks.register<JavaExec>("coughPhonemes") {
    group = "application"
    description = "Cluster HuBERT windows from consensus cough/not-cough segments; rank units by cough-specificity."
    mainClass.set("com.example.FFTT04M.desktop.CoughPhonemeCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    for (p in listOf("cp.harvest", "cp.perclass", "cp.k", "cp.prec", "cp.minsup", "cp.export")) systemProperty(p, System.getProperty(p) ?: "")
    maxHeapSize = "3g"
}

// Ridge ("squiggle") curvature/slope stats grouped by manual label, straight from the labelled clips.
tasks.register<JavaExec>("ridgeCheck") {
    group = "application"
    description = "Report ridge curvature/slope sign + start/peak/end freq per manual label (e.g. croup)."
    mainClass.set("com.example.FFTT04M.desktop.RidgeCheckCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("ridge.labels", System.getProperty("ridge.labels") ?: "")
    maxHeapSize = "3g"
}

// Headless verification for MultiRidgeExtractor: prints detected squiggle events + the decode windows
// they cover, for eyeballing against known "chopped squiggle" repro clips without opening the GUI.
tasks.register<JavaExec>("squiggleDetect") {
    group = "application"
    description = "Run multi-event ridge (squiggle) detection over clips and print events vs. decode windows."
    mainClass.set("com.example.FFTT04M.desktop.SquiggleDetectCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("squiggle.clips", System.getProperty("squiggle.clips") ?: "")
    maxHeapSize = "3g"
}

// Usage: ./gradlew :desktop:squiggleSweep -Dsweep.source=D:\AndroidProjects\true_cough -Dsweep.out=G:\squiggles -Dsweep.cwt=true
tasks.register<JavaExec>("squiggleSweep") {
    group = "application"
    description = "Sweep a corpus of complete clips for 300-2000Hz ridge squiggles → out folder (WAV + CWT jpg + manifest)."
    mainClass.set("com.example.FFTT04M.desktop.SquiggleSweepCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("sweep.source", System.getProperty("sweep.source") ?: "")
    systemProperty("sweep.out", System.getProperty("sweep.out") ?: "")
    systemProperty("sweep.cwt", System.getProperty("sweep.cwt") ?: "")
    maxHeapSize = "6g"
}

// Precompute per-phoneme FFT (average spectrum + exemplar spectrogram) for the desktop Phoneme-FFT atlas.
tasks.register<JavaExec>("phonemeFft") {
    group = "application"
    description = "Assign corpus windows to codebook phonemes; write each phoneme's avg FFT + exemplar spectrogram."
    mainClass.set("com.example.FFTT04M.desktop.PhonemeFftCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    for (p in listOf("fft.codebook", "fft.corpus")) systemProperty(p, System.getProperty(p) ?: "")
    maxHeapSize = "3g"
}

// Headless ingest of manually-labelled USB-import clips → device_ingest + manual_comments.json (GUI parity).
tasks.register<JavaExec>("ingestClips") {
    group = "application"
    description = "Ingest USB-import clips with manual-comment sidecars into the training corpus."
    mainClass.set("com.example.FFTT04M.desktop.IngestCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("ingest.source", System.getProperty("ingest.source") ?: "")
    maxHeapSize = "2g"
}

// Re-gate the harvest through the trained CoughForest (mobile's real gate) + 3-way consensus. CPU, all cores.
tasks.register<JavaExec>("forestScore") {
    group = "application"
    description = "Score harvested segments with the CoughForest; join wavelet+head for a 3-way comparison."
    mainClass.set("com.example.FFTT04M.desktop.HarvestForestCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("hf.harvest", System.getProperty("hf.harvest") ?: "")
    maxHeapSize = "3g"
}

// CWT-image cough classifier over the harvest, compared head-to-head vs the HuBERT head (+ contamination
// guard). Needs harvest CWT jpgs + per-bucket *_verified.csv (verifyHarvest -Dverify.threshold=0).
tasks.register<JavaExec>("harvestClassify") {
    group = "application"
    description = "Train a wavelet-image cough classifier on ALLDATA, predict on harvest, compare vs HuBERT head."
    mainClass.set("com.example.FFTT04M.desktop.HarvestClassifyCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    for (p in listOf("hc.alldata", "hc.harvest", "hc.grid", "hc.maxtrain")) systemProperty(p, System.getProperty(p) ?: "")
    maxHeapSize = "3g"
}

// Stacked multi-signal cough-isolation gate (see COUGH_ISOLATION.md): joins harvest_compare/forest/
// hallmark CSVs, trains a fused LR over head+wavelet+forest+hallmark, 5-fold CV vs each single method,
// saves data/codebooks/cough_gate.json + cough_harvest/cough_gate.csv. No GPU re-burn.
tasks.register<JavaExec>("coughGate") {
    group = "application"
    description = "Train + evaluate the stacked cough-isolation gate over existing harvest signal CSVs."
    mainClass.set("com.example.FFTT04M.desktop.CoughGateCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("gate.harvest", System.getProperty("gate.harvest") ?: "")
    maxHeapSize = "3g"
}

// Competitive cough/not-cough evaluation over ALLDATA under canonical CoughTruth (user's 5 conditions):
// OR-pool each method's per-segment calls to clip level, report recall(POS-bag)/FP(hard-neg) per method
// + per-source. No GPU. Usage: -Deval.alldata=D:\AndroidProjects\ALLDATA -Deval.harvest=D:\AndroidProjects\cough_harvest
tasks.register<JavaExec>("coughEval") {
    group = "application"
    description = "Competitive cough/not-cough eval over ALLDATA (recall on positive bags, FP on hard negatives)."
    mainClass.set("com.example.FFTT04M.desktop.CoughEvalCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    systemProperty("eval.harvest", System.getProperty("eval.harvest") ?: "")
    maxHeapSize = "3g"
}

// Best multimodal cough-vs-EXPIRATION discriminator (the residual boundary): stack HuBERT (cached) +
// DSP look-back + static, ablation + inspiration-rapidity test. -Deval.alldata=...
tasks.register<JavaExec>("coughVsExp") {
    group = "application"
    description = "Multimodal cough-vs-expiration discriminator (HuBERT + DSP look-back + static), ablated."
    mainClass.set("com.example.FFTT04M.desktop.CoughVsExpCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    maxHeapSize = "4g"
}

// KEYSTONE: multi-class post-inspiration classifier over RespiratoryEvent look-back features
// (expiration/cough/sneeze/snore/speech). Coswara + ESC-50, DSP only. -Deval.alldata=...
tasks.register<JavaExec>("inspirationClassify") {
    group = "application"
    description = "Keystone: 5-class post-inspiration classifier (RespiratoryEvent look-back) vs static baseline."
    mainClass.set("com.example.FFTT04M.desktop.InspirationClassifyCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    maxHeapSize = "4g"
}

// Test: anchor analysis on the INSPIRATION onset (shared by cough+breath) and classify the post-
// inspiration window — controlling for the shared inspiratory phase. Coswara cough vs breath. -Deval.alldata=...
tasks.register<JavaExec>("respiratoryPhase") {
    group = "application"
    description = "Inspiration-anchored cough-vs-breath test (control for the shared inspiratory phase)."
    mainClass.set("com.example.FFTT04M.desktop.RespiratoryPhaseCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    maxHeapSize = "4g"
}

// Concept test: does a ONE-CLASS cough library (cough-only codebook) reject non-coughs, and how does
// rejection vary by negative type? Cached HuBERT, no GPU. -Deval.alldata=...
tasks.register<JavaExec>("coughOneClass") {
    group = "application"
    description = "One-class cough library: build cough-only codebook, score fit, report rejection by negative type."
    mainClass.set("com.example.FFTT04M.desktop.CoughOneClassCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    maxHeapSize = "4g"
}

// Hypothesis test: do temporal spectral-trajectory (cough-phase) features separate cough from breath
// better than static features? Coswara matched cough vs breath, DSP only. -Deval.alldata=...
tasks.register<JavaExec>("inspirationTest") {
    group = "application"
    description = "Test SpectralDynamics (cough-phase trajectory) vs WholeClipFeatures on coswara cough-vs-breath."
    mainClass.set("com.example.FFTT04M.desktop.InspirationTestCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    maxHeapSize = "4g"
}

// Step 2: evaluate on the user's OWN device recordings (manual hard labels, condition 2). Whole-clip
// forest+squiggle, no GPU — the in-domain test the ALLDATA head can't give. Usage: -Ddevice.dir=...
tasks.register<JavaExec>("deviceEval") {
    group = "application"
    description = "Evaluate whole-clip forest on the user's device recordings vs manual hard labels."
    mainClass.set("com.example.FFTT04M.desktop.DeviceEvalCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("device.dir", System.getProperty("device.dir") ?: "")
    systemProperty("device.manual", System.getProperty("device.manual") ?: "")
    maxHeapSize = "4g"
}

// Specialist cough-vs-{breath,speech} discriminator on coswara-matched HuBERT embeddings (cached, no GPU)
// → cough_specialist.csv (OOF scores). Targets the residual breathing/speech false positives.
tasks.register<JavaExec>("breathHead") {
    group = "application"
    description = "Train coswara-matched cough-vs-breath/speech HuBERT specialist → cough_specialist.csv (OOF)."
    mainClass.set("com.example.FFTT04M.desktop.BreathHeadCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    systemProperty("eval.harvest", System.getProperty("eval.harvest") ?: "")
    maxHeapSize = "4g"
}

// Impulse veto: cough-vs-impulsive-noise head on cached HuBERT clip embeddings (no GPU) ->
// data/codebooks/impulse_veto.json + impulse_veto_scores.json; -Dveto.eval=<dir> keeps data/codebooks untouched.
tasks.register<JavaExec>("impulseVeto") {
    group = "application"
    description = "Train the whole-clip impulse veto (coughs vs gun shots/barks/knocks) on cached HuBERT embeddings."
    mainClass.set("com.example.FFTT04M.desktop.ImpulseVetoCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("veto.eval", System.getProperty("veto.eval") ?: "")       // -Dveto.eval=<dir> -> experiment output dir
    systemProperty("exclude.ids", System.getProperty("exclude.ids") ?: "")   // -Dexclude.ids=<file> -> ids (and their groups) held out
    systemProperty("impulse.tau", System.getProperty("impulse.tau") ?: "")   // -Dimpulse.tau=X -> veto threshold (default 0.1)
    systemProperty("veto.devmass", System.getProperty("veto.devmass") ?: "") // -Dveto.devmass=X -> device coughs share of training mass (default 0.05)
    systemProperty("veto.lodo", System.getProperty("veto.lodo") ?: "")       // -Dveto.lodo=true -> device folds by serial (unseen phone), not serial+day
    systemProperty("veto.l2", System.getProperty("veto.l2") ?: "")           // -Dveto.l2=X -> L2 strength of the head
    maxHeapSize = "4g"
}

// Clip-level META-FUSER over both method families (seg-OR content signals + whole-clip forest) — the
// recommended best cough/not-cough gate. Trains + evaluates on existing CSVs, no GPU.
tasks.register<JavaExec>("forestOof") {
    group = "application"
    description = "Participant-folded OOF refit of the whole-clip CoughForest on ALLDATA (measurement only)."
    mainClass.set("com.example.FFTT04M.desktop.ForestOofCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    systemProperty("oof.out", System.getProperty("oof.out") ?: "")
    maxHeapSize = "6g"
}

tasks.register<JavaExec>("headOof") {
    group = "application"
    description = "Participant-folded OOF refit of the ALLDATA HuBERT cough head from cached embeddings (CPU, measurement only)."
    mainClass.set("com.example.FFTT04M.desktop.HeadOofCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    for (k in listOf("eval.alldata", "eval.harvest", "oof.out"))
        systemProperty(k, System.getProperty(k) ?: "")
    maxHeapSize = "6g"
}

tasks.register<JavaExec>("clipGate") {
    group = "application"
    description = "Train + evaluate the clip-level meta-fuser over seg-OR + whole-clip signals."
    mainClass.set("com.example.FFTT04M.desktop.ClipGateCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    systemProperty("eval.harvest", System.getProperty("eval.harvest") ?: "")
    systemProperty("clip.folds", System.getProperty("clip.folds") ?: "")   // -Dclip.folds=participant -> grouped CV, saves nothing
    systemProperty("clip.drop", System.getProperty("clip.drop") ?: "")     // -Dclip.drop=f1,f2 -> feature ablation, saves nothing
    systemProperty("clip.forestOof", System.getProperty("clip.forestOof") ?: "")   // -Dclip.forestOof=forest_oof.csv -> leak-free wc_forest, saves nothing
    systemProperty("clip.headOof", System.getProperty("clip.headOof") ?: "")       // -Dclip.headOof=head_oof.csv -> leak-free seg_maxHead, saves nothing
    systemProperty("clip.headOofCol", System.getProperty("clip.headOofCol") ?: "") // column of head_oof.csv (default maxHeadOOF)
    maxHeapSize = "3g"
}

// Headless Build ALLDATA (same builder as the GUI button) — timing / resume regression checks.
tasks.register<JavaExec>("allDataBuild") {
    group = "application"
    description = "Build ALLDATA headless: -Dalldata.src=<sources> -Dalldata.out=<out> [-Dalldata.images=true]."
    mainClass.set("com.example.FFTT04M.desktop.AllDataBuildCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    for (k in listOf("alldata.src", "alldata.out", "alldata.images"))
        systemProperty(k, System.getProperty(k) ?: "")
    maxHeapSize = "3g"
}

// Whole-clip (segmenter-independent) scorer over ALLDATA: forest P(cough) + squiggle + speech cues →
// cough_wholeclip.csv, the parallel method family for coughEval. All cores, no GPU.
tasks.register<JavaExec>("allDataScore") {
    group = "application"
    description = "Score every ALLDATA clip whole-clip (forest+squiggle+speech) → cough_wholeclip.csv."
    mainClass.set("com.example.FFTT04M.desktop.AllDataScoreCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    systemProperty("eval.harvest", System.getProperty("eval.harvest") ?: "")
    maxHeapSize = "4g"
}

// Per-segment DSP features for the gate's two ORTHOGONAL signals (squiggle chirp + speech cues),
// computed directly on each harvest segment WAV → cough_harvest/harvest_dsp.csv. All cores, no GPU.
tasks.register<JavaExec>("harvestDsp") {
    group = "application"
    description = "Compute squiggle + speech-cue DSP features per harvest segment → harvest_dsp.csv."
    mainClass.set("com.example.FFTT04M.desktop.HarvestDspCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("gate.harvest", System.getProperty("gate.harvest") ?: "")
    maxHeapSize = "3g"
}

// Headless CWT/FFT image generation over a folder (resumable, all cores, GPU CWT via jcufft).
// e.g. -Dimage.dir=D:\AndroidProjects\cough_harvest\cough_found_in_other -Dimage.skip=_rejected_lowP
tasks.register<JavaExec>("cwtImages") {
    group = "application"
    description = "Render CWT (GPU) / FFT images for every WAV under a folder; skips clips already imaged."
    mainClass.set("com.example.FFTT04M.desktop.ImageCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("image.dir", System.getProperty("image.dir") ?: "")
    systemProperty("image.mode", System.getProperty("image.mode") ?: "")
    systemProperty("image.skip", System.getProperty("image.skip") ?: "")
    systemProperty("image.list", System.getProperty("image.list") ?: "")
    systemProperty("image.cancelAfterMs", System.getProperty("image.cancelAfterMs") ?: "")
    maxHeapSize = "3g"
}

// THE gating validation for the breath-specificity breakthrough: does linear->MLP unlock (coswara,
// BreathSpecCli round 3) TRANSFER to real device audio, in-domain (no ALLDATA/coswara training)?
// Computes/caches whole-clip HuBERT embeddings for the user's manually-labelled device clips (needs
// desktop/native/hubert/hubert_base.onnx; CPU inference is fine for ~1-2k clips), 5-fold linear-vs-MLP.
tasks.register<JavaExec>("deviceHubertEval") {
    group = "application"
    description = "In-domain linear-vs-MLP HuBERT comparison on the user's own labelled device recordings."
    mainClass.set("com.example.FFTT04M.desktop.DeviceHubertEvalCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("device.dir", System.getProperty("device.dir") ?: "")
    systemProperty("device.manual", System.getProperty("device.manual") ?: "")
    maxHeapSize = "4g"
}

// Breath-specificity refinement: reframes the metric as breath-FP @ fixed 90% cough-recall -> false-
// alarms/hour under the real breath base rate (not balanced accuracy), adds segment-HuBERT + MFCC-
// dynamics modalities (marginal-gain ablation), hard-negative mining + upweighted retrain, and an
// end-to-end one-class-library -> discriminative-gate cascade. Cached embeddings only, no GPU.
// Train the on-device cough/not-cough VOTING head in-domain on the user's labelled device clips: fuses
// forestP + HuBERT-head P + DSP speech/breath cues into one calibrated P(cough). Saves cough_vote.json.
tasks.register<JavaExec>("deviceCoughGate") {
    group = "application"
    description = "Train the in-domain cough-vote fuser (forest + HuBERT head + DSP cues) → cough_vote.json."
    mainClass.set("com.example.FFTT04M.desktop.DeviceCoughGateCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("vote.mlp", System.getProperty("vote.mlp") ?: "")
    systemProperty("vote.nosave", System.getProperty("vote.nosave") ?: "")   // -Dvote.nosave=true -> evaluate only, write no model
    systemProperty("vote.groupday", System.getProperty("vote.groupday") ?: "") // -Dvote.groupday=true -> CV folds by recording day
    systemProperty("vote.oofcsv", System.getProperty("vote.oofcsv") ?: "")   // -Dvote.oofcsv=<path> -> write per-clip out-of-fold votes
    maxHeapSize = "4g"
}

tasks.register<JavaExec>("breathSpec") {
    group = "application"
    description = "Breath-FP@90%recall -> alarms/hour; seg-HuBERT+MFCC ablation; hard-neg upweight; one-class cascade."
    mainClass.set("com.example.FFTT04M.desktop.BreathSpecCli")
    classpath = sourceSets["main"].runtimeClasspath
    systemProperty("java.awt.headless", "true")
    systemProperty("eval.alldata", System.getProperty("eval.alldata") ?: "")
    systemProperty("breath.rate", System.getProperty("breath.rate") ?: "")
    maxHeapSize = "4g"
}

// Create fat JAR for direct execution (visible window)
tasks.register<Jar>("fatJar") {
    manifest {
        attributes["Main-Class"] = "com.example.FFTT04M.desktop.MainKt"
    }
    duplicatesStrategy = DuplicatesStrategy.EXCLUDE
    from(sourceSets.main.get().output)
    dependsOn(configurations.runtimeClasspath)
    from({
        configurations.runtimeClasspath.get().filter { it.exists() }.map { if (it.isDirectory) it else zipTree(it) }
    })
    archiveFileName.set("CoughAnalyzer.jar")
}

// ---- Version-letter stamp (parity with the mobile launcher-icon letter) ---------------------
// Each build advances a letter a..z,A..Z (cycling) and writes it into a generated resource the app
// reads (BuildInfo) and shows top-right in the title. Mirrors the phone's icon_letter_index.txt.
val versionLetterDir = layout.buildDirectory.dir("generated/version").get().asFile
val generateVersionLetter = tasks.register("generateVersionLetter") {
    val counter = file("version_letter_index.txt")
    val outDir = versionLetterDir
    outputs.dir(outDir)
    outputs.upToDateWhen { false }   // advance the letter on every build
    doLast {
        val seq = (('a'..'z') + ('A'..'Z'))
        val idx = counter.takeIf { it.exists() }?.readText()?.trim()?.toIntOrNull() ?: 0
        val letter = seq[((idx % 52) + 52) % 52]
        counter.writeText((idx + 1).toString())
        outDir.mkdirs()
        outDir.resolve("version.properties").writeText("letter=$letter\nindex=$idx\n")
        println("Desktop version letter: '$letter' (build index $idx)")
    }
}
sourceSets["main"].resources.srcDir(versionLetterDir)
tasks.named("processResources") { dependsOn(generateVersionLetter) }
