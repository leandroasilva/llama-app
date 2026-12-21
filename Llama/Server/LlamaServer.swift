import Foundation
import os.log

/// Essential errors that can occur during llama-server operations
enum LlamaServerError: Error, LocalizedError, Equatable {
  case launchFailed(String)
  case invalidPath(String)
  case portInUse(port: Int, by: String)

  var errorDescription: String? {
    switch self {
    case .launchFailed(let reason):
      return "Failed to start server: \(reason)"
    case .invalidPath(let path):
      return "Invalid file: \(path)"
    case .portInUse(let port, let by):
      return "Port \(port) is in use by \(by)"
    }
  }
}

/// Manages the llama-server binary process lifecycle and health monitoring.
///
/// The server runs *continuously*: it's started once at app launch (see
/// `ensureCLIThenStartServer` in `LlamaApp`) and stays up in router mode to host
/// the webui and serve requests even with no model loaded -- models load/unload
/// in-place, the process doesn't. So callers can assume it's running; don't add
/// "start it if it's down" logic to open the webui or reach an endpoint.
@MainActor
class LlamaServer {
  /// Singleton instance for app-wide server management
  static let shared = LlamaServer()

  /// Default port the server listens on. llama.cpp is moving its own default
  /// from 8080 to 9931 (it already warns about the change on 8080); we move
  /// ahead of it so URLs the app prints line up with a plain `llama serve`,
  /// and so the switch breaks as few users as possible.
  nonisolated static let defaultPort = 9931

  /// The effective port: the user's override if set, else the default.
  nonisolated static var port: Int { UserSettings.serverPort ?? defaultPort }

  /// The API key the app must present on requests to its own server, or `nil`
  /// when there is nothing to present.
  ///
  /// The server only carries a key while it's reachable beyond loopback (see
  /// `buildLaunchSpec`); on loopback it starts without one and would ignore the
  /// header anyway. Returns the stored key without generating one, so a request
  /// never creates a key the server wasn't started with.
  nonisolated static var requestAPIKey: String? {
    guard UserSettings.networkBindAddress != nil else { return nil }
    return UserSettings.serverAPIKey
  }

  /// Whether `port` is free to bind on localhost right now. Used to validate a
  /// user-chosen port before saving it, so a conflict is caught at the point of
  /// the action rather than as an opaque server failure later. (Best-effort:
  /// the port could still get taken between this check and the server binding.)
  nonisolated static func isPortAvailable(_ port: Int) -> Bool {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    guard fd >= 0 else { return true }  // can't probe -- don't block the user
    defer { close(fd) }

    var addr = sockaddr_in()
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = in_port_t(port).bigEndian
    addr.sin_addr.s_addr = inet_addr("127.0.0.1")

    // No SO_REUSEADDR: we want bind to fail if something already holds the port.
    let result = withUnsafePointer(to: &addr) {
      $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
        bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
      }
    }
    return result == 0
  }

  /// The address the server will actually bind, which is the configured one
  /// only while the machine still holds it.
  ///
  /// A specific address can stop existing between launches -- Tailscale logged
  /// out, a VPN down, a hand-set IP from another network. `llama serve` would
  /// fail to bind and the app would look broken, for a setting the user can't
  /// see is now stale. Falling back to loopback keeps the server working, and
  /// it fails in the safe direction: less reachable than asked for, never
  /// more. It's also self-healing -- the address comes back, the next start
  /// uses it again.
  ///
  /// `0.0.0.0` isn't an interface address and always binds, so it's taken as-is.
  nonisolated static var effectiveBindAddress: String? {
    var args: [String: Any] = ["localAddrs": Array(LocalNetwork.ipv4Addresses().values)]
    if let configured = UserSettings.networkBindAddress { args["configured"] = configured }
    return LlamaCore.callValue("server.effectiveBindAddress", "address", args)
  }

  /// The custom web app folder the server will actually serve, which is the
  /// configured one only while it still has an `index.html`.
  ///
  /// Same reasoning as `effectiveBindAddress`: a folder can be moved or
  /// deleted between launches, and `llama serve --path` on a missing folder
  /// would leave `/` answering 404 -- a chat that's just gone, for a setting
  /// the user can't see is now stale. Falling back to the built-in UI keeps a
  /// working chat, and it's self-healing: put the folder back and the next
  /// start serves it again.
  nonisolated static var effectiveWebUIDirectory: String? {
    guard let dir = UserSettings.customWebUIDirectory else { return nil }
    return LlamaCore.callValue(
      "server.effectiveWebuiDirectory", "directory", ["configured": dir.path])
  }

  /// Whether `dir` has the `index.html` the server hands out for `/`. The
  /// server serves files as-is, with no fallback page, so a folder without one
  /// would answer every visit to the root with a 404.
  nonisolated static func hasIndexPage(_ dir: URL) -> Bool {
    FileManager.default.fileExists(atPath: dir.appendingPathComponent("index.html").path)
  }

  /// Returns the host string for server URLs.
  /// If network bind address is set, uses that (resolving 0.0.0.0 to the actual local IP).
  /// Otherwise defaults to "localhost".
  static var resolvedHost: String {
    var args: [String: Any] = [
      "addresses": LocalNetwork.ipv4Addresses().map { [$0.key, $0.value] }
    ]
    if let bind = effectiveBindAddress { args["effectiveBind"] = bind }
    if let primary = LocalNetwork.primaryInterfaceName() { args["primary"] = primary }
    return LlamaCore.callValue("server.resolvedHost", "host", args) ?? "localhost"
  }

  /// The host the app itself should use to reach the server.
  ///
  /// Unlike `resolvedHost` (which produces a URL for *other* devices), this is
  /// about reachability from this machine. With a specific address configured,
  /// loopback is only bound too when the engine is new enough (`hostArgument`),
  /// but the specific address is bound either way -- so the app talks to that,
  /// which keeps this independent of the engine version. `0.0.0.0` already
  /// includes loopback, so localhost stays the cheapest way in.
  nonisolated static var localHost: String {
    var args: [String: Any] = [:]
    if let bind = effectiveBindAddress { args["effectiveBind"] = bind }
    return LlamaCore.callValue("server.localHost", "host", args) ?? "localhost"
  }

  /// Webui URL with the given model preselected via the `?model=` query param
  /// the webui reads. Uses the resolved host so a custom network bind address
  /// (incl. 0.0.0.0 -> local IP) still works.
  ///
  /// `?load=true` makes the webui load the model on arrival instead of waiting
  /// for the first message -- without it, picking a model in the app opens a
  /// page that looks idle until you send something. Landed in engine b10318;
  /// older builds ignore the unknown param, so passing it is safe below the pin.
  static func webuiUrl(modelId: String) -> URL? {
    var components = URLComponents()
    components.scheme = "http"
    components.host = resolvedHost
    components.port = port
    components.path = "/"
    components.queryItems = [
      URLQueryItem(name: "model", value: modelId),
      URLQueryItem(name: "load", value: "true"),
    ]
    return components.url
  }

  private var outputPipe: Pipe?
  private var errorPipe: Pipe?
  private var activeProcess: Process?
  /// Bumped by every `start()`/`stop()`. `start()` runs its port-freeing
  /// pre-flight off the main actor, then compares this token before launching so
  /// a newer `start()`/`stop()` issued meanwhile wins (the older pre-flight bails).
  private var startGeneration = 0
  /// The most recent `start()` pre-flight. Each new pre-flight chains onto this
  /// one so their `reclaimPort()` scans never overlap -- otherwise a superseded
  /// pre-flight's scan could kill the server a newer pre-flight just launched.
  private var startTask: Task<Void, Never>?
  private var healthCheckTask: Task<Void, Error>?
  private let logger = Logger(subsystem: Logging.subsystem, category: "LlamaServer")
  private let api = LlamaServerAPI()
  private let loadMetrics = ModelLoadMetrics()
  private(set) var runtimeMetrics: ServerRuntimeMetrics? {
    didSet {
      guard runtimeMetrics != oldValue else { return }
      NotificationCenter.default.post(name: .LBServerMetricsDidChange, object: self)
    }
  }

  enum ServerState: Equatable {
    case idle
    case loading
    case running
    case error(LlamaServerError)
  }

  var state: ServerState = .idle {
    didSet { NotificationCenter.default.post(name: .LBServerStateDidChange, object: self) }
  }
  var modelStatuses: [String: ModelLoadState] = [:] {
    didSet { NotificationCenter.default.post(name: .LBModelStatusDidChange, object: self) }
  }
  /// The ID of the currently active model, derived from `modelStatuses`.
  /// A model counts as active while it's loaded or in the process of loading.
  /// `--models-max 1` guarantees at most one such model.
  var activeModelId: String? {
    modelStatuses.first { $0.value == .loaded || $0.value == .loading }?.key
  }
  var runtimeModelId: String? {
    modelStatuses.first {
      $0.value == .loaded || $0.value == .loading || $0.value == .sleeping
    }?.key
  }
  var currentResidentBytes: UInt64 { loadMetrics.currentResidentBytes }
  var currentPhysicalFootprintBytes: UInt64 { loadMetrics.currentPhysicalFootprintBytes }
  var mostRecentLoadMetric: ModelLoadMetric? { loadMetrics.mostRecentLoad }
  func mostRecentLoadMetric(for modelId: String) -> ModelLoadMetric? {
    loadMetrics.mostRecentLoad(for: modelId)
  }
  // Store observer token for proper cleanup
  private var settingsObserver: NSObjectProtocol?
  private var performanceObserver: NSObjectProtocol?
  /// The launch spec of the currently running server, so settings changes can
  /// decide whether a full restart is needed (spec changed) or a surgical
  /// in-place reload suffices (spec unchanged, only models.ini content changed).
  private var currentLaunchSpec: LaunchSpec?

  init() {
    // Listen for settings changes and decide whether a full restart is needed.
    // Most settings (hotkey, HF token, UI prefs) don't affect the launch command,
    // so restarting the server would just drop the loaded model for nothing.
    // Only restart when the spec actually changed; otherwise use syncModelList().
    settingsObserver = NotificationCenter.default.addObserver(
      forName: .LBUserSettingsDidChange, object: nil, queue: .main
    ) {
      [weak self] _ in
      MainActor.assumeIsolated {
        self?.handleSettingsChange()
      }
    }

    // Performance changes rewrite model presets, and a loaded model can't
    // change its KV cache, batch sizes or context in place. Restart instead of
    // letting the router unload the resident model and wait for a new request.
    performanceObserver = NotificationCenter.default.addObserver(
      forName: .LBPerformanceSettingsDidChange, object: nil, queue: .main
    ) {
      [weak self] _ in
      MainActor.assumeIsolated {
        // Write the preset even when the server is idle, so the next start
        // picks up the change instead of waiting for an unrelated model sync.
        ModelManager.shared.updateModelsFile()
        self?.reload()
      }
    }
  }

  deinit {
    if let settingsObserver {
      NotificationCenter.default.removeObserver(settingsObserver)
    }
    if let performanceObserver {
      NotificationCenter.default.removeObserver(performanceObserver)
    }
  }

  private func attachOutputHandlers(for process: Process) {
    guard let outputPipe = process.standardOutput as? Pipe,
      let errorPipe = process.standardError as? Pipe
    else { return }

    self.outputPipe = outputPipe
    self.errorPipe = errorPipe

    setHandler(for: outputPipe) { message in
      self.logger.info("llama-server: \(message, privacy: .public)")
    }

    setHandler(for: errorPipe) { message in
      self.logger.error("llama-server error: \(message, privacy: .public)")
      self.notePresetRejection(in: message)
    }
  }

  /// The option name the server last refused, if any (e.g. `temperture`).
  ///
  /// Only user overrides can produce this -- the app's own keys are generated
  /// from a fixed set -- so capturing it turns an opaque "Process crashed" into
  /// the name of the key to fix.
  private var rejectedOption: String?

  /// Records `option 'x' not recognized in preset 'y'` from the server's stderr.
  ///
  /// `llama serve` rejects the whole preset file over one unknown option, so
  /// this is fatal for every model, not just the section that carries it. It
  /// surfaces two ways -- as a startup failure when the process boots with the
  /// bad file, and as a 500 from the in-place reload when the file changes
  /// under a running server -- and the wording is identical, so one match
  /// covers both.
  ///
  /// Keeps only the option name. The server's full sentence names the preset
  /// too, which is jargon the app never shows and makes for a hint too wide to
  /// read; the whole line is already in the log for anyone debugging.
  private func notePresetRejection(in message: String) {
    if let option: String = LlamaCore.callValue(
      "server.presetRejectionOption", "option", ["message": message])
    {
      rejectedOption = option
    }
  }

  /// Drops user overrides and restarts, when the server rejected a user key.
  ///
  /// Returns whether recovery was started, so callers can fall through to their
  /// normal failure handling when this wasn't an override problem. Guarded on
  /// `isSuspended` so a second failure reports honestly instead of looping.
  @discardableResult
  private func recoverFromPresetRejection() -> Bool {
    guard let option = rejectedOption, !UserModelOverrides.isSuspended else { return false }

    rejectedOption = nil
    UserModelOverrides.suspend(dueTo: option)
    logger.error("Suspending user overrides -- unknown option '\(option, privacy: .public)'")
    ModelManager.shared.updateModelsFile()
    // No transient notice here: the menu carries a standing row for as long as
    // overrides stay suspended, which is the honest shape for a state that
    // persists until the user edits the file.
    start()
    return true
  }

  private func setHandler(for pipe: Pipe, logMessage: @escaping (String) -> Void) {
    pipe.fileHandleForReading.readabilityHandler = { fileHandle in
      let data = fileHandle.availableData
      guard !data.isEmpty else {
        fileHandle.readabilityHandler = nil
        return
      }

      guard let output = String(data: data, encoding: .utf8) else { return }
      logMessage(output.trimmingCharacters(in: .whitespacesAndNewlines))
    }
  }

  /// A fully-resolved description of the `llama serve` invocation: the binary
  /// path, its arguments, and the env vars we layer on top of the inherited
  /// environment. `start()` builds one of these and runs it; the settings UI
  /// renders one as a shell command so users can see exactly what's launched
  /// (and so changing a setting visibly changes the command).
  struct LaunchSpec: Equatable {
    let executablePath: String
    let arguments: [String]
    /// How many trailing elements of `arguments` came from the user's
    /// `extraServerArgs` default. Purely presentational: `displayCommand`
    /// renders them on their own commented line so a reader can tell custom
    /// arguments from app-managed ones.
    let extraArgCount: Int
    /// Only the env vars *we* set -- not the full inherited environment.
    let env: [(key: String, value: String)]

    static func == (lhs: LaunchSpec, rhs: LaunchSpec) -> Bool {
      lhs.executablePath == rhs.executablePath
        && lhs.arguments == rhs.arguments
        && lhs.extraArgCount == rhs.extraArgCount
        && lhs.env.count == rhs.env.count
        && zip(lhs.env, rhs.env).allSatisfy { $0.0.key == $0.1.key && $0.0.value == $0.1.value }
    }

    /// A reading-friendly rendering of the command: the env vars as plain
    /// `export` statements up top, then the invocation -- the binary and
    /// subcommand on one line, with each `--flag` (grouped with its value)
    /// hanging-indented below, shell-quoted where needed so the block stays
    /// paste-and-run correct. Rendered by the Rust core (`server.displayCommand`).
    var displayCommand: String {
      LlamaCore.callValue(
        "server.displayCommand", "command",
        [
          "executablePath": executablePath,
          "arguments": arguments,
          "extraArgCount": extraArgCount,
          "env": env.map { [$0.key, $0.value] },
        ]) ?? ""
    }
  }

  /// An empty dir pointed at by `LLAMA_CACHE` to suppress router mode's
  /// automatic model discovery. Without it, llama-server scans the cache and
  /// lists every GGUF it finds; we manage the model list ourselves via
  /// `--models-preset`.
  ///
  /// Lives under Application Support rather than `/tmp`: `/tmp` is shared and
  /// world-writable, so another user (or anything on the machine) could
  /// pre-create the name and point it at their own files. This path is
  /// created by the app, in a directory only the user can write to, so what
  /// the server reads from it is always what we left there.
  nonisolated static let emptyCachePath = UserSettings.appSupportDir
    .appendingPathComponent("empty-cache", isDirectory: true).path

  /// Where the server writes its log (`--log-file`). `~/Library/Logs/<App>` is
  /// the macOS convention for app logs, and Console.app lists `.log` files there
  /// under Log Reports, so users can find it without the Settings button. Named
  /// like `appSupportDir`, so dev and production builds share it the same way.
  /// llama.cpp truncates the file on every start, so it only ever holds the
  /// current server session.
  nonisolated static let logFilePath = FileManager.default
    .urls(for: .libraryDirectory, in: .userDomainMask)[0]
    .appendingPathComponent("Logs/Llama/llama-server.log").path

  /// The `--host` value for a network bind address.
  ///
  /// `llama serve` listens only on the addresses it's given, so binding a
  /// specific one (Tailscale, or a hand-set IP) would otherwise take loopback
  /// away -- `localhost:<port>`, which most OpenAI-compatible clients default
  /// to, would stop answering even on this Mac, and start answering again
  /// whenever the address went away and we fell back to loopback. Listing
  /// loopback alongside keeps localhost working in every mode.
  ///
  /// Only engines new enough to accept a comma-separated host list do; older
  /// ones (and an unreadable version) get the single address, as before.
  /// `0.0.0.0` already covers loopback, and repeating `127.0.0.1` would fail
  /// the second bind. The version gate itself lives in the Rust core
  /// (`server.hostArgument`).
  private static func hostArgument(for bindAddress: String) -> String {
    var args: [String: Any] = ["bindAddress": bindAddress]
    if let build = LlamaInstallManager.shared.currentVersion?.build {
      args["versionBuild"] = build
    }
    return LlamaCore.callValue("server.hostArgument", "host", args) ?? bindAddress
  }

  /// Builds the `llama serve` launch spec from the current settings. Pure with
  /// respect to process state -- it only reads settings, the resolved binary
  /// path and its version -- so the settings UI can call it to preview the
  /// command. Returns nil only when no llama binary is installed.
  static func buildLaunchSpec() -> LaunchSpec? {
    guard let llamaPath = LlamaBinaries.llamaPath else { return nil }

    var args: [String: Any] = [
      "llamaPath": llamaPath,
      "presetsPath": UserSettings.appSupportDir.appendingPathComponent("models.ini").path,
      "logFilePath": Self.logFilePath,
      "hfCacheDirectory": UserSettings.hfCacheDirectory.path,
      "emptyCacheDirectory": Self.emptyCachePath,
      "port": Self.port,
      "fitTargetMb": Int(Model.fitTargetMb),
      "addresses": LocalNetwork.ipv4Addresses().map { [$0.key, $0.value] },
      "agentMode": UserSettings.agentMode,
      "extraArgs": UserSettings.sanitizedExtraArgs,
    ]
    if let bind = UserSettings.networkBindAddress { args["configuredBindAddress"] = bind }
    // Provide a key whenever the server may be reachable off-loopback (the Rust
    // core decides from the *effective* bind whether to actually pass it), so a
    // stale address that falls back to loopback stays keyless. Generated on
    // first exposure and reused after, so the browser web UI only asks for it
    // once.
    if UserSettings.networkBindAddress != nil {
      args["apiKey"] = UserSettings.ensureServerAPIKey()
    }
    if let primary = LocalNetwork.primaryInterfaceName() { args["primaryInterface"] = primary }
    if let build = LlamaInstallManager.shared.currentVersion?.build {
      args["currentVersionBuild"] = build
    }
    if let webui = UserSettings.customWebUIDirectory {
      args["configuredWebUiDirectory"] = webui.path
    }
    if UserSettings.sleepIdleTime != .disabled {
      args["sleepIdleSeconds"] = UserSettings.sleepIdleTime.rawValue
    }

    guard let response = LlamaCore.callJSON("server.buildLaunchSpec", args),
      let spec = response["spec"] as? [String: Any],
      let executablePath = spec["executablePath"] as? String,
      let arguments = spec["arguments"] as? [String],
      let extraArgCount = spec["extraArgCount"] as? Int,
      let envPairs = spec["env"] as? [[String]]
    else { return nil }

    let env = envPairs.compactMap { pair -> (key: String, value: String)? in
      guard pair.count == 2 else { return nil }
      return (key: pair[0], value: pair[1])
    }

    return LaunchSpec(
      executablePath: executablePath, arguments: arguments, extraArgCount: extraArgCount, env: env)
  }

  /// Reclaims `port` by killing any stray `llama serve` still listening on it.
  ///
  /// `stop()` only reaps the process *this* app instance tracks. If a prior
  /// session was force-killed/crashed without cleanly stopping its child, that
  /// orphaned `llama serve` keeps holding the port -- the new launch then fails
  /// to bind and exits, so the stale orphan shadows every future launch and the
  /// webui shows no models. Killing the listener here breaks that cycle.
  ///
  /// Scoped to `llama` processes: if some unrelated app holds the port we leave
  /// it alone. In that case we return the name of the offending process so the
  /// caller can surface the conflict as a clear error instead of letting the
  /// bind fail opaquely; `nil` means the port is now ours to bind.
  nonisolated static func reclaimPort() -> String? {
    // `lsof -ti` prints just the PIDs listening on the TCP port. `-n`/`-P` skip
    // reverse-DNS and service-name lookups -- without them `lsof` can stall for
    // seconds resolving the port/host, which is exactly the pre-flight latency
    // this runs off the main actor to avoid.
    let lsof = Process()
    lsof.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
    lsof.arguments = ["-nP", "-ti", "tcp:\(port)", "-sTCP:LISTEN"]
    let pipe = Pipe()
    lsof.standardOutput = pipe
    lsof.standardError = FileHandle.nullDevice
    guard (try? lsof.run()) != nil else { return nil }
    lsof.waitUntilExit()

    let out = pipe.fileHandleForReading.readDataToEndOfFile()
    let rawPids: [Int] = LlamaCore.callValue(
      "server.extractPids", "pids",
      ["lsofOutput": String(decoding: out, as: UTF8.self)]) ?? []
    let pids = rawPids.map { pid_t($0) }

    // The first non-`llama` process found holding the port, if any -- reported
    // back so the caller can name it in the conflict error.
    var blocker: String? = nil

    for pid in pids {
      // Only kill it if it's actually a `llama` process -- never a stranger
      // that happens to hold the port. `ps -o comm=` prints the executable path.
      let ps = Process()
      ps.executableURL = URL(fileURLWithPath: "/bin/ps")
      ps.arguments = ["-p", "\(pid)", "-o", "comm="]
      let psPipe = Pipe()
      ps.standardOutput = psPipe
      ps.standardError = FileHandle.nullDevice
      guard (try? ps.run()) != nil else { continue }
      ps.waitUntilExit()

      let comm = String(decoding: psPipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        .trimmingCharacters(in: .whitespacesAndNewlines)

      if LlamaCore.callValue("server.isLlamaProcess", "isLlama", ["comm": comm]) ?? false {
        kill(pid, SIGKILL)
      } else if !comm.isEmpty, blocker == nil {
        // A process we won't touch -- keep just its name (not the full path) for
        // a user-facing message.
        blocker = LlamaCore.callValue("server.lastPathComponent", "name", ["path": comm])
      }
    }

    return blocker
  }

  /// Launches llama-server in Router Mode.
  ///
  /// The port-freeing pre-flight -- reaping any process we still track and
  /// scanning/killing a stale orphan holding the port (`lsof`/`ps`) -- can each
  /// block for seconds when the machine is under load. Doing it synchronously on
  /// the main actor froze the UI (LLAMABARN-8M/8S), so we run it off the main
  /// actor and hop back to launch.
  func start() {
    // Fast, non-blocking teardown of the previous run, on the main actor.
    // Setting .idle first tells the outgoing process's termination handler this
    // is an intentional stop (so it won't flip us to an error state); clearing
    // activeProcess hands the actual (blocking) reap to the detached task below.
    state = .idle
    modelStatuses = [:]
    stopStatusPolling()
    cleanUpPipes()
    let previous = activeProcess
    activeProcess = nil

    state = .loading
    startGeneration += 1
    let generation = startGeneration

    // Chain onto any in-flight pre-flight so their `reclaimPort()` scans run
    // strictly one at a time. `reclaimPort()` SIGKILLs *any* `llama` on the port,
    // so if a superseded (older) scan ran concurrently it could kill the server a
    // newer pre-flight had just launched.
    let prior = startTask
    startTask = Task {
      await prior?.value

      // Off the main actor: reap the previous process and reclaim the port from
      // any orphaned `llama serve` a prior crashed session left holding it --
      // otherwise this launch can't bind and would exit. Both can block for
      // seconds under load, so they must not run on the main actor.
      let blocker = await Task.detached {
        Self.terminateAndWait(previous)
        return Self.reclaimPort()
      }.value

      // Back on the main actor. Bail if a newer start()/stop() superseded us
      // while we were off the main actor.
      guard generation == startGeneration, state == .loading else { return }

      // If some *other* process (one we won't kill) still holds the port, don't
      // launch into a silent bind failure -- surface a clear conflict instead.
      // The `isPortAvailable` re-check guards against the blocker having exited
      // since the scan (a stale blocker), so we only error on a real conflict.
      if let blocker, !Self.isPortAvailable(Self.port) {
        logger.error(
          "port \(Self.port) is held by \(blocker, privacy: .public); not launching server")
        state = .error(.portInUse(port: Self.port, by: blocker))
        return
      }

      launchServerProcess()
    }
  }

  /// Builds the launch spec and starts the llama-server process. Main-actor only,
  /// run after `start()`'s off-main pre-flight has freed the port. Fast: nothing
  /// here blocks (`process.run()` returns immediately).
  private func launchServerProcess() {
    // Resolve the launch spec up front; a missing install surfaces as an error.
    guard let spec = Self.buildLaunchSpec() else {
      logger.error("llama binary not found")
      state = .error(.invalidPath("llama"))
      return
    }

    // Remember the spec so settings changes can compare and decide whether a
    // restart is actually needed, or if an in-place reload suffices.
    currentLaunchSpec = spec

    // Ensure the empty-cache dir referenced by LLAMA_CACHE exists.
    try? FileManager.default.createDirectory(
      atPath: Self.emptyCachePath, withIntermediateDirectories: true)
    // llama.cpp opens `--log-file` with `fopen`, which won't create missing
    // folders -- without this the server runs but silently writes no log.
    try? FileManager.default.createDirectory(
      atPath: (Self.logFilePath as NSString).deletingLastPathComponent,
      withIntermediateDirectories: true)

    // All paths in models.ini are absolute, so CWD is mostly cosmetic —
    // but point it at Application Support so stray relative writes (if any) don't leak into $HOME.
    let workingDirectory = UserSettings.appSupportDir.path

    let process = Process()
    process.executableURL = URL(fileURLWithPath: spec.executablePath)
    process.arguments = spec.arguments
    process.currentDirectoryURL = URL(fileURLWithPath: workingDirectory)

    // Drop any inherited LLAMA_ARG_* variables. llama.cpp maps every flag to an
    // LLAMA_ARG_<NAME> env var, and an env var still governs the setting when the
    // matching CLI flag is absent. We pass an explicit --host either way, but a
    // stray LLAMA_ARG_* in the parent environment (a shell, a dev tool, a copied
    // Docker-style env) could otherwise rebind or reconfigure the server behind
    // the exposure consent guard's back.
    var environment = ProcessInfo.processInfo.environment
    for key in environment.keys where key.hasPrefix("LLAMA_ARG_") {
      environment.removeValue(forKey: key)
    }
    for (key, value) in spec.env { environment[key] = value }
    process.environment = environment

    process.standardOutput = Pipe()
    process.standardError = Pipe()

    // Set up termination handler for proper state management
    process.terminationHandler = { [weak self] proc in
      Task { @MainActor in
        guard let self = self else { return }

        // Skip handler if we're already idle (intentional stop) or this is an old process
        guard self.state != .idle else { return }
        guard self.activeProcess == proc else { return }

        self.cleanUpResources()

        if proc.terminationStatus == 0 {
          self.state = .idle
        } else if self.recoverFromPresetRejection() {
          // The process died on a key from models.user.ini and we've restarted
          // without it -- a typo shouldn't leave the app with no server at all.
        } else {
          self.state = .error(
            .launchFailed(
              self.rejectedOption.map { "Unknown option ‘\($0)’ in \(UserModelOverrides.filename)" }
                ?? "Process crashed"))
        }
      }
    }

    do {
      try process.run()
      self.activeProcess = process
      attachOutputHandlers(for: process)
    } catch {
      let errorMessage = "Process launch failed: \(error.localizedDescription)"
      logger.error("Failed to launch process: \(error)")
      self.state = .error(.launchFailed(errorMessage))
      self.modelStatuses = [:]
      return
    }
    startStatusPolling()
  }

  /// Terminates the currently running llama-server process and resets state
  func stop() {
    loadMetrics.finish(succeeded: false, processID: activeProcess?.processIdentifier)

    // Set to .idle before terminating so the handler knows this is intentional
    state = .idle

    // Clearing statuses also clears the derived `activeModelId`, so a stopped
    // server never leaves a model showing as loaded in the menu.
    modelStatuses = [:]

    // Supersede any in-flight start() pre-flight (e.g. quitting mid-launch), so
    // it doesn't hop back and launch a server we've just asked to stop.
    startGeneration += 1

    cleanUpResources()
  }

  /// Reloads the server (restarts) to pick up changes in configuration (e.g. models list)
  func reload() {
    // Skip reload only if server is idle (never started or intentionally stopped)
    guard state != .idle else { return }
    logger.info("Restarting server to apply configuration changes")

    // Regenerate models.ini before restarting to pick up any setting changes
    // (e.g. context window size) that affect the INI content.
    ModelManager.shared.updateModelsFile()

    start()
  }

  /// Handles a settings change by comparing the launch spec before and after.
  /// If the spec changed (e.g. port, bind address, sleep timer), a full restart
  /// is needed. If the spec is unchanged (e.g. hotkey, HF token, UI prefs),
  /// only the models.ini content may have changed, so a surgical in-place reload
  /// via `syncModelList()` suffices — no model unload, no dropped connection.
  private func handleSettingsChange() {
    guard state != .idle else { return }

    // Regenerate models.ini first — both paths need it up to date.
    ModelManager.shared.updateModelsFile()

    // Build the new spec and compare. If it changed, restart; otherwise reload in place.
    let newSpec = Self.buildLaunchSpec()
    if newSpec != currentLaunchSpec {
      logger.info("Launch spec changed — restarting server")
      reload()
    } else {
      logger.info("Launch spec unchanged — reloading model list in place")
      syncModelList()
    }
  }

  /// Applies a models.ini change to a running server without a restart, via the
  /// router's in-place reload (`/models?reload=1`). The server reconciles
  /// surgically -- only models whose entry changed or disappeared are unloaded --
  /// so installing/removing an unrelated model no longer drops the resident
  /// model or kills an in-flight generation. Falls back to a full restart when
  /// the server isn't running yet (still loading, or in error) or the request
  /// fails.
  func syncModelList() {
    // Same skip as reload(): an idle server picks up models.ini on next start.
    guard state != .idle else { return }
    guard isRunning else {
      reload()
      return
    }
    logger.info("Reloading server model list in place")
    Task {
      if !(await api.reloadModels()) {
        await MainActor.run {
          // The common way a bad override surfaces: the file changed under a
          // running server, and the router refused it. Recovering here avoids
          // a restart into the same rejection.
          if !self.recoverFromPresetRejection() {
            // Request failed (server wedged?) -- restart to get back to a good state.
            self.reload()
          }
        }
      }
    }
  }

  /// Cleans up all background resources tied to the server process
  private func cleanUpResources() {
    stopActiveProcess()
    cleanUpPipes()
    stopStatusPolling()
    runtimeMetrics = nil
    loadMetrics.sample(processID: nil)
  }

  /// Gracefully terminates the currently running process. Main-actor path used
  /// by `stop()` (app termination); `start()` reaps its previous process via
  /// `terminateAndWait` off the main actor instead.
  private func stopActiveProcess() {
    let process = activeProcess
    activeProcess = nil
    Self.terminateAndWait(process)
  }

  /// Terminates `process` and blocks until it exits, escalating to SIGKILL after
  /// 2s if it ignores SIGTERM. `nonisolated` so `start()` can run it off the main
  /// actor -- the wait can take up to 2s and must not block the UI (LLAMABARN-8S).
  nonisolated private static func terminateAndWait(_ process: Process?) {
    guard let process, process.isRunning else { return }

    process.terminate()

    DispatchQueue.global().asyncAfter(deadline: .now() + 2.0) {
      if process.isRunning {
        kill(process.processIdentifier, SIGKILL)
      }
    }

    process.waitUntilExit()
  }

  // MARK: - State Helper Methods

  /// Checks if the server is currently running
  var isRunning: Bool {
    state == .running
  }

  /// Checks if any model is currently loaded (not loading)
  var isAnyModelLoaded: Bool {
    return modelStatuses.values.contains(.loaded)
  }

  /// Checks if any model is currently loading
  var isAnyModelLoading: Bool {
    return modelStatuses.values.contains(.loading)
  }

  /// Checks if the server is currently loading
  var isLoading: Bool {
    state == .loading
  }

  /// Checks if the specified model is currently active (loaded or sleeping).
  /// A sleeping model is still in memory and can wake instantly, so it counts
  /// as "active" from the user's perspective — no reload needed on next use.
  func isActive(model: Model) -> Bool {
    let state = modelStatuses[model.id]
    return state == .loaded || state == .sleeping
  }

  /// Checks if the specified model is currently loading
  func isLoading(model: Model) -> Bool {
    return modelStatuses[model.id] == .loading
  }

  /// Switch the active model in the UI. In Router Mode, this doesn't restart the server,
  /// but updates what Llama considers the "current" model.
  func loadModel(_ model: Model) {
    if !isRunning && !isLoading {
      start()
    }

    // Remember this as the user's last deliberately-run model, so the
    // global-input capture panel has a sticky target even when nothing is
    // loaded later.
    UserSettings.lastUsedModelId = model.id

    // Optimistically set status to loading for immediate UI feedback. This also
    // makes the model the derived `activeModelId`. Polling updates to .loaded
    // once the server confirms.
    loadMetrics.begin(model: model, processID: activeProcess?.processIdentifier)
    modelStatuses[model.id] = .loading

    Task {
      _ = await api.loadModel(id: model.id)
    }

    logger.info("Requested active model: \(model.displayName)")
  }

  /// Deselects the current model in the UI.
  func unloadModel(_ model: Model) {
    // Optimistically set status to unloaded for immediate UI feedback (which
    // also clears the derived `activeModelId`). Polling confirms once the
    // server acknowledges.
    modelStatuses[model.id] = .unloaded

    Task {
      _ = await api.unloadModel(id: model.id)
    }
  }

  private func cleanUpPipes() {
    outputPipe?.fileHandleForReading.readabilityHandler = nil
    errorPipe?.fileHandleForReading.readabilityHandler = nil
    try? outputPipe?.fileHandleForReading.close()
    try? errorPipe?.fileHandleForReading.close()
    outputPipe = nil
    errorPipe = nil
  }

  private func startStatusPolling() {
    stopStatusPolling()

    healthCheckTask = Task {
      // Poll status and Prometheus metrics. Active models stay on a 1s cadence;
      // idle servers slow to 15s to save CPU and battery.
      while !Task.isCancelled {
        await checkStatus()

        // Keep runtime throughput responsive while a model is resident.
        let hasLoadingModel = modelStatuses.values.contains { $0 == .loading }
        let hasLoadedModel = modelStatuses.values.contains { $0 == .loaded }
        let intervalNanos: UInt64 = (state == .loading || hasLoadingModel || hasLoadedModel)
          ? 1_000_000_000      // 1 second while loading or serving
          : 15_000_000_000     // 15 seconds when idle/stable

        try? await Task.sleep(nanoseconds: intervalNanos)
      }
    }
  }

  private func stopStatusPolling() {
    healthCheckTask?.cancel()
    healthCheckTask = nil
  }

  private func checkStatus() async {
    guard let newStatuses = await api.fetchModelStatuses() else { return }
    let metricsModelId = newStatuses.first(where: {
      $0.value == .loaded || $0.value == .loading || $0.value == .sleeping
    })?.key
    let freshMetrics: ServerRuntimeMetrics?
    if let metricsModelId {
      freshMetrics = await api.fetchRuntimeMetrics(modelId: metricsModelId)
    } else {
      freshMetrics = nil
    }

    await MainActor.run {
      let oldStatuses = self.modelStatuses
      let oldFootprint = self.currentPhysicalFootprintBytes
      self.recordLoadMetrics(oldStatuses: oldStatuses, newStatuses: newStatuses)
      self.loadMetrics.sample(processID: self.activeProcess?.processIdentifier)
      if self.runtimeMetrics != freshMetrics {
        self.runtimeMetrics = freshMetrics
      } else if oldFootprint != self.currentPhysicalFootprintBytes {
        NotificationCenter.default.post(name: .LBServerMetricsDidChange, object: self)
      }

      // Don't unload sleeping models — they're suspended in memory and can wake
      // instantly. Unloading forces a full reload from disk next time (slow).
      // Just update the UI to reflect the sleeping state.
      if self.state == .loading {
        self.state = .running
      }
      if self.modelStatuses != newStatuses {
        self.modelStatuses = newStatuses
      }
    }
  }

  private func recordLoadMetrics(
    oldStatuses: [String: ModelLoadState], newStatuses: [String: ModelLoadState]
  ) {
    let processID = activeProcess?.processIdentifier

    if let loadingID = newStatuses.first(where: { $0.value == .loading })?.key,
      let model = ModelManager.shared.downloadedModels.first(where: { $0.id == loadingID })
    {
      if loadMetrics.activeModelId != nil, loadMetrics.activeModelId != loadingID {
        loadMetrics.finish(succeeded: false, processID: processID)
      }
      loadMetrics.begin(model: model, processID: processID)
    }

    if newStatuses.values.contains(.loading) {
      loadMetrics.sample(processID: processID)
    }

    if let finishedID = newStatuses.first(where: {
      ($0.value == .loaded || $0.value == .sleeping) && oldStatuses[$0.key] == .loading
    })?.key {
      loadMetrics.finish(succeeded: true, processID: processID)
      logger.info("Model load metrics finalized for \(finishedID, privacy: .public)")
    } else if oldStatuses.values.contains(.loading),
      !newStatuses.values.contains(.loading),
      !newStatuses.values.contains(.loaded),
      !newStatuses.values.contains(.sleeping)
    {
      loadMetrics.finish(succeeded: false, processID: processID)
      logger.info("Model load metrics finalized as failed")
    }
  }
}
