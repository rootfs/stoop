import AVFoundation
import NaturalLanguage
import Speech
import SwiftUI

/// Hears and speaks, on this phone: what is said is not sent to Apple.
@MainActor @Observable
final class Voice: NSObject {
    static let shared = Voice()

    private(set) var listening = false
    private(set) var heard = ""
    private(set) var trouble: String?
    var speaks = UserDefaults.standard.object(forKey: "speaks") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(speaks, forKey: "speaks")
            if !speaks { hush() }
        }
    }
    var onHeard: (String) -> Void = { _ in }

    /// The phone's own voice, for when the Mac has none.
    private let mouth = AVSpeechSynthesizer()
    private var player: AVAudioPlayer?
    private var still: AVAudioPlayer?
    private var sounds: [(String, Data?)] = []
    private let engine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var quiet: Task<Void, Never>?
    /// How long they have to be quiet to be done.
    private static let pause = Duration.milliseconds(1500)
    private static let patience = Duration.seconds(8)

    override init() {
        super.init()
        mouth.delegate = self
    }

    func listen() {
        hush()
        trouble = nil
        Task {
            guard await withCheckedContinuation({ c in SFSpeechRecognizer.requestAuthorization { c.resume(returning: $0 == .authorized) } }),
                  await AVAudioApplication.requestRecordPermission() else {
                trouble = "Allow the microphone and speech recognition for Stoop in Settings, or type."
                return
            }
            do { try begin() } catch {
                stop()
                trouble = "The microphone could not be used: \(error.localizedDescription)"
            }
        }
    }

    private func begin() throws {
        guard !listening else { return }
        guard let ears = SFSpeechRecognizer(), ears.supportsOnDeviceRecognition, ears.isAvailable else {
            trouble = "This iPhone cannot turn speech into words by itself in this language. Turn on Dictation in Settings, or type."
            return
        }
        let audio = AVAudioSession.sharedInstance()
        try audio.setCategory(.playAndRecord, mode: .default, options: [.duckOthers, .defaultToSpeaker, .allowBluetooth])
        try audio.setActive(true)
        let r = SFSpeechAudioBufferRecognitionRequest()
        (r.requiresOnDeviceRecognition, r.shouldReportPartialResults, r.addsPunctuation) = (true, true, true)
        let input = engine.inputNode
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { b, _ in r.append(b) }
        engine.prepare()
        try engine.start()
        (request, heard, listening) = (r, "", true)
        task = ears.recognitionTask(with: r) { [weak self] result, error in
            let (text, final, failed) = (result?.bestTranscription.formattedString, result?.isFinal ?? false, error != nil)
            Task { @MainActor in self?.hear(text, final: final, failed: failed, from: r) }
        }
        wait(Self.patience)
    }

    private func hear(_ text: String?, final: Bool, failed: Bool, from r: SFSpeechAudioBufferRecognitionRequest) {
        guard listening, request === r else { return }
        if let text, text != heard, !text.isEmpty {
            heard = text
            wait(Self.pause)
        }
        if final || failed { finish() }
    }

    private func wait(_ most: Duration) {
        quiet?.cancel()
        quiet = Task {
            try? await Task.sleep(for: most)
            if !Task.isCancelled { finish() }
        }
    }

    /// They are done: what was heard is asked.
    func finish() {
        guard listening else { return }
        let said = heard
        stop()
        if !said.isEmpty { onHeard(said) }
    }

    func stop() {
        quiet?.cancel()
        hush()
        guard listening else { return }
        // Even to ask for the microphone opens it.
        if engine.isRunning {
            engine.stop()
            engine.inputNode.removeTap(onBus: 0)
        }
        request?.endAudio()
        task?.cancel()
        (request, task, heard, listening) = (nil, nil, "", false)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    /// iOS lets an app go on behind others only while it has sound. So while
    /// the Mac works, there is some, too quiet to be heard.
    func stayAwake(_ yes: Bool) {
        guard yes else {
            still?.stop()
            still = nil
            return
        }
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: .mixWithOthers)
        try? AVAudioSession.sharedInstance().setActive(true)
        let zeros = 8000
        var wav = Data("RIFF".utf8)
        func add(_ n: Int, _ bytes: Int) { wav.append(contentsOf: (0..<bytes).map { UInt8(truncatingIfNeeded: n >> (8 * $0)) }) }
        add(36 + zeros * 2, 4)
        wav.append(Data("WAVEfmt ".utf8))
        for (n, bytes) in [(16, 4), (1, 2), (1, 2), (8000, 4), (16000, 4), (2, 2), (16, 2)] { add(n, bytes) }
        wav.append(Data("data".utf8))
        add(zeros * 2, 4)
        wav.append(Data(count: zeros * 2))
        still = try? AVAudioPlayer(data: wav)
        still?.numberOfLoops = -1
        still?.play()
    }

    private func hush() {
        sounds = []
        player?.stop()
        player = nil
        mouth.stopSpeaking(at: .immediate)
    }

    /// Says it after what is still to be said.
    func say(_ sentence: String, _ sound: Data?) {
        guard speaks, !listening else { return }
        sounds.append((sentence, sound))
        if player == nil, !mouth.isSpeaking { next() }
    }

    private func next() {
        player = nil
        guard !sounds.isEmpty else { return }
        let (sentence, sound) = sounds.removeFirst()
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: .duckOthers)
        try? AVAudioSession.sharedInstance().setActive(true)
        if let sound, let p = try? AVAudioPlayer(data: sound) {
            p.delegate = self
            player = p
            if p.play() { return }
            player = nil
        }
        let u = AVSpeechUtterance(string: sentence)
        if let l = NLLanguageRecognizer.dominantLanguage(for: sentence)?.rawValue, !Locale.current.identifier.hasPrefix(l) { u.voice = Self.voice(l) }
        mouth.speak(u)
    }

    private static func voice(_ language: String) -> AVSpeechSynthesisVoice? {
        AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix(String(language.prefix(2))) }.max { $0.quality.rawValue < $1.quality.rawValue }
    }
}

extension Voice: AVAudioPlayerDelegate, AVSpeechSynthesizerDelegate {
    nonisolated func audioPlayerDidFinishPlaying(_ p: AVAudioPlayer, successfully _: Bool) {
        let done = ObjectIdentifier(p)
        Task { @MainActor in if self.player.map(ObjectIdentifier.init) == done { self.next() } }
    }

    nonisolated func speechSynthesizer(_: AVSpeechSynthesizer, didFinish _: AVSpeechUtterance) {
        Task { @MainActor in if self.player == nil { self.next() } }
    }
}
