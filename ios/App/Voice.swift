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
            if !speaks { mouth.stopSpeaking(at: .immediate) }
        }
    }
    var onHeard: (String) -> Void = { _ in }

    private let mouth = AVSpeechSynthesizer()
    private let engine = AVAudioEngine()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var quiet: Task<Void, Never>?
    /// How long they have to be quiet to be done.
    private static let pause = Duration.milliseconds(1500)
    private static let patience = Duration.seconds(8)

    func listen() {
        mouth.stopSpeaking(at: .immediate)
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
        mouth.stopSpeaking(at: .immediate)
        guard listening else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel()
        (request, task, heard, listening) = (nil, nil, "", false)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    func say(_ sentence: String) {
        guard speaks, !listening else { return }
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: .duckOthers)
        let u = AVSpeechUtterance(string: sentence)
        if let l = NLLanguageRecognizer.dominantLanguage(for: sentence)?.rawValue, !Locale.current.identifier.hasPrefix(l) { u.voice = Self.voice(l) }
        mouth.speak(u)
    }

    private static func voice(_ language: String) -> AVSpeechSynthesisVoice? {
        AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix(String(language.prefix(2))) }.max { $0.quality.rawValue < $1.quality.rawValue }
    }
}
