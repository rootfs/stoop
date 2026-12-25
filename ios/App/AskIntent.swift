import AppIntents
import UniformTypeIdentifiers

/// For Shortcuts, Siri and the Action button: "Take Screenshot", then this, and
/// Stoop listens for the question about it.
struct AskIntent: AppIntent {
    static let title: LocalizedStringResource = "Ask Stoop"
    static let description = IntentDescription("Asks your Mac. With a picture and no question, Stoop listens for the question.")
    static let openAppWhenRun = true

    @Parameter(title: "Picture", supportedContentTypes: [.image])
    var picture: IntentFile?
    @Parameter(title: "Question")
    var question: String?

    static var parameterSummary: some ParameterSummary { Summary("Ask Stoop \(\.$question) about \(\.$picture)") }

    @MainActor
    func perform() async throws -> some IntentResult {
        // Before that, nothing is heard or sent.
        guard Keep.agreed == Notice.text, Conversation.shared.mac != nil else { return .result() }
        if let picture { Conversation.shared.picture = Picture.ready(picture.data) }
        if let q = question, !q.isEmpty { Conversation.shared.ask(q) } else { Voice.shared.listen() }
        return .result()
    }
}

struct Shortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: AskIntent(), phrases: ["Ask \(.applicationName)", "Talk to \(.applicationName)"], shortTitle: "Ask Stoop", systemImageName: "waveform")
    }
}
